from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor
from verl.rema_trainer.ppo import core_algos
from verl.rema_separated_trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    compute_advantage,
    compute_token_level_scores,
    reduce_metrics,
    split_batch_for_agents,
)
from verl.utils import torch_functional as verl_F
from verl.utils.tracking import Tracking
from omegaconf import OmegaConf

from .allocation import SessionAllocator
from .allocation_rollout import reroll_sessions
from .signals import record_v
from .update_labels import session_update_shares
from .pipeline import GlobalPathway, LocalOutcome, LocalRolloutResult, SelectorPipeline
from .selector import HierarchicalSelector


_GENERATION_NON_TENSOR_KEYS = (
    "question",
    "sample_id",
    "chunk_id",
    "speakers",
    "qa_pairs_json",
    "num_qas",
    "turns_json",
    "session_id",
    "session_time",
    "session_evidences_json",
    "cumulative_session_tokens",
)


def fit_selector_stage2(trainer) -> None:
    """Run full-path selector training with a frozen abstractor and reasoning-only PPO."""
    config = trainer.config
    stage2 = config.trainer.selector_stage2
    train_reasoning_actor = bool(stage2.get("train_reasoning_actor", True))
    if not stage2.enabled:
        raise ValueError("selector_stage2.enabled must be true")
    if not train_reasoning_actor and int(config.trainer.save_freq) > 0:
        raise ValueError(
            "selector-only Stage 2 does not save actor checkpoints; "
            "set trainer.save_freq=-1"
        )
    if config.algorithm.adv_estimator != AdvantageEstimator.REINFORCE_PLUS_PLUS:
        raise ValueError(
            "selector Stage 2 currently supports only reinforce_plus_plus"
        )
    if list(config.algorithm.switch_agent.agent_roles) != [
        "meta_thinking",
        "reasoning",
    ]:
        raise ValueError(
            "selector Stage 2 rollout roles must be ['meta_thinking', 'reasoning']"
        )
    if config.actor_rollout_ref.rollout.n < 2:
        raise ValueError(
            "selector Stage 2 requires at least two global rollouts per sample"
        )
    if (
        config.actor_rollout_ref.rollout.max_num_turns
        != stage2.abstract_chunks_per_session
    ):
        raise ValueError(
            "rollout.max_num_turns must match selector_stage2.abstract_chunks_per_session"
        )
    if stage2.max_pathways <= 0 or stage2.max_sessions_per_pathway <= 0:
        raise ValueError("selector pathway and session budgets must be positive")
    if not math.isfinite(float(stage2.learning_rate)) or stage2.learning_rate <= 0:
        raise ValueError("selector learning_rate must be finite and positive")
    if not 0 <= stage2.baseline_momentum < 1:
        raise ValueError("selector baseline_momentum must be in [0, 1)")
    if config.trainer.get("replay_mix_ratio", 0.0) != 0:
        raise ValueError("selector Stage 2 requires replay_mix_ratio=0")
    if config.data.get("shuffle", False):
        raise ValueError("selector Stage 2 requires sequential, unshuffled session batches")
    if config.algorithm.filter_groups.enable:
        raise ValueError("selector Stage 2 does not support filter_groups")
    if trainer.use_critic or trainer.use_reference_policy or trainer.use_rm:
        raise ValueError(
            "selector Stage 2 currently requires no critic, reference policy, or reward model"
        )
    if trainer.reward_fn is None:
        raise ValueError("selector Stage 2 requires a reward function")
    if float(config.trainer.get("compression_penalty", 0.0)) != 0.0:
        raise ValueError(
            "selector Stage 2 requires compression_penalty=0 so QA scores remain in [0, 1]"
        )

    # Reward shaping shared by the selector and the reasoning (memory manager):
    #   qa_mix = a * local_session_QA + (1 - a) * terminal_QA
    # Reasoning also gets beta * update_ratio when qa_mix >= its baseline.
    local_qa_weight = float(stage2.get("local_qa_weight", 0.7))
    update_bonus_weight = float(stage2.get("reasoning_update_bonus_weight", 0.05))
    if not 0.0 <= local_qa_weight <= 1.0:
        raise ValueError("selector_stage2.local_qa_weight must be in [0, 1]")
    if not math.isfinite(update_bonus_weight) or update_bonus_weight < 0:
        raise ValueError("selector_stage2.reasoning_update_bonus_weight must be >= 0")
    # k local samples per selected session (compared within the group), and
    # GRPO-style group baseline: subtract the group mean (n global rollouts of the
    # same session / k local branches) so REINFORCE++ compares within groups.
    local_rollout_n = int(stage2.get("local_rollout_n", 1))
    group_baseline = bool(stage2.get("group_baseline", False))
    if local_rollout_n < 1:
        raise ValueError("selector_stage2.local_rollout_n must be >= 1")
    # Speed-only switches (training values unchanged), set in bash.sh:
    #   REMA_LOCAL_SESSION_QA_ONLY=1 : intermediate replay sessions answer only the
    #     QAs behind their own per_session_f1 (the only value used from them).
    #   REMA_BATCH_LOCAL_ROLLOUTS=1  : replay all selected conversations in one batch.
    local_session_qa_only = os.environ.get("REMA_LOCAL_SESSION_QA_ONLY", "0") == "1"
    batch_local_rollouts = os.environ.get("REMA_BATCH_LOCAL_ROLLOUTS", "0") == "1"
    print(
        f"[selector stage2] local_session_qa_only={local_session_qa_only} "
        f"batch_local_rollouts={batch_local_rollouts}"
    )

    allocation_cfg = stage2.get("allocation", None) or {}
    use_allocation = bool(allocation_cfg.get("enabled", False))
    allocation_session_weight = float(allocation_cfg.get("session_qa_weight", 0.7))
    if use_allocation:
        if not train_reasoning_actor:
            raise ValueError("session allocation requires train_reasoning_actor=true")
        if local_rollout_n < 2 or not group_baseline:
            raise ValueError("session allocation requires local_rollout_n >= 2 and group_baseline=true")
        if update_bonus_weight != 0.0:
            raise ValueError(
                "session allocation requires reasoning_update_bonus_weight=0 "
                "(the bonus rewards how often UPDATE is used, not whether it is right)"
            )
        if not 0.0 <= allocation_session_weight <= 1.0:
            raise ValueError("allocation.session_qa_weight must be in [0, 1]")
        if os.environ.get("REMA_KEEP_QA_SCORES", "0") != "1":
            raise ValueError("session allocation requires REMA_KEEP_QA_SCORES=1")

    # Learnability prior (scheme A): fixed prior score x scale + learned weights,
    # sampled with epsilon-uniform exploration. Hyperparameters always come from
    # the config, also when resuming from a checkpoint.
    use_learnability_prior = bool(stage2.get("learnability_prior", True))
    session_prior_scale = float(stage2.get("session_prior_scale", 2.5))
    pathway_prior_scale = float(stage2.get("pathway_prior_scale", 3.0))
    selector_exploration = float(stage2.get("selector_exploration", 0.2))

    normalize_selector_advantage = bool(stage2.get("normalize_advantage", True))
    max_ckpt_to_keep = int(stage2.get("max_ckpt_to_keep", 2))
    selector_path = Path(stage2.checkpoint_path)
    metrics_path = Path(stage2.metrics_path)

    # Actor first: the selector must come from the same checkpoint step as the
    # memory manager. trainer.global_steps == number of finished iterations.
    trainer.global_steps = 0
    trainer._load_checkpoint()
    start_epoch = int(trainer.global_steps)
    ckpt_root = _checkpoint_root(config)
    if start_epoch > 0:
        resumed_selector = ckpt_root / f"global_step_{start_epoch}" / "selector.json"
        if not resumed_selector.exists():
            raise FileNotFoundError(
                f"resuming actor from step {start_epoch} but {resumed_selector} is missing"
            )
        selector = (
            HierarchicalSelector(learnability_prior=use_learnability_prior)
            if use_allocation
            else HierarchicalSelector.load(resumed_selector)
        )
        print(f"[selector stage2] resumed actor + selector from step {start_epoch}")
    elif not train_reasoning_actor and selector_path.exists():
        # selector-only runs keep continuing from selector.json
        selector = HierarchicalSelector.load(selector_path)
    else:
        # fresh run: never pick up a selector/metrics file left by an older run
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for old in (selector_path, metrics_path):
            if old.exists():
                backup = old.with_name(f"{old.name}.bak_{stamp}")
                old.rename(backup)
                print(f"[selector stage2] fresh run: moved {old} -> {backup}")
        selector = HierarchicalSelector(learnability_prior=use_learnability_prior)
    # optimisation hyperparameters always come from the config
    for policy in (selector.pathway_policy, selector.session_policy):
        policy.learning_rate = float(stage2.learning_rate)
        policy.baseline_momentum = float(stage2.baseline_momentum)
        policy.normalize_advantage = normalize_selector_advantage
    if use_learnability_prior:
        selector.pathway_policy.set_prior(pathway_prior_scale, selector_exploration)
        selector.session_policy.set_prior(session_prior_scale, selector_exploration)

    pipeline = SelectorPipeline(
        selector=selector,
        max_pathways=int(stage2.max_pathways),
        max_sessions_per_pathway=int(stage2.max_sessions_per_pathway),
        update_preference_weight=float(stage2.update_preference_weight),
        seed=int(stage2.seed) + start_epoch,
        local_qa_weight=local_qa_weight,
    )
    allocator = None
    if use_allocation:
        allocator = SessionAllocator(
            mode=str(allocation_cfg.get("mode", "random")),
            sessions_per_conversation=int(allocation_cfg.get("sessions_per_conversation", 4)),
            exploration=float(allocation_cfg.get("exploration", 0.2)),
            temperature=float(allocation_cfg.get("temperature", 1.0)),
            seed=int(allocation_cfg.get("seed", 0)),
            v_momentum=float(allocation_cfg.get("v_momentum", 0.5)),
            gain_momentum=float(allocation_cfg.get("gain_momentum", 0.5)),
            u_weight=float(allocation_cfg.get("u_weight", 1.0)),
            explore=float(allocation_cfg.get("explore_bonus", 0.5)),
            ts_prior_sd=float(allocation_cfg.get("ts_prior_sd", 0.015)),
            ts_discount=float(allocation_cfg.get("ts_discount", 0.85)),
            ts_learnability=float(allocation_cfg.get("ts_learnability", 0.003)),
            signal_window=int(allocation_cfg.get("signal_window", 3)),
        )
        if start_epoch > 0:
            allocator.load(ckpt_root / f"global_step_{start_epoch}" / "selector.json")
        print(f"[selector stage2] session allocation: mode={allocator.mode} "
              f"k={allocator.sessions_per_conversation} branches={local_rollout_n}")
    trainer._current_train_agent = "reasoning"
    trainer._current_train_agent_idx = config.algorithm.switch_agent.agent_roles.index(
        "reasoning"
    )
    logger = Tracking(
        project_name=config.trainer.project_name,
        experiment_name=config.trainer.experiment_name,
        default_backend=config.trainer.logger,
        config=OmegaConf.to_container(config, resolve=True),
    )

    max_turns = int(config.actor_rollout_ref.rollout.max_num_turns)
    rollout_count = int(config.actor_rollout_ref.rollout.n)
    role_meta = {
        "agent_roles": ["meta_thinking", "reasoning"],
        "finish_flag": None,
        "system_prompts": _system_prompts(max_turns),
        "max_num_turns": max_turns,
        "split": "train",
        "freeze_abstractor": True,
        "freeze_reasoning_actor": not train_reasoning_actor,
    }

    total_epochs = int(config.trainer.total_epochs)
    if start_epoch >= total_epochs:
        print(f"[selector stage2] checkpoint step {start_epoch} >= total_epochs {total_epochs}; nothing to do")
        return
    last_saved_step = start_epoch
    for epoch in range(start_epoch, total_epochs):
        epoch_batches = []
        for batch_dict in trainer.train_dataloader:
            batch_dict = dict(batch_dict)
            batch_size = len(batch_dict["question"])
            batch_dict["batch_idx"] = torch.arange(batch_size)
            batch_dict["epoch"] = torch.full((batch_size,), epoch, dtype=torch.long)

            new_batch = DataProto.from_single_dict(batch_dict, meta_info=copy.deepcopy(role_meta))
            sample_ids = [str(value) for value in new_batch.non_tensor_batch["sample_id"]]
            if len(sample_ids) != len(set(sample_ids)):
                raise ValueError(
                    "selector Stage 2 requires unique sample_id values in each chunk batch; "
                    "disable sampler padding or use a divisible batch size"
                )
            new_batch.non_tensor_batch["uid"] = np.asarray(
                [str(uuid.uuid4()) for _ in sample_ids], dtype=object
            )
            new_batch = new_batch.repeat(
                repeat_times=rollout_count,
                interleave=True,
            )
            new_batch.batch["rollout_idx"] = torch.arange(rollout_count).repeat(
                batch_size
            )

            prompt_batch = new_batch
            gen_batch = _generation_batch(prompt_batch)
            gen_output = trainer.multi_turn_generate_sequences(gen_batch)
            complete_batch = copy.deepcopy(prompt_batch).union(gen_output)
            complete_batch.meta_info = copy.deepcopy(complete_batch.meta_info)

            chunk_ids = [_positive_int(value, "chunk_id") for value in complete_batch.non_tensor_batch["chunk_id"]]
            epoch_batches.append(
                {
                    "chunk_id": chunk_ids[0],
                    "prompt": prompt_batch,
                    "complete": complete_batch,
                }
            )

        if not epoch_batches:
            raise ValueError("selector Stage 2 received no training batches")

        pathways, score_map = _score_global_pathways(trainer, epoch_batches)
        local_trajectories = []
        replay_kwargs = dict(
            trainer=trainer,
            epoch_batches=epoch_batches,
            epoch=epoch,
            role_meta=role_meta,
            local_qa_weight=local_qa_weight,
            update_bonus_weight=update_bonus_weight,
            local_rollout_n=local_rollout_n,
            group_baseline=group_baseline,
            session_qa_only=local_session_qa_only,
        )

        def local_rollout(pathway: GlobalPathway, session_id: int) -> LocalRolloutResult:
            [(result, trajectories)] = _reroll_and_replay_batch(
                requests=[(pathway, session_id)], **replay_kwargs
            )
            local_trajectories.extend(trajectories)
            return result

        def local_rollout_batch(requests):
            outputs = _reroll_and_replay_batch(requests=list(requests), **replay_kwargs)
            results = []
            for result, trajectories in outputs:  # request order, as in the loop
                local_trajectories.extend(trajectories)
                results.append(result)
            return results

        iteration_result = None
        allocation_records = []
        if use_allocation:
            by_conversation = {}
            for pathway in pathways:
                by_conversation.setdefault(str(pathway.conversation_id), {})[
                    str(pathway.pathway_id)
                ] = pathway
            # per-session F1 of the global pathways, averaged over the pathways: the
            # rerolls of the previous iteration become gains (learning progress)
            session_scores = {}
            for conversation_id, group in by_conversation.items():
                common = set.intersection(*(set(p.session_qa_rewards) for p in group.values()))
                for session_id in common:
                    session_scores[(conversation_id, int(session_id))] = float(np.mean(
                        [p.session_qa_rewards[session_id] for p in group.values()]
                    ))
            gains = allocator.observe_global(session_scores)
            if allocator.mode in ("vu", "lp") and not allocator.u:
                allocator.set_u(session_update_shares(
                    epoch_batches, metrics_path.with_name("u_labels.json")
                ))
            choices = allocator.select({
                conversation_id: sorted(
                    set.intersection(*(set(p.session_qa_rewards) for p in group.values()))
                )
                for conversation_id, group in by_conversation.items()
            })
            requests = [
                (
                    by_conversation[c.conversation_id][
                        allocator.choose_pathway(list(by_conversation[c.conversation_id]))
                    ],
                    c.session_id,
                )
                for c in choices
            ]
            local_trajectories, allocation_records = reroll_sessions(
                trainer=trainer,
                epoch_batches=epoch_batches,
                requests=requests,
                epoch=epoch,
                role_meta=role_meta,
                k=local_rollout_n,
                session_weight=allocation_session_weight,
            )
            for choice, item in zip(choices, allocation_records):
                v_value = record_v(
                    item, allocation_session_weight,
                    int(allocation_cfg.get("v_min_questions", 6)),
                )
                item.update(
                    probability=choice.probability, score=choice.score, rank=choice.rank,
                    v_part=choice.v_part, u_part=choice.u_part,
                    first_visit=choice.first_visit, v_measured=v_value,
                    explore_part=choice.explore_part,
                )
                allocator.observe_v(choice.conversation_id, choice.session_id, v_value)
                item["signal"] = allocator.observe_signal(
                    choice.conversation_id, choice.session_id, item["branch_reward"]
                )
        else:
            iteration_result = pipeline.run_iteration(
                global_pathways=pathways,
                local_rollout=local_rollout,
                train_selector=True,
                local_rollout_batch=local_rollout_batch if batch_local_rollouts else None,
            )
        metrics = {}
        if train_reasoning_actor:
            training_batches, global_reward_stats = _attach_global_rewards(
                epoch_batches=epoch_batches,
                score_map=score_map,
                pathways=pathways,
                max_turns=max_turns,
                gamma_turn_level=float(config.algorithm.gamma_turn_level),
                local_qa_weight=local_qa_weight,
                update_bonus_weight=update_bonus_weight,
                group_baseline=group_baseline,
            )
            training_batches.extend(
                _attach_local_rewards(
                    local_trajectories,
                    max_turns=max_turns,
                    gamma_turn_level=float(config.algorithm.gamma_turn_level),
                )
            )
            reward_stats = list(global_reward_stats)
            for t in local_trajectories:
                reward_stats.extend(t[3] if isinstance(t[3], list) else [t[3]])
            if reward_stats:
                metrics.update({
                    "reasoning_reward/mean_qa_mix": float(np.mean([s["qa_mix"] for s in reward_stats])),
                    "reasoning_reward/mean_update_ratio": float(np.mean([s["update_ratio"] for s in reward_stats])),
                    "reasoning_reward/bonus_rate": float(np.mean([s["bonus"] > 0 for s in reward_stats])),
                    "reasoning_reward/mean_bonus": float(np.mean([s["bonus"] for s in reward_stats])),
                })
            train_batch = DataProto.concat(training_batches)
            train_batch.meta_info = copy.deepcopy(train_batch.meta_info)
            train_batch.meta_info["agent_roles"] = ["meta_thinking", "reasoning"]
            trainer._current_train_agent = "reasoning"

            agent_batch = split_batch_for_agents(train_batch)["reasoning"]
            agent_batch.batch["token_level_scores"] = compute_token_level_scores(agent_batch)
            agent_batch.batch["token_level_rewards"] = agent_batch.batch["token_level_scores"]
            agent_batch = compute_advantage(
                agent_batch,
                adv_estimator=config.algorithm.adv_estimator,
                gamma=config.algorithm.gamma_token_level,
                lam=config.algorithm.lam_token_level,
                num_repeat=rollout_count,
            )
            agent_batch, _ = pad_dataproto_to_divisor(
                agent_batch,
                trainer.actor_rollout_wg["reasoning"].world_size,
            )
            global_token_counts = (
                agent_batch.batch["attention_mask"].sum(-1).cpu().tolist()
            )
            agent_batch.meta_info["global_token_num"] = global_token_counts
            if config.trainer.balance_batch:
                order = trainer._balance_batch(
                    agent_batch,
                    metrics,
                    logging_prefix="selector_reasoning",
                )
                agent_batch.meta_info["global_token_num"] = [
                    global_token_counts[index] for index in order.tolist()
                ]
            old_log_prob = trainer.actor_rollout_wg["reasoning"].compute_log_prob(
                agent_batch
            )
            agent_batch = agent_batch.union(old_log_prob)
            actor_output = trainer.actor_rollout_wg["reasoning"].update_actor(
                agent_batch
            )
            metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))

        mean_global_qa = float(np.mean([p.qa_reward for p in pathways]))
        trainer.global_steps += 1
        selector_path.parent.mkdir(parents=True, exist_ok=True)
        (allocator if use_allocation else selector).save(selector_path)
        record = {
            "iteration": epoch + 1,
            "reasoning_actor_updated": train_reasoning_actor,
            "global_pathway_count": len(pathways),
            "mean_global_qa_reward": mean_global_qa,
        }
        if use_allocation:
            record["allocation_mode"] = allocator.mode
            record["allocation"] = allocation_records
            # gains of the previous iteration's rerolls, measured on this iteration
            record["reroll_gains"] = [[c, sid, g] for (c, sid), g in sorted(gains.items())]
            record["global_session_scores"] = [
                [c, sid, x] for (c, sid), x in sorted(session_scores.items())
            ]
        else:
            record.update({
                "selected_pathways": iteration_result.selected_pathways,
                "selected_sessions": iteration_result.selected_sessions,
                "mean_local_qa_improvement": iteration_result.mean_local_qa_improvement,
                "local_outcomes": [
                    _outcome_record(outcome)
                    for outcome in iteration_result.local_outcomes
                ],
                "pathway_policy": selector.pathway_policy.state_dict(),
                "session_policy": selector.session_policy.state_dict(),
            })
        _append_jsonl(metrics_path, record)
        metrics.update(_memory_metrics(epoch_batches))
        if use_allocation:
            metrics.update({
                "allocation/groups": len(allocation_records),
                "allocation/mean_reroll_gain": float(np.mean(list(gains.values()))) if gains else 0.0,
                "allocation/mean_group_std": float(np.mean(
                    [np.std(r["branch_reward"]) for r in allocation_records]
                )) if allocation_records else 0.0,
                "allocation/zero_variance_groups": sum(
                    float(np.std(r["branch_reward"])) < 1e-9 for r in allocation_records
                ),
                "allocation/mean_update_ratio": float(np.mean(
                    [u for r in allocation_records for u in r["branch_update_ratio"]]
                )) if allocation_records else 0.0,
            })
        else:
            for name, policy in (("pathway", selector.pathway_policy), ("session", selector.session_policy)):
                metrics[f"selector/{name}_weight_norm"] = float(np.linalg.norm(policy.weights))
                metrics[f"selector/{name}_reward_std"] = math.sqrt(policy.reward_var)
            metrics.update({
                "selector/selected_pathway_count": len(iteration_result.selected_pathways),
                "selector/selected_session_count": len(iteration_result.selected_sessions),
                "selector/mean_local_qa_improvement": iteration_result.mean_local_qa_improvement,
            })
        metrics.update(
            {
                "selector/global_pathway_count": len(pathways),
                "selector/mean_global_qa_reward": mean_global_qa,
                "train/current_agent": (
                    "reasoning" if train_reasoning_actor else "selector"
                ),
            }
        )
        logger.log(data=metrics, step=trainer.global_steps)

        save_freq = int(config.trainer.save_freq)
        if train_reasoning_actor and save_freq > 0 and trainer.global_steps % save_freq == 0:
            _save_stage2_checkpoint(trainer, selector_path, ckpt_root, max_ckpt_to_keep)
            last_saved_step = trainer.global_steps

    if (
        train_reasoning_actor
        and int(config.trainer.save_freq) > 0
        and last_saved_step != trainer.global_steps
    ):
        _save_stage2_checkpoint(trainer, selector_path, ckpt_root, max_ckpt_to_keep)


def _checkpoint_root(config) -> Path:
    root = Path(config.trainer.default_local_dir)
    return root if root.is_absolute() else Path.cwd() / root


# Steps 10, 20, ... (REMA_MILESTONE_EVERY) stay on disk for evaluation, without their optimizer state.
MILESTONE_EVERY = int(os.environ.get("REMA_MILESTONE_EVERY", "10"))


def _prune_checkpoints(ckpt_root: Path, keep: int) -> None:
    """Keep the newest `keep` steps complete (resume) and the milestones' weights (evaluation)."""
    steps = sorted(
        int(m.group(1))
        for d in ckpt_root.iterdir()
        if d.is_dir() and (m := re.fullmatch(r"global_step_(\d+)", d.name))
    )
    for old_step in steps[:-keep]:
        step_dir = ckpt_root / f"global_step_{old_step}"
        if old_step % MILESTONE_EVERY == 0:
            for optim in step_dir.rglob("optim_world_size_*.pt"):
                optim.unlink(missing_ok=True)
            continue
        shutil.rmtree(step_dir, ignore_errors=True)
        print(f"[selector stage2] removed old checkpoint global_step_{old_step}")


def _save_stage2_checkpoint(trainer, selector_path: Path, ckpt_root: Path, keep: int) -> None:
    """Actor checkpoint + a copy of the selector at the same step, then prune old steps."""
    trainer._save_checkpoint()
    step_dir = ckpt_root / f"global_step_{trainer.global_steps}"
    step_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(selector_path, step_dir / "selector.json")
    if keep > 0:
        _prune_checkpoints(ckpt_root, keep)


def _memory_metrics(epoch_batches) -> dict[str, float]:
    """Memory-manager behaviour over the n global pathways of this iteration.

    Op counts are summed over all chunks of a pathway; bank size is taken at the
    pathway's last chunk (= memory size at the end of the conversation).
    """
    totals: dict[tuple[str, int], list[float]] = {}
    final_size: dict[tuple[str, int], float] = {}
    for entry in epoch_batches:
        complete = entry["complete"]
        nt = complete.non_tensor_batch
        if "mem_insert_successful" not in nt:
            return {}
        sample_ids = [str(v) for v in nt["sample_id"]]
        rollout_ids = [_nonnegative_int(v, "rollout_idx") for v in complete.batch["rollout_idx"]]
        for row, key in enumerate(zip(sample_ids, rollout_ids)):
            acc = totals.setdefault(key, [0.0, 0.0, 0.0])
            acc[0] += _count(nt["mem_insert_successful"][row])
            acc[1] += _count(nt["mem_update_successful"][row])
            acc[2] += _count(nt["mem_delete_successful"][row])
            if "mem_bank_size" in nt:
                final_size[key] = _count(nt["mem_bank_size"][row])
    if not totals:
        return {}
    inserts, updates, deletes = (
        float(np.mean([v[i] for v in totals.values()])) for i in range(3)
    )
    ops = inserts + updates + deletes
    metrics = {
        "memory/inserts_per_pathway": inserts,
        "memory/updates_per_pathway": updates,
        "memory/deletes_per_pathway": deletes,
        "memory/update_share": updates / ops if ops else 0.0,
        "memory/insert_share": inserts / ops if ops else 0.0,
    }
    if final_size:
        sizes = list(final_size.values())
        metrics["memory/final_bank_size_mean"] = float(np.mean(sizes))
        metrics["memory/final_bank_size_max"] = float(np.max(sizes))
    return metrics


def _system_prompts(max_turns: int) -> dict[str, str]:
    if max_turns > 1:
        from prompt.math.multi_turn_mamrp import (
            MEMORY_EXECUTOR_PROMPT,
            MEMORY_REASONER_PROMPT,
        )
    else:
        from prompt.math.single_turn_mamrp import (
            MEMORY_EXECUTOR_PROMPT,
            MEMORY_REASONER_PROMPT,
        )
    return {
        "meta_thinking": MEMORY_REASONER_PROMPT,
        "reasoning": MEMORY_EXECUTOR_PROMPT,
    }


def _generation_batch(batch: DataProto) -> DataProto:
    keys = ["batch_idx", "epoch", "rollout_idx"]
    if "source_rollout_idx" in batch.batch:
        keys.append("source_rollout_idx")
    return batch.select(
        batch_keys=keys,
        non_tensor_batch_keys=list(_GENERATION_NON_TENSOR_KEYS),
        meta_info_keys=list(batch.meta_info.keys()),
        deepcopy=True,
    )


def _score_global_pathways(trainer, epoch_batches):
    latest = {}
    encountered_sessions: dict[tuple[str, int], set[int]] = {}
    for batch_idx, entry in enumerate(epoch_batches):
        complete = entry["complete"]
        sample_ids = [str(value) for value in complete.non_tensor_batch["sample_id"]]
        session_ids = [
            _positive_int(value, "session_id")
            for value in complete.non_tensor_batch["session_id"]
        ]
        rollout_ids = [
            _nonnegative_int(value, "rollout_idx")
            for value in complete.batch["rollout_idx"]
        ]
        for row_idx, (sample_id, session_id, rollout_id) in enumerate(
            zip(sample_ids, session_ids, rollout_ids)
        ):
            key = (sample_id, rollout_id)
            latest[key] = (batch_idx, row_idx)
            encountered_sessions.setdefault(key, set()).add(session_id)

    terminal_rows = []
    terminal_keys = []
    for key, (batch_idx, row_idx) in sorted(latest.items()):
        terminal_rows.append(
            epoch_batches[batch_idx]["complete"].select_idxs([row_idx])
        )
        terminal_keys.append(key)
    terminal_batch = DataProto.concat(terminal_rows)
    terminal_batch.meta_info = copy.deepcopy(terminal_batch.meta_info)
    terminal_batch.meta_info["memory_snapshot_suffix"] = ""
    terminal_batch.meta_info["memory_load_snapshot_suffix"] = ""
    terminal_batch.meta_info["mask_unfinished_reward"] = (
        trainer.config.reward_model.mask_unfinished_reward
    )
    terminal_batch.meta_info["use_format_reward"] = (
        trainer.config.reward_model.get("use_format_reward", False)
    )
    reward_map = trainer.reward_fn(
        terminal_batch,
        compression_penalty=float(
            trainer.config.trainer.get("compression_penalty", 0.0)
        ),
    )
    if "acc" not in reward_map or "per_session_f1" not in reward_map:
        raise KeyError(
            "selector Stage 2 requires reward_fn to return 'acc' and non-cumulative "
            "'per_session_f1' scores"
        )

    pathways = []
    score_map = {}
    for row_idx, (sample_id, rollout_id) in enumerate(terminal_keys):
        qa_reward = _bounded_score(reward_map["acc"][row_idx], "global QA")
        session_rewards = {}
        session_values = reward_map["per_session_f1"][row_idx]
        for session_id in sorted(encountered_sessions[(sample_id, rollout_id)]):
            if session_id > len(session_values):
                raise ValueError(
                    f"chunk_id {session_id} exceeds per_session_f1 width {len(session_values)}"
                )
            session_score = _bounded_score(
                session_values[session_id - 1],
                f"session {session_id} QA",
            )
            session_rewards[session_id] = session_score
            score_map[(sample_id, str(rollout_id), session_id)] = session_score
        pathways.append(
            GlobalPathway(
                pathway_id=str(rollout_id),
                qa_reward=qa_reward,
                session_qa_rewards=session_rewards,
                conversation_id=sample_id,
            )
        )
    return pathways, score_map


def _pathway_session_rows(epoch_batches, pathway: GlobalPathway, session_id: int):
    """Prompt rows of one global pathway by chunk, and the chunk of `session_id`."""
    path_key = (pathway.conversation_id, int(pathway.pathway_id))
    session_rows = {}
    session_to_chunk = {}
    for entry in epoch_batches:
        prompt = entry["prompt"]
        sample_ids = [str(value) for value in prompt.non_tensor_batch["sample_id"]]
        chunk_ids = [_positive_int(value, "chunk_id") for value in prompt.non_tensor_batch["chunk_id"]]
        session_ids = [
            _positive_int(value, "session_id")
            for value in prompt.non_tensor_batch["session_id"]
        ]
        rollout_ids = [
            _nonnegative_int(value, "rollout_idx")
            for value in prompt.batch["rollout_idx"]
        ]
        # NOTE: must not reuse the name `session_id` here -- it would overwrite
        # the selector's chosen session (the function argument) with the last row's.
        for row_idx, (sample_id, chunk_id, row_session_id, rollout_id) in enumerate(
            zip(sample_ids, chunk_ids, session_ids, rollout_ids)
        ):
            if sample_id == path_key[0] and rollout_id == path_key[1]:
                if row_session_id in session_to_chunk:
                    raise ValueError(
                        f"session_id {row_session_id} maps to multiple chunks in "
                        f"pathway {pathway.pathway_id}"
                    )
                session_rows[chunk_id] = (entry, row_idx)
                session_to_chunk[row_session_id] = chunk_id
    if session_id not in session_to_chunk:
        raise KeyError(
            f"selected session {session_id} is missing from pathway {pathway.pathway_id}"
        )
    return path_key, session_rows, session_to_chunk[session_id]


def _reroll_and_replay_batch(
    trainer,
    epoch_batches,
    requests,
    epoch: int,
    role_meta: Mapping,
    local_qa_weight: float = 0.7,
    update_bonus_weight: float = 0.0,
    local_rollout_n: int = 1,
    group_baseline: bool = False,
    session_qa_only: bool = False,
):
    """Local reroll + replay for several (pathway, session) requests at once.

    Each request gets k = local_rollout_n independent branches that start from
    the global pathway's memory before the selected session and are replayed
    through the remaining sessions, so every branch has its own terminal QA.
    Requests advance in lock-step (step t = t-th replayed session of each
    request) and every step is ONE generation batch over all active requests.
    Per request this is exactly the old single-request replay; only the
    batching (and so throughput) changes.

    Returns [(LocalRolloutResult, trajectories)] in request order.
    """
    k = int(local_rollout_n)
    if k < 1:
        raise ValueError("local_rollout_n must be >= 1")
    if not requests:
        return []
    conversation_ids = [str(pathway.conversation_id) for pathway, _ in requests]
    if len(set(conversation_ids)) != len(conversation_ids):
        # Branch snapshots are keyed by (conversation, chunk, branch index, suffix);
        # two requests of one conversation would collide under a shared suffix.
        outputs = []
        for request in requests:
            outputs.extend(
                _reroll_and_replay_batch(
                    trainer, epoch_batches, [request], epoch, role_meta,
                    local_qa_weight, update_bonus_weight, local_rollout_n,
                    group_baseline, session_qa_only,
                )
            )
        return outputs

    branch_ids = list(range(k))
    # one suffix for the whole batch: snapshots live under <conversation>/<suffix>/
    branch_suffix = f"selector_{epoch}_{uuid.uuid4().hex}"
    plans = []
    for pathway, session_id in requests:
        path_key, session_rows, selected_chunk = _pathway_session_rows(
            epoch_batches, pathway, session_id
        )
        plans.append({
            "pathway": pathway,
            "session_id": session_id,
            "path_key": path_key,
            "rows": session_rows,
            "chunks": [c for c in sorted(session_rows) if c >= selected_chunk],
            "raw": [],  # (complete k rows, [local_qa per branch], session_id)
            "selected_qas": None,
            "terminal_qas": None,
            "selected_update_ratio": 0.0,
            "replayed": [],
        })

    reward_kwargs = dict(
        compression_penalty=float(trainer.config.trainer.get("compression_penalty", 0.0))
    )
    num_steps = max(len(plan["chunks"]) for plan in plans)
    for step in range(num_steps):
        active = [plan for plan in plans if step < len(plan["chunks"])]
        parts = []
        for plan in active:
            entry, row_idx = plan["rows"][plan["chunks"][step]]
            prompt = copy.deepcopy(entry["prompt"].select_idxs([row_idx]))
            prompt = prompt.repeat(repeat_times=k, interleave=True)
            # selected session: every branch loads the global pathway's pre-session
            # snapshot; later sessions: each branch loads its own previous snapshot
            source_ids = [plan["path_key"][1]] * k if step == 0 else branch_ids
            prompt.batch["source_rollout_idx"] = torch.tensor(source_ids, dtype=torch.long)
            prompt.batch["rollout_idx"] = torch.tensor(branch_ids, dtype=torch.long)
            prompt.meta_info = copy.deepcopy(prompt.meta_info)
            prompt.meta_info.update(role_meta)
            prompt.meta_info["memory_snapshot_suffix"] = branch_suffix
            prompt.meta_info["memory_load_snapshot_suffix"] = (
                "" if step == 0 else branch_suffix
            )
            current_session_id = _positive_int(
                prompt.non_tensor_batch["session_id"][0], "session_id"
            )
            # one uid per (branch group, session): the k samples form a comparison group
            prompt.non_tensor_batch["uid"] = np.asarray(
                [f"{branch_suffix}_{plan['path_key'][0]}_{current_session_id}"] * k,
                dtype=object,
            )
            # Only the last replayed session's acc (terminal QA) is used; earlier
            # sessions only need per_session_f1[current session].
            is_last = step == len(plan["chunks"]) - 1
            prompt.non_tensor_batch["qa_session_only"] = np.asarray(
                [bool(session_qa_only and not is_last)] * k, dtype=object
            )
            parts.append(prompt)

        batch = DataProto.concat(parts) if len(parts) > 1 else parts[0]
        batch.meta_info = copy.deepcopy(batch.meta_info)
        gen_batch = _generation_batch(batch)
        gen_batch.meta_info = copy.deepcopy(gen_batch.meta_info)
        gen_output = trainer.multi_turn_generate_sequences(gen_batch)
        complete = batch.union(gen_output)
        complete.meta_info = copy.deepcopy(complete.meta_info)
        complete.meta_info["mask_unfinished_reward"] = (
            trainer.config.reward_model.mask_unfinished_reward
        )
        complete.meta_info["use_format_reward"] = trainer.config.reward_model.get(
            "use_format_reward", False
        )
        reward_map = trainer.reward_fn(complete, **reward_kwargs)
        if "per_session_f1" not in reward_map or "acc" not in reward_map:
            raise KeyError(
                "selector Stage 2 local reward requires 'acc' and 'per_session_f1'"
            )
        complete.non_tensor_batch.pop("qa_session_only", None)

        for plan_idx, plan in enumerate(active):
            offset = plan_idx * k
            rows = [offset + b for b in branch_ids]
            sub = complete.select_idxs(rows)
            sub.meta_info = copy.deepcopy(complete.meta_info)
            current_session_id = _positive_int(
                sub.non_tensor_batch["session_id"][0], "session_id"
            )
            local_qas = [
                _bounded_score(
                    reward_map["per_session_f1"][offset + b][current_session_id - 1],
                    f"local session {current_session_id} QA (branch {b})",
                )
                for b in branch_ids
            ]
            # overwritten every session: after the loop this is the end-of-replay QA
            plan["terminal_qas"] = [
                _bounded_score(reward_map["acc"][offset + b], f"local terminal QA (branch {b})")
                for b in branch_ids
            ]
            if plan["selected_qas"] is None:
                plan["selected_qas"] = local_qas
                plan["selected_update_ratio"] = sum(
                    _successful_update_ratio(sub, b) for b in branch_ids
                ) / k
            plan["raw"].append((sub, local_qas, current_session_id))
            plan["replayed"].append(current_session_id)

    outputs = []
    for plan in plans:
        outputs.append(
            _finish_local_replay(
                plan, branch_suffix, k, branch_ids,
                local_qa_weight, update_bonus_weight, group_baseline,
            )
        )
    return outputs


def _finish_local_replay(
    plan, branch_suffix, k, branch_ids,
    local_qa_weight, update_bonus_weight, group_baseline,
):
    pathway = plan["pathway"]
    session_id = plan["session_id"]
    selected_qas = plan["selected_qas"]
    terminal_qas = plan["terminal_qas"]
    if selected_qas is None or terminal_qas is None:
        raise RuntimeError("local reroll did not produce a scored trajectory")

    # Memory-manager reward per branch and replayed session:
    #   qa_mix_b = a * local_QA_b + (1 - a) * terminal_QA_b
    #   group-relative (within the k branches of this session) if group_baseline,
    #   + update bonus when qa_mix_b >= the group mean.
    trajectories = []
    for complete, local_qas, current_session_id in plan["raw"]:
        qa_mixes = [
            local_qa_weight * local_qas[b] + (1.0 - local_qa_weight) * terminal_qas[b]
            for b in branch_ids
        ]
        if k > 1:
            group_mean = sum(qa_mixes) / k
        else:
            # v1 behaviour (single local sample): compare against the global
            # trajectory of the same pathway and session
            group_mean = (
                local_qa_weight * float(pathway.session_qa_rewards[current_session_id])
                + (1.0 - local_qa_weight) * pathway.qa_reward
            )
        rewards, stats = [], []
        for b in branch_ids:
            update_ratio = _successful_update_ratio(complete, b)
            bonus = (
                update_bonus_weight * update_ratio
                if qa_mixes[b] >= group_mean
                else 0.0
            )
            base = qa_mixes[b] - group_mean if group_baseline else qa_mixes[b]
            rewards.append(base + bonus)
            stats.append({"qa_mix": qa_mixes[b], "update_ratio": update_ratio, "bonus": bonus})
        trajectories.append((complete, rewards, current_session_id, stats))

    # Selector reward: mean over the k branches of the mixed improvement over
    # the global pathway; update preference only when that improves.
    selected_qa = sum(selected_qas) / k
    terminal_qa = sum(terminal_qas) / k
    selected_session_qa = float(pathway.session_qa_rewards[session_id])
    mixed_improvement = (
        local_qa_weight * (selected_qa - selected_session_qa)
        + (1.0 - local_qa_weight) * (terminal_qa - pathway.qa_reward)
    )
    return (
        LocalRolloutResult(
            qa_reward=selected_qa,
            qa_grounded_update_reward=plan["selected_update_ratio"]
            * max(mixed_improvement, 0.0),
            terminal_qa_reward=terminal_qa,
            metadata={
                "branch_suffix": branch_suffix,
                "replayed_sessions": plan["replayed"],
                "selected_update_ratio": plan["selected_update_ratio"],
                "local_rollout_n": k,
                "selected_qa_per_branch": selected_qas,
                "terminal_qa_per_branch": terminal_qas,
            },
        ),
        trajectories,
    )


def _attach_global_rewards(
    epoch_batches,
    score_map,
    pathways,
    max_turns,
    gamma_turn_level,
    local_qa_weight=1.0,
    update_bonus_weight=0.0,
    group_baseline=False,
):
    """Global reasoning reward = qa_mix (+ update bonus if qa_mix >= group mean).

    qa_mix mixes the trajectory's own session QA with its pathway's terminal QA.
    The group is the n rollouts of the same (sample, session).
    """
    terminal_map = {
        (str(p.conversation_id), str(p.pathway_id)): float(p.qa_reward)
        for p in pathways
    }
    rows = []  # (entry_idx, row_idx, group_key, qa_mix, update_ratio)
    for entry_idx, entry in enumerate(epoch_batches):
        complete = entry["complete"]
        for row_idx, (sample_id, session_id, rollout_id) in enumerate(zip(
            complete.non_tensor_batch["sample_id"],
            complete.non_tensor_batch["session_id"],
            complete.batch["rollout_idx"],
        )):
            sample_id = str(sample_id)
            rollout_id = str(_nonnegative_int(rollout_id, "rollout_idx"))
            session_id = _positive_int(session_id, "session_id")
            key = (sample_id, rollout_id, session_id)
            if key not in score_map:
                raise KeyError(f"missing global QA score for trajectory {key}")
            if (sample_id, rollout_id) not in terminal_map:
                raise KeyError(f"missing terminal QA for pathway {(sample_id, rollout_id)}")
            qa_mix = (
                local_qa_weight * score_map[key]
                + (1.0 - local_qa_weight) * terminal_map[(sample_id, rollout_id)]
            )
            rows.append((
                entry_idx,
                row_idx,
                (sample_id, session_id),
                qa_mix,
                _successful_update_ratio(complete, row_idx),
            ))

    group_values: dict = {}
    for _, _, group_key, qa_mix, _ in rows:
        group_values.setdefault(group_key, []).append(qa_mix)
    group_mean = {k: sum(v) / len(v) for k, v in group_values.items()}

    rewards_per_entry = [[None] * len(e["complete"].batch) for e in epoch_batches]
    stats = []
    for entry_idx, row_idx, group_key, qa_mix, update_ratio in rows:
        bonus = (
            update_bonus_weight * update_ratio
            if qa_mix >= group_mean[group_key]
            else 0.0
        )
        base = qa_mix - group_mean[group_key] if group_baseline else qa_mix
        rewards_per_entry[entry_idx][row_idx] = base + bonus
        stats.append({"qa_mix": qa_mix, "update_ratio": update_ratio, "bonus": bonus})

    output = []
    for entry, rewards in zip(epoch_batches, rewards_per_entry):
        batch = copy.deepcopy(entry["complete"])
        _set_reasoning_returns(batch, rewards, max_turns, gamma_turn_level)
        output.append(batch)
    return output, stats


def _attach_local_rewards(trajectories, max_turns, gamma_turn_level):
    output = []
    for raw_batch, scores, _session_id, _stats in trajectories:
        batch = copy.deepcopy(raw_batch)
        if "source_rollout_idx" in batch.batch:
            batch.batch.pop("source_rollout_idx")
        batch.meta_info = copy.deepcopy(batch.meta_info)
        batch.meta_info["memory_snapshot_suffix"] = ""
        batch.meta_info["memory_load_snapshot_suffix"] = ""
        if not isinstance(scores, (list, tuple)):
            scores = [scores] * len(batch.batch)
        _set_reasoning_returns(batch, list(scores), max_turns, gamma_turn_level)
        output.append(batch)
    return output


def _set_reasoning_returns(batch, rewards, max_turns, gamma_turn_level):
    if len(rewards) != len(batch.batch):
        raise ValueError("reward count must match rollout batch size")
    # multi-agent batches only have role-prefixed keys (reasoning_input_ids, ...)
    device = batch.batch["reasoning_input_ids"].device
    turn_rewards = torch.zeros(
        (len(batch.batch), max_turns),
        dtype=torch.float32,
        device=device,
    )
    num_turns = batch.non_tensor_batch["num_turns"]
    for row_idx, raw_num_turns in enumerate(num_turns):
        num_turns_value = _positive_int(raw_num_turns, "num_turns")
        if num_turns_value > max_turns:
            raise ValueError(
                f"num_turns {num_turns_value} exceeds configured maximum {max_turns}"
            )
        turn_rewards[row_idx, num_turns_value - 1] = float(rewards[row_idx])

    batch.batch["reasoning_turn_level_reward"] = turn_rewards
    turn_mask = verl_F.get_turn_mask(turn_rewards, num_turns)
    batch.batch["reasoning_turn_level_return"] = core_algos.compute_turn_level_return(
        turn_rewards,
        turn_mask,
        gamma_turn_level,
    )


def _outcome_record(outcome: LocalOutcome) -> dict:
    return {
        "conversation_id": outcome.conversation_id,
        "pathway_id": outcome.pathway_id,
        "session_id": outcome.session_id,
        "global_qa_reward": outcome.global_qa_reward,
        "local_qa_reward": outcome.local_qa_reward,
        "qa_improvement": outcome.qa_improvement,
        "terminal_qa_improvement": outcome.terminal_qa_improvement,
        "selector_reward": outcome.selector_reward,
        "pathway_rank": outcome.pathway_rank,
        "session_rank": outcome.session_rank,
        "pathway_probability": math.exp(outcome.pathway_log_probability),
        "session_probability": math.exp(outcome.session_log_probability),
    }


def _successful_update_ratio(batch: DataProto, row: int = 0) -> float:
    """Successful UPDATEs / all successful memory ops for one trajectory row."""
    required_fields = (
        "mem_insert_successful",
        "mem_update_successful",
        "mem_delete_successful",
    )
    for field in required_fields:
        if field not in batch.non_tensor_batch:
            raise KeyError(
                f"local rollout is missing memory-operation statistic {field!r}"
            )
    inserts = _count(batch.non_tensor_batch["mem_insert_successful"][row])
    updates = _count(batch.non_tensor_batch["mem_update_successful"][row])
    deletes = _count(batch.non_tensor_batch["mem_delete_successful"][row])
    total = inserts + updates + deletes
    return updates / total if total else 0.0


def _count(value) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise TypeError("memory operation count must be scalar")
        value = value.item()
    elif isinstance(value, np.ndarray):
        if value.size != 1:
            raise TypeError("memory operation count must be scalar")
        value = value.reshape(-1)[0].item()
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("memory operation counts must be finite and non-negative")
    return result


def _append_jsonl(path: Path, record: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _positive_int(value, field_name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise TypeError(f"{field_name} must be a scalar")
        value = value.item()
    elif isinstance(value, np.ndarray):
        if value.size != 1:
            raise TypeError(f"{field_name} must be a scalar")
        value = value.reshape(-1)[0].item()
    result = int(value)
    if result <= 0:
        raise ValueError(f"{field_name} must be positive and 1-based")
    return result


def _nonnegative_int(value, field_name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise TypeError(f"{field_name} must be a scalar")
        value = value.item()
    elif isinstance(value, np.ndarray):
        if value.size != 1:
            raise TypeError(f"{field_name} must be a scalar")
        value = value.reshape(-1)[0].item()
    result = int(value)
    if result < 0:
        raise ValueError(f"{field_name} must be non-negative")
    return result


def _bounded_score(value, field_name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise TypeError(f"{field_name} must be a scalar")
        value = value.item()
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{field_name} must be finite and in [0, 1]")
    return result
