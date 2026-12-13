from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from .selector import HierarchicalSelector, PolicyDecision


@dataclass(frozen=True)
class GlobalPathway:
    """One completed global rollout and its overall and per-session QA scores."""

    pathway_id: str
    qa_reward: float
    session_qa_rewards: Mapping[int, float]
    conversation_id: str = "conversation"


@dataclass(frozen=True)
class LocalRolloutResult:
    """Local session QA and, optionally, QA after replaying the pathway suffix."""

    qa_reward: float
    qa_grounded_update_reward: float = 0.0
    terminal_qa_reward: float | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class LocalOutcome:
    conversation_id: str
    pathway_id: str
    session_id: int
    global_qa_reward: float
    local_qa_reward: float
    qa_improvement: float
    terminal_qa_improvement: float | None
    update_reward: float
    selector_reward: float
    pathway_rank: int
    session_rank: int
    pathway_log_probability: float
    session_log_probability: float
    metadata: Mapping[str, object]


@dataclass(frozen=True)
class PipelineIterationResult:
    selected_pathways: tuple[tuple[str, str], ...]
    selected_sessions: tuple[tuple[str, str, int], ...]
    pathway_decisions: tuple[PolicyDecision, ...]
    session_decisions: tuple[PolicyDecision, ...]
    local_outcomes: tuple[LocalOutcome, ...]
    mean_global_qa_reward: float
    mean_local_qa_improvement: float


LocalRollout = Callable[[GlobalPathway, int], LocalRolloutResult]
LocalRolloutBatch = Callable[
    [Sequence[tuple[GlobalPathway, int]]], Sequence[LocalRolloutResult]
]


class SelectorPipeline:
    """Samples pathway/session actions and updates both selector policies."""

    def __init__(
        self,
        selector: HierarchicalSelector | None = None,
        max_pathways: int = 1,
        max_sessions_per_pathway: int = 1,
        update_preference_weight: float = 0.0,
        seed: int = 0,
        local_qa_weight: float = 0.0,  # 0.0 = old behaviour (terminal only)
    ) -> None:
        if not 0.0 <= local_qa_weight <= 1.0:
            raise ValueError("local_qa_weight must be in [0, 1]")
        if max_pathways < 0:
            raise ValueError("max_pathways cannot be negative")
        if max_sessions_per_pathway < 0:
            raise ValueError("max_sessions_per_pathway cannot be negative")
        if not math.isfinite(update_preference_weight) or update_preference_weight < 0:
            raise ValueError("update_preference_weight must be finite and non-negative")

        self.selector = selector or HierarchicalSelector()
        self.max_pathways = max_pathways
        self.max_sessions_per_pathway = max_sessions_per_pathway
        self.update_preference_weight = update_preference_weight
        # weight of local-session QA vs terminal QA in the selector reward
        self.local_qa_weight = local_qa_weight
        self.rng = random.Random(seed)

    def run_iteration(
        self,
        global_pathways: Sequence[GlobalPathway],
        local_rollout: LocalRollout,
        train_selector: bool = True,
        local_rollout_batch: LocalRolloutBatch | None = None,
    ) -> PipelineIterationResult:
        if not global_pathways:
            raise ValueError("global_pathways cannot be empty")

        pathways_by_key: dict[str, GlobalPathway] = {}
        pathways_by_conversation: dict[str, list[GlobalPathway]] = {}
        for pathway in global_pathways:
            pathway_key = self._pathway_key(pathway.conversation_id, pathway.pathway_id)
            if pathway_key in pathways_by_key:
                raise ValueError(
                    f"duplicate pathway_id {pathway.pathway_id!r} "
                    f"for conversation {pathway.conversation_id!r}"
                )
            pathway_qa = self._qa_score(
                pathway.qa_reward,
                f"global QA reward for pathway {pathway.pathway_id!r}",
            )
            if not pathway.session_qa_rewards:
                raise ValueError(
                    f"pathway {pathway.pathway_id!r} has no session QA rewards"
                )

            session_scores: dict[int, float] = {}
            for raw_session_id, reward in pathway.session_qa_rewards.items():
                session_id = int(raw_session_id)
                if session_id <= 0:
                    raise ValueError("session IDs must be positive and 1-based")
                if session_id in session_scores:
                    raise ValueError(
                        f"duplicate session ID {session_id} in pathway {pathway.pathway_id!r}"
                    )
                session_scores[session_id] = self._qa_score(
                    reward,
                    f"QA reward for session {session_id} in pathway {pathway.pathway_id!r}",
                )

            normalized = GlobalPathway(
                pathway_id=pathway.pathway_id,
                qa_reward=pathway_qa,
                session_qa_rewards=session_scores,
                conversation_id=str(pathway.conversation_id),
            )
            pathways_by_key[pathway_key] = normalized
            pathways_by_conversation.setdefault(normalized.conversation_id, []).append(
                normalized
            )

        pathway_decisions: list[PolicyDecision] = []
        pathway_identity: dict[str, tuple[str, str]] = {}
        for conversation_id, pathways in pathways_by_conversation.items():
            pathway_candidates = []
            # prior: QA relative to the other pathways of this conversation (0..1),
            # so local rollouts branch from good/median states, not broken ones
            qa_values = [pathway.qa_reward for pathway in pathways]
            qa_low, qa_high = min(qa_values), max(qa_values)
            for pathway in pathways:
                session_scores = list(pathway.session_qa_rewards.values())
                features = (
                    1.0,
                    pathway.qa_reward,
                    sum(session_scores) / len(session_scores),
                    min(session_scores),
                    max(session_scores),
                )
                pathway_key = self._pathway_key(
                    pathway.conversation_id,
                    pathway.pathway_id,
                )
                relative_qa = (
                    (pathway.qa_reward - qa_low) / (qa_high - qa_low)
                    if qa_high > qa_low
                    else 0.5
                )
                pathway_candidates.append((pathway_key, features, relative_qa))
                pathway_identity[pathway_key] = (
                    pathway.conversation_id,
                    pathway.pathway_id,
                )

            decisions = self.selector.pathway_policy.select(
                pathway_candidates,
                budget=self.max_pathways,
                rng=self.rng,
                deterministic=not train_selector,
            )
            pathway_decisions.extend(decisions)

        session_decisions: list[PolicyDecision] = []
        local_outcomes: list[LocalOutcome] = []
        session_rewards: dict[str, float] = {}
        pathway_rewards: dict[str, list[float]] = {}
        # 1) Choose all sessions first. Selection only consumes self.rng and the
        #    rollouts never touch it, so the choices are identical to choosing
        #    each session right before its rollout.
        requests = []  # (pathway_decision, pathway_key, pathway, decision, session_id)
        for pathway_decision in pathway_decisions:
            pathway_key = pathway_decision.candidate_id
            pathway = pathways_by_key[pathway_key]
            sibling_pathways = pathways_by_conversation[pathway.conversation_id]
            session_candidates = self._session_candidates(
                pathway,
                sibling_pathways,
                pathway_key,
            )
            decisions = self.selector.session_policy.select(
                session_candidates,
                budget=self.max_sessions_per_pathway,
                rng=self.rng,
                deterministic=not train_selector,
            )
            session_decisions.extend(decisions)
            for decision in decisions:
                session_id = int(decision.candidate_id.rsplit("::", 1)[1])
                requests.append(
                    (pathway_decision, pathway_key, pathway, decision, session_id)
                )

        # 2) Run the local rollouts, all at once when a batch runner is given.
        if local_rollout_batch is not None and requests:
            results = list(
                local_rollout_batch([(r[2], r[4]) for r in requests])
            )
            if len(results) != len(requests):
                raise ValueError("local_rollout_batch returned a wrong number of results")
        else:
            results = [local_rollout(r[2], r[4]) for r in requests]

        # 3) Score them in the original order.
        for (pathway_decision, pathway_key, pathway, decision, session_id), result in zip(
            requests, results
        ):
            session_qa = float(pathway.session_qa_rewards[session_id])

            local_qa = self._qa_score(result.qa_reward, "local QA reward")
            update_reward = self._finite(
                result.qa_grounded_update_reward,
                "QA-grounded update reward",
            )
            qa_improvement = local_qa - session_qa
            terminal_qa_improvement = None
            if result.terminal_qa_reward is not None:
                terminal_qa = self._qa_score(
                    result.terminal_qa_reward,
                    "local terminal QA reward",
                )
                terminal_qa_improvement = terminal_qa - pathway.qa_reward
                # local session QA dominates; terminal QA adds the
                # downstream effect on later sessions
                selector_qa_improvement = (
                    self.local_qa_weight * qa_improvement
                    + (1.0 - self.local_qa_weight) * terminal_qa_improvement
                )
            else:
                selector_qa_improvement = qa_improvement
            selector_reward = (
                selector_qa_improvement
                + self.update_preference_weight * update_reward
            )
            session_rewards[decision.candidate_id] = selector_reward
            pathway_rewards.setdefault(pathway_key, []).append(
                selector_reward
            )
            local_outcomes.append(
                LocalOutcome(
                    conversation_id=pathway.conversation_id,
                    pathway_id=pathway.pathway_id,
                    session_id=session_id,
                    global_qa_reward=session_qa,
                    local_qa_reward=local_qa,
                    qa_improvement=qa_improvement,
                    terminal_qa_improvement=terminal_qa_improvement,
                    update_reward=update_reward,
                    selector_reward=selector_reward,
                    pathway_rank=pathway_decision.rank,
                    session_rank=decision.rank,
                    pathway_log_probability=pathway_decision.log_probability,
                    session_log_probability=decision.log_probability,
                    metadata=result.metadata,
                )
            )

        if train_selector:
            self.selector.session_policy.update(session_decisions, session_rewards)
            pathway_reward_map = {
                pathway_id: sum(rewards) / len(rewards)
                for pathway_id, rewards in pathway_rewards.items()
            }
            # A selected pathway without a selected session gets a neutral return.
            for decision in pathway_decisions:
                pathway_reward_map.setdefault(decision.candidate_id, 0.0)
            self.selector.pathway_policy.update(
                pathway_decisions,
                pathway_reward_map,
            )

        mean_global = sum(pathway.qa_reward for pathway in global_pathways) / len(
            global_pathways
        )
        mean_improvement = (
            sum(outcome.qa_improvement for outcome in local_outcomes)
            / len(local_outcomes)
            if local_outcomes
            else 0.0
        )
        return PipelineIterationResult(
            selected_pathways=tuple(
                pathway_identity[decision.candidate_id]
                for decision in pathway_decisions
            ),
            selected_sessions=tuple(
                (
                    outcome.conversation_id,
                    outcome.pathway_id,
                    outcome.session_id,
                )
                for outcome in local_outcomes
            ),
            pathway_decisions=tuple(pathway_decisions),
            session_decisions=tuple(session_decisions),
            local_outcomes=tuple(local_outcomes),
            mean_global_qa_reward=mean_global,
            mean_local_qa_improvement=mean_improvement,
        )

    def _session_candidates(
        self,
        pathway: GlobalPathway,
        sibling_pathways: Sequence[GlobalPathway],
        pathway_key: str,
    ) -> list[tuple[str, tuple[float, ...]]]:
        scores_by_session: dict[int, list[float]] = {}
        for sibling in sibling_pathways:
            for session_id, score in sibling.session_qa_rewards.items():
                scores_by_session.setdefault(session_id, []).append(float(score))

        session_ids = sorted(pathway.session_qa_rewards)
        first_id = session_ids[0]
        span = max(session_ids[-1] - first_id, 1)
        candidates = []
        for session_id in session_ids:
            comparable = scores_by_session[session_id]
            mean_score = sum(comparable) / len(comparable)
            variance = sum((score - mean_score) ** 2 for score in comparable) / len(
                comparable
            )
            std_score = math.sqrt(variance)
            features = (
                1.0,
                float(pathway.session_qa_rewards[session_id]),
                mean_score,
                std_score,
                (session_id - first_id) / span,
            )
            candidate_id = f"{pathway_key}::{session_id}"
            candidates.append(
                (candidate_id, features, self.session_learnability(mean_score, std_score))
            )
        return candidates

    @staticmethod
    def session_learnability(mean_score: float, std_score: float) -> float:
        """Prior for local-rollout session choice, in [0, 2].

        Sessions every pathway already solves (p ~ 1) or that no rollout can fix
        (p ~ 0) give no learning signal; prefer uncertain ones: 4 p (1 - p) peaks
        at p = 0.5, and 2 * std rewards disagreement across pathways (QA in [0, 1]
        so std <= 0.5). Both terms are scaled to [0, 1].
        """
        p = min(max(mean_score, 0.0), 1.0)
        return 4.0 * p * (1.0 - p) + 2.0 * min(std_score, 0.5)

    @staticmethod
    def _pathway_key(conversation_id: str, pathway_id: str) -> str:
        return f"{len(conversation_id)}:{conversation_id}{pathway_id}"

    @staticmethod
    def _qa_score(value: float, description: str) -> float:
        score = float(value)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"{description} must be a finite QA score in [0, 1]")
        return score

    @staticmethod
    def _finite(value: float, description: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{description} must be finite")
        return result
