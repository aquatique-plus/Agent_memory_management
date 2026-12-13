# Learnable hierarchical selector

This package lives at the workspace root (`memory-r2/selector_pipeline/`),
outside `src/`. It defines the learnable policy and the Stage 2 integration for
Memory-R2's separated trainer:

- the Stage 1 abstractor produces six fixed abstracts per session;
- Memory-R2 produces global pathways and QA rewards;
- the selector chooses pathways and sessions for local rollout;
- the selector learns from QA improvement;
- optionally, a Memory-R2 backend applies PPO updates to the reasoning/memory-
  operation model using global and selected local trajectories.

`separated_trainer.py` connects the policy to the separated PPO trainer. It
accumulates complete global pathways, selects pathways and sessions, reruns the
selected session from its pre-session snapshot, replays the remaining sessions
in an isolated snapshot namespace, and, when enabled, updates only the reasoning actor.
Abstractor inference uses the Stage 1 model and is deterministic in this mode;
its optimizer is never called.
Abstracts are regenerated deterministically from the frozen Stage 1 model
rather than loaded from a separate precomputed-abstract file.

## Learnable policy

`selector.py` implements two linear softmax policies trained with online
REINFORCE:

1. The pathway policy samples global pathways without replacement. Its inputs
   are overall QA and summary statistics of per-session QA.
2. The session policy samples sessions inside selected pathways. Its inputs
   include the pathway's session QA, the mean and standard deviation for that
   session across global pathways, and normalized session position.

Weights start with an interpretable prior: favor higher-QA pathways and weaker,
more disputed sessions. During training, stochastic sampling provides
exploration. At evaluation/inference, set `train_selector=False` to select by
the learned scores deterministically.

The default selector reward is local-session QA improvement over its global
counterpart. If the backend replays the suffix after the local session and
returns `terminal_qa_reward`, the selector instead uses terminal QA improvement
over the original global pathway. This is the preferred signal for optimizing
the final QA score. If `update_preference_weight` is nonzero, the separated
trainer adds an update-ratio signal only when terminal QA improves; raw update
counts are not rewarded. The trainer config defaults this weight to `0.25`;
set it to `0` for a pure-QA selector objective.

## Expected data

- Each `GlobalPathway` represents one complete global rollout.
- `conversation_id` groups alternative rollouts of the same conversation.
- `session_qa_rewards` uses positive, 1-based session IDs and
  session-attributed, **non-cumulative** QA scores in `[0, 1]`.
- All alternative pathways for a conversation must use comparable QA sets.
- The backend must rerun all six fixed abstract chunks for a chosen session,
  starting from that pathway's snapshot immediately before the session.
- To provide the preferred final-QA signal, the backend should continue from
  the locally rerun session through the remaining sessions before scoring.

If only cumulative QA scores are available, convert them upstream to
session-attributed scores before passing them to the session selector.

## Prepare the Stage 2 LoCoMo data

The checked-in helper code is kept under `selector_pipeline/`; source data and
generated datasets stay under `/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/data/locomo/`.
Run from the workspace root with the project's Python environment:

```bash
/nfs/roberts/project/cpsc4880/cpsc4880_hw627/envs/rema/bin/python selector_pipeline/prepare_locomo16_stage2.py
```

The helper starts from `locomo10.json`, selects the requested 16 sessions for
each of the ten conversations, renumbers both session keys and `D#:turn`
evidence IDs to `1..16`, removes category-5 questions, and removes questions
whose valid evidence references include a session outside the selected set.
Malformed evidence tokens are dropped; valid evidence on the same question is
kept. It then invokes the existing preprocessor with the default
train/validation/test conversation split and writes:

- `processed_stage2/train.parquet` and `val.parquet` for training;
- `processed_stage2/test.parquet` for held-out testing;
- matching JSON files and `locomo16_stage2_renumbered.json` for inspection.

The helper checks the expected QA count on each conversation's final chunk
(train conversations use cumulative QA across chunks), verifies chunk IDs
`1..16`, and checks that all three splits are present.

## Run Stage 2

Enable `trainer.selector_stage2.enabled` in the separated trainer config. Set
`algorithm.switch_agent.model_paths[0]` to the Stage 1 abstractor checkpoint and
`model_paths[1]` to the reasoning/memory-operation model. Keep both
`agent_roles` (`meta_thinking`, `reasoning`) for generation; the Stage 2 loop
updates only `reasoning`. Set `rollout.max_num_turns` to the same value as
`trainer.selector_stage2.abstract_chunks_per_session` (six for the current
setup).

Requirements enforced by the trainer:

- at least two global rollouts per sample;
- `trainer.replay_mix_ratio: 0`;
- sequential, unshuffled session batches;
- `trainer.compression_penalty: 0`;
- `reinforce_plus_plus`, no critic/reference policy/reward model, and no
  `filter_groups`;
- reward output includes `acc` and non-cumulative `per_session_f1`;
- `sample_id` is unique within each chunk batch. Incomplete sampler batches are
  not padded in selector mode.

Model roles in the checked-in configuration (selector and memory manager are
co-trained, `train_reasoning_actor: true`):

| Role | Model | Trained |
|---|---|---|
| fact extractor (`meta_thinking`) | `hf_fixed` | no, inference-only vLLM |
| memory manager (`reasoning`) | `hf_fixed` (same init, separate weights) | yes, PPO |
| answer agent (QA reward, F1) | `gpt-oss-120b` via vLLM server (`ANSWER_*` env) | no |
| LLM judge | `gpt-4o-mini` via OpenAI (`JUDGE_*` env) | no |

`aa_grpo` is the trained answer agent, used only at test time. Rewards for both
the selector and the memory manager mix `local_qa_weight * local session QA +
(1 - local_qa_weight) * terminal QA`; the memory manager additionally gets
`reasoning_update_bonus_weight * update_ratio` when that mixed QA is not below
its baseline (group mean for global rollouts, the global counterpart for local
ones). `bash.sh` starts the gpt-oss answer server in the `rema-gptoss`
environment and then runs the trainer in the standard `rema` environment.
The GPT-OSS environment must also have any trainer dependencies required by
this checkout. In the activated `rema-gptoss` environment, install those
dependencies without replacing the GPT-OSS runtime:

```bash
python -m pip install -r src/requirements-gptoss-trainer.txt
```

The supplemental requirements deliberately do not install or pin PyTorch or
vLLM.

From the workspace root, launch:

```bash
bash bash.sh
```

The selector checkpoint and JSONL metrics are written to the configured paths
after every epoch.

The standalone `selector_pipeline.train` command remains a mockable
orchestration harness; it is not the Memory-R2 launch command.

## Tests

```bash
python3 -m unittest discover -s selector_pipeline/tests -v
```
