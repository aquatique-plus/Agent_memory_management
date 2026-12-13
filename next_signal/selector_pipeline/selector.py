from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


@dataclass(frozen=True)
class PolicyDecision:
    candidate_id: str
    features: tuple[float, ...]
    probability: float
    log_probability: float
    log_probability_gradient: tuple[float, ...]
    rank: int


class LinearSoftmaxPolicy:
    """Interpretable Plackett-Luce policy with online REINFORCE updates.

    Score of a candidate = prior_scale * prior + weights . features.
    ``prior`` is a fixed heuristic (e.g. session learnability) supplied with the
    candidate; ``weights`` are learned on top of it. The sampling distribution is
    a mixture (1 - exploration) * softmax(score) + exploration * uniform, and the
    REINFORCE gradient is the exact gradient of log(mixture probability).
    """

    def __init__(
        self,
        feature_size: int,
        learning_rate: float = 0.01,
        baseline_momentum: float = 0.9,
        prior_scale: float = 0.0,
        exploration: float = 0.0,
        normalize_advantage: bool = False,
    ) -> None:
        if feature_size <= 0:
            raise ValueError("feature_size must be positive")
        if learning_rate <= 0 or not math.isfinite(learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if not 0 <= baseline_momentum < 1:
            raise ValueError("baseline_momentum must be in [0, 1)")

        self.feature_size = feature_size
        self.learning_rate = learning_rate
        self.baseline_momentum = baseline_momentum
        self.weights = [0.0] * feature_size
        self.baseline = 0.0
        self.baseline_initialized = False
        # Advantage normalization: (reward - baseline) / running std, clipped.
        # Raw selector rewards are ~±0.05, so without it lr * advantage * grad
        # moves the weights by ~1e-4 per step against a prior of scale ~3.
        self.normalize_advantage = bool(normalize_advantage)
        self.reward_var = 0.0
        self.min_advantage_std = 0.01
        self.advantage_clip = 3.0
        self.prior_scale = 0.0
        self.exploration = 0.0
        self.set_prior(prior_scale, exploration)

    def set_prior(self, prior_scale: float, exploration: float) -> None:
        if not math.isfinite(prior_scale) or prior_scale < 0:
            raise ValueError("prior_scale must be finite and non-negative")
        if not 0.0 <= exploration < 1.0:
            raise ValueError("exploration must be in [0, 1)")
        self.prior_scale = float(prior_scale)
        self.exploration = float(exploration)

    def select(
        self,
        candidates: Sequence[tuple],
        budget: int,
        rng: random.Random,
        deterministic: bool = False,
    ) -> list[PolicyDecision]:
        """candidates: (candidate_id, features) or (candidate_id, features, prior)."""
        if budget < 0:
            raise ValueError("budget cannot be negative")

        prepared = []
        seen_ids: set[str] = set()
        for candidate in candidates:
            candidate_id, raw_features = candidate[0], candidate[1]
            prior = float(candidate[2]) if len(candidate) > 2 else 0.0
            if not math.isfinite(prior):
                raise ValueError(f"non-finite prior for {candidate_id!r}")
            if candidate_id in seen_ids:
                raise ValueError(f"duplicate candidate_id: {candidate_id!r}")
            seen_ids.add(candidate_id)
            prepared.append(
                (candidate_id, self._validate_features(raw_features), prior)
            )

        selected: list[PolicyDecision] = []
        remaining = list(prepared)
        for rank in range(1, min(budget, len(remaining)) + 1):
            logits = [self._score(features, prior) for _, features, prior in remaining]
            softmax = self._softmax(logits)
            count = len(remaining)
            probabilities = [
                (1.0 - self.exploration) * value + self.exploration / count
                for value in softmax
            ]
            if deterministic:
                selected_index = max(
                    range(count),
                    key=lambda index: (logits[index], remaining[index][0]),
                )
            else:
                selected_index = self._sample_index(probabilities, rng)

            # d log pi_i / d w for pi = (1-eps) * softmax + eps / N over the
            # remaining choice set: (1-eps) * s_i * (f_i - E_s[f]) / pi_i
            expected_features = [
                sum(
                    weight * candidate_features[index]
                    for weight, (_, candidate_features, _) in zip(softmax, remaining)
                )
                for index in range(self.feature_size)
            ]
            candidate_id, features, _prior = remaining.pop(selected_index)
            probability = probabilities[selected_index]
            factor = (1.0 - self.exploration) * softmax[selected_index] / max(
                probability, 1e-300
            )
            gradient = tuple(
                factor * (selected_feature - expected)
                for selected_feature, expected in zip(features, expected_features)
            )
            selected.append(
                PolicyDecision(
                    candidate_id=candidate_id,
                    features=features,
                    probability=probability,
                    log_probability=math.log(max(probability, 1e-300)),
                    log_probability_gradient=gradient,
                    rank=rank,
                )
            )

        return selected

    def update(
        self,
        decisions: Sequence[PolicyDecision],
        rewards: Mapping[str, float],
    ) -> None:
        if not decisions:
            return

        observed_rewards = []
        for decision in decisions:
            if decision.candidate_id not in rewards:
                raise KeyError(f"missing reward for {decision.candidate_id!r}")
            reward = float(rewards[decision.candidate_id])
            if not math.isfinite(reward):
                raise ValueError(f"non-finite reward for {decision.candidate_id!r}")
            observed_rewards.append(reward)
        mean_reward = sum(observed_rewards) / len(observed_rewards)

        if self.normalize_advantage and not self.baseline_initialized:
            # first update: baseline/variance from this batch, so the first
            # advantages are centred instead of all equal to the raw reward
            self.baseline = mean_reward
            self.reward_var = sum((r - mean_reward) ** 2 for r in observed_rewards) / len(
                observed_rewards
            )
            self.baseline_initialized = True

        baseline = self.baseline if self.baseline_initialized else 0.0
        std = max(math.sqrt(self.reward_var), self.min_advantage_std)
        gradients = [0.0] * self.feature_size
        for decision, reward in zip(decisions, observed_rewards):
            advantage = reward - baseline
            if self.normalize_advantage:
                advantage = max(-self.advantage_clip, min(self.advantage_clip, advantage / std))
            for index, value in enumerate(decision.log_probability_gradient):
                gradients[index] += advantage * value

        scale = self.learning_rate / len(decisions)
        self.weights = [
            weight + scale * gradient
            for weight, gradient in zip(self.weights, gradients)
        ]

        if self.baseline_initialized:
            momentum = self.baseline_momentum
            batch_var = sum((r - baseline) ** 2 for r in observed_rewards) / len(observed_rewards)
            self.reward_var = momentum * self.reward_var + (1.0 - momentum) * batch_var
            self.baseline = momentum * self.baseline + (1.0 - momentum) * mean_reward
        else:
            self.baseline = mean_reward
            self.baseline_initialized = True

    def state_dict(self) -> dict:
        return {
            "feature_size": self.feature_size,
            "learning_rate": self.learning_rate,
            "baseline_momentum": self.baseline_momentum,
            "prior_scale": self.prior_scale,
            "exploration": self.exploration,
            "weights": self.weights,
            "baseline": self.baseline,
            "baseline_initialized": self.baseline_initialized,
            "normalize_advantage": self.normalize_advantage,
            "reward_var": self.reward_var,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping) -> LinearSoftmaxPolicy:
        policy = cls(
            feature_size=int(state["feature_size"]),
            learning_rate=float(state["learning_rate"]),
            baseline_momentum=float(state["baseline_momentum"]),
            prior_scale=float(state.get("prior_scale", 0.0)),
            exploration=float(state.get("exploration", 0.0)),
        )
        weights = [float(value) for value in state["weights"]]
        if len(weights) != policy.feature_size:
            raise ValueError("checkpoint weight count does not match feature_size")
        if not all(math.isfinite(value) for value in weights):
            raise ValueError("checkpoint contains non-finite weights")
        policy.weights = weights
        policy.baseline = float(state["baseline"])
        policy.baseline_initialized = bool(state["baseline_initialized"])
        policy.normalize_advantage = bool(state.get("normalize_advantage", False))
        policy.reward_var = float(state.get("reward_var", 0.0))
        if not math.isfinite(policy.reward_var) or policy.reward_var < 0:
            raise ValueError("checkpoint contains an invalid reward_var")
        if not math.isfinite(policy.baseline):
            raise ValueError("checkpoint contains a non-finite baseline")
        return policy

    def _validate_features(self, features: Sequence[float]) -> tuple[float, ...]:
        result = tuple(float(value) for value in features)
        if len(result) != self.feature_size:
            raise ValueError(
                f"expected {self.feature_size} features, received {len(result)}"
            )
        if not all(math.isfinite(value) for value in result):
            raise ValueError("features must all be finite")
        return result

    def _score(self, features: Sequence[float], prior: float) -> float:
        return self.prior_scale * prior + self._dot(self.weights, features)

    @staticmethod
    def _dot(left: Sequence[float], right: Sequence[float]) -> float:
        return sum(a * b for a, b in zip(left, right))

    @staticmethod
    def _softmax(logits: Sequence[float]) -> list[float]:
        if not logits:
            return []
        maximum = max(logits)
        exponentials = [math.exp(value - maximum) for value in logits]
        total = sum(exponentials)
        return [value / total for value in exponentials]

    @staticmethod
    def _sample_index(probabilities: Sequence[float], rng: random.Random) -> int:
        threshold = rng.random()
        cumulative = 0.0
        for index, probability in enumerate(probabilities):
            cumulative += probability
            if threshold <= cumulative:
                return index
        return len(probabilities) - 1


class HierarchicalSelector:
    """Pathway policy then session policy.

    learnability_prior=True (selector Stage 2 default): the heuristic lives in the
    candidates' prior scores (pathway: relative QA; session: learnability), and
    the learned weights start at zero and only learn corrections on top of it.
    learnability_prior=False keeps the original hand-set initial weights.
    """

    def __init__(
        self,
        pathway_policy: LinearSoftmaxPolicy | None = None,
        session_policy: LinearSoftmaxPolicy | None = None,
        learnability_prior: bool = False,
    ) -> None:
        self.pathway_policy = pathway_policy or LinearSoftmaxPolicy(
            feature_size=5,
            learning_rate=0.05,
        )
        self.session_policy = session_policy or LinearSoftmaxPolicy(
            feature_size=5,
            learning_rate=0.05,
        )
        if not learnability_prior:
            if pathway_policy is None:
                self.pathway_policy.weights = [0.0, 2.0, 0.0, 0.0, 0.0]
            if session_policy is None:
                self.session_policy.weights = [0.0, -2.0, 0.0, 1.0, 0.0]

    def save(self, path: str | Path) -> None:
        state = {
            "format_version": 2,
            "pathway_policy": self.pathway_policy.state_dict(),
            "session_policy": self.session_policy.state_dict(),
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> HierarchicalSelector:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state.get("format_version") != 2:
            raise ValueError(
                f"unsupported selector checkpoint version: {state.get('format_version')}"
            )
        return cls(
            pathway_policy=LinearSoftmaxPolicy.from_state_dict(
                state["pathway_policy"]
            ),
            session_policy=LinearSoftmaxPolicy.from_state_dict(
                state["session_policy"]
            ),
        )
