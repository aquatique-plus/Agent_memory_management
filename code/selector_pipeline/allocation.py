"""Which sessions get local rollouts: one interface for every comparison arm.

    p(session) = (1 - exploration) * softmax(score / temperature) + exploration / N

sampled without replacement inside each conversation. mode="random" keeps every
score at 0, i.e. uniform. mode="v" scores by V, mode="vu" by V + U (see signals.py):

    score = z(V) * n / (n + 1) + z(U without position)        z inside a conversation

V is a moving average over the iterations, n its number of measurements. Sessions with
too few questions for V, or without a measurement, get the average (0).

mode="lp" scores by learning progress instead of V:

    score = z(G) * m / (m + 1) + z(U without position) * u_weight / (1 + n)
            + explore * sqrt(ln(N + 1) / (n + 1))

G  gain of a session after a reroll: its own questions' F1 on the global pathways at
   the next iteration minus this iteration, minus the same change of the sessions of
   the conversation that were NOT rerolled (observe_global). Moving average, m gains.
n  times the session was rerolled, N all rerolls in the conversation (UCB bonus:
   sessions rerolled rarely get a chance again). U is only a prior: it fades with n.

mode="ts" (Thompson sampling on the same gains, with shrinkage; no U):

    true benefit of rerolling s ~ N(mu0, tau^2) a priori,  mu0 = kappa * z(p(1-p)) in the conversation
    each gain g_i of s ~ N(benefit, sigma^2)   (sigma: spread of the not-rerolled sessions' changes)
    posterior with older gains down-weighted by `discount` per newer gain; draw one benefit per
    session from its posterior and take the largest. Few or noisy gains stay close to the prior,
    so one lucky gain does not decide (winner's curse); p = current score of s.

mode="signal" (learning-signal size, as in SEC / DUMP: immediate, no waiting for the next
iteration's scores):

    score = mean of the last `signal_window` reroll signals of s / mean signal in the conversation
            + explore * sqrt(ln(N + 1) / (n + 1))

signal of a reroll = standard deviation of the raw branch rewards of its group (observe_signal).
The GRPO gradient of the group scales with it (normalized advantages hide it, so the raw rewards
are used); a group whose branches all score the same gives no gradient. n, N as in mode "lp".

In the modes random/v/vu/lp/signal every session is drawn once before any is drawn twice.
Gains are measured in every mode (logging), but only mode "lp" scores by them.

State is keyed by (conversation, session), never by session number alone.
No torch / verl imports, so it can be tested on its own.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .signals import remove_position, z_scores

MODES = ("random", "v", "vu", "lp", "ts", "signal")


@dataclass(frozen=True)
class Choice:
    conversation_id: str
    session_id: int
    probability: float  # probability of this draw, given the earlier draws
    score: float
    rank: int
    v_part: float = 0.0  # V in modes v / vu, the gain G in mode lp
    u_part: float = 0.0
    first_visit: bool = False
    explore_part: float = 0.0


class SessionAllocator:
    def __init__(
        self,
        mode: str = "random",
        sessions_per_conversation: int = 4,
        exploration: float = 0.2,
        temperature: float = 1.0,
        seed: int = 0,
        v_momentum: float = 0.5,
        gain_momentum: float = 0.5,
        u_weight: float = 1.0,
        explore: float = 0.5,
        ts_prior_sd: float = 0.015,
        ts_discount: float = 0.85,
        ts_learnability: float = 0.003,
        ts_noise_sd: float = 0.06,
        signal_window: int = 3,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"allocation mode must be one of {MODES}, got {mode!r}")
        if not 0.0 <= v_momentum < 1.0:
            raise ValueError("v_momentum must be in [0, 1)")
        if sessions_per_conversation < 1:
            raise ValueError("sessions_per_conversation must be >= 1")
        if not 0.0 <= exploration <= 1.0:
            raise ValueError("exploration must be in [0, 1]")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not 0.0 <= gain_momentum < 1.0:
            raise ValueError("gain_momentum must be in [0, 1)")
        if u_weight < 0 or explore < 0:
            raise ValueError("u_weight and explore must be >= 0")
        self.mode = mode
        self.sessions_per_conversation = int(sessions_per_conversation)
        self.exploration = float(exploration)
        self.temperature = float(temperature)
        self.rng = random.Random(seed)
        self.v_momentum = float(v_momentum)
        self.v: Dict[Tuple[str, int], float] = {}
        self.v_counts: Dict[Tuple[str, int], int] = {}
        self.u: Dict[Tuple[str, int], float] = {}
        self.counts: Dict[Tuple[str, int], int] = {}
        self.gain_momentum = float(gain_momentum)
        self.u_weight = float(u_weight)
        self.explore = float(explore)
        self.gain: Dict[Tuple[str, int], float] = {}
        self.gain_counts: Dict[Tuple[str, int], int] = {}
        self.last_scores: Dict[Tuple[str, int], float] = {}
        self.pending: List[Tuple[str, int]] = []
        if ts_prior_sd <= 0 or ts_noise_sd <= 0 or not 0.0 < ts_discount <= 1.0:
            raise ValueError("ts_prior_sd, ts_noise_sd > 0 and ts_discount in (0, 1] required")
        self.ts_prior_sd = float(ts_prior_sd)
        self.ts_discount = float(ts_discount)
        self.ts_learnability = float(ts_learnability)
        self.ts_noise_sd = float(ts_noise_sd)
        self.gain_hist: Dict[Tuple[str, int], List[float]] = {}
        self.noise_ss = 0.0  # sum of squared deviations of not-rerolled changes
        self.noise_n = 0
        if signal_window < 1:
            raise ValueError("signal_window must be >= 1")
        self.signal_window = int(signal_window)
        self.signal_hist: Dict[Tuple[str, int], List[float]] = {}

    def observe_global(self, scores: Mapping[Tuple[str, int], float]) -> Dict[Tuple[str, int], float]:
        """Per-session F1 of this iteration's global pathways, (conversation, session) -> F1.

        Turns the rerolls of the previous iteration into gains and returns them.
        Call once per iteration, before select().
        """
        scores = {(str(c), int(s)): float(x) for (c, s), x in scores.items()}
        for x in scores.values():
            if not math.isfinite(x):
                raise ValueError("global session scores must be finite")
        gains: Dict[Tuple[str, int], float] = {}
        if self.last_scores and self.pending:
            delta = {k: scores[k] - self.last_scores[k] for k in scores if k in self.last_scores}
            chosen = set(self.pending)
            for conversation_id in sorted({c for c, _ in chosen}):
                rest = [d for (c, s), d in delta.items() if c == conversation_id and (c, s) not in chosen]
                if not rest:
                    continue  # every session was rerolled: no reference
                base = math.fsum(rest) / len(rest)
                if len(rest) > 1:
                    self.noise_ss += math.fsum((d - base) ** 2 for d in rest)
                    self.noise_n += len(rest) - 1
                for key in sorted(k for k in chosen if k[0] == conversation_id and k in delta):
                    gains[key] = delta[key] - base
        for key, g in gains.items():
            old = self.gain.get(key)
            self.gain[key] = g if old is None else self.gain_momentum * old + (1 - self.gain_momentum) * g
            self.gain_counts[key] = self.gain_counts.get(key, 0) + 1
            self.gain_hist.setdefault(key, []).append(g)
        self.last_scores = scores
        self.pending = []
        return gains

    def observe_v(self, conversation_id: str, session_id: int, value: Optional[float]) -> None:
        if value is None:
            return
        if not math.isfinite(value):
            raise ValueError("V must be finite")
        key = (str(conversation_id), int(session_id))
        old = self.v.get(key)
        self.v[key] = value if old is None else self.v_momentum * old + (1 - self.v_momentum) * value
        self.v_counts[key] = self.v_counts.get(key, 0) + 1

    def observe_signal(self, conversation_id: str, session_id: int, branch_rewards: Sequence[float]) -> float:
        """Learning signal of one reroll group: std of its raw branch rewards. Logged in every mode."""
        values = [float(x) for x in branch_rewards]
        if not values or not all(math.isfinite(x) for x in values):
            raise ValueError("branch rewards must be finite and non-empty")
        mean = math.fsum(values) / len(values)
        signal = math.sqrt(math.fsum((x - mean) ** 2 for x in values) / len(values))
        self.signal_hist.setdefault((str(conversation_id), int(session_id)), []).append(signal)
        return signal

    def _signal_parts(self, conversation_id: str) -> Dict[int, Tuple[float, float, float]]:
        """session -> (relative signal, 0, exploration bonus)."""
        recent = {
            s: math.fsum(v[-self.signal_window:]) / len(v[-self.signal_window:])
            for (c, s), v in self.signal_hist.items() if c == conversation_id and v
        }
        scale = math.fsum(recent.values()) / len(recent) if recent else 0.0
        total = sum(n for (c, _), n in self.counts.items() if c == conversation_id)
        sessions = set(recent) | {s for c, s in self.counts if c == conversation_id}
        parts = {}
        for s in sessions:
            n = self.counts.get((conversation_id, s), 0)
            parts[s] = (
                recent.get(s, 0.0) / scale if scale > 0 else 0.0,
                0.0,
                self.explore * math.sqrt(math.log(total + 1) / (n + 1)),
            )
        return parts

    def set_u(self, u: Mapping[Tuple[str, int], float]) -> None:
        """Raw update shares; stored with the position trend removed."""
        self.u = remove_position({(str(c), int(s)): float(x) for (c, s), x in u.items()})

    def score_parts(self, conversation_id: str) -> Dict[int, Tuple[float, float]]:
        """session -> (V part, U part) of the score, 0 = average."""
        if self.mode == "random":
            return {}
        if self.mode == "lp":
            return self._lp_parts(conversation_id)
        if self.mode == "ts":
            return self._ts_parts(conversation_id)
        if self.mode == "signal":
            return self._signal_parts(conversation_id)
        # square root: V is a variance, its size in F1 is the standard deviation
        v = z_scores({
            s: math.copysign(math.sqrt(abs(x)), x) for (c, s), x in self.v.items() if c == conversation_id
        })
        parts = {
            s: (z * self.v_counts[(conversation_id, s)] / (self.v_counts[(conversation_id, s)] + 1), 0.0)
            for s, z in v.items()
        }
        if self.mode == "vu":
            if not self.u:
                raise ValueError("mode 'vu' needs set_u() first")
            for s, z in z_scores({s: x for (c, s), x in self.u.items() if c == conversation_id}).items():
                parts[s] = (parts.get(s, (0.0, 0.0))[0], z)
        return parts

    def _lp_parts(self, conversation_id: str) -> Dict[int, Tuple[float, float, float]]:
        sessions = {s for c, s in self.u if c == conversation_id}
        sessions |= {s for c, s in self.counts if c == conversation_id}
        sessions |= {s for c, s in self.last_scores if c == conversation_id}
        g = z_scores({s: x for (c, s), x in self.gain.items() if c == conversation_id})
        u = z_scores({s: x for (c, s), x in self.u.items() if c == conversation_id})
        total = sum(n for (c, _), n in self.counts.items() if c == conversation_id)
        parts = {}
        for s in sessions:
            m = self.gain_counts.get((conversation_id, s), 0)
            n = self.counts.get((conversation_id, s), 0)
            parts[s] = (
                g.get(s, 0.0) * m / (m + 1),
                u.get(s, 0.0) * self.u_weight / (1 + n),
                self.explore * math.sqrt(math.log(total + 1) / (n + 1)),
            )
        return parts

    def noise_sd(self) -> float:
        return math.sqrt(self.noise_ss / self.noise_n) if self.noise_n >= 10 else self.ts_noise_sd

    def _ts_parts(self, conversation_id: str) -> Dict[int, Tuple[float, float, float]]:
        """session -> (posterior mean, prior mean, posterior sd) of the benefit of a reroll."""
        sessions = {s for c, s in self.last_scores if c == conversation_id}
        sessions |= {s for c, s in self.counts if c == conversation_id}
        learn = z_scores({
            s: x * (1 - x) for (c, s), x in self.last_scores.items() if c == conversation_id
        })
        sigma2 = self.noise_sd() ** 2
        tau2 = self.ts_prior_sd ** 2
        parts = {}
        for s in sessions:
            mu0 = self.ts_learnability * learn.get(s, 0.0)
            hist = self.gain_hist.get((conversation_id, s), [])
            weights = [self.ts_discount ** (len(hist) - 1 - i) for i in range(len(hist))]
            precision = 1 / tau2 + sum(weights) / sigma2
            mean = (mu0 / tau2 + sum(w * g for w, g in zip(weights, hist)) / sigma2) / precision
            parts[s] = (mean, mu0, math.sqrt(1 / precision))
        return parts

    def probabilities(self, scores: Sequence[float]) -> List[float]:
        n = len(scores)
        if n == 0:
            return []
        top = max(scores)
        weights = [math.exp((s - top) / self.temperature) for s in scores]
        total = sum(weights)
        return [
            (1.0 - self.exploration) * w / total + self.exploration / n for w in weights
        ]

    def select(self, sessions: Mapping[str, Sequence[int]]) -> List[Choice]:
        """sessions: conversation -> available session ids."""
        choices: List[Choice] = []
        for conversation_id in sorted(sessions):
            remaining = sorted({int(s) for s in sessions[conversation_id]})
            budget = min(self.sessions_per_conversation, len(remaining))
            parts = self.score_parts(conversation_id)
            if self.mode == "ts":
                # one posterior draw per session, take the largest `budget`
                draws = {}
                for s in remaining:
                    mean, mu0, sd = parts.get(s, (0.0, 0.0, self.ts_prior_sd))
                    draws[s] = mean + sd * self.rng.gauss(0.0, 1.0)
                for rank, s in enumerate(sorted(remaining, key=lambda x: -draws[x])[:budget], 1):
                    mean, mu0, sd = parts.get(s, (0.0, 0.0, self.ts_prior_sd))
                    choices.append(Choice(
                        conversation_id, s, 0.0, draws[s], rank, mean, mu0,
                        not self.counts.get((conversation_id, s)), sd,
                    ))
                budget = 0  # done for this conversation
            for rank in range(1, budget + 1):
                pool = remaining
                if self.mode != "random":
                    unseen = [s for s in remaining if not self.counts.get((conversation_id, s))]
                    pool = unseen or remaining
                scores = [sum(parts.get(s, (0.0, 0.0))) for s in pool]
                probs = self.probabilities(scores)
                index = self._draw(probs)
                session_id = pool[index]
                remaining.remove(session_id)
                v_part, u_part, explore_part = (tuple(parts.get(session_id, ())) + (0.0, 0.0, 0.0))[:3]
                choices.append(Choice(
                    conversation_id, session_id, probs[index], scores[index], rank, v_part, u_part,
                    not self.counts.get((conversation_id, session_id)), explore_part,
                ))
            # counts change only after the whole conversation is drawn: the UCB bonus
            # of the later draws must not depend on the earlier draws of this iteration
            for c in choices:
                if c.conversation_id == conversation_id:
                    key = (conversation_id, c.session_id)
                    self.counts[key] = self.counts.get(key, 0) + 1
                    self.pending.append(key)
        return choices

    def choose_pathway(self, pathway_ids: Sequence[str]) -> str:
        """Start point of the local rollouts: uniform over the global pathways."""
        if not pathway_ids:
            raise ValueError("no global pathway to branch from")
        return self.rng.choice(sorted(pathway_ids))

    def _draw(self, probs: Sequence[float]) -> int:
        threshold = self.rng.random() * sum(probs)
        cumulative = 0.0
        for index, p in enumerate(probs):
            cumulative += p
            if threshold < cumulative:
                return index
        return len(probs) - 1

    # ---- checkpoint -------------------------------------------------------
    def state_dict(self) -> dict:
        version, internal, gauss = self.rng.getstate()
        return {
            "format": "session_allocator_v2",
            "mode": self.mode,
            "gain": [[c, s, v] for (c, s), v in sorted(self.gain.items())],
            "gain_counts": [[c, s, v] for (c, s), v in sorted(self.gain_counts.items())],
            "last_scores": [[c, s, v] for (c, s), v in sorted(self.last_scores.items())],
            "pending": [[c, s] for c, s in self.pending],
            "gain_hist": [[c, s, v] for (c, s), v in sorted(self.gain_hist.items())],
            "noise": [self.noise_ss, self.noise_n],
            "signal_hist": [[c, s, v] for (c, s), v in sorted(self.signal_hist.items())],
            "v": [[c, s, v] for (c, s), v in sorted(self.v.items())],
            "v_counts": [[c, s, v] for (c, s), v in sorted(self.v_counts.items())],
            "u": [[c, s, v] for (c, s), v in sorted(self.u.items())],
            "counts": [[c, s, v] for (c, s), v in sorted(self.counts.items())],
            "rng": [version, list(internal), gauss],
        }

    def load_state_dict(self, state: Mapping) -> None:
        if state.get("format") not in ("session_allocator_v1", "session_allocator_v2"):
            raise ValueError("not a session allocator checkpoint")
        if state["mode"] != self.mode:
            raise ValueError(
                f"checkpoint is for mode {state['mode']!r}, config asks for {self.mode!r}"
            )
        self.v = {(c, int(s)): float(v) for c, s, v in state.get("v", [])}
        self.v_counts = {(c, int(s)): int(v) for c, s, v in state.get("v_counts", [])}
        self.u = {(c, int(s)): float(v) for c, s, v in state.get("u", [])}
        self.counts = {(c, int(s)): int(v) for c, s, v in state["counts"]}
        self.gain = {(c, int(s)): float(v) for c, s, v in state.get("gain", [])}
        self.gain_counts = {(c, int(s)): int(v) for c, s, v in state.get("gain_counts", [])}
        self.last_scores = {(c, int(s)): float(v) for c, s, v in state.get("last_scores", [])}
        self.pending = [(c, int(s)) for c, s in state.get("pending", [])]
        self.gain_hist = {(c, int(s)): [float(x) for x in v] for c, s, v in state.get("gain_hist", [])}
        self.noise_ss, self.noise_n = (float(state.get("noise", [0.0, 0])[0]), int(state.get("noise", [0.0, 0])[1]))
        self.signal_hist = {(c, int(s)): [float(x) for x in v] for c, s, v in state.get("signal_hist", [])}
        version, internal, gauss = state["rng"]
        self.rng.setstate((version, tuple(internal), gauss))

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.state_dict()) + "\n", encoding="utf-8")

    def load(self, path) -> None:
        self.load_state_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def split_scores(rows: Sequence[Mapping], session_id: int) -> Tuple[List[float], List[float]]:
    """(scores of this session's questions, scores of all other questions)."""
    own, other = [], []
    for row in rows:
        (own if session_id in row["sessions"] else other).append(float(row["f1"]))
    return own, other


def branch_reward(own: Sequence[float], other: Sequence[float], session_weight: float) -> float:
    """session_weight * own + (1 - session_weight) * other; an empty part is skipped."""
    if own and other:
        return session_weight * sum(own) / len(own) + (1 - session_weight) * sum(other) / len(other)
    part = own or other
    if not part:
        raise ValueError("a rerolled session has no questions to score")
    return sum(part) / len(part)


def question_matrix(branches: Sequence[Sequence[Mapping]]) -> Dict[str, List[float]]:
    """qa_id -> score of every branch. All branches must answer the same questions."""
    ids = [sorted(row["qa_id"] for row in rows) for rows in branches]
    for i, current in enumerate(ids):
        if len(set(current)) != len(current):
            raise ValueError(f"branch {i} answered a question twice")
        if current != ids[0]:
            raise ValueError("branches were scored on different questions")
    tables = [{row["qa_id"]: float(row["f1"]) for row in rows} for rows in branches]
    return {qa_id: [table[qa_id] for table in tables] for qa_id in ids[0]}


_DIA = re.compile(r"D(\d+):\d+")


def subsample_previous(qa_pairs: Sequence[Mapping], session_id: int, cap: int, key: str) -> List[Mapping]:
    """Questions a reroll of `session_id` answers: all of this session's, at most `cap` of the others.

    "This session's" follows per_session_f1: evidence in the session, or no parsable evidence.
    The sample depends only on `key` (same for all branches of one reroll, so the branches stay
    comparable question by question); order is kept. cap <= 0 keeps everything.
    """
    if cap <= 0:
        return list(qa_pairs)
    own, other = [], []
    for i, q in enumerate(qa_pairs):
        sessions = {int(m.group(1)) for e in (q.get("evidence") or []) for m in [_DIA.fullmatch(str(e))] if m}
        (own if not sessions or session_id in sessions else other).append(i)
    if len(other) <= cap:
        return list(qa_pairs)
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    keep = set(own) | set(random.Random(seed).sample(other, cap))
    return [q for i, q in enumerate(qa_pairs) if i in keep]
