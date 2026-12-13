"""Variance-based session selector for LoGo-GRPO local rerollouts.

Each training step walks every session (chunk) of the training conversations once. LoGo-GRPO picks some
sessions, snapshots one rollout's memory right before that session, and re-generates the session
`inner_n` times from that snapshot (local rollout / reroll). This module decides WHICH sessions get a
reroll in the next step.

  disabled (default)  original behaviour: each session is picked independently with
                      probability inner_sampling_fraction
  enabled             keep an EMA of the reward variance inside each session's reroll group and pick the
                      top (k - explore) sessions by that score plus `explore` uniformly random others

A reroll group whose rerolls all scored the same has zero GRPO advantage and contributes no gradient, so
sessions that keep producing such groups are deprioritised.
"""

import random
from collections import defaultdict

import numpy as np


def _to_numpy(x):
    if hasattr(x, 'detach'):  # torch tensor
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


class SessionSelector:

    def __init__(self, rollout_cfg):
        g = rollout_cfg.get
        self.enabled = bool(g('variance_selector', False))
        self.fraction = float(g('inner_sampling_fraction', 0.0))
        self.k = g('inner_select_k', None)              # default: round(fraction * #sessions)
        self.explore = int(g('inner_select_explore', 1))
        self.alpha = float(g('inner_select_ema', 0.3))  # weight of the newest variance in the EMA
        self.new_from = int(g('inner_select_new_from', 0))  # chunk_id > new_from counts as a "new" session
        self.init_new = float(g('inner_select_init_new', 0.25))  # max possible variance of a [0,1] reward
        self.init_old = float(g('inner_select_init_old', 0.05))
        self.rng = random.Random(int(g('inner_select_seed', 0)))

        self.scores = {}  # chunk_id -> EMA of reroll-group reward variance
        self.selected = set()

    # ------------------------------------------------------------------ selection
    def _k_for(self, total_chunks):
        k = self.k if self.k is not None else int(round(self.fraction * total_chunks))
        return max(0, min(int(k), total_chunks))

    def _init_score(self, chunk_id):
        return self.init_new if chunk_id > self.new_from else self.init_old

    def select(self, total_chunks):
        """Decide this step's reroll sessions (chunk_ids). No-op when disabled."""
        if not self.enabled:
            self.selected = set()
            return self.selected
        ids = list(range(1, total_chunks + 1))
        for c in ids:
            self.scores.setdefault(c, self._init_score(c))
        k = self._k_for(total_chunks)
        self.rng.shuffle(ids)  # random tie-break among equal scores
        ranked = sorted(ids, key=lambda c: self.scores[c], reverse=True)
        chosen = ranked[:max(0, k - self.explore)]
        rest = [c for c in ids if c not in chosen]
        chosen += self.rng.sample(rest, min(k - len(chosen), len(rest)))
        self.selected = set(chosen)
        return self.selected

    def should_sample(self, chunk_id):
        """Replaces the original `random.random() < inner_sampling_fraction` coin flip."""
        if not self.enabled:
            return random.random() < self.fraction
        return int(chunk_id) in self.selected

    # ------------------------------------------------------------------ feedback
    def update_from_inner(self, reward_tensor_map, agent_roles, uids, chunk_ids):
        """Feed back one step's reroll results and return logging metrics (logged in both modes).

        reward_tensor_map[f'{role}_turn_level_reward'] is (B, max_turns); a reroll's scalar reward is its
        turn-reward sum averaged over roles. All rerolls from one snapshot share a uid (one group)."""
        per_role = [_to_numpy(reward_tensor_map[f'{r}_turn_level_reward']).sum(axis=-1) for r in agent_roles]
        rewards = np.mean(per_role, axis=0)

        groups = defaultdict(list)
        group_chunk = {}
        for u, c, r in zip(uids, chunk_ids, rewards):
            groups[u].append(float(r))
            group_chunk[u] = int(c)

        var_by_chunk = defaultdict(list)
        n_zero = 0
        for u, rs in groups.items():
            v = float(np.var(rs)) if len(rs) > 1 else 0.0
            n_zero += v < 1e-8
            var_by_chunk[group_chunk[u]].append(v)

        if self.enabled:
            for c, vs in var_by_chunk.items():
                old = self.scores.get(c, self._init_score(c))
                self.scores[c] = (1 - self.alpha) * old + self.alpha * float(np.mean(vs))

        all_vars = [v for vs in var_by_chunk.values() for v in vs]
        metrics = {
            'selector/num_groups': len(groups),
            'selector/zero_var_group_frac': n_zero / max(len(groups), 1),
            'selector/mean_group_var': float(np.mean(all_vars)) if all_vars else 0.0,
            'selector/num_sessions_rerolled': len(var_by_chunk),
        }
        for c, s in sorted(self.scores.items()):
            metrics[f'selector/score_chunk{c:02d}'] = s
        return metrics

    # ------------------------------------------------------------------ checkpoint
    def state_dict(self):
        return {'enabled': self.enabled, 'scores': {str(k): v for k, v in self.scores.items()}}

    def load_state_dict(self, state):
        if not state or not state.get('enabled') or not self.enabled:
            return
        self.scores = {int(k): float(v) for k, v in state.get('scores', {}).items()}
