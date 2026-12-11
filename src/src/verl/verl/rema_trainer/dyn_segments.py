"""Dynamic segmentation driven by extracted-fact tokens (PCA/SVD coefficient features).

Per dialogue turn j of a session, x_j = sum of a_t over its sentences, a_t = V_r^T (e_t - mu) (bge-small sentence
embeddings, basis from LoCoMo val conv-44 truncated at 90% variance; built offline by
data/locomo/svd_info/turn_features.py). A rollout turn k covering dialogue turns [s, e) has feature A_k = sum x_j.

After every training epoch: T_k = tokens of the facts the extractor produced for segment k (mean over rollouts),
one global w is fitted by ridge regression w.A_k ~= T_k on all train segments of that epoch (no intercept, scores
not clipped), dialogue-turn scores become w.x_j, tau = mean score of the fixed MAX_NUM_TURNS_REF chunks over the
trained sessions, and every session is re-cut by accumulating scores to tau (same rule as compute_surprisal.py).

pad_mode (optional): a last segment scoring < pad_frac * tau is not merged but padded with extra dialogue turns until
its score reaches tau: "repeat" cycles the segment's own turns, "session_start" cycles the session from its first
turn, "next_session" appends the next session's turns in order (none if there is no next session). At most
one segment's worth of padding: as many padding turns as the tail has dialogue turns ("repeat" = one copy of itself).
sent_const (optional): every sentence also scores a constant b, i.e. turn features get one more column n_j = number of
sentences of turn j, so turn score = w.x_j + b n_j. b is fitted jointly with w and not penalised; with b in the model,
which mean the coefficients were centred on does not change any score (it only shifts b).

A padded segment is [start, end, pad] with pad = [{"sid": session_id, "j": turn index, "turn": turn dict}, ...];
the rollout appends the pad turns after turns[start:end]. Duplicate facts are already merged by Memory.insert.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from verl.rema_trainer.memory.utils.parse_response import extract_llm_json_from_response


def session_key(sample_id, session_id):
    return f"{sample_id}|{int(session_id)}"


def fixed_chunks(n, k):
    """Same ceil-div split as the rollout without segment bounds."""
    size = (n + k - 1) // k
    return [[s, min(s + size, n)] for s in range(0, n, size)]


def segment(scores, tau, min_tail_frac, max_segments):
    """Copy of compute_surprisal.segment: cut once the running score reaches tau; a short tail is merged."""
    bounds, start, acc = [], 0, 0.0
    for i, s in enumerate(scores):
        acc += s
        if acc >= tau:
            bounds.append([start, i + 1])
            start, acc = i + 1, 0.0
    if start < len(scores):
        if bounds and acc < min_tail_frac * tau:
            bounds[-1][1] = len(scores)
        else:
            bounds.append([start, len(scores)])
    if max_segments and len(bounds) > max_segments:
        bounds = bounds[:max_segments - 1] + [[bounds[max_segments - 1][0], len(scores)]]
    return bounds


def load_turn_features(path, sent_const=False):
    """{session key: (n_turns, r) array} from turn_features.py's npz; sent_const appends the n_sent column."""
    d = np.load(path, allow_pickle=False)
    X, keys, offsets = d["X"], [str(k) for k in d["keys"]], d["offsets"]
    if sent_const:
        if "n_sent" not in d.files:
            raise ValueError(f"{path} has no n_sent (rerun svd_info.turn_features)")
        X = np.hstack([X, d["n_sent"][:, None]])
    return {k: X[offsets[i]:offsets[i + 1]] for i, k in enumerate(keys)}


def fact_tokens(fact_response, tokenizer):
    """Tokens of the fact strings in one extractor response (what insert_only turns into INSERTs)."""
    data = extract_llm_json_from_response(fact_response)
    if not data.get("_parse_success", False):
        return 0
    facts = data.get("facts", [])
    if not isinstance(facts, list):
        return 0
    return sum(len(tokenizer.encode(f["fact"], add_special_tokens=False))
               for f in facts if isinstance(f, dict) and isinstance(f.get("fact"), str) and f["fact"])


def fact_tokens_by_dia(fact_response, tokenizer):
    """{dia_id: fact tokens} of one extractor response (facts grouped by the turn they cite); None if unparseable."""
    data = extract_llm_json_from_response(fact_response)
    if not data.get("_parse_success", False):
        return None
    facts = data.get("facts", [])
    out = defaultdict(int)
    if not isinstance(facts, list):
        return out
    for f in facts:
        if isinstance(f, dict) and isinstance(f.get("fact"), str) and f["fact"]:
            out[str(f.get("dia_id", ""))] += len(tokenizer.encode(f["fact"], add_special_tokens=False))
    return out


def collect_turn_tokens(batches, tokenizer, fact_role, max_num_turns):
    """Per-turn targets: {(session key, j): [fact tokens citing turn j, per rollout]}, {session key: bounds}, stats.
    Every turn of a normally-stopped extractor segment gets one value per rollout (0 if no fact cites it); facts whose
    dia_id is not a turn of that segment are dropped and counted."""
    tokens, bounds_by_key = defaultdict(list), {}
    n_fact_tok, n_drop_tok = 0, 0
    for b in batches:
        nt = b.non_tensor_batch
        if "history" not in nt:
            continue
        for i in range(len(nt["sample_id"])):
            key = session_key(nt["sample_id"][i], nt["session_id"][i])
            turns = nt["turns_json"][i]
            turns = json.loads(turns) if isinstance(turns, str) else turns
            bounds = bounds_of_row(nt, i, len(turns), max_num_turns)
            bounds_by_key[key] = bounds
            fact_msgs = [m for m in nt["history"][i] if isinstance(m, dict) and m.get("role") == fact_role]
            for k, m in enumerate(fact_msgs[:len(bounds)]):
                if m.get("stop_reason", "stop") != "stop":
                    continue
                by_dia = fact_tokens_by_dia(m.get("content", ""), tokenizer)
                if by_dia is None:
                    continue
                a, e = bounds[k][0], bounds[k][1]
                seg_dia = {str(turns[j].get("dia_id", "")): j for j in range(a, e)}
                for j in range(a, e):
                    tokens[(key, j)].append(by_dia.get(str(turns[j].get("dia_id", "")), 0))
                tot = sum(by_dia.values())
                n_fact_tok += tot
                n_drop_tok += tot - sum(v for d, v in by_dia.items() if d in seg_dia)
    return tokens, bounds_by_key, {"dynseg/turn_fact_dropped_frac": n_drop_tok / max(n_fact_tok, 1)}


def pad_ref_keys(key, bound):
    """(session key, turn index) of every dialogue turn shown in one segment, padding included."""
    conv = key.split("|")[0]
    refs = [(key, j) for j in range(bound[0], bound[1])]
    if len(bound) > 2:
        refs += [(session_key(conv, p["sid"]), int(p["j"])) for p in bound[2]]
    return refs


def bounds_of_row(non_tensor, i, n_turns, max_num_turns):
    if "segment_bounds_json" in non_tensor:
        b = non_tensor["segment_bounds_json"][i]
        return json.loads(b) if isinstance(b, str) else [list(x) for x in b]
    return fixed_chunks(n_turns, max_num_turns)


def collect_segment_tokens(batches, tokenizer, fact_role, max_num_turns):
    """{(session key, k): [T per rollout]} and {session key: bounds} from one epoch's rollout batches.
    Extractor turns that did not stop normally (truncated response / state overflow) are skipped."""
    tokens, bounds_by_key = defaultdict(list), {}
    for b in batches:
        nt = b.non_tensor_batch
        if "history" not in nt:
            continue
        for i in range(len(nt["sample_id"])):
            key = session_key(nt["sample_id"][i], nt["session_id"][i])
            turns = nt["turns_json"][i]
            n = len(json.loads(turns) if isinstance(turns, str) else turns)
            bounds = bounds_of_row(nt, i, n, max_num_turns)
            bounds_by_key[key] = bounds
            fact_msgs = [m for m in nt["history"][i] if isinstance(m, dict) and m.get("role") == fact_role]
            for k, m in enumerate(fact_msgs[:len(bounds)]):
                if m.get("stop_reason", "stop") != "stop":
                    continue
                tokens[(key, k)].append(fact_tokens(m.get("content", ""), tokenizer))
    return tokens, bounds_by_key


def fit_ridge(A, T, ridge_rel, intercept=False, n_free=0):
    """argmin ||A w + c - T||^2 + lam ||w||^2, lam = ridge_rel * trace(A^T A) / r; returns w, c, lam.

    n_free: the last n_free columns of A (e.g. the per-sentence constant column) are not penalised and not counted
    in lam's trace.

    intercept=False: c = 0 (segment fact tokens = sum of turn scores). intercept=True: c is a per-segment constant
    (fact tokens every extractor call produces regardless of content), fitted jointly and not penalised; it is not
    part of any turn score, so turn scores / tau / cuts use w only.
    """
    G = A.T @ A
    r = G.shape[0]
    rp = r - n_free
    lam = ridge_rel * np.trace(G[:rp, :rp]) / rp
    A1 = np.hstack([A, np.ones((len(A), 1))]) if intercept else A
    pen = np.zeros(A1.shape[1])
    pen[:rp] = lam
    sol = np.linalg.solve(A1.T @ A1 + np.diag(pen), A1.T @ T)
    return sol[:r], (float(sol[r]) if intercept else 0.0), lam


class DynamicSegmenter:
    def __init__(self, features_path, max_num_turns_ref=4, max_segments=8, min_tail_frac=0.5, ridge_rel=1e-2,
                 out_dir=None, pad_mode=None, pad_frac=0.85, session_turns_path=None, intercept=False,
                 target="segment", sent_const=False):
        self.sent_const = bool(sent_const)
        self.features = load_turn_features(features_path, self.sent_const)
        if pad_mode not in (None, "", "repeat", "session_start", "next_session"):
            raise ValueError(f"pad_mode={pad_mode!r}")
        self.pad_mode = pad_mode or None
        self.pad_frac = float(pad_frac)
        self.session_turns = None
        if self.pad_mode:
            if not session_turns_path:
                raise ValueError("pad_mode needs session_turns_path (svd_info_out/session_turns.json)")
            self.session_turns = json.loads(Path(session_turns_path).read_text())
        self.max_num_turns_ref = int(max_num_turns_ref)
        self.max_segments = int(max_segments)
        self.min_tail_frac = float(min_tail_frac)
        self.ridge_rel = float(ridge_rel)
        self.intercept = bool(intercept)
        if target not in ("segment", "turn"):
            raise ValueError(f"target={target!r}")
        if target == "turn" and self.pad_mode:
            raise ValueError("target=turn is not combined with pad_mode")
        self.target = target
        self.c = 0.0
        self.out_dir = Path(out_dir) if out_dir else None
        self.segments = None   # {session key: bounds}; None = keep the parquet's (initial fixed chunks)
        self.w = None

    def update(self, batches, tokenizer, step, fact_role="meta_thinking"):
        """Fit w on this epoch's train segments, re-cut every session; returns metrics."""
        extra = {}
        rows, T, info = [], [], []
        if self.target == "turn":
            # One fit row per dialogue turn: w . a_j ~= fact tokens citing turn j (mean over rollouts).
            tokens, bounds_by_key, extra = collect_turn_tokens(batches, tokenizer, fact_role, self.max_num_turns_ref)
            for (key, j), ts in sorted(tokens.items()):
                rows.append(self.features[key][j])
                T.append(float(np.mean(ts)))
                info.append([key, j, j, j + 1, len(ts), 0])
            tokens = {}
        else:
            tokens, bounds_by_key = collect_segment_tokens(batches, tokenizer, fact_role, self.max_num_turns_ref)
        for (key, k), ts in sorted(tokens.items()):
            bound = bounds_by_key[key][k]
            refs = pad_ref_keys(key, bound)
            rows.append(sum((self.features[sk][j] for sk, j in refs), np.zeros(self.features[key].shape[1])))
            T.append(float(np.mean(ts)))
            info.append([key, k, bound[0], bound[1], len(ts), len(refs) - (bound[1] - bound[0])])
        if len(rows) < 2:
            print(f"[DYNSEG step {step}] only {len(rows)} train segments with facts, keeping segments")
            return {}
        A, T = np.stack(rows), np.asarray(T)
        w, c, lam = fit_ridge(A, T, self.ridge_rel, self.intercept, n_free=int(self.sent_const))
        pred = A @ w + c
        r2 = 1 - ((T - pred) ** 2).sum() / max(((T - T.mean()) ** 2).sum(), 1e-12)
        # Within-session proportions (the quantity the weights are meant to match; includes c).
        prop_err = []
        by_sess = defaultdict(list)
        for (key, k, *_), t, p in zip(info, T, pred):
            by_sess[key].append((t, p))
        for v in by_sess.values():
            t, p = np.array(v).T
            if abs(t.sum()) > 0 and abs(p.sum()) > 1e-9:
                prop_err.append(np.abs(t / t.sum() - p / p.sum()).mean())

        train_keys = sorted(bounds_by_key)
        scores = {k: X @ w for k, X in self.features.items()}
        chunk_sums = [float(scores[k][a:b].sum()) for k in train_keys
                      for a, b in fixed_chunks(len(scores[k]), self.max_num_turns_ref)]
        tau = float(np.mean(chunk_sums))
        metrics = {"dynseg/n_fit_segments": len(T), "dynseg/fit_r2": float(r2), "dynseg/ridge_lambda": float(lam),
                   "dynseg/fact_tokens_per_segment": float(T.mean()), "dynseg/tau": tau,
                   "dynseg/w_norm": float(np.linalg.norm(w)), "dynseg/intercept": c,
                   "dynseg/prop_abs_err": float(np.mean(prop_err)) if prop_err else 0.0,
                   "dynseg/neg_turn_score_frac": float(np.mean(np.concatenate([scores[k] for k in train_keys]) < 0)),
                   **extra}
        if self.sent_const:
            metrics.update(self._sent_const_metrics(w, scores, train_keys, tau))
        if tau <= 0:
            print(f"[DYNSEG step {step}] tau={tau:.3f} <= 0, keeping previous segments")
            metrics["dynseg/kept_previous"] = 1.0
            self._dump(step, w, tau, T, pred, info, None, metrics)
            return metrics
        self.w, self.c = w, c
        if self.pad_mode:
            self.segments, pad_stats = {}, []
            for k, s in scores.items():
                self.segments[k], st = self._cut_and_pad(k, s, scores, tau)
                pad_stats.append(st)
            tr = [pad_stats[i] for i, k in enumerate(scores) if k in bounds_by_key]
            metrics.update({"dynseg/pad_sessions_frac": float(np.mean([st[0] > 0 for st in tr])),
                            "dynseg/pad_turns_mean": float(np.mean([st[0] for st in tr])),
                            "dynseg/pad_unreached_frac": float(np.mean([st[1] for st in tr])),
                            "dynseg/pad_neg_tail_frac": float(np.mean([st[2] for st in tr])),
                            "dynseg/pad_turns_max": float(np.max([st[0] for st in tr]))})
        else:
            self.segments = {k: segment(s.tolist(), tau, self.min_tail_frac, self.max_segments)
                             for k, s in scores.items()}
        nseg = [len(self.segments[k]) for k in train_keys]
        metrics.update({"dynseg/train_segments_mean": float(np.mean(nseg)),
                        "dynseg/train_segments_max": float(np.max(nseg)),
                        "dynseg/train_segments_min": float(np.min(nseg)),
                        "dynseg/all_segments_mean": float(np.mean([len(v) for v in self.segments.values()]))})
        print(f"[DYNSEG step {step}] " + " ".join(f"{k.split('/')[1]}={v:.4g}" for k, v in metrics.items()))
        self._dump(step, w, tau, T, pred, info, self.segments, metrics)
        return metrics

    def _sent_const_metrics(self, w, scores, train_keys, tau):
        """How much of the turn scores is b n_j, and do cuts differ from cutting on b n_j alone (= by sentence count)."""
        b = float(w[-1])
        nb = {k: self.features[k][:, -1] * b for k in train_keys}
        tot = np.concatenate([scores[k] for k in train_keys])
        base = np.concatenate([nb[k] for k in train_keys])
        out = {"dynseg/sent_const_b": b, "dynseg/w_content_norm": float(np.linalg.norm(w[:-1])),
               "dynseg/b_share_of_score": float(base.sum() / tot.sum()) if abs(tot.sum()) > 1e-9 else 0.0,
               "dynseg/content_score_std": float(np.std(tot - base)), "dynseg/b_score_std": float(np.std(base))}
        if b > 0 and tau > 0:
            # Same tau rule on b n_j alone: identical to cutting by sentence count.
            tau_b = float(np.mean([nb[k][a:e].sum() for k in train_keys
                                   for a, e in fixed_chunks(len(nb[k]), self.max_num_turns_ref)]))
            same = [segment(nb[k].tolist(), tau_b, self.min_tail_frac, self.max_segments)
                    == segment(scores[k].tolist(), tau, self.min_tail_frac, self.max_segments) for k in train_keys]
            out["dynseg/cuts_same_as_count_frac"] = float(np.mean(same))
        return out

    def _cut_and_pad(self, key, s, scores, tau):
        """Cut without tail merging, then pad a short last segment; returns bounds, (pad turns, tau not reached)."""
        bounds = segment(s.tolist(), tau, float("-inf"), self.max_segments)
        a, b = bounds[-1]
        acc = float(s[a:b].sum())
        if acc >= self.pad_frac * tau:
            return bounds, (0, False, False)
        conv, sid = key.split("|")
        sid = int(sid)
        if self.pad_mode == "repeat":
            src = [(sid, j) for j in range(a, b)] * len(s)
        elif self.pad_mode == "session_start":
            src = [(sid, j % len(s)) for j in range(len(s))]
        else:
            nxt = session_key(conv, sid + 1)
            src = [(sid + 1, j) for j in range(len(scores[nxt]))] if nxt in scores else []
        # Cap: at most one segment's worth of padding (the tail's own dialogue-turn count).
        neg_tail = acc < 0
        cap = b - a
        src = src[:cap]
        pad = []
        for psid, j in src:
            if acc >= tau:
                break
            pkey = session_key(conv, psid)
            pad.append({"sid": psid, "j": j, "turn": self.session_turns[pkey][j]})
            acc += float(scores[pkey][j])
        if pad:
            bounds[-1] = [a, b, pad]
        return bounds, (len(pad), acc < tau, neg_tail)

    def _dump(self, step, w, tau, T, pred, info, segments, metrics):
        if self.out_dir is None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out = {"step": step, "tau": tau, "w": w.tolist(), "intercept": metrics.get("dynseg/intercept", 0.0),
               "fit_intercept": self.intercept, "target": self.target,
               "sent_const": self.sent_const, "max_num_turns_ref": self.max_num_turns_ref,
               "max_segments": self.max_segments, "min_tail_frac": self.min_tail_frac, "ridge_rel": self.ridge_rel,
               "metrics": metrics,
               "fit": [{"key": i[0], "k": i[1], "start": i[2], "end": i[3], "n_rollouts": i[4], "n_pad": i[5],
                        "fact_tokens": float(t), "pred": float(p)} for i, t, p in zip(info, T, pred)],
               "segments": segments if segments is not None else (self.segments or {
                   k: fixed_chunks(len(X), self.max_num_turns_ref) for k, X in self.features.items()})}
        # Same "segments" format as compute_surprisal.py, so eval's data_preprocess --segments_file reads it.
        (self.out_dir / f"step_{step}.json").write_text(json.dumps(out))

    def apply(self, batch_dict):
        """Overwrite segment_bounds_json of a collated batch with the current segments (no-op before the
        first update)."""
        if self.segments is None or "segment_bounds_json" not in batch_dict:
            return
        batch_dict["segment_bounds_json"] = np.array(
            [json.dumps(self.segments[session_key(s, sid)])
             for s, sid in zip(batch_dict["sample_id"], batch_dict["session_id"])], dtype=object)
