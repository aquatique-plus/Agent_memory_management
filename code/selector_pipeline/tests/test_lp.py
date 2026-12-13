"""Learning-progress allocation (mode "lp") and the gains measured in every mode."""
import importlib.util
import json
import math
import pathlib
import random
import tempfile
import unittest

from selector_pipeline.allocation import SessionAllocator

S = {"a": list(range(1, 17)), "b": list(range(1, 17))}
U = {(c, s): random.Random(s * 7 + len(c)).random() for c in S for s in S[c]}
OLD = pathlib.Path("/nfs/roberts/project/cpsc4880/cpsc4880_hw627/memory-r2-merge/selector_pipeline/allocation.py")


class TestGains(unittest.TestCase):
    def test_gain_is_change_minus_unselected_change(self):
        a = SessionAllocator(mode="random", sessions_per_conversation=2, seed=0)
        a.observe_global({("a", 1): 0.5, ("a", 2): 0.5, ("a", 3): 0.4, ("a", 4): 0.6})
        a.pending = [("a", 1), ("a", 2)]
        g = a.observe_global({("a", 1): 0.7, ("a", 2): 0.5, ("a", 3): 0.5, ("a", 4): 0.7})
        # unselected changed by +0.1 on average
        self.assertAlmostEqual(g[("a", 1)], 0.1)
        self.assertAlmostEqual(g[("a", 2)], -0.1)
        self.assertEqual(a.pending, [])

    def test_no_gain_on_first_iteration_or_without_reference(self):
        a = SessionAllocator(mode="lp", sessions_per_conversation=2)
        self.assertEqual(a.observe_global({("a", 1): 0.5}), {})
        a.pending = [("a", 1)]
        self.assertEqual(a.observe_global({("a", 1): 0.9}), {})  # nothing unselected

    def test_select_records_pending(self):
        a = SessionAllocator(mode="random", sessions_per_conversation=8, seed=0)
        ch = a.select(S)
        self.assertEqual(len(ch), 16)
        self.assertEqual(sorted(a.pending), sorted((c.conversation_id, c.session_id) for c in ch))


class TestLP(unittest.TestCase):
    def test_first_pass_visits_every_session(self):
        a = SessionAllocator(mode="lp", sessions_per_conversation=8, seed=0)
        a.set_u(U)
        seen = set()
        for _ in range(2):
            seen |= {(c.conversation_id, c.session_id) for c in a.select(S)}
        self.assertEqual(len(seen), 32)

    def test_explore_bonus_prefers_rarely_rerolled(self):
        a = SessionAllocator(mode="lp", sessions_per_conversation=1, explore=0.5)
        a.set_u({k: 0.0 for k in U})
        a.counts = {("a", s): (10 if s != 5 else 1) for s in S["a"]}
        parts = a.score_parts("a")
        self.assertGreater(parts[5][2], parts[6][2])
        self.assertTrue(all(p[0] == 0 for p in parts.values()))

    def test_u_fades_with_visits(self):
        a = SessionAllocator(mode="lp", u_weight=1.0)
        a.set_u(U)
        before = a.score_parts("a")
        a.counts = {("a", s): 3 for s in S["a"]}
        after = a.score_parts("a")
        for s in S["a"]:
            self.assertAlmostEqual(after[s][1], before[s][1] / 4)

    def test_gain_drives_selection(self):
        a = SessionAllocator(mode="lp", sessions_per_conversation=1, explore=0.0, u_weight=0.0,
                             exploration=0.0, temperature=0.2, seed=1)
        a.set_u(U)
        for s in S["a"]:
            a.counts[("a", s)] = 2
            a.gain[("a", s)] = 0.1 if s == 9 else 0.0
            a.gain_counts[("a", s)] = 3
        picks = [a.select({"a": S["a"]})[0].session_id for _ in range(30)]
        self.assertGreater(picks.count(9), 20)

    def test_state_roundtrip_and_v1(self):
        a = SessionAllocator(mode="lp", sessions_per_conversation=8, seed=3)
        a.set_u(U)
        a.observe_global({k: 0.5 for k in U})
        a.select(S)
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "s.json"
            a.save(p)
            b = SessionAllocator(mode="lp", sessions_per_conversation=8, seed=99)
            b.load(p)
            self.assertEqual(b.state_dict(), a.state_dict())
            self.assertEqual([(c.conversation_id, c.session_id) for c in b.select(S)],
                             [(c.conversation_id, c.session_id) for c in a.select(S)])
            v1 = json.loads(p.read_text())
            v1["format"] = "session_allocator_v1"
            for k in ("gain", "gain_counts", "last_scores", "pending"):
                v1.pop(k)
            p.write_text(json.dumps(v1))
            c = SessionAllocator(mode="lp")
            c.load(p)
            self.assertEqual(c.gain, {})


class TestSubsample(unittest.TestCase):
    def test_keeps_own_caps_other_and_is_reproducible(self):
        from selector_pipeline.allocation import subsample_previous
        qas = [{"question": f"q{i}", "evidence": [f"D{1 + i % 5}:{i}"]} for i in range(100)]
        qas.append({"question": "no evidence", "evidence": []})
        out = subsample_previous(qas, 3, 10, "conv|3|0")
        own = [q for q in qas if q["evidence"] == [] or q["evidence"][0].startswith("D3:")]
        self.assertTrue(all(q in out for q in own))
        self.assertEqual(len(out), len(own) + 10)
        self.assertEqual(out, subsample_previous(qas, 3, 10, "conv|3|0"))
        self.assertNotEqual(out, subsample_previous(qas, 3, 10, "conv|3|1"))
        self.assertEqual([q["question"] for q in out], [q["question"] for q in qas if q in out])  # order kept
        self.assertEqual(subsample_previous(qas, 3, 0, "x"), qas)
        self.assertEqual(subsample_previous(qas, 3, 500, "x"), qas)


class TestTS(unittest.TestCase):
    def test_one_lucky_gain_is_shrunk(self):
        a = SessionAllocator(mode="ts", ts_prior_sd=0.015, ts_noise_sd=0.06, ts_learnability=0.0)
        a.last_scores = {("a", s): 0.5 for s in range(1, 9)}
        a.gain_hist[("a", 1)] = [0.1]
        mean, mu0, sd = a.score_parts("a")[1]
        expect = 0.1 / 0.06 ** 2 / (1 / 0.015 ** 2 + 1 / 0.06 ** 2)
        self.assertAlmostEqual(mean, expect)
        self.assertLess(mean, 0.01)
        self.assertLess(sd, 0.015)
        self.assertAlmostEqual(a.score_parts("a")[2][2], 0.015)  # no data: prior sd

    def test_many_consistent_gains_win(self):
        a = SessionAllocator(mode="ts", sessions_per_conversation=1, seed=2, ts_learnability=0.0)
        a.last_scores = {("a", s): 0.5 for s in S["a"]}
        for s in S["a"]:
            a.gain_hist[("a", s)] = [0.04] * 12 if s == 9 else [0.0] * 12
        picks = [a.select({"a": S["a"]})[0].session_id for _ in range(400)]
        # noisy gains are shrunk hard: clearly more often than chance (25 of 400), far from always
        self.assertGreater(picks.count(9), 60)

    def test_budget_unique_and_pending(self):
        a = SessionAllocator(mode="ts", sessions_per_conversation=8, seed=0)
        ch = a.select(S)
        self.assertEqual(len(ch), 16)
        for c in ("a", "b"):
            ids = [x.session_id for x in ch if x.conversation_id == c]
            self.assertEqual(len(set(ids)), 8)
        self.assertEqual(len(a.pending), 16)

    def test_noise_estimate_from_not_rerolled(self):
        a = SessionAllocator(mode="ts", sessions_per_conversation=1)
        a.observe_global({("a", s): 0.5 for s in range(1, 13)})
        a.pending = [("a", 1)]
        r = random.Random(1)
        a.observe_global({("a", s): 0.5 + r.gauss(0, 0.05) for s in range(1, 13)})
        self.assertEqual(a.noise_n, 10)
        self.assertGreater(a.noise_sd(), 0.02)
        self.assertEqual(len(a.gain_hist[("a", 1)]), 1)

    def test_learnability_prior(self):
        a = SessionAllocator(mode="ts", ts_learnability=0.003)
        a.last_scores = {("a", 1): 0.5, ("a", 2): 0.95, ("a", 3): 0.05}
        parts = a.score_parts("a")
        self.assertGreater(parts[1][1], parts[2][1])

    def test_state_roundtrip(self):
        a = SessionAllocator(mode="ts", sessions_per_conversation=3, seed=4)
        a.observe_global({k: 0.5 for k in U})
        a.select(S)
        a.observe_global({k: 0.6 for k in U})
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "s.json"
            a.save(p)
            b = SessionAllocator(mode="ts", sessions_per_conversation=3, seed=9)
            b.load(p)
            self.assertEqual(b.state_dict(), a.state_dict())
            self.assertEqual([(c.conversation_id, c.session_id) for c in b.select(S)],
                             [(c.conversation_id, c.session_id) for c in a.select(S)])


@unittest.skipUnless(OLD.exists(), "old allocation.py not available")
class TestSignal(unittest.TestCase):
    def test_signal_is_std_of_raw_branch_rewards(self):
        a = SessionAllocator(mode="signal", sessions_per_conversation=2)
        self.assertAlmostEqual(a.observe_signal("a", 1, [0.2, 0.4, 0.2, 0.4]), 0.1)
        self.assertEqual(a.observe_signal("a", 2, [0.5, 0.5, 0.5, 0.5]), 0.0)
        with self.assertRaises(ValueError):
            a.observe_signal("a", 3, [])

    def test_first_pass_visits_every_session(self):
        a = SessionAllocator(mode="signal", sessions_per_conversation=4, seed=1)
        seen = set()
        for _ in range(4):
            for c in a.select({"a": S["a"]}):
                seen.add(c.session_id)
                a.observe_signal("a", c.session_id, [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(seen, set(S["a"]))

    def test_large_signal_is_chosen_more(self):
        hits = {"big": 0, "small": 0}
        for seed in range(200):
            a = SessionAllocator(mode="signal", sessions_per_conversation=4, seed=seed)
            for s in S["a"]:
                a.counts[("a", s)] = 3
                spread = 0.06 if s <= 4 else 0.006
                for _ in range(3):
                    a.observe_signal("a", s, [0.5 - spread, 0.5 + spread])
            for c in a.select({"a": S["a"]}):
                hits["big" if c.session_id <= 4 else "small"] += 1
        # 4 of 16 sessions have 10x the signal: chance would give them a quarter of the picks
        self.assertGreater(hits["big"] / (hits["big"] + hits["small"]), 0.45)

    def test_window_uses_recent_signals(self):
        a = SessionAllocator(mode="signal", sessions_per_conversation=1, signal_window=2)
        for x in (0.5, 0.0, 0.0):
            a.observe_signal("a", 1, [0.5 - x, 0.5 + x])
        a.observe_signal("a", 2, [0.4, 0.6])
        parts = a.score_parts("a")
        self.assertEqual(parts[1][0], 0.0)
        self.assertAlmostEqual(parts[2][0], 2.0)

    def test_explore_bonus_prefers_rarely_rerolled(self):
        a = SessionAllocator(mode="signal", sessions_per_conversation=1)
        a.counts.update({("a", 1): 1, ("a", 2): 9})
        a.observe_signal("a", 1, [0.4, 0.6]); a.observe_signal("a", 2, [0.4, 0.6])
        parts = a.score_parts("a")
        self.assertGreater(parts[1][2], parts[2][2])

    def test_state_roundtrip(self):
        a = SessionAllocator(mode="signal", sessions_per_conversation=3, seed=4)
        for c in a.select(S):
            a.observe_signal(c.conversation_id, c.session_id, [0.1, 0.3, 0.2, 0.5])
        with tempfile.TemporaryDirectory() as d:
            a.save(pathlib.Path(d) / "s.json")
            b = SessionAllocator(mode="signal", sessions_per_conversation=3, seed=99)
            b.load(pathlib.Path(d) / "s.json")
        self.assertEqual(a.signal_hist, b.signal_hist)
        self.assertEqual([(c.conversation_id, c.session_id) for c in a.select(S)],
                         [(c.conversation_id, c.session_id) for c in b.select(S)])

    def test_signal_logging_does_not_change_ts(self):
        a = SessionAllocator(mode="ts", sessions_per_conversation=4, seed=3)
        b = SessionAllocator(mode="ts", sessions_per_conversation=4, seed=3)
        for c in a.select(S):
            a.observe_signal(c.conversation_id, c.session_id, [0.1, 0.9])
        b.select(S)
        self.assertEqual([(c.conversation_id, c.session_id) for c in a.select(S)],
                         [(c.conversation_id, c.session_id) for c in b.select(S)])


class TestOldModesUnchanged(unittest.TestCase):
    def test_same_draws_as_before(self):
        spec = importlib.util.spec_from_file_location("selector_pipeline._old_allocation", OLD)
        old = importlib.util.module_from_spec(spec)
        import sys
        sys.modules[spec.name] = old  # dataclasses look their module up there
        spec.loader.exec_module(old)
        for mode in ("random", "vu", "v"):
            a = old.SessionAllocator(mode=mode, sessions_per_conversation=4, seed=0)
            b = SessionAllocator(mode=mode, sessions_per_conversation=4, seed=0)
            if mode == "vu":
                a.set_u(U); b.set_u(U)
            r = random.Random(5)
            for it in range(12):
                ca, cb = a.select(S), b.select(S)
                self.assertEqual([(c.conversation_id, c.session_id, round(c.probability, 12)) for c in ca],
                                 [(c.conversation_id, c.session_id, round(c.probability, 12)) for c in cb])
                for c in ca:
                    v = r.uniform(-1e-3, 1e-3)
                    a.observe_v(c.conversation_id, c.session_id, v)
                    b.observe_v(c.conversation_id, c.session_id, v)
                b.observe_global({k: r.random() for k in U})  # must not change old modes


if __name__ == "__main__":
    unittest.main()
