import json, random, tempfile, pathlib, types, unittest
from selector_pipeline import signals as sg
from selector_pipeline.allocation import SessionAllocator
from selector_pipeline.update_labels import session_update_shares


class V(unittest.TestCase):
    def test_equals_average_over_question_pairs(self):
        rng = random.Random(0)
        rows = [[rng.random() for _ in range(4)] for _ in range(7)]
        c = sg._centred(rows)
        pairs = [sg._cov(c[i], c[j]) for i in range(7) for j in range(7) if i != j]
        self.assertAlmostEqual(sg.pair_covariance(rows), sum(pairs) / len(pairs))

    def test_luck_gives_zero_real_difference_is_found(self):
        rng = random.Random(1)
        luck, real, n = 0.0, 0.0, 4000
        for _ in range(n):
            skill = [rng.gauss(0, 0.2) for _ in range(4)]
            luck += sg.pair_covariance([[rng.gauss(0, 0.5) for _ in range(4)] for _ in range(8)])
            real += sg.pair_covariance([[s + rng.gauss(0, 0.5) for s in skill] for _ in range(8)])
        self.assertAlmostEqual(luck / n, 0.0, delta=0.004)
        self.assertAlmostEqual(real / n, 0.04, delta=0.004)

    def test_mix_matches_reward_and_small_sessions_are_skipped(self):
        rng = random.Random(2)
        tot, n = 0.0, 3000
        for _ in range(n):
            a = [rng.gauss(0, 0.2) for _ in range(4)]
            b = [rng.gauss(0, 0.2) for _ in range(4)]
            own = [[x + rng.gauss(0, 0.3) for x in a] for _ in range(6)]
            other = [[x + rng.gauss(0, 0.3) for x in b] for _ in range(20)]
            tot += sg.reproducible_variance(own, other, 0.7)
        self.assertAlmostEqual(tot / n, 0.04 * (0.49 + 0.09), delta=0.003)
        self.assertIsNone(sg.reproducible_variance([[0, 1, 0, 1]] * 5, [[0, 1, 0, 1]] * 30, 0.7))
        rec = {"question_scores": {str(i): [0, 1, 0, 1] for i in range(8)},
               "question_is_session": {str(i): i < 6 for i in range(8)}}
        self.assertAlmostEqual(sg.record_v(rec, 0.7), 1 / 3)


class U(unittest.TestCase):
    def test_position_removed(self):
        u = {(c, s): 0.02 * s for c in "ab" for s in range(1, 17)}
        u["a", 1] = u["b", 1] = 0.0
        u["a", 9] += 0.3
        r = sg.remove_position(u)
        self.assertEqual(max(r, key=r.get), ("a", 9))
        self.assertAlmostEqual(r["a", 1], min(r.values()))
        self.assertAlmostEqual(r["b", 3], r["b", 15], delta=0.05)

    def test_parse(self):
        t = 'x {"facts":[{"fact":"a","label":"change","earlier":"D1:2"},{"fact":"b","label":"advance","earlier":null},' \
            '{"fact":"c","label":"new","earlier":null},{"fact":"d","label":"odd"}]}'
        f = sg.parse_labels(t, {"D1:2"})
        self.assertEqual([x["label"] for x in f], ["change", "unsupported", "new"])
        self.assertAlmostEqual(sg.update_share(f), 1 / 3)
        for bad in ("", "{}", '{"facts": 3}', '{"facts": []}'):
            self.assertIsNone(sg.parse_labels(bad, set()))

    def batches(self, n=4):
        out = []
        for s in range(1, n + 1):
            turns = json.dumps([{"dia_id": f"D{s}:1", "speaker": "A", "text": f"t{s}", "session_time": "x"}])
            out.append({"prompt": types.SimpleNamespace(non_tensor_batch={
                "sample_id": ["c1"] * 4, "session_id": [s] * 4, "turns_json": [turns] * 4})})
        return out

    def test_labels_are_saved_reused_and_failures_bounded(self):
        calls = []
        def ask(prompt, seed):
            calls.append(prompt)
            self.assertIn("NEWEST SESSION", prompt)
            return '{"facts":[{"fact":"a","label":"change","earlier":"D1:1"},{"fact":"b","label":"new"}]}'
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "u.json"
            u = session_update_shares(self.batches(), p, ask)
            self.assertEqual(u, {("c1", 1): 0.0, ("c1", 2): 0.5, ("c1", 3): 0.5, ("c1", 4): 0.5})
            self.assertEqual(len(calls), 9)
            self.assertIn("D1:1 A: t1", calls[0]); self.assertNotIn("t3", calls[0].split("NEWEST SESSION")[0])
            self.assertEqual(session_update_shares(self.batches(), p, ask), u)
            self.assertEqual(len(calls), 9)
            with self.assertRaises(RuntimeError):
                session_update_shares(self.batches(), pathlib.Path(d) / "v.json", lambda p, s: "no json")


class Allocator(unittest.TestCase):
    S = {"c1": list(range(1, 17)), "c2": list(range(1, 17))}

    def vu(self, **k):
        a = SessionAllocator(mode="vu", **k)
        a.set_u({(c, s): (0.6 if s == 5 else 0.1) if s > 1 else 0.0 for c in self.S for s in self.S[c]})
        return a

    def test_every_session_once_before_any_twice(self):
        a = self.vu(seed=0)
        seen = [(c.conversation_id, c.session_id) for _ in range(4) for c in a.select(self.S)]
        self.assertEqual(len(set(seen)), 32)
        self.assertFalse(any(c.first_visit for c in a.select(self.S)))

    def test_scores_steer_the_draws(self):
        a = self.vu(seed=0)
        for _ in range(4):
            for c in a.select(self.S):
                a.observe_v(c.conversation_id, c.session_id, 0.05 if c.session_id == 9 else 0.0)
        n = {}
        for _ in range(500):
            for c in a.select(self.S):
                n[c.session_id] = n.get(c.session_id, 0) + 1
        top = sorted(n, key=n.get)[-2:]
        self.assertEqual(set(top), {5, 9})
        self.assertGreater(min(n[5], n[9]), 1.5 * n[3])
        self.assertGreater(min(n.values()), 50)  # nobody is dropped

    def test_unmeasured_is_average_negative_v_is_low(self):
        a = SessionAllocator(mode="v")
        a.observe_v("c1", 2, 0.04); a.observe_v("c1", 3, -0.04); a.observe_v("c1", 4, None)
        p = a.score_parts("c1")
        self.assertGreater(p[2][0], 0); self.assertLess(p[3][0], 0); self.assertNotIn(4, p)
        self.assertEqual(a.score_parts("c2"), {})

    def test_moving_average_and_resume(self):
        a = self.vu(seed=3)
        a.select(self.S); a.observe_v("c1", 2, 0.4); a.observe_v("c1", 2, 0.2)
        self.assertAlmostEqual(a.v["c1", 2], 0.3)
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "s.json"; a.save(p); b = SessionAllocator(mode="vu", seed=9); b.load(p)
            with self.assertRaises(ValueError): SessionAllocator(mode="random").load(p)
        self.assertEqual(a.select(self.S), b.select(self.S))
        self.assertEqual((a.v, a.v_counts, a.u, a.counts), (b.v, b.v_counts, b.u, b.counts))

    def test_vu_needs_u(self):
        with self.assertRaises(ValueError): SessionAllocator(mode="vu").select(self.S)
        with self.assertRaises(ValueError): SessionAllocator(mode="v").observe_v("c", 1, float("nan"))


class Checkpoints(unittest.TestCase):
    def test_milestones_keep_weights_only(self):
        from selector_pipeline.separated_trainer import _prune_checkpoints
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for step in range(2, 31, 2):
                a = root / f"global_step_{step}" / "reasoning" / "actor"
                a.mkdir(parents=True)
                for f in ("model_world_size_2_rank_0.pt", "optim_world_size_2_rank_0.pt"):
                    (a / f).write_text("x")
                (root / f"global_step_{step}" / "selector.json").write_text("{}")
                _prune_checkpoints(root, 2)
            left = {int(p.name[12:]) for p in root.iterdir()}
            self.assertEqual(left, {10, 20, 28, 30})
            has = {s: (root / f"global_step_{s}/reasoning/actor/optim_world_size_2_rank_0.pt").exists() for s in left}
            self.assertEqual(has, {10: False, 20: False, 28: True, 30: True})
            self.assertTrue((root / "global_step_10/reasoning/actor/model_world_size_2_rank_0.pt").exists())
