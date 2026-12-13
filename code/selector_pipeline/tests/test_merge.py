import copy, importlib, json, os, sys, types, unittest
from unittest import mock
import numpy as np, torch

from selector_pipeline.allocation import (SessionAllocator, branch_reward, question_matrix, split_scores)
from verl.rema_trainer.memory.utils.near_duplicate import contained
from verl.rema_trainer.memory.utils import qa_prompt_generator as qpg
from verl.rema_trainer.memory.memory_core import memory as memory_module
from verl.rema_trainer.memory.memory_core.memory import Memory
from verl.workers.reward_manager import rema


def fake_embedding(self, text, method="openai"):
    rng = np.random.RandomState(abs(hash(text)) % (2**31)); v = rng.rand(1536); return v/np.linalg.norm(v)

T1, T2 = "1:56 pm on 8 May, 2023", "7:55 pm on 9 June, 2023"

class NearDuplicate(unittest.TestCase):
    def test_contained(self):
        self.assertTrue(contained("Melanie's wedding was in a greenhouse, full of love and joy, with everyone they love celebrating them",
            "Flowers bring joy, represent growth, beauty, and remind Melanie of her wedding day, her wedding was in a greenhouse, full of love and joy, with everyone they love celebrating them; Melanie's"))
        self.assertFalse(contained("Nate has two pet turtles at home now", "Nate has three pet turtles at home now"))
        self.assertFalse(contained("Anna likes spicy food very much today", "Anna does not like likes spicy food very much today"))
        self.assertFalse(contained("Jon dances", "Jon dances every day"))
        # words scattered over a long composite entry are not a duplicate; one sentence of it is
        long = ("Jolene bought a red guitar in Paris. Her sister Anna visited the old museum with friends. "
                "The robotics project won a prize at school; Deborah planted yellow tulips near the river. "
                "Jolene is learning to cook Thai food with a neighbour from work.")
        self.assertFalse(contained("Anna bought yellow tulips in Paris", long))
        self.assertTrue(contained("Her sister Anna visited the old museum", long))
        self.assertFalse(contained("Gina will attend the dance event to support", "Gina will be at the event with young girls in tutus"))

class MemoryTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(Memory, "_get_embedding", fake_embedding); p.start(); self.addCleanup(p.stop)
    def mem(self): return Memory(enable_cache=False) if "enable_cache" in Memory.__init__.__code__.co_varnames else Memory()
    A = "Jolene is really enjoying the robotics project, finding it like solving a puzzle"
    B = A + ", and her professor gave it to her"
    def test_dedup_off_is_unchanged(self):
        with mock.patch.dict(os.environ, {"REMA_DEDUP": "0"}):
            m = self.mem(); m.insert("c", 1, T1, "Jolene", self.A, "D1:1"); m.insert("c", 1, T1, "Jolene", self.B, "D1:3")
        self.assertEqual(len(m.memories), 2)
    def test_merge_both_orders_keeps_longer(self):
        for first, second in ((self.A, self.B), (self.B, self.A)):
            with mock.patch.dict(os.environ, {"REMA_DEDUP": "1"}):
                m = self.mem(); m.insert("c", 1, T1, "Jolene", first, "D1:1"); m.insert("c", 1, T1, "Jolene", second, "D1:3")
            self.assertEqual(len(m.memories), 1); e = m.memories[0]
            self.assertEqual(e["content"], self.B); self.assertEqual(e["dia_ids"], ["D1:1", "D1:3"])
            self.assertTrue({"D1:1", "D1:3"} <= m.dia_ids_set); self.assertEqual(m.dedup_merged, 1)
            self.assertEqual(m._embed_count, 1)
            self.assertEqual(m.total_tokens, len(m._tokenize(self.B)))
    def test_not_merged_across_session_or_speaker(self):
        with mock.patch.dict(os.environ, {"REMA_DEDUP": "1"}):
            m = self.mem(); m.insert("c", 1, T1, "Jolene", self.A, "D1:1")
            m.insert("c", 2, T2, "Jolene", self.B, "D2:1"); m.insert("c", 1, T1, "Deborah", self.B, "D1:5")
        self.assertEqual(len(m.memories), 3)
    def test_entry_updated_by_other_session_is_left_alone(self):
        with mock.patch.dict(os.environ, {"REMA_DEDUP": "1"}):
            m = self.mem(); e = m.insert("c", 1, T1, "Jolene", self.A, "D1:1")
            m.update(e["memory_id"], self.B, "D2:1", session_id=2, session_time=T2)
            m.insert("c", 2, T2, "Jolene", self.A, "D2:4")
        self.assertEqual(len(m.memories), 2)
    def test_entry_changed_later_is_not_merged_into(self):
        with mock.patch.dict(os.environ, {"REMA_DEDUP": "1"}):
            m = self.mem(); e = m.insert("c", 1, T1, "Jolene", self.B, "D1:1")
            m.update(e["memory_id"], self.B, "D2:1", session_id=2, session_time=T2)
            m.insert("c", 1, T1, "Jolene", self.A, "D1:4")
        self.assertEqual(len(m.memories), 2)
    def prompt(self, m):
        return qpg.generate_qa_prompt(m, "Jolene", "Deborah", "what?", top_k_per_speaker=30, similarity_threshold=0.0)[0]
    def test_update_date(self):
        m = self.mem(); e = m.insert("c", 1, T1, "Jolene", self.A, "D1:1"); m.insert("c", 1, T1, "Jolene", "Jolene has a snake named Susie", "D1:2")
        m.update(e["memory_id"], self.B, "D2:1", session_id=2, session_time=T2)
        with mock.patch.dict(os.environ, {"REMA_SHOW_UPDATE_DATES": "0"}): off = self.prompt(m)
        with mock.patch.dict(os.environ, {"REMA_SHOW_UPDATE_DATES": "1"}): on = self.prompt(m)
        self.assertNotIn("last_updated", off); self.assertNotIn(T2, off)
        self.assertEqual(on.count(f'"last_updated": "{T2}"'), 1); self.assertIn("last changed or mentioned again", on)
        self.assertNotIn("{{", on)

class QaScores(unittest.TestCase):
    Q = [{"question": "q1", "answer": 1, "evidence": ["D1:2"], "category": 2}, {"question": "q2", "answer": "b", "evidence": [], "category": 4}]
    R = [{"question_score": 0.5}, {"question_score": 1.0}]
    def test_store(self):
        with mock.patch.dict(os.environ, {"REMA_KEEP_QA_SCORES": "0"}):
            rema._record_qa_scores(self.Q, self.R, "c", 3, torch.tensor(0), torch.tensor(1), 3, "train", "x")
        with self.assertRaises(KeyError): rema.take_qa_scores("c", 3, 0, 1, "x")
        with mock.patch.dict(os.environ, {"REMA_KEEP_QA_SCORES": "1"}):
            rema._record_qa_scores(self.Q, self.R, "c", np.int64(3), torch.tensor(0), torch.tensor(1), 3, "train", "x")
        rows = rema.take_qa_scores("c", 3, 0, 1, "x")
        self.assertEqual([r["sessions"] for r in rows], [[1], [3]]); self.assertEqual([r["f1"] for r in rows], [0.5, 1.0])
        with self.assertRaises(KeyError): rema.take_qa_scores("c", 3, 0, 1, "x")
        self.assertEqual(rema.qa_identity(self.Q[0]), rema.qa_identity(dict(self.Q[0])))
    def test_matrix(self):
        a = [{"qa_id": "x", "f1": 1, "sessions": [1]}, {"qa_id": "y", "f1": 0, "sessions": [2]}]
        self.assertEqual(question_matrix([a, a[::-1]]), {"x": [1.0, 1.0], "y": [0.0, 0.0]})
        with self.assertRaises(ValueError): question_matrix([a, a[:1]])
        with self.assertRaises(ValueError): question_matrix([a + a[:1], a + a[:1]])
        self.assertEqual(split_scores(a, 2), ([0.0], [1.0]))
        self.assertAlmostEqual(branch_reward([1, 0], [0], 0.7), 0.35); self.assertEqual(branch_reward([1], [], 0.7), 1)
        with self.assertRaises(ValueError): branch_reward([], [], 0.7)

class Allocation(unittest.TestCase):
    S = {"c1": list(range(1, 17)), "c2": list(range(1, 17))}
    def test_random_is_uniform(self):
        a = SessionAllocator(seed=1); n = {}
        for _ in range(4000):
            ch = a.select(self.S); self.assertEqual(len(ch), 8)
            self.assertEqual(len({(c.conversation_id, c.session_id) for c in ch}), 8)
            for c in ch: n[c.conversation_id, c.session_id] = n.get((c.conversation_id, c.session_id), 0) + 1
        self.assertEqual(len(n), 32); self.assertTrue(all(900 < v < 1100 for v in n.values()))
        self.assertAlmostEqual(a.select(self.S)[0].probability, 1/16)
    def test_probabilities(self):
        a = SessionAllocator(); p = a.probabilities([5.0, 0.0, 0.0]); self.assertAlmostEqual(sum(p), 1)
        self.assertGreater(p[0], .8); self.assertGreaterEqual(min(p), .2/3 - 1e-12)
    def test_unknown_mode_refused(self):
        with self.assertRaises(ValueError): SessionAllocator(mode="x")
    def test_resume_continues_same_draws(self):
        import tempfile, pathlib
        a = SessionAllocator(seed=3); a.select(self.S)
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d)/"s.json"; a.save(p); b = SessionAllocator(seed=99); b.load(p)
        self.assertEqual(a.select(self.S), b.select(self.S)); self.assertEqual(a.counts, b.counts)

class Reroll(unittest.TestCase):
    """reroll_sessions with a fake model and scorer, real DataProto plumbing."""
    def build(self, greedy=False, subset=False):
        from verl import DataProto
        from selector_pipeline import separated_trainer as st
        from selector_pipeline.pipeline import GlobalPathway
        convs = ["conv-43", "conv-47"]; n = 4
        def obj(v): 
            a = np.empty(len(v), dtype=object); a[:] = v; return a
        batches = []
        for chunk in (1, 2, 3):
            ids = [c for c in convs for _ in range(n)]
            nt = {k: obj(["x"]*8) for k in st._GENERATION_NON_TENSOR_KEYS}
            nt.update(sample_id=obj(ids), chunk_id=obj([chunk]*8), session_id=obj([chunk]*8), turns_json=obj(["[]"]*8), uid=obj(["u"]*8))
            p = DataProto.from_dict(tensors={"batch_idx": torch.arange(8), "epoch": torch.zeros(8, dtype=torch.long), "rollout_idx": torch.arange(4).repeat(2)},
                                    non_tensors=nt, meta_info={"agent_roles": ["meta_thinking", "reasoning"]})
            batches.append({"chunk_id": chunk, "prompt": p, "complete": p})
        seen = {}
        class Trainer:
            config = types.SimpleNamespace(reward_model=types.SimpleNamespace(mask_unfinished_reward=False, get=lambda k, d=None: d), trainer={})
            def multi_turn_generate_sequences(self, g):
                seen["gen"] = g; B = len(g.batch); z = obj([2]*B)
                return DataProto.from_dict(tensors={"reasoning_input_ids": torch.zeros(B, 5, dtype=torch.long)},
                    non_tensors={"num_turns": z, "mem_insert_successful": obj([3]*B), "mem_update_successful": obj([1]*B), "mem_delete_successful": obj([0]*B)})
            def reward_fn(self, d, compression_penalty):
                seen["scored"] = d
                with mock.patch.dict(os.environ, {"REMA_KEEP_QA_SCORES": "1"}):
                    for i in range(len(d.batch)):
                        c = int(d.non_tensor_batch["chunk_id"][i]); b = int(d.batch["rollout_idx"][i])
                        qa = [{"question": f"q{s}-{j}", "answer": "a", "evidence": [f"D{s}:1"]} for s in range(1, c+1) for j in range(2)]
                        if subset and b == 1: qa = qa[:-1]
                        rema._record_qa_scores(qa, [{"question_score": (b if f"q{c}-" in q["question"] else 1.0)/4} for q in qa],
                            d.non_tensor_batch["sample_id"][i], c, d.batch["epoch"][i], d.batch["rollout_idx"][i], c, "train", d.meta_info["memory_snapshot_suffix"])
                return {}
        path = lambda c, r: GlobalPathway(pathway_id=str(r), qa_reward=.5, session_qa_rewards={1: .5, 2: .5, 3: .5}, conversation_id=c)
        meta = {"agent_roles": ["meta_thinking", "reasoning"], "max_num_turns": 4, "split": "train", "freeze_abstractor": True}
        if greedy: meta["do_sample"] = False
        return Trainer(), batches, path, meta, seen
    def call(self, reqs, **kw):
        from selector_pipeline.allocation_rollout import reroll_sessions
        t, b, path, meta, seen = self.build(**kw)
        return reroll_sessions(t, b, [(path(c, r), s) for c, r, s in reqs], 0, meta, 4, 0.7), seen
    def test_groups(self):
        (tr, rec), seen = self.call([("conv-43", 2, 1), ("conv-43", 0, 3), ("conv-47", 1, 2)])
        self.assertEqual(len(tr), 3); d = seen["scored"]
        self.assertEqual(d.batch["source_rollout_idx"].tolist(), [2]*4 + [0]*4 + [1]*4)
        self.assertEqual(d.batch["rollout_idx"].tolist(), [0, 1, 2, 3]*3); self.assertEqual(d.meta_info["memory_load_snapshot_suffix"], "")
        self.assertTrue(d.meta_info["memory_snapshot_suffix"].startswith("alloc_0_"))
        for (sub, rewards, s, stats), r in zip(tr, rec):
            self.assertEqual(len(sub.batch), 4); self.assertAlmostEqual(sum(rewards), 0); self.assertEqual(rewards, sorted(rewards))
            self.assertEqual(r["branch_update_ratio"], [.25]*4); self.assertEqual(r["session_questions"], 2); self.assertEqual(r["previous_questions"], 2*(s-1))
            self.assertEqual(r["branch_session_qa"], [0, .25, .5, .75])
        self.assertEqual(rec[0]["branch_reward"], [0, .25, .5, .75])              # session 1: no earlier questions
        self.assertAlmostEqual(rec[1]["branch_reward"][3], .7*.75 + .3*.25)
        self.assertEqual(len(rec[1]["question_scores"]), 6); json.dumps(rec)
    def test_local_rewards_attach(self):
        from selector_pipeline.separated_trainer import _attach_local_rewards
        (tr, _), _ = self.call([("conv-43", 0, 2)])
        out = _attach_local_rewards(tr, 6, 1.0)
        self.assertNotIn("source_rollout_idx", out[0].batch.keys()); self.assertEqual(out[0].batch["reasoning_turn_level_reward"].shape, (4, 6))
    def test_refuses_greedy(self):
        with self.assertRaisesRegex(ValueError, "identical branches"): self.call([("conv-43", 0, 2)], greedy=True)
    def test_refuses_different_questions(self):
        with self.assertRaisesRegex(ValueError, "different questions"): self.call([("conv-43", 0, 2)], subset=True)
    def test_refuses_repeat(self):
        with self.assertRaises(ValueError): self.call([("conv-43", 0, 2), ("conv-43", 1, 2)])

if __name__ == "__main__": unittest.main()
