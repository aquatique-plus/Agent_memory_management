"""Equivalence checks for speedups B and C (no GPU, no network).

B: answering only the session's own QAs gives the same per_session_f1[session]
   as answering the full cumulative QA list (real LoCoMo stage-2 data).
C: SelectorPipeline with a batch local-rollout runner makes the same choices,
   rewards and selector updates as the sequential loop.
"""
import hashlib
import json
import os
import random
import unittest

from selector_pipeline import GlobalPathway, HierarchicalSelector, LocalRolloutResult, SelectorPipeline

DATA = os.environ.get(
    "STAGE2_TRAIN_PARQUET",
    "/nfs/roberts/scratch/cpsc4880/cpsc4880_hw627/memory2/data/locomo/processed_stage2/train.parquet",
)


def _fake_score(question: str) -> float:
    return int(hashlib.sha256(question.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


class SessionOnlyQATests(unittest.TestCase):
    def test_per_session_f1_unchanged(self):
        import pandas as pd
        from verl.workers.reward_manager import rema

        class _Mem:
            dia_ids_set = set()

        class _FakeManager:
            def get_snapshot(self, **kwargs):
                return _Mem()

        def fake_qa(qa_pair, memory, speakers, session_time, reward_cfg=None):
            s = _fake_score(qa_pair["question"])
            return {
                "question": qa_pair["question"], "gold_answer": "", "predicted_answer": "",
                "response": "", "question_score": s, "bleu_score": s,
                "category": qa_pair.get("category", 0), "evidence": qa_pair.get("evidence"),
                "speaker_1_dia_ids": [], "speaker_2_dia_ids": [], "prompt": "",
            }

        rema.MemoryManager = _FakeManager
        rema.process_single_qa = fake_qa
        cfg = {"max_inner_workers": 1}
        df = pd.read_parquet(DATA)
        checked = 0
        for _, row in df.iterrows():
            qas = json.loads(row["qa_pairs_json"])
            sid = int(row["session_id"])

            def run(qa_pairs):
                out = rema.locomo_score(
                    qa_pairs, row["sample_id"], int(row["chunk_id"]), ["a", "b"], 0, "train",
                    0, "", sid, [], reward_cfg=cfg,
                )
                return out[-1]  # per_session_f1 dict

            full = run(qas)
            subset = rema.filter_qas_for_session(qas, sid)
            sub = run(subset)
            self.assertAlmostEqual(full.get(sid, 0.0), sub.get(sid, 0.0), places=12,
                                   msg=f"{row['sample_id']} session {sid}")
            self.assertLessEqual(len(subset), len(qas))
            checked += 1
        self.assertGreater(checked, 0)
        print(f"per_session_f1 identical on {checked} rows")


class BatchedLocalRolloutTests(unittest.TestCase):
    def _pathways(self):
        rng = random.Random(7)
        out = []
        for conv in ("conv-43", "conv-47"):
            for pid in range(4):
                out.append(GlobalPathway(
                    pathway_id=str(pid), qa_reward=rng.random(),
                    session_qa_rewards={s: rng.random() for s in range(1, 17)},
                    conversation_id=conv,
                ))
        return out

    @staticmethod
    def _result(pathway, session_id):
        x = _fake_score(f"{pathway.conversation_id}/{pathway.pathway_id}/{session_id}")
        return LocalRolloutResult(qa_reward=x, qa_grounded_update_reward=x / 3,
                                  terminal_qa_reward=1 - x, metadata={"s": session_id})

    def _run(self, batched, iterations=5, pipeline_cls=SelectorPipeline):
        pipe = pipeline_cls(selector=HierarchicalSelector(learnability_prior=True),
                                max_pathways=1, max_sessions_per_pathway=2,
                                update_preference_weight=0.25, seed=3, local_qa_weight=0.7)
        pipe.selector.pathway_policy.set_prior(3.0, 0.2)
        pipe.selector.session_policy.set_prior(2.5, 0.2)
        calls, records = [], []
        for _ in range(iterations):
            def single(p, s):
                calls.append((p.conversation_id, p.pathway_id, s))
                return self._result(p, s)

            def batch(reqs):
                calls.extend((p.conversation_id, p.pathway_id, s) for p, s in reqs)
                return [self._result(p, s) for p, s in reqs]

            if batched:
                res = pipe.run_iteration(self._pathways(), single, True,
                                         local_rollout_batch=batch)
            else:
                res = pipe.run_iteration(self._pathways(), single, True)
            records.append((res.selected_sessions,
                            [o.selector_reward for o in res.local_outcomes],
                            list(pipe.selector.session_policy.weights),
                            list(pipe.selector.pathway_policy.weights)))
        return calls, records

    def test_batch_matches_sequential(self):
        # reference: the unmodified pipeline (copied to _pipeline_orig.py for the test)
        from selector_pipeline._pipeline_orig import SelectorPipeline as OrigPipeline
        orig = self._run(False, pipeline_cls=OrigPipeline)
        seq = self._run(False)
        bat = self._run(True)
        for other in (seq, bat):
            self.assertEqual(orig[0], other[0])
            self.assertEqual(orig[1], other[1])
        print(f"pipeline identical over {len(orig[1])} iterations, {len(orig[0])} rollouts")


if __name__ == "__main__":
    unittest.main()
