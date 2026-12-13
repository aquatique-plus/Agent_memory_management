import random
import tempfile
import unittest
from pathlib import Path

from selector_pipeline import (
    GlobalPathway,
    HierarchicalSelector,
    LinearSoftmaxPolicy,
    LocalRolloutResult,
    SelectorPipeline,
)
from selector_pipeline.train import SelectorTrainer


class LinearSoftmaxPolicyTests(unittest.TestCase):
    def test_deterministic_selection_uses_learned_scores(self):
        policy = LinearSoftmaxPolicy(feature_size=2)
        policy.weights = [0.0, 1.0]
        decisions = policy.select(
            [("low", (1.0, 0.1)), ("high", (1.0, 0.9))],
            budget=1,
            rng=random.Random(1),
            deterministic=True,
        )
        self.assertEqual([decision.candidate_id for decision in decisions], ["high"])

    def test_positive_reward_updates_sampled_action_preference(self):
        policy = LinearSoftmaxPolicy(feature_size=2, learning_rate=0.1)
        decisions = policy.select(
            [("x", (1.0, 0.0)), ("y", (0.0, 1.0))],
            budget=1,
            rng=random.Random(0),
        )
        selected_id = decisions[0].candidate_id
        policy.update(decisions, {selected_id: 1.0})

        self.assertTrue(any(weight != 0.0 for weight in policy.weights))
        self.assertTrue(policy.baseline_initialized)

    def test_selector_checkpoint_round_trip(self):
        selector = HierarchicalSelector()
        selector.pathway_policy.weights = [0.1, 0.2, 0.3, 0.4, 0.5]
        selector.session_policy.baseline = 0.25
        selector.session_policy.baseline_initialized = True

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "selector.json"
            selector.save(path)
            restored = HierarchicalSelector.load(path)

        self.assertEqual(restored.pathway_policy.weights, selector.pathway_policy.weights)
        self.assertEqual(restored.session_policy.baseline, 0.25)
        self.assertTrue(restored.session_policy.baseline_initialized)


class SelectorPipelineTests(unittest.TestCase):
    def test_deterministic_mode_selects_high_pathway_and_weak_session(self):
        selector = HierarchicalSelector()
        pipeline = SelectorPipeline(
            selector=selector,
            max_pathways=1,
            max_sessions_per_pathway=1,
        )
        result = pipeline.run_iteration(
            [
                GlobalPathway(
                    "r0",
                    0.6,
                    {1: 0.5, 2: 0.8},
                    conversation_id="c0",
                ),
                GlobalPathway(
                    "r1",
                    0.9,
                    {1: 0.4, 2: 0.7},
                    conversation_id="c0",
                ),
            ],
            lambda _pathway, _session_id: LocalRolloutResult(qa_reward=0.7),
            train_selector=False,
        )

        self.assertEqual(result.selected_pathways, (("c0", "r1"),))
        self.assertEqual(result.selected_sessions, (("c0", "r1", 1),))
        self.assertEqual(result.local_outcomes[0].pathway_rank, 1)
        self.assertEqual(result.local_outcomes[0].session_rank, 1)

    def test_cross_pathway_disagreement_is_selector_feature(self):
        selector = HierarchicalSelector()
        pipeline = SelectorPipeline(
            selector=selector,
            max_pathways=1,
            max_sessions_per_pathway=1,
        )
        pathway = GlobalPathway(
            "r0",
            0.7,
            {1: 0.6, 2: 0.55},
            conversation_id="c0",
        )
        siblings = [
            pathway,
            GlobalPathway(
                "r1",
                0.8,
                {1: 1.0, 2: 0.55},
                conversation_id="c0",
            ),
        ]
        session_candidates = pipeline._session_candidates(
            pathway,
            siblings,
            pipeline._pathway_key("c0", "r0"),
        )
        candidate_1 = next(features for name, features, *_ in session_candidates if name.endswith("::1"))
        candidate_2 = next(features for name, features, *_ in session_candidates if name.endswith("::2"))

        self.assertGreater(candidate_1[3], candidate_2[3])

    def test_pathway_ids_can_repeat_across_conversations(self):
        pipeline = SelectorPipeline(max_pathways=1, max_sessions_per_pathway=0)
        result = pipeline.run_iteration(
            [
                GlobalPathway("r0", 0.5, {1: 0.5}, conversation_id="c0"),
                GlobalPathway("r0", 0.6, {1: 0.6}, conversation_id="c1"),
            ],
            lambda *_: self.fail("zero session budget should skip local rollout"),
            train_selector=False,
        )
        self.assertEqual(len(result.selected_pathways), 2)

    def test_terminal_qa_delta_is_used_when_backend_returns_it(self):
        pipeline = SelectorPipeline(
            selector=HierarchicalSelector(),
            max_pathways=1,
            max_sessions_per_pathway=1,
            update_preference_weight=0.0,
        )
        result = pipeline.run_iteration(
            [GlobalPathway("r0", 0.5, {1: 0.6})],
            lambda *_: LocalRolloutResult(
                qa_reward=0.7,
                terminal_qa_reward=0.8,
            ),
            train_selector=False,
        )
        outcome = result.local_outcomes[0]
        self.assertAlmostEqual(outcome.qa_improvement, 0.1)
        self.assertAlmostEqual(outcome.terminal_qa_improvement, 0.3)
        self.assertAlmostEqual(outcome.selector_reward, 0.3)

    def test_update_preference_signal_is_added_to_terminal_qa_delta(self):
        pipeline = SelectorPipeline(
            selector=HierarchicalSelector(),
            max_pathways=1,
            max_sessions_per_pathway=1,
            update_preference_weight=0.5,
        )
        pathway = GlobalPathway("r0", 0.5, {1: 0.5})

        improved = pipeline.run_iteration(
            [pathway],
            lambda *_: LocalRolloutResult(
                qa_reward=0.5,
                qa_grounded_update_reward=0.4,
                terminal_qa_reward=0.7,
            ),
            train_selector=False,
        )
        regressed = pipeline.run_iteration(
            [pathway],
            lambda *_: LocalRolloutResult(
                qa_reward=0.5,
                qa_grounded_update_reward=0.0,
                terminal_qa_reward=0.4,
            ),
            train_selector=False,
        )

        self.assertAlmostEqual(improved.local_outcomes[0].selector_reward, 0.4)
        self.assertAlmostEqual(regressed.local_outcomes[0].selector_reward, -0.1)

    def test_reasoning_backend_is_updated_and_selector_checkpoint_saved(self):
        class FakeBackend:
            def __init__(self):
                self.reasoning_updates = []

            def generate_global_rollouts(self):
                return [
                    GlobalPathway(
                        "r0",
                        0.5,
                        {1: 0.5, 2: 0.4},
                        conversation_id="c0",
                    ),
                    GlobalPathway(
                        "r1",
                        0.6,
                        {1: 0.6, 2: 0.5},
                        conversation_id="c0",
                    ),
                ]

            def local_rollout(self, _pathway, _session_id):
                return LocalRolloutResult(qa_reward=0.8)

            def update_reasoning(self, pathways, outcomes):
                self.reasoning_updates.append((pathways, outcomes))

        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "selector.json"
            trainer = SelectorTrainer(
                backend,
                SelectorPipeline(max_pathways=1, max_sessions_per_pathway=1, seed=2),
                checkpoint,
            )
            record = trainer.train_iteration()

            self.assertTrue(checkpoint.exists())
            self.assertEqual(record["iteration"], 1)
            self.assertEqual(len(backend.reasoning_updates), 1)
            self.assertEqual(len(backend.reasoning_updates[0][1]), 1)


if __name__ == "__main__":
    unittest.main()
