from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol, Sequence

from .pipeline import (
    GlobalPathway,
    LocalOutcome,
    LocalRolloutResult,
    SelectorPipeline,
)
from .selector import HierarchicalSelector


class MemoryR2Backend(Protocol):
    """Adapter contract implemented by the Memory-R2 trainer integration."""

    def generate_global_rollouts(self) -> Sequence[GlobalPathway]:
        """Generate the global pathways and QA scores for one training iteration."""
        ...

    def local_rollout(
        self,
        pathway: GlobalPathway,
        session_id: int,
    ) -> LocalRolloutResult:
        """Rerun the selected session from its pre-session memory snapshot."""
        ...

    def update_reasoning(
        self,
        global_pathways: Sequence[GlobalPathway],
        local_outcomes: Sequence[LocalOutcome],
    ) -> None:
        """Apply Memory-R2's PPO/GRPO update to reasoning-model trajectories."""
        ...


class SelectorTrainer:
    """Coordinates selector updates with a Memory-R2 rollout/PPO backend."""

    def __init__(
        self,
        backend: MemoryR2Backend,
        pipeline: SelectorPipeline,
        checkpoint_path: str | Path,
        metrics_path: str | Path | None = None,
    ) -> None:
        self.backend = backend
        self.pipeline = pipeline
        self.checkpoint_path = Path(checkpoint_path)
        self.metrics_path = Path(metrics_path) if metrics_path else None
        self.iteration = 0

    def train_iteration(self) -> dict:
        global_pathways = tuple(self.backend.generate_global_rollouts())
        result = self.pipeline.run_iteration(
            global_pathways=global_pathways,
            local_rollout=self.backend.local_rollout,
            train_selector=True,
        )

        # The backend owns Memory-R2's PPO optimizer and must update reasoning
        # from both global trajectories and the selected local trajectories.
        self.backend.update_reasoning(global_pathways, result.local_outcomes)

        self.iteration += 1
        self.pipeline.selector.save(self.checkpoint_path)
        record = {
            "iteration": self.iteration,
            "global_pathway_count": len(global_pathways),
            "selected_pathways": result.selected_pathways,
            "selected_sessions": result.selected_sessions,
            "mean_global_qa_reward": result.mean_global_qa_reward,
            "mean_local_qa_improvement": result.mean_local_qa_improvement,
            "local_outcomes": [asdict(outcome) for outcome in result.local_outcomes],
            "pathway_policy": self.pipeline.selector.pathway_policy.state_dict(),
            "session_policy": self.pipeline.selector.session_policy.state_dict(),
        }
        self._append_metrics(record)
        return record

    def train(self, iterations: int) -> list[dict]:
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        return [self.train_iteration() for _ in range(iterations)]

    def _append_metrics(self, record: dict) -> None:
        if self.metrics_path is None:
            print(json.dumps(record, ensure_ascii=False))
            return
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as metrics_file:
            metrics_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_backend(factory_path: str, args: argparse.Namespace) -> MemoryR2Backend:
    module_name, separator, factory_name = factory_path.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("--backend must use the format 'module.path:factory_name'")
    factory = getattr(importlib.import_module(module_name), factory_name)
    backend = factory(args)
    for method_name in (
        "generate_global_rollouts",
        "local_rollout",
        "update_reasoning",
    ):
        if not callable(getattr(backend, method_name, None)):
            raise TypeError(f"backend factory must provide callable {method_name}()")
    return backend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the hierarchical selector around a Memory-R2 backend."
    )
    parser.add_argument(
        "--backend",
        required=True,
        help="Python factory in module.path:factory_name form.",
    )
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--max-pathways", type=int, default=1)
    parser.add_argument("--max-sessions-per-pathway", type=int, default=1)
    parser.add_argument("--selector-learning-rate", type=float, default=0.05)
    parser.add_argument("--baseline-momentum", type=float, default=0.9)
    parser.add_argument("--update-preference-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selector-checkpoint", default="selector.json")
    parser.add_argument("--metrics-jsonl", default="selector_metrics.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")
    if args.selector_learning_rate <= 0:
        raise ValueError("--selector-learning-rate must be positive")
    if not 0 <= args.baseline_momentum < 1:
        raise ValueError("--baseline-momentum must be in [0, 1)")

    backend = _load_backend(args.backend, args)
    selector_path = Path(args.selector_checkpoint)
    if selector_path.exists():
        selector = HierarchicalSelector.load(selector_path)
    else:
        selector = HierarchicalSelector()
        selector.pathway_policy.learning_rate = args.selector_learning_rate
        selector.session_policy.learning_rate = args.selector_learning_rate
        selector.pathway_policy.baseline_momentum = args.baseline_momentum
        selector.session_policy.baseline_momentum = args.baseline_momentum

    pipeline = SelectorPipeline(
        selector=selector,
        max_pathways=args.max_pathways,
        max_sessions_per_pathway=args.max_sessions_per_pathway,
        update_preference_weight=args.update_preference_weight,
        seed=args.seed,
    )
    trainer = SelectorTrainer(
        backend=backend,
        pipeline=pipeline,
        checkpoint_path=selector_path,
        metrics_path=args.metrics_jsonl,
    )
    trainer.train(args.iterations)


if __name__ == "__main__":
    main()
