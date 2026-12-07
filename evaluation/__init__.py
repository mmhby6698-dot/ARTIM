"""Resource-aware cognitive evaluation (v0.8)."""

from evaluation.benchmark import (
    TASK_SPECS,
    compare_architectures,
    evaluate_architecture,
    run_rule_discovery,
    run_social_task,
    run_task,
)

__all__ = [
    "TASK_SPECS",
    "compare_architectures",
    "evaluate_architecture",
    "run_rule_discovery",
    "run_social_task",
    "run_task",
]
