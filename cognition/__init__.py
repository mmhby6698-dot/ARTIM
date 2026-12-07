"""BazoSho v0.2 - free cognitive architecture package.

Nothing in this package is compulsory for an organism: the world engine only
talks to :class:`cognition.contract.CognitiveArchitecture`. Concrete
architectures (graph, rule table, state machine, reflex, user supplied) are
interchangeable plugins registered in :mod:`cognition.registry`.
"""

from cognition.contract import (
    Action,
    ArchitectureError,
    BudgetExceeded,
    CognitiveArchitecture,
    Limits,
)
from cognition.registry import (
    architecture_from_dict,
    architecture_types,
    available_architectures,
    create_architecture,
    create_default,
    register_architecture,
)

__all__ = [
    "Action",
    "ArchitectureError",
    "BudgetExceeded",
    "CognitiveArchitecture",
    "Limits",
    "architecture_from_dict",
    "architecture_types",
    "available_architectures",
    "create_architecture",
    "create_default",
    "register_architecture",
]
