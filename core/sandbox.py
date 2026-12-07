"""Execution guard for organism code.

Honesty note (v0.2): organisms are Python objects inside the simulation
process. This module isolates *failures* (an exception cannot stop the world),
enforces *structural budgets* and records errors. It does **not** provide
operating-system isolation and does not claim to; real process-level isolation
belongs to the security layer planned for v0.7.
"""

import traceback

from cognition.contract import BudgetExceeded, Limits


class Sandbox:
    @staticmethod
    def execute_safely(func, *args, **kwargs):
        """Run a callable, catching any exception so the world stays stable.

        Returns ``(result, error)`` where ``error`` is ``(exception, traceback)``.
        """
        try:
            return func(*args, **kwargs), None
        except Exception as exc:  # noqa: BLE001 - deliberate containment
            tb = traceback.format_exc()
            return None, (exc, tb)

    @staticmethod
    def enforce_limits(architecture, limits=None):
        """Reject structures that exceed the configured budgets."""
        limits = limits or getattr(architecture, "limits", None) or Limits()
        components = architecture.component_count()
        connections = architecture.connection_count()
        if components > limits.max_components:
            raise BudgetExceeded(
                "architecture has %d components (limit %d)" % (components, limits.max_components)
            )
        if connections > limits.max_connections:
            raise BudgetExceeded(
                "architecture has %d connections (limit %d)" % (connections, limits.max_connections)
            )
        return True

    @staticmethod
    def summarise_error(error):
        """Short, loggable description of an error tuple from ``execute_safely``."""
        if not error:
            return None
        exc, tb = error
        return {"type": type(exc).__name__, "message": str(exc), "traceback": tb.strip().splitlines()[-1:]}
