"""v0.1 compatibility surface.

In v0.1 every organism received the graph architecture hardcoded here. The
implementation now lives in :mod:`cognition.graph` and is only *one* registered
architecture; this module keeps the old import path working, and constructs the
old default topology when called with no arguments, exactly as v0.1 did.
"""

from cognition.graph import CognitiveNode, GraphArchitecture

__all__ = ["CognitiveArchitecture", "CognitiveNode", "GraphArchitecture"]


class CognitiveArchitecture(GraphArchitecture):
    """The v0.1 default graph, preserved under its old name."""

    def __init__(self, limits=None):
        super().__init__(limits=limits, build_default=True)

    @classmethod
    def from_dict(cls, data, limits=None):
        return super().from_dict(data or {}, limits=limits)
