"""Shared types for turn-aware Euler trail reconstruction."""

from collections.abc import Hashable, Mapping
from typing import Any, TypedDict

type Node = Hashable
type EdgeKey = Hashable
type EdgeData = dict[str, Any]
type RouteEdge = tuple[Node, Node, EdgeData]
type RequiredSegment = Mapping[str, Any]
type TraversalKey = tuple[Node, Node, EdgeKey]
type CandidatePriority = tuple[float, int, int, int, int, int, float, int]


class InternalEdge(TypedDict):
    """
    Internal representation of one residual Euler edge instance.

    :ivar u: Directed start node of this residual instance.
    :ivar v: Directed end node of this residual instance.
    :ivar k: NetworkX MultiDiGraph edge key.
    :ivar data: Original graph-edge attribute payload.
    :ivar serial: Stable identity used for deterministic tie-breaking.

    Example::
        In: {"u": start, "v": end, "k": 0, "data": edge_data, "serial": 1}
        Out: InternalEdge mapping
    """

    # Directed endpoints of this residual instance.
    u: Node
    v: Node
    # NetworkX MultiDiGraph edge key and original attribute payload.
    k: EdgeKey
    data: EdgeData
    # Stable identity used for deterministic tie-breaking during edge choice.
    serial: int
