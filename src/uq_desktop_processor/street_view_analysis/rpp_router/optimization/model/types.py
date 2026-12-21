"""Shared type aliases for the RPP MIP model package."""

from collections.abc import Hashable, Mapping
from typing import Any, Literal

# Graph identity and directed MultiDiGraph edge address.
type Node = Hashable
type EdgeKey = Hashable
type DirectedEdge = tuple[Node, Node, EdgeKey]

# Edge attribute payload and reconstructed route step.
type EdgeData = dict[str, Any]
type RouteEdge = tuple[Node, Node, EdgeData]

# Required-segment metadata consumed by service constraints.
type RequiredSegment = Mapping[str, Any]

# Shared contracts with pipeline / reconstruction code.
type ModelData = dict[str, Any]
type Solution = dict[str, Any]

# Candidate-generation objective selected by the optimization stage.
type ObjectiveMode = Literal[
    "distance",
    "soft",
    "wrong_way_distance",
    "wrong_way_episodes",
    "quality_proxy",
    "diverse_quality",
    "traversals",
]

# OR-Tools variable handle (backend-specific class).
type SolverVar = Any

# Node -> incident eligible directed edges.
type AdjacencyIndex = dict[Node, list[DirectedEdge]]

# Ordered pair of consecutive directed edges (incoming, outgoing).
type TransitionKey = tuple[DirectedEdge, DirectedEdge]
