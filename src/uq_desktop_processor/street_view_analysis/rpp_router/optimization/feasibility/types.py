"""Shared types and helpers for legal-route feasibility analysis."""

from collections.abc import Hashable, Mapping
from typing import Any, TypedDict

import networkx as nx

# Graph identity and directed MultiDiGraph edge address.
type Node = Hashable
type EdgeKey = Hashable
type DirectedEdge = tuple[Node, Node, EdgeKey]

# Edge attribute payload and edge-with-data tuple used for SCC bridges.
type EdgeData = dict[str, Any]
type GraphEdge = tuple[Node, Node, EdgeKey, EdgeData]

# Required-segment metadata and shared solver / analysis contracts.
type RequiredSegment = Mapping[str, Any]
type LegalAnalysis = dict[str, Any]
type Solution = dict[str, Any]

# Ordered pair of SCC indexes for a directed condensation-DAG edge.
type ComponentPair = tuple[int, int]


class _CondensationContext(TypedDict):
    """Legal graph condensed into an SCC DAG with cross-component bridges."""

    # Legal-only road graph used by feasibility and constructive fallback.
    legal_graph: nx.MultiDiGraph
    # Node sets for each strongly connected component.
    strongly_connected_components: list[set[Node]]
    # Node -> SCC index mapping.
    component_by_node: dict[Node, int]
    # Condensation DAG of SCC indexes.
    condensation_graph: nx.DiGraph
    # Legal bridges grouped by (source SCC, destination SCC).
    cross_component_edges: dict[ComponentPair, list[GraphEdge]]


class _RequiredClassification(TypedDict):
    """Required segments split into SCC-internal and unique SCC crossings."""

    # SCCs that contain at least one required endpoint / internal segment.
    required_components: set[int]
    # Required segments that must be served entirely inside one SCC.
    internal_required_segments: dict[int, list[RequiredSegment]]
    # Unique required one-way transitions between SCC pairs.
    required_cross_component_segments: dict[ComponentPair, RequiredSegment]
    # Number of required SCCs plus required crossings that a DAG path must cover.
    total_requirement_count: int


class _DagPathSearch(TypedDict):
    """Best condensation-DAG path found by requirement-covering DP."""

    # Highest requirement-coverage reward achieved by any DAG path.
    best_reward: int
    # End SCC of the best path, or None when the DAG is empty.
    end_component: int | None
    # Forced start SCC when a preferred start node is supplied.
    start_component: int | None
    # DP predecessor pointers used to reconstruct the winning path.
    predecessor_by_component: dict[int, int | None]
    # Best reward / cost labels at each condensation node.
    best_reward_by_component: dict[int, int]
    best_cost_by_component: dict[int, float]


def _get_legal_required_orientation(segment: RequiredSegment) -> DirectedEdge | None:
    """
    Return the legal directed edge for a one-way required segment.

    Bidirectional segments have no unique legal orientation and return None.

    :param segment: Required-segment metadata.
    :return: ``(u, v, key)`` for a one-way segment, otherwise None.
    """
    # Bidirectional segments have no single legal orientation.
    if segment["is_twoway"]:
        return None

    if segment["is_oneway_rev"]:
        return segment["v"], segment["u"], segment["key_rev"]

    return segment["u"], segment["v"], segment["key_fwd"]
