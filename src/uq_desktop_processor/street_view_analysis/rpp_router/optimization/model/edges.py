"""SCIP solver setup, eligible-edge selection, adjacency indexes, and edge cost coefficients."""

from collections.abc import Mapping, Sequence
from typing import Any, cast

import networkx as nx
from ortools.linear_solver import pywraplp

from ...config import RoutingConfig
from .types import AdjacencyIndex, DirectedEdge, EdgeData, Node, RequiredSegment


def create_configured_solver(time_limit_ms: int | None, mip_gap: float | None, config: RoutingConfig) -> Any:
    """
    Create a SCIP solver with stage-specific time and gap limits.

    :param time_limit_ms: Optional time limit overriding ``config.time_limit_ms``.
    :param mip_gap: Optional optimality gap overriding ``config.mip_gap``.
    :param config: Routing and solver configuration.
    :return: Configured OR-Tools SCIP solver instance.
    :raises RuntimeError: If SCIP cannot be created through OR-Tools.

    Example::
        In: create_configured_solver(None, None, CFG)
        Out: SCIP solver with default time and gap limits
    """
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("Failed to create the SCIP solver through OR-Tools.")

    # Apply stage-specific time and gap limits before adding variables.
    solver.SetTimeLimit(int(config.time_limit_ms if time_limit_ms is None else time_limit_ms))
    effective_mip_gap = config.mip_gap if mip_gap is None else mip_gap
    solver.SetSolverSpecificParametersAsString(f"limits/gap = {effective_mip_gap}\n")
    return solver


def collect_eligible_edges(
    graph: nx.MultiDiGraph, allow_wrong_way: bool
) -> tuple[list[DirectedEdge], dict[DirectedEdge, EdgeData]] | None:
    """
    Filter directed edges eligible for the current optimization stage.

    Legal-only stages drop wrong-way graph edges entirely so the MIP cannot
    select them even as transit.

    :param graph: Directed road network graph.
    :param allow_wrong_way: Whether wrong-way graph edges remain eligible.
    :return: Eligible edges and attribute map, or None when nothing remains.

    Example::
        In: collect_eligible_edges(graph, allow_wrong_way=False)
        Out: (eligible_edges, edge_data_by_edge)
    """
    eligible_edges: list[DirectedEdge] = []
    edge_data_by_edge: dict[DirectedEdge, EdgeData] = {}

    # Filter graph directions according to the current optimization stage.
    graph_edges = cast(Any, graph.edges)
    for start_node, end_node, edge_key, edge_data in graph_edges(keys=True, data=True):
        if not allow_wrong_way and edge_data.get("wrong_way", False):
            continue

        edge = (start_node, end_node, edge_key)
        eligible_edges.append(edge)
        edge_data_by_edge[edge] = edge_data

    if not eligible_edges:
        return None
    return eligible_edges, edge_data_by_edge


def build_adjacency_indexes(
    eligible_edges: Sequence[DirectedEdge],
) -> tuple[set[Node], AdjacencyIndex, AdjacencyIndex]:
    """
    Build node set plus outgoing/incoming adjacency for eligible edges.

    Used later by Euler balance, connectivity flow, and transition constraints.

    :param eligible_edges: Directed edges admitted into the MIP.
    :return: Graph nodes, outgoing adjacency, and incoming adjacency.

    Example::
        In: build_adjacency_indexes(eligible_edges)
        Out: (graph_nodes, outgoing_edges_by_node, incoming_edges_by_node)
    """
    graph_nodes: set[Node] = set()
    outgoing_edges_by_node: AdjacencyIndex = {}
    incoming_edges_by_node: AdjacencyIndex = {}

    # Precompute adjacency used by balance, flow, and transition constraints.
    for edge in eligible_edges:
        start_node, end_node, _ = edge
        graph_nodes.update((start_node, end_node))
        outgoing_edges_by_node.setdefault(start_node, []).append(edge)
        incoming_edges_by_node.setdefault(end_node, []).append(edge)

    return graph_nodes, outgoing_edges_by_node, incoming_edges_by_node


def resolve_endpoint_candidates(
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    graph_nodes: set[Node],
) -> tuple[set[Node], set[Node], set[Node]]:
    """
    Derive required nodes and admissible start/end candidate sets.

    By default both endpoints are chosen among required-segment nodes. A preferred
    start overrides the start-candidate set and is injected into ``graph_nodes``
    when it is not already present.

    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional node forced as the route start.
    :param graph_nodes: Mutable set of nodes touched by eligible edges.
    :return: Required nodes, start candidates, and end candidates.

    Example::
        In: resolve_endpoint_candidates(required_segments, None, graph_nodes)
        Out: (required_nodes, start_candidates, end_candidates)
    """
    required_nodes = {node for segment in required_segments for node in (segment["u"], segment["v"])}
    start_node_candidates = set(required_nodes)
    end_node_candidates = set(required_nodes)

    if preferred_start_node is not None:
        # Force the open trail to begin at the caller-selected depot / start.
        start_node_candidates = {preferred_start_node}
        graph_nodes.add(preferred_start_node)

    return required_nodes, start_node_candidates, end_node_candidates


def build_cost_coefficients(
    eligible_edges: Sequence[DirectedEdge],
    edge_data_by_edge: Mapping[DirectedEdge, EdgeData],
    config: RoutingConfig,
) -> tuple[dict[DirectedEdge, float], dict[DirectedEdge, float]]:
    """
    Build physical distance and wrong-way-weighted soft edge costs.

    Soft costs inflate wrong-way edges for quality-oriented objectives without
    changing the hard physical distance expression used by caps and reporting.

    :param eligible_edges: Directed edges admitted into the MIP.
    :param edge_data_by_edge: Graph-edge attribute mapping.
    :param config: Routing configuration with wrong-way distance multiplier.
    :return: Physical distance coefficients and soft cost coefficients.

    Example::
        In: build_cost_coefficients(eligible_edges, edge_data_by_edge, CFG)
        Out: (distance_coefficients, soft_cost_coefficients)
    """
    distance_coefficients = {edge: float(edge_data_by_edge[edge].get("length_m", 0.0)) for edge in eligible_edges}

    # Soft costs keep legal meters unchanged and inflate wrong-way meters.
    soft_cost_coefficients = {
        edge: distance_coefficients[edge]
        * (max(1.0, config.wrong_way_distance_multiplier) if edge_data_by_edge[edge].get("wrong_way", False) else 1.0)
        for edge in eligible_edges
    }
    return distance_coefficients, soft_cost_coefficients
