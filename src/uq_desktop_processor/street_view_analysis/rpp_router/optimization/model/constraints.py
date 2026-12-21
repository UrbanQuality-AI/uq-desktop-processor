"""Core MIP variables and structural constraints for the RPP model."""

from collections.abc import Mapping, Sequence
from typing import Any

import networkx as nx

from ...config import RoutingConfig
from ...scoring import _calculate_transition_score_m
from .types import (
    AdjacencyIndex,
    DirectedEdge,
    EdgeData,
    Node,
    RequiredSegment,
    RouteEdge,
    SolverVar,
    TransitionKey,
)


def add_traversal_and_endpoint_variables(
    solver: Any,
    eligible_edges: Sequence[DirectedEdge],
    start_node_candidates: set[Node],
    end_node_candidates: set[Node],
    graph_nodes: set[Node],
) -> tuple[dict[DirectedEdge, SolverVar], dict[Node, SolverVar], dict[Node, SolverVar]] | None:
    """
    Create traversal multiplicities and binary start/end selectors.

    Exactly one start node and one end node must be selected. Traversal counts
    are unbounded non-negative integers so edges may be reused as transit.

    :param solver: Configured OR-Tools SCIP solver.
    :param eligible_edges: Directed edges admitted into the MIP.
    :param start_node_candidates: Nodes allowed as the route start.
    :param end_node_candidates: Nodes allowed as the route end.
    :param graph_nodes: Nodes present in the eligible edge set.
    :return: Traversal, start, and end variable maps, or None when no endpoints remain.

    Example::
        In: add_traversal_and_endpoint_variables(solver, eligible_edges, starts, ends, nodes)
        Out: (edge_count_variables, start_node_variables, end_node_variables)
    """
    # Directed traversal multiplicity for every eligible edge.
    edge_count_variables = {
        edge: solver.IntVar(0.0, solver.infinity(), f"x_{index}") for index, edge in enumerate(eligible_edges)
    }

    # Select exactly one route start and one route end.
    start_node_variables = {
        node: solver.IntVar(0.0, 1.0, f"s_{index}")
        for index, node in enumerate(sorted(start_node_candidates, key=str))
        if node in graph_nodes
    }
    end_node_variables = {
        node: solver.IntVar(0.0, 1.0, f"t_{index}")
        for index, node in enumerate(sorted(end_node_candidates, key=str))
        if node in graph_nodes
    }

    if not start_node_variables or not end_node_variables:
        return None

    solver.Add(solver.Sum(start_node_variables.values()) == 1)
    solver.Add(solver.Sum(end_node_variables.values()) == 1)
    return edge_count_variables, start_node_variables, end_node_variables


def add_euler_balance_constraints(
    solver: Any,
    graph_nodes: set[Node],
    edge_count_variables: Mapping[DirectedEdge, SolverVar],
    start_node_variables: Mapping[Node, SolverVar],
    end_node_variables: Mapping[Node, SolverVar],
    outgoing_edges_by_node: AdjacencyIndex,
    incoming_edges_by_node: AdjacencyIndex,
) -> None:
    """
    Enforce open-trail / closed-circuit degree balance at every node.

    Outgoing minus incoming equals ``+1`` at the start, ``-1`` at the end, and
    ``0`` elsewhere. Identical start and end yield a closed Euler circuit.

    :param solver: Configured OR-Tools SCIP solver.
    :param graph_nodes: Nodes present in the eligible edge set.
    :param edge_count_variables: Traversal multiplicity variables.
    :param start_node_variables: Binary start-node selectors.
    :param end_node_variables: Binary end-node selectors.
    :param outgoing_edges_by_node: Outgoing eligible edges by node.
    :param incoming_edges_by_node: Incoming eligible edges by node.
    :return: None.

    Example::
        In: add_euler_balance_constraints(solver, nodes, edge_counts, starts, ends, outgoing, incoming)
        Out: None (degree-balance constraints installed)
    """
    # Euler balance: open trail when endpoints differ, closed circuit otherwise.
    for node in graph_nodes:
        outgoing_count = solver.Sum(edge_count_variables[edge] for edge in outgoing_edges_by_node.get(node, []))
        incoming_count = solver.Sum(edge_count_variables[edge] for edge in incoming_edges_by_node.get(node, []))
        solver.Add(
            outgoing_count - incoming_count == start_node_variables.get(node, 0) - end_node_variables.get(node, 0)
        )


def service_edges_for_segment(
    segment: RequiredSegment, allow_wrong_way: bool, service_wrong_way: bool
) -> tuple[DirectedEdge, ...]:
    """
    Return admissible service orientations for one required segment.

    Two-way segments may be served in either direction. One-way segments keep
    their legal orientation unless wrong-way service is explicitly enabled.

    :param segment: Required-segment metadata with forward/reverse keys.
    :param allow_wrong_way: Whether wrong-way graph edges are eligible at all.
    :param service_wrong_way: Whether required segments may be served wrong-way.
    :return: Ordered tuple of admissible directed service edges.

    Example::
        In: service_edges_for_segment(segment, allow_wrong_way=False, service_wrong_way=False)
        Out: ((u, v, key_fwd), (v, u, key_rev))
    """
    forward_edge: DirectedEdge = (segment["u"], segment["v"], segment["key_fwd"])
    reverse_edge: DirectedEdge = (segment["v"], segment["u"], segment["key_rev"])

    # Choose admissible service orientations for this required segment.
    if segment["is_twoway"]:
        return forward_edge, reverse_edge
    if service_wrong_way and allow_wrong_way:
        return forward_edge, reverse_edge
    if segment["is_oneway_rev"]:
        return (reverse_edge,)
    return (forward_edge,)


def add_required_service_constraints(
    solver: Any,
    required_segments: Sequence[RequiredSegment],
    edge_count_variables: Mapping[DirectedEdge, SolverVar],
    eligible_edge_set: set[DirectedEdge],
    allow_wrong_way: bool,
    service_wrong_way: bool,
) -> bool:
    """
    Require every required segment to be traversed in an admissible direction.

    :param solver: Configured OR-Tools SCIP solver.
    :param required_segments: Required road segments that must be served.
    :param edge_count_variables: Traversal multiplicity variables.
    :param eligible_edge_set: Set of edges admitted into the MIP.
    :param allow_wrong_way: Whether wrong-way graph edges are eligible at all.
    :param service_wrong_way: Whether required segments may be served wrong-way.
    :return: False when any segment has no admissible eligible edge.

    Example::
        In: add_required_service_constraints(solver, required_segments, edge_counts, eligible, False, False)
        Out: True
    """
    for segment in required_segments:
        service_variables = [
            edge_count_variables[service_edge]
            for service_edge in service_edges_for_segment(segment, allow_wrong_way, service_wrong_way)
            if service_edge in eligible_edge_set
        ]

        # A missing service edge makes the whole model infeasible at build time.
        if not service_variables:
            return False

        solver.Add(solver.Sum(service_variables) >= 1)

    return True


def add_connectivity_flow_constraints(
    solver: Any,
    eligible_edges: Sequence[DirectedEdge],
    graph_nodes: set[Node],
    required_nodes: set[Node],
    edge_count_variables: Mapping[DirectedEdge, SolverVar],
    start_node_variables: Mapping[Node, SolverVar],
    outgoing_edges_by_node: AdjacencyIndex,
    incoming_edges_by_node: AdjacencyIndex,
) -> None:
    """
    Add single-commodity flow that reaches every required node from the start.

    Flow may travel only on edges with positive traversal count, preventing
    disconnected traversal multisets that still satisfy local degree balance.

    :param solver: Configured OR-Tools SCIP solver.
    :param eligible_edges: Directed edges admitted into the MIP.
    :param graph_nodes: Nodes present in the eligible edge set.
    :param required_nodes: Nodes that must remain reachable from the start.
    :param edge_count_variables: Traversal multiplicity variables.
    :param start_node_variables: Binary start-node selectors.
    :param outgoing_edges_by_node: Outgoing eligible edges by node.
    :param incoming_edges_by_node: Incoming eligible edges by node.
    :return: None.

    Example::
        In: add_connectivity_flow_constraints(solver, edges, nodes, required_nodes, edge_counts, starts, outgoing, incoming)
        Out: None (connectivity-flow constraints installed)
    """
    # Connectivity flow makes every required node reachable through traversed edges.
    maximum_connectivity_flow = max(1, len(required_nodes))
    connectivity_flow_variables = {
        edge: solver.NumVar(0.0, float(maximum_connectivity_flow), f"f_{index}")
        for index, edge in enumerate(eligible_edges)
    }

    # Flow may travel only on edges that are actually traversed.
    for edge in eligible_edges:
        solver.Add(connectivity_flow_variables[edge] <= float(maximum_connectivity_flow) * edge_count_variables[edge])

    for node in graph_nodes:
        incoming_flow = solver.Sum(connectivity_flow_variables[edge] for edge in incoming_edges_by_node.get(node, []))
        outgoing_flow = solver.Sum(connectivity_flow_variables[edge] for edge in outgoing_edges_by_node.get(node, []))
        # Required nodes consume one unit; the selected start supplies the pool.
        node_demand = 1.0 if node in required_nodes else 0.0
        start_supply = float(maximum_connectivity_flow) * start_node_variables.get(node, 0)
        solver.Add(incoming_flow - outgoing_flow == node_demand - start_supply)


def add_transition_model(
    solver: Any,
    graph: nx.MultiDiGraph,
    eligible_edges: Sequence[DirectedEdge],
    graph_nodes: set[Node],
    edge_data_by_edge: Mapping[DirectedEdge, EdgeData],
    edge_count_variables: Mapping[DirectedEdge, SolverVar],
    start_node_variables: Mapping[Node, SolverVar],
    end_node_variables: Mapping[Node, SolverVar],
    outgoing_edges_by_node: AdjacencyIndex,
    incoming_edges_by_node: AdjacencyIndex,
    config: RoutingConfig,
) -> tuple[
    dict[TransitionKey, SolverVar],
    dict[TransitionKey, float],
    dict[DirectedEdge, SolverVar],
    dict[DirectedEdge, SolverVar],
]:
    """
    Model edge-to-edge transitions plus first/last edge indicators.

    Needed for maneuver objectives and wrong-way episode counting. Each traversal
    of an edge is accounted for either as a transition into a successor or as the
    route's last edge (and symmetrically for predecessors / first edge).

    :param solver: Configured OR-Tools SCIP solver.
    :param graph: Directed road network graph.
    :param eligible_edges: Directed edges admitted into the MIP.
    :param graph_nodes: Nodes present in the eligible edge set.
    :param edge_data_by_edge: Graph-edge attribute mapping.
    :param edge_count_variables: Traversal multiplicity variables.
    :param start_node_variables: Binary start-node selectors.
    :param end_node_variables: Binary end-node selectors.
    :param outgoing_edges_by_node: Outgoing eligible edges by node.
    :param incoming_edges_by_node: Incoming eligible edges by node.
    :param config: Routing configuration used for transition scores.
    :return: Transition variables, coefficients, first-edge vars, last-edge vars.

    Example::
        In: add_transition_model(solver, graph, edges, nodes, edge_data, edge_counts, starts, ends, outgoing, incoming, CFG)
        Out: (transition_variables, transition_coefficients, first_edge_variables, last_edge_variables)
    """
    transition_variables: dict[TransitionKey, SolverVar] = {}
    transition_coefficients: dict[TransitionKey, float] = {}
    first_edge_variables: dict[DirectedEdge, SolverVar] = {}
    last_edge_variables: dict[DirectedEdge, SolverVar] = {}

    # Exactly one first edge and one last edge define the open trail endpoints.
    for index, edge in enumerate(eligible_edges):
        first_edge_variables[edge] = solver.IntVar(0.0, 1.0, f"first_{index}")
        last_edge_variables[edge] = solver.IntVar(0.0, 1.0, f"last_{index}")

    solver.Add(solver.Sum(first_edge_variables.values()) == 1)
    solver.Add(solver.Sum(last_edge_variables.values()) == 1)

    transition_serial = 0

    # Create a transition variable for every admissible consecutive edge pair.
    for node in graph_nodes:
        incoming_edges = incoming_edges_by_node.get(node, [])
        outgoing_edges = outgoing_edges_by_node.get(node, [])

        for incoming_edge in incoming_edges:
            incoming_data = edge_data_by_edge[incoming_edge]
            previous_route_edge: RouteEdge = (incoming_edge[0], incoming_edge[1], incoming_data)

            for outgoing_edge in outgoing_edges:
                outgoing_data = edge_data_by_edge[outgoing_edge]
                next_route_edge: RouteEdge = (outgoing_edge[0], outgoing_edge[1], outgoing_data)
                transition_pair = (incoming_edge, outgoing_edge)
                transition_variables[transition_pair] = solver.IntVar(0.0, solver.infinity(), f"z_{transition_serial}")
                transition_coefficients[transition_pair] = _calculate_transition_score_m(
                    graph, previous_route_edge, next_route_edge, config
                )
                transition_serial += 1

    # Link transition multiplicities with edge traversal counts and endpoints.
    for edge in eligible_edges:
        start_node, end_node, _ = edge

        successor_variables = [
            transition_variables[(edge, successor_edge)]
            for successor_edge in outgoing_edges_by_node.get(end_node, [])
            if (edge, successor_edge) in transition_variables
        ]
        predecessor_variables = [
            transition_variables[(predecessor_edge, edge)]
            for predecessor_edge in incoming_edges_by_node.get(start_node, [])
            if (predecessor_edge, edge) in transition_variables
        ]

        # Each traversal continues to a successor or ends the route here.
        solver.Add(solver.Sum(successor_variables) + last_edge_variables[edge] == edge_count_variables[edge])
        # Each traversal arrives from a predecessor or starts the route here.
        solver.Add(solver.Sum(predecessor_variables) + first_edge_variables[edge] == edge_count_variables[edge])
        # First/last edges may only appear at the selected start/end nodes.
        solver.Add(first_edge_variables[edge] <= start_node_variables.get(start_node, 0))
        solver.Add(last_edge_variables[edge] <= end_node_variables.get(end_node, 0))

    return (
        transition_variables,
        transition_coefficients,
        first_edge_variables,
        last_edge_variables,
    )


def build_wrong_way_episode_expression(
    solver: Any,
    edge_data_by_edge: Mapping[DirectedEdge, EdgeData],
    transition_variables: Mapping[TransitionKey, SolverVar],
    first_edge_variables: Mapping[DirectedEdge, SolverVar],
    requires_transition_model: bool,
) -> Any:
    """
    Build the linear expression counting wrong-way episodes.

    An episode starts on the first edge when that edge is wrong-way, or at any
    legal -> wrong-way transition later in the route.

    :param solver: Configured OR-Tools SCIP solver.
    :param edge_data_by_edge: Graph-edge attribute mapping.
    :param transition_variables: Consecutive-edge transition variables.
    :param first_edge_variables: Binary first-edge indicators.
    :param requires_transition_model: Whether transition variables were created.
    :return: Linear expression equal to the wrong-way episode proxy count.

    Example::
        In: build_wrong_way_episode_expression(solver, edge_data, transitions, first_edges, True)
        Out: linear expression counting wrong-way episodes
    """
    wrong_way_episode_terms: list[Any] = []

    # A wrong-way episode starts on the first edge or at legal -> wrong-way transition.
    if requires_transition_model:
        wrong_way_episode_terms.extend(
            variable
            for edge, variable in first_edge_variables.items()
            if edge_data_by_edge[edge].get("wrong_way", False)
        )
        wrong_way_episode_terms.extend(
            variable
            for (previous_edge, next_edge), variable in transition_variables.items()
            if not edge_data_by_edge[previous_edge].get("wrong_way", False)
            and edge_data_by_edge[next_edge].get("wrong_way", False)
        )

    return solver.Sum(wrong_way_episode_terms)
