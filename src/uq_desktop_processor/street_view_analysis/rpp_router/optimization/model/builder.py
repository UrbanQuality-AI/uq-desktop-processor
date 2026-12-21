"""Orchestration for assembling the complete RPP MIP model."""

from collections.abc import Sequence
from typing import Any, TypedDict

import networkx as nx

from ...config import CFG, RoutingConfig
from .constraints import (
    add_connectivity_flow_constraints,
    add_euler_balance_constraints,
    add_required_service_constraints,
    add_transition_model,
    add_traversal_and_endpoint_variables,
    build_wrong_way_episode_expression,
)
from .edges import (
    build_adjacency_indexes,
    build_cost_coefficients,
    collect_eligible_edges,
    create_configured_solver,
    resolve_endpoint_candidates,
)
from .objective import configure_objective
from .types import (
    AdjacencyIndex,
    DirectedEdge,
    EdgeData,
    ModelData,
    Node,
    ObjectiveMode,
    RequiredSegment,
    SolverVar,
    TransitionKey,
)


class _NetworkContext(TypedDict):
    """Eligible network indexes shared across later build stages."""

    solver: Any
    eligible_edges: list[DirectedEdge]
    eligible_edge_set: set[DirectedEdge]
    edge_data_by_edge: dict[DirectedEdge, EdgeData]
    graph_nodes: set[Node]
    outgoing_edges_by_node: AdjacencyIndex
    incoming_edges_by_node: AdjacencyIndex
    required_nodes: set[Node]
    start_node_candidates: set[Node]
    end_node_candidates: set[Node]


class _RoutingVariables(TypedDict):
    """Core traversal and endpoint variables after Euler balance is installed."""

    edge_count_variables: dict[DirectedEdge, SolverVar]
    start_node_variables: dict[Node, SolverVar]
    end_node_variables: dict[Node, SolverVar]


class _CostLayer(TypedDict):
    """Physical / soft costs plus optional hard distance locks."""

    distance_coefficients: dict[DirectedEdge, float]
    soft_cost_coefficients: dict[DirectedEdge, float]
    wrong_way_distance_expression: Any
    total_distance_expression: Any


class _TransitionLayer(TypedDict):
    """Optional transition model used by quality and episode stages."""

    transition_variables: dict[TransitionKey, SolverVar]
    transition_coefficients: dict[TransitionKey, float]
    first_edge_variables: dict[DirectedEdge, SolverVar]
    last_edge_variables: dict[DirectedEdge, SolverVar]
    wrong_way_episode_expression: Any


def _prepare_network_context(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    allow_wrong_way: bool,
    time_limit_ms: int | None,
    mip_gap: float | None,
    config: RoutingConfig,
) -> _NetworkContext | None:
    """
    Create the solver and index the eligible directed network.

    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param allow_wrong_way: Whether wrong-way graph edges remain eligible.
    :param time_limit_ms: Optional SCIP time limit for this stage.
    :param mip_gap: Optional SCIP optimality gap for this stage.
    :param config: Routing and solver configuration.
    :return: Network context, or None when no eligible edges remain.

    Example::
        In: _prepare_network_context(graph, required_segments, None, False, None, None, CFG)
        Out: network context dict, or None
    """
    # Stage 1: solver + eligible directed edges for this optimization mode.
    solver = create_configured_solver(time_limit_ms, mip_gap, config)

    eligible = collect_eligible_edges(graph, allow_wrong_way)
    if eligible is None:
        return None
    eligible_edges, edge_data_by_edge = eligible

    # Stage 2: adjacency indexes and admissible route endpoints.
    graph_nodes, outgoing_edges_by_node, incoming_edges_by_node = build_adjacency_indexes(eligible_edges)
    required_nodes, start_node_candidates, end_node_candidates = resolve_endpoint_candidates(
        required_segments, preferred_start_node, graph_nodes
    )

    context: _NetworkContext = {
        "solver": solver,
        "eligible_edges": eligible_edges,
        "eligible_edge_set": set(eligible_edges),
        "edge_data_by_edge": edge_data_by_edge,
        "graph_nodes": graph_nodes,
        "outgoing_edges_by_node": outgoing_edges_by_node,
        "incoming_edges_by_node": incoming_edges_by_node,
        "required_nodes": required_nodes,
        "start_node_candidates": start_node_candidates,
        "end_node_candidates": end_node_candidates,
    }
    return context


def _add_core_routing_structure(
    network: _NetworkContext,
    required_segments: Sequence[RequiredSegment],
    allow_wrong_way: bool,
    service_wrong_way: bool,
) -> _RoutingVariables | None:
    """
    Install traversal variables, Euler balance, service, and connectivity flow.

    :param network: Eligible network indexes and configured solver.
    :param required_segments: Required road segments that must be served.
    :param allow_wrong_way: Whether wrong-way graph edges remain eligible.
    :param service_wrong_way: Whether required segments may be served wrong-way.
    :return: Routing variable maps, or None when the core model is infeasible.

    Example::
        In: _add_core_routing_structure(network, required_segments, False, False)
        Out: routing variable maps, or None
    """
    solver = network["solver"]

    # Stage 3: traversal multiplicities, start/end selectors, Euler balance.
    routing_variables = add_traversal_and_endpoint_variables(
        solver,
        network["eligible_edges"],
        network["start_node_candidates"],
        network["end_node_candidates"],
        network["graph_nodes"],
    )
    if routing_variables is None:
        return None
    edge_count_variables, start_node_variables, end_node_variables = routing_variables

    add_euler_balance_constraints(
        solver,
        network["graph_nodes"],
        edge_count_variables,
        start_node_variables,
        end_node_variables,
        network["outgoing_edges_by_node"],
        network["incoming_edges_by_node"],
    )

    # Stage 4: every required segment must be served in an admissible direction.
    if not add_required_service_constraints(
        solver,
        required_segments,
        edge_count_variables,
        network["eligible_edge_set"],
        allow_wrong_way,
        service_wrong_way,
    ):
        return None

    # Stage 5: single-commodity flow keeps the chosen edges connected from start.
    add_connectivity_flow_constraints(
        solver,
        network["eligible_edges"],
        network["graph_nodes"],
        network["required_nodes"],
        edge_count_variables,
        start_node_variables,
        network["outgoing_edges_by_node"],
        network["incoming_edges_by_node"],
    )

    routing: _RoutingVariables = {
        "edge_count_variables": edge_count_variables,
        "start_node_variables": start_node_variables,
        "end_node_variables": end_node_variables,
    }
    return routing


def _add_cost_layer(
    network: _NetworkContext,
    routing: _RoutingVariables,
    config: RoutingConfig,
    max_wrong_way_m: float | None,
    max_distance_m: float | None,
) -> _CostLayer:
    """
    Build edge cost coefficients and apply optional hard distance locks.

    Includes the lexicographic wrong-way distance lock and the legal-refinement
    physical distance cap when those bounds are supplied.

    :param network: Eligible network indexes and configured solver.
    :param routing: Traversal and endpoint variables.
    :param config: Routing configuration with wrong-way distance multiplier.
    :param max_wrong_way_m: Optional hard wrong-way distance lock.
    :param max_distance_m: Optional hard physical distance cap.
    :return: Cost coefficients and distance expressions.

    Example::
        In: _add_cost_layer(network, routing, CFG, None, None)
        Out: cost-layer dict
    """
    solver = network["solver"]
    eligible_edges = network["eligible_edges"]
    edge_data_by_edge = network["edge_data_by_edge"]
    edge_count_variables = routing["edge_count_variables"]

    # Stage 6: physical / soft edge costs and optional wrong-way distance lock.
    distance_coefficients, soft_cost_coefficients = build_cost_coefficients(eligible_edges, edge_data_by_edge, config)

    wrong_way_distance_expression = solver.Sum(
        distance_coefficients[edge] * edge_count_variables[edge]
        for edge in eligible_edges
        if edge_data_by_edge[edge].get("wrong_way", False)
    )

    # Hard lock used by lexicographic wrong-way stages.
    if max_wrong_way_m is not None:
        solver.Add(wrong_way_distance_expression <= float(max_wrong_way_m) + 1e-7)

    # Stage 8: optional physical distance cap used by legal refinement stages.
    total_distance_expression = solver.Sum(
        distance_coefficients[edge] * edge_count_variables[edge] for edge in eligible_edges
    )

    if max_distance_m is not None:
        solver.Add(total_distance_expression <= float(max_distance_m) + 1e-6)

    costs: _CostLayer = {
        "distance_coefficients": distance_coefficients,
        "soft_cost_coefficients": soft_cost_coefficients,
        "wrong_way_distance_expression": wrong_way_distance_expression,
        "total_distance_expression": total_distance_expression,
    }
    return costs


def _add_transition_layer(
    graph: nx.MultiDiGraph,
    network: _NetworkContext,
    routing: _RoutingVariables,
    objective_mode: ObjectiveMode,
    max_wrong_way_episodes: int | None,
    config: RoutingConfig,
) -> _TransitionLayer:
    """
    Optionally install the transition model and wrong-way episode lock.

    Transitions are created only for quality / episode objectives or when an
    episode cap must be enforced.

    :param graph: Directed road network graph.
    :param network: Eligible network indexes and configured solver.
    :param routing: Traversal and endpoint variables.
    :param objective_mode: Active candidate-generation objective.
    :param max_wrong_way_episodes: Optional wrong-way episode lock.
    :param config: Routing configuration used for transition scores.
    :return: Transition variables, coefficients, and episode expression.

    Example::
        In: _add_transition_layer(graph, network, routing, "quality_proxy", None, CFG)
        Out: transition-layer dict
    """
    solver = network["solver"]

    transition_variables: dict[TransitionKey, SolverVar] = {}
    transition_coefficients: dict[TransitionKey, float] = {}
    first_edge_variables: dict[DirectedEdge, SolverVar] = {}
    last_edge_variables: dict[DirectedEdge, SolverVar] = {}

    # Transitions are needed for maneuver objectives and wrong-way episode counting.
    requires_transition_model = (
        objective_mode in {"quality_proxy", "diverse_quality", "wrong_way_episodes"}
        or max_wrong_way_episodes is not None
    )

    # Stage 7: optional transition model + wrong-way episode expression / lock.
    if requires_transition_model:
        (
            transition_variables,
            transition_coefficients,
            first_edge_variables,
            last_edge_variables,
        ) = add_transition_model(
            solver,
            graph,
            network["eligible_edges"],
            network["graph_nodes"],
            network["edge_data_by_edge"],
            routing["edge_count_variables"],
            routing["start_node_variables"],
            routing["end_node_variables"],
            network["outgoing_edges_by_node"],
            network["incoming_edges_by_node"],
            config,
        )

    wrong_way_episode_expression = build_wrong_way_episode_expression(
        solver,
        network["edge_data_by_edge"],
        transition_variables,
        first_edge_variables,
        requires_transition_model,
    )

    if max_wrong_way_episodes is not None:
        if not requires_transition_model:
            raise RuntimeError("max_wrong_way_episodes requires the transition model.")
        solver.Add(wrong_way_episode_expression <= int(max_wrong_way_episodes))

    transitions: _TransitionLayer = {
        "transition_variables": transition_variables,
        "transition_coefficients": transition_coefficients,
        "first_edge_variables": first_edge_variables,
        "last_edge_variables": last_edge_variables,
        "wrong_way_episode_expression": wrong_way_episode_expression,
    }
    return transitions


def _pack_model_data(
    network: _NetworkContext,
    routing: _RoutingVariables,
    costs: _CostLayer,
    transitions: _TransitionLayer,
    allow_wrong_way: bool,
    objective_mode: ObjectiveMode,
    preferred_start_node: Node | None,
    config: RoutingConfig,
    random_seed: int | None,
) -> ModelData:
    """
    Configure the objective and assemble the shared model dictionary.

    :param network: Eligible network indexes and configured solver.
    :param routing: Traversal and endpoint variables.
    :param costs: Cost coefficients and distance expressions.
    :param transitions: Optional transition model used by later stages.
    :param allow_wrong_way: Whether wrong-way graph edges remain eligible.
    :param objective_mode: Active candidate-generation objective.
    :param preferred_start_node: Optional preferred route start node.
    :param config: Routing and solver configuration.
    :param random_seed: Optional seed used by diversified objectives.
    :return: Shared model dictionary consumed by ``solve_model``.

    Example::
        In: _pack_model_data(network, routing, costs, transitions, False, "distance", None, CFG, None)
        Out: model data dict
    """
    # Stage 9: stage-specific objective coefficients.
    configure_objective(
        network["solver"],
        objective_mode,
        network["eligible_edges"],
        routing["edge_count_variables"],
        costs["distance_coefficients"],
        costs["soft_cost_coefficients"],
        network["edge_data_by_edge"],
        transitions["transition_variables"],
        transitions["transition_coefficients"],
        transitions["first_edge_variables"],
        config,
        random_seed,
    )

    # Keys are a shared contract with solving and candidate reconstruction code.
    model: ModelData = {
        "solver": network["solver"],
        "x": routing["edge_count_variables"],
        "s": routing["start_node_variables"],
        "t": routing["end_node_variables"],
        "eligible": network["eligible_edges"],
        "data": network["edge_data_by_edge"],
        "distance_coeff": costs["distance_coefficients"],
        "soft_coeff": costs["soft_cost_coefficients"],
        "distance_expr": costs["total_distance_expression"],
        "wrong_distance_expr": costs["wrong_way_distance_expression"],
        "wrong_episode_expr": transitions["wrong_way_episode_expression"],
        "transition_vars": transitions["transition_variables"],
        "first_edge": transitions["first_edge_variables"],
        "last_edge": transitions["last_edge_variables"],
        "allow_wrong_way": allow_wrong_way,
        "objective_mode": objective_mode,
        "preferred_start_node": preferred_start_node,
    }
    return model


def build_rpp_model(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None = None,
    allow_wrong_way: bool = False,
    service_wrong_way: bool = False,
    objective_mode: ObjectiveMode = "distance",
    max_distance_m: float | None = None,
    max_wrong_way_m: float | None = None,
    max_wrong_way_episodes: int | None = None,
    time_limit_ms: int | None = None,
    mip_gap: float | None = None,
    config: RoutingConfig = CFG,
    random_seed: int | None = None,
) -> ModelData | None:
    """
    Build a SCIP mixed-integer model for the Rural Postman Problem.

    Orchestrates model assembly:

    1. Create the solver and filter eligible directed edges.
    2. Add traversal / endpoint variables with Euler degree balance.
    3. Enforce required-segment service and connectivity flow.
    4. Optionally model transitions for quality / wrong-way episode stages.
    5. Apply hard locks and configure the stage-specific objective.

    :param graph: Directed road network graph.
    :param required_segments: Required segments that must be served.
    :param preferred_start_node: Optional node forced as the route start.
    :param allow_wrong_way: Whether wrong-way graph edges are eligible.
    :param service_wrong_way: Whether required segments may be served wrong-way.
    :param objective_mode: Candidate-generation optimization objective.
    :param max_distance_m: Optional upper bound on physical route distance.
    :param max_wrong_way_m: Optional upper bound on wrong-way distance.
    :param max_wrong_way_episodes: Optional upper bound on wrong-way episodes.
    :param time_limit_ms: Optional solver time limit overriding configuration.
    :param mip_gap: Optional solver optimality gap overriding configuration.
    :param config: Routing and solver configuration.
    :param random_seed: Optional seed used by diversified objectives.
    :return: Model dictionary consumed by solver helpers, or None if unavailable.
    :raises RuntimeError: If the SCIP solver cannot be created.
    :raises ValueError: If the objective mode is unsupported.

    Example::
        In: build_rpp_model(graph, required_segments, objective_mode="distance")
        Out: {"solver": ..., "x": {...}, "s": {...}, "t": {...}, ...}
    """
    network = _prepare_network_context(
        graph,
        required_segments,
        preferred_start_node,
        allow_wrong_way,
        time_limit_ms,
        mip_gap,
        config,
    )
    if network is None:
        return None

    routing = _add_core_routing_structure(network, required_segments, allow_wrong_way, service_wrong_way)
    if routing is None:
        return None

    costs = _add_cost_layer(network, routing, config, max_wrong_way_m, max_distance_m)
    transitions = _add_transition_layer(graph, network, routing, objective_mode, max_wrong_way_episodes, config)

    return _pack_model_data(
        network,
        routing,
        costs,
        transitions,
        allow_wrong_way,
        objective_mode,
        preferred_start_node,
        config,
        random_seed,
    )
