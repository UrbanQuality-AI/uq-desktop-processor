"""Objective coefficients and stage-specific MIP objective configuration."""

import random
from collections.abc import Mapping, Sequence
from typing import Any, cast

import networkx as nx

from ...config import CFG, RoutingConfig
from ...scoring import _calculate_transition_score_m
from .types import DirectedEdge, EdgeData, ObjectiveMode, RouteEdge, SolverVar, TransitionKey


def calculate_static_turn_proxy(
    graph: nx.MultiDiGraph, edge: DirectedEdge, allow_wrong_way: bool, config: RoutingConfig = CFG
) -> float:
    """
    Estimate the best one-step transition cost after traversing an edge.

    This lightweight approximation is intended only for MIP candidate generation
    and does not replace the exact route score used after reconstruction.

    :param graph: Directed road network graph.
    :param edge: Graph edge represented as ``(u, v, key)``.
    :param allow_wrong_way: Whether wrong-way successor edges may be considered.
    :param config: Route scoring configuration.
    :return: Minimum available transition score in equivalent meters.

    Example::
        In: calculate_static_turn_proxy(graph, edge, allow_wrong_way=False)
        Out: 12.5
    """
    start_node, end_node, edge_key = edge
    edge_data = graph[start_node][end_node][edge_key]
    previous_edge: RouteEdge = (start_node, end_node, edge_data)
    transition_scores: list[float] = []

    # Approximate the best one-step successor cost after leaving this edge.
    out_edges = cast(Any, graph.out_edges)
    for _, successor_node, _, successor_data in out_edges(end_node, keys=True, data=True):
        if not allow_wrong_way and successor_data.get("wrong_way", False):
            continue

        successor_edge: RouteEdge = (end_node, successor_node, successor_data)
        transition_scores.append(_calculate_transition_score_m(graph, previous_edge, successor_edge, config))

    return min(transition_scores) if transition_scores else 0.0


def get_edge_objective_coefficient(
    edge: DirectedEdge,
    objective_mode: ObjectiveMode,
    distance_coefficients: Mapping[DirectedEdge, float],
    soft_cost_coefficients: Mapping[DirectedEdge, float],
    edge_data_by_edge: Mapping[DirectedEdge, EdgeData],
    random_generator: random.Random,
    config: RoutingConfig,
) -> float:
    """
    Calculate the edge-level coefficient for a selected MIP objective.

    :param edge: Directed graph edge.
    :param objective_mode: Active candidate-generation objective.
    :param distance_coefficients: Physical edge lengths in meters.
    :param soft_cost_coefficients: Wrong-way-weighted edge costs.
    :param edge_data_by_edge: Graph-edge attribute mapping.
    :param random_generator: Generator used for diversified objective jitter.
    :param config: Routing and solver configuration.
    :return: Objective coefficient assigned to the edge traversal variable.
    :raises ValueError: If the objective mode is unsupported.

    Example::
        In: get_edge_objective_coefficient(edge, "distance", distances, soft_costs, edge_data, rng, CFG)
        Out: 85.0
    """
    if objective_mode == "distance":
        return distance_coefficients[edge]

    if objective_mode == "soft":
        # Backward compatibility only; not used to permit wrong-way travel.
        return soft_cost_coefficients[edge]

    # Lex stage: only wrong-way meters contribute to the objective.
    if objective_mode == "wrong_way_distance":
        return distance_coefficients[edge] if edge_data_by_edge[edge].get("wrong_way", False) else 0.0

    # Episode counting is handled by transition / first-edge variables.
    if objective_mode == "wrong_way_episodes":
        return 0.0

    if objective_mode == "quality_proxy":
        return soft_cost_coefficients[edge]

    # Jitter soft costs so repeated refinements explore nearby solutions.
    if objective_mode == "diverse_quality":
        jitter_fraction = max(0.0, float(config.diversity_jitter_fraction))
        return soft_cost_coefficients[edge] * (1.0 + random_generator.uniform(-jitter_fraction, jitter_fraction))

    if objective_mode == "traversals":
        return 1.0 + 1e-7 * soft_cost_coefficients[edge]

    raise ValueError(f"Unknown objective_mode={objective_mode}")


def configure_objective(
    solver: Any,
    objective_mode: ObjectiveMode,
    eligible_edges: Sequence[DirectedEdge],
    edge_count_variables: Mapping[DirectedEdge, SolverVar],
    distance_coefficients: Mapping[DirectedEdge, float],
    soft_cost_coefficients: Mapping[DirectedEdge, float],
    edge_data_by_edge: Mapping[DirectedEdge, EdgeData],
    transition_variables: Mapping[TransitionKey, SolverVar],
    transition_coefficients: Mapping[TransitionKey, float],
    first_edge_variables: Mapping[DirectedEdge, SolverVar],
    config: RoutingConfig,
    random_seed: int | None,
) -> None:
    """
    Populate and minimize the stage-specific MIP objective.

    Edge coefficients always come from ``get_edge_objective_coefficient``.
    Quality modes additionally charge transition costs and a wrong-way-first-edge
    episode penalty. Episode-minimization mode charges only episode indicators.

    :param solver: Configured OR-Tools SCIP solver.
    :param objective_mode: Active candidate-generation objective.
    :param eligible_edges: Directed edges admitted into the MIP.
    :param edge_count_variables: Traversal multiplicity variables.
    :param distance_coefficients: Physical edge lengths in meters.
    :param soft_cost_coefficients: Wrong-way-weighted edge costs.
    :param edge_data_by_edge: Graph-edge attribute mapping.
    :param transition_variables: Consecutive-edge transition variables.
    :param transition_coefficients: Exact one-step transition scores.
    :param first_edge_variables: Binary first-edge indicators.
    :param config: Routing and solver configuration.
    :param random_seed: Optional seed used by diversified objectives.
    :return: None.

    Example::
        In: configure_objective(solver, "distance", edges, edge_counts, distances, soft_costs, edge_data, {}, {}, {}, CFG, None)
        Out: None (minimization objective installed)
    """
    random_generator = random.Random(config.random_seed if random_seed is None else random_seed)
    objective = solver.Objective()

    # Edge traversal terms depend on the active optimization stage.
    for edge in eligible_edges:
        objective.SetCoefficient(
            edge_count_variables[edge],
            get_edge_objective_coefficient(
                edge,
                objective_mode,
                distance_coefficients,
                soft_cost_coefficients,
                edge_data_by_edge,
                random_generator,
                config,
            ),
        )

    if objective_mode in {"quality_proxy", "diverse_quality"}:
        transition_jitter_fraction = (
            max(0.0, float(config.diversity_jitter_fraction)) if objective_mode == "diverse_quality" else 0.0
        )

        # Charge maneuver costs; optional jitter diversifies nearby refinements.
        for transition_pair, variable in transition_variables.items():
            coefficient = float(transition_coefficients[transition_pair])

            if transition_jitter_fraction > 0.0 and coefficient > 0.0:
                coefficient *= 1.0 + random_generator.uniform(-transition_jitter_fraction, transition_jitter_fraction)

            objective.SetCoefficient(variable, coefficient)

        # A route beginning on a wrong-way edge starts an episode immediately.
        for edge, variable in first_edge_variables.items():
            if edge_data_by_edge[edge].get("wrong_way", False):
                objective.SetCoefficient(variable, float(config.wrong_way_episode_equivalent_m))

    elif objective_mode == "wrong_way_episodes":
        # Lex stage: minimize episode count only (edge meters are already locked).
        for edge, variable in first_edge_variables.items():
            if edge_data_by_edge[edge].get("wrong_way", False):
                objective.SetCoefficient(variable, 1.0)

        for (previous_edge, next_edge), variable in transition_variables.items():
            if not edge_data_by_edge[previous_edge].get("wrong_way", False) and edge_data_by_edge[next_edge].get(
                "wrong_way", False
            ):
                objective.SetCoefficient(variable, 1.0)

    objective.SetMinimization()
