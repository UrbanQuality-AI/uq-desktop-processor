"""Route scoring utilities for traversal costs, maneuver penalties, and wrong-way travel."""

import math
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from typing import Any, cast

import networkx as nx

from .config import CFG, RoutingConfig
from .geometry import angle_difference

type Node = Hashable
type EdgeData = dict[str, Any]
type RouteEdge = tuple[Node, Node, EdgeData]
type InternalEdge = Mapping[str, Any]
type EdgeLike = RouteEdge | InternalEdge
type RequiredSegment = Mapping[str, Any]
type RouteStatistics = dict[str, int | float]


def _get_required_base_ids(required_segments: Iterable[RequiredSegment]) -> set[Any]:
    """
    Extract unique base segment identifiers from required route segments.

    :param required_segments: Collection of required segment dictionaries.
    :return: Set containing all unique ``base_id`` values.
    """
    return {segment["base_id"] for segment in required_segments}


def _get_edge_data(edge: EdgeLike | None) -> EdgeData | None:
    """
    Return the attribute dictionary associated with an edge representation.

    Supports both internal dictionary edges and ``(u, v, data)`` tuples.

    :param edge: Edge representation, or None.
    :return: Edge attribute dictionary, or None when no edge is provided.
    """
    # Accept both ``(u, v, data)`` tuples and internal edge mappings.
    if edge is None:
        return None
    if isinstance(edge, tuple):
        return edge[2]
    return cast(EdgeData, edge["data"])


def _get_edge_start_node(edge: EdgeLike | None) -> Node | None:
    """
    Return the start node of an edge.

    :param edge: Dictionary-based or tuple-based edge representation.
    :return: Start node identifier, or None when no edge is provided.
    """
    if edge is None:
        return None
    if isinstance(edge, tuple):
        return edge[0]
    return edge["u"]


def _get_edge_end_node(edge: EdgeLike | None) -> Node | None:
    """
    Return the end node of an edge.

    :param edge: Dictionary-based or tuple-based edge representation.
    :return: End node identifier, or None when no edge is provided.
    """
    if edge is None:
        return None
    if isinstance(edge, tuple):
        return edge[1]
    return edge["v"]


def _is_wrong_way_edge(edge: EdgeLike | None) -> bool:
    """
    Check whether an edge represents wrong-way travel.

    :param edge: Edge representation to inspect.
    :return: True when the edge is marked as wrong-way, otherwise False.
    """
    edge_data = _get_edge_data(edge)
    return bool(edge_data and edge_data.get("wrong_way", False))


def _calculate_effective_edge_cost_m(edge: EdgeLike | None, config: RoutingConfig = CFG) -> float:
    """
    Calculate the effective traversal cost of an edge in route-score units.

    Wrong-way edges apply the configured distance multiplier so the returned
    value uses the same equivalent-meter scale as the final route score.

    :param edge: Edge representation to evaluate.
    :param config: Route scoring configuration.
    :return: Effective edge traversal cost in equivalent meters.
    """
    edge_data = _get_edge_data(edge)
    if edge_data is None:
        return 0.0

    edge_length_m = float(edge_data.get("length_m", 0.0))

    # Scale illegal travel so wrong-way distance competes with ordinary length.
    if edge_data.get("wrong_way", False):
        return edge_length_m * max(1.0, float(config.wrong_way_distance_multiplier))

    return edge_length_m


def _evaluate_transition(
    previous_edge: EdgeLike | None, next_edge: EdgeLike | None, config: RoutingConfig = CFG
) -> tuple[int, int, float]:
    """
    Evaluate the maneuver performed between two consecutive edges.

    A transition is classified as a U-turn by topology or by its geometric
    angle. Sharp turns are detected only when the transition is not a U-turn.

    :param previous_edge: Edge traversed immediately before the transition.
    :param next_edge: Edge traversed immediately after the transition.
    :param config: Route scoring configuration.
    :return: Tuple ``(is_uturn, is_sharp_turn, angle_radians)``.
    """
    if previous_edge is None or next_edge is None:
        return 0, 0, 0.0

    previous_data = _get_edge_data(previous_edge)
    next_data = _get_edge_data(next_edge)
    if previous_data is None or next_data is None:
        return 0, 0, 0.0

    # Bearing change at the shared node drives geometric maneuver classification.
    transition_angle = angle_difference(previous_data.get("b_end"), next_data.get("b_start"))

    # Returning to the previous node is a U-turn even if geometry alone is ambiguous.
    is_topological_uturn = _get_edge_start_node(previous_edge) == _get_edge_end_node(next_edge)
    is_geometric_uturn = transition_angle > math.radians(config.uturn_angle_deg)

    is_uturn = int(is_topological_uturn or is_geometric_uturn)

    # Sharp turns are reported only for non-U-turn maneuvers.
    is_sharp_turn = int(not is_uturn and transition_angle > math.radians(config.sharp_turn_angle_deg))
    return is_uturn, is_sharp_turn, transition_angle


def _is_uturn_transition(
    previous_edge: EdgeLike | None, next_edge: EdgeLike | None, config: RoutingConfig = CFG
) -> bool:
    """
    Check whether two connected edges form a U-turn transition.

    :param previous_edge: Incoming edge.
    :param next_edge: Outgoing edge.
    :param config: Route scoring configuration.
    :return: True when the connected transition is classified as a U-turn.
    """
    if previous_edge is None or next_edge is None:
        return False

    # Disconnected edges cannot form a local maneuver.
    if _get_edge_end_node(previous_edge) != _get_edge_start_node(next_edge):
        return False

    is_uturn, _, _ = _evaluate_transition(previous_edge, next_edge, config)
    return bool(is_uturn)


def _count_physical_neighbors(graph: nx.MultiDiGraph, node: Node) -> int:
    """
    Count distinct physical neighbors connected to a graph node.

    Incoming and outgoing neighbors are combined so graph directionality does
    not cause the same physical neighbor to be counted twice.

    :param graph: Directed network graph.
    :param node: Node identifier to inspect.
    :return: Number of distinct neighboring nodes excluding the node itself.
    """
    # Merge both directions so parallel one-way links count as one neighbor.
    neighboring_nodes = set(graph.predecessors(node)) | set(graph.successors(node))
    neighboring_nodes.discard(node)
    return len(neighboring_nodes)


def _iter_out_edges_with_data(graph: nx.MultiDiGraph, node: Node) -> Iterator[tuple[Node, Node, EdgeData]]:
    """
    Iterate outgoing edges with attribute dictionaries.

    NetworkX stubs often omit the ``data=True`` MultiDiGraph overloads, so the
    edge view is cast at the call boundary while preserving runtime behavior.

    :param graph: Directed network graph.
    :param node: Source node whose outgoing edges are enumerated.
    :return: Iterator of ``(start_node, end_node, edge_data)`` tuples.
    """
    # Cast around incomplete NetworkX typing for ``data=True``.
    out_edges = cast(Any, graph.out_edges)
    yield from out_edges(node, data=True)


def _is_forced_dead_end_uturn(
    graph: nx.MultiDiGraph,
    previous_edge: EdgeLike | None,
    next_edge: EdgeLike | None,
    config: RoutingConfig = CFG,
) -> bool:
    """
    Determine whether a U-turn is forced by the legal outgoing network topology.

    Wrong-way edges are ignored as alternatives because they are emergency
    routing fallbacks, not valid reasons to penalize an unavoidable maneuver.

    :param graph: Directed network graph containing route edges.
    :param previous_edge: Edge entering the pivot node.
    :param next_edge: Edge leaving the pivot node.
    :param config: Route scoring configuration.
    :return: True when the U-turn is unavoidable using legal outgoing edges.
    """
    if not _is_uturn_transition(previous_edge, next_edge, config):
        return False

    pivot_node = _get_edge_end_node(previous_edge)
    if pivot_node is None:
        return False

    # Any legal non-U-turn exit makes the maneuver avoidable.
    for start_node, end_node, edge_data in _iter_out_edges_with_data(graph, pivot_node):
        # Wrong-way exits are fallbacks, not reasons to waive the U-turn penalty.
        if edge_data.get("wrong_way", False):
            continue

        candidate_edge: RouteEdge = (start_node, end_node, edge_data)
        if not _is_uturn_transition(previous_edge, candidate_edge, config):
            return False

    return True


def _calculate_maneuver_penalty_m(
    graph: nx.MultiDiGraph,
    previous_edge: EdgeLike | None,
    next_edge: EdgeLike | None,
    config: RoutingConfig = CFG,
) -> float:
    """
    Calculate the equivalent-distance penalty for a transition maneuver.

    The penalty combines the angle component with an additional U-turn or
    sharp-turn penalty. Forced U-turns use the smaller dedicated penalty.

    :param graph: Directed network graph.
    :param previous_edge: Edge before the transition.
    :param next_edge: Edge after the transition.
    :param config: Route scoring configuration.
    :return: Maneuver penalty expressed in equivalent meters.
    """
    if previous_edge is None or next_edge is None:
        return 0.0

    is_uturn, is_sharp_turn, transition_angle = _evaluate_transition(previous_edge, next_edge, config)

    # Continuous angle cost plus a discrete U-turn / sharp-turn surcharge.
    penalty_m = config.angle_equivalent_m * (transition_angle / math.pi)

    if is_uturn:
        # Forced dead-end turnarounds use the lighter dedicated penalty.
        penalty_m += (
            config.forced_uturn_equivalent_m
            if _is_forced_dead_end_uturn(graph, previous_edge, next_edge, config)
            else config.uturn_equivalent_m
        )
    elif is_sharp_turn:
        penalty_m += config.sharp_turn_equivalent_m

    return float(penalty_m)


def _calculate_wrong_way_episode_start_penalty_m(
    previous_edge: EdgeLike | None, next_edge: EdgeLike | None, config: RoutingConfig = CFG
) -> float:
    """
    Apply a penalty when a new contiguous wrong-way episode begins.

    Consecutive wrong-way edges form one episode, so the penalty is charged only
    on the first wrong-way edge in the sequence.

    :param previous_edge: Edge preceding the potential episode start.
    :param next_edge: Edge being evaluated.
    :param config: Route scoring configuration.
    :return: Wrong-way episode start penalty in equivalent meters.
    """
    if next_edge is None or not _is_wrong_way_edge(next_edge):
        return 0.0

    # Charge once when entering wrong-way travel, not on every following edge.
    if previous_edge is None or not _is_wrong_way_edge(previous_edge):
        return float(config.wrong_way_episode_equivalent_m)
    return 0.0


def _calculate_transition_score_m(
    graph: nx.MultiDiGraph,
    previous_edge: EdgeLike | None,
    next_edge: EdgeLike | None,
    config: RoutingConfig = CFG,
) -> float:
    """
    Calculate the complete score contribution of a transition between edges.

    :param graph: Directed network graph.
    :param previous_edge: Edge before the transition.
    :param next_edge: Edge after the transition.
    :param config: Route scoring configuration.
    :return: Transition score in equivalent meters.
    """
    # Maneuver cost plus any newly started wrong-way episode.
    return _calculate_maneuver_penalty_m(
        graph, previous_edge, next_edge, config
    ) + _calculate_wrong_way_episode_start_penalty_m(previous_edge, next_edge, config)


def _calculate_trail_order_score_m(
    graph: nx.MultiDiGraph, edge_trail: Sequence[EdgeLike], config: RoutingConfig = CFG
) -> float:
    """
    Calculate the portion of a trail score that depends on edge ordering.

    Traversal costs are excluded because they remain constant when the same
    selected edges are reordered.

    :param graph: Directed network graph.
    :param edge_trail: Ordered sequence of route edges.
    :param config: Route scoring configuration.
    :return: Order-dependent trail score in equivalent meters.
    """
    if not edge_trail:
        return 0.0

    # Opening wrong-way travel on the first edge still counts as an episode start.
    score_m = _calculate_wrong_way_episode_start_penalty_m(None, edge_trail[0], config)

    # Accumulate order-dependent transition costs along the trail.
    for previous_edge, current_edge in zip(edge_trail, edge_trail[1:], strict=False):
        score_m += _calculate_transition_score_m(graph, previous_edge, current_edge, config)

    return float(score_m)


def _calculate_exact_trail_score_m(
    graph: nx.MultiDiGraph, edge_trail: Sequence[EdgeLike], config: RoutingConfig = CFG
) -> float:
    """
    Calculate the complete score of an ordered edge trail.

    :param graph: Directed network graph.
    :param edge_trail: Ordered sequence of route edges.
    :param config: Route scoring configuration.
    :return: Complete trail score in equivalent meters.
    """
    # Full score = traversal costs + order-dependent maneuver / wrong-way costs.
    traversal_cost_m = sum(_calculate_effective_edge_cost_m(edge, config) for edge in edge_trail)
    return traversal_cost_m + _calculate_trail_order_score_m(graph, edge_trail, config)


def _calculate_splice_score_m(
    graph: nx.MultiDiGraph,
    previous_edge: EdgeLike | None,
    middle_edges: Iterable[EdgeLike],
    next_edge: EdgeLike | None,
    config: RoutingConfig = CFG,
    include_middle_traversal: bool = True,
) -> float:
    """
    Calculate the exact local score of ``previous -> middle -> next``.

    Traversal costs of the previous and next edges are excluded because those
    edges remain in the route regardless of whether the middle fragment changes.

    :param graph: Directed network graph.
    :param previous_edge: Edge immediately before the inserted fragment.
    :param middle_edges: Sequence of inserted edges.
    :param next_edge: Edge immediately after the inserted fragment.
    :param config: Route scoring configuration.
    :param include_middle_traversal: Whether to include inserted-edge traversal costs.
    :return: Local splice score in equivalent meters.
    """
    inserted_edges = list(middle_edges)
    score_m = 0.0

    # Optional physical length of the inserted fragment itself.
    if include_middle_traversal:
        score_m += sum(_calculate_effective_edge_cost_m(edge, config) for edge in inserted_edges)

    # Score every local junction created by splicing the fragment into the route.
    following_edges = inserted_edges + ([next_edge] if next_edge is not None else [])
    preceding_edge = previous_edge

    for current_edge in following_edges:
        score_m += (
            _calculate_wrong_way_episode_start_penalty_m(None, current_edge, config)
            if preceding_edge is None
            else _calculate_transition_score_m(graph, preceding_edge, current_edge, config)
        )
        preceding_edge = current_edge

    return float(score_m)


def _calculate_route_statistics(
    route_circuit: Sequence[RouteEdge],
    required_segments: Iterable[RequiredSegment],
    graph: nx.MultiDiGraph,
    config: RoutingConfig = CFG,
) -> RouteStatistics:
    """
    Calculate coverage, maneuver, and wrong-way statistics for a route circuit.

    Required coverage, U-turn classifications, sharp turns, accumulated turning
    angle, wrong-way distance, and wrong-way episodes are collected in one pass.

    :param route_circuit: Ordered sequence of route edges.
    :param required_segments: Segments that must be served by the route.
    :param graph: Directed network graph.
    :param config: Route scoring configuration.
    :return: Dictionary containing statistics used by the final route score.
    """
    required_base_ids = _get_required_base_ids(required_segments)
    served_base_ids: set[Any] = set()

    uturn_count = forced_uturn_count = avoidable_uturn_count = 0
    sharp_turn_count = 0
    accumulated_angle = 0.0

    wrong_way_edge_count = wrong_way_episode_count = 0
    wrong_way_distance_m = 0.0
    is_inside_wrong_way_episode = False

    for edge_index, edge in enumerate(route_circuit):
        edge_data = edge[2]
        base_id = edge_data.get("base_id")

        # Count distinct required segments covered by the circuit.
        if base_id in required_base_ids:
            served_base_ids.add(base_id)

        # Track contiguous wrong-way sections as individual episodes.
        if edge_data.get("wrong_way", False):
            wrong_way_edge_count += 1
            wrong_way_distance_m += float(edge_data.get("length_m", 0.0))

            if not is_inside_wrong_way_episode:
                wrong_way_episode_count += 1
                is_inside_wrong_way_episode = True
        else:
            is_inside_wrong_way_episode = False

        # The first edge has no preceding transition to evaluate.
        if edge_index == 0:
            continue

        previous_edge = route_circuit[edge_index - 1]
        is_uturn, is_sharp_turn, transition_angle = _evaluate_transition(previous_edge, edge, config)
        accumulated_angle += transition_angle

        # Separate forced dead-end U-turns from avoidable ones.
        if is_uturn:
            uturn_count += 1
            if _is_forced_dead_end_uturn(graph, previous_edge, edge, config):
                forced_uturn_count += 1
            else:
                avoidable_uturn_count += 1
        elif is_sharp_turn:
            sharp_turn_count += 1

    # Keep these keys stable because candidate selection and reporting consume them.
    return {
        "served": len(served_base_ids),
        "required": len(required_base_ids),
        "uturns": uturn_count,
        "forced_dead_end_uturns": forced_uturn_count,
        "other_uturns": avoidable_uturn_count,
        "sharp_turns": sharp_turn_count,
        "angle_sum": accumulated_angle,
        "wrong_count": wrong_way_edge_count,
        "wrong_dist": wrong_way_distance_m,
        "wrong_episodes": wrong_way_episode_count,
    }


def _calculate_route_score(
    route_circuit: Sequence[RouteEdge],
    route_statistics: Mapping[str, int | float],
    config: RoutingConfig = CFG,
) -> float:
    """
    Calculate the final quality score of a complete route circuit.

    The score combines physical distance with penalties for U-turns, sharp turns,
    accumulated turning angle, wrong-way distance, and wrong-way episodes.
    Lower scores represent preferable routes.

    :param route_circuit: Ordered sequence of route edges.
    :param route_statistics: Statistics returned by ``_calculate_route_statistics``.
    :param config: Route scoring configuration.
    :return: Final route score expressed in equivalent meters.
    """
    # Base length of the finished circuit in meters.
    total_distance_m = sum(float(edge_data.get("length_m", 0.0)) for _, _, edge_data in route_circuit)

    # Wrong-way distance is already included once in the physical route distance.
    wrong_way_extra_cost_m = max(0.0, config.wrong_way_distance_multiplier - 1.0) * route_statistics["wrong_dist"]
    angle_penalty_m = config.angle_equivalent_m * route_statistics["angle_sum"] / math.pi

    # Lower totals are better: length plus maneuver and wrong-way penalties.
    return float(
        total_distance_m
        + config.uturn_equivalent_m * route_statistics["other_uturns"]
        + config.forced_uturn_equivalent_m * route_statistics["forced_dead_end_uturns"]
        + config.sharp_turn_equivalent_m * route_statistics["sharp_turns"]
        + angle_penalty_m
        + wrong_way_extra_cost_m
        + config.wrong_way_episode_equivalent_m * route_statistics["wrong_episodes"]
    )
