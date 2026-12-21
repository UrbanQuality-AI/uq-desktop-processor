"""Route-improvement utilities for replacing avoidable U-turns with local detour loops."""

from collections.abc import Hashable, Sequence
from typing import Any, TypedDict

import networkx as nx

from ..config import CFG, RoutingConfig
from ..scoring import (
    _calculate_splice_score_m,
    _get_edge_data,
    _get_edge_end_node,
    _get_edge_start_node,
    _is_forced_dead_end_uturn,
    _is_uturn_transition,
)
from .path_search import (
    _get_eligible_incoming_edges,
    _get_eligible_outgoing_edges,
    _shortest_path_edges_bounded,
)

type Node = Hashable
type EdgeKey = Hashable
type EdgeData = dict[str, Any]
type RouteEdge = tuple[Node, Node, EdgeData]
type GraphEdge = tuple[Node, Node, EdgeKey, EdgeData]
type DetourResult = tuple[list[RouteEdge], float, int, float]


class DetourCandidate(TypedDict):
    """
    Description of an improving local U-turn detour.

    :ivar cycle: Replacement cycle edges that remove or shorten the U-turn.
    :ivar extra_m: Additional physical distance introduced by the detour.
    :ivar delta_score_m: Exact-score improvement of the detour relative to the current route.

    Example::
        In: {"cycle": cycle_edges, "extra_m": 12.0, "delta_score_m": -40.0}
        Out: DetourCandidate mapping
    """

    cycle: list[RouteEdge]
    extra_m: float
    delta_score_m: float


def _as_route_edge(edge: GraphEdge) -> RouteEdge:
    """
    Convert a keyed graph edge to the route-edge representation used by scoring.

    :param edge: ``(u, v, key, data)`` graph edge.
    :return: ``(u, v, data)`` route edge.
    """
    return edge[0], edge[1], edge[3]


def _get_route_edge_length_m(edge: RouteEdge) -> float:
    """
    Return the physical length of a route edge.

    :param edge: Route edge to inspect.
    :return: Edge length in meters.
    """
    edge_data = _get_edge_data(edge)
    return float(edge_data.get("length_m", 0.0)) if edge_data else 0.0


def _find_best_uturn_detour(
    graph: nx.MultiDiGraph,
    previous_edge: RouteEdge,
    next_edge: RouteEdge,
    max_extra_distance_m: float,
    allow_wrong_way: bool = False,
    config: RoutingConfig = CFG,
) -> DetourCandidate | None:
    """
    Find the best local detour loop that replaces an avoidable U-turn.

    The detour leaves the U-turn pivot, follows an alternative path, and returns
    to the pivot before the original route continues. A candidate is accepted
    only when it improves the exact local score after distance, maneuver, and
    wrong-way penalties are included.

    :param graph: Directed road network graph.
    :param previous_edge: Edge entering the U-turn pivot.
    :param next_edge: Edge leaving the U-turn pivot.
    :param max_extra_distance_m: Maximum physical length of the inserted detour.
    :param allow_wrong_way: Whether wrong-way edges may be used.
    :param config: Route scoring and detour-search configuration.
    :return: Best improving detour, or None when none exists.

    Example::
        In: _find_best_uturn_detour(
            graph, previous_edge, next_edge, max_extra_distance_m=300.0
        )
        Out: {"cycle": [...], "extra_m": 120.0, "delta_score_m": -180.0}
    """
    if max_extra_distance_m <= 0 or not _is_uturn_transition(previous_edge, next_edge, config):
        return None

    pivot_node = _get_edge_end_node(previous_edge)
    if pivot_node != _get_edge_start_node(next_edge):
        return None

    outgoing_edges = _get_eligible_outgoing_edges(graph, pivot_node, allow_wrong_way)
    incoming_edges = _get_eligible_incoming_edges(graph, pivot_node, allow_wrong_way)

    # Prefer branches with low transition cost at the detour boundaries.
    outgoing_edges.sort(
        key=lambda edge: (
            _calculate_splice_score_m(
                graph, previous_edge, [], _as_route_edge(edge), config, include_middle_traversal=False
            ),
            edge[3].get("length_m", 0.0),
        )
    )
    incoming_edges.sort(
        key=lambda edge: (
            _calculate_splice_score_m(
                graph, _as_route_edge(edge), [], next_edge, config, include_middle_traversal=False
            ),
            edge[3].get("length_m", 0.0),
        )
    )

    # Limit fan-out so the nested search stays local and cheap.
    branch_limit = max(0, int(config.max_detour_branch_candidates))
    outgoing_edges = outgoing_edges[:branch_limit]
    incoming_edges = incoming_edges[:branch_limit]

    original_score_m = _calculate_splice_score_m(
        graph, previous_edge, [], next_edge, config, include_middle_traversal=False
    )

    best_detour: tuple[tuple[float, float, float, int], list[RouteEdge], float, float] | None = None

    for first_graph_edge in outgoing_edges:
        first_edge = _as_route_edge(first_graph_edge)

        # A useful detour must not begin with another U-turn.
        if _is_uturn_transition(previous_edge, first_edge, config):
            continue

        first_length_m = _get_route_edge_length_m(first_edge)
        if first_length_m > max_extra_distance_m:
            continue

        for last_graph_edge in incoming_edges:
            last_edge = _as_route_edge(last_graph_edge)

            # Likewise, the return into the original next edge must not U-turn.
            if _is_uturn_transition(last_edge, next_edge, config):
                continue

            last_length_m = _get_route_edge_length_m(last_edge)
            remaining_distance_m = max_extra_distance_m - first_length_m - last_length_m

            if remaining_distance_m < -1e-9:
                continue

            # Connect the exit branch to the return branch without revisiting the pivot.
            middle_edges = _shortest_path_edges_bounded(
                graph,
                first_edge[1],
                last_edge[0],
                max(0.0, remaining_distance_m),
                allow_wrong_way=allow_wrong_way,
                forbidden_node=pivot_node,
                previous_edge=first_edge,
                next_edge=last_edge,
                config=config,
            )
            if middle_edges is None:
                continue

            detour_cycle = [first_edge, *middle_edges, last_edge]
            detour_distance_m = sum(_get_route_edge_length_m(edge) for edge in detour_cycle)

            if detour_distance_m > max_extra_distance_m + 1e-6:
                continue

            detour_score_m = _calculate_splice_score_m(
                graph, previous_edge, detour_cycle, next_edge, config, include_middle_traversal=True
            )
            score_delta_m = detour_score_m - original_score_m

            # Removing the U-turn alone is insufficient; the full local score
            # must improve after all traversal and maneuver penalties.
            if score_delta_m >= -1e-9:
                continue

            candidate_key = (score_delta_m, detour_score_m, detour_distance_m, len(detour_cycle))

            if best_detour is None or candidate_key < best_detour[0]:
                best_detour = (candidate_key, detour_cycle, detour_distance_m, score_delta_m)

    if best_detour is None:
        return None

    detour_candidate: DetourCandidate = {
        "cycle": best_detour[1],
        "extra_m": best_detour[2],
        "delta_score_m": best_detour[3],
    }
    return detour_candidate


def reduce_avoidable_uturns_with_detours(
    graph: nx.MultiDiGraph,
    route_circuit: Sequence[RouteEdge],
    config: RoutingConfig = CFG,
    allow_wrong_way_detours: bool = False,
) -> DetourResult:
    """
    Reduce avoidable U-turns by inserting improving local detour loops.

    Each avoidable U-turn is tested for an alternative cycle around its pivot.
    A detour is inserted only when its exact local route score is lower. Forced
    dead-end U-turns are preserved.

    :param graph: Directed road network graph.
    :param route_circuit: Current ordered route circuit.
    :param config: Route scoring and detour-search configuration.
    :param allow_wrong_way_detours: Whether detours may use wrong-way edges.
    :return: Updated route, inserted distance, insertion count, and score improvement.

    Example::
        In: reduce_avoidable_uturns_with_detours(graph, route_circuit)
        Out: (updated_route, inserted_distance_m, insertion_count, score_gain_m)
    """
    if not route_circuit or config.uturn_equivalent_m <= 0:
        return list(route_circuit), 0.0, 0, 0.0

    route = list(route_circuit)
    inserted_distance_m = 0.0
    insertion_count = 0
    total_score_improvement_m = 0.0
    route_index = 1

    while route_index < len(route) and insertion_count < config.max_uturn_detour_insertions:
        previous_edge = route[route_index - 1]
        next_edge = route[route_index]

        # Preserve forced dead-end U-turns; only avoidable ones are candidates.
        if not _is_uturn_transition(previous_edge, next_edge, config) or _is_forced_dead_end_uturn(
            graph, previous_edge, next_edge, config
        ):
            route_index += 1
            continue

        detour = _find_best_uturn_detour(
            graph,
            previous_edge,
            next_edge,
            max_extra_distance_m=float(config.uturn_equivalent_m),
            allow_wrong_way=allow_wrong_way_detours,
            config=config,
        )

        if detour is None:
            route_index += 1
            continue

        # Insert the improving loop immediately before the original return edge.
        route[route_index:route_index] = detour["cycle"]
        inserted_distance_m += detour["extra_m"]
        total_score_improvement_m -= detour["delta_score_m"]
        insertion_count += 1

        # Recheck the new boundaries because another avoidable U-turn may appear.
        route_index = max(1, route_index - 1)

    return (route, inserted_distance_m, insertion_count, total_score_improvement_m)
