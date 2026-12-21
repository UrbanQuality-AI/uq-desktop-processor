"""Route-improvement utilities for replacing avoidable U-turns with downstream rejoin shortcuts."""

from collections.abc import Hashable, Mapping, Sequence
from typing import Any, cast

import networkx as nx

from ..config import CFG, RoutingConfig
from ..scoring import (
    _calculate_splice_score_m,
    _get_edge_data,
    _get_edge_end_node,
    _get_edge_start_node,
    _get_required_base_ids,
    _is_forced_dead_end_uturn,
    _is_uturn_transition,
)
from .path_search import _shortest_path_edges_bounded

type Node = Hashable
type EdgeData = dict[str, Any]
type RouteEdge = tuple[Node, Node, EdgeData]
type RequiredSegment = Mapping[str, Any]
type ShortcutResult = tuple[list[RouteEdge], float, float, int, float, int]
type RejoinCandidate = tuple[int, float, int, Node, RouteEdge | None]
type ShortcutReplacement = tuple[tuple[float, float, float, int, int], int, list[RouteEdge], float, float, float, int]


def _get_edge_length_m(edge: RouteEdge) -> float:
    """
    Return the physical length of a route edge.

    :param edge: Route edge to inspect.
    :return: Edge length in meters.
    """
    edge_data = _get_edge_data(edge)
    return float(edge_data.get("length_m", 0.0)) if edge_data else 0.0


def _get_edge_signature(edge: RouteEdge) -> tuple[Node | None, Node | None, Any]:
    """
    Build a compact identity signature for comparing route edges.

    :param edge: Route edge to describe.
    :return: Tuple containing start node, end node, and base-segment identifier.
    """
    edge_data = _get_edge_data(edge)
    return (
        _get_edge_start_node(edge),
        _get_edge_end_node(edge),
        edge_data.get("base_id") if edge_data else None,
    )


def _has_incident_optional_edge(
    graph: nx.MultiDiGraph, node: Node, required_base_ids: set[Any], allow_wrong_way: bool
) -> bool:
    """
    Check whether a node is incident to an eligible optional edge.

    :param graph: Directed road network graph.
    :param node: Node to inspect.
    :param required_base_ids: Required segment identifiers.
    :param allow_wrong_way: Whether wrong-way edges may qualify.
    :return: True when an eligible optional incoming or outgoing edge exists.
    """
    in_edges = cast(Any, graph.in_edges)
    out_edges = cast(Any, graph.out_edges)
    incident_edges = list(in_edges(node, keys=True, data=True)) + list(out_edges(node, keys=True, data=True))

    # Optional connectors make a node a stronger rejoin candidate.
    return any(
        (allow_wrong_way or not edge_data.get("wrong_way", False)) and edge_data.get("base_id") not in required_base_ids
        for _, _, _, edge_data in incident_edges
    )


def _count_required_segment_occurrences(route: Sequence[RouteEdge], required_base_ids: set[Any]) -> dict[Any, int]:
    """
    Count how many times each required base segment appears in a route.

    :param route: Ordered sequence of route edges.
    :param required_base_ids: Set of required ``base_id`` values.
    :return: Mapping from required base identifiers to occurrence counts.
    """
    occurrence_counts = {base_id: 0 for base_id in required_base_ids}

    for _, _, edge_data in route:
        base_id = edge_data.get("base_id")
        if base_id in occurrence_counts:
            occurrence_counts[base_id] += 1

    return occurrence_counts


def _replacement_preserves_required_segments(
    total_occurrence_counts: Mapping[Any, int],
    removed_edges: Sequence[RouteEdge],
    replacement_edges: Sequence[RouteEdge],
    required_base_ids: set[Any],
) -> bool:
    """
    Check whether replacing a route fragment preserves all required segments.

    A replacement is valid only when every required ``base_id`` still occurs at
    least once after removing the original fragment and inserting the shortcut.

    :param total_occurrence_counts: Required-segment counts in the complete route.
    :param removed_edges: Existing route edges that would be removed.
    :param replacement_edges: New edges replacing the removed fragment.
    :param required_base_ids: Set of required ``base_id`` values.
    :return: True when all required segments remain covered.
    """
    occurrence_changes: dict[Any, int] = {}

    for edge in removed_edges:
        edge_data = _get_edge_data(edge)
        base_id = edge_data.get("base_id") if edge_data else None
        if base_id in required_base_ids:
            occurrence_changes[base_id] = occurrence_changes.get(base_id, 0) - 1

    for edge in replacement_edges:
        edge_data = _get_edge_data(edge)
        base_id = edge_data.get("base_id") if edge_data else None
        if base_id in required_base_ids:
            occurrence_changes[base_id] = occurrence_changes.get(base_id, 0) + 1

    # Every required base_id must still appear at least once after the swap.
    return all(total_occurrence_counts.get(base_id, 0) + change >= 1 for base_id, change in occurrence_changes.items())


def _collect_rejoin_candidates(
    graph: nx.MultiDiGraph,
    route: Sequence[RouteEdge],
    route_index: int,
    pivot_node: Node,
    required_base_ids: set[Any],
    scan_ahead_distance_m: float,
    allow_wrong_way_shortcuts: bool,
) -> list[RejoinCandidate]:
    """
    Collect ranked downstream rejoin locations after an avoidable U-turn.

    Nodes with optional incident edges are preferred because they are likely
    connectors. Candidates beyond the scan-ahead distance budget are ignored.

    :param graph: Directed road network graph.
    :param route: Current ordered route edges.
    :param route_index: Index of the first return edge after the U-turn.
    :param pivot_node: U-turn pivot node where the shortcut should begin.
    :param required_base_ids: Required segment identifiers.
    :param scan_ahead_distance_m: Maximum removed distance scanned ahead.
    :param allow_wrong_way_shortcuts: Whether wrong-way edges may qualify as connectors.
    :return: Sorted rejoin candidates ``(priority, distance, index, node, next_edge)``.

    Example::
        In: _collect_rejoin_candidates(graph, route, 3, pivot, required_ids, 400.0, False)
        Out: [(0, 120.0, 5, node_a, next_edge), ...]
    """
    rejoin_candidates: list[RejoinCandidate] = []
    cumulative_removed_distance_m = 0.0

    # Collect downstream rejoin locations before ranking them.
    for rejoin_index in range(route_index + 1, len(route) + 1):
        cumulative_removed_distance_m += _get_edge_length_m(route[rejoin_index - 1])

        if scan_ahead_distance_m > 0.0 and cumulative_removed_distance_m > scan_ahead_distance_m + 1e-9:
            break

        if rejoin_index < len(route):
            following_edge = route[rejoin_index]
            target_node = _get_edge_start_node(following_edge)
        else:
            following_edge = None
            target_node = _get_edge_end_node(route[-1])

        if target_node is None or target_node == pivot_node:
            continue

        priority = int(
            not _has_incident_optional_edge(graph, target_node, required_base_ids, allow_wrong_way_shortcuts)
        )
        rejoin_candidates.append((priority, cumulative_removed_distance_m, rejoin_index, target_node, following_edge))

    rejoin_candidates.sort(key=lambda candidate: candidate[:3])
    return rejoin_candidates


def _evaluate_rejoin_shortcut(
    graph: nx.MultiDiGraph,
    route: Sequence[RouteEdge],
    previous_edge: RouteEdge,
    route_index: int,
    rejoin_index: int,
    pivot_node: Node,
    target_node: Node,
    following_edge: RouteEdge | None,
    required_occurrence_counts: Mapping[Any, int],
    required_base_ids: set[Any],
    allow_wrong_way_shortcuts: bool,
    config: RoutingConfig,
) -> ShortcutReplacement | None:
    """
    Evaluate one downstream rejoin target as a U-turn shortcut replacement.

    A candidate is accepted only when it improves the exact local score, preserves
    required-segment coverage, and does not recreate the original edge sequence.

    :param graph: Directed road network graph.
    :param route: Current ordered route edges.
    :param previous_edge: Edge entering the U-turn pivot.
    :param route_index: Index of the first return edge after the U-turn.
    :param rejoin_index: Exclusive end index of the fragment to replace.
    :param pivot_node: U-turn pivot node where the shortcut begins.
    :param target_node: Downstream node where the shortcut rejoins the route.
    :param following_edge: Route edge immediately after the rejoined node.
    :param required_occurrence_counts: Required-segment counts in the full route.
    :param required_base_ids: Required segment identifiers.
    :param allow_wrong_way_shortcuts: Whether shortcuts may use wrong-way edges.
    :param config: Route scoring and shortcut-search configuration.
    :return: Ranked replacement tuple, or None when the candidate is rejected.

    Example::
        In: _evaluate_rejoin_shortcut(graph, route, prev, 3, 6, pivot, target, next_edge, ...)
        Out: (candidate_key, 6, shortcut_edges, removed_m, added_m, gain_m, optional_count)
    """
    removed_segment = route[route_index:rejoin_index]

    original_local_score_m = _calculate_splice_score_m(
        graph, previous_edge, removed_segment, following_edge, config, include_middle_traversal=True
    )
    if original_local_score_m <= 1e-9:
        return None

    # Any shortcut longer than the original exact local score cannot improve it.
    shortcut_edges = _shortest_path_edges_bounded(
        graph,
        pivot_node,
        target_node,
        max_distance_m=float(original_local_score_m),
        allow_wrong_way=allow_wrong_way_shortcuts,
        forbidden_node=pivot_node,
        previous_edge=previous_edge,
        next_edge=following_edge,
        config=config,
    )
    if not shortcut_edges:
        return None

    shortcut_local_score_m = _calculate_splice_score_m(
        graph, previous_edge, shortcut_edges, following_edge, config, include_middle_traversal=True
    )
    score_improvement_m = original_local_score_m - shortcut_local_score_m

    if score_improvement_m <= 1e-9:
        return None

    if not _replacement_preserves_required_segments(
        required_occurrence_counts, removed_segment, shortcut_edges, required_base_ids
    ):
        return None

    # Ignore a replacement that recreates the same physical edge sequence.
    original_signature = [_get_edge_signature(edge) for edge in removed_segment]
    shortcut_signature = [_get_edge_signature(edge) for edge in shortcut_edges]
    if original_signature == shortcut_signature:
        return None

    shortcut_distance_m = sum(_get_edge_length_m(edge) for edge in shortcut_edges)
    removed_segment_distance_m = sum(_get_edge_length_m(edge) for edge in removed_segment)
    optional_edges_in_shortcut = sum(
        1 for edge in shortcut_edges if (_get_edge_data(edge) or {}).get("base_id") not in required_base_ids
    )

    # Prefer the largest improvement, then lower resulting score/distance,
    # and finally greater useful use of optional connector edges.
    candidate_key = (
        -score_improvement_m,
        shortcut_local_score_m,
        shortcut_distance_m,
        -optional_edges_in_shortcut,
        rejoin_index,
    )
    return (
        candidate_key,
        rejoin_index,
        shortcut_edges,
        removed_segment_distance_m,
        shortcut_distance_m,
        score_improvement_m,
        optional_edges_in_shortcut,
    )


def _find_best_uturn_rejoin_shortcut(
    graph: nx.MultiDiGraph,
    route: Sequence[RouteEdge],
    route_index: int,
    previous_edge: RouteEdge,
    required_base_ids: set[Any],
    maximum_target_count: int,
    scan_ahead_distance_m: float,
    allow_wrong_way_shortcuts: bool,
    config: RoutingConfig,
) -> ShortcutReplacement | None:
    """
    Find the best improving rejoin shortcut for one avoidable U-turn.

    :param graph: Directed road network graph.
    :param route: Current ordered route edges.
    :param route_index: Index of the first return edge after the U-turn.
    :param previous_edge: Edge entering the U-turn pivot.
    :param required_base_ids: Required segment identifiers.
    :param maximum_target_count: Maximum number of rejoin targets to evaluate.
    :param scan_ahead_distance_m: Maximum removed distance scanned ahead.
    :param allow_wrong_way_shortcuts: Whether shortcuts may use wrong-way edges.
    :param config: Route scoring and shortcut-search configuration.
    :return: Best improving replacement, or None when none exists.

    Example::
        In: _find_best_uturn_rejoin_shortcut(graph, route, 3, prev, required_ids, 5, 400.0, False, CFG)
        Out: (candidate_key, rejoin_index, shortcut_edges, ...)
    """
    pivot_node = _get_edge_end_node(previous_edge)
    if pivot_node is None:
        return None

    required_occurrence_counts = _count_required_segment_occurrences(route, required_base_ids)
    rejoin_candidates = _collect_rejoin_candidates(
        graph,
        route,
        route_index,
        pivot_node,
        required_base_ids,
        scan_ahead_distance_m,
        allow_wrong_way_shortcuts,
    )

    best_replacement: ShortcutReplacement | None = None

    for (
        _priority,
        _distance_to_candidate,
        rejoin_index,
        target_node,
        following_edge,
    ) in rejoin_candidates[:maximum_target_count]:
        candidate = _evaluate_rejoin_shortcut(
            graph,
            route,
            previous_edge,
            route_index,
            rejoin_index,
            pivot_node,
            target_node,
            following_edge,
            required_occurrence_counts,
            required_base_ids,
            allow_wrong_way_shortcuts,
            config,
        )
        if candidate is None:
            continue

        if best_replacement is None or candidate[0] < best_replacement[0]:
            best_replacement = candidate

    return best_replacement


def replace_avoidable_uturns_with_rejoin_shortcuts(
    graph: nx.MultiDiGraph,
    route_circuit: Sequence[RouteEdge],
    required_segments: Sequence[RequiredSegment],
    config: RoutingConfig = CFG,
    allow_wrong_way_shortcuts: bool = False,
) -> ShortcutResult:
    """
    Replace avoidable U-turn return fragments with shortcuts that rejoin later.

    Orchestrates local shortcut search:

    1. Scan the route for avoidable U-turns.
    2. Collect ranked downstream rejoin targets within the scan-ahead budget.
    3. Evaluate improving shortcuts that preserve required-segment coverage.
    4. Apply the best replacement and recheck the modified boundary.

    :param graph: Directed road network graph.
    :param route_circuit: Current ordered route circuit.
    :param required_segments: Metadata describing required route segments.
    :param config: Route scoring and shortcut-search configuration.
    :param allow_wrong_way_shortcuts: Whether shortcuts may use wrong-way edges.
    :return: Updated route, added distance, removed distance, replacement count,
        score improvement, and optional-edge usage count.

    Example::
        In: replace_avoidable_uturns_with_rejoin_shortcuts(
            graph, route_circuit, required_segments
        )
        Out: (route, added_m, removed_m, replacements, score_gain_m, optional_edges)
    """
    if not route_circuit or config.uturn_equivalent_m <= 0:
        return list(route_circuit), 0.0, 0.0, 0, 0.0, 0

    route = list(route_circuit)
    required_base_ids = _get_required_base_ids(required_segments)

    replacement_count = 0
    added_distance_m = 0.0
    removed_distance_m = 0.0
    total_score_improvement_m = 0.0
    optional_edge_usage_count = 0
    route_index = 1

    maximum_replacements = max(0, int(config.max_uturn_shortcut_replacements))
    maximum_target_count = max(1, int(config.uturn_shortcut_max_targets))
    scan_ahead_distance_m = max(0.0, float(config.uturn_shortcut_scan_ahead_m))

    while route_index < len(route) and replacement_count < maximum_replacements:
        previous_edge = route[route_index - 1]
        first_return_edge = route[route_index]

        # Skip forced dead-end U-turns; they cannot be shortcut safely.
        if not _is_uturn_transition(previous_edge, first_return_edge, config) or _is_forced_dead_end_uturn(
            graph, previous_edge, first_return_edge, config
        ):
            route_index += 1
            continue

        best_replacement = _find_best_uturn_rejoin_shortcut(
            graph,
            route,
            route_index,
            previous_edge,
            required_base_ids,
            maximum_target_count,
            scan_ahead_distance_m,
            allow_wrong_way_shortcuts,
            config,
        )

        if best_replacement is None:
            route_index += 1
            continue

        (
            _candidate_key,
            selected_rejoin_index,
            selected_shortcut_edges,
            selected_removed_distance_m,
            selected_added_distance_m,
            selected_score_improvement_m,
            selected_optional_edge_count,
        ) = best_replacement

        # Swap the return fragment for the improving shortcut.
        route[route_index:selected_rejoin_index] = selected_shortcut_edges

        removed_distance_m += selected_removed_distance_m
        added_distance_m += selected_added_distance_m
        total_score_improvement_m += selected_score_improvement_m
        optional_edge_usage_count += selected_optional_edge_count
        replacement_count += 1

        # Recheck the modified boundary because another avoidable U-turn may appear.
        route_index = max(1, route_index - 1)

    return (
        route,
        added_distance_m,
        removed_distance_m,
        replacement_count,
        total_score_improvement_m,
        optional_edge_usage_count,
    )
