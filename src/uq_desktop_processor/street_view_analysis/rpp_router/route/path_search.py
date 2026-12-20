"""Bounded path-search utilities for local route improvements and detour optimization."""

import heapq
from collections.abc import Hashable, Sequence
from typing import Any, cast

import networkx as nx

from ..config import CFG, RoutingConfig
from ..scoring import _calculate_effective_edge_cost_m, _calculate_transition_score_m

type Node = Hashable
type EdgeKey = Hashable
type EdgeData = dict[str, Any]
type RouteEdge = tuple[Node, Node, EdgeData]
type GraphEdge = tuple[Node, Node, EdgeKey, EdgeData]
type SearchState = tuple[Node, Node, EdgeKey]
type ParetoLabel = tuple[float, float]
type SearchQueueEntry = tuple[float, float, int, Node, Node, EdgeKey, list[RouteEdge]]
type TargetCandidate = tuple[float, float, list[RouteEdge]]


def _get_eligible_outgoing_edges(graph: nx.MultiDiGraph, node: Node, allow_wrong_way: bool = False) -> list[GraphEdge]:
    """
    Return outgoing edges eligible for local path searches.

    Wrong-way edges are excluded unless explicitly allowed.

    :param graph: Directed road network graph.
    :param node: Node whose outgoing edges should be inspected.
    :param allow_wrong_way: Whether wrong-way edges may be returned.
    :return: Eligible ``(u, v, key, data)`` edge tuples.
    """
    # NetworkX OutEdgeView stubs need a cast for keys=True, data=True.
    out_edges = cast(Any, graph.out_edges)
    return [
        (start_node, end_node, edge_key, edge_data)
        for start_node, end_node, edge_key, edge_data in out_edges(node, keys=True, data=True)
        if allow_wrong_way or not edge_data.get("wrong_way", False)
    ]


def _get_eligible_incoming_edges(graph: nx.MultiDiGraph, node: Node, allow_wrong_way: bool = False) -> list[GraphEdge]:
    """
    Return incoming edges eligible for local path searches.

    Wrong-way edges are excluded unless explicitly allowed.

    :param graph: Directed road network graph.
    :param node: Node whose incoming edges should be inspected.
    :param allow_wrong_way: Whether wrong-way edges may be returned.
    :return: Eligible ``(u, v, key, data)`` edge tuples.
    """
    in_edges = cast(Any, graph.in_edges)
    return [
        (start_node, end_node, edge_key, edge_data)
        for start_node, end_node, edge_key, edge_data in in_edges(node, keys=True, data=True)
        if allow_wrong_way or not edge_data.get("wrong_way", False)
    ]


def _is_pareto_label_dominated(state_labels: Sequence[ParetoLabel], physical_distance_m: float, score_m: float) -> bool:
    """
    Check whether a candidate Pareto label is dominated by an existing label.

    A label is dominated when another label is better or equal in both physical
    distance and route score.

    :param state_labels: Existing Pareto labels for one search state.
    :param physical_distance_m: Physical path distance of the candidate label.
    :param score_m: Exact local route score of the candidate label.
    :return: True when the candidate is dominated.

    Example::
        In: _is_pareto_label_dominated([(100.0, 120.0)], 110.0, 130.0)
        Out: True
    """
    # Dominated if another label is better or equal in both dimensions.
    return any(distance <= physical_distance_m + 1e-9 and score <= score_m + 1e-9 for distance, score in state_labels)


def _prune_labels_dominated_by_candidate(
    state_labels: list[ParetoLabel], physical_distance_m: float, score_m: float
) -> None:
    """
    Remove existing labels that the candidate Pareto label improves upon.

    :param state_labels: Mutable Pareto-label list for one search state.
    :param physical_distance_m: Physical path distance of the candidate label.
    :param score_m: Exact local route score of the candidate label.
    :return: None.

    Example::
        In: _prune_labels_dominated_by_candidate(labels, 90.0, 100.0)
        Out: None
    """
    # Drop labels that the new one is better or equal in both dimensions.
    state_labels[:] = [
        (distance, score)
        for distance, score in state_labels
        if not (physical_distance_m <= distance + 1e-9 and score_m <= score + 1e-9)
    ]


def _trim_pareto_labels(state_labels: list[ParetoLabel], maximum_labels: int) -> None:
    """
    Bound the number of Pareto labels kept for one search state.

    Labels are sorted by score, then distance, so the best-scoring labels remain.

    :param state_labels: Mutable Pareto-label list for one search state.
    :param maximum_labels: Maximum number of labels retained.
    :return: None.

    Example::
        In: _trim_pareto_labels(labels, 4)
        Out: None
    """
    # Bound memory per state; keep the best-scoring labels first.
    if len(state_labels) > maximum_labels:
        state_labels.sort(key=lambda label: (label[1], label[0]))
        del state_labels[maximum_labels:]


def _is_dominated_or_register_label(
    pareto_labels_by_state: dict[SearchState, list[ParetoLabel]],
    state: SearchState,
    physical_distance_m: float,
    score_m: float,
    maximum_labels: int,
) -> bool:
    """
    Check whether a Pareto label is dominated and register it if not.

    Orchestrates domination checks, pruning of worsened labels, registration of
    the new label, and per-state memory bounding.

    :param pareto_labels_by_state: Pareto labels indexed by search state.
    :param state: Search state defined by node and incoming edge.
    :param physical_distance_m: Physical path distance of the label.
    :param score_m: Exact local route score of the label.
    :param maximum_labels: Maximum number of labels retained per state.
    :return: True when the label is dominated.

    Example::
        In: _is_dominated_or_register_label(labels_by_state, state, 100.0, 120.0, 4)
        Out: False
    """
    state_labels = pareto_labels_by_state.setdefault(state, [])

    if _is_pareto_label_dominated(state_labels, physical_distance_m, score_m):
        return True

    _prune_labels_dominated_by_candidate(state_labels, physical_distance_m, score_m)
    state_labels.append((physical_distance_m, score_m))
    _trim_pareto_labels(state_labels, maximum_labels)
    return False


def _is_forbidden_intermediate_node(end_node: Node, forbidden_node: Node | None, target_node: Node) -> bool:
    """
    Check whether expanding into a node would revisit a forbidden pivot early.

    :param end_node: Candidate successor node.
    :param forbidden_node: Optional node that may not be revisited before the target.
    :param target_node: Intended search destination.
    :return: True when the successor is forbidden before the target.

    Example::
        In: _is_forbidden_intermediate_node(pivot, pivot, target)
        Out: True
    """
    # Avoid revisiting a forbidden pivot before the target is reached.
    return forbidden_node is not None and end_node == forbidden_node and end_node != target_node


def _enqueue_nondominated_path(
    search_queue: list[SearchQueueEntry],
    pareto_labels_by_state: dict[SearchState, list[ParetoLabel]],
    *,
    score_m: float,
    distance_m: float,
    end_node: Node,
    previous_node: Node,
    edge_key: EdgeKey,
    path: list[RouteEdge],
    queue_serial: int,
    maximum_labels: int,
) -> int:
    """
    Enqueue a path extension when its Pareto label is not dominated.

    :param search_queue: Priority queue of active search paths.
    :param pareto_labels_by_state: Pareto labels indexed by search state.
    :param score_m: Exact local route score of the candidate path.
    :param distance_m: Physical path distance of the candidate path.
    :param end_node: Node reached by the candidate extension.
    :param previous_node: Node from which the last edge departed.
    :param edge_key: NetworkX key of the last traversed edge.
    :param path: Full candidate edge sequence.
    :param queue_serial: Current deterministic queue serial counter.
    :param maximum_labels: Maximum Pareto labels retained per state.
    :return: Updated queue serial counter.

    Example::
        In: _enqueue_nondominated_path(queue, labels, score_m=10.0, ...)
        Out: 1
    """
    search_state = (end_node, previous_node, edge_key)
    if _is_dominated_or_register_label(pareto_labels_by_state, search_state, distance_m, score_m, maximum_labels):
        return queue_serial

    queue_serial += 1
    # Queue entries: (score, distance, serial, current_node, previous_node, edge_key, path)
    heapq.heappush(
        search_queue,
        (score_m, distance_m, queue_serial, end_node, previous_node, edge_key, path),
    )
    return queue_serial


def _seed_bounded_path_search(
    graph: nx.MultiDiGraph,
    source_node: Node,
    target_node: Node,
    max_distance_m: float,
    allow_wrong_way: bool,
    forbidden_node: Node | None,
    previous_edge: RouteEdge | None,
    config: RoutingConfig,
    maximum_labels: int,
) -> tuple[list[SearchQueueEntry], dict[SearchState, list[ParetoLabel]], int]:
    """
    Initialize the bounded search with eligible edges leaving the source node.

    :param graph: Directed road network graph.
    :param source_node: Node where the local path search begins.
    :param target_node: Node where the search should terminate.
    :param max_distance_m: Maximum allowed physical path length in meters.
    :param allow_wrong_way: Whether wrong-way edges may be used.
    :param forbidden_node: Optional node that may not be revisited before the target.
    :param previous_edge: Route edge immediately preceding the candidate path.
    :param config: Path-search and route-scoring configuration.
    :param maximum_labels: Maximum Pareto labels retained per state.
    :return: Seeded queue, empty Pareto-label map, and queue serial counter.

    Example::
        In: _seed_bounded_path_search(graph, source, target, 500.0, False, None, prev, CFG, 4)
        Out: (queue, labels_by_state, serial)
    """
    search_queue: list[SearchQueueEntry] = []
    pareto_labels_by_state: dict[SearchState, list[ParetoLabel]] = {}
    queue_serial = 0

    for _, end_node, edge_key, edge_data in _get_eligible_outgoing_edges(graph, source_node, allow_wrong_way):
        if _is_forbidden_intermediate_node(end_node, forbidden_node, target_node):
            continue

        edge_length_m = float(edge_data.get("length_m", 0.0))
        if edge_length_m > max_distance_m + 1e-9:
            continue

        candidate_edge: RouteEdge = (source_node, end_node, edge_data)
        # Include the inbound transition so boundary maneuvers are scored.
        candidate_score_m = _calculate_effective_edge_cost_m(candidate_edge, config) + _calculate_transition_score_m(
            graph, previous_edge, candidate_edge, config
        )

        queue_serial = _enqueue_nondominated_path(
            search_queue,
            pareto_labels_by_state,
            score_m=candidate_score_m,
            distance_m=edge_length_m,
            end_node=end_node,
            previous_node=source_node,
            edge_key=edge_key,
            path=[candidate_edge],
            queue_serial=queue_serial,
            maximum_labels=maximum_labels,
        )

    return search_queue, pareto_labels_by_state, queue_serial


def _update_best_target_candidate(
    graph: nx.MultiDiGraph,
    current_score_m: float,
    current_distance_m: float,
    current_path: list[RouteEdge],
    next_edge: RouteEdge | None,
    best_target_candidate: TargetCandidate | None,
    config: RoutingConfig,
) -> TargetCandidate | None:
    """
    Update the best completed path when the search reaches the target node.

    :param graph: Directed road network graph.
    :param current_score_m: Path score accumulated up to the target.
    :param current_distance_m: Physical path distance up to the target.
    :param current_path: Edge sequence reaching the target.
    :param next_edge: Route edge immediately following the candidate path.
    :param best_target_candidate: Best completed path found so far.
    :param config: Path-search and route-scoring configuration.
    :return: Updated best target candidate.

    Example::
        In: _update_best_target_candidate(graph, 100.0, 80.0, path, next_edge, None, CFG)
        Out: (final_score_m, 80.0, path)
    """
    last_edge = current_path[-1]
    # Add the outbound transition into the following route edge.
    final_score_m = current_score_m + _calculate_transition_score_m(graph, last_edge, next_edge, config)
    target_candidate: TargetCandidate = (final_score_m, current_distance_m, current_path)

    if best_target_candidate is None or target_candidate[:2] < best_target_candidate[:2]:
        return target_candidate
    return best_target_candidate


def _expand_bounded_path_node(
    graph: nx.MultiDiGraph,
    search_queue: list[SearchQueueEntry],
    pareto_labels_by_state: dict[SearchState, list[ParetoLabel]],
    *,
    current_node: Node,
    current_score_m: float,
    current_distance_m: float,
    current_path: list[RouteEdge],
    target_node: Node,
    max_distance_m: float,
    allow_wrong_way: bool,
    forbidden_node: Node | None,
    config: RoutingConfig,
    queue_serial: int,
    maximum_labels: int,
) -> int:
    """
    Expand one non-target search node by enqueueing eligible outgoing edges.

    :param graph: Directed road network graph.
    :param search_queue: Priority queue of active search paths.
    :param pareto_labels_by_state: Pareto labels indexed by search state.
    :param current_node: Node being expanded.
    :param current_score_m: Path score accumulated to the current node.
    :param current_distance_m: Physical path distance to the current node.
    :param current_path: Edge sequence reaching the current node.
    :param target_node: Intended search destination.
    :param max_distance_m: Maximum allowed physical path length in meters.
    :param allow_wrong_way: Whether wrong-way edges may be used.
    :param forbidden_node: Optional node that may not be revisited before the target.
    :param config: Path-search and route-scoring configuration.
    :param queue_serial: Current deterministic queue serial counter.
    :param maximum_labels: Maximum Pareto labels retained per state.
    :return: Updated queue serial counter.

    Example::
        In: _expand_bounded_path_node(graph, queue, labels, current_node=u, ...)
        Out: 4
    """
    last_edge = current_path[-1]

    for _, end_node, edge_key, edge_data in _get_eligible_outgoing_edges(graph, current_node, allow_wrong_way):
        if _is_forbidden_intermediate_node(end_node, forbidden_node, target_node):
            continue

        edge_length_m = float(edge_data.get("length_m", 0.0))
        new_distance_m = current_distance_m + edge_length_m

        # Hard physical-distance budget for local improvements.
        if new_distance_m > max_distance_m + 1e-9:
            continue

        candidate_edge: RouteEdge = (current_node, end_node, edge_data)
        new_score_m = (
            current_score_m
            + _calculate_effective_edge_cost_m(candidate_edge, config)
            + _calculate_transition_score_m(graph, last_edge, candidate_edge, config)
        )

        queue_serial = _enqueue_nondominated_path(
            search_queue,
            pareto_labels_by_state,
            score_m=new_score_m,
            distance_m=new_distance_m,
            end_node=end_node,
            previous_node=current_node,
            edge_key=edge_key,
            path=current_path + [candidate_edge],
            queue_serial=queue_serial,
            maximum_labels=maximum_labels,
        )

    return queue_serial


def _shortest_path_edges_bounded(
    graph: nx.MultiDiGraph,
    source_node: Node,
    target_node: Node,
    max_distance_m: float,
    allow_wrong_way: bool = False,
    forbidden_node: Node | None = None,
    previous_edge: RouteEdge | None = None,
    next_edge: RouteEdge | None = None,
    config: RoutingConfig = CFG,
) -> list[RouteEdge] | None:
    """
    Find the best local path subject to a maximum physical-distance constraint.

    Orchestrates a Pareto-aware bounded search:

    1. Seed the queue with eligible edges leaving the source.
    2. Expand nondominated paths within the physical-distance budget.
    3. Keep the best completed path after applying the outbound transition score.

    :param graph: Directed road network graph.
    :param source_node: Node where the local path search begins.
    :param target_node: Node where the search should terminate.
    :param max_distance_m: Maximum allowed physical path length in meters.
    :param allow_wrong_way: Whether wrong-way edges may be used.
    :param forbidden_node: Optional node that may not be revisited before the target.
    :param previous_edge: Route edge immediately preceding the candidate path.
    :param next_edge: Route edge immediately following the candidate path.
    :param config: Path-search and route-scoring configuration.
    :return: Best edge sequence, an empty list when source equals target,
        or None when no eligible path is found.

    Example::
        In: _shortest_path_edges_bounded(
            graph, source_node, target_node, max_distance_m=500.0
        )
        Out: [(u1, v1, edge_data_1), (u2, v2, edge_data_2), ...]
    """
    if source_node == target_node:
        return []
    if max_distance_m <= 0:
        return None

    maximum_labels = max(1, int(config.detour_pareto_labels_per_state))
    search_queue, pareto_labels_by_state, queue_serial = _seed_bounded_path_search(
        graph,
        source_node,
        target_node,
        max_distance_m,
        allow_wrong_way,
        forbidden_node,
        previous_edge,
        config,
        maximum_labels,
    )

    best_target_candidate: TargetCandidate | None = None

    while search_queue:
        (
            current_score_m,
            current_distance_m,
            _queue_serial,
            current_node,
            _previous_node,
            _previous_edge_key,
            current_path,
        ) = heapq.heappop(search_queue)

        # All remaining costs are non-negative, so an equal or worse score
        # cannot improve an already discovered target path.
        if best_target_candidate is not None and current_score_m >= best_target_candidate[0] - 1e-9:
            continue

        if current_node == target_node:
            best_target_candidate = _update_best_target_candidate(
                graph,
                current_score_m,
                current_distance_m,
                current_path,
                next_edge,
                best_target_candidate,
                config,
            )
            continue

        queue_serial = _expand_bounded_path_node(
            graph,
            search_queue,
            pareto_labels_by_state,
            current_node=current_node,
            current_score_m=current_score_m,
            current_distance_m=current_distance_m,
            current_path=current_path,
            target_node=target_node,
            max_distance_m=max_distance_m,
            allow_wrong_way=allow_wrong_way,
            forbidden_node=forbidden_node,
            config=config,
            queue_serial=queue_serial,
            maximum_labels=maximum_labels,
        )

    return best_target_candidate[2] if best_target_candidate is not None else None
