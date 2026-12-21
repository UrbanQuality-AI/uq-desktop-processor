"""Residual Euler adjacency, turn-aware edge choice, walks, and cycle insertion."""

import random
from collections.abc import Mapping, Sequence
from typing import Any

import networkx as nx

from ...config import CFG, RoutingConfig
from ...scoring import _calculate_splice_score_m, _is_wrong_way_edge
from .types import CandidatePriority, InternalEdge, Node, TraversalKey


def _find_residual_bridge_pairs(adjacency: Mapping[Node, Sequence[InternalEdge]]) -> set[frozenset[Node]]:
    """
    Find unique undirected bridges in the residual Euler adjacency structure.

    Directed residual edges are projected onto an undirected graph. A pair is
    considered a bridge only when NetworkX classifies it as one and exactly one
    residual directed edge connects that physical node pair.

    :param adjacency: Remaining directed Euler edge instances grouped by start node.
    :return: Undirected bridge node pairs represented as frozensets.
    """
    undirected_graph = nx.Graph()
    edge_multiplicity: dict[frozenset[Node], int] = {}

    # Project residual directed edges onto an undirected multiset of node pairs.
    for start_node, edge_instances in adjacency.items():
        for edge in edge_instances:
            end_node = edge["v"]
            if start_node == end_node:
                continue

            # Self-loops never act as bridges between distinct components.
            node_pair = frozenset((start_node, end_node))
            edge_multiplicity[node_pair] = edge_multiplicity.get(node_pair, 0) + 1
            undirected_graph.add_edge(start_node, end_node)

    if undirected_graph.number_of_edges() == 0:
        return set()

    try:
        # Only unique physical bridges matter for the ordering heuristic.
        return {
            frozenset((first_node, second_node))
            for first_node, second_node in nx.bridges(undirected_graph)
            if edge_multiplicity.get(frozenset((first_node, second_node)), 0) == 1
        }
    except nx.NetworkXError:
        # Bridge avoidance is only an ordering heuristic, not a reconstruction requirement.
        return set()


def _find_best_cycle_insertion_index(
    graph: nx.MultiDiGraph,
    trail: Sequence[InternalEdge],
    start_node: Node,
    cycle: Sequence[InternalEdge],
    cycle_start_node: Node,
    config: RoutingConfig = CFG,
) -> int:
    """
    Find the lowest-cost position for inserting a closed Euler cycle into a trail.

    Every occurrence of ``cycle_start_node`` is evaluated. Only order-dependent
    transition costs matter because cycle traversal cost is identical regardless
    of insertion position.

    :param graph: Directed road network graph.
    :param trail: Current ordered internal Euler trail.
    :param start_node: Starting node of the current trail.
    :param cycle: Closed edge sequence to insert.
    :param cycle_start_node: Node where the cycle begins and ends.
    :param config: Route scoring configuration.
    :return: Insertion index producing the smallest local score increase.
    :raises RuntimeError: If no compatible insertion point exists.
    """
    trail_vertices = [start_node] + [edge["v"] for edge in trail]
    best_candidate: tuple[tuple[float, int], int] | None = None

    for insertion_index, node in enumerate(trail_vertices):
        # A closed cycle can only be spliced where its start/end node already appears.
        if node != cycle_start_node:
            continue

        previous_edge = trail[insertion_index - 1] if insertion_index > 0 else None
        next_edge = trail[insertion_index] if insertion_index < len(trail) else None

        # Compare only the splice boundaries; the cycle cost itself is constant.
        original_score_m = _calculate_splice_score_m(
            graph, previous_edge, [], next_edge, config, include_middle_traversal=False
        )
        inserted_score_m = _calculate_splice_score_m(
            graph, previous_edge, cycle, next_edge, config, include_middle_traversal=False
        )

        # Prefer the smallest local score increase, then the earliest index.
        candidate_key = (inserted_score_m - original_score_m, insertion_index)
        if best_candidate is None or candidate_key < best_candidate[0]:
            best_candidate = candidate_key, insertion_index

    if best_candidate is None:
        raise RuntimeError(f"No valid insertion point found for cycle starting at {cycle_start_node}.")

    return best_candidate[1]


def _build_residual_adjacency(
    graph: nx.MultiDiGraph, edge_traversal_counts: Mapping[TraversalKey, int]
) -> tuple[dict[Node, list[InternalEdge]], int]:
    """
    Expand solver traversal counts into residual Euler edge instances.

    :param graph: Directed road network graph.
    :param edge_traversal_counts: ``(u, v, key)`` edges mapped to traversal counts.
    :return: Residual adjacency lists and total edge-instance count.

    Example::
        In: _build_residual_adjacency(graph, {(u, v, 0): 2})
        Out: ({u: [edge, edge]}, 2)
    """
    residual_adjacency: dict[Node, list[InternalEdge]] = {}
    edge_instance_serial = 0
    total_edge_instances = 0

    # Expand solver traversal counts into individual residual edge instances.
    for (edge_start_node, edge_end_node, edge_key), traversal_count in edge_traversal_counts.items():
        edge_data = graph[edge_start_node][edge_end_node][edge_key]

        for _ in range(traversal_count):
            edge_instance_serial += 1
            total_edge_instances += 1

            residual_adjacency.setdefault(edge_start_node, []).append(
                {
                    "u": edge_start_node,
                    "v": edge_end_node,
                    "k": edge_key,
                    "data": edge_data,
                    "serial": edge_instance_serial,
                }
            )

    return residual_adjacency, total_edge_instances


def _residual_candidate_priority(
    graph: nx.MultiDiGraph,
    residual_adjacency: Mapping[Node, Sequence[InternalEdge]],
    candidate_edge: InternalEdge,
    incoming_edge: InternalEdge | None,
    candidate_count: int,
    bridge_pairs: set[frozenset[Node]],
    unserved_required_base_ids: set[Any],
    config: RoutingConfig,
    randomize: bool,
    random_generator: random.Random,
) -> CandidatePriority:
    """
    Build the lexicographic priority key for a residual edge candidate.

    Prefer non-bridges, unserved required edges, smoother turns, wrong-way
    continuity, and same-road continuation.

    :param graph: Directed road network graph.
    :param residual_adjacency: Remaining residual edges by start node.
    :param candidate_edge: Residual edge instance being evaluated.
    :param incoming_edge: Previously selected residual edge instance.
    :param candidate_count: Number of outgoing candidates at the current node.
    :param bridge_pairs: Unique residual bridge node pairs.
    :param unserved_required_base_ids: Required base IDs not yet traversed.
    :param config: Euler reconstruction and scoring configuration.
    :param randomize: Whether to perturb transition scores with jitter.
    :param random_generator: Random generator used for optional jitter.
    :return: Candidate traversal-priority tuple.

    Example::
        In: _residual_candidate_priority(graph, adjacency, edge, prev, 2, bridges, unserved, CFG, False, rng)
        Out: (12.0, 0, 0, 0, -1, 0, 40.0, 3)
    """
    candidate_data = candidate_edge["data"]
    node_pair = frozenset((candidate_edge["u"], candidate_edge["v"]))

    # Prefer non-bridges, unserved required edges, and smoother turns.
    bridge_priority = int(candidate_count > 1 and node_pair in bridge_pairs)
    required_priority = int(candidate_data.get("base_id") not in unserved_required_base_ids)

    # Looking ahead favors edges that expose more still-unserved required work.
    required_edges_ahead = sum(
        1
        for outgoing_edge in residual_adjacency.get(candidate_edge["v"], [])
        if outgoing_edge["data"].get("base_id") in unserved_required_base_ids
    )

    # Prefer staying on the same named / tokenized road when possible.
    same_road_priority = 1
    if incoming_edge is not None:
        same_road_priority = int(incoming_edge["data"].get("road_token") != candidate_data.get("road_token"))

    transition_score_m = _calculate_splice_score_m(
        graph, incoming_edge, [], candidate_edge, config, include_middle_traversal=False
    )

    # Optional jitter diversifies Euler orderings across reconstruction restarts.
    if randomize:
        transition_score_m += random_generator.uniform(0.0, max(0.0, config.euler_choice_jitter_m))

    # Prefer continuing a wrong-way episode over starting/stopping mid-route.
    wrong_way_continuity_priority = 0
    if incoming_edge is not None and _is_wrong_way_edge(incoming_edge):
        wrong_way_continuity_priority = int(not _is_wrong_way_edge(candidate_edge))

    # Lexicographic key: lower is better; serial breaks remaining ties stably.
    return (
        transition_score_m,
        bridge_priority,
        required_priority,
        wrong_way_continuity_priority,
        -required_edges_ahead,
        same_road_priority,
        float(candidate_data.get("length_m", 0.0)),
        candidate_edge["serial"],
    )


def _choose_next_residual_edge(
    graph: nx.MultiDiGraph,
    residual_adjacency: dict[Node, list[InternalEdge]],
    from_node: Node,
    incoming_edge: InternalEdge | None,
    unserved_required_base_ids: set[Any],
    config: RoutingConfig,
    randomize: bool,
    random_generator: random.Random,
) -> InternalEdge | None:
    """
    Select and remove the most suitable residual edge from a node.

    :param graph: Directed road network graph.
    :param residual_adjacency: Mutable residual edges by start node.
    :param from_node: Node from which the next edge must originate.
    :param incoming_edge: Previously selected residual edge instance.
    :param unserved_required_base_ids: Required base IDs not yet traversed.
    :param config: Euler reconstruction and scoring configuration.
    :param randomize: Whether to perturb local edge choices using configured jitter.
    :param random_generator: Random generator used for optional jitter.
    :return: Selected edge instance, or None when no outgoing edge remains.

    Example::
        In: _choose_next_residual_edge(graph, adjacency, node, prev, unserved, CFG, False, rng)
        Out: {"u": ..., "v": ..., "k": 0, "data": {...}, "serial": 1}
    """
    candidate_edges = residual_adjacency.get(from_node, [])
    if not candidate_edges:
        return None

    # Bridge detection is only useful when a real choice exists.
    bridge_pairs = _find_residual_bridge_pairs(residual_adjacency) if len(candidate_edges) > 1 else set()

    # Pick the residual edge with the best lexicographic priority key.
    selected_index = min(
        range(len(candidate_edges)),
        key=lambda index: _residual_candidate_priority(
            graph,
            residual_adjacency,
            candidate_edges[index],
            incoming_edge,
            len(candidate_edges),
            bridge_pairs,
            unserved_required_base_ids,
            config,
            randomize,
            random_generator,
        ),
    )
    selected_residual_edge = candidate_edges.pop(selected_index)

    # Serving a required base id removes it from the unserved set.
    unserved_required_base_ids.discard(selected_residual_edge["data"].get("base_id"))
    return selected_residual_edge


def _walk_residual_until_stuck(
    graph: nx.MultiDiGraph,
    residual_adjacency: dict[Node, list[InternalEdge]],
    walk_start_node: Node,
    unserved_required_base_ids: set[Any],
    config: RoutingConfig,
    randomize: bool,
    random_generator: random.Random,
) -> tuple[list[InternalEdge], Node]:
    """
    Follow residual edges until no outgoing edge remains.

    :param graph: Directed road network graph.
    :param residual_adjacency: Mutable residual edges by start node.
    :param walk_start_node: Node where the residual walk begins.
    :param unserved_required_base_ids: Required base IDs not yet traversed.
    :param config: Euler reconstruction and scoring configuration.
    :param randomize: Whether to perturb local edge choices using configured jitter.
    :param random_generator: Random generator used for optional jitter.
    :return: Generated trail and final reached node.

    Example::
        In: _walk_residual_until_stuck(graph, adjacency, start, unserved, CFG, False, rng)
        Out: ([edge_a, edge_b], end_node)
    """
    generated_trail: list[InternalEdge] = []
    walk_node = walk_start_node
    walk_previous_edge: InternalEdge | None = None

    # Keep advancing while the current node still has unused residual outs.
    while residual_adjacency.get(walk_node):
        walk_edge = _choose_next_residual_edge(
            graph,
            residual_adjacency,
            walk_node,
            walk_previous_edge,
            unserved_required_base_ids,
            config,
            randomize,
            random_generator,
        )
        if walk_edge is None:
            break

        generated_trail.append(walk_edge)
        walk_previous_edge = walk_edge
        walk_node = walk_edge["v"]

    return generated_trail, walk_node


def _build_closed_residual_cycle(
    graph: nx.MultiDiGraph,
    residual_adjacency: dict[Node, list[InternalEdge]],
    cycle_start_node: Node,
    unserved_required_base_ids: set[Any],
    total_edge_instances: int,
    config: RoutingConfig,
    randomize: bool,
    random_generator: random.Random,
) -> list[InternalEdge]:
    """
    Reconstruct one closed residual cycle starting from a trail-attached node.

    :param graph: Directed road network graph.
    :param residual_adjacency: Mutable residual edges by start node.
    :param cycle_start_node: Node where the residual cycle begins and ends.
    :param unserved_required_base_ids: Required base IDs not yet traversed.
    :param total_edge_instances: Safety bound for the reconstruction loop.
    :param config: Euler reconstruction and scoring configuration.
    :param randomize: Whether to perturb local edge choices using configured jitter.
    :param random_generator: Random generator used for optional jitter.
    :return: Closed residual edge cycle.
    :raises RuntimeError: If the cycle becomes stuck or exceeds the safety limit.

    Example::
        In: _build_closed_residual_cycle(graph, adjacency, node, unserved, 10, CFG, False, rng)
        Out: [edge_a, edge_b, edge_c]
    """
    cycle: list[InternalEdge] = []
    cycle_node = cycle_start_node
    cycle_previous_edge: InternalEdge | None = None
    safety_counter = 0

    # A valid residual cycle must return to its start without getting stuck.
    while True:
        safety_counter += 1
        if safety_counter > total_edge_instances + 5:
            raise RuntimeError("Safety limit exceeded while reconstructing a residual Euler cycle.")

        if not residual_adjacency.get(cycle_node):
            raise RuntimeError(f"Residual cycle starting at {cycle_start_node} became stuck at {cycle_node}.")

        cycle_edge = _choose_next_residual_edge(
            graph,
            residual_adjacency,
            cycle_node,
            cycle_previous_edge,
            unserved_required_base_ids,
            config,
            randomize,
            random_generator,
        )
        if cycle_edge is None:
            raise RuntimeError(f"Failed to select a residual edge from node {cycle_node}.")

        cycle.append(cycle_edge)
        cycle_previous_edge = cycle_edge
        cycle_node = cycle_edge["v"]

        if cycle_node == cycle_start_node:
            break

    return cycle


def _insert_remaining_residual_cycles(
    graph: nx.MultiDiGraph,
    residual_adjacency: dict[Node, list[InternalEdge]],
    trail: list[InternalEdge],
    start_node: Node,
    unserved_required_base_ids: set[Any],
    total_edge_instances: int,
    config: RoutingConfig,
    randomize: bool,
    random_generator: random.Random,
) -> list[InternalEdge]:
    """
    Insert unused residual cycles into the current Euler trail.

    Unused residual edges must form closed cycles attached to the current trail.
    Each finished cycle is spliced at its lowest-cost trail occurrence.

    :param graph: Directed road network graph.
    :param residual_adjacency: Mutable residual edges by start node.
    :param trail: Current ordered internal Euler trail.
    :param start_node: Starting node of the Euler trail.
    :param unserved_required_base_ids: Required base IDs not yet traversed.
    :param total_edge_instances: Safety bound for cycle reconstruction.
    :param config: Euler reconstruction and scoring configuration.
    :param randomize: Whether to randomize cycle-start selection and edge choices.
    :param random_generator: Random generator used for optional randomization.
    :return: Trail with all residual cycles inserted.

    Example::
        In: _insert_remaining_residual_cycles(graph, adjacency, trail, start, unserved, 10, CFG, False, rng)
        Out: [edge_a, cycle_edge, edge_b, ...]
    """
    # Unused residual edges must form closed cycles attached to the current trail.
    while True:
        trail_vertices = [start_node] + [edge["v"] for edge in trail]
        # Only trail-attached nodes can host the next residual cycle splice.
        cycle_start_nodes = [node for node in trail_vertices if residual_adjacency.get(node)]

        if not cycle_start_nodes:
            break

        # Deterministic first attachment unless diversification is requested.
        cycle_start_node = random_generator.choice(cycle_start_nodes) if randomize else cycle_start_nodes[0]
        cycle = _build_closed_residual_cycle(
            graph,
            residual_adjacency,
            cycle_start_node,
            unserved_required_base_ids,
            total_edge_instances,
            config,
            randomize,
            random_generator,
        )

        # Splice the finished cycle at its lowest-cost trail occurrence.
        insertion_index = _find_best_cycle_insertion_index(graph, trail, start_node, cycle, cycle_start_node, config)
        trail[insertion_index:insertion_index] = cycle

    return trail
