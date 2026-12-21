"""Local cycle-relocation optimization for Euler trail ordering."""

from collections.abc import Sequence

import networkx as nx

from ...config import CFG, RoutingConfig
from ...scoring import _calculate_trail_order_score_m
from .types import InternalEdge, Node


def _trail_positions_by_node(trail: Sequence[InternalEdge], start_node: Node) -> dict[Node, list[int]]:
    """
    Map each trail vertex to the indices where it occurs.

    :param trail: Ordered internal Euler trail.
    :param start_node: Starting node of the Euler trail.
    :return: Node-to-position-index mapping.

    Example::
        In: _trail_positions_by_node(trail, start_node)
        Out: {start_node: [0, 4], other_node: [1, 2]}
    """
    # Include the trail start, then every successive edge end node.
    trail_vertices = [start_node] + [edge["v"] for edge in trail]
    positions_by_node: dict[Node, list[int]] = {}

    for position, node in enumerate(trail_vertices):
        positions_by_node.setdefault(node, []).append(position)

    return positions_by_node


def _is_better_relocation_candidate(
    candidate_score_m: float,
    candidate_locality: int,
    best_score_m: float,
    best_locality: int | None,
    has_best_trail: bool,
) -> bool:
    """
    Decide whether a relocated trail should replace the current best candidate.

    Score-improving moves always win. Equal scores prefer the more local move.

    :param candidate_score_m: Order score of the candidate relocation.
    :param candidate_locality: Absolute insertion distance from the original cycle.
    :param best_score_m: Best order score found so far in this pass.
    :param best_locality: Locality of the current best relocation.
    :param has_best_trail: Whether a best trail has already been recorded.
    :return: True when the candidate should become the new best.

    Example::
        In: _is_better_relocation_candidate(100.0, 2, 120.0, 5, True)
        Out: True
    """
    if candidate_score_m + 1e-9 < best_score_m:
        return True

    # On score ties, prefer the more local relocation.
    return (
        has_best_trail
        and abs(candidate_score_m - best_score_m) <= 1e-9
        and (best_locality is None or candidate_locality < best_locality)
    )


def _evaluate_cycle_relocation_targets(
    graph: nx.MultiDiGraph,
    remaining_trail: Sequence[InternalEdge],
    cycle: Sequence[InternalEdge],
    start_node: Node,
    cycle_node: Node,
    cycle_start: int,
    maximum_targets: int,
    config: RoutingConfig,
    best_trail: list[InternalEdge] | None,
    best_score_m: float,
    best_locality: int | None,
) -> tuple[list[InternalEdge] | None, float, int | None]:
    """
    Try nearby reinsertion points for one extracted closed cycle.

    :param graph: Directed road network graph.
    :param remaining_trail: Trail with the cycle temporarily removed.
    :param cycle: Closed edge sequence being relocated.
    :param start_node: Starting node of the Euler trail.
    :param cycle_node: Node delimiting the extracted cycle.
    :param cycle_start: Original start index of the cycle in the full trail.
    :param maximum_targets: Maximum number of nearby insertion targets to evaluate.
    :param config: Euler reconstruction and scoring configuration.
    :param best_trail: Best relocated trail found so far.
    :param best_score_m: Best order score found so far.
    :param best_locality: Locality of the current best relocation.
    :return: Updated best trail, score, and locality.

    Example::
        In: _evaluate_cycle_relocation_targets(graph, remaining, cycle, start, node, 2, 3, CFG, None, 100.0, None)
        Out: (candidate_trail, 90.0, 1)
    """
    remaining_vertices = [start_node] + [edge["v"] for edge in remaining_trail]

    # Only the same pivot node can host the extracted closed cycle.
    insertion_targets = [
        index for index, candidate_node in enumerate(remaining_vertices) if candidate_node == cycle_node
    ]
    # Prefer nearby reinsertion points before distant ones.
    insertion_targets.sort(key=lambda index: abs(index - cycle_start))

    for insertion_index in insertion_targets[:maximum_targets]:
        if insertion_index == cycle_start:
            continue

        # Rebuild the trail with the cycle spliced at the candidate index.
        candidate_trail = (
            list(remaining_trail[:insertion_index]) + list(cycle) + list(remaining_trail[insertion_index:])
        )
        candidate_score_m = _calculate_trail_order_score_m(graph, candidate_trail, config)
        candidate_locality = abs(insertion_index - cycle_start)

        if _is_better_relocation_candidate(
            candidate_score_m,
            candidate_locality,
            best_score_m,
            best_locality,
            best_trail is not None,
        ):
            best_trail = candidate_trail
            best_score_m = candidate_score_m
            best_locality = candidate_locality

    return best_trail, best_score_m, best_locality


def _find_best_cycle_relocation(
    graph: nx.MultiDiGraph,
    current_trail: Sequence[InternalEdge],
    start_node: Node,
    current_score_m: float,
    maximum_targets: int,
    config: RoutingConfig,
) -> tuple[list[InternalEdge] | None, float]:
    """
    Find the best improving cycle relocation in one optimization pass.

    Consecutive occurrences of the same node delimit closed subcycles that can
    be removed and reinserted at another occurrence of that node.

    :param graph: Directed road network graph.
    :param current_trail: Current ordered internal Euler trail.
    :param start_node: Starting node of the Euler trail.
    :param current_score_m: Order score of ``current_trail``.
    :param maximum_targets: Maximum nearby insertion targets per cycle.
    :param config: Euler reconstruction and scoring configuration.
    :return: Best relocated trail and score, or ``(None, current_score_m)``.

    Example::
        In: _find_best_cycle_relocation(graph, trail, start, 100.0, 3, CFG)
        Out: (improved_trail, 90.0)
    """
    positions_by_node = _trail_positions_by_node(current_trail, start_node)

    best_trail: list[InternalEdge] | None = None
    best_score_m = current_score_m
    best_locality: int | None = None

    # Consecutive occurrences of the same node delimit closed subcycles.
    for node, positions in positions_by_node.items():
        # Need the start visit plus at least two later visits to form a movable cycle.
        if len(positions) < 3:
            continue

        for position_index in range(len(positions) - 1):
            cycle_start = positions[position_index]
            cycle_end = positions[position_index + 1]

            # Skip empty or whole-trail spans that are not useful subcycles.
            if cycle_end <= cycle_start or cycle_end - cycle_start >= len(current_trail):
                continue

            cycle = list(current_trail[cycle_start:cycle_end])
            if not cycle:
                continue

            # Remove the cycle, then try nearby reinsertion points first.
            remaining_trail = list(current_trail[:cycle_start]) + list(current_trail[cycle_end:])
            best_trail, best_score_m, best_locality = _evaluate_cycle_relocation_targets(
                graph,
                remaining_trail,
                cycle,
                start_node,
                node,
                cycle_start,
                maximum_targets,
                config,
                best_trail,
                best_score_m,
                best_locality,
            )

    return best_trail, best_score_m


def _optimize_cycle_relocations(
    graph: nx.MultiDiGraph, trail: Sequence[InternalEdge], start_node: Node, config: RoutingConfig = CFG
) -> tuple[list[InternalEdge], float, int]:
    """
    Improve Euler edge ordering by relocating closed cycles within the trail.

    Orchestrates repeated local search passes:

    1. Identify closed subcycles from repeated trail nodes.
    2. Evaluate nearby reinsertion points for each cycle.
    3. Accept only score-improving moves; ties prefer more local relocations.

    :param graph: Directed road network graph.
    :param trail: Current ordered internal Euler trail.
    :param start_node: Starting node of the Euler trail.
    :param config: Euler reconstruction and scoring configuration.
    :return: Optimized trail, resulting order score, and relocation count.

    Example::
        In: _optimize_cycle_relocations(graph, trail, start_node, CFG)
        Out: (optimized_trail, 240.0, 2)
    """
    current_trail = list(trail)
    current_score_m = _calculate_trail_order_score_m(graph, current_trail, config)

    # Short trails cannot contain a relocatable closed subcycle.
    if len(current_trail) < 4:
        return current_trail, current_score_m, 0

    maximum_passes = max(1, int(config.euler_relocation_max_passes))
    maximum_targets = max(1, int(config.euler_relocation_max_targets))
    relocation_count = 0

    for _ in range(maximum_passes):
        best_trail, best_score_m = _find_best_cycle_relocation(
            graph, current_trail, start_node, current_score_m, maximum_targets, config
        )

        # Stop early when a pass finds no improving relocation.
        if best_trail is None:
            break

        current_trail = best_trail
        current_score_m = best_score_m
        relocation_count += 1

    return current_trail, current_score_m, relocation_count
