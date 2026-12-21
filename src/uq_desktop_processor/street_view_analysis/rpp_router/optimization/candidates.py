"""Route candidate evaluation, deduplication, reconstruction, and exact comparison."""

import logging
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import networkx as nx

from ..config import CFG, RoutingConfig
from ..route.detours import reduce_avoidable_uturns_with_detours
from ..route.euler import build_turn_aware_euler_path
from ..route.shortcuts import replace_avoidable_uturns_with_rejoin_shortcuts
from ..route.structure import select_best_closed_route_cut
from ..scoring import _calculate_route_score, _calculate_route_statistics

logger = logging.getLogger(__name__)

type Node = Hashable
type EdgeData = dict[str, Any]
type RouteEdge = tuple[Node, Node, EdgeData]
type RequiredSegment = Mapping[str, Any]
type Solution = dict[str, Any]
type Candidate = dict[str, Any]
type SolutionSignature = tuple[Node, Node, tuple[tuple[str, int], ...]]


def _get_solution_signature(solution: Mapping[str, Any] | None) -> SolutionSignature | None:
    """
    Build a stable signature used to detect duplicate solver solutions.

    The signature contains selected route endpoints and the complete multiset of
    directed edge traversal counts.

    :param solution: Solver-compatible solution dictionary.
    :return: Hashable solution signature, or None when no solution is provided.
    """
    if solution is None:
        return None

    return (
        solution["start_node"],
        solution["end_node"],
        tuple(sorted((str(edge), int(traversal_count)) for edge, traversal_count in solution["x_sol"].items())),
    )


def _evaluate_solution(
    label: str,
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    solution: Solution,
    config: RoutingConfig = CFG,
) -> Candidate:
    """
    Reconstruct and evaluate multiple Euler orderings for one solver solution.

    Each restart reconstructs the same edge multiset with a potentially different
    order. The route is then improved using closed-route cut selection, rejoin
    shortcuts, and local anti-U-turn detours before exact scoring.

    Wrong-way distance and episode count are compared lexicographically before
    ordinary route quality.

    :param label: Human-readable candidate label.
    :param graph: Directed road network graph.
    :param required_segments: Required segments that must remain covered.
    :param solution: Solver solution containing edge traversal multiplicities.
    :param config: Reconstruction and route-scoring configuration.
    :return: Best reconstructed candidate dictionary.
    :raises RuntimeError: If every Euler reconstruction attempt fails.
    """
    restart_count = max(1, int(config.euler_restarts))
    best_candidate: tuple[tuple[float, ...], Candidate] | None = None

    for restart_index in range(restart_count):
        # Later restarts jitter Euler edge choices for alternative orderings.
        restart_seed = config.random_seed + 1009 * restart_index + 17 * len(solution["x_sol"])

        try:
            route_circuit = build_turn_aware_euler_path(
                graph,
                solution["x_sol"],
                solution["start_node"],
                required_segments,
                end_node=solution["end_node"],
                config=config,
                random_seed=restart_seed,
                randomize=restart_index > 0,
                verbose=False,
            )

            # Guard against Euler bugs that change the physical edge multiset.
            reconstructed_distance_m = sum(float(edge_data.get("length_m", 0.0)) for _, _, edge_data in route_circuit)
            if abs(reconstructed_distance_m - solution["total_distance"]) > 1.0:
                raise RuntimeError(
                    "Route reconstruction mismatch "
                    f"({reconstructed_distance_m:.0f} m vs "
                    f"{solution['total_distance']:.0f} m)."
                )

            # Opening a closed circuit at the best boundary can remove a costly maneuver.
            route_circuit, cut_rotation = select_best_closed_route_cut(
                graph,
                route_circuit,
                preferred_start_node=solution.get("preferred_start_node"),
                config=config,
            )

            # Local improvements: rejoin shortcuts, then anti-U-turn detours.
            (
                shortcut_route,
                shortcut_added_distance_m,
                shortcut_removed_distance_m,
                shortcut_count,
                shortcut_score_improvement_m,
                shortcut_optional_edge_count,
            ) = replace_avoidable_uturns_with_rejoin_shortcuts(
                graph, route_circuit, required_segments, config=config, allow_wrong_way_shortcuts=False
            )

            (improved_route, detour_added_distance_m, detour_count, detour_score_improvement_m) = (
                reduce_avoidable_uturns_with_detours(
                    graph, shortcut_route, config=config, allow_wrong_way_detours=False
                )
            )

            route_statistics = _calculate_route_statistics(improved_route, required_segments, graph, config)

            if route_statistics["served"] != route_statistics["required"]:
                raise RuntimeError(
                    "Route does not cover all required segments "
                    f"({route_statistics['served']}/"
                    f"{route_statistics['required']})."
                )

            total_distance_m = sum(float(edge_data.get("length_m", 0.0)) for _, _, edge_data in improved_route)
            route_score_m = _calculate_route_score(improved_route, route_statistics, config)

            candidate: Candidate = {
                "label": label,
                "solution": solution,
                "circuit": improved_route,
                "distance": total_distance_m,
                "score": route_score_m,
                "stats": route_statistics,
                "shortcut_added_m": shortcut_added_distance_m,
                "shortcut_removed_m": shortcut_removed_distance_m,
                "shortcut_count": shortcut_count,
                "shortcut_score_gain_m": shortcut_score_improvement_m,
                "shortcut_optional_edges": shortcut_optional_edge_count,
                "detour_added_m": detour_added_distance_m,
                "detour_count": detour_count,
                "detour_score_gain_m": detour_score_improvement_m,
                "euler_restart": restart_index,
                "cut_rotation": cut_rotation,
                "route_start_node": (improved_route[0][0] if improved_route else solution["start_node"]),
                "route_end_node": (improved_route[-1][1] if improved_route else solution["end_node"]),
            }

            # Wrong-way usage is lexicographically more important than route quality.
            candidate_key = (
                float(route_statistics["wrong_dist"]),
                float(route_statistics["wrong_episodes"]),
                float(candidate["score"]),
                float(route_statistics["uturns"]),
                float(route_statistics["other_uturns"]),
                float(candidate["distance"]),
            )

            if best_candidate is None or candidate_key < best_candidate[0]:
                best_candidate = candidate_key, candidate

        except (RuntimeError, ValueError, KeyError, TypeError):
            # One failed Euler ordering must not prevent evaluation of other restarts.
            continue

    if best_candidate is None:
        raise RuntimeError(f"Failed to reconstruct any of {restart_count} route variants.")

    return best_candidate[1]


def try_add_candidate(
    candidates: list[Candidate],
    seen_signatures: set[SolutionSignature],
    label: str,
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    solution: Solution | None,
    config: RoutingConfig = CFG,
) -> Candidate | None:
    """
    Evaluate and append a solver solution when valid and not duplicated.

    :param candidates: Mutable list receiving evaluated route candidates.
    :param seen_signatures: Solver-solution signatures already processed.
    :param label: Human-readable candidate label.
    :param graph: Directed road network graph.
    :param required_segments: Required route segments.
    :param solution: Solver-compatible solution dictionary.
    :param config: Reconstruction and scoring configuration.
    :return: Evaluated candidate, or None when skipped or rejected.

    Example::
        In: try_add_candidate(candidates, seen, "legal-distance", graph, required_segments, solution)
        Out: candidate dict, or None when the solution is missing or duplicated
    """
    if solution is None:
        return None

    # Skip duplicate edge multisets already reconstructed from another stage.
    solution_signature = _get_solution_signature(solution)
    if solution_signature is None or solution_signature in seen_signatures:
        return None

    seen_signatures.add(solution_signature)

    try:
        candidate = _evaluate_solution(label, graph, required_segments, solution, config)
        candidates.append(candidate)
        return candidate

    except (RuntimeError, ValueError, KeyError, TypeError) as exception:
        # Keep searching other stages even when one reconstruction fails.
        logger.warning("   Skipped route variant: %s", exception)
        return None
