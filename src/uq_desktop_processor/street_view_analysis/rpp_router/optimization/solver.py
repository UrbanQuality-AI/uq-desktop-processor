"""Optimization-stage orchestration and final route selection for the RPP solver."""

import logging
import time
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import networkx as nx

from ..config import CFG, RoutingConfig
from ..route.structure import check_required_connectivity
from .feasibility import analyze_legal_route_feasibility
from .legal_pipeline import collect_legal_candidates
from .wrong_way_pipeline import collect_wrong_way_candidates

logger = logging.getLogger(__name__)

type Node = Hashable
type EdgeData = dict[str, Any]
type RouteEdge = tuple[Node, Node, EdgeData]
type RequiredSegment = Mapping[str, Any]
type Candidate = dict[str, Any]
type SolverResult = tuple[list[RouteEdge] | None, float, float, float]


def _log_selected_candidate_summary(best_candidate: Candidate, required_distance_m: float, start_time: float) -> None:
    """
    Log the final user-facing summary for the selected route candidate.

    :param best_candidate: Selected reconstructed route candidate.
    :param required_distance_m: Total required-segment distance in meters.
    :param start_time: Solver start timestamp from ``time.time()``.
    :return: None.
    """
    stats = best_candidate["stats"]
    total_distance_m = float(best_candidate["distance"])
    added_distance_m = max(0.0, total_distance_m - required_distance_m)
    wrong_way_m = float(stats["wrong_dist"])
    wrong_way_episodes = int(stats["wrong_episodes"])

    # Format wrong-way usage for the final English summary line.
    if wrong_way_m <= 1e-6:
        wrong_way_text = "none"
    else:
        episode_label = "episode" if wrong_way_episodes == 1 else "episodes"
        wrong_way_text = f"{wrong_way_m / 1000:.3f} km ({wrong_way_episodes} {episode_label})"

    logger.info("Route summary")
    logger.info("  Distance:            %.2f km", total_distance_m / 1000)
    logger.info(
        "  Required segments:   %.2f km (%s/%s)",
        required_distance_m / 1000,
        stats["served"],
        stats["required"],
    )
    logger.info("  Transit:             %.2f km", added_distance_m / 1000)
    logger.info("  Wrong-way:           %s", wrong_way_text)
    logger.info(
        "  U-turns:             %s avoidable, %s forced",
        stats["other_uturns"],
        stats["forced_dead_end_uturns"],
    )
    logger.info("  Sharp turns:         %s", stats["sharp_turns"])
    logger.info("  Compute time:        %.1f s", time.time() - start_time)


def _select_best_candidate(route_candidates: Sequence[Candidate]) -> Candidate:
    """
    Pick the lexicographically best reconstructed candidate.

    Wrong-way usage ranks above ordinary quality, U-turns, and distance.

    :param route_candidates: Reconstructed candidates with score and stats fields.
    :return: Candidate with the lowest lexicographic ranking key.

    Example::
        In: _select_best_candidate(route_candidates)
        Out: candidate with the least wrong-way usage, then lowest score
    """
    return min(
        route_candidates,
        key=lambda candidate: (
            candidate["stats"]["wrong_dist"],
            candidate["stats"]["wrong_episodes"],
            candidate["score"],
            candidate["stats"]["uturns"],
            candidate["stats"]["other_uturns"],
            candidate["distance"],
        ),
    )


def solve_rpp(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None = None,
    config: RoutingConfig = CFG,
) -> SolverResult:
    """
    Solve the RPP using legal-first optimization and lexicographic wrong-way fallback.

    Legal feasibility is determined before MIP optimization. If a fully legal
    route exists, wrong-way travel remains disabled. Otherwise, wrong-way
    distance and episode count are minimized lexicographically before ordinary
    distance and route quality.

    Multiple solutions may be reconstructed and evaluated using the exact route
    score. Final selection prioritizes wrong-way distance, wrong-way episodes,
    complete route score, U-turns, and physical distance.

    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param config: Solver, scoring, and candidate-generation configuration.
    :return: Selected route, total distance, required distance, and transit distance.

    Example::
        In: solve_rpp(graph, required_segments)
        Out: (route_circuit, total_distance_m, required_distance_m, added_distance_m)
    """
    logger.info("3. Computing route...")
    start_time = time.time()

    if not required_segments:
        return None, 0.0, 0.0, 0.0

    required_distance_m = sum(float(segment["length_m"]) for segment in required_segments)

    # Fail fast on geometrically disconnected required segments.
    if not check_required_connectivity(graph, required_segments):
        return None, 0.0, required_distance_m, 0.0

    # Establish legal feasibility independently of MIP timeout behavior.
    logger.info("   Checking one-way feasibility...")
    legal_feasibility = analyze_legal_route_feasibility(
        graph, required_segments, preferred_start_node=preferred_start_node
    )

    if legal_feasibility.get("feasible", False):
        route_candidates = collect_legal_candidates(
            graph,
            required_segments,
            preferred_start_node,
            legal_feasibility,
            config,
        )
    else:
        wrong_way_candidates = collect_wrong_way_candidates(
            graph,
            required_segments,
            preferred_start_node,
            legal_feasibility.get("reason", "no legal path"),
            config,
        )
        if wrong_way_candidates is None:
            return None, 0.0, required_distance_m, 0.0
        route_candidates = wrong_way_candidates

    if not route_candidates:
        logger.error("   No valid route candidate was found.")
        return None, 0.0, required_distance_m, 0.0

    best_candidate = _select_best_candidate(route_candidates)
    route_circuit = best_candidate["circuit"]
    total_distance_m = float(best_candidate["distance"])
    added_distance_m = max(0.0, total_distance_m - required_distance_m)

    _log_selected_candidate_summary(best_candidate, required_distance_m, start_time)

    return route_circuit, total_distance_m, required_distance_m, added_distance_m
