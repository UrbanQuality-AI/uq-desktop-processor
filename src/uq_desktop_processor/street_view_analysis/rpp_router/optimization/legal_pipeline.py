"""Legal-route MIP stages used when a fully one-way-feasible solution exists."""

import logging
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import networkx as nx

from ..config import CFG, RoutingConfig
from .candidates import try_add_candidate
from .feasibility import construct_legal_fallback_solution
from .model import build_rpp_model, log_solver_quality, solve_model
from .refinement import add_diverse_candidates, add_quality_refinement_candidate

logger = logging.getLogger(__name__)

type Node = Hashable
type RequiredSegment = Mapping[str, Any]
type Candidate = dict[str, Any]
type Solution = dict[str, Any]
type Feasibility = dict[str, Any]


def _get_best_candidate_score(route_candidates: Sequence[Candidate], default: float | None = None) -> float | None:
    """
    Return the lowest exact score among reconstructed route candidates.

    :param route_candidates: Evaluated route candidates.
    :param default: Value returned when ``route_candidates`` is empty.
    :return: Lowest candidate score, or ``default``.

    Example::
        In: _get_best_candidate_score(route_candidates, default=None)
        Out: 1234.5
    """
    return min((float(candidate["score"]) for candidate in route_candidates), default=default)


def _solve_legal_distance_with_fallback(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    legal_feasibility: Feasibility,
    config: RoutingConfig,
    route_candidates: list[Candidate],
    seen_candidates: set[Any],
) -> Solution | None:
    """
    Minimize legal route distance, falling back to a constructive legal solution.

    Timeout or failed reconstruction must not open the door to wrong-way travel.

    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param legal_feasibility: Precomputed legal-feasibility analysis result.
    :param config: Solver and candidate-generation configuration.
    :param route_candidates: Mutable list receiving evaluated legal candidates.
    :param seen_candidates: Mutable set of already-seen solution signatures.
    :return: Best available legal solver solution, or None when none can be built.

    Example::
        In: _solve_legal_distance_with_fallback(graph, required_segments, None, feasibility, CFG, [], set())
        Out: legal solver solution dict, or None
    """
    logger.info("   Searching for the shortest legal route...")
    legal_distance_model = build_rpp_model(
        graph,
        required_segments,
        preferred_start_node=preferred_start_node,
        allow_wrong_way=False,
        service_wrong_way=False,
        objective_mode="distance",
        time_limit_ms=config.time_limit_ms,
        config=config,
    )
    legal_solution = solve_model(legal_distance_model)
    log_solver_quality("legal-distance", legal_solution)

    if legal_solution is None:
        # Timeout must not open the door to wrong-way travel.
        logger.info("   No solution within the time limit; using a constructive legal fallback.")
        legal_solution = construct_legal_fallback_solution(
            graph, required_segments, legal_feasibility, preferred_start_node=preferred_start_node
        )
        try_add_candidate(
            route_candidates,
            seen_candidates,
            "legal-constructive-timeout-fallback",
            graph,
            required_segments,
            legal_solution,
            config,
        )
        return legal_solution

    legal_candidate = try_add_candidate(
        route_candidates,
        seen_candidates,
        "legal-distance",
        graph,
        required_segments,
        legal_solution,
        config,
    )

    if legal_candidate is None:
        logger.info("   Could not reconstruct the optimized solution; using a constructive legal fallback.")
        legal_solution = construct_legal_fallback_solution(
            graph, required_segments, legal_feasibility, preferred_start_node=preferred_start_node
        )
        try_add_candidate(
            route_candidates,
            seen_candidates,
            "legal-constructive-reconstruction-fallback",
            graph,
            required_segments,
            legal_solution,
            config,
        )

    return legal_solution


def collect_legal_candidates(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    legal_feasibility: Feasibility,
    config: RoutingConfig = CFG,
) -> list[Candidate]:
    """
    Build legal-only route candidates: distance, quality refinement, then diversity.

    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param legal_feasibility: Precomputed legal-feasibility analysis result.
    :param config: Solver and candidate-generation configuration.
    :return: Deduplicated list of reconstructed legal route candidates.

    Example::
        In: collect_legal_candidates(graph, required_segments, None, legal_feasibility)
        Out: [{"label": "legal-distance", "score": 1234.5, ...}, ...]
    """
    logger.info("   Legal route is possible; wrong-way travel stays disabled.")

    route_candidates: list[Candidate] = []
    seen_candidates: set[Any] = set()

    # Stage 1: minimize legal route distance (with constructive fallbacks).
    legal_solution = _solve_legal_distance_with_fallback(
        graph,
        required_segments,
        preferred_start_node,
        legal_feasibility,
        config,
        route_candidates,
        seen_candidates,
    )
    current_best_score_m = _get_best_candidate_score(route_candidates)

    # Stage 2: smoother legal solution under the current score-derived cap.
    if legal_solution is not None and config.candidate_refinements >= 1 and current_best_score_m is not None:
        add_quality_refinement_candidate(
            route_candidates,
            seen_candidates,
            "legal-quality",
            graph,
            required_segments,
            preferred_start_node,
            legal_solution,
            config,
            allow_wrong_way=False,
            max_distance_m=current_best_score_m,
        )
        current_best_score_m = _get_best_candidate_score(route_candidates, current_best_score_m)

    # Stage 3: diversify legal quality candidates with objective jitter.
    if legal_solution is not None and config.candidate_refinements >= 2 and current_best_score_m is not None:
        add_diverse_candidates(
            route_candidates,
            seen_candidates,
            "legal-diverse",
            graph,
            required_segments,
            preferred_start_node,
            legal_solution,
            config,
            allow_wrong_way=False,
            seed_offset=17,
            cap_distance_to_best_score=True,
        )

    return route_candidates
