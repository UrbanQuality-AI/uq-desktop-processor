"""Lexicographic wrong-way MIP stages used when no fully legal route exists."""

import logging
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import networkx as nx

from ..config import CFG, RoutingConfig
from .candidates import try_add_candidate
from .model import apply_solution_hint, build_rpp_model, log_solver_quality, solve_model
from .refinement import add_diverse_candidates, add_quality_refinement_candidate

logger = logging.getLogger(__name__)

type Node = Hashable
type RequiredSegment = Mapping[str, Any]
type Candidate = dict[str, Any]
type Solution = dict[str, Any]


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


def _minimize_wrong_way_distance(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    config: RoutingConfig,
) -> Solution | None:
    """
    Lex stage 1: minimize absolute wrong-way distance.

    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param config: Solver and candidate-generation configuration.
    :return: Wrong-way-minimizing solver solution, or None when none exists.

    Example::
        In: _minimize_wrong_way_distance(graph, required_segments, None, CFG)
        Out: solution dict with ``wrong_distance``, or None
    """
    logger.info("   Minimizing wrong-way distance...")
    wrong_way_distance_model = build_rpp_model(
        graph,
        required_segments,
        preferred_start_node=preferred_start_node,
        allow_wrong_way=True,
        service_wrong_way=True,
        objective_mode="wrong_way_distance",
        time_limit_ms=config.lexicographic_time_limit_ms,
        mip_gap=config.lexicographic_mip_gap,
        config=config,
    )
    minimum_wrong_way_solution = solve_model(wrong_way_distance_model)
    log_solver_quality("wrong-way-distance-min", minimum_wrong_way_solution)
    return minimum_wrong_way_solution


def _minimize_wrong_way_episodes(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    minimum_wrong_way_solution: Solution,
    wrong_way_distance_cap_m: float,
    config: RoutingConfig,
) -> tuple[Solution, float | None]:
    """
    Lex stage 2: lock wrong-way distance and minimize episode count.

    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param minimum_wrong_way_solution: Stage-1 solution used as a warm start.
    :param wrong_way_distance_cap_m: Hard wrong-way distance lock in meters.
    :param config: Solver and candidate-generation configuration.
    :return: Episode-minimizing solution and optional episode cap.

    Example::
        In: _minimize_wrong_way_episodes(graph, required_segments, None, solution, 40.0, CFG)
        Out: (solution, 2.0)
    """
    logger.info("   Minimizing wrong-way episodes...")
    wrong_way_episode_model = build_rpp_model(
        graph,
        required_segments,
        preferred_start_node=preferred_start_node,
        allow_wrong_way=True,
        service_wrong_way=True,
        objective_mode="wrong_way_episodes",
        max_wrong_way_m=wrong_way_distance_cap_m,
        time_limit_ms=config.lexicographic_time_limit_ms,
        mip_gap=config.lexicographic_mip_gap,
        config=config,
    )
    apply_solution_hint(wrong_way_episode_model, minimum_wrong_way_solution)

    minimum_episode_solution = solve_model(wrong_way_episode_model)
    log_solver_quality("wrong-way-episodes-min", minimum_episode_solution)

    if minimum_episode_solution is None:
        return minimum_wrong_way_solution, None

    return minimum_episode_solution, minimum_episode_solution.get("wrong_episodes_proxy")


def _shorten_with_wrong_way_locks(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    warm_start_solution: Solution,
    wrong_way_distance_cap_m: float,
    wrong_way_episode_cap: float | None,
    config: RoutingConfig,
) -> Solution:
    """
    Lex stage 3: lock wrong-way usage and minimize ordinary route distance.

    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param warm_start_solution: Best wrong-way solution found so far.
    :param wrong_way_distance_cap_m: Hard wrong-way distance lock in meters.
    :param wrong_way_episode_cap: Optional wrong-way episode lock.
    :param config: Solver and candidate-generation configuration.
    :return: Distance-minimizing solution, or ``warm_start_solution`` on failure.

    Example::
        In: _shorten_with_wrong_way_locks(graph, required_segments, None, solution, 40.0, 2.0, CFG)
        Out: solution dict
    """
    logger.info("   Shortening the route with wrong-way limits locked...")
    fallback_distance_model = build_rpp_model(
        graph,
        required_segments,
        preferred_start_node=preferred_start_node,
        allow_wrong_way=True,
        service_wrong_way=True,
        objective_mode="distance",
        max_wrong_way_m=wrong_way_distance_cap_m,
        max_wrong_way_episodes=(None if wrong_way_episode_cap is None else int(wrong_way_episode_cap)),
        time_limit_ms=config.time_limit_ms,
        config=config,
    )
    apply_solution_hint(fallback_distance_model, warm_start_solution)

    fallback_solution = solve_model(fallback_distance_model)
    log_solver_quality("fallback-distance", fallback_solution)

    if fallback_solution is None:
        return warm_start_solution
    return fallback_solution


def collect_wrong_way_candidates(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    legal_infeasibility_reason: str,
    config: RoutingConfig = CFG,
) -> list[Candidate] | None:
    """
    Build wrong-way route candidates via lexicographic MIP stages plus refinements.

    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param legal_infeasibility_reason: Human-readable reason legal routing failed.
    :param config: Solver and candidate-generation configuration.
    :return: Candidate list, or None when no wrong-way solution exists at all.

    Example::
        In: collect_wrong_way_candidates(graph, required_segments, None, "disconnected legal graph")
        Out: [{"label": "wrong-way-distance-min", ...}, ...] or None
    """
    # Wrong-way edges become available only after legal infeasibility is proven.
    logger.info("   No fully legal route exists (%s).", legal_infeasibility_reason)

    route_candidates: list[Candidate] = []
    seen_candidates: set[Any] = set()

    minimum_wrong_way_solution = _minimize_wrong_way_distance(graph, required_segments, preferred_start_node, config)
    if minimum_wrong_way_solution is None:
        logger.error("   No route found even with wrong-way travel enabled.")
        return None

    wrong_way_distance_cap_m = float(minimum_wrong_way_solution.get("wrong_distance", 0.0)) + max(
        0.0, config.wrong_way_lock_tolerance_m
    )
    logger.info(
        "   Minimum wrong-way distance: %.0f m.",
        minimum_wrong_way_solution["wrong_distance"],
    )

    minimum_episode_solution, wrong_way_episode_cap = _minimize_wrong_way_episodes(
        graph,
        required_segments,
        preferred_start_node,
        minimum_wrong_way_solution,
        wrong_way_distance_cap_m,
        config,
    )

    fallback_solution = _shorten_with_wrong_way_locks(
        graph,
        required_segments,
        preferred_start_node,
        minimum_episode_solution,
        wrong_way_distance_cap_m,
        wrong_way_episode_cap,
        config,
    )

    try_add_candidate(
        route_candidates,
        seen_candidates,
        "lexicographic-wrong-way-distance",
        graph,
        required_segments,
        fallback_solution,
        config,
    )
    current_best_score_m = _get_best_candidate_score(route_candidates)

    # Refine quality while preserving hard wrong-way limits.
    if fallback_solution is not None and config.candidate_refinements >= 1 and current_best_score_m is not None:
        add_quality_refinement_candidate(
            route_candidates,
            seen_candidates,
            "lexicographic-wrong-way-quality",
            graph,
            required_segments,
            preferred_start_node,
            fallback_solution,
            config,
            allow_wrong_way=True,
            max_wrong_way_m=wrong_way_distance_cap_m,
            max_wrong_way_episodes=(None if wrong_way_episode_cap is None else int(wrong_way_episode_cap)),
        )

    # Diversify while retaining the same hard wrong-way limits.
    if fallback_solution is not None and config.candidate_refinements >= 2 and current_best_score_m is not None:
        add_diverse_candidates(
            route_candidates,
            seen_candidates,
            "lexicographic-wrong-way-diverse",
            graph,
            required_segments,
            preferred_start_node,
            fallback_solution,
            config,
            allow_wrong_way=True,
            seed_offset=31,
            max_wrong_way_m=wrong_way_distance_cap_m,
            max_wrong_way_episodes=(None if wrong_way_episode_cap is None else int(wrong_way_episode_cap)),
        )

    return route_candidates
