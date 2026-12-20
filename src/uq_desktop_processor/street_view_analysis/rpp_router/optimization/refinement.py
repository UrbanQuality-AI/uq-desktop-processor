"""Shared quality-refinement and diversity stages for route candidate generation."""

import logging
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import networkx as nx

from ..config import RoutingConfig
from .candidates import try_add_candidate
from .model import apply_solution_hint, build_rpp_model, log_solver_quality, solve_model

logger = logging.getLogger(__name__)

type Node = Hashable
type RequiredSegment = Mapping[str, Any]
type Candidate = dict[str, Any]
type Solution = dict[str, Any]


def add_quality_refinement_candidate(
    route_candidates: list[Candidate],
    seen_candidates: set[Any],
    label: str,
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    base_solution: Solution,
    config: RoutingConfig,
    *,
    allow_wrong_way: bool,
    max_distance_m: float | None = None,
    max_wrong_way_m: float | None = None,
    max_wrong_way_episodes: float | None = None,
) -> None:
    """
    Solve a quality-proxy model under optional caps and add the reconstructed candidate.

    :param route_candidates: Mutable list of evaluated route candidates.
    :param seen_candidates: Mutable set of already-seen solution signatures.
    :param label: Human-readable candidate label.
    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param base_solution: Warm-start solution for the quality model.
    :param config: Solver and candidate-generation configuration.
    :param allow_wrong_way: Whether wrong-way edges may be used.
    :param max_distance_m: Optional hard distance cap for legal refinement.
    :param max_wrong_way_m: Optional wrong-way distance lock.
    :param max_wrong_way_episodes: Optional wrong-way episode lock.
    :return: None.

    Example::
        In: add_quality_refinement_candidate(candidates, seen, "quality", graph, required, None, solution, CFG, allow_wrong_way=False)
        Out: None (candidate appended when reconstruction succeeds)
    """
    logger.info("   Improving maneuver quality...")

    quality_model = build_rpp_model(
        graph,
        required_segments,
        preferred_start_node=preferred_start_node,
        allow_wrong_way=allow_wrong_way,
        service_wrong_way=allow_wrong_way,
        objective_mode="quality_proxy",
        max_distance_m=max_distance_m,
        max_wrong_way_m=max_wrong_way_m,
        max_wrong_way_episodes=(None if max_wrong_way_episodes is None else int(max_wrong_way_episodes)),
        time_limit_ms=config.refinement_time_limit_ms,
        config=config,
    )
    apply_solution_hint(quality_model, base_solution)

    quality_solution = solve_model(quality_model)
    log_solver_quality(label, quality_solution)

    try_add_candidate(
        route_candidates,
        seen_candidates,
        label,
        graph,
        required_segments,
        quality_solution,
        config,
    )


def add_diverse_candidates(
    route_candidates: list[Candidate],
    seen_candidates: set[Any],
    label_prefix: str,
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None,
    base_solution: Solution,
    config: RoutingConfig,
    *,
    allow_wrong_way: bool,
    seed_offset: int,
    cap_distance_to_best_score: bool = False,
    max_wrong_way_m: float | None = None,
    max_wrong_way_episodes: float | None = None,
) -> None:
    """
    Generate diversified quality candidates under the same feasibility locks.

    :param route_candidates: Mutable list of evaluated route candidates.
    :param seen_candidates: Mutable set of already-seen solution signatures.
    :param label_prefix: Prefix used for per-run candidate labels.
    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional preferred route start node.
    :param base_solution: Warm-start solution for diversified models.
    :param config: Solver and candidate-generation configuration.
    :param allow_wrong_way: Whether wrong-way edges may be used.
    :param seed_offset: Base random-seed offset distinguishing legal vs wrong-way runs.
    :param cap_distance_to_best_score: When True, each run is capped by the current best score.
    :param max_wrong_way_m: Optional wrong-way distance lock.
    :param max_wrong_way_episodes: Optional wrong-way episode lock.
    :return: None.

    Example::
        In: add_diverse_candidates(candidates, seen, "diverse", graph, required, None, solution, CFG, allow_wrong_way=False, seed_offset=0)
        Out: None (diversified candidates appended when reconstruction succeeds)
    """
    diverse_run_count = max(1, int(config.diverse_candidate_runs))
    logger.info("   Generating alternative candidates...")

    for run_index in range(diverse_run_count):
        candidate_label = f"{label_prefix}-{run_index + 1}"
        distance_cap_m = None
        if cap_distance_to_best_score and route_candidates:
            # Keep diversified legal runs inside the current best exact score.
            distance_cap_m = min(float(candidate["score"]) for candidate in route_candidates)

        diverse_model = build_rpp_model(
            graph,
            required_segments,
            preferred_start_node=preferred_start_node,
            allow_wrong_way=allow_wrong_way,
            service_wrong_way=allow_wrong_way,
            objective_mode="diverse_quality",
            max_distance_m=distance_cap_m,
            max_wrong_way_m=max_wrong_way_m,
            max_wrong_way_episodes=(None if max_wrong_way_episodes is None else int(max_wrong_way_episodes)),
            time_limit_ms=config.refinement_time_limit_ms,
            config=config,
            random_seed=config.random_seed + seed_offset + 101 * run_index,
        )
        apply_solution_hint(diverse_model, base_solution)

        diverse_solution = solve_model(diverse_model)
        log_solver_quality(candidate_label, diverse_solution)

        try_add_candidate(
            route_candidates,
            seen_candidates,
            candidate_label,
            graph,
            required_segments,
            diverse_solution,
            config,
        )
