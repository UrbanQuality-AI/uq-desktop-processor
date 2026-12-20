"""Configuration model for RPP routing, topology processing, scoring, and solver behavior."""

from dataclasses import dataclass


@dataclass
class RoutingConfig:
    """
    Store topology, routing, scoring, and optimization parameters for the RPP pipeline.

    Controls geometry preprocessing, endpoint snapping, maneuver penalties,
    wrong-way handling, solver limits, candidate generation, Euler reconstruction,
    and local route-improvement heuristics.

    Distance values use meters unless stated otherwise. Solver time limits use
    milliseconds.

    :ivar node_intersections: Split lines at intersections before graph construction.
    :ivar near_junction_tolerance_m: Distance used to detect near T-junctions.
    :ivar endpoint_snap_tolerance_m: Maximum snap distance within one topology group.
    :ivar cross_level_endpoint_snap_tolerance_m: Maximum snap distance across topology groups.
    :ivar uturn_angle_deg: Heading change treated as a U-turn.
    :ivar sharp_turn_angle_deg: Heading change treated as a sharp turn.
    :ivar uturn_equivalent_m: Distance penalty assigned to an avoidable U-turn.
    :ivar forced_uturn_equivalent_m: Distance penalty assigned to a forced dead-end U-turn.
    :ivar sharp_turn_equivalent_m: Distance penalty assigned to a sharp turn.
    :ivar angle_equivalent_m: Extra distance penalty per degree of heading change.
    :ivar wrong_way_distance_multiplier: Soft-cost multiplier for wrong-way meters.
    :ivar wrong_way_episode_equivalent_m: Distance penalty assigned to one wrong-way episode.
    :ivar time_limit_ms: Main SCIP time limit for distance / quality stages.
    :ivar refinement_time_limit_ms: SCIP time limit for quality and diversity refinements.
    :ivar mip_gap: Relative MIP optimality gap for the main solver stages.
    :ivar lexicographic_time_limit_ms: SCIP time limit for lexicographic wrong-way stages.
    :ivar lexicographic_mip_gap: Relative MIP gap for lexicographic wrong-way stages.
    :ivar wrong_way_lock_tolerance_m: Slack added when locking wrong-way distance.
    :ivar candidate_refinements: How many quality/diversity refinement stages to run after the base solution.
    :ivar diverse_candidate_runs: Number of jittered quality refinements.
    :ivar diversity_jitter_fraction: Relative jitter applied by diversified objectives.
    :ivar random_seed: Seed used by diversified MIP objectives.
    :ivar euler_restarts: Euler reconstruction restarts.
    :ivar euler_choice_jitter_m: Jitter used when ranking Euler edge choices.
    :ivar euler_relocation_max_passes: Maximum local cycle-relocation passes.
    :ivar euler_relocation_max_targets: Maximum relocation targets considered per pass.
    :ivar optimize_closed_route_cut: Rotate a closed circuit to a cheaper cut when True.
    :ivar max_uturn_detour_insertions: Maximum local U-turn detours inserted after reconstruction.
    :ivar max_detour_branch_candidates: Branching limit while searching a U-turn detour.
    :ivar detour_pareto_labels_per_state: Pareto labels kept per detour-search state.
    :ivar uturn_shortcut_scan_ahead_m: Forward scan distance for U-turn shortcuts.
    :ivar uturn_shortcut_max_targets: Maximum shortcut targets considered after a U-turn.
    :ivar max_uturn_shortcut_replacements: Maximum U-turn shortcut replacements applied.

    Example::
        In: RoutingConfig(time_limit_ms=60_000)
        Out: RoutingConfig with a shorter main solver limit
    """

    # Topology preprocessing and endpoint snapping
    node_intersections: bool = True
    near_junction_tolerance_m: float = 1.5
    endpoint_snap_tolerance_m: float = 2.5
    cross_level_endpoint_snap_tolerance_m: float = 0.35

    # Maneuver thresholds in degrees
    uturn_angle_deg: float = 170.0
    sharp_turn_angle_deg: float = 145.0

    # Equivalent-distance maneuver penalties
    uturn_equivalent_m: float = 300.0
    forced_uturn_equivalent_m: float = 75.0
    sharp_turn_equivalent_m: float = 25.0
    angle_equivalent_m: float = 0.0

    # Wrong-way scoring
    wrong_way_distance_multiplier: float = 20.0
    wrong_way_episode_equivalent_m: float = 500.0

    # Main solver limits
    time_limit_ms: int = 180_000
    refinement_time_limit_ms: int = 60_000
    mip_gap: float = 0.002

    # Lexicographic wrong-way optimization
    lexicographic_time_limit_ms: int = 180_000
    lexicographic_mip_gap: float = 0.0
    wrong_way_lock_tolerance_m: float = 0.05

    # Candidate generation and diversification
    candidate_refinements: int = 2
    diverse_candidate_runs: int = 3
    diversity_jitter_fraction: float = 0.08
    random_seed: int = 20261008

    # Euler reconstruction and local cycle relocation
    euler_restarts: int = 16
    euler_choice_jitter_m: float = 35.0
    euler_relocation_max_passes: int = 24
    euler_relocation_max_targets: int = 12
    optimize_closed_route_cut: bool = True

    # Post-reconstruction U-turn detours
    max_uturn_detour_insertions: int = 100
    max_detour_branch_candidates: int = 12
    detour_pareto_labels_per_state: int = 8

    # U-turn shortcut replacement and forward rejoin search
    uturn_shortcut_scan_ahead_m: float = 2500.0
    uturn_shortcut_max_targets: int = 24
    max_uturn_shortcut_replacements: int = 100


CFG = RoutingConfig()
