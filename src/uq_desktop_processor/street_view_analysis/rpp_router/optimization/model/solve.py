"""Solve prepared RPP MIP models and extract routing solutions."""

from collections.abc import Mapping
from typing import Any

from ortools.linear_solver import pywraplp

from .types import ModelData, Solution


def solve_model(model: ModelData | None) -> Solution | None:
    """
    Solve a prepared RPP MIP model and extract its routing solution.

    :param model: Model dictionary returned by ``build_rpp_model``.
    :return: Solution dictionary, or None when the model is infeasible or unsolved.

    Example::
        In: solve_model(build_rpp_model(graph, required_segments))
        Out: {"x_sol": {...}, "start_node": u, "end_node": v, "total_distance": ...}
    """
    if model is None:
        return None

    solver = model["solver"]
    solver_status = solver.Solve()
    model["_last_status"] = solver_status

    if solver_status not in {pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE}:
        return None

    # Keep only edges with positive integer traversal counts.
    edge_traversal_counts = {
        edge: traversal_count
        for edge, variable in model["x"].items()
        if (traversal_count := int(round(variable.solution_value()))) > 0
    }

    # Endpoints are the binary selectors with the largest solution value.
    start_node = max(model["s"], key=lambda node: model["s"][node].solution_value())
    end_node = max(model["t"], key=lambda node: model["t"][node].solution_value())

    # Physical / soft / wrong-way meters are reconstructed from traversal counts.
    total_distance_m = sum(model["distance_coeff"][edge] * count for edge, count in edge_traversal_counts.items())
    soft_edge_score_m = sum(model["soft_coeff"][edge] * count for edge, count in edge_traversal_counts.items())
    wrong_way_distance_m = sum(
        model["distance_coeff"][edge] * count
        for edge, count in edge_traversal_counts.items()
        if model["data"][edge].get("wrong_way", False)
    )

    wrong_way_episode_count_proxy: int | None = None

    # Episode proxy: start on wrong-way, or legal -> wrong-way transitions.
    if model.get("first_edge"):
        episode_count = sum(
            variable.solution_value()
            for edge, variable in model["first_edge"].items()
            if model["data"][edge].get("wrong_way", False)
        )
        episode_count += sum(
            variable.solution_value()
            for (previous_edge, next_edge), variable in model.get("transition_vars", {}).items()
            if not model["data"][previous_edge].get("wrong_way", False)
            and model["data"][next_edge].get("wrong_way", False)
        )
        wrong_way_episode_count_proxy = int(round(episode_count))

    best_bound: float | None = None
    relative_gap: float | None = None
    objective_value: float | None = None

    try:
        best_bound = float(solver.Objective().BestBound())
        objective_value = float(solver.Objective().Value())
        relative_gap = max(0.0, abs(objective_value - best_bound) / max(1.0, abs(objective_value)))
    except (AttributeError, TypeError, ValueError, RuntimeError):
        # Some solver backends or statuses do not expose bound information.
        pass

    # Keys are a shared contract with reconstruction and candidate evaluation.
    return {
        "status": solver_status,
        "optimal": solver_status == pywraplp.Solver.OPTIMAL,
        "best_bound": best_bound,
        "relative_gap": relative_gap,
        "objective_value": objective_value,
        "x_sol": edge_traversal_counts,
        "start_node": start_node,
        "end_node": end_node,
        "total_distance": total_distance_m,
        "soft_edge_score": soft_edge_score_m,
        "wrong_distance": wrong_way_distance_m,
        "wrong_episodes_proxy": wrong_way_episode_count_proxy,
        "preferred_start_node": model.get("preferred_start_node"),
    }


def apply_solution_hint(model: ModelData | None, solution: Solution | None) -> None:
    """
    Apply a previous routing solution as a warm-start hint to the solver.

    Traversal counts and selected endpoints are copied when the active OR-Tools
    backend supports ``SetHint``.

    :param model: Model dictionary returned by ``build_rpp_model``.
    :param solution: Previously solved routing solution.
    :return: None.

    Example::
        In: apply_solution_hint(quality_model, distance_solution)
        Out: None
    """
    if model is None or solution is None:
        return

    solver = model["solver"]
    if not hasattr(solver, "SetHint"):
        return

    # Copy traversal counts and selected endpoints into the warm-start hint.
    hint_variables = []
    hint_values: list[float] = []

    for edge, variable in model["x"].items():
        hint_variables.append(variable)
        hint_values.append(float(solution["x_sol"].get(edge, 0)))

    for node, variable in model["s"].items():
        hint_variables.append(variable)
        hint_values.append(float(node == solution["start_node"]))

    for node, variable in model["t"].items():
        hint_variables.append(variable)
        hint_values.append(float(node == solution["end_node"]))

    try:
        solver.SetHint(hint_variables, hint_values)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        # Warm-start hints are optional and backend-dependent.
        pass


def log_solver_quality(label: str, solution: Mapping[str, Any] | None) -> None:
    """
    Reserved for optional solver diagnostics.

    Production runs stay quiet here; stage progress is reported by the solver
    orchestration layer instead of MIP gap details.

    :param label: Human-readable optimization-stage label.
    :param solution: Solution dictionary returned by ``solve_model``.
    :return: None.

    Example::
        In: log_solver_quality("legal-distance", solution)
        Out: None
    """
    _ = label, solution
