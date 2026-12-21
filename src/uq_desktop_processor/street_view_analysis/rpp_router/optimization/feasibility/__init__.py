"""Exact legal-route feasibility analysis and constructive fallback generation."""

from .analysis import analyze_legal_route_feasibility
from .fallback import construct_legal_fallback_solution

__all__ = [
    "analyze_legal_route_feasibility",
    "construct_legal_fallback_solution",
]
