"""Public interface for the modular Rural Postman Problem (RPP) routing package."""

from .config import CFG, RoutingConfig
from .export import export_gpx
from .graph import build_network_graphs
from .optimization.solver import solve_rpp
from .pipeline import plan_route_to_gpx
from .preprocessing import clean_and_node_geojson

__all__ = [
    "CFG",
    "RoutingConfig",
    "clean_and_node_geojson",
    "build_network_graphs",
    "solve_rpp",
    "export_gpx",
    "plan_route_to_gpx",
]
