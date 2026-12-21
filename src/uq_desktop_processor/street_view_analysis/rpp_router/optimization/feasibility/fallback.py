"""Constructive legal-route fallback used when the MIP solver fails."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import networkx as nx
from ortools.linear_solver import pywraplp

from ...scoring import _get_required_base_ids
from .types import (
    ComponentPair,
    DirectedEdge,
    EdgeKey,
    GraphEdge,
    LegalAnalysis,
    Node,
    RequiredSegment,
    Solution,
    _get_legal_required_orientation,
)


class _LegalFallbackRoute:
    """Mutable legal route being assembled by the constructive fallback."""

    def __init__(self, legal_graph: nx.MultiDiGraph, required_base_ids: set[Any]) -> None:
        """
        Initialize an empty constructive route accumulator.

        :param legal_graph: Legal-only directed road network.
        :param required_base_ids: Required segment base IDs that must be served.
        :return: None.

        Example::
            In: _LegalFallbackRoute(legal_graph, required_base_ids)
            Out: empty constructive route accumulator
        """
        self.legal_graph = legal_graph
        self.required_base_ids = required_base_ids
        # Ordered directed edges already chosen for the constructive route.
        self.route_edge_keys: list[DirectedEdge] = []
        # Required base IDs covered by edges already appended.
        self.served_base_ids: set[Any] = set()

    def append_edge(self, edge_start_node: Node, edge_end_node: Node, edge_key: EdgeKey) -> None:
        """
        Append one legal edge and update required-segment coverage.

        :param edge_start_node: Edge start node.
        :param edge_end_node: Edge end node.
        :param edge_key: NetworkX MultiDiGraph edge key.
        :return: None.

        Example::
            In: route.append_edge(start, end, 0)
            Out: None (edge appended and coverage updated)
        """
        edge_data = self.legal_graph[edge_start_node][edge_end_node][edge_key]
        self.route_edge_keys.append((edge_start_node, edge_end_node, edge_key))

        # Mark required coverage when this edge serves a required base ID.
        base_id = edge_data.get("base_id")
        if base_id in self.required_base_ids:
            self.served_base_ids.add(base_id)

    def shortest_parallel_edge_key(self, edge_start_node: Node, edge_end_node: Node) -> EdgeKey:
        """
        Return the shortest parallel legal edge between two nodes.

        :param edge_start_node: Edge start node.
        :param edge_end_node: Edge end node.
        :return: MultiDiGraph key of the shortest parallel edge.

        Example::
            In: route.shortest_parallel_edge_key(start, end)
            Out: 0
        """
        return min(
            self.legal_graph[edge_start_node][edge_end_node],
            key=lambda parallel_key: float(
                self.legal_graph[edge_start_node][edge_end_node][parallel_key].get("length_m", 0.0)
            ),
        )

    def append_shortest_path(self, source_node: Node, target_node: Node) -> None:
        """
        Append the shortest legal path between two nodes.

        :param source_node: Path start node.
        :param target_node: Path end node.
        :return: None.

        Example::
            In: route.append_shortest_path(source, target)
            Out: None (shortest legal path appended)
        """
        if source_node == target_node:
            return

        path_nodes = nx.shortest_path(self.legal_graph, source=source_node, target=target_node, weight="length_m")

        for path_start_node, path_end_node in zip(path_nodes, path_nodes[1:], strict=False):
            self.append_edge(
                path_start_node,
                path_end_node,
                self.shortest_parallel_edge_key(path_start_node, path_end_node),
            )


def _get_legal_service_options(segment: RequiredSegment) -> list[DirectedEdge]:
    """
    Return all legal service orientations for a required segment.

    :param segment: Required-segment metadata.
    :return: One or two admissible directed service edges.
    :raises RuntimeError: If a one-way segment has no legal orientation.
    """
    if segment["is_twoway"]:
        return [
            (segment["u"], segment["v"], segment["key_fwd"]),
            (segment["v"], segment["u"], segment["key_rev"]),
        ]

    oriented_edge = _get_legal_required_orientation(segment)
    if oriented_edge is None:
        raise RuntimeError("One-way required segment has no legal orientation.")
    return [oriented_edge]


def _choose_first_useful_node(
    source_component: int,
    following_component: int | None,
    *,
    route: _LegalFallbackRoute,
    strongly_connected_components: Sequence[set[Node]],
    internal_required_segments: Mapping[int, Sequence[RequiredSegment]],
    required_cross_component_segments: Mapping[ComponentPair, RequiredSegment],
    cross_component_edges: Mapping[ComponentPair, Sequence[GraphEdge]],
) -> Node:
    """
    Choose a useful initial node inside an SCC.

    Prefers the start of a pending internal required segment, then a required
    crossing, then the shortest legal bridge, then any node in the SCC.

    :param source_component: SCC index where the route should begin.
    :param following_component: Next SCC on the condensation path, if any.
    :param route: Constructive route accumulator with current coverage state.
    :param strongly_connected_components: Node sets for every SCC.
    :param internal_required_segments: Required segments grouped by SCC.
    :param required_cross_component_segments: Required one-way SCC crossings.
    :param cross_component_edges: All legal bridges between SCC pairs.
    :return: Node chosen as the constructive-route start inside the SCC.
    """
    # Prefer starting on an unfinished internal required segment.
    local_pending_segments = [
        segment
        for segment in internal_required_segments.get(source_component, [])
        if segment["base_id"] not in route.served_base_ids
    ]

    if local_pending_segments:
        return _get_legal_service_options(local_pending_segments[0])[0][0]

    local_component_pair = (source_component, following_component) if following_component is not None else None

    # Otherwise start at the required crossing into the next SCC.
    if local_component_pair is not None and local_component_pair in required_cross_component_segments:
        local_required_crossing = required_cross_component_segments[local_component_pair]
        oriented_edge = _get_legal_required_orientation(local_required_crossing)
        if oriented_edge is None:
            raise RuntimeError("Required SCC crossing has no legal orientation.")
        return oriented_edge[0]

    # Otherwise start at the cheapest legal bridge into the next SCC.
    if local_component_pair is not None:
        local_crossing_edges = cross_component_edges.get(local_component_pair, [])
        if local_crossing_edges:
            return min(local_crossing_edges, key=lambda graph_edge: float(graph_edge[3].get("length_m", 0.0)))[0]

    # Fallback: any node inside the SCC is acceptable.
    return next(iter(strongly_connected_components[source_component]))


def _choose_next_internal_service(
    component: int,
    current_node: Node,
    *,
    route: _LegalFallbackRoute,
    component_by_node: Mapping[Node, int],
    internal_required_segments: Mapping[int, Sequence[RequiredSegment]],
) -> DirectedEdge:
    """
    Pick the nearest unfinished internal required service inside one SCC.

    Preference order: shorter total approach+service length, then shorter
    approach alone, then stable segment / node identifiers.

    :param component: Current SCC index.
    :param current_node: Current route position inside the SCC.
    :param route: Constructive route accumulator with current coverage state.
    :param component_by_node: Node -> SCC index mapping.
    :param internal_required_segments: Required segments grouped by SCC.
    :return: Directed service edge chosen next.
    :raises RuntimeError: If no reachable unfinished internal service remains.
    """
    pending_segments = [
        segment
        for segment in internal_required_segments.get(component, [])
        if segment["base_id"] not in route.served_base_ids
    ]
    if not pending_segments:
        raise RuntimeError(f"No pending internal required segments remain in SCC {component}.")

    # Distances from the current position decide the next nearest service.
    shortest_distances = nx.single_source_dijkstra_path_length(route.legal_graph, current_node, weight="length_m")
    best_total_distance_m: float | None = None
    best_approach_distance_m = 0.0
    best_tie_breakers = ("", "", "")
    best_service_edge: DirectedEdge | None = None

    for segment in pending_segments:
        for service_start_node, service_end_node, service_edge_key in _get_legal_service_options(segment):
            # Keep service entirely inside the active SCC.
            if component_by_node[service_start_node] != component or component_by_node[service_end_node] != component:
                continue

            distance_to_service_m = shortest_distances.get(service_start_node, float("inf"))
            service_edge_length_m = float(
                route.legal_graph[service_start_node][service_end_node][service_edge_key].get("length_m", 0.0)
            )
            total_distance_m = distance_to_service_m + service_edge_length_m
            tie_breakers = (str(segment["base_id"]), str(service_start_node), str(service_end_node))

            # Prefer shorter total length, then shorter approach, then stable ids.
            is_better_candidate = (
                best_total_distance_m is None
                or total_distance_m < best_total_distance_m
                or (
                    total_distance_m == best_total_distance_m
                    and (
                        distance_to_service_m < best_approach_distance_m
                        or (distance_to_service_m == best_approach_distance_m and tie_breakers < best_tie_breakers)
                    )
                )
            )

            if is_better_candidate:
                best_total_distance_m = total_distance_m
                best_approach_distance_m = distance_to_service_m
                best_tie_breakers = tie_breakers
                best_service_edge = (service_start_node, service_end_node, service_edge_key)

    if best_service_edge is None or best_total_distance_m is None or not math.isfinite(best_total_distance_m):
        raise RuntimeError(f"Failed to construct a legal traversal inside SCC {component}.")

    return best_service_edge


def _serve_internal_required_in_component(
    component: int,
    current_node: Node,
    *,
    route: _LegalFallbackRoute,
    component_by_node: Mapping[Node, int],
    internal_required_segments: Mapping[int, Sequence[RequiredSegment]],
) -> Node:
    """
    Serve every unfinished internal required segment inside one SCC.

    Repeatedly walks to the nearest unfinished service until the SCC has no
    remaining internal required base IDs.

    :param component: Current SCC index.
    :param current_node: Current route position inside the SCC.
    :param route: Constructive route accumulator with current coverage state.
    :param component_by_node: Node -> SCC index mapping.
    :param internal_required_segments: Required segments grouped by SCC.
    :return: Node where the route ends after local service is complete.
    """
    while True:
        pending_segments = [
            segment
            for segment in internal_required_segments.get(component, [])
            if segment["base_id"] not in route.served_base_ids
        ]
        if not pending_segments:
            return current_node

        # Walk to the next nearest unfinished service and traverse it.
        service_start_node, service_end_node, service_edge_key = _choose_next_internal_service(
            component,
            current_node,
            route=route,
            component_by_node=component_by_node,
            internal_required_segments=internal_required_segments,
        )
        route.append_shortest_path(current_node, service_start_node)
        route.append_edge(service_start_node, service_end_node, service_edge_key)
        current_node = service_end_node


def _choose_crossing_edge(
    component: int,
    next_component: int,
    current_node: Node,
    *,
    route: _LegalFallbackRoute,
    required_cross_component_segments: Mapping[ComponentPair, RequiredSegment],
    cross_component_edges: Mapping[ComponentPair, Sequence[GraphEdge]],
) -> DirectedEdge:
    """
    Choose the legal edge that leaves ``component`` toward ``next_component``.

    Uses a required crossing when one exists; otherwise the nearest legal bridge.

    :param component: Current SCC index.
    :param next_component: Destination SCC index on the condensation path.
    :param current_node: Current route position inside ``component``.
    :param route: Constructive route accumulator with the legal graph.
    :param required_cross_component_segments: Required one-way SCC crossings.
    :param cross_component_edges: All legal bridges between SCC pairs.
    :return: Directed crossing edge into ``next_component``.
    :raises RuntimeError: If no legal bridge exists between the SCCs.
    """
    component_pair = (component, next_component)

    # Required crossings must be used when the feasibility analysis recorded one.
    if component_pair in required_cross_component_segments:
        required_crossing = required_cross_component_segments[component_pair]
        legal_edge = _get_legal_required_orientation(required_crossing)
        if legal_edge is None:
            raise RuntimeError("Required SCC crossing has no legal orientation.")
        return legal_edge

    crossing_edges = cross_component_edges.get(component_pair, [])
    if not crossing_edges:
        raise RuntimeError(f"No legal edge exists between SCCs {component}->{next_component}.")

    # Otherwise pick the bridge with the cheapest approach + crossing length.
    shortest_distances = nx.single_source_dijkstra_path_length(route.legal_graph, current_node, weight="length_m")
    best_crossing = min(
        crossing_edges,
        key=lambda graph_edge: (
            shortest_distances.get(graph_edge[0], float("inf")) + float(graph_edge[3].get("length_m", 0.0)),
            str(graph_edge[0]),
            str(graph_edge[1]),
            str(graph_edge[2]),
        ),
    )
    crossing_start_node, crossing_end_node, crossing_edge_key, _crossing_edge_data = best_crossing
    return crossing_start_node, crossing_end_node, crossing_edge_key


def _leave_component_via_crossing(
    component: int,
    next_component: int,
    current_node: Node,
    *,
    route: _LegalFallbackRoute,
    required_cross_component_segments: Mapping[ComponentPair, RequiredSegment],
    cross_component_edges: Mapping[ComponentPair, Sequence[GraphEdge]],
) -> Node:
    """
    Travel to and traverse the chosen legal bridge into the next SCC.

    :param component: Current SCC index.
    :param next_component: Destination SCC index on the condensation path.
    :param current_node: Current route position inside ``component``.
    :param route: Constructive route accumulator.
    :param required_cross_component_segments: Required one-way SCC crossings.
    :param cross_component_edges: All legal bridges between SCC pairs.
    :return: Node reached in ``next_component``.
    """
    # Leave this SCC via the required crossing, or the nearest legal bridge.
    crossing_start_node, crossing_end_node, crossing_edge_key = _choose_crossing_edge(
        component,
        next_component,
        current_node,
        route=route,
        required_cross_component_segments=required_cross_component_segments,
        cross_component_edges=cross_component_edges,
    )
    route.append_shortest_path(current_node, crossing_start_node)
    route.append_edge(crossing_start_node, crossing_end_node, crossing_edge_key)
    return crossing_end_node


def _pack_constructive_solution(
    graph: nx.MultiDiGraph,
    route: _LegalFallbackRoute,
    start_node: Node,
    end_node: Node,
    preferred_start_node: Node | None,
) -> Solution | None:
    """
    Aggregate the constructed edge list into a solver-compatible solution.

    :param graph: Original directed road network graph (for physical lengths).
    :param route: Finished constructive route accumulator.
    :param start_node: Route start node.
    :param end_node: Route end node.
    :param preferred_start_node: Optional preferred start recorded in the solution.
    :return: Solution dictionary, or None when the route is empty.
    :raises RuntimeError: If any required base ID remains unserved.
    """
    # Construction must cover every required base ID before packaging.
    if route.required_base_ids - route.served_base_ids:
        missing_count = len(route.required_base_ids - route.served_base_ids)
        raise RuntimeError(f"Constructive fallback failed to serve {missing_count} required base IDs.")

    if not route.route_edge_keys:
        return None

    # Aggregate the constructed path into solver-compatible traversal counts.
    edge_traversal_counts: dict[DirectedEdge, int] = {}
    total_distance_m = 0.0

    for edge in route.route_edge_keys:
        edge_traversal_counts[edge] = edge_traversal_counts.get(edge, 0) + 1
        total_distance_m += float(graph[edge[0]][edge[1]][edge[2]].get("length_m", 0.0))

    # Keep the structure compatible with `solve_model`.
    solution: Solution = {
        "status": pywraplp.Solver.FEASIBLE,
        "optimal": False,
        "best_bound": None,
        "relative_gap": None,
        "objective_value": None,
        "x_sol": edge_traversal_counts,
        "start_node": start_node,
        "end_node": end_node,
        "total_distance": total_distance_m,
        "soft_edge_score": total_distance_m,
        "wrong_distance": 0.0,
        "wrong_episodes_proxy": 0,
        "preferred_start_node": preferred_start_node,
        "constructive_fallback": True,
    }
    return solution


def construct_legal_fallback_solution(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    legal_analysis: LegalAnalysis,
    preferred_start_node: Node | None = None,
) -> Solution | None:
    """
    Construct a fully legal route without using the MIP solver.

    This fallback is used only after legal feasibility has been proven and the
    optimizer fails to return a usable solution. It prioritizes correctness over
    optimality and prevents a solver timeout from enabling wrong-way travel.

    Walks the proven SCC condensation path, serving internal required segments
    inside each component and crossing via required or nearest legal bridges.

    :param graph: Original directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param legal_analysis: Result of ``analyze_legal_route_feasibility``.
    :param preferred_start_node: Optional preferred route start node.
    :return: Solver-compatible solution dictionary, or None if construction fails.

    Example::
        In: construct_legal_fallback_solution(graph, required_segments, legal_analysis)
        Out: {"x_sol": {...}, "start_node": u, "end_node": v, "constructive_fallback": True}
    """
    if not legal_analysis or not legal_analysis.get("feasible"):
        return None

    # Unpack the shared feasibility payload produced by the SCC analysis.
    legal_graph: nx.MultiDiGraph = legal_analysis["legal_graph"]
    component_by_node: Mapping[Node, int] = legal_analysis["comp_of"]
    strongly_connected_components: Sequence[set[Node]] = legal_analysis["sccs"]
    component_path: Sequence[int] = legal_analysis["component_path"]
    internal_required_segments: Mapping[int, Sequence[RequiredSegment]] = legal_analysis["internal_required"]
    required_cross_component_segments: Mapping[ComponentPair, RequiredSegment] = legal_analysis["required_cross"]
    cross_component_edges: Mapping[ComponentPair, Sequence[GraphEdge]] = legal_analysis["cross_edges"]

    if not component_path:
        return None

    route = _LegalFallbackRoute(legal_graph, _get_required_base_ids(required_segments))

    # Start at the preferred node, or at a useful node inside the first SCC.
    current_node = preferred_start_node
    if current_node is None:
        next_component = component_path[1] if len(component_path) > 1 else None
        current_node = _choose_first_useful_node(
            component_path[0],
            next_component,
            route=route,
            strongly_connected_components=strongly_connected_components,
            internal_required_segments=internal_required_segments,
            required_cross_component_segments=required_cross_component_segments,
            cross_component_edges=cross_component_edges,
        )
    start_node = current_node

    # Walk the proven condensation path: serve locally, then cross to the next SCC.
    for component_position, component in enumerate(component_path):
        if component_by_node.get(current_node) != component:
            raise RuntimeError("Constructive fallback lost alignment with the current strongly connected component.")

        # Serve remaining required segments inside this SCC, nearest first.
        current_node = _serve_internal_required_in_component(
            component,
            current_node,
            route=route,
            component_by_node=component_by_node,
            internal_required_segments=internal_required_segments,
        )

        if component_position + 1 >= len(component_path):
            continue

        # Leave this SCC via the required crossing, or the nearest legal bridge.
        current_node = _leave_component_via_crossing(
            component,
            component_path[component_position + 1],
            current_node,
            route=route,
            required_cross_component_segments=required_cross_component_segments,
            cross_component_edges=cross_component_edges,
        )

    return _pack_constructive_solution(graph, route, start_node, current_node, preferred_start_node)
