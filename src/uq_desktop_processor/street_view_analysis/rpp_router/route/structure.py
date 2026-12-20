"""Route-structure utilities for closed-circuit optimization and connectivity validation."""

import logging
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import networkx as nx

from ..config import CFG, RoutingConfig
from ..scoring import (
    _calculate_transition_score_m,
    _calculate_wrong_way_episode_start_penalty_m,
    _is_uturn_transition,
)

logger = logging.getLogger(__name__)

type Node = Hashable
type RouteEdge = tuple[Node, Node, dict[str, Any]]
type RequiredSegment = Mapping[str, Any]


def select_best_closed_route_cut(
    graph: nx.MultiDiGraph,
    route_circuit: Sequence[RouteEdge],
    preferred_start_node: Node | None = None,
    config: RoutingConfig = CFG,
) -> tuple[list[RouteEdge], int]:
    """
    Select the best cut position for converting a closed circuit into an open route.

    The same cyclic edge order can produce different scores depending on where
    the circuit is cut, because the transition between the final and first edge
    disappears. All cyclic transitions are scored once, keeping evaluation O(n).

    When ``preferred_start_node`` is provided, only cuts starting at that node
    are considered.

    :param graph: Directed road network graph.
    :param route_circuit: Ordered sequence of edges forming the route circuit.
    :param preferred_start_node: Optional node that should start the resulting route.
    :param config: Route scoring and reconstruction configuration.
    :return: Reordered route circuit and selected cut index.

    Example::
        In: select_best_closed_route_cut(graph, circuit)
        Out: (reordered_circuit, cut_index)
    """
    edge_count = len(route_circuit)

    # Skip when the route is open, too short, or cut optimization is disabled.
    if edge_count < 2 or route_circuit[0][0] != route_circuit[-1][1] or not config.optimize_closed_route_cut:
        return list(route_circuit), 0

    # Score each cyclic transition once, including last -> first.
    cyclic_transition_scores = [
        _calculate_transition_score_m(graph, route_circuit[(index - 1) % edge_count], route_circuit[index], config)
        for index in range(edge_count)
    ]
    total_cyclic_score = sum(cyclic_transition_scores)

    best_candidate: tuple[tuple[float, int, int], int] | None = None

    for cut_index in range(edge_count):
        first_edge = route_circuit[cut_index]

        # Honor an explicit preferred start when the caller requires one.
        if preferred_start_node is not None and first_edge[0] != preferred_start_node:
            continue

        # The removed cyclic transition disappears, but the new first edge may
        # start a wrong-way episode.
        open_route_score = (
            total_cyclic_score
            - cyclic_transition_scores[cut_index]
            + _calculate_wrong_way_episode_start_penalty_m(None, first_edge, config)
        )

        # Prefer cuts that do not leave a U-turn straddling the new endpoints.
        previous_edge = route_circuit[(cut_index - 1) % edge_count]
        cut_preference = int(not _is_uturn_transition(previous_edge, first_edge, config))
        candidate_key = (open_route_score, cut_preference, cut_index)

        if best_candidate is None or candidate_key < best_candidate[0]:
            best_candidate = candidate_key, cut_index

    if best_candidate is None:
        return list(route_circuit), 0

    selected_cut_index = best_candidate[1]
    if selected_cut_index == 0:
        return list(route_circuit), 0

    # Rotate the circuit so the selected edge becomes the route start.
    reordered_circuit = list(route_circuit[selected_cut_index:]) + list(route_circuit[:selected_cut_index])
    return reordered_circuit, selected_cut_index


def check_required_connectivity(graph: nx.MultiDiGraph, required_segments: Sequence[RequiredSegment]) -> bool:
    """
    Check whether all required segments belong to one physical graph component.

    Directionality is ignored because wrong-way fallback edges can overcome
    one-way restrictions but cannot repair a geometric break in the network.
    This check fails early before launching the more expensive MIP model.

    :param graph: Directed road network graph.
    :param required_segments: Required segment metadata containing endpoint nodes.
    :return: True when all required segments are physically connected.

    Example::
        In: check_required_connectivity(graph, required_segments)
        Out: True
    """
    if not required_segments:
        return True

    required_nodes = {node for segment in required_segments for node in (segment["u"], segment["v"])}
    if not required_nodes:
        return True

    # Physical connectivity ignores legal travel direction.
    undirected_graph = nx.Graph()
    undirected_graph.add_nodes_from(graph.nodes)
    undirected_graph.add_edges_from(graph.edges())

    # Map every node to its undirected connected-component id.
    component_by_node = {
        node: component_index
        for component_index, component in enumerate(nx.connected_components(undirected_graph))
        for node in component
    }

    required_component_ids = {component_by_node.get(node) for node in required_nodes}
    required_component_ids.discard(None)

    if len(required_component_ids) <= 1:
        return True

    logger.error(
        "   Error: required segments lie in %d disconnected network components. "
        "Check source geometry and endpoint snapping.",
        len(required_component_ids),
    )
    return False
