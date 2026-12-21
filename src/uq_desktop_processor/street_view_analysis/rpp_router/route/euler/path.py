"""Public Hierholzer-style turn-aware Euler path reconstruction."""

import random
from collections.abc import Mapping, Sequence

import networkx as nx

from ...config import CFG, RoutingConfig
from ...scoring import _get_required_base_ids
from .relocation import _optimize_cycle_relocations
from .residual import (
    _build_residual_adjacency,
    _insert_remaining_residual_cycles,
    _walk_residual_until_stuck,
)
from .types import Node, RequiredSegment, RouteEdge, TraversalKey


def build_turn_aware_euler_path(
    graph: nx.MultiDiGraph,
    edge_traversal_counts: Mapping[TraversalKey, int],
    start_node: Node,
    required_segments: Sequence[RequiredSegment],
    end_node: Node | None = None,
    config: RoutingConfig = CFG,
    random_seed: int | None = None,
    randomize: bool = False,
    verbose: bool = False,
) -> list[RouteEdge]:
    """
    Reconstruct an Euler trail while accounting for turns and wrong-way episodes.

    Orchestrates Hierholzer-style reconstruction:

    1. Expand traversal counts into residual edge instances.
    2. Walk from the start until stuck, choosing edges by turn-aware priority.
    3. Insert remaining residual cycles at lowest-cost trail positions.
    4. Locally relocate closed subcycles to reduce order-dependent penalties.

    :param graph: Directed road network graph.
    :param edge_traversal_counts: ``(u, v, key)`` edges mapped to traversal counts.
    :param start_node: Node where Euler reconstruction begins.
    :param required_segments: Required route-segment metadata.
    :param end_node: Optional required end node for an open Euler trail.
    :param config: Euler reconstruction and route-scoring configuration.
    :param random_seed: Optional seed overriding the configured random seed.
    :param randomize: Whether to perturb local edge choices using configured jitter.
    :param verbose: Whether to print cycle-relocation diagnostics.
    :return: Ordered route represented as ``(u, v, edge_data)`` tuples.
    :raises RuntimeError: If reconstruction becomes inconsistent or incomplete.

    Example::
        In: build_turn_aware_euler_path(
            graph, edge_traversal_counts, start_node, required_segments
        )
        Out: [(u1, v1, edge_data_1), (u2, v2, edge_data_2), ...]
    """
    # Track which required segments still need a first residual traversal.
    required_base_ids = _get_required_base_ids(required_segments)
    unserved_required_base_ids = set(required_base_ids)
    random_generator = random.Random(config.random_seed if random_seed is None else random_seed)

    # Expand MIP traversal multiplicities into concrete residual edge instances.
    residual_adjacency, total_edge_instances = _build_residual_adjacency(graph, edge_traversal_counts)

    # Primary Hierholzer walk from the required start node.
    trail, reached_node = _walk_residual_until_stuck(
        graph,
        residual_adjacency,
        start_node,
        unserved_required_base_ids,
        config,
        randomize,
        random_generator,
    )

    # Open trails must end exactly at the solver-selected end node.
    if end_node is not None and reached_node != end_node:
        raise RuntimeError(f"Euler trail stopped at {reached_node}, but expected end node {end_node}.")

    # Attach any leftover residual components as closed cycles on the trail.
    trail = _insert_remaining_residual_cycles(
        graph,
        residual_adjacency,
        trail,
        start_node,
        unserved_required_base_ids,
        total_edge_instances,
        config,
        randomize,
        random_generator,
    )

    # Locally relocate closed subcycles to reduce order-dependent penalties.
    trail, _order_score_after_m, _relocation_count = _optimize_cycle_relocations(graph, trail, start_node, config)
    _ = verbose

    # Every residual instance must appear exactly once in the finished trail.
    if len(trail) != total_edge_instances:
        raise RuntimeError(
            f"Euler reconstruction did not consume all edge instances: {len(trail)}/{total_edge_instances}."
        )

    route_circuit: list[RouteEdge] = [(edge["u"], edge["v"], edge["data"]) for edge in trail]

    # Verify that consecutive directed edges form one continuous route.
    for edge_index, (current_edge, following_edge) in enumerate(zip(route_circuit, route_circuit[1:], strict=False)):
        if current_edge[1] != following_edge[0]:
            raise RuntimeError(f"Euler continuity lost at edge index {edge_index}.")

    return route_circuit
