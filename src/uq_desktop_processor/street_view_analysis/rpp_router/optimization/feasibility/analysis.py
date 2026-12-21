"""SCC condensation analysis for exact legal-route feasibility."""

from collections.abc import Mapping, Sequence
from typing import Any, cast

import networkx as nx

from .types import (
    ComponentPair,
    GraphEdge,
    LegalAnalysis,
    Node,
    RequiredSegment,
    _CondensationContext,
    _DagPathSearch,
    _get_legal_required_orientation,
    _RequiredClassification,
)


def _build_legal_graph(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """
    Copy the road graph while dropping every wrong-way edge.

    :param graph: Directed road network graph.
    :return: Legal-only MultiDiGraph used by SCC feasibility analysis.
    """
    # Drop wrong-way edges so feasibility reflects legal travel only.
    legal_graph = nx.MultiDiGraph()
    legal_graph.add_nodes_from(graph.nodes)

    graph_edges = cast(Any, graph.edges)
    for start_node, end_node, edge_key, edge_data in graph_edges(keys=True, data=True):
        if not edge_data.get("wrong_way", False):
            legal_graph.add_edge(start_node, end_node, key=edge_key, **edge_data)

    return legal_graph


def _build_condensation_context(legal_graph: nx.MultiDiGraph) -> _CondensationContext:
    """
    Build the SCC condensation DAG and collect legal cross-component bridges.

    :param legal_graph: Legal-only directed road network.
    :return: Condensation indexes shared by later feasibility stages.
    """
    # Condensation DAG encodes the only legal order between SCCs.
    strongly_connected_components = list(nx.strongly_connected_components(legal_graph))
    component_by_node = {
        node: component_id for component_id, component in enumerate(strongly_connected_components) for node in component
    }

    condensation_graph = nx.DiGraph()
    condensation_graph.add_nodes_from(range(len(strongly_connected_components)))

    # Keep every legal bridge; later stages pick required or shortest ones.
    cross_component_edges: dict[ComponentPair, list[GraphEdge]] = {}

    legal_graph_edges = cast(Any, legal_graph.edges)
    for start_node, end_node, edge_key, edge_data in legal_graph_edges(keys=True, data=True):
        start_component = component_by_node[start_node]
        end_component = component_by_node[end_node]

        # Intra-SCC edges never appear in the condensation DAG.
        if start_component == end_component:
            continue

        component_pair = (start_component, end_component)
        condensation_graph.add_edge(*component_pair)
        cross_component_edges.setdefault(component_pair, []).append((start_node, end_node, edge_key, edge_data))

    context: _CondensationContext = {
        "legal_graph": legal_graph,
        "strongly_connected_components": strongly_connected_components,
        "component_by_node": component_by_node,
        "condensation_graph": condensation_graph,
        "cross_component_edges": cross_component_edges,
    }
    return context


def _classify_required_segments(
    required_segments: Sequence[RequiredSegment],
    component_by_node: Mapping[Node, int],
) -> tuple[_RequiredClassification | None, LegalAnalysis | None]:
    """
    Classify required segments as SCC-internal or unique SCC crossings.

    :param required_segments: Required road segments that must be served.
    :param component_by_node: Node -> SCC index mapping.
    :return: ``(classification, None)`` on success, or ``(None, infeasible)``.
    """
    # Classify each required segment as SCC-internal or a unique SCC crossing.
    required_components: set[int] = set()
    internal_required_segments: dict[int, list[RequiredSegment]] = {}
    required_cross_component_segments: dict[ComponentPair, RequiredSegment] = {}

    for segment in required_segments:
        if segment["u"] not in component_by_node or segment["v"] not in component_by_node:
            infeasible: LegalAnalysis = {
                "feasible": False,
                "reason": (f"endpoint of required segment {segment['base_id']} is missing from the legal graph"),
            }
            return None, infeasible

        if segment["is_twoway"]:
            start_component = component_by_node[segment["u"]]
            end_component = component_by_node[segment["v"]]

            # Bidirectional required edges cannot legally leave their SCC.
            if start_component != end_component:
                infeasible = {
                    "feasible": False,
                    "reason": f"bidirectional segment {segment['base_id']} spans multiple SCCs",
                }
                return None, infeasible

            required_components.add(start_component)
            internal_required_segments.setdefault(start_component, []).append(segment)
            continue

        legal_edge = _get_legal_required_orientation(segment)
        if legal_edge is None:
            raise RuntimeError("One-way required segment has no legal orientation.")

        legal_start_node, legal_end_node, _ = legal_edge
        start_component = component_by_node[legal_start_node]
        end_component = component_by_node[legal_end_node]
        required_components.update((start_component, end_component))

        # Same-SCC one-ways are served as ordinary internal required segments.
        if start_component == end_component:
            internal_required_segments.setdefault(start_component, []).append(segment)
            continue

        component_pair = (start_component, end_component)

        # A DAG path cannot cross the same SCC boundary twice.
        if component_pair in required_cross_component_segments:
            infeasible = {
                "feasible": False,
                "reason": (
                    "at least two required one-way transitions exist "
                    f"between SCCs {start_component}->{end_component}"
                ),
            }
            return None, infeasible

        required_cross_component_segments[component_pair] = segment

    classification: _RequiredClassification = {
        "required_components": required_components,
        "internal_required_segments": internal_required_segments,
        "required_cross_component_segments": required_cross_component_segments,
        "total_requirement_count": len(required_components) + len(required_cross_component_segments),
    }
    return classification, None


def _search_best_condensation_path(
    condensation: _CondensationContext,
    classification: _RequiredClassification,
    preferred_start_node: Node | None,
) -> _DagPathSearch:
    """
    Find the DAG path that covers the most required SCCs and crossings.

    Path length is only a tie-breaker among equally complete covers.

    :param condensation: Legal SCC condensation context.
    :param classification: Required-segment classification.
    :param preferred_start_node: Optional node that must begin the route.
    :return: DP search result used for path reconstruction.
    """
    condensation_graph = condensation["condensation_graph"]
    component_by_node = condensation["component_by_node"]
    cross_component_edges = condensation["cross_component_edges"]
    required_components = classification["required_components"]
    required_cross_component_segments = classification["required_cross_component_segments"]

    # Cost is only a tie-breaker between equally complete DAG paths.
    minimum_cross_component_length = {
        component_pair: min(float(edge_data.get("length_m", 0.0)) for _, _, _, edge_data in edges)
        for component_pair, edges in cross_component_edges.items()
    }

    topological_order = list(nx.topological_sort(condensation_graph))
    unreachable_reward = -(10**18)

    best_reward_by_component = {component: unreachable_reward for component in condensation_graph.nodes}
    best_cost_by_component = {component: float("inf") for component in condensation_graph.nodes}
    predecessor_by_component: dict[int, int | None] = {component: None for component in condensation_graph.nodes}

    start_component: int | None = None

    # Seed DP from the preferred start SCC, or from every SCC when free.
    if preferred_start_node is not None:
        start_component = component_by_node[preferred_start_node]
        best_reward_by_component[start_component] = int(start_component in required_components)
        best_cost_by_component[start_component] = 0.0
    else:
        for component in condensation_graph.nodes:
            best_reward_by_component[component] = int(component in required_components)
            best_cost_by_component[component] = 0.0

    # Dynamic programming finds the DAG path covering the most requirements.
    for component in topological_order:
        if best_reward_by_component[component] == unreachable_reward:
            continue

        for next_component in condensation_graph.successors(component):
            component_pair = (component, next_component)
            additional_reward = int(next_component in required_components) + int(
                component_pair in required_cross_component_segments
            )
            candidate_reward = best_reward_by_component[component] + additional_reward
            candidate_cost = best_cost_by_component[component] + minimum_cross_component_length.get(component_pair, 0.0)

            # Lexicographic improve: more covered requirements, then shorter path.
            if candidate_reward > best_reward_by_component[next_component] or (
                candidate_reward == best_reward_by_component[next_component]
                and candidate_cost + 1e-9 < best_cost_by_component[next_component]
            ):
                best_reward_by_component[next_component] = candidate_reward
                best_cost_by_component[next_component] = candidate_cost
                predecessor_by_component[next_component] = component

    # Pick the end SCC with the best reward, breaking ties by lower cost.
    end_component = (
        max(
            condensation_graph.nodes,
            key=lambda component: (
                best_reward_by_component[component],
                -best_cost_by_component[component],
            ),
        )
        if condensation_graph.nodes
        else None
    )
    best_reward = 0 if end_component is None else best_reward_by_component[end_component]

    search: _DagPathSearch = {
        "best_reward": best_reward,
        "end_component": end_component,
        "start_component": start_component,
        "predecessor_by_component": predecessor_by_component,
        "best_reward_by_component": best_reward_by_component,
        "best_cost_by_component": best_cost_by_component,
    }
    return search


def _reconstruct_component_path(
    search: _DagPathSearch,
    preferred_start_node: Node | None,
) -> tuple[list[int] | None, LegalAnalysis | None]:
    """
    Reconstruct the winning condensation path via DP predecessors.

    :param search: Result of ``_search_best_condensation_path``.
    :param preferred_start_node: Optional node that must begin the route.
    :return: ``(path, None)`` on success, or ``(None, infeasible)``.
    """
    # Reconstruct the winning condensation path via DP predecessors.
    component_path: list[int] = []
    current_component = search["end_component"]
    start_component = search["start_component"]
    predecessor_by_component = search["predecessor_by_component"]

    while current_component is not None:
        component_path.append(current_component)

        # Stop once the forced start SCC is reached when a preferred start exists.
        if preferred_start_node is not None and current_component == start_component:
            break

        current_component = predecessor_by_component[current_component]

    component_path.reverse()

    if preferred_start_node is not None and (not component_path or component_path[0] != start_component):
        infeasible: LegalAnalysis = {
            "feasible": False,
            "reason": "required elements lie before the preferred start in the SCC condensation DAG",
        }
        return None, infeasible

    return component_path, None


def _pack_feasible_analysis(
    condensation: _CondensationContext,
    classification: _RequiredClassification,
    component_path: Sequence[int],
    reason: str,
) -> LegalAnalysis:
    """
    Assemble a successful feasibility-analysis dictionary.

    :param condensation: Legal SCC condensation context.
    :param classification: Required-segment classification.
    :param component_path: Ordered SCC indexes forming a legal cover path.
    :param reason: Human-readable success reason.
    :return: Feasibility-analysis dictionary for the constructive fallback.
    """
    # Keys are a shared contract with constructive fallback construction.
    analysis: LegalAnalysis = {
        "feasible": True,
        "reason": reason,
        "legal_graph": condensation["legal_graph"],
        "comp_of": condensation["component_by_node"],
        "sccs": condensation["strongly_connected_components"],
        "dag": condensation["condensation_graph"],
        "cross_edges": condensation["cross_component_edges"],
        "internal_required": classification["internal_required_segments"],
        "required_cross": classification["required_cross_component_segments"],
        "component_path": list(component_path),
    }
    return analysis


def analyze_legal_route_feasibility(
    graph: nx.MultiDiGraph,
    required_segments: Sequence[RequiredSegment],
    preferred_start_node: Node | None = None,
) -> LegalAnalysis:
    """
    Determine whether any fully legal route exists without using a MIP solver.

    Wrong-way edges are removed and the remaining directed graph is condensed
    into a DAG of strongly connected components. A legal route exists when one
    path through that DAG can contain every required component and required
    directed transition between components.

    :param graph: Directed road network graph.
    :param required_segments: Required road segments that must be served.
    :param preferred_start_node: Optional node that must begin the route.
    :return: Feasibility-analysis dictionary used by the constructive fallback.

    Example::
        In: analyze_legal_route_feasibility(graph, required_segments)
        Out: {"feasible": True, "component_path": [...], ...}
    """
    # Stage 1: legal-only graph and preferred-start existence check.
    legal_graph = _build_legal_graph(graph)

    if preferred_start_node is not None and preferred_start_node not in legal_graph:
        infeasible: LegalAnalysis = {
            "feasible": False,
            "reason": "preferred start node does not exist in the legal graph",
        }
        return infeasible

    # Stage 2: SCC condensation DAG plus required-segment classification.
    condensation = _build_condensation_context(legal_graph)
    classification, classification_error = _classify_required_segments(
        required_segments, condensation["component_by_node"]
    )
    if classification_error is not None:
        return classification_error
    assert classification is not None

    if classification["total_requirement_count"] == 0:
        return _pack_feasible_analysis(
            condensation,
            classification,
            [],
            "no required route elements",
        )

    # Stage 3: requirement-covering DP on the condensation DAG.
    search = _search_best_condensation_path(condensation, classification, preferred_start_node)

    # Incomplete coverage means no single legal DAG path serves everything.
    if search["best_reward"] != classification["total_requirement_count"]:
        incomplete: LegalAnalysis = {
            "feasible": False,
            "reason": (
                "legal SCC condensation path covers at most "
                f"{search['best_reward']}/{classification['total_requirement_count']} required elements"
            ),
            "legal_graph": condensation["legal_graph"],
            "comp_of": condensation["component_by_node"],
            "sccs": condensation["strongly_connected_components"],
            "dag": condensation["condensation_graph"],
        }
        return incomplete

    # Stage 4: reconstruct the winning SCC path and pack the analysis payload.
    component_path, path_error = _reconstruct_component_path(search, preferred_start_node)
    if path_error is not None:
        return path_error
    assert component_path is not None

    return _pack_feasible_analysis(
        condensation,
        classification,
        component_path,
        "all required elements lie on one legal SCC condensation path",
    )
