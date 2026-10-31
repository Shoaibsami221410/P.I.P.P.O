"""
Network and Graph Intelligence Engine for ACI.
Powered by NetworkX for graph traversal, shortest path routing, centrality,
and dependency mapping.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import networkx as nx
from app.computation.result_formatter import ComputationResult

class NetworkAnalysisEngine:
    """
    Executes graph theory algorithms, routing, shortest path, and dependency analysis.
    """

    @staticmethod
    def _build_graph(
        nodes: Optional[List[Union[str, int]]] = None,
        edges: Optional[List[Union[List, Tuple]]] = None,
        directed: bool = False
    ) -> nx.Graph:
        G = nx.DiGraph() if directed else nx.Graph()
        if nodes:
            G.add_nodes_from(nodes)
        if edges:
            for e in edges:
                if len(e) == 2:
                    G.add_edge(e[0], e[1], weight=1.0)
                elif len(e) >= 3:
                    weight = float(e[2]) if isinstance(e[2], (int, float)) else 1.0
                    G.add_edge(e[0], e[1], weight=weight)
        return G

    def shortest_path(
        self,
        source: Union[str, int],
        target: Union[str, int],
        nodes: Optional[List[Any]] = None,
        edges: Optional[List[Any]] = None,
        directed: bool = False,
        **kwargs
    ) -> ComputationResult:
        """
        Finds the optimal path and distance between source and target using Dijkstra's algorithm.
        """
        G = self._build_graph(nodes, edges, directed)

        if source not in G:
            raise ValueError(f"Source node '{source}' does not exist in graph.")
        if target not in G:
            raise ValueError(f"Target node '{target}' does not exist in graph.")

        try:
            path = nx.shortest_path(G, source=source, target=target, weight='weight')
            length = float(nx.shortest_path_length(G, source=source, target=target, weight='weight'))
        except nx.NetworkXNoPath:
            return ComputationResult(
                computation_type="network_analysis",
                method="Dijkstra Shortest Path",
                modules_used=["networkx"],
                inputs={"source": source, "target": target},
                results={"path_exists": False},
                success=False,
                summary=f"No route found between '{source}' and '{target}'."
            )

        results = {
            "source": source,
            "target": target,
            "optimal_path": path,
            "hop_count": len(path) - 1,
            "total_weighted_distance": round(length, 4)
        }

        path_str = " -> ".join([str(n) for n in path])
        summary = (
            f"Shortest Path Analysis (Dijkstra):\n"
            f"• Route: {path_str}\n"
            f"• Total Distance/Cost: {length:,.2f} (Hops: {len(path)-1})"
        )

        return ComputationResult(
            computation_type="network_analysis",
            method="Dijkstra Shortest Path",
            modules_used=["networkx"],
            inputs={"source": source, "target": target},
            results=results,
            summary=summary
        )

    def analyze_network_centrality(
        self,
        nodes: Optional[List[Any]] = None,
        edges: Optional[List[Any]] = None,
        directed: bool = False,
        **kwargs
    ) -> ComputationResult:
        """
        Calculates degree centrality and betweenness centrality to identify critical hub nodes.
        """
        G = self._build_graph(nodes, edges, directed)
        if len(G.nodes) == 0:
            raise ValueError("Graph has no nodes to analyze.")

        deg_cent = nx.degree_centrality(G)
        bet_cent = nx.betweenness_centrality(G, weight='weight')

        sorted_hubs = sorted(deg_cent.items(), key=lambda x: x[1], reverse=True)
        top_hubs = [{"node": n, "centrality": round(c, 4)} for n, c in sorted_hubs[:5]]

        results = {
            "node_count": len(G.nodes),
            "edge_count": len(G.edges),
            "top_hub_nodes": top_hubs,
            "degree_centrality": {str(k): round(v, 4) for k, v in deg_cent.items()},
            "betweenness_centrality": {str(k): round(v, 4) for k, v in bet_cent.items()}
        }

        summary = (
            f"Network Topology Analysis ({len(G.nodes)} Nodes, {len(G.edges)} Edges):\n"
            f"• Primary Hub: {top_hubs[0]['node']} (Centrality: {top_hubs[0]['centrality']})\n"
            f"• Connected Components: {nx.number_connected_components(G) if not directed else nx.number_weakly_connected_components(G)}"
        )

        return ComputationResult(
            computation_type="network_analysis",
            method="Graph Centrality & Topology Analysis",
            modules_used=["networkx"],
            inputs={"node_count": len(G.nodes), "edge_count": len(G.edges)},
            results=results,
            summary=summary
        )

    def solve(self, **kwargs) -> ComputationResult:
        if kwargs.get("source") is not None and kwargs.get("target") is not None:
            return self.shortest_path(**kwargs)
        return self.analyze_network_centrality(**kwargs)
