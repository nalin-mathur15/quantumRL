import math
import random
from dataclasses import dataclass
from typing import List, Tuple
import networkx as nx

Edge = Tuple[int, int]

@dataclass
class GraphSpec:
    n: int
    edges: List[Edge]


def erdos_renyi(n: int, p: float, seed: int | None = None) -> GraphSpec:
    rng = random.Random(seed)
    g = nx.erdos_renyi_graph(n, p, seed=seed)
    edges = [(int(u), int(v)) for u, v in g.edges() if u != v]
    return GraphSpec(n, edges)


def ring(n: int) -> GraphSpec:
    edges = [(i, (i + 1) % n) for i in range(n)]
    return GraphSpec(n, edges)


def from_edge_list(n: int, edges: List[Edge]) -> GraphSpec:
    unique_edges = {tuple(sorted(e)) for e in edges if len(e) == 2}
    return GraphSpec(n, [(edge[0], edge[1]) for edge in unique_edges])
