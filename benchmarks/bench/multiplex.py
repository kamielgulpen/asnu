"""Multiplex measures: how layers on the same people relate to each other.

A multiplex is a dict {layer name: nx.Graph}, all on nodes 0..N-1, plus the
group of every node.
"""

import itertools

import networkx as nx
import numpy as np
from scipy.stats import spearmanr


def union(layers):
    g = nx.Graph()
    first = next(iter(layers.values()))
    g.add_nodes_from(first.nodes())
    for layer in layers.values():
        g.add_edges_from(layer.edges())
    return g


def _edge_set(g):
    return {(u, v) if u < v else (v, u) for u, v in g.edges()}


def _giant_and_path(g, path_sources, rng):
    comps = sorted(nx.connected_components(g), key=len, reverse=True)
    giant = g.subgraph(comps[0])
    nodes = np.fromiter(comps[0], dtype=np.int64)
    src = rng.choice(nodes, size=min(path_sources, len(nodes)), replace=False)
    lengths = []
    for s in src.tolist():
        lengths.extend(v for k, v in nx.single_source_shortest_path_length(giant, s).items() if k != s)
    return len(comps[0]) / g.number_of_nodes(), float(np.mean(lengths)) if lengths else 0.0


def sampled_efficiency(g, path_sources, rng):
    """Global efficiency, mean over sampled sources of mean_{t != s} 1/d(s, t),
    with unreachable pairs contributing 0. Unlike mean path length it stays
    comparable when the network is disconnected."""
    N = g.number_of_nodes()
    src = rng.choice(N, size=min(path_sources, N), replace=False)
    total = 0.0
    for s in src.tolist():
        total += sum(1.0 / d for t, d in nx.single_source_shortest_path_length(g, s).items()
                     if t != s) / (N - 1)
    return total / len(src)


def multiplex_metrics(layers, path_sources, rng):
    """Pairwise layer relations and the role of each layer in the union."""
    names = sorted(layers)
    N = next(iter(layers.values())).number_of_nodes()
    deg = {L: np.array([layers[L].degree(i) for i in range(N)]) for L in names}
    edges = {L: _edge_set(layers[L]) for L in names}
    m = {}
    for a, b in itertools.combinations(names, 2):
        k = f'{a}{b}'
        inter = len(edges[a] & edges[b])
        m[f'edge_overlap_{k}'] = inter / max(1, len(edges[a] | edges[b]))
        act_a, act_b = deg[a] > 0, deg[b] > 0
        m[f'active_both_{k}'] = float((act_a & act_b).mean())
        m[f'active_jaccard_{k}'] = float((act_a & act_b).sum() / max(1, (act_a | act_b).sum()))
        rho = spearmanr(deg[a], deg[b]).statistic
        m[f'degree_spearman_{k}'] = float(rho)
    full = union(layers)
    m['union_giant'], m['union_path'] = _giant_and_path(full, path_sources, rng)
    m['union_efficiency'] = sampled_efficiency(full, path_sources, rng)
    for L in names:
        rest = union({k: v for k, v in layers.items() if k != L})
        m[f'without_{L}_giant'], _ = _giant_and_path(rest, path_sources, rng)
        m[f'without_{L}_efficiency'] = sampled_efficiency(rest, path_sources, rng)
    return m


def shuffle_within_groups(layers, group, rng):
    """Relabel nodes of each layer independently by a random permutation
    within each group. Every layer keeps its structure and its contact matrix
    exactly; any relation between layers beyond group membership is removed."""
    out = {}
    for L, g in layers.items():
        perm = np.arange(len(group))
        for gid in np.unique(group):
            idx = np.flatnonzero(group == gid)
            perm[idx] = rng.permutation(idx)
        h = nx.Graph()
        h.add_nodes_from(range(len(group)))
        h.add_edges_from((int(perm[u]), int(perm[v])) for u, v in g.edges())
        out[L] = h
    return out
