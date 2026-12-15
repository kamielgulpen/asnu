"""Structural metrics of a network, and its distance to the truth."""

import networkx as nx
import numpy as np
from scipy.stats import wasserstein_distance

from bench.truth import aggregate


def structure(graph, group, n_groups, path_sources, rng):
    """Structural summary of one network (no comparison to truth)."""
    N = graph.number_of_nodes()
    deg = np.array([graph.degree(i) for i in range(N)], dtype=float)
    comps = sorted(nx.connected_components(graph), key=len, reverse=True)
    giant = graph.subgraph(comps[0])
    gnodes = np.fromiter(comps[0], dtype=np.int64)
    sources = rng.choice(gnodes, size=min(path_sources, len(gnodes)), replace=False)
    lengths = []
    for s in sources.tolist():
        d = nx.single_source_shortest_path_length(giant, s)
        lengths.extend(v for k, v in d.items() if k != s)
    return {
        'n_nodes': N,
        'n_edges': graph.number_of_edges(),
        'mean_degree': deg.mean(),
        'sd_degree': deg.std(),
        'max_degree': deg.max(),
        'frac_isolated': float((deg == 0).mean()),
        'avg_clustering': nx.average_clustering(graph),
        'transitivity': nx.transitivity(graph),
        'degree_assortativity': nx.degree_assortativity_coefficient(graph),
        'giant_fraction': len(comps[0]) / N,
        'n_components': len(comps),
        'mean_path_length': float(np.mean(lengths)),
    }


def distance_to_truth(graph, group, truth_graph, truth_group, n_groups):
    """How far a generated network is from the truth on what ASNU is given
    (the contact matrix) and on what it is not (the degree distribution)."""
    sizes_t, B_t = aggregate(truth_graph, truth_group, n_groups)
    sizes_g, B_g = aggregate(graph, group, n_groups)
    deg_t = np.array([truth_graph.degree(i) for i in range(len(truth_group))], dtype=float)
    deg_g = np.array([graph.degree(i) for i in range(len(group))], dtype=float)
    # mean contacts per person, per group
    k_t = B_t.sum(axis=1) / sizes_t
    with np.errstate(divide='ignore', invalid='ignore'):
        k_g = B_g.sum(axis=1) / sizes_g
    w = sizes_t / sizes_t.sum()
    return {
        'mixing_rel_l1': float(np.abs(B_g - B_t).sum() / B_t.sum()),
        'group_degree_rel_err': float(np.nansum(w * np.abs(k_g - k_t) / k_t)),
        'degree_wasserstein': float(wasserstein_distance(deg_g, deg_t)),
        'group_sizes_equal': bool(np.array_equal(sizes_t, sizes_g)),
    }
