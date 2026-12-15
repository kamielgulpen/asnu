import networkx as nx
import numpy as np

from bench.multiplex import multiplex_metrics, shuffle_within_groups
from bench.truth import aggregate


def _layers():
    rng = np.random.default_rng(0)
    N = 400
    group = rng.integers(0, 4, N)
    A = nx.gnm_random_graph(N, 800, seed=1)
    B = nx.gnm_random_graph(N, 600, seed=2)
    return {'A': A, 'B': B}, group


def test_shuffle_preserves_each_layer_within_groups():
    layers, group = _layers()
    sh = shuffle_within_groups(layers, group, np.random.default_rng(3))
    for L in layers:
        _, B0 = aggregate(layers[L], group, 4)
        _, B1 = aggregate(sh[L], group, 4)
        assert np.array_equal(B0, B1)
        for g in range(4):
            idx = np.flatnonzero(group == g)
            d0 = sorted(layers[L].degree(i) for i in idx)
            d1 = sorted(sh[L].degree(i) for i in idx)
            assert d0 == d1
        assert nx.transitivity(sh[L]) == nx.transitivity(layers[L])


def test_identical_layers_overlap_fully():
    layers, _ = _layers()
    same = {'A': layers['A'], 'B': layers['A'].copy()}
    m = multiplex_metrics(same, 20, np.random.default_rng(0))
    assert m['edge_overlap_AB'] == 1.0
    assert abs(m['degree_spearman_AB'] - 1.0) < 1e-12
    assert m['without_A_giant'] == m['union_giant']


def test_efficiency_known_values():
    from bench.multiplex import sampled_efficiency
    rng = np.random.default_rng(0)
    assert sampled_efficiency(nx.complete_graph(10), 10, rng) == 1.0
    two = nx.Graph()
    two.add_nodes_from(range(4))
    two.add_edges_from([(0, 1), (2, 3)])          # each node reaches 1 of 3 others
    assert abs(sampled_efficiency(two, 4, rng) - 1 / 3) < 1e-12
