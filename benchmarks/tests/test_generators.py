"""Each generator must reproduce what it claims to reproduce."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from bench.generators import (bter_oracle, dcsbm, households_oracle, rewire_preserving_mixing,
                              run_asnu, sbm_exact, erdos_renyi)
from bench.truth import Truth, aggregate, assign_groups


@pytest.fixture(scope='module')
def toy():
    """A small clustered 'true' network: households (cliques) plus random ties."""
    rng = np.random.default_rng(0)
    N = 600
    ages = rng.integers(0, 80, N)
    sexes = rng.integers(0, 2, N)
    group, labels = assign_groups(ages, sexes, [0, 20, 40, 60], True)
    hh = np.repeat(np.arange(N // 3), 3)
    H = nx.Graph()
    H.add_nodes_from(range(N))
    for h in range(N // 3):
        a, b, c = 3 * h, 3 * h + 1, 3 * h + 2
        H.add_edges_from([(a, b), (a, c), (b, c)])
    W = nx.gnm_random_graph(N, 1500, seed=1)
    g = nx.compose(H, W)
    return Truth(g, group, labels, {'H': H, 'W': W}, hh, ages, sexes)


def test_aggregate_conventions(toy):
    sizes, B = aggregate(toy.graph, toy.group, toy.n_groups)
    assert sizes.sum() == 600
    assert B.sum() == 2 * toy.graph.number_of_edges()
    assert (np.diag(B) % 2 == 0).all()


def _same_mixing(gen, B):
    _, B2 = aggregate(gen.graph, gen.group, B.shape[0])
    return np.array_equal(B, B2)


def test_sbm_exact_reproduces_mixing(toy):
    _, B = aggregate(toy.graph, toy.group, toy.n_groups)
    assert _same_mixing(sbm_exact(toy.group, B, np.random.default_rng(1)), B)


def test_dcsbm_reproduces_mixing_and_follows_theta(toy):
    _, B = aggregate(toy.graph, toy.group, toy.n_groups)
    theta = np.where(np.arange(600) % 2 == 0, 4.0, 1.0)
    gen = dcsbm(toy.group, B, theta, np.random.default_rng(2))
    assert _same_mixing(gen, B)
    deg = np.array([gen.graph.degree(i) for i in range(600)])
    assert deg[::2].mean() > 2.5 * deg[1::2].mean()


def test_er_edge_count(toy):
    _, B = aggregate(toy.graph, toy.group, toy.n_groups)
    assert erdos_renyi(toy.group, B, np.random.default_rng(0)).graph.number_of_edges() == B.sum() // 2


def test_households_oracle(toy):
    _, B = aggregate(toy.graph, toy.group, toy.n_groups)
    gen = households_oracle(toy.group, B, np.random.default_rng(3), toy.layers['H'])
    assert all(gen.graph.has_edge(u, v) for u, v in toy.layers['H'].edges())
    # mixing is exact up to SBM edges that landed on household edges
    _, B2 = aggregate(gen.graph, gen.group, toy.n_groups)
    assert B.sum() - B2.sum() == 2 * gen.info['household_sbm_overlap']


def test_rewiring_preserves_degrees_and_mixing_and_kills_clustering(toy):
    from bench.generators import Generated
    gen = Generated(toy.graph, toy.group, {})
    _, B = aggregate(toy.graph, toy.group, toy.n_groups)
    rew = rewire_preserving_mixing(gen, 10, np.random.default_rng(4))
    assert _same_mixing(rew, B)
    assert dict(rew.graph.degree()) == dict(toy.graph.degree())
    assert rew.info['swaps_accepted'] > 2 * toy.graph.number_of_edges()
    assert nx.transitivity(rew.graph) < 0.3 * nx.transitivity(toy.graph)


def test_bter_tracks_degree_and_clustering(toy):
    gen = bter_oracle(toy.group, toy.graph, np.random.default_rng(5))
    m_true, m_gen = toy.graph.number_of_edges(), gen.graph.number_of_edges()
    assert abs(m_gen - m_true) < 0.1 * m_true
    assert nx.average_clustering(gen.graph) > 2 * (2 * m_true / 600) / 600


@pytest.mark.parametrize('communities', [False, True])
def test_asnu_wrapper_reproduces_mixing(toy, tmp_path, communities):
    sizes, B = aggregate(toy.graph, toy.group, toy.n_groups)
    gen = run_asnu(sizes, B, toy.group_labels, 7, reciprocity=1.0, transitivity=0.0,
                   bridge_probability=0.0, communities=communities, size_multiplier=1.0,
                   fully_connect=False, refine_swaps=20_000, workdir=tmp_path)
    assert gen.info['non_reciprocal_directed_edges'] == 0
    assert np.array_equal(np.bincount(gen.group, minlength=toy.n_groups), sizes)
    assert _same_mixing(gen, B)


def test_group_labels_are_strings_in_files(toy, tmp_path):
    from bench.truth import write_asnu_inputs
    sizes, B = aggregate(toy.graph, toy.group, toy.n_groups)
    pops, links = write_asnu_inputs(sizes, B, toy.group_labels, tmp_path)
    p, l_ = pd.read_csv(pops, dtype=str), pd.read_csv(links, dtype=str)
    assert len(p) == toy.n_groups
    assert l_['n'].astype(int).sum() == B.sum()
