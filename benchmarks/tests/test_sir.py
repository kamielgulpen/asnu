"""Validation of the SIR simulator and mean field against known results."""

import networkx as nx
import numpy as np
import pytest

from bench.sir import (beta_for_transmissibility, configuration_threshold,
                       meanfield_attack_rates, simulate, transmissibility)


@pytest.mark.parametrize('T', [0.05, 0.3, 0.9])
@pytest.mark.parametrize('gamma', [0.1, 0.5, 1.0])
def test_beta_inverse(T, gamma):
    assert transmissibility(beta_for_transmissibility(T, gamma), gamma) == pytest.approx(T)


def test_transmissibility_by_simulation():
    """Two connected nodes, one seeded: P(the other is ever infected) = T."""
    beta, gamma = 0.15, 0.3
    runs = 200_000
    two = nx.Graph([(0, 1)])
    out = simulate(two, np.zeros(2, dtype=np.int64), 1, beta, gamma, 1, runs, 10_000, seed=1)
    T = transmissibility(beta, gamma)
    hits = (out['final_size'] == 1.0).sum()
    se = np.sqrt(T * (1 - T) / runs)
    assert abs(hits / runs - T) < 4 * se


def test_er_attack_rate_matches_percolation():
    """Large ER graph, mean degree c: major-outbreak attack rate z solves
    z = 1 - exp(-c T z)."""
    N, c = 20000, 8.0
    g = nx.fast_gnp_random_graph(N, c / (N - 1), seed=3)
    T, gamma = 0.3, 0.25
    z = meanfield_attack_rates(np.array([N]), np.array([[N * c]]), T)[0]
    out = simulate(g, np.zeros(N, dtype=np.int64), 1,
                   beta_for_transmissibility(T, gamma), gamma, 5, 40, 10_000, seed=4)
    major = out['final_size'][out['final_size'] > 0.1]
    assert len(major) > 30
    assert major.mean() == pytest.approx(z, abs=0.01)


def test_sbm_attack_rates_match_multigroup_meanfield():
    """Two-group SBM: per-group attack rates match the multi-group final-size
    relation."""
    from bench.generators import sbm_exact
    sizes = np.array([8000, 12000])
    B = np.zeros((2, 2), dtype=np.int64)
    B[0, 0] = int(sizes[0] * 6.0) // 2 * 2
    B[0, 1] = B[1, 0] = int(sizes[0] * 1.0)
    B[1, 1] = int(sizes[1] * 3.0) // 2 * 2
    group = np.repeat([0, 1], sizes)
    gen = sbm_exact(group, B, np.random.default_rng(0))
    T, gamma = 0.35, 0.3
    z = meanfield_attack_rates(sizes, B, T)
    out = simulate(gen.graph, group, 2, beta_for_transmissibility(T, gamma), gamma,
                   5, 40, 10_000, seed=5)
    major = out['final_size'] > 0.1
    assert major.sum() > 30
    np.testing.assert_allclose(out['attack_by_group'][major].mean(axis=0), z, atol=0.015)


def test_below_threshold_no_major_outbreaks():
    N, c = 20000, 4.0
    g = nx.fast_gnp_random_graph(N, c / (N - 1), seed=7)
    T = 0.5 * configuration_threshold([d for _, d in g.degree()])
    out = simulate(g, np.zeros(N, dtype=np.int64), 1,
                   beta_for_transmissibility(T, 0.3), 0.3, 1, 300, 10_000, seed=8)
    assert out['final_size'].max() < 0.01


def test_meanfield_zero_below_threshold():
    z = meanfield_attack_rates(np.array([100]), np.array([[400]]), T=0.2)  # cT = 0.8
    assert z[0] < 1e-6


def test_simulate_is_reproducible():
    g = nx.fast_gnp_random_graph(2000, 0.004, seed=1)
    grp = np.zeros(2000, dtype=np.int64)
    a = simulate(g, grp, 1, 0.2, 0.3, 1, 20, 10_000, seed=11)
    b = simulate(g, grp, 1, 0.2, 0.3, 1, 20, 10_000, seed=11)
    np.testing.assert_array_equal(a['final_size'], b['final_size'])


def test_weighted_equals_unweighted_for_uniform_beta():
    """Same seed, every edge at the same beta: identical runs."""
    from bench.sir import simulate_weighted
    g = nx.fast_gnp_random_graph(3000, 0.003, seed=2)
    grp = np.zeros(3000, dtype=np.int64)
    a = simulate(g, grp, 1, 0.2, 0.3, 1, 30, 10_000, seed=21)
    e = np.array(g.edges())
    b = simulate_weighted(3000, e, np.full(len(e), 0.2), grp, 1, 0.3, 1, 30, 10_000, seed=21)
    for k in ('final_size', 'peak_prev', 'peak_time'):
        np.testing.assert_array_equal(a[k], b[k])


def test_multiplex_edge_betas_combine_independently():
    from bench.sir import multiplex_edge_betas
    A = nx.Graph([(0, 1), (1, 2)])
    B = nx.Graph([(1, 0), (2, 3)])
    edges, beta = multiplex_edge_betas({'A': A, 'B': B}, {'A': 0.5, 'B': 0.2})
    got = {tuple(e): b for e, b in zip(edges.tolist(), beta)}
    assert got[(0, 1)] == pytest.approx(1 - 0.5 * 0.8)
    assert got[(1, 2)] == pytest.approx(0.5)
    assert got[(2, 3)] == pytest.approx(0.2)
