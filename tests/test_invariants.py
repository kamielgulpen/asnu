"""Invariant and regression tests.

These check properties that must hold for every generated network, not just
that generation runs: per-pair edge counts stay within budget, the internal
bookkeeping agrees with the graph, the refiner's reported loss is the true
loss, and the parameters move the network in the documented direction.
"""

import collections
import json
import pathlib

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import asnu
from asnu.core.clone_communities import _estimate_cloned_loss
from asnu.core.refine import LOSS_L1, NAMES, refine_loss


# --------------------------------------------------------------------------
# fixtures and helpers
# --------------------------------------------------------------------------

@pytest.fixture(scope='module')
def heterogeneous(tmp_path_factory):
    """Six groups of unequal size with an asymmetric, uneven contact matrix."""
    d = tmp_path_factory.mktemp('het')
    rng = np.random.default_rng(0)
    groups = [(a, r) for a in 'abc' for r in 'xy']
    pops = pd.DataFrame([{'age': a, 'reg': r, 'n': int(rng.integers(100, 300))}
                         for a, r in groups])
    links = pd.DataFrame([
        {'age_src': a1, 'reg_src': r1, 'age_dst': a2, 'reg_dst': r2,
         'n': int(rng.integers(20, 400))}
        for a1, r1 in groups for a2, r2 in groups])
    pops.to_csv(d / 'p.csv', index=False)
    links.to_csv(d / 'l.csv', index=False)
    return str(d / 'p.csv'), str(d / 'l.csv'), d


@pytest.fixture(scope='module')
def symmetric(tmp_path_factory):
    """Two groups with a symmetric contact matrix."""
    d = tmp_path_factory.mktemp('sym')
    pd.DataFrame([{'g': x, 'n': 300} for x in 'ab']).to_csv(d / 'p.csv', index=False)
    pd.DataFrame([{'g_src': a, 'g_dst': b, 'n': 400} for a in 'ab' for b in 'ab']
                 ).to_csv(d / 'l.csv', index=False)
    return str(d / 'p.csv'), str(d / 'l.csv'), d


@pytest.fixture(scope='module')
def communities(heterogeneous):
    pops, links, d = heterogeneous
    path, _ = asnu.create_communities(
        pops, links, scale=1.0, fraction_of_communities=0.02,
        output_path=str(d / 'c.json'), refine_swaps=20_000,
        verbose=False, seed=1, base_path=str(d / 'cd'))
    return path


def pair_counts(G):
    """Edges per (src_group, dst_group), counted from the graph itself."""
    g = G.nodes_to_group
    return collections.Counter((g[u], g[v]) for u, v in G.graph.edges())


def reciprocity(G):
    E = G.graph.number_of_edges()
    return sum(G.graph.has_edge(v, u) for u, v in G.graph.edges()) / E


def clustering(G):
    return nx.average_clustering(G.graph.to_undirected())


def gen(pops, links, tmp_path, **kw):
    kw.setdefault('scale', 1.0)
    kw.setdefault('reciprocity', 0.0)
    kw.setdefault('transitivity', 0.0)
    kw.setdefault('seed', 1)
    return asnu.generate(pops, links, verbose=False,
                         base_path=str(tmp_path / 'out'), **kw)


# --------------------------------------------------------------------------
# budget and bookkeeping invariants
# --------------------------------------------------------------------------

SETTINGS = [
    dict(),
    dict(reciprocity=0.5),
    dict(reciprocity=1.0, transitivity=1.0),
    dict(transitivity=0.5, internal_transitivity=0.9, external_transitivity=0.1),
]


@pytest.mark.parametrize('use_communities', [False, True])
@pytest.mark.parametrize('kw', SETTINGS)
def test_budget_invariants(heterogeneous, communities, tmp_path, kw, use_communities):
    pops, links, _ = heterogeneous
    if use_communities:
        kw = dict(kw, community_file=communities, bridge_probability=0.2)
    G = gen(pops, links, tmp_path, **kw)
    counts = pair_counts(G)

    # bookkeeping agrees with the graph
    keys = set(counts) | {k for k, v in G.existing_num_links.items() if v}
    assert all(counts.get(k, 0) == G.existing_num_links.get(k, 0) for k in keys)
    # no pair exceeds its budget, and no pair outside the budget gets edges
    assert all(v <= G.maximum_num_links.get(k, 0) for k, v in counts.items())
    # simple directed graph
    assert nx.number_of_selfloops(G.graph) == 0
    # this input is feasible, so the fill pass meets every budget exactly
    assert G.graph.number_of_edges() == sum(G.maximum_num_links.values())


def test_budget_total_matches_scaled_input(heterogeneous, tmp_path):
    pops, links, _ = heterogeneous
    G = gen(pops, links, tmp_path, scale=0.5)
    total = pd.read_csv(links)['n'].sum()
    assert sum(G.maximum_num_links.values()) == int(0.5 * total)


def test_fully_connect_bookkeeping(heterogeneous, communities, tmp_path):
    """Regression: existing_num_links was not updated by fully_connect_communities."""
    pops, links, _ = heterogeneous
    G = gen(pops, links, tmp_path, community_file=communities,
            fully_connect_communities=True)
    counts = pair_counts(G)
    assert all(counts[k] == G.existing_num_links.get(k, 0) for k in counts)
    # each community is a complete directed graph: sum_c t_c (t_c - 1) edges
    sizes = collections.Counter(G.nodes_to_communities.values())
    assert G.graph.number_of_edges() == sum(t * (t - 1) for t in sizes.values())


def test_fully_connect_is_quiet(heterogeneous, communities, tmp_path, capsys):
    pops, links, _ = heterogeneous
    gen(pops, links, tmp_path, community_file=communities, fully_connect_communities=True)
    assert capsys.readouterr().out == ''


# --------------------------------------------------------------------------
# parameters move the network in the documented direction
# --------------------------------------------------------------------------

def test_full_reciprocity_on_symmetric_input(symmetric, tmp_path):
    pops, links, _ = symmetric
    G = gen(pops, links, tmp_path, reciprocity=1.0)
    assert reciprocity(G) == pytest.approx(1.0)


def test_reciprocity_is_monotone(heterogeneous, tmp_path):
    pops, links, _ = heterogeneous
    r = [reciprocity(gen(pops, links, tmp_path, reciprocity=p)) for p in (0.0, 0.5, 1.0)]
    assert r[0] < r[1] < r[2]


def test_transitivity_raises_clustering(heterogeneous, tmp_path):
    pops, links, _ = heterogeneous
    low = clustering(gen(pops, links, tmp_path, transitivity=0.0))
    high = clustering(gen(pops, links, tmp_path, transitivity=0.8))
    assert high > 3 * low


def test_communities_raise_clustering(heterogeneous, communities, tmp_path):
    pops, links, _ = heterogeneous
    flat = clustering(gen(pops, links, tmp_path))
    comm = clustering(gen(pops, links, tmp_path, community_file=communities))
    assert comm > 3 * flat


# --------------------------------------------------------------------------
# refinement kernel
# --------------------------------------------------------------------------

def _true_loss(assign, groups, budget, n_groups, K):
    comp = np.zeros((K, n_groups), dtype=np.int64)
    np.add.at(comp, (assign, groups), 1)
    A = comp.T @ comp
    A[np.diag_indices(n_groups)] -= comp.sum(axis=0)
    B = np.zeros((n_groups, n_groups), dtype=np.int64)
    for k, v in budget.items():
        B[k] = v
    return int(np.abs(A - B).sum())


@pytest.fixture(scope='module')
def refine_problem():
    rng = np.random.default_rng(3)
    N, G, K = 400, 4, 20
    groups = rng.integers(0, G, N)
    start = rng.integers(0, K, N)
    budget = {}
    for g in range(G):
        for h in range(g, G):
            budget[(g, h)] = budget[(h, g)] = int(rng.integers(0, 800))
    return groups, start, budget, G, K


@pytest.mark.parametrize('kind', sorted(NAMES))
@pytest.mark.parametrize('extras', [
    dict(),
    dict(size_weight=0.5, spread_weight=0.3, size_counts={5: 3, 30: 2}, count_weight=2.0),
])
def test_refine_reports_true_loss(refine_problem, kind, extras):
    """The kernel updates its loss incrementally; the result must equal a full recompute."""
    groups, start, budget, G, K = refine_problem
    assign, loss = refine_loss(start, groups, budget, G, K, 30_000, seed=5, kind=kind, **extras)
    assert loss == _true_loss(assign, groups, budget, G, K)
    assert assign.min() >= 0 and assign.max() < K


def test_refine_improves_l1(refine_problem):
    groups, start, budget, G, K = refine_problem
    assign, loss = refine_loss(start, groups, budget, G, K, 30_000, seed=5, kind=LOSS_L1)
    assert loss < _true_loss(start, groups, budget, G, K)


def test_refine_does_not_mutate_input(refine_problem):
    groups, start, budget, G, K = refine_problem
    before = start.copy()
    refine_loss(start, groups, budget, G, K, 1000, seed=5)
    assert np.array_equal(start, before)


def test_create_communities_reproducible(heterogeneous, tmp_path):
    pops, links, _ = heterogeneous
    out = []
    for name in 'ab':
        path, loss = asnu.create_communities(
            pops, links, scale=1.0, fraction_of_communities=0.02,
            output_path=str(tmp_path / f'{name}.json'), refine_swaps=5000,
            verbose=False, seed=9, base_path=str(tmp_path / name))
        with open(path, encoding='utf-8') as fh:
            out.append((json.load(fh)['nodes_to_communities'], loss))
    assert out[0] == out[1]


# --------------------------------------------------------------------------
# cloning
# --------------------------------------------------------------------------

def test_cloned_loss_diagonal_excludes_self_pairs():
    """Regression: the diagonal used n_g^2 instead of n_g (n_g - 1)."""
    sig = {0: {0: 3, 1: 2}}
    exact = {(0, 0): 6, (0, 1): 6, (1, 0): 6, (1, 1): 2}
    assert _estimate_cloned_loss(sig, 1, exact) == 0
    assert _estimate_cloned_loss(sig, 3, {k: 3 * v for k, v in exact.items()}) == 0


def test_clone_communities_assigns_every_node(heterogeneous, communities, tmp_path):
    pops, _, _ = heterogeneous
    small = asnu.generate(pops, heterogeneous[1], scale=1.0, reciprocity=0, transitivity=0,
                          community_file=communities, verbose=False, seed=1,
                          base_path=str(tmp_path / 'small'))
    rows = [{**attrs, 'community_id': small.nodes_to_communities[n]}
            for n, attrs in small.graph.nodes(data=True)]
    nodes_csv = tmp_path / 'nodes.csv'
    pd.DataFrame(rows).to_csv(nodes_csv, index=False)

    out, _ = asnu.clone_communities(str(nodes_csv), pops, scale_old=1.0, scale_new=3.0,
                                    output_path=str(tmp_path / 'clone.json'), verbose=False)
    with open(out, encoding='utf-8') as fh:
        data = json.load(fh)
    n_new = int(3.0 * pd.read_csv(pops)['n'].sum())
    assert sorted(int(k) for k in data['nodes_to_communities']) == list(range(n_new))

    big = asnu.generate(pops, heterogeneous[1], scale=3.0, reciprocity=0, transitivity=0,
                        community_file=out, verbose=False, seed=1,
                        base_path=str(tmp_path / 'big'))
    assert big.graph.number_of_edges() == sum(big.maximum_num_links.values())


# --------------------------------------------------------------------------
# input handling and file-system safety
# --------------------------------------------------------------------------

def test_accepts_pathlike_and_parquet(heterogeneous, tmp_path):
    pops, links, _ = heterogeneous
    pq_pops = tmp_path / 'P.PARQUET'
    pd.read_csv(pops).to_parquet(pq_pops)
    G = asnu.generate(pq_pops, pathlib.Path(links), scale=1.0, reciprocity=0,
                      transitivity=0, verbose=False, seed=1, base_path=tmp_path / 'o')
    assert G.graph.number_of_nodes() == pd.read_csv(pops)['n'].sum()


def test_unsupported_format(tmp_path):
    with pytest.raises(ValueError):
        asnu.core.read_file(tmp_path / 'x.txt')


def test_unmatched_link_rows_warn(symmetric, tmp_path):
    pops, links, _ = symmetric
    df = pd.read_csv(links)
    df.loc[0, 'g_src'] = 'typo'
    bad = tmp_path / 'bad.csv'
    df.to_csv(bad, index=False)
    with pytest.warns(UserWarning, match='match no group'):
        G = gen(pops, str(bad), tmp_path)
    assert sum(G.maximum_num_links.values()) == df['n'].sum() - df.loc[0, 'n']


def test_generate_keeps_other_files_in_base_path(symmetric, tmp_path):
    """Regression: generate() used to rmtree base_path."""
    pops, links, _ = symmetric
    out = tmp_path / 'out'
    out.mkdir()
    keep = out / 'notes.txt'
    keep.write_text('important')
    gen(pops, links, tmp_path)
    assert keep.read_text() == 'important'
    assert (out / 'graph.npz').exists()


@pytest.mark.parametrize('name', ['internal_transitivity', 'external_transitivity'])
@pytest.mark.parametrize('value', [-0.5, 1.5])
def test_side_transitivity_validated(symmetric, tmp_path, name, value):
    pops, links, _ = symmetric
    with pytest.raises(ValueError):
        gen(pops, links, tmp_path, **{name: value})
