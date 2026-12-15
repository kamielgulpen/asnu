"""Network generators compared in the benchmark.

Every generator receives the same aggregated input (group of each node,
group sizes, ordered contact counts B) and returns an undirected simple
graph on nodes 0..N-1 together with the group of each node. Generators
marked ORACLE additionally read information from the true network that ASNU
does not get; they are reference points, not fair competitors.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

import asnu
from bench.truth import aggregate, build_synthpops_truth, write_asnu_inputs


@dataclass(frozen=True)
class Generated:
    graph: nx.Graph
    group: np.ndarray       # (N,) group index per node
    info: dict              # generator-specific diagnostics


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _empty_graph(N):
    g = nx.Graph()
    g.add_nodes_from(range(N))
    return g


def _block_edge_counts(B):
    """Undirected edges per unordered block pair g <= h, from ordered counts."""
    G = B.shape[0]
    assert (np.diag(B) % 2 == 0).all(), "diagonal of B must be even (2 x edges inside g)"
    E = {}
    for g in range(G):
        for h in range(g, G):
            e = B[g, g] // 2 if g == h else B[g, h]
            if e:
                E[(g, h)] = int(e)
    return E


def _members(group, n_groups):
    order = np.argsort(group, kind='stable')
    bounds = np.searchsorted(group[order], np.arange(n_groups + 1))
    return [order[bounds[g]:bounds[g + 1]] for g in range(n_groups)]


# --------------------------------------------------------------------------
# classic generators
# --------------------------------------------------------------------------

def erdos_renyi(group, B, rng):
    """G(N, M) with M equal to the true edge count. Ignores groups."""
    N = len(group)
    M = int(B.sum() // 2)
    g = nx.gnm_random_graph(N, M, seed=int(rng.integers(2 ** 31)))
    return Generated(g, group, {})


def sbm_exact(group, B, rng):
    """Microcanonical SBM: exactly B's edge count in every block pair, placed
    uniformly at random among the possible node pairs of that block pair."""
    N = len(group)
    members = _members(group, B.shape[0])
    edges = []
    for (g, h), e in _block_edge_counts(B).items():
        mg, mh = members[g], members[h]
        if g == h:
            n = len(mg)
            P = n * (n - 1) // 2
            assert e <= P, f"block ({g},{g}) wants {e} edges, only {P} pairs exist"
            iu, ju = np.triu_indices(n, 1)
            pick = rng.choice(P, size=e, replace=False)
            edges.append(np.column_stack([mg[iu[pick]], mg[ju[pick]]]))
        else:
            P = len(mg) * len(mh)
            assert e <= P, f"block ({g},{h}) wants {e} edges, only {P} pairs exist"
            pick = rng.choice(P, size=e, replace=False)
            edges.append(np.column_stack([mg[pick // len(mh)], mh[pick % len(mh)]]))
    graph = _empty_graph(N)
    for arr in edges:
        graph.add_edges_from(arr.tolist())
    assert graph.number_of_edges() == B.sum() // 2
    return Generated(graph, group, {})


def dcsbm(group, B, theta, rng, max_rounds=1000):
    """Degree-corrected SBM (Karrer & Newman 2011), simple-graph version.

    In each block pair exactly B's edge count is placed; endpoints are drawn
    with probability proportional to theta within their group. Self-loops and
    repeated pairs are rejected and redrawn, so this samples the DC-SBM
    conditioned on a simple graph (Karrer & Newman allow multi-edges).
    """
    N = len(group)
    assert theta.shape == (N,) and (theta >= 0).all()
    members = _members(group, B.shape[0])
    graph = _empty_graph(N)
    for (g, h), e in _block_edge_counts(B).items():
        mg, mh = members[g], members[h]
        pg = theta[mg] / theta[mg].sum()
        ph = theta[mh] / theta[mh].sum()
        placed = set()
        for _ in range(max_rounds):
            need = e - len(placed)
            if need == 0:
                break
            u = rng.choice(mg, size=2 * need, p=pg)
            v = rng.choice(mh, size=2 * need, p=ph)
            for a, b in zip(u.tolist(), v.tolist()):
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                if key in placed:
                    continue
                placed.add(key)
                if len(placed) == e:
                    break
        assert len(placed) == e, (
            f"DC-SBM could not place {e} distinct edges in block ({g},{h}) "
            f"after {max_rounds} rounds")
        graph.add_edges_from(placed)
    return Generated(graph, group, {})


def dcsbm_assumed(group, B, rng, lognormal_sigma):
    """DC-SBM with ASSUMED lognormal propensities (no degree data)."""
    theta = rng.lognormal(mean=0.0, sigma=lognormal_sigma, size=len(group))
    return dcsbm(group, B, theta, rng)


def dcsbm_oracle(group, B, rng, true_degree):
    """DC-SBM with the TRUE degree of each node as its propensity (ORACLE)."""
    return dcsbm(group, B, true_degree.astype(float), rng)


def households_oracle(group, B, rng, household_graph):
    """True household edges, then an exact SBM for the remaining contacts (ORACLE).

    This is the two-level mixing model (Ball, Mollison & Scalia-Tomba 1997)
    given the true household partition: it is the best case for a generator
    that knows households and nothing else.
    """
    _, B_h = aggregate(household_graph, group, B.shape[0])
    B_rest = B - B_h
    assert (B_rest >= 0).all()
    rest = sbm_exact(group, B_rest, rng).graph
    graph = _empty_graph(len(group))
    graph.add_edges_from(household_graph.edges())
    # Overlap with household edges is possible; redraw would bias the SBM, so
    # it is recorded instead.
    overlap = sum(1 for u, v in rest.edges() if graph.has_edge(u, v))
    graph.add_edges_from(rest.edges())
    return Generated(graph, group, {'household_sbm_overlap': overlap})


def bter_oracle(group, true_graph, rng):
    """Simplified BTER (Seshadhri, Kolda & Pinar 2012) from the TRUE degree
    sequence and clustering-by-degree (ORACLE). Ignores groups.

    Phase 1: nodes of degree >= 2, sorted by degree, are cut into consecutive
    affinity blocks of size d+1 (d = degree of the block's first node). Each
    block is an Erdos-Renyi graph with p = c_d^(1/3), where c_d is the mean
    local clustering of true degree-d nodes.
    Phase 2: the remaining (excess) degree is placed with a Chung-Lu model;
    self-loops and duplicates are dropped, as in the original.
    """
    N = len(group)
    deg = np.array([true_graph.degree(i) for i in range(N)], dtype=np.int64)
    clust = nx.clustering(true_graph)
    c_by_deg = {}
    for d in np.unique(deg):
        nodes = np.flatnonzero(deg == d)
        c_by_deg[int(d)] = float(np.mean([clust[i] for i in nodes]))
    graph, n_blocks = bter_from_stats(deg, c_by_deg, rng)
    return Generated(graph, group, {'bter_blocks': n_blocks})


def bter_from_stats(deg, c_by_deg, rng):
    """BTER from a degree sequence and mean clustering by degree (see
    bter_oracle). Returns (graph, number of affinity blocks)."""
    N = len(deg)
    graph = _empty_graph(N)
    excess = deg.astype(float).copy()
    order = np.flatnonzero(deg >= 2)
    order = order[np.argsort(deg[order], kind='stable')]
    perm = rng.permutation(len(order))      # random tie-breaking within degree
    order = order[np.lexsort((perm, deg[order]))]
    i = 0
    n_blocks = 0
    while i < len(order):
        d = int(deg[order[i]])
        block = order[i:i + d + 1]
        i += d + 1
        n_blocks += 1
        p = c_by_deg[d] ** (1.0 / 3.0)
        for a in range(len(block)):
            for b in range(a + 1, len(block)):
                if rng.random() < p:
                    graph.add_edge(int(block[a]), int(block[b]))
        excess[block] = np.maximum(0.0, deg[block] - p * (len(block) - 1))

    m2 = int(round(excess.sum() / 2))
    if m2 > 0:
        w = excess / excess.sum()
        u = rng.choice(N, size=m2, p=w)
        v = rng.choice(N, size=m2, p=w)
        for a, b in zip(u.tolist(), v.tolist()):
            if a != b:
                graph.add_edge(a, b)
    return graph, n_blocks


# --------------------------------------------------------------------------
# ASNU
# --------------------------------------------------------------------------

def _asnu_group_array(G, labels):
    """Group index of every ASNU node, matched by its attributes."""
    cols = list(labels.columns)
    key_to_group = {tuple(str(labels.iloc[g][c]) for c in cols): g
                    for g in range(len(labels))}
    N = G.graph.number_of_nodes()
    assert sorted(G.graph.nodes()) == list(range(N))
    return np.array([key_to_group[tuple(str(G.graph.nodes[n][c]) for c in cols)]
                     for n in range(N)], dtype=np.int64)


def _asnu_undirected(G):
    d = G.graph
    non_recip = sum(1 for u, v in d.edges() if not d.has_edge(v, u))
    und = nx.Graph()
    und.add_nodes_from(d.nodes())
    und.add_edges_from(d.edges())
    return und, non_recip


def asnu_communities(sizes, B, labels, seed, *, size_multiplier, refine_swaps, workdir,
                     n_communities=None, size_counts=None, count_weight=None):
    """Stage 1: write ASNU's inputs and build a community partition.

    The mean community size is `size_multiplier` times the README rule
    t = 1 + sum(B)/N, so C = N / t, unless `n_communities` is given (then
    size_multiplier must be None). `size_counts` ({size: number of
    communities}) and `count_weight` are passed to create_communities to
    target a community-size distribution. Returns
    (pops, links, community_file, info).
    """
    workdir = Path(workdir)
    pops, links = write_asnu_inputs(sizes, B, labels, workdir / 'in')
    N = int(sizes.sum())
    if n_communities is None:
        t = size_multiplier * (1.0 + B.sum() / N)
    else:
        assert size_multiplier is None
        t = N / n_communities
    assert t >= 1.0, f"mean community size {t} < 1"
    assert (size_counts is None) == (count_weight is None)
    community_file, loss = asnu.create_communities(
        str(pops), str(links), scale=1.0, fraction_of_communities=1.0 / t,
        output_path=str(workdir / 'communities.json'), refine_swaps=refine_swaps,
        verbose=False, seed=seed, base_path=str(workdir / 'cdata'),
        size_counts=size_counts, count_weight=count_weight)
    return pops, links, community_file, {'mean_community_size_target': t, 'refine_loss': loss}


def asnu_edges(pops, links, labels, seed, *, reciprocity, transitivity, bridge_probability,
               community_file, fully_connect, workdir):
    """Stage 2: place edges with ASNU, optionally on an existing partition."""
    G = asnu.generate(
        str(pops), str(links), scale=1.0, reciprocity=reciprocity,
        transitivity=transitivity, community_file=community_file,
        bridge_probability=bridge_probability,
        fully_connect_communities=fully_connect, verbose=False, seed=seed,
        base_path=str(Path(workdir) / 'out'))
    graph, non_recip = _asnu_undirected(G)
    return Generated(graph, _asnu_group_array(G, labels),
                     {'non_reciprocal_directed_edges': non_recip})


def run_asnu(sizes, B, labels, seed, *, reciprocity, transitivity, bridge_probability,
             communities, size_multiplier, fully_connect, refine_swaps, workdir):
    """Run both ASNU stages on (sizes, B) and return an undirected Generated graph.

    communities=False uses no community file (size_multiplier is then unused).
    """
    workdir = Path(workdir)
    info = {}
    if communities:
        pops, links, community_file, info = asnu_communities(
            sizes, B, labels, seed, size_multiplier=size_multiplier,
            refine_swaps=refine_swaps, workdir=workdir)
    else:
        pops, links = write_asnu_inputs(sizes, B, labels, workdir / 'in')
        community_file = None
    gen = asnu_edges(pops, links, labels, seed, reciprocity=reciprocity,
                     transitivity=transitivity, bridge_probability=bridge_probability,
                     community_file=community_file, fully_connect=fully_connect,
                     workdir=workdir)
    return Generated(gen.graph, gen.group, {**info, **gen.info})


def asnu_layered(truth, seed, *, reciprocity, refine_swaps, workdir):
    """ASNU run once per layer from that layer's own contact matrix, then the
    layers are combined. Node numbering is identical across layers because the
    population file is identical."""
    union, group, info = None, None, {}
    for i, (L, layer) in enumerate(sorted(truth.layers.items())):
        sizes, B = aggregate(layer, truth.group, truth.n_groups)
        gen = run_asnu(sizes, B, truth.group_labels, seed + 7919 * (i + 1),
                       reciprocity=reciprocity, transitivity=0.0, bridge_probability=0.0,
                       communities=True, size_multiplier=1.0,
                       fully_connect=False, refine_swaps=refine_swaps,
                       workdir=Path(workdir) / L)
        if union is None:
            union, group = gen.graph.copy(), gen.group
        else:
            assert (gen.group == group).all()
            union.add_edges_from(gen.graph.edges())
        info[f'{L}_refine_loss'] = gen.info['refine_loss']
    return Generated(union, group, info)


# --------------------------------------------------------------------------
# mixing-preserving rewiring
# --------------------------------------------------------------------------

def rewire_preserving_mixing(gen, swaps_per_edge, rng):
    """Double-edge swaps that keep every node's degree and the group-pair
    edge counts: (a-b, c-d) -> (a-d, c-b) only when b and d are in the same
    group. Removes clustering and community structure, keeps everything the
    contact matrix and degree sequence determine."""
    edges = np.array(gen.graph.edges(), dtype=np.int64)
    M = len(edges)
    edge_set = {(min(u, v), max(u, v)) for u, v in edges.tolist()}
    # stubs: (edge index, side); grouped by the group of the node they hold
    stub_group = gen.group[edges.reshape(-1)]
    stubs_by_group = [np.flatnonzero(stub_group == g) for g in range(gen.group.max() + 1)]
    attempts = int(swaps_per_edge * M)
    s1_all = rng.integers(0, 2 * M, size=attempts)
    u_all = rng.random(attempts)
    accepted = 0
    flat = edges.reshape(-1)          # view: flat[2*e + side]
    for s1, r in zip(s1_all.tolist(), u_all.tolist()):
        pool = stubs_by_group[stub_group[s1]]
        s2 = int(pool[int(r * len(pool))])
        e1, e2 = s1 // 2, s2 // 2
        if e1 == e2:
            continue
        b, a = flat[s1], flat[s1 ^ 1]
        d, c = flat[s2], flat[s2 ^ 1]
        if a == d or c == b:
            continue
        n1 = (min(a, d), max(a, d))
        n2 = (min(c, b), max(c, b))
        if n1 in edge_set or n2 in edge_set or n1 == n2:
            continue
        edge_set.discard((min(a, b), max(a, b)))
        edge_set.discard((min(c, d), max(c, d)))
        edge_set.add(n1)
        edge_set.add(n2)
        flat[s1], flat[s2] = d, b
        accepted += 1
    graph = _empty_graph(len(gen.group))
    graph.add_edges_from(edge_set)
    assert graph.number_of_edges() == M
    return Generated(graph, gen.group, {'swaps_accepted': accepted,
                                        'swaps_attempted': attempts})


# --------------------------------------------------------------------------
# dispatch
# --------------------------------------------------------------------------

def generate(name, truth, cfg, seed, workdir_root):
    """Build one realisation of generator `name` for this truth."""
    rng = np.random.default_rng(seed)
    group = truth.group
    sizes, B = aggregate(truth.graph, group, truth.n_groups)
    acfg = cfg['generators']['asnu']
    asnu_seed = int(rng.integers(2 ** 31 - 1))
    workdir = tempfile.mkdtemp(dir=workdir_root)

    if name == 'synthpops_resample':
        t = cfg['truth']
        other = build_synthpops_truth(t['n_people'], seed, t['layers'],
                                      cfg['groups']['age_band_edges'], cfg['groups']['use_sex'])
        return Generated(other.graph, other.group, {})
    if name == 'er':
        return erdos_renyi(group, B, rng)
    if name == 'sbm':
        return sbm_exact(group, B, rng)
    if name == 'dcsbm_assumed':
        return dcsbm_assumed(group, B, rng, cfg['generators']['dcsbm_assumed']['lognormal_sigma'])
    if name == 'dcsbm_oracle':
        deg = np.array([truth.graph.degree(i) for i in range(len(group))])
        return dcsbm_oracle(group, B, rng, deg)
    if name == 'households_oracle':
        return households_oracle(group, B, rng, truth.layers['H'])
    if name == 'bter_oracle':
        return bter_oracle(group, truth.graph, rng)
    if name in ('asnu_flat', 'asnu_comm', 'asnu_comm_t', 'asnu_cliques', 'rewired_asnu_comm'):
        variant = {
            'asnu_flat': dict(transitivity=0.0, communities=False, fully_connect=False),
            'asnu_comm': dict(transitivity=0.0, communities=True, fully_connect=False),
            'asnu_comm_t': dict(transitivity=acfg['transitivity'], communities=True,
                                fully_connect=False),
            'asnu_cliques': dict(transitivity=0.0, communities=True, fully_connect=True),
            'rewired_asnu_comm': dict(transitivity=0.0, communities=True, fully_connect=False),
        }[name]
        gen = run_asnu(sizes, B, truth.group_labels, asnu_seed,
                       reciprocity=acfg['reciprocity'], refine_swaps=acfg['refine_swaps'],
                       bridge_probability=0.0, size_multiplier=1.0,
                       workdir=workdir, **variant)
        if name == 'rewired_asnu_comm':
            rew = rewire_preserving_mixing(gen, cfg['generators']['rewire']['swaps_per_edge'], rng)
            return Generated(rew.graph, rew.group, {**gen.info, **rew.info})
        return gen
    if name == 'asnu_calibrated':
        c = cfg['generators']['asnu_calibrated']
        return run_asnu(sizes, B, truth.group_labels, asnu_seed,
                        reciprocity=acfg['reciprocity'], transitivity=c['transitivity'],
                        bridge_probability=c['bridge_probability'], communities=True,
                        size_multiplier=c['size_multiplier'], fully_connect=False,
                        refine_swaps=acfg['refine_swaps'], workdir=workdir)
    if name == 'asnu_layered':
        return asnu_layered(truth, asnu_seed, reciprocity=acfg['reciprocity'],
                            refine_swaps=acfg['refine_swaps'], workdir=workdir)
    raise ValueError(f"unknown generator {name!r}")
