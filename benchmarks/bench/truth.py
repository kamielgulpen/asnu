"""The known true network (a SynthPops population) and its aggregation.

A true network is aggregated into exactly what ASNU consumes:
  * group sizes             n_g
  * ordered contact counts  B[g, h] = #{(u, v) : u in g, v in h, {u, v} an edge}

For an undirected graph B is symmetric, off-diagonal B[g, h] equals the number
of edges between g and h, and the diagonal B[g, g] is twice the number of
edges inside g (each edge is counted once from each end). This is the
convention ASNU's budget uses (see asnu.core.refine).
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Truth:
    graph: nx.Graph                 # undirected, nodes 0..N-1
    group: np.ndarray               # (N,) group index per node
    group_labels: pd.DataFrame      # one row per group: age_band, sex
    layers: dict                    # layer name -> nx.Graph on the same nodes
    households: np.ndarray          # (N,) household id per node
    ages: np.ndarray                # (N,) age in years
    sexes: np.ndarray               # (N,) 0/1 as coded by SynthPops

    @property
    def n_groups(self):
        return len(self.group_labels)


def build_synthpops_truth(n_people, seed, layers, age_band_edges, use_sex):
    """Build a SynthPops population and return it as a Truth."""
    import synthpops as sp

    pop = sp.Pop(n=n_people, rand_seed=seed)
    popdict = pop.popdict
    N = len(popdict)
    assert sorted(popdict) == list(range(N)), "SynthPops uids are not 0..N-1"

    layer_graphs = {}
    for L in layers:
        g = nx.Graph()
        g.add_nodes_from(range(N))
        for u, person in popdict.items():
            for v in person['contacts'][L]:
                assert u in popdict[v]['contacts'][L], f"asymmetric {L} contact {u}-{v}"
                if u != v:
                    g.add_edge(u, int(v))
        layer_graphs[L] = g

    union = nx.Graph()
    union.add_nodes_from(range(N))
    for g in layer_graphs.values():
        union.add_edges_from(g.edges())

    ages = np.array([popdict[u]['age'] for u in range(N)], dtype=np.int64)
    sexes = np.array([popdict[u]['sex'] for u in range(N)], dtype=np.int64)
    hh = np.array([popdict[u]['hhid'] for u in range(N)], dtype=np.int64)
    assert (hh >= 0).all()

    group, labels = assign_groups(ages, sexes, age_band_edges, use_sex)
    return Truth(union, group, labels, layer_graphs, hh, ages, sexes)


def assign_groups(ages, sexes, age_band_edges, use_sex):
    """Map each person to an (age band, sex) group index.

    Only groups that contain at least one person are kept, so every group has
    n_g > 0.
    """
    edges = np.asarray(age_band_edges)
    assert edges[0] == 0 and np.all(np.diff(edges) > 0)
    assert ages.min() >= 0
    band = np.searchsorted(edges, ages, side='right') - 1
    band_names = [f"{edges[i]}-{edges[i + 1] - 1}" for i in range(len(edges) - 1)]
    band_names.append(f"{edges[-1]}+")

    key = band * 2 + sexes if use_sex else band
    present, group = np.unique(key, return_inverse=True)
    rows = []
    for k in present:
        b = k // 2 if use_sex else k
        row = {'age_band': band_names[b]}
        if use_sex:
            row['sex'] = str(k % 2)
        rows.append(row)
    return group.astype(np.int64), pd.DataFrame(rows)


def aggregate(graph, group, n_groups):
    """Group sizes (n_groups,) and ordered contact counts (n_groups, n_groups)."""
    sizes = np.bincount(group, minlength=n_groups).astype(np.int64)
    B = np.zeros((n_groups, n_groups), dtype=np.int64)
    if graph.number_of_edges():
        e = np.array(graph.edges(), dtype=np.int64)
        gu, gv = group[e[:, 0]], group[e[:, 1]]
        np.add.at(B, (gu, gv), 1)
        np.add.at(B, (gv, gu), 1)
    assert (B == B.T).all()
    assert B.sum() == 2 * graph.number_of_edges()
    return sizes, B


def write_asnu_inputs(sizes, B, labels, directory):
    """Write ASNU's population and contacts files; return their paths.

    All group labels are written as strings so the two files cannot disagree
    on dtype.
    """
    directory.mkdir(parents=True, exist_ok=True)
    cols = list(labels.columns)
    pops = labels.astype(str).copy()
    pops['n'] = sizes
    rows = []
    G = len(labels)
    for g in range(G):
        for h in range(G):
            if B[g, h] == 0:
                continue
            row = {f'{c}_src': str(labels.iloc[g][c]) for c in cols}
            row.update({f'{c}_dst': str(labels.iloc[h][c]) for c in cols})
            row['n'] = int(B[g, h])
            rows.append(row)
    pops_path = directory / 'population.csv'
    links_path = directory / 'contacts.csv'
    pops.to_csv(pops_path, index=False)
    pd.DataFrame(rows).to_csv(links_path, index=False)
    return pops_path, links_path
