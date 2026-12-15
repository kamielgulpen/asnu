"""One scaling measurement in a fresh process (the driver reads peak memory).

    python worker.py <spec.json> <out.json>

spec keys: method ('asnu' | 'sbm' | 'bter'), workdir, seed, and
  asnu: pops, links, scale, size_multiplier, bridge_probability,
        transitivity, reciprocity, swaps_per_node
  sbm:  sizes_npy, B_npy, scale
  bter: degrees_npy, clustering_json, scale
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sampled_clustering(adj_sets, rng, k=2000):
    """Average local clustering over a uniform node sample (exact per node)."""
    N = len(adj_sets)
    nodes = rng.choice(N, size=min(k, N), replace=False)
    vals = []
    for u in nodes.tolist():
        nb = list(adj_sets[u])
        d = len(nb)
        if d < 2:
            vals.append(0.0)
            continue
        links = sum(1 for i in range(d) for j in range(i + 1, d) if nb[j] in adj_sets[nb[i]])
        vals.append(2.0 * links / (d * (d - 1)))
    return float(np.mean(vals))


def run_asnu(spec):
    import asnu
    wd = Path(spec['workdir'])
    t0 = time.perf_counter()
    # README rule at the scaled size: t = 1 + sum(B)/N (both scale linearly,
    # so t does not depend on scale)
    import pandas as pd
    N0 = pd.read_csv(spec['pops'])['n'].sum()
    B0 = pd.read_csv(spec['links'])['n'].sum()
    t = spec['size_multiplier'] * (1.0 + B0 / N0)
    N = int(spec['scale'] * N0)
    cfile, loss = asnu.create_communities(
        spec['pops'], spec['links'], scale=spec['scale'], fraction_of_communities=1.0 / t,
        output_path=str(wd / 'communities.json'),
        refine_swaps=int(spec['swaps_per_node'] * N), verbose=False, seed=spec['seed'],
        base_path=str(wd / 'cdata'))
    t_comm = time.perf_counter() - t0
    t0 = time.perf_counter()
    G = asnu.generate(
        spec['pops'], spec['links'], scale=spec['scale'], reciprocity=spec['reciprocity'],
        transitivity=spec['transitivity'], bridge_probability=spec['bridge_probability'],
        community_file=cfile, verbose=False, seed=spec['seed'], base_path=str(wd / 'out'))
    t_edges = time.perf_counter() - t0
    d = G.graph
    adj = [set() for _ in range(d.number_of_nodes())]
    for u, v in d.edges():
        adj[u].add(v)
        adj[v].add(u)
    req = sum(G.maximum_num_links.values())
    return {'N': d.number_of_nodes(), 'directed_edges': d.number_of_edges(),
            'budget_fulfilled': d.number_of_edges() / req,
            'stage1_seconds': t_comm, 'stage2_seconds': t_edges,
            'total_seconds': t_comm + t_edges,
            'avg_clustering_sampled': sampled_clustering(adj, np.random.default_rng(0))}


def run_sbm(spec):
    from bench.generators import sbm_exact
    k = spec['scale']
    sizes = np.load(spec['sizes_npy']) * k
    B = np.load(spec['B_npy']) * k
    group = np.repeat(np.arange(len(sizes)), sizes)
    t0 = time.perf_counter()
    gen = sbm_exact(group, B, np.random.default_rng(spec['seed']))
    return {'N': len(group), 'edges': gen.graph.number_of_edges(),
            'total_seconds': time.perf_counter() - t0}


def run_bter(spec):
    import networkx as nx
    from bench.generators import bter_from_stats
    k = spec['scale']
    deg = np.tile(np.load(spec['degrees_npy']), k)
    c_by_deg = {int(a): b for a, b in json.loads(Path(spec['clustering_json']).read_text()).items()}
    t0 = time.perf_counter()
    graph, _ = bter_from_stats(deg, c_by_deg, np.random.default_rng(spec['seed']))
    secs = time.perf_counter() - t0
    del nx
    return {'N': len(deg), 'edges': graph.number_of_edges(), 'total_seconds': secs}


def main(spec_path, out_path):
    spec = json.loads(Path(spec_path).read_text())
    fn = {'asnu': run_asnu, 'sbm': run_sbm, 'bter': run_bter}[spec['method']]
    res = fn(spec)
    Path(out_path).write_text(json.dumps(res))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
