"""Layer-by-layer analysis: rebuild each truth layer (H, S, W) on its own.

    python layers.py config.toml results/<name>

For truth seed [layers].truth_seed and each layer, the layer is aggregated
into its own contact matrix and rebuilt by:
  sbm, dcsbm_oracle (true layer degrees), bter_oracle (true layer degrees
  and clustering-by-degree), the ASNU grid of [calibration] (size multiplier
  x bridge_probability x transitivity), ASNU cliques per size multiplier, and,
  for households only, `asnu_census`: fully connected communities whose
  number and size distribution are the true household sizes (census data).

Structure only, no epidemics. Each layer is then calibrated separately to
its own average clustering with the rule in [calibration].

Writes layer_grid.csv, layer_truth.csv, layer_calibrated.toml, config.toml,
environment.txt.
"""

import collections
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
import time
import tomllib
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

sys.path.insert(0, str(Path(__file__).parent))

from bench.generators import (asnu_communities, asnu_edges, bter_oracle, dcsbm_oracle,  # noqa: E402
                              sbm_exact)
from bench.metrics import distance_to_truth, structure  # noqa: E402
from bench.truth import aggregate  # noqa: E402
from run import child_seed, environment, get_truth  # noqa: E402

LAYER_INDEX = {'H': 1, 'S': 2, 'W': 3}


def component_sizes(graph):
    """Sizes of connected components with at least one edge."""
    return np.array([len(c) for c in nx.connected_components(graph) if len(c) > 1])


def layer_metrics(graph, group, truth_layer, truth_group, n_groups, path_sources, rng):
    m = structure(graph, group, n_groups, path_sources, rng)
    m.update(distance_to_truth(graph, group, truth_layer, truth_group, n_groups))
    deg = np.array([graph.degree(i) for i in range(len(group))])
    active = deg > 0
    clust = nx.clustering(graph)
    m['frac_active'] = float(active.mean())
    m['mean_degree_active'] = float(deg[active].mean()) if active.any() else 0.0
    m['clustering_active'] = float(np.mean([clust[i] for i in np.flatnonzero(active)])) \
        if active.any() else 0.0
    cs = component_sizes(graph)
    m['n_components_nontrivial'] = len(cs)
    m['component_size_w1'] = float(wasserstein_distance(cs, component_sizes(truth_layer)))
    m['is_disjoint_cliques'] = all(
        graph.subgraph(c).number_of_edges() == len(c) * (len(c) - 1) // 2
        for c in nx.connected_components(graph))
    return m


def truth_and_layer(cfg_json, layer):
    cfg = json.loads(cfg_json)
    truth = get_truth(cfg_json, cfg['layers']['truth_seed'])
    return cfg, truth, truth.layers[layer]


def classic_unit(task):
    cfg_json, layer, name, r = task
    cfg, truth, tl = truth_and_layer(cfg_json, layer)
    _, B = aggregate(tl, truth.group, truth.n_groups)
    seed = child_seed(cfg['layers']['truth_seed'], 2000 + LAYER_INDEX[layer],
                      {'sbm': 1, 'dcsbm_oracle': 2, 'bter_oracle': 3}[name], r)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    if name == 'sbm':
        gen = sbm_exact(truth.group, B, rng)
    elif name == 'dcsbm_oracle':
        deg = np.array([tl.degree(i) for i in range(len(truth.group))])
        gen = dcsbm_oracle(truth.group, B, rng, deg)
    else:
        gen = bter_oracle(truth.group, tl, rng)
    secs = time.perf_counter() - t0
    row = {'layer': layer, 'generator': name, 'realisation': r, 'seconds': secs}
    row.update(layer_metrics(gen.graph, gen.group, tl, truth.group, truth.n_groups,
                             cfg['metrics']['path_length_sources'],
                             np.random.default_rng(child_seed(seed, 1))))
    return [row]


def asnu_unit(task):
    """One (layer, size multiplier or census, realisation): communities once,
    then every edge setting on top of them."""
    cfg_json, layer, mi, mult, r = task
    cfg, truth, tl = truth_and_layer(cfg_json, layer)
    c, a = cfg['calibration'], cfg['generators']['asnu']
    sizes, B = aggregate(tl, truth.group, truth.n_groups)
    rows = []
    census = mult == 'census'
    with tempfile.TemporaryDirectory() as wd:
        comm_seed = child_seed(cfg['layers']['truth_seed'], 2000 + LAYER_INDEX[layer], 100 + mi, r)
        kw = dict(size_multiplier=mult, n_communities=None, size_counts=None, count_weight=None)
        if census:
            hh_sizes = collections.Counter(np.bincount(truth.households).tolist())
            hh_sizes.pop(0, None)
            kw = dict(size_multiplier=None, n_communities=sum(hh_sizes.values()),
                      size_counts=dict(hh_sizes), count_weight=cfg['layers']['census_count_weight'])
        pops, links, cfile, cinfo = asnu_communities(
            sizes, B, truth.group_labels, comm_seed, refine_swaps=a['refine_swaps'],
            workdir=Path(wd) / 'c', **kw)
        settings = [('cliques', 0.0, 0.0, True)] if census else \
            [('grid', bp, tr, False) for bp in c['bridge_probability'] for tr in c['transitivity']] + \
            [('cliques', 0.0, 0.0, True)]
        for si, (kind, bp, tr, full) in enumerate(settings):
            seed = child_seed(comm_seed, si)
            t0 = time.perf_counter()
            gen = asnu_edges(pops, links, truth.group_labels, seed, reciprocity=a['reciprocity'],
                             transitivity=tr, bridge_probability=bp, community_file=cfile,
                             fully_connect=full, workdir=Path(wd) / f'e{si}')
            secs = time.perf_counter() - t0
            name = 'asnu_census' if census else ('asnu_cliques' if full else 'asnu')
            row = {'layer': layer, 'generator': name, 'realisation': r,
                   'size_multiplier': np.nan if census else mult,
                   'bridge_probability': bp, 'transitivity_param': tr, 'seconds': secs,
                   'refine_loss': cinfo['refine_loss']}
            metrics = layer_metrics(gen.graph, gen.group, tl, truth.group, truth.n_groups,
                                    cfg['metrics']['path_length_sources'],
                                    np.random.default_rng(child_seed(seed, 1)))
            assert not set(metrics) & set(row)
            row.update(metrics)
            rows.append(row)
    return rows


def main(config_path, out_dir):
    with open(config_path, 'rb') as fh:
        cfg = tomllib.load(fh)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(config_path, out / 'config.toml')
    (out / 'environment.txt').write_text(environment())
    cfg_json = json.dumps(cfg, sort_keys=True)
    lc, c = cfg['layers'], cfg['calibration']
    truth = get_truth(cfg_json, lc['truth_seed'])

    trows = []
    for L in lc['layers']:
        tl = truth.layers[L]
        rng = np.random.default_rng(child_seed(lc['truth_seed'], 3000 + LAYER_INDEX[L]))
        trows.append({'layer': L, 'generator': 'truth',
                      **layer_metrics(tl, truth.group, tl, truth.group, truth.n_groups,
                                      cfg['metrics']['path_length_sources'], rng)})
    pd.DataFrame(trows).to_csv(out / 'layer_truth.csv', index=False)

    tasks_c = [(cfg_json, L, n, r) for L in lc['layers']
               for n in ('sbm', 'dcsbm_oracle', 'bter_oracle') for r in range(lc['realisations'])]
    # A size multiplier is feasible for a layer only if the mean community
    # size t = m (1 + sum(B_L)/N) is at least 1. Infeasible points are
    # recorded, not silently dropped.
    mults = list(enumerate(c['size_multipliers']))
    feasible, skipped = [], []
    for L in lc['layers']:
        sizes_l, B_l = aggregate(truth.layers[L], truth.group, truth.n_groups)
        for mi, m in mults:
            t = m * (1.0 + B_l.sum() / sizes_l.sum())
            (feasible if t >= 1.0 else skipped).append((L, mi, m, t))
    pd.DataFrame(skipped, columns=['layer', 'mult_index', 'size_multiplier', 'mean_community_size']
                 ).to_csv(out / 'skipped.csv', index=False)
    tasks_a = [(cfg_json, L, mi, m, r) for L, mi, m, _ in feasible
               for r in range(lc['realisations'])]
    tasks_a += [(cfg_json, 'H', len(mults), 'census', r) for r in range(lc['realisations'])]
    rows = []
    t0 = time.perf_counter()
    with mp.get_context('fork').Pool(processes=mp.cpu_count()) as pool:
        jobs = [pool.apply_async(asnu_unit, (t,)) for t in tasks_a] + \
               [pool.apply_async(classic_unit, (t,)) for t in tasks_c]
        for i, j in enumerate(jobs):
            rows.extend(j.get())
            print(f'\r{i + 1}/{len(jobs)}  {time.perf_counter() - t0:6.0f}s', end='', flush=True)
    print()
    grid = pd.DataFrame(rows)
    grid.to_csv(out / 'layer_grid.csv', index=False)

    # per-layer calibration of the ASNU grid (not cliques/census), same rule
    lines = []
    keys = ['size_multiplier', 'bridge_probability', 'transitivity_param']
    truth_df = pd.DataFrame(trows).set_index('layer')
    for L in lc['layers']:
        g = grid[(grid.layer == L) & (grid.generator == 'asnu')]
        mean = g.groupby(keys, as_index=False)[c['target']].mean()
        target = truth_df.loc[L, c['target']]
        mean['abs_error'] = (mean[c['target']] - target).abs()
        mean['mult_dist'] = np.log(mean['size_multiplier']).abs()
        ranked = mean.sort_values(['abs_error', 'bridge_probability', 'transitivity_param', 'mult_dist'])
        best = ranked.iloc[0]
        n_ok = int((ranked['abs_error'] <= c['tolerance']).sum())
        lines += [f'# layer {L}: target {c["target"]} {target:.4f}, achieved {best[c["target"]]:.4f}; '
                  f'{n_ok} grid points within tolerance {c["tolerance"]}',
                  f'[generators.asnu_layered_calibrated.{L}]',
                  f'size_multiplier = {best["size_multiplier"]}',
                  f'bridge_probability = {best["bridge_probability"]}',
                  f'transitivity = {best["transitivity_param"]}', '']
    (out / 'layer_calibrated.toml').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
