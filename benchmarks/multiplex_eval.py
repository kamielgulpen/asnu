"""Held-out evaluation on the multiplex: layered generators, union generators,
and the within-group shuffle null, on truth seeds not used for calibration.

    python multiplex_eval.py config.toml results/<name>

Networks per truth seed ([multiplex].truth_seeds):
  truth                         the SynthPops multiplex (H, S, W)
  truth_shuffled                each layer relabelled within age x sex groups
                                ([multiplex].shuffles draws): same layers, no
                                cross-layer structure beyond groups
  layered generators            one network per layer from that layer's own
                                contact matrix, same node identities across
                                layers ([multiplex].layered)
  union generators              one network from the union's contact matrix
                                ([multiplex].union); no layers, so no
                                multiplex metrics and no layer-specific SIR

Epidemics: (a) equal transmissibility on the union, T = x T_c, as in step 2;
(b) layer-specific: households at [multiplex].household_T_ratio times the
other layers (assumption), multiplex networks only.

Writes networks.csv, sir.csv (per network x mode x T), config.toml,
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

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from bench.generators import (asnu_communities, asnu_edges, bter_oracle, dcsbm_oracle,  # noqa: E402
                              generate, sbm_exact)
from bench.metrics import distance_to_truth, structure  # noqa: E402
from bench.multiplex import multiplex_metrics, shuffle_within_groups, union  # noqa: E402
from bench.sir import (beta_for_transmissibility, configuration_threshold,  # noqa: E402
                       multiplex_edge_betas, simulate, simulate_weighted)
from bench.truth import aggregate  # noqa: E402
from run import child_seed, environment, get_truth  # noqa: E402

LAYERS = ('H', 'S', 'W')


def layered_asnu(truth, cfg, settings, seed, workdir, census_households):
    """ASNU once per layer with per-layer settings; returns (layers, group)."""
    a = cfg['generators']['asnu']
    layers, group = {}, None
    for i, L in enumerate(LAYERS):
        sizes, B = aggregate(truth.layers[L], truth.group, truth.n_groups)
        s = settings[L]
        lseed = child_seed(seed, i)
        wd = Path(workdir) / L
        if L == 'H' and census_households:
            hh = collections.Counter(np.bincount(truth.households).tolist())
            hh.pop(0, None)
            pops, links, cfile, _ = asnu_communities(
                sizes, B, truth.group_labels, lseed, size_multiplier=None,
                n_communities=sum(hh.values()), size_counts=dict(hh),
                count_weight=cfg['layers']['census_count_weight'],
                refine_swaps=a['refine_swaps'], workdir=wd)
            gen = asnu_edges(pops, links, truth.group_labels, lseed, reciprocity=a['reciprocity'],
                             transitivity=0.0, bridge_probability=0.0, community_file=cfile,
                             fully_connect=True, workdir=wd)
        else:
            pops, links, cfile, _ = asnu_communities(
                sizes, B, truth.group_labels, lseed, size_multiplier=s['size_multiplier'],
                refine_swaps=a['refine_swaps'], workdir=wd)
            gen = asnu_edges(pops, links, truth.group_labels, lseed, reciprocity=a['reciprocity'],
                             transitivity=s['transitivity'],
                             bridge_probability=s['bridge_probability'],
                             community_file=cfile, fully_connect=False, workdir=wd)
        if group is None:
            group = gen.group
        assert (gen.group == group).all(), 'ASNU node numbering differs between layers'
        layers[L] = gen.graph
    return layers, group


def layered_classic(truth, name, rng):
    layers = {}
    for L in LAYERS:
        tl = truth.layers[L]
        _, B = aggregate(tl, truth.group, truth.n_groups)
        if name == 'sbm_layered':
            layers[L] = sbm_exact(truth.group, B, rng).graph
        elif name == 'dcsbm_layered_oracle':
            deg = np.array([tl.degree(i) for i in range(len(truth.group))])
            layers[L] = dcsbm_oracle(truth.group, B, rng, deg).graph
        elif name == 'bter_layered_oracle':
            layers[L] = bter_oracle(truth.group, tl, rng).graph
        else:
            raise ValueError(name)
    return layers, truth.group


def build(task):
    """Return (layers or None, union graph, group, info) for one network."""
    cfg_json, ts, kind, name, r = task
    cfg = json.loads(cfg_json)
    truth = get_truth(cfg_json, ts)
    seed = child_seed(ts, 5000, sum(map(ord, name)), r)
    rng = np.random.default_rng(seed)
    if name == 'truth':
        return dict(truth.layers), truth.group
    if name == 'truth_shuffled':
        return shuffle_within_groups(truth.layers, truth.group, rng), truth.group
    lay = cfg['generators']['asnu_layered_calibrated']
    readme = {L: {'size_multiplier': 1.0, 'bridge_probability': 0.0, 'transitivity': 0.0}
              for L in LAYERS}
    with tempfile.TemporaryDirectory() as wd:
        if name == 'asnu_layered_readme':
            return layered_asnu(truth, cfg, readme, seed, wd, census_households=False)
        if name == 'asnu_layered_calibrated':
            return layered_asnu(truth, cfg, lay, seed, wd, census_households=False)
        if name == 'asnu_layered_census':
            return layered_asnu(truth, cfg, lay, seed, wd, census_households=True)
        if name in ('sbm_layered', 'dcsbm_layered_oracle', 'bter_layered_oracle'):
            return layered_classic(truth, name, rng)
        # union generators reuse the step 2 dispatcher
        gen = generate(name, truth, cfg, seed, wd)
        return None, (gen.graph, gen.group)


def evaluate(task):
    cfg_json, ts, kind, name, r = task
    cfg = json.loads(cfg_json)
    truth = get_truth(cfg_json, ts)
    m, s = cfg['multiplex'], cfg['sir']
    t0 = time.perf_counter()
    built = build(task)
    secs = time.perf_counter() - t0
    if built[0] is None:
        layers, (graph, group) = None, built[1]
    else:
        layers, group = built
        graph = union(layers)
    seed = child_seed(ts, 6000, sum(map(ord, name)), r)
    rng = np.random.default_rng(seed)
    row = {'truth_seed': ts, 'kind': kind, 'generator': name, 'realisation': r, 'seconds': secs}
    row.update(structure(graph, group, truth.n_groups, cfg['metrics']['path_length_sources'], rng))
    row.update(distance_to_truth(graph, group, truth.graph, truth.group, truth.n_groups))
    if layers is not None:
        row.update(multiplex_metrics(layers, cfg['metrics']['path_length_sources'], rng))

    Tc = configuration_threshold([d for _, d in truth.graph.degree()])
    sizes = np.bincount(truth.group, minlength=truth.n_groups).astype(float)
    sir_rows = []
    N = len(group)
    for x in s['T_over_Tc']:
        modes = [('equal', None)]
        if layers is not None:
            modes.append(('household_x', m['household_T_ratio']))
        for mode, ratio in modes:
            sseed = child_seed(seed, int(x * 1000), 0 if mode == 'equal' else 1)
            if mode == 'equal':
                out = simulate(graph, group, truth.n_groups,
                               beta_for_transmissibility(x * Tc, s['gamma']), s['gamma'],
                               s['initial_infected'], s['runs_per_network'], s['max_steps'], sseed)
            else:
                T_other = x * Tc
                T_h = min(ratio * T_other, m['max_T'])
                betas = {L: beta_for_transmissibility(T_other, s['gamma']) for L in LAYERS}
                betas['H'] = beta_for_transmissibility(T_h, s['gamma'])
                edges, eb = multiplex_edge_betas(layers, betas)
                out = simulate_weighted(N, edges, eb, group, truth.n_groups, s['gamma'],
                                        s['initial_infected'], s['runs_per_network'],
                                        s['max_steps'], sseed)
            major = out['final_size'] > s['major_outbreak_threshold']
            ar = np.nanmean(out['attack_by_group'][major], axis=0) if major.any() else \
                np.full(truth.n_groups, np.nan)
            sir_rows.append({
                'truth_seed': ts, 'kind': kind, 'generator': name, 'realisation': r,
                'mode': mode, 'T_over_Tc': x, 'p_major': major.mean(), 'n_major': int(major.sum()),
                'final_size': out['final_size'][major].mean() if major.any() else np.nan,
                'peak_prev': out['peak_prev'][major].mean() if major.any() else np.nan,
                'peak_time': out['peak_time'][major].mean() if major.any() else np.nan,
                **{f'ar_{g}': ar[g] for g in range(truth.n_groups)}})
    del sizes
    return row, sir_rows


def main(config_path, out_dir):
    with open(config_path, 'rb') as fh:
        cfg = tomllib.load(fh)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(config_path, out / 'config.toml')
    (out / 'environment.txt').write_text(environment())
    cfg_json = json.dumps(cfg, sort_keys=True)
    m = cfg['multiplex']
    tasks = []
    for ts in m['truth_seeds']:
        get_truth(cfg_json, ts)
        tasks.append((cfg_json, ts, 'truth', 'truth', 0))
        tasks += [(cfg_json, ts, 'null', 'truth_shuffled', r) for r in range(m['shuffles'])]
        for name in m['layered']:
            tasks += [(cfg_json, ts, 'layered', name, r) for r in range(m['realisations'])]
        for name in m['union']:
            tasks += [(cfg_json, ts, 'union', name, r) for r in range(m['realisations'])]
    rows, sir = [], []
    t0 = time.perf_counter()
    with mp.get_context('fork').Pool(processes=mp.cpu_count()) as pool:
        for i, (row, srows) in enumerate(pool.imap_unordered(evaluate, tasks)):
            rows.append(row)
            sir.extend(srows)
            print(f'\r{i + 1}/{len(tasks)}  {time.perf_counter() - t0:6.0f}s  {row["generator"]:<26}',
                  end='', flush=True)
    print()
    pd.DataFrame(rows).to_csv(out / 'networks.csv', index=False)
    pd.DataFrame(sir).to_csv(out / 'sir.csv', index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
