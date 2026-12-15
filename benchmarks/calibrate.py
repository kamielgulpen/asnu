"""Step 4 sensitivity grid and calibration of ASNU to one truth statistic.

    python calibrate.py config.toml results/<name>

For truth seed [calibration].truth_seed, every combination of community size
multiplier x bridge_probability x transitivity is built [calibration].
realisations times. Communities are built once per (multiplier, realisation)
and reused across bridge_probability and transitivity, as ASNU intends.

Writes:
  grid.csv         one row per grid network: settings, structure, distance
                   to truth, SIR summaries per T
  truth_sir.csv    SIR summaries of the truth itself, same runs per network
  calibrated.toml  the calibrated setting (pre-declared selection rule)
  consistent.csv   all grid points within tolerance of the target
  config.toml, environment.txt
"""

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

from bench.generators import asnu_communities, asnu_edges  # noqa: E402
from bench.metrics import distance_to_truth, structure  # noqa: E402
from bench.sir import beta_for_transmissibility, configuration_threshold, simulate  # noqa: E402
from bench.truth import aggregate  # noqa: E402
from run import child_seed, environment, get_truth  # noqa: E402


def sir_summary(graph, group, n_groups, betas, s, runs, seed, truth_ar=None, weights=None):
    """P(major) and means over major outbreaks per T; optional attack-rate error."""
    row, ar_by_T = {}, {}
    for T_ratio, beta in betas:
        out = simulate(graph, group, n_groups, beta, s['gamma'], s['initial_infected'],
                       runs, s['max_steps'], child_seed(seed, int(T_ratio * 1000)))
        major = out['final_size'] > s['major_outbreak_threshold']
        k = f'T{T_ratio:g}'
        row[f'p_major_{k}'] = major.mean()
        for m in ('final_size', 'peak_prev', 'peak_time'):
            row[f'{m}_{k}'] = out[m][major].mean() if major.any() else np.nan
        ar = np.nanmean(out['attack_by_group'][major], axis=0) if major.any() else \
            np.full(n_groups, np.nan)
        ar_by_T[T_ratio] = ar
        if truth_ar is not None:
            t = truth_ar[T_ratio]
            ok = ~np.isnan(ar) & ~np.isnan(t)
            row[f'attack_rate_mae_{k}'] = (np.sum(weights[ok] * np.abs(ar - t)[ok]) / weights[ok].sum()
                                          if ok.any() else np.nan)
    return row, ar_by_T


def unit(task):
    """One (size multiplier, realisation): build communities once, then every
    (bridge_probability, transitivity) on top of them."""
    cfg_json, mi, mult, r, betas, truth_ar = task
    cfg = json.loads(cfg_json)
    c, a, s = cfg['calibration'], cfg['generators']['asnu'], cfg['sir']
    truth = get_truth(cfg_json, c['truth_seed'])
    sizes, B = aggregate(truth.graph, truth.group, truth.n_groups)
    rows = []
    with tempfile.TemporaryDirectory() as wd:
        t0 = time.perf_counter()
        comm_seed = child_seed(c['truth_seed'], 1000 + mi, r)
        pops, links, cfile, cinfo = asnu_communities(
            sizes, B, truth.group_labels, comm_seed, size_multiplier=mult,
            refine_swaps=a['refine_swaps'], workdir=Path(wd) / 'c')
        comm_seconds = time.perf_counter() - t0
        for bi, bp in enumerate(c['bridge_probability']):
            for ti, tr in enumerate(c['transitivity']):
                seed = child_seed(c['truth_seed'], 1000 + mi, r, bi, ti)
                t0 = time.perf_counter()
                gen = asnu_edges(pops, links, truth.group_labels, seed,
                                 reciprocity=a['reciprocity'], transitivity=tr,
                                 bridge_probability=bp, community_file=cfile,
                                 fully_connect=False, workdir=Path(wd) / f'e{bi}_{ti}')
                edge_seconds = time.perf_counter() - t0
                rng = np.random.default_rng(child_seed(seed, 1))
                row = {'size_multiplier': mult, 'bridge_probability': bp, 'transitivity_param': tr,
                       'realisation': r, 'community_seconds': comm_seconds,
                       'edge_seconds': edge_seconds, **cinfo}
                metrics = structure(gen.graph, gen.group, truth.n_groups,
                                    cfg['metrics']['path_length_sources'], rng)
                assert not set(metrics) & set(row), 'metric would overwrite a setting'
                row.update(metrics)
                row.update(distance_to_truth(gen.graph, gen.group, truth.graph, truth.group,
                                             truth.n_groups))
                srow, _ = sir_summary(gen.graph, gen.group, truth.n_groups, betas, s,
                                      c['sir_runs_per_network'], child_seed(seed, 2),
                                      truth_ar, sizes.astype(float))
                row.update(srow)
                rows.append(row)
    return rows


def select(grid, cfg):
    """Apply the pre-declared selection rule (config [calibration])."""
    c = cfg['calibration']
    keys = ['size_multiplier', 'bridge_probability', 'transitivity_param']
    mean = grid.groupby(keys, as_index=False)[c['target']].mean()
    truth_value = grid.attrs['truth_target']
    mean['abs_error'] = (mean[c['target']] - truth_value).abs()
    mean['mult_dist'] = (np.log(mean['size_multiplier'])).abs()
    ranked = mean.sort_values(['abs_error', 'bridge_probability', 'transitivity_param', 'mult_dist'])
    best = ranked.iloc[0]
    consistent = ranked[ranked['abs_error'] <= c['tolerance']]
    return best, consistent


def main(config_path, out_dir):
    with open(config_path, 'rb') as fh:
        cfg = tomllib.load(fh)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(config_path, out / 'config.toml')
    (out / 'environment.txt').write_text(environment())
    cfg_json = json.dumps(cfg, sort_keys=True)
    c, s = cfg['calibration'], cfg['sir']

    truth = get_truth(cfg_json, c['truth_seed'])
    Tc = configuration_threshold([d for _, d in truth.graph.degree()])
    betas = [(x, beta_for_transmissibility(x * Tc, s['gamma'])) for x in s['T_over_Tc']]
    rng = np.random.default_rng(child_seed(c['truth_seed'], 99))
    truth_row = structure(truth.graph, truth.group, truth.n_groups,
                          cfg['metrics']['path_length_sources'], rng)
    tsir, truth_ar = sir_summary(truth.graph, truth.group, truth.n_groups, betas, s,
                                 c['sir_runs_per_network'], child_seed(c['truth_seed'], 98))
    pd.DataFrame([{**truth_row, **tsir, 'T_c': Tc}]).to_csv(out / 'truth_sir.csv', index=False)

    tasks = [(cfg_json, mi, m, r, betas, truth_ar)
             for mi, m in enumerate(c['size_multipliers']) for r in range(c['realisations'])]
    rows = []
    t0 = time.perf_counter()
    with mp.get_context('fork').Pool(processes=mp.cpu_count()) as pool:
        for i, rr in enumerate(pool.imap_unordered(unit, tasks)):
            rows.extend(rr)
            print(f'\r{i + 1}/{len(tasks)} units  {time.perf_counter() - t0:6.0f}s', end='',
                  flush=True)
    print()
    grid = pd.DataFrame(rows).sort_values(
        ['size_multiplier', 'bridge_probability', 'transitivity_param', 'realisation'])
    grid.to_csv(out / 'grid.csv', index=False)

    grid.attrs['truth_target'] = truth_row[c['target']]
    best, consistent = select(grid, cfg)
    consistent.to_csv(out / 'consistent.csv', index=False)
    (out / 'calibrated.toml').write_text(
        f'# Calibrated on truth seed {c["truth_seed"]}: {c["target"]} target '
        f'{truth_row[c["target"]]:.4f}, achieved {best[c["target"]]:.4f} '
        f'(mean of {c["realisations"]} realisations).\n'
        f'# {len(consistent)} grid points lie within tolerance {c["tolerance"]}.\n'
        '[generators.asnu_calibrated]\n'
        f'size_multiplier = {best["size_multiplier"]}\n'
        f'bridge_probability = {best["bridge_probability"]}\n'
        f'transitivity = {best["transitivity_param"]}\n')
    print((out / 'calibrated.toml').read_text())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
