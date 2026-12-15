"""Run the step 2 benchmark.

    python run.py config.toml results/<name>

Writes to the output directory:
  networks.csv    one row per network: generator, realisation, structure,
                  distance to truth, generator diagnostics
  sir_runs.parquet one row per SIR run: final size, peak, timing
  sir_groups.parquet per network x T: mean attack rate per group over major
                  outbreaks
  config.toml     the config used, verbatim
  environment.txt package versions, git commit, platform
"""

import functools
import json
import multiprocessing as mp
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from bench.generators import generate  # noqa: E402
from bench.metrics import distance_to_truth, structure  # noqa: E402
from bench.sir import beta_for_transmissibility, configuration_threshold, simulate  # noqa: E402
from bench.truth import build_synthpops_truth  # noqa: E402

TRUTH = 'truth'


@functools.lru_cache(maxsize=None)
def get_truth(cfg_json, seed):
    cfg = json.loads(cfg_json)
    t = cfg['truth']
    return build_synthpops_truth(t['n_people'], seed, t['layers'],
                                 cfg['groups']['age_band_edges'], cfg['groups']['use_sex'])


def child_seed(*key):
    return int(np.random.SeedSequence(list(key)).generate_state(1)[0])


def evaluate(task):
    cfg_json, truth_seed, gen_index, name, r, betas = task
    cfg = json.loads(cfg_json)
    truth = get_truth(cfg_json, truth_seed)
    seed = child_seed(truth_seed, gen_index, r)
    t0 = time.perf_counter()
    if name == TRUTH:
        graph, group, info = truth.graph, truth.group, {}
    else:
        with tempfile.TemporaryDirectory() as wd:
            gen = generate(name, truth, cfg, seed, wd)
        graph, group, info = gen.graph, gen.group, gen.info
    gen_seconds = time.perf_counter() - t0

    rng = np.random.default_rng(child_seed(seed, 1))
    row = {'truth_seed': truth_seed, 'generator': name, 'realisation': r,
           'generate_seconds': gen_seconds}
    row.update(structure(graph, group, truth.n_groups, cfg['metrics']['path_length_sources'], rng))
    row.update(distance_to_truth(graph, group, truth.graph, truth.group, truth.n_groups))
    row.update({f'info_{k}': v for k, v in info.items()})

    s = cfg['sir']
    runs, groups = [], []
    for T_ratio, beta in betas:
        out = simulate(graph, group, truth.n_groups, beta, s['gamma'], s['initial_infected'],
                       s['runs_per_network'], s['max_steps'], child_seed(seed, 2, int(T_ratio * 1000)))
        major = out['final_size'] > s['major_outbreak_threshold']
        for i in range(s['runs_per_network']):
            runs.append({'truth_seed': truth_seed, 'generator': name, 'realisation': r,
                         'T_over_Tc': T_ratio, 'run': i, 'major': bool(major[i]),
                         **{k: float(out[k][i]) for k in
                            ('final_size', 'peak_prev', 'peak_time', 'duration')}})
        if major.any():
            ar = np.nanmean(out['attack_by_group'][major], axis=0)
        else:
            ar = np.full(truth.n_groups, np.nan)
        for g in range(truth.n_groups):
            groups.append({'truth_seed': truth_seed, 'generator': name, 'realisation': r,
                           'T_over_Tc': T_ratio, 'group': g, 'n_major': int(major.sum()),
                           'attack_rate': float(ar[g])})
    return row, runs, groups


def environment():
    pkgs = ['asnu', 'synthpops', 'numpy', 'numba', 'networkx', 'scipy', 'pandas']
    lines = [f'python {platform.python_version()}', f'platform {platform.platform()}']
    lines += [f'{p} {version(p)}' for p in pkgs]
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True,
                           cwd=Path(__file__).parent).stdout.strip()
    lines.append(f'git {commit}{" (dirty)" if dirty else ""}')
    return '\n'.join(lines) + '\n'


def main(config_path, out_dir):
    with open(config_path, 'rb') as fh:
        cfg = tomllib.load(fh)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(config_path, out / 'config.toml')
    (out / 'environment.txt').write_text(environment())
    cfg_json = json.dumps(cfg, sort_keys=True)

    tasks = []
    thresholds = {}
    for ts in cfg['truth']['seeds']:
        truth = get_truth(cfg_json, ts)
        Tc = configuration_threshold([d for _, d in truth.graph.degree()])
        thresholds[ts] = Tc
        betas = [(x, beta_for_transmissibility(x * Tc, cfg['sir']['gamma']))
                 for x in cfg['sir']['T_over_Tc']]
        tasks.append((cfg_json, ts, 0, TRUTH, 0, betas))
        for gi, name in enumerate(cfg['generators']['names']):
            for r in range(cfg['generators']['realisations']):
                tasks.append((cfg_json, ts, gi + 1, name, r, betas))
    (out / 'thresholds.json').write_text(json.dumps({str(k): v for k, v in thresholds.items()}))

    rows, runs, groups = [], [], []
    t0 = time.perf_counter()
    with mp.get_context('fork').Pool(processes=mp.cpu_count()) as pool:
        for i, (row, rr, gg) in enumerate(pool.imap_unordered(evaluate, tasks)):
            rows.append(row)
            runs.extend(rr)
            groups.extend(gg)
            print(f'\r{i + 1}/{len(tasks)}  {time.perf_counter() - t0:6.0f}s  '
                  f'{row["generator"]:<20}', end='', flush=True)
    print()
    pd.DataFrame(rows).to_csv(out / 'networks.csv', index=False)
    pd.DataFrame(runs).to_parquet(out / 'sir_runs.parquet', index=False)
    pd.DataFrame(groups).to_parquet(out / 'sir_groups.parquet', index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
