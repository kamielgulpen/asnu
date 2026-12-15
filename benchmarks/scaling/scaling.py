"""Scaling benchmark: run time and peak memory against network size.

    python scaling/scaling.py config.toml results/<name>

Series
  ergm          ERGM fit (edges + nodemix + gwesp) and one simulation, on
                SynthPops truths of [scaling].ergm_sizes people, coarse groups
  asnu_matched  ASNU (both stages) on the same truths and groups
  asnu, sbm, bter
                the 5 000-person truth (seed [scaling].base_seed, full
                32-group input) scaled by each factor in [scaling].scale_factors

Each measurement runs in its own process, one at a time; peak resident memory
is that process's ru_maxrss from os.wait4. A series stops after its first
timeout or failure.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from bench.truth import aggregate, assign_groups, build_synthpops_truth, write_asnu_inputs  # noqa: E402
from run import environment  # noqa: E402

PY = sys.executable


def measure(cmd, timeout):
    """Run cmd; return wall seconds, peak RSS (MB), status and stderr tail."""
    err = tempfile.TemporaryFile()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True)
    while True:
        pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            break
        if time.perf_counter() - t0 > timeout:
            os.killpg(proc.pid, signal.SIGKILL)
            pid, status, ru = os.wait4(proc.pid, 0)
            err.seek(0)
            return {'wall_seconds': time.perf_counter() - t0, 'peak_rss_mb': ru.ru_maxrss / 1024,
                    'status': 'timeout', 'stderr': ''}
        time.sleep(0.2)
    wall = time.perf_counter() - t0
    err.seek(0)
    tail = err.read().decode(errors='replace')[-2000:]
    code = os.waitstatus_to_exitcode(status)
    return {'wall_seconds': wall, 'peak_rss_mb': ru.ru_maxrss / 1024,
            'status': 'ok' if code == 0 else f'exit {code}', 'stderr': tail if code else ''}


def coarse_truth(n, seed, cfg):
    t = cfg['truth']
    sc = cfg['scaling']
    truth = build_synthpops_truth(n, seed, t['layers'], cfg['groups']['age_band_edges'],
                                  cfg['groups']['use_sex'])
    # regroup the same people into the coarse ERGM grouping
    ages, sexes = truth.ages, truth.sexes
    group, labels = assign_groups(ages, sexes, sc['ergm_age_band_edges'], sc['ergm_use_sex'])
    return truth.graph, group, labels


def run_series(rows, series, size_key, specs, timeout, out):
    for size, cmd, extra in specs:
        res = measure(cmd, timeout)
        row = {'series': series, size_key: size, **extra, **res}
        result_file = extra.get('_out')
        if res['status'] == 'ok' and result_file and Path(result_file).exists():
            row.update(json.loads(Path(result_file).read_text()))
        row.pop('_out', None)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / 'scaling.csv', index=False)
        print(f"{series:<13} {size:>9}  {res['status']:<8} {res['wall_seconds']:8.1f}s "
              f"{res['peak_rss_mb']:8.0f} MB", flush=True)
        if res['status'] != 'ok':
            break


def main(config_path, out_dir):
    with open(config_path, 'rb') as fh:
        cfg = tomllib.load(fh)
    sc, a, cal = cfg['scaling'], cfg['generators']['asnu'], cfg['generators']['asnu_calibrated']
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(config_path, out / 'config.toml')
    (out / 'environment.txt').write_text(
        environment() + subprocess.run([sc['rscript'], '-e', 'cat(R.version.string, "ergm",'
                                        ' as.character(packageVersion("ergm")), "\\n")'],
                                       capture_output=True, text=True).stdout)
    work = Path(tempfile.mkdtemp(prefix='scaling_'))
    rows = []
    asnu_params = dict(reciprocity=a['reciprocity'], swaps_per_node=sc['swaps_per_node'],
                       size_multiplier=cal['size_multiplier'],
                       bridge_probability=cal['bridge_probability'],
                       transitivity=cal['transitivity'])

    # ---- matched series: ERGM and ASNU on the same small truths ----
    ergm_specs, asnu_specs = [], []
    for n in sc['ergm_sizes']:
        graph, group, labels = coarse_truth(n, sc['base_seed'], cfg)
        d = work / f'matched_{n}'
        d.mkdir()
        pd.DataFrame(np.array(graph.edges()), columns=['u', 'v']).to_csv(d / 'edges.csv', index=False)
        pd.DataFrame({'node': np.arange(len(group)), 'group': group}).to_csv(d / 'groups.csv', index=False)
        sizes, B = aggregate(graph, group, len(labels))
        pops, links = write_asnu_inputs(sizes, B, labels, d / 'in')
        ergm_specs.append((n, [sc['rscript'], str(HERE / 'ergm_fit.R'), str(d / 'edges.csv'),
                               str(d / 'groups.csv'), str(d / 'ergm.json'),
                               str(sc['ergm_gwesp_decay']), str(sc['seed']), str(sc['ergm_maxit'])],
                           {'_out': str(d / 'ergm.json'), 'true_avg_clustering': nx.average_clustering(graph),
                            'n_groups': len(labels)}))
        spec = {'method': 'asnu', 'workdir': str(d), 'seed': sc['seed'], 'pops': str(pops),
                'links': str(links), 'scale': 1, **asnu_params}
        (d / 'asnu_spec.json').write_text(json.dumps(spec))
        asnu_specs.append((n, [PY, str(HERE / 'worker.py'), str(d / 'asnu_spec.json'), str(d / 'asnu.json')],
                           {'_out': str(d / 'asnu.json'), 'true_avg_clustering': nx.average_clustering(graph),
                            'n_groups': len(labels)}))
    run_series(rows, 'asnu_matched', 'n_people', asnu_specs, sc['timeout_seconds'], out)
    run_series(rows, 'ergm', 'n_people', ergm_specs, sc['timeout_seconds'], out)

    # ---- large series: scale the base truth ----
    t = cfg['truth']
    base = build_synthpops_truth(t['n_people'], sc['base_seed'], t['layers'],
                                 cfg['groups']['age_band_edges'], cfg['groups']['use_sex'])
    d = work / 'base'
    d.mkdir()
    sizes, B = aggregate(base.graph, base.group, base.n_groups)
    pops, links = write_asnu_inputs(sizes, B, base.group_labels, d / 'in')
    np.save(d / 'sizes.npy', sizes)
    np.save(d / 'B.npy', B)
    deg = np.array([base.graph.degree(i) for i in range(len(base.group))], dtype=np.int64)
    np.save(d / 'deg.npy', deg)
    clust = nx.clustering(base.graph)
    c_by_deg = {int(k): float(np.mean([clust[i] for i in np.flatnonzero(deg == k)]))
                for k in np.unique(deg)}
    (d / 'cdeg.json').write_text(json.dumps(c_by_deg))
    N0 = len(base.group)
    for method in sc['large_methods']:
        specs = []
        for k in sc['scale_factors']:
            wd = d / f'{method}_{k}'
            wd.mkdir()
            spec = {'method': method, 'workdir': str(wd), 'seed': sc['seed'], 'scale': k}
            if method == 'asnu':
                spec.update(pops=str(pops), links=str(links), **asnu_params)
            elif method == 'sbm':
                spec.update(sizes_npy=str(d / 'sizes.npy'), B_npy=str(d / 'B.npy'))
            else:
                spec.update(degrees_npy=str(d / 'deg.npy'), clustering_json=str(d / 'cdeg.json'))
            (wd / 'spec.json').write_text(json.dumps(spec))
            specs.append((N0 * k, [PY, str(HERE / 'worker.py'), str(wd / 'spec.json'),
                                   str(wd / 'out.json')],
                          {'_out': str(wd / 'out.json'), 'scale_factor': k}))
        run_series(rows, method, 'n_people', specs, sc['timeout_seconds'], out)
    shutil.rmtree(work)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
