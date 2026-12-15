"""Tables and figures for a benchmark run.

    python report.py results/<name>

Writes report_tables.md and fig_*.png into the results directory. Every
number comes from the files run.py wrote; nothing is re-simulated.
"""

import json
import sys
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams['font.family'] = 'DejaVu Sans'

sys.path.insert(0, str(Path(__file__).parent))
from bench.sir import meanfield_attack_rates  # noqa: E402

# Families share a colour; the first three default slots validate all-pairs
# for colour-vision deficiency (dataviz palette reference).
FAMILY = {
    'synthpops_resample': 'reference', 'er': 'classic', 'sbm': 'classic',
    'dcsbm_assumed': 'classic', 'dcsbm_oracle': 'oracle', 'households_oracle': 'oracle',
    'bter_oracle': 'oracle', 'asnu_flat': 'asnu', 'asnu_comm': 'asnu',
    'asnu_comm_t': 'asnu', 'asnu_cliques': 'asnu', 'asnu_layered': 'asnu',
    'rewired_asnu_comm': 'asnu', 'meanfield': 'reference',
}
COLOR = {'classic': '#257de0', 'oracle': '#f47230', 'asnu': '#00b894', 'reference': '#666666'}
LABEL = {'classic': 'Classic (same input as ASNU)', 'oracle': 'Oracle (reads extra truth data)',
         'asnu': 'ASNU variants', 'reference': 'Reference'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'


def load(results):
    with open(results / 'config.toml', 'rb') as fh:
        cfg = tomllib.load(fh)
    nets = pd.read_csv(results / 'networks.csv')
    runs = pd.read_parquet(results / 'sir_runs.parquet')
    groups = pd.read_parquet(results / 'sir_groups.parquet')
    thresholds = {int(k): v for k, v in json.loads((results / 'thresholds.json').read_text()).items()}
    return cfg, nets, runs, groups, thresholds


def sir_per_network(runs):
    """P(major) and outcome means over major outbreaks, one row per network x T."""
    key = ['truth_seed', 'generator', 'realisation', 'T_over_Tc']

    def summarise(d):
        m = d[d['major']]
        return pd.Series({
            'p_major': d['major'].mean(),
            'n_major': len(m),
            'final_size': m['final_size'].mean() if len(m) else np.nan,
            'peak_prev': m['peak_prev'].mean() if len(m) else np.nan,
            'peak_time': m['peak_time'].mean() if len(m) else np.nan,
        })
    return runs.groupby(key).apply(summarise, include_groups=False).reset_index()


def attack_rate_error(groups, nets_truth_sizes):
    """Population-weighted mean |AR_gen(g) - AR_truth(g)| per network x T,
    against the true network with the same seed and T."""
    truth = groups[groups.generator == 'truth'].set_index(['truth_seed', 'T_over_Tc', 'group'])
    rows = []
    for (ts, gen, r, T), d in groups.groupby(['truth_seed', 'generator', 'realisation', 'T_over_Tc']):
        if gen == 'truth':
            continue
        t = truth.loc[(ts, T)].reindex(d['group'])['attack_rate'].to_numpy()
        a = d['attack_rate'].to_numpy()
        w = nets_truth_sizes[ts]
        ok = ~np.isnan(a) & ~np.isnan(t)
        err = np.nan if not ok.any() else float(np.sum(w[ok] * np.abs(a - t)[ok]) / w[ok].sum())
        rows.append({'truth_seed': ts, 'generator': gen, 'realisation': r, 'T_over_Tc': T,
                     'attack_rate_mae': err})
    return pd.DataFrame(rows)


def meanfield_rows(cfg, thresholds, results):
    """Mean-field (no network) attack rates from each truth's contact matrix."""
    sys.path.insert(0, str(Path(__file__).parent))
    from bench.truth import aggregate, build_synthpops_truth
    out, sizes_by_seed, ar_rows = [], {}, []
    for ts in cfg['truth']['seeds']:
        t = build_synthpops_truth(cfg['truth']['n_people'], ts, cfg['truth']['layers'],
                                  cfg['groups']['age_band_edges'], cfg['groups']['use_sex'])
        sizes, B = aggregate(t.graph, t.group, t.n_groups)
        sizes_by_seed[ts] = sizes.astype(float)
        for x in cfg['sir']['T_over_Tc']:
            z = meanfield_attack_rates(sizes, B, x * thresholds[ts])
            out.append({'truth_seed': ts, 'generator': 'meanfield', 'realisation': 0,
                        'T_over_Tc': x, 'final_size': float(np.sum(sizes * z) / sizes.sum())})
            for g in range(t.n_groups):
                ar_rows.append({'truth_seed': ts, 'generator': 'meanfield', 'realisation': 0,
                                'T_over_Tc': x, 'group': g, 'n_major': -1,
                                'attack_rate': float(z[g])})
    return pd.DataFrame(out), sizes_by_seed, pd.DataFrame(ar_rows)


def fmt(series, digits):
    s = series.dropna()
    if s.empty:
        return 'n/a'
    if len(s) == 1:
        return f'{s.iloc[0]:.{digits}f}'
    return f'{s.mean():.{digits}f} ({s.min():.{digits}f}–{s.max():.{digits}f})'


def dot_panel(ax, data, col, order, truth_value, title, xlabel=None):
    """Mean as a dot, min-max across networks as a line, truth as a vertical
    reference line."""
    ax.axvline(truth_value, color=TEXT2, lw=1.5, ls='--', zorder=1)
    for i, gen in enumerate(order):
        v = data.loc[data.generator == gen, col].dropna()
        if v.empty:
            ax.text(0.98, i, 'none', transform=ax.get_yaxis_transform(), ha='right',
                    va='center', fontsize=7, color=TEXT2)
            continue
        c = COLOR[FAMILY[gen]]
        ax.plot([v.min(), v.max()], [i, i], color=c, lw=2, solid_capstyle='round', zorder=2)
        ax.scatter([v.mean()], [i], s=36, color=c, edgecolor='white', linewidth=1.5, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_title(title, fontsize=9, color=TEXT, loc='left')
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=TEXT2)
    ax.margins(x=0.08)
    ax.tick_params(labelsize=7, colors=TEXT2, length=0)
    ax.grid(axis='x', color=GRID, lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)


def legend(fig, families):
    handles = [plt.Line2D([], [], marker='o', color=COLOR[f], lw=2, markersize=6,
                          markeredgecolor='white') for f in families]
    labels = [LABEL[f] for f in families]
    handles.append(plt.Line2D([], [], color=TEXT2, lw=1.5, ls='--'))
    labels.append('True network (mean over seeds)')
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 1.0))


def main(results):
    results = Path(results)
    cfg, nets, runs, groups, thresholds = load(results)
    order = cfg['generators']['names']
    mf, sizes_by_seed, mf_groups = meanfield_rows(cfg, thresholds, results)
    sirn = sir_per_network(runs)
    are = attack_rate_error(pd.concat([groups, mf_groups]), sizes_by_seed)
    truth_nets = nets[nets.generator == 'truth']

    # ---------------- structure table and figure ----------------
    cols = [('mean_degree', 'mean degree', 2), ('sd_degree', 'SD degree', 2),
            ('max_degree', 'max degree', 0), ('avg_clustering', 'avg clustering', 3),
            ('transitivity', 'transitivity', 3), ('giant_fraction', 'giant comp.', 3),
            ('mean_path_length', 'mean path', 2), ('mixing_rel_l1', 'mixing error', 3),
            ('degree_wasserstein', 'degree W1', 2), ('generate_seconds', 'seconds', 2)]
    lines = ['## Structure', '',
             'Mean over networks (3 true networks x realisations), range in brackets. '
             '`mixing error` = sum|B_gen - B_true| / sum B_true. `degree W1` = '
             'Wasserstein-1 distance between degree distributions.', '',
             '| generator | ' + ' | '.join(c[1] for c in cols) + ' |',
             '|---' * (len(cols) + 1) + '|']
    for gen in ['truth'] + order:
        d = nets[nets.generator == gen]
        lines.append(f'| {gen} | ' + ' | '.join(fmt(d[c], k) for c, _, k in cols) + ' |')

    fig, axes = plt.subplots(2, 3, figsize=(12, 8.5), sharey=True)
    panels = [('avg_clustering', 'Average clustering'), ('mean_path_length', 'Mean shortest path'),
              ('giant_fraction', 'Giant component fraction'), ('sd_degree', 'Degree SD'),
              ('mixing_rel_l1', 'Contact-matrix error (rel. L1)'),
              ('degree_wasserstein', 'Degree distribution distance (W1)')]
    for ax, (c, title) in zip(axes.flat, panels):
        dot_panel(ax, nets, c, order, truth_nets[c].mean(), title)
    for ax in axes[:, 0]:
        ax.set_yticklabels(order)
    legend(fig, ['reference', 'classic', 'oracle', 'asnu'])
    fig.tight_layout(rect=(0, 0, 1, 0.96), w_pad=4.0, h_pad=2.0)
    fig.savefig(results / 'fig_structure.png', dpi=200)
    plt.close(fig)

    # ---------------- SIR table and figure ----------------
    Ts = cfg['sir']['T_over_Tc']
    sir_cols = [('p_major', 'P(major)', 2), ('final_size', 'final size given major', 3),
                ('peak_prev', 'peak prevalence given major', 3), ('peak_time', 'peak step given major', 1),
                ('attack_rate_mae', 'attack-rate error by group', 3)]
    merged = sirn.merge(are, on=['truth_seed', 'generator', 'realisation', 'T_over_Tc'], how='outer')
    merged = pd.concat([merged, mf.merge(are, on=['truth_seed', 'generator', 'realisation',
                                                  'T_over_Tc'])])
    sir_order = order + ['meanfield']
    lines += ['', '## Epidemics', '',
              f'{cfg["sir"]["runs_per_network"]} runs per network, '
              f'{cfg["sir"]["initial_infected"]} initial infected, gamma = {cfg["sir"]["gamma"]}. '
              f'A run is major if final size > {cfg["sir"]["major_outbreak_threshold"]}. '
              'T is set relative to each true network\'s configuration-model threshold T_c = '
              + ', '.join(f'{v:.4f} (seed {k})' for k, v in thresholds.items()) + '. '
              '`attack-rate error` = population-weighted mean over groups of '
              '|attack rate - true attack rate|, among major outbreaks, against the true '
              'network with the same seed. `meanfield` is the multi-group final-size '
              'relation from the contact matrix alone (no network).']
    for T in Ts:
        lines += ['', f'### T = {T} x T_c', '',
                  '| generator | ' + ' | '.join(c[1] for c in sir_cols) + ' |',
                  '|---' * (len(sir_cols) + 1) + '|']
        for gen in ['truth'] + sir_order:
            d = merged[(merged.generator == gen) & (merged.T_over_Tc == T)]
            lines.append(f'| {gen} | ' + ' | '.join(
                fmt(d[c], k) if c in d else 'n/a' for c, _, k in sir_cols) + ' |')

    fig, axes = plt.subplots(len(sir_cols), len(Ts), figsize=(13, 17), sharey=True)
    for j, T in enumerate(Ts):
        dT = merged[merged.T_over_Tc == T]
        truth_T = dT[dT.generator == 'truth']
        for i, (c, title, _) in enumerate(sir_cols):
            tv = 0.0 if c == 'attack_rate_mae' else truth_T[c].mean()
            dot_panel(axes[i, j], dT, c, sir_order, tv, f'{title}  (T = {T}×T_c)')
    for ax in axes[:, 0]:
        ax.set_yticklabels(sir_order)
    legend(fig, ['reference', 'classic', 'oracle', 'asnu'])
    fig.tight_layout(rect=(0, 0, 1, 0.975), w_pad=4.0, h_pad=2.0)
    fig.savefig(results / 'fig_sir.png', dpi=200)
    plt.close(fig)

    (results / 'report_tables.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
