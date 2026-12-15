"""Tables and figure for a multiplex_eval run.

    python report_multiplex.py results/<name>

Every number comes from networks.csv / sir.csv; nothing is re-simulated.
Attack-rate error is the population-weighted mean over groups of
|attack rate - truth attack rate| among major outbreaks, against the truth
with the same seed, mode and T.
"""

import sys
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
plt.rcParams['font.family'] = 'DejaVu Sans'

COLOR = {'null': '#666666', 'layered': '#00b894', 'union': '#257de0'}
LABEL = {'null': 'Truth, layers shuffled within groups', 'layered': 'Built layer by layer',
         'union': 'Built from the union'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'


def fmt(s, k):
    s = s.dropna()
    if s.empty:
        return 'n/a'
    if len(s) == 1:
        return f'{s.iloc[0]:.{k}f}'
    return f'{s.mean():.{k}f} ({s.min():.{k}f}–{s.max():.{k}f})'


def attack_rate_error(sir, sizes_by_seed):
    ar_cols = [c for c in sir.columns if c.startswith('ar_')]
    truth = sir[sir.generator == 'truth'].set_index(['truth_seed', 'mode', 'T_over_Tc'])
    errs = []
    for _, r in sir.iterrows():
        key = (r.truth_seed, r['mode'], r.T_over_Tc)
        if r.generator == 'truth' or key not in truth.index:
            errs.append(np.nan)
            continue
        a = r[ar_cols].to_numpy(dtype=float)
        t = truth.loc[key, ar_cols].to_numpy(dtype=float)
        w = sizes_by_seed[r.truth_seed]
        ok = ~np.isnan(a) & ~np.isnan(t)
        errs.append(np.sum(w[ok] * np.abs(a - t)[ok]) / w[ok].sum() if ok.any() else np.nan)
    return np.array(errs)


def main(results):
    results = Path(results)
    with open(results / 'config.toml', 'rb') as fh:
        cfg = tomllib.load(fh)
    # kind 'null' (the shuffle null) is read by pandas as NaN; restore it
    nets = pd.read_csv(results / 'networks.csv', dtype={'kind': str}, keep_default_na=False,
                       na_values=[''])
    sir = pd.read_csv(results / 'sir.csv', dtype={'kind': str}, keep_default_na=False,
                      na_values=[''])
    assert set(nets['kind']) <= {'truth', 'null', 'layered', 'union'}, set(nets['kind'])
    from bench.truth import build_synthpops_truth
    sizes_by_seed = {}
    for ts in cfg['multiplex']['truth_seeds']:
        t = build_synthpops_truth(cfg['truth']['n_people'], ts, cfg['truth']['layers'],
                                  cfg['groups']['age_band_edges'], cfg['groups']['use_sex'])
        sizes_by_seed[ts] = np.bincount(t.group, minlength=t.n_groups).astype(float)
    sir['attack_rate_mae'] = attack_rate_error(sir, sizes_by_seed)

    m = cfg['multiplex']
    order = ['truth', 'truth_shuffled'] + m['layered'] + m['union']
    kind = dict(nets[['generator', 'kind']].drop_duplicates().values)
    lines = [f'# Held-out multiplex evaluation: truth seeds {m["truth_seeds"]}', '',
             'Mean over networks, range in brackets (truth: 2 networks; shuffled: '
             f'{m["shuffles"]} per seed; generators: {m["realisations"]} per seed).', '']

    cols = [('avg_clustering', 'clustering', 3), ('mean_path_length', 'mean path', 2),
            ('mixing_rel_l1', 'mixing error', 3), ('degree_wasserstein', 'degree W1', 2),
            ('sd_degree', 'degree SD', 2), ('giant_fraction', 'giant', 3)]
    lines += ['## Union structure', '', '| network | ' + ' | '.join(c[1] for c in cols) + ' |',
              '|---' * (len(cols) + 1) + '|']
    for g in order:
        d = nets[nets.generator == g]
        lines.append(f'| {g} | ' + ' | '.join(fmt(d[c], k) for c, _, k in cols) + ' |')

    mcols = [('degree_spearman_SW', 'deg. corr. S–W', 3), ('degree_spearman_HW', 'deg. corr. H–W', 3),
             ('degree_spearman_HS', 'deg. corr. H–S', 3), ('active_both_SW', 'active in S and W', 3),
             ('union_efficiency', 'efficiency', 4), ('without_H_efficiency', 'eff. without H', 4),
             ('without_S_efficiency', 'eff. without S', 4), ('without_W_efficiency', 'eff. without W', 4)]
    lines += ['', '## How the layers relate', '',
              'deg. corr. = Spearman correlation between a person\'s degree in two layers. '
              'eff. without L = global efficiency (mean 1/distance, unreachable = 0) of the union '
              'with layer L removed.', '',
              '| network | ' + ' | '.join(c[1] for c in mcols) + ' |', '|---' * (len(mcols) + 1) + '|']
    for g in ['truth', 'truth_shuffled'] + m['layered']:
        d = nets[nets.generator == g]
        lines.append(f'| {g} | ' + ' | '.join(fmt(d[c], k) for c, _, k in mcols) + ' |')
    # truth against the shuffle null, per seed
    lines += ['', 'Truth against the shuffle null (z = (truth − null mean) / null SD):', '',
              '| seed | measure | truth | null mean | null SD | z |', '|---|---|---|---|---|---|']
    for ts in m['truth_seeds']:
        tr = nets[(nets.generator == 'truth') & (nets.truth_seed == ts)].iloc[0]
        nl = nets[(nets.generator == 'truth_shuffled') & (nets.truth_seed == ts)]
        for c, name, k in mcols:
            sd = nl[c].std(ddof=1)
            z = (tr[c] - nl[c].mean()) / sd if sd > 0 else np.nan
            lines.append(f'| {ts} | {name} | {tr[c]:.{k}f} | {nl[c].mean():.{k}f} | {sd:.{k}f} | {z:.1f} |')

    scols = [('p_major', 'P(major)', 2), ('final_size', 'final size given major', 3),
             ('peak_prev', 'peak prev. given major', 3), ('peak_time', 'peak step given major', 1),
             ('attack_rate_mae', 'attack-rate error by group', 3)]
    for mode, title in [('equal', 'Epidemics, equal transmissibility in all layers'),
                        ('household_x', f'Epidemics, household T = {m["household_T_ratio"]}× '
                                        'other layers (assumption)')]:
        lines += ['', f'## {title}']
        for T in cfg['sir']['T_over_Tc']:
            lines += ['', f'### T = {T} × T_c', '', '| network | ' + ' | '.join(c[1] for c in scols) + ' |',
                      '|---' * (len(scols) + 1) + '|']
            for g in order:
                d = sir[(sir.generator == g) & (sir['mode'] == mode) & (sir.T_over_Tc == T)]
                if d.empty:
                    continue
                lines.append(f'| {g} | ' + ' | '.join(fmt(d[c], k) for c, _, k in scols) + ' |')
    (results / 'report_tables.md').write_text('\n'.join(lines) + '\n')

    # figure: epidemic outcomes, both modes, T = 3 T_c and 1.5 T_c
    panels = [(mode, T, c, name) for mode in ('equal', 'household_x')
              for T in (1.5, 3.0) for c, name in [('final_size', 'final size given major'),
                                                  ('peak_prev', 'peak prevalence given major'),
                                                  ('attack_rate_mae', 'attack-rate error by group')]]
    names = [g for g in order if g != 'truth']
    fig, axes = plt.subplots(4, 3, figsize=(13, 13), sharey=True)
    for ax, (mode, T, c, title) in zip(axes.flat, panels):
        d = sir[(sir['mode'] == mode) & (sir.T_over_Tc == T)]
        tv = 0.0 if c == 'attack_rate_mae' else d[d.generator == 'truth'][c].mean()
        ax.axvline(tv, color=TEXT2, lw=1.5, ls='--')
        for i, g in enumerate(names):
            v = d[d.generator == g][c].dropna()
            if v.empty:
                continue
            col = COLOR[kind[g]]
            ax.plot([v.min(), v.max()], [i, i], color=col, lw=2, solid_capstyle='round')
            ax.scatter([v.mean()], [i], s=36, color=col, edgecolor='white', linewidth=1.5, zorder=3)
        ax.set_yticks(range(len(names)), names, fontsize=7, color=TEXT2)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.margins(x=0.08)
        ax.tick_params(labelsize=7, colors=TEXT2, length=0)
        ax.grid(axis='x', color=GRID, lw=0.8)
        for s in ax.spines.values():
            s.set_visible(False)
        mlabel = 'equal T' if mode == 'equal' else f'household T × {m["household_T_ratio"]:g}'
        ax.set_title(f'{title}\n{mlabel}, T = {T:g} T_c', fontsize=8, color=TEXT, loc='left')
    handles = [plt.Line2D([], [], marker='o', color=COLOR[k], lw=2, markersize=6,
                          markeredgecolor='white') for k in ('null', 'layered', 'union')]
    handles.append(plt.Line2D([], [], color=TEXT2, lw=1.5, ls='--'))
    fig.legend(handles, [LABEL[k] for k in ('null', 'layered', 'union')] + ['Truth'],
               loc='upper center', ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=3.0, h_pad=2.0)
    fig.savefig(results / 'fig_multiplex_sir.png', dpi=200)
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
