"""Sensitivity maps for a calibration grid run.

    python report_calibration.py results/<calibration>

Each panel: rows = community size multiplier, columns = bridge_probability,
one panel column per transitivity value. Colour = deviation from the truth
(diverging, grey = matches the truth). Numbers in cells are the grid means.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

plt.rcParams['font.family'] = 'DejaVu Sans'
# Diverging blue <-> red with a grey midpoint (dataviz palette reference).
DIVERGING = LinearSegmentedColormap.from_list(
    'bluered', ['#0f4a96', '#519ced', '#efefef', '#f07c7c', '#b3261e'])
TEXT, TEXT2 = '#191919', '#666666'

METRICS = [
    ('avg_clustering', 'Average clustering (calibration target)', '{:.2f}'),
    ('mean_path_length', 'Mean shortest path', '{:.1f}'),
    ('final_size_T3', 'Final size given major, T = 3 T_c', '{:.2f}'),
    ('peak_prev_T3', 'Peak prevalence given major, T = 3 T_c', '{:.2f}'),
    ('p_major_T1.5', 'P(major outbreak), T = 1.5 T_c', '{:.2f}'),
]


def main(results):
    results = Path(results)
    grid = pd.read_csv(results / 'grid.csv')
    truth = pd.read_csv(results / 'truth_sir.csv').iloc[0]
    keys = ['size_multiplier', 'bridge_probability', 'transitivity_param']
    mean = grid.groupby(keys).mean(numeric_only=True)
    mults = sorted(grid['size_multiplier'].unique())
    bridges = sorted(grid['bridge_probability'].unique())
    trans = sorted(grid['transitivity_param'].unique())

    fig, axes = plt.subplots(len(METRICS), len(trans), figsize=(4.2 * len(trans), 3.1 * len(METRICS)),
                             squeeze=False)
    for i, (col, title, f) in enumerate(METRICS):
        values = np.stack([[[mean.loc[(m, b, t), col] for b in bridges] for m in mults] for t in trans])
        dev = values - truth[col]
        lim = np.nanmax(np.abs(dev))
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
        for j, t in enumerate(trans):
            ax = axes[i, j]
            ax.imshow(dev[j], cmap=DIVERGING, norm=norm, aspect='auto')
            for r in range(len(mults)):
                for c in range(len(bridges)):
                    v = values[j, r, c]
                    shade = abs(dev[j, r, c]) / lim if lim else 0
                    ax.text(c, r, f.format(v), ha='center', va='center', fontsize=7,
                            color='white' if shade > 0.6 else TEXT)
            ax.set_xticks(range(len(bridges)), [f'{b:g}' for b in bridges], fontsize=7, color=TEXT2)
            ax.set_yticks(range(len(mults)), [f'{m:g}×' for m in mults], fontsize=7, color=TEXT2)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f'{title}\ntransitivity = {t:g}   (truth {truth[col]:.2f})',
                         fontsize=8, color=TEXT, loc='left')
            if i == len(METRICS) - 1:
                ax.set_xlabel('bridge_probability', fontsize=8, color=TEXT2)
            if j == 0:
                ax.set_ylabel('community size\n(× README rule)', fontsize=8, color=TEXT2)
    fig.suptitle('ASNU sensitivity, truth seed 1. Colour: grid value minus truth '
                 '(blue below, red above, grey matches)', fontsize=9, color=TEXT, x=0.01,
                 ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(results / 'fig_sensitivity.png', dpi=200)


if __name__ == '__main__':
    main(sys.argv[1])
