"""
Helper functions for analysing and comparing ASNU networks: matrix fidelity
(MSE/MAE, error distribution, heatmaps) and network structure (degree,
clustering). Meant to be imported, not run as a standalone script.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Matrices: reading, detecting characteristics, target vs. generated
# --------------------------------------------------------------------------

def read_table(path) -> pd.DataFrame:
    """Read csv/parquet/xlsx -- the same formats ASNU itself accepts."""
    path = Path(path)
    if path.suffix == '.parquet':
        return pd.read_parquet(path)
    if path.suffix in ('.xlsx', '.xls'):
        return pd.read_excel(path)
    return pd.read_csv(path)


def get_characteristics(G: nx.DiGraph) -> list:
    """Characteristic names read from the graph's node attributes (works for any
    combination of characteristics, not just e.g. geslacht/lft_band)."""
    _, sample_attrs = next(iter(G.nodes(data=True)))
    return sorted(sample_attrs.keys())


def regenerate_matrix(G: nx.DiGraph, characteristics: list) -> pd.DataFrame:
    """Count edges per characteristic combination (<char>_src/<char>_dst)."""
    node_key = {n: tuple(d[c] for c in characteristics) for n, d in G.nodes(data=True)}
    rows = [node_key[u] + node_key[v] for u, v in G.edges()]
    cols = [f"{c}_src" for c in characteristics] + [f"{c}_dst" for c in characteristics]
    df = pd.DataFrame(rows, columns=cols)
    return df.groupby(cols).size().reset_index(name='n_generated')


def matrix_to_grid(df: pd.DataFrame, characteristics: list, value_col: str, index=None):
    """Long-form matrix -> (group x group) grid.

    Pass `index` to put two grids (e.g. target and generated) on exactly the
    same axis. Without a shared index the two grids can end up with different
    shapes as soon as some group appears on only one side, and a later
    comparison (MSE, subtraction) fails with a shape mismatch -- so prefer
    target_and_generated_grids().
    """
    src_cols = [f"{c}_src" for c in characteristics]
    dst_cols = [f"{c}_dst" for c in characteristics]
    src_tuples = list(map(tuple, df[src_cols].to_numpy()))
    dst_tuples = list(map(tuple, df[dst_cols].to_numpy()))

    if index is None:
        index = sorted(set(src_tuples) | set(dst_tuples))
    idx_pos = {k: i for i, k in enumerate(index)}

    grid = np.zeros((len(index), len(index)))
    for s, d, v in zip(src_tuples, dst_tuples, df[value_col].to_numpy()):
        if s in idx_pos and d in idx_pos:
            grid[idx_pos[s], idx_pos[d]] += v

    labels = ['-'.join(str(x) for x in k) for k in index]
    return grid, labels


def shared_index(df_a: pd.DataFrame, df_b: pd.DataFrame, characteristics: list) -> list:
    """Union of all groups (src and dst) across df_a and df_b, so matrix_to_grid
    can build the same grid for both dataframes."""
    src_cols = [f"{c}_src" for c in characteristics]
    dst_cols = [f"{c}_dst" for c in characteristics]
    groups = set()
    for df in (df_a, df_b):
        groups |= set(map(tuple, df[src_cols].to_numpy()))
        groups |= set(map(tuple, df[dst_cols].to_numpy()))
    return sorted(groups)


def target_and_generated_grids(G: nx.DiGraph, target_df: pd.DataFrame, characteristics: list,
                               scale: float = 1.0, target_value_col: str = 'n'):
    """Build the target grid and the generated-network grid on exactly the same
    axis, so they can be compared directly (MSE, error distribution,
    side-by-side heatmaps) without shape mismatches."""
    generated_df = regenerate_matrix(G, characteristics)
    scaled_target = target_df.assign(
        **{target_value_col: target_df[target_value_col] * scale})

    index = shared_index(scaled_target, generated_df, characteristics)
    target_grid, labels = matrix_to_grid(scaled_target, characteristics, target_value_col, index=index)
    generated_grid, _ = matrix_to_grid(generated_df, characteristics, 'n_generated', index=index)
    return target_grid, generated_grid, labels


# --------------------------------------------------------------------------
# Matrix comparison: MSE/MAE, error distribution, heatmaps
# --------------------------------------------------------------------------

def export_nodes_csv(G_wrapper, out_path, community_file=None):
    """Write a node-level CSV with a `community_id` column.

    `clone_communities()` needs this format, but `create_communities()` writes
    JSON, so this bridges the two. Pass the community JSON explicitly if the
    graph wrapper does not already carry the assignments.

    Returns the path written.
    """
    import json

    graph = G_wrapper.graph
    nodes_to_communities = dict(getattr(G_wrapper, 'nodes_to_communities', {}) or {})

    if not nodes_to_communities and community_file is not None:
        with open(community_file, encoding='utf-8') as fh:
            data = json.load(fh)
        nodes_to_communities = {int(k): int(v)
                               for k, v in data['nodes_to_communities'].items()}

    if not nodes_to_communities:
        raise ValueError(
            "No community assignments available -- pass community_file, or use "
            "a graph generated with a community_file."
        )

    rows = []
    for node, attrs in graph.nodes(data=True):
        row = dict(attrs)
        row['community_id'] = nodes_to_communities.get(node)
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df[df['community_id'].notna()]
    df.to_csv(out_path, index=False)
    return out_path


def mse(target_grid: np.ndarray, generated_grid: np.ndarray) -> float:
    if target_grid.shape != generated_grid.shape:
        raise ValueError(
            f"Shape-mismatch {target_grid.shape} vs {generated_grid.shape} -- "
            "build both grids with target_and_generated_grids() (or pass "
            "matrix_to_grid() the same `index`), otherwise you are comparing "
            "two different group axes."
        )
    return float(np.mean((target_grid - generated_grid) ** 2))


def mae(target_grid: np.ndarray, generated_grid: np.ndarray) -> float:
    """Mean absolute error -- in the same unit as the matrix itself (number of
    contacts), easier to interpret than MSE when individual cell errors are
    small relative to their square."""
    if target_grid.shape != generated_grid.shape:
        raise ValueError(
            f"Shape-mismatch {target_grid.shape} vs {generated_grid.shape} -- "
            "build both grids with target_and_generated_grids() (or pass "
            "matrix_to_grid() the same `index`), otherwise you are comparing "
            "two different group axes."
        )
    return float(np.mean(np.abs(target_grid - generated_grid)))


def compute_color_cap(*grids, percentile=99):
    """Percentile over the nonzero values of all grids combined, so a few extreme
    cells do not flatten the rest of the heatmap into a single colour."""
    values = np.concatenate([g[g > 0].ravel() for g in grids])
    if len(values) == 0:
        return None
    return float(np.percentile(values, percentile))


def plot_heatmaps(target_grid, generated_grid, labels, characteristics, layer_name,
                  out_path, color_cap_percentile=99, show=False):
    axis_label = ':'.join(characteristics)
    vmax = (compute_color_cap(target_grid, generated_grid, percentile=color_cap_percentile)
           if color_cap_percentile is not None else None)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, grid, title in zip(axes, [target_grid, generated_grid],
                               ['Target matrix (input)', 'Generated network']):
        im = ax.imshow(grid, cmap='viridis', aspect='auto', vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=6)
        ax.set_xlabel(f'destination ({axis_label})')
        ax.set_ylabel(f'source ({axis_label})')
        extend = 'max' if vmax is not None and grid.max() > vmax else 'neither'
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, extend=extend)
    fig.suptitle(f'Contact matrix: target vs. generated ({layer_name})')
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


def plot_error_distribution(target_grid, generated_grid, layer_name, out_path, show=False):
    """Histogram of (generated - target) per cell. Cells where both grids are 0
    are skipped -- otherwise the spike at 0 (most group pairs have no contact)
    dominates the rest of the distribution."""
    mask = (target_grid > 0) | (generated_grid > 0)
    error = (generated_grid - target_grid)[mask]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(error, bins=50, color="#2563eb", alpha=0.7)
    ax.set_xlabel('error (generated - target)')
    ax.set_ylabel('number of cells')
    ax.set_title(f'Per-cell error distribution ({layer_name})')
    ax.axvline(0, color='black', linewidth=1)
    ax.axvline(error.mean(), color='red', linestyle='--',
              label=f'mean error = {error.mean():.2f}')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------
# Network structure: degree and clustering
# --------------------------------------------------------------------------

def degree_stats(G: nx.DiGraph, count_values=(0, 1)) -> dict:
    """Summary statistics of the out-degree distribution. count_values selects
    which exact degree values you also want node counts for (e.g. (0, 1) for
    isolates and single-contact nodes)."""
    degrees = np.array([d for _, d in G.out_degree()])
    result = {
        'mean': float(degrees.mean()),
        'std': float(degrees.std()),
        'min': int(degrees.min()),
        'max': int(degrees.max()),
        'median': float(np.median(degrees)),
        'q25': float(np.quantile(degrees, 0.25)),
        'q75': float(np.quantile(degrees, 0.75)),
        'q99': float(np.quantile(degrees, 0.99)),
    }
    for v in count_values:
        result[f'count_degree_{v}'] = int((degrees == v).sum())
    return result


def print_degree_stats(stats: dict, layer_name: str):
    print(f"\nDegree statistics ({layer_name}):")
    for k, v in stats.items():
        print(f"  {k}: {v}")


def plot_degree_distribution(G: nx.DiGraph, layer_name: str, out_path, show=False):
    degrees = [d for _, d in G.out_degree()]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(degrees, bins=50, color="#2563eb", alpha=0.7)
    ax.set_xlabel('degree (number of contacts)')
    ax.set_ylabel('number of nodes')
    ax.set_title(f'Degree distribution ({layer_name})')
    ax.axvline(np.mean(degrees), color='red', linestyle='--',
              label=f'mean = {np.mean(degrees):.2f}')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


def mean_clustering(G: nx.DiGraph, sample_size=3000, seed=0) -> float:
    """Mean clustering coefficient over a random sample of nodes.

    Sampling at random (not the first N) matters: ASNU creates nodes grouped by
    demographic, so the first N are always one corner of the population.
    """
    nodes = list(G.nodes())
    if len(nodes) > sample_size:
        rng = np.random.default_rng(seed)
        sample = [nodes[i] for i in rng.choice(len(nodes), sample_size, replace=False)]
    else:
        sample = nodes
    return float(nx.average_clustering(G.to_undirected(), nodes=sample))


def plot_clustering_distribution(G: nx.DiGraph, layer_name: str, out_path, sample_size=3000, show=False, seed=0):
    """Per-node clustering coefficient, on a sample -- exact triangle counting
    over all nodes is too slow for large networks.

    The sample is drawn at random rather than taking the first N nodes: ASNU
    creates nodes grouped by demographic, so the first N are always one corner
    of the population and need not be representative."""
    nodes = list(G.nodes())
    if len(nodes) > sample_size:
        rng = np.random.default_rng(seed)
        sample = [nodes[i] for i in rng.choice(len(nodes), sample_size, replace=False)]
    else:
        sample = nodes
    values = list(nx.clustering(G.to_undirected(), nodes=sample).values())

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(values, bins=50, color="#2563eb", alpha=0.7)
    ax.set_xlabel('clustering coefficient')
    ax.set_ylabel('number of nodes')
    ax.set_title(f'Clustering distribution ({layer_name}, sample n={len(sample)})')
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


def group_sizes(G: nx.DiGraph, characteristics: list, labels: list) -> np.ndarray:
    """Number of nodes per group, aligned to the grid axis.
    Takes the `labels` that target_and_generated_grids() already returns, so
    no separate index has to be threaded around. Labels are built the same way
    matrix_to_grid() builds them ('-'.join of the characteristic values), and
    a group absent from the graph counts 0 rather than raising -- the grid
    axis is the union over target and generated, so it can contain groups the
    network has no nodes for.
    """
    counts = {}
    for _, attrs in G.nodes(data=True):
        key = '-'.join(str(attrs[c]) for c in characteristics)
        counts[key] = counts.get(key, 0) + 1
    return np.array([counts.get(k, 0) for k in labels], dtype=float)
 
 
def mae_per_person(target_grid, generated_grid, sizes) -> float:
    """Mean absolute error expressed per PERSON rather than per matrix cell.
 
    mae() averages |target - generated| over cells, so its value depends on how
    finely the population is split: the same network scored on a 20x20 matrix
    and a 240x240 one gives numbers that differ by ~144x purely because the
    cells got smaller. Dividing the TOTAL absolute error by the number of
    people removes that dependence and reads directly as "contacts per person
    that ended up in the wrong place".
 
    Note the grid counts DIRECTED contacts (row = source), so this is misplaced
    outgoing contacts per person. Halve it if you want undirected contacts.
    """
    if target_grid.shape != generated_grid.shape:
        raise ValueError(
            f"Shape-mismatch {target_grid.shape} vs {generated_grid.shape} -- "
            "build both grids with target_and_generated_grids()."
        )
    total_people = float(np.sum(sizes))
    if total_people == 0:
        return float('nan')
    return float(np.abs(target_grid - generated_grid).sum() / total_people)
 
 
def error_per_person_by_group(target_grid, generated_grid, sizes, labels) -> pd.DataFrame:
    """Per-group breakdown of the per-person error.
 
    For each group g, sums |target - generated| across that group's ROW (its
    outgoing contacts) and divides by the number of people in g. Groups whose
    contacts are hardest to place show up here even when the global figure
    looks acceptable, because a small group with a large deficit contributes
    little to the average but a lot to its own members' experience.
 
    Also reports the signed error, so over- and under-generation are
    distinguishable: a group can have a large absolute error while being
    roughly balanced overall.
    """
    if target_grid.shape != generated_grid.shape:
        raise ValueError(
            f"Shape-mismatch {target_grid.shape} vs {generated_grid.shape} -- "
            "build both grids with target_and_generated_grids()."
        )
    sizes = np.asarray(sizes, dtype=float)
    diff = generated_grid - target_grid
    abs_row = np.abs(diff).sum(axis=1)
    signed_row = diff.sum(axis=1)
    target_row = target_grid.sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        per_person = np.where(sizes > 0, abs_row / sizes, np.nan)
        signed_pp = np.where(sizes > 0, signed_row / sizes, np.nan)
        rel = np.where(target_row > 0, abs_row / target_row, np.nan)
        target_pp = np.where(sizes > 0, target_row / sizes, np.nan)
    return pd.DataFrame({
        'group': labels,
        'n_people': sizes.astype(int),
        'target_per_person': target_pp,
        'abs_error_per_person': per_person,
        'signed_error_per_person': signed_pp,
        'rel_error': rel,
    }).sort_values('abs_error_per_person', ascending=False, ignore_index=True)
 
 
def print_matrix_fidelity(target_grid, generated_grid, sizes, layer_name: str,
                          labels=None, top_n=5):
    """One-line summary in both units, plus the worst-served groups."""
    n = float(np.sum(sizes))
    tot = float(np.abs(target_grid - generated_grid).sum())
    print(f"\nMatrix fidelity ({layer_name}):")
    print(f"  cells                  {target_grid.size:,} "
          f"({target_grid.shape[0]} x {target_grid.shape[1]})")
    print(f"  people                 {n:,.0f}")
    print(f"  target contacts        {target_grid.sum():,.0f} "
          f"({target_grid.sum()/n:.2f} per person)")
    print(f"  generated contacts     {generated_grid.sum():,.0f} "
          f"({generated_grid.sum()/n:.2f} per person)")
    print(f"  total absolute error   {tot:,.0f} "
          f"({tot/max(target_grid.sum(), 1):.1%} of target)")
    print(f"  MAE per cell           {mae(target_grid, generated_grid):,.2f}")
    print(f"  MAE per person         {tot/n:,.3f}   <- scale-free")
    if labels is not None and top_n:
        df = error_per_person_by_group(target_grid, generated_grid, sizes, labels)
        print(f"  worst {top_n} groups (abs error per person):")
        for _, r in df.head(top_n).iterrows():
            print(f"    {r['group']:<28} {r['abs_error_per_person']:8.2f} "
                  f"(target {r['target_per_person']:.2f}/person, "
                  f"n={int(r['n_people']):,})")
 

def _weighted_quantile(values, weights, q):
    """Quantile of `values` where each carries `weights` (e.g. people)."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & (weights > 0)
    if not ok.any():
        return float('nan')
    values, weights = values[ok], weights[ok]
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cum = np.cumsum(weights) - 0.5 * weights
    cum /= weights.sum()
    return float(np.interp(q, cum, values))


def robust_error_stats(target_grid, generated_grid, sizes, labels=None) -> dict:
    """Outlier-resistant companions to mae() and mae_per_person().

    Both means are dominated by a handful of cells: a contact matrix is heavy
    tailed, so a few very large group pairs can carry most of the total error
    while the typical pair is fine. These statistics say what the TYPICAL cell
    and the TYPICAL person look like, and how concentrated the error is.

    Cells where target and generated are both 0 are excluded throughout --
    most group pairs never interact, and including them makes every median 0.

    Keys:
      median_abs_cell / p75 / p90    absolute error per active cell
      median_rel_cell                |err| / target, per cell with target > 0
      median_pp_group                median over GROUPS of error per person
      weighted_median_pp             same, weighted by group size, so it reads
                                     as "the median PERSON's error"
      top1pct_share / top10pct_share fraction of all error in the worst 1%/10%
                                     of cells -- near 1 means a few pairs are
                                     the whole story and the mean is misleading
      gini_error                     0 = error spread evenly over cells,
                                     1 = concentrated in a single cell
    """
    diff = np.abs(generated_grid - target_grid)
    active = (target_grid > 0) | (generated_grid > 0)
    cell = diff[active]
    total = float(diff.sum())

    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(target_grid > 0, diff / target_grid, np.nan)
    rel = rel[np.isfinite(rel)]

    srt = np.sort(cell)[::-1]
    n = len(srt)
    def _share(frac):
        k = max(1, int(round(n * frac)))
        return float(srt[:k].sum() / total) if total else float('nan')

    s = np.sort(cell)
    cum = np.cumsum(s)
    gini = (float((2 * np.arange(1, n + 1) - n - 1).dot(s) / (n * cum[-1]))
            if n and cum[-1] else float('nan'))

    out = {
        'active_cells': int(n),
        'median_abs_cell': float(np.median(cell)) if n else float('nan'),
        'p75_abs_cell': float(np.percentile(cell, 75)) if n else float('nan'),
        'p90_abs_cell': float(np.percentile(cell, 90)) if n else float('nan'),
        'median_rel_cell': float(np.median(rel)) if len(rel) else float('nan'),
        'top1pct_share': _share(0.01),
        'top10pct_share': _share(0.10),
        'gini_error': gini,
    }

    sizes = np.asarray(sizes, dtype=float)
    row_abs = np.abs(generated_grid - target_grid).sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        pp = np.where(sizes > 0, row_abs / sizes, np.nan)
    finite = pp[np.isfinite(pp)]
    out['median_pp_group'] = float(np.median(finite)) if len(finite) else float('nan')
    out['weighted_median_pp'] = _weighted_quantile(pp, sizes, 0.5)
    out['weighted_p90_pp'] = _weighted_quantile(pp, sizes, 0.9)
    return out


def print_robust_stats(target_grid, generated_grid, sizes, layer_name: str):
    """Robust summary printed next to the mean-based figures."""
    r = robust_error_stats(target_grid, generated_grid, sizes)
    n_people = float(np.sum(sizes))
    total = float(np.abs(target_grid - generated_grid).sum())
    print(f"\nRobust error summary ({layer_name}):")
    print(f"  active cells             {r['active_cells']:,} of {target_grid.size:,}")
    print(f"  per cell   mean          {mae(target_grid, generated_grid):10,.2f}")
    print(f"             median        {r['median_abs_cell']:10,.2f}"
          f"   p75 {r['p75_abs_cell']:,.2f}   p90 {r['p90_abs_cell']:,.2f}")
    print(f"             median rel    {r['median_rel_cell']:10.1%}"
          f"   <- typical cell is off by this fraction of its target")
    print(f"  per person mean          {total / n_people:10,.3f}")
    print(f"             median person {r['weighted_median_pp']:10,.3f}"
          f"   p90 {r['weighted_p90_pp']:,.3f}")
    print(f"             median group  {r['median_pp_group']:10,.3f}")
    print(f"  concentration            top 1% of cells hold "
          f"{r['top1pct_share']:.1%} of all error, top 10% hold "
          f"{r['top10pct_share']:.1%}")
    print(f"                           gini {r['gini_error']:.3f}"
          f"  ({'few cells dominate; prefer the medians' if r['gini_error'] > 0.6 else 'error is fairly spread; the mean is representative'})")