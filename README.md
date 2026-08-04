# ASNU

**Aggregated Social Network Unpacker** — generate micro-level social networks from aggregated mixing-pattern data.

Contact data is usually published in aggregate: how many people are in each demographic group, and how many contacts occur between each pair of groups. ASNU "unpacks" those aggregates into an explicit network of individual nodes and edges that reproduces them, while adding the structure real social networks have — communities, reciprocity, and transitivity.

## Installation

```bash
pip install asnu
```

The community refinement step is much faster with [numba](https://numba.pydata.org/) installed. It is optional — without it the same algorithm runs in pure Python, correctly but far more slowly:

```bash
pip install "asnu[speed]"
```

From source:

```bash
git clone https://github.com/kamielgulpen/asnu.git
cd asnu
pip install -e ".[speed,dev]"
```

## Input data

ASNU reads `.csv`, `.xlsx`, and `.parquet`. Two files are required.

### 1. Population file

One row per demographic group. Every column except the population column is treated as a group *characteristic*, and the combination of characteristics must be unique per row.

```csv
age,region,n
young,north,4200
young,south,3800
old,north,2900
old,south,3100
```

The population column is `n` by default; override it with `pop_column`.

### 2. Interaction file

One row per ordered pair of groups, giving the number of contacts from the source group to the destination group. Source columns end in `_src`, destination columns in `_dst`, and the characteristic names between the suffixes must match the population file exactly.

```csv
age_src,region_src,age_dst,region_dst,n
young,north,young,north,15000
young,north,old,north,4200
old,north,young,north,4200
old,north,old,north,6100
```

Override the conventions with `src_suffix`, `dst_suffix`, and `link_column`. Multiple rows for the same group pair are summed, so pre-aggregation is not required.

## Quick start

Generate a network with no imposed community structure:

```python
import asnu

G = asnu.generate(
    'pops.csv', 'links.csv',
    scale=1.0,           # 0.1 builds a network a tenth the size
    reciprocity=0.3,     # P(edge u->v also creates v->u)
    transitivity=0.2,    # P(closing a triangle after placing an edge)
    seed=42,
)

print(G.graph.number_of_nodes(), G.graph.number_of_edges())
```

`G` is a `NetworkXGraph`; the underlying `networkx.DiGraph` is `G.graph`, so all of NetworkX is available:

```python
import networkx as nx
nx.average_clustering(G.graph.to_undirected())
```

### With community structure

Deriving communities is a separate step, because the partition is expensive to compute and worth reusing across runs:

```python
comm_file, loss = asnu.create_communities(
    'pops.csv', 'links.csv',
    scale=1.0,
    fraction_of_communities=0.01,   # ~100 nodes per community
    refine_swaps=300_000,
    seed=42,
)

G = asnu.generate(
    'pops.csv', 'links.csv',
    scale=1.0, reciprocity=0.3, transitivity=0.2,
    community_file=comm_file,
    bridge_probability=0.05,        # small-world shortcuts between communities
    seed=42,
)
```

`loss` is the residual `sum |achieved - budget|` over group pairs — lower means the partition better satisfies the contact budget. Increase `refine_swaps` to push it down.

### Scaling a partition up

Refinement on a very large population is slow. Instead, build the partition at a small scale and clone it up:

```python
comm_file, loss = asnu.clone_communities(
    old_nodes_path='nodes_at_small_scale.csv',   # needs a 'community_id' column
    pops_path='pops.csv',
    scale_old=0.01,
    scale_new=0.1,
    seed=42,
)
```

## API

| Function | Purpose |
| --- | --- |
| `generate(...)` | Build the full network. Returns a `NetworkXGraph`. |
| `create_communities(...)` | Derive and refine a partition. Returns `(json_path, loss)`. |
| `clone_communities(...)` | Scale an existing partition up. Returns `(json_path, loss)`. |
| `NetworkXGraph` | Graph wrapper; `.graph` is the `nx.DiGraph`, `.finalize()` saves, `.load()` reloads. |
| `set_seed(seed)` | Seed ASNU's generators directly. |

### Key `generate` parameters

- `scale` — population scaling factor; group proportions are preserved by stratified allocation.
- `reciprocity`, `transitivity` — probabilities in `[0, 1]`.
- `internal_transitivity` / `external_transitivity` — separate triangle-closing probabilities for within-community and cross-community closures. `-1.0` inherits `transitivity`.
- `bridge_probability` — chance of routing an edge to a random other community. Requires more than one community.
- `fill_unfulfilled` — run a final pass to complete group pairs still short of target (default `True`).
- `base_path` — output directory. **This directory is deleted and recreated on every call.**
- `seed` — pass an integer for reproducible output.

## Reproducibility

Passing `seed` makes a run deterministic. ASNU uses its own private random generators, so seeding it will not disturb your global `random` or `numpy.random` state:

```python
G1 = asnu.generate('pops.csv', 'links.csv', 1.0, 0.3, 0.2, seed=7, base_path='a')
G2 = asnu.generate('pops.csv', 'links.csv', 1.0, 0.3, 0.2, seed=7, base_path='b')
assert sorted(G1.graph.edges()) == sorted(G2.graph.edges())
```

Without `seed`, output varies between runs.

## Saving and loading

`generate` calls `finalize()` automatically, writing a compressed `graph.npz` to `base_path`:

```python
G = asnu.NetworkXGraph.load('graph_data')
```

Only graph structure and node attributes round-trip. Community assignments live in the JSON written by `create_communities`.

## Development

```bash
pip install -e ".[speed,dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
