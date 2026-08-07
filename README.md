# ASNU — Aggregated Social Network Unpacker

Generate micro-level contact networks from aggregated mixing-pattern data.

ASNU takes two tables — demographic group sizes and contact counts between
those groups — and builds an explicit node-and-edge network that reproduces
those aggregates, with community structure, reciprocity and transitivity.

```python
import asnu

comm_file, loss = asnu.create_communities(
    'population.parquet', 'contacts.parquet',
    scale=0.1, fraction_of_communities=0.01, seed=42)

G = asnu.generate(
    'population.parquet', 'contacts.parquet',
    scale=0.1, reciprocity=0.3, transitivity=0.2,
    community_file=comm_file, seed=42)
```

## Background

Epidemic and diffusion models often need a network, but population-level
contact data is almost always aggregated. Contact surveys (POLYMOD, CoMix),
time-use studies and register data report mixing matrices — how many contacts
one demographic group has with another — not who is connected to whom.
Individual-level contact data at population scale generally does not exist.

Compartmental models use mixing matrices directly but cannot represent
clustering, household saturation or the difference between a single giant
component and many tight groups. Network and agent-based models can, but need
a network to start from.

ASNU reconstructs one. The problem is underdetermined — many networks share a
mixing matrix — so the remaining freedom is exposed as parameters: community
structure, reciprocity, triadic closure, and community sizes.

It does not recover the true network. It samples one network consistent with
your aggregates and your structural choices, so results are worth checking
across seeds and across reasonable settings.

## Installation

```bash
pip install git+https://github.com/kamielgulpen/asnu.git
```

Python ≥ 3.10. The refinement kernel uses `numba`, so the first run on a new
machine pays a one-off compilation cost.

## Input format

**Population file** — one row per demographic group. Every column except
`pop_column` is a group characteristic.

| geslacht | lft   | n     |
|----------|-------|-------|
| v        | 20-40 | 61532 |
| v        | 40-65 | 43201 |
| m        | 20-40 | 60884 |

**Contacts file** — one row per ordered group pair. Source columns end in
`src_suffix`, destination columns in `dst_suffix`, and `link_column` holds the
count.

| geslacht_src | lft_src | geslacht_dst | lft_dst | n     |
|--------------|---------|--------------|---------|-------|
| v            | 20-40   | m            | 20-40   | 18422 |
| v            | 20-40   | v            | 40-65   | 9310  |

Both accept `.csv`, `.xlsx` and `.parquet`. `scale` shrinks the population
proportionally — `scale=0.1` builds a tenth-size network, which is the
practical way to prototype before a full run.

## How it works

Generation happens in two stages, kept separate because the first is the
expensive one and its output is reusable.

`create_communities` partitions the population so the contacts the structure
can host match the contact budget, and writes the partition to JSON.

`generate` places edges, using the partition to decide who is plausibly in
contact with whom, then applies reciprocity and triadic closure.

A sensitivity analysis over `reciprocity` and `transitivity` therefore reuses
one partition, and `clone_communities` scales a partition found at small
`scale` up to the full population.

## Parameters

| Parameter | Effect |
|---|---|
| `scale` | Population scaling. Prototype at 0.01–0.1, run at 1.0. |
| `fraction_of_communities` | `C = fraction × N`. See the note below. |
| `reciprocity` | Probability that `u→v` also creates `v→u`. Use 1.0 for undirected contact data. |
| `transitivity` | Probability of closing a triangle after each edge. |
| `internal_transitivity` / `external_transitivity` | Separate closure rates within and across communities. |
| `bridge_probability` | Routes some edges between communities, trading clustering for connectivity. |
| `fully_connect_communities` | Connect each community completely rather than sampling edges. Gives disjoint cliques and ignores the contact budget. |
| `refine_swaps` | Local-search iterations. Gains typically saturate well before large values. |
| `seed` | Fixed seeds reproduce a network exactly. |

### Choosing the number of communities

Community size and the contact budget are linked. If a community of `t` people
can host `t(t−1)` ordered contacts, then across a partition of `N` people the
structure can host about `N(t−1)` in total. Matching a budget of `ΣB` contacts
means

```python
t = 1 + sum(budget.values()) / N     # mean community size
C = N / t                            # number of communities
```

Setting `C` much larger gives communities too small to host the budgeted
contacts; much smaller over-generates. Worth computing once per input rather
than guessing.

Related: smaller communities match the contact matrix more closely but cluster
less, so matching and clustering trade off against each other.

## Validating output

Check the generated network against the input matrix rather than relying on
the reported loss. `examples/utils.py` has the tooling:

```python
from utils import (target_and_generated_grids, group_sizes,
                   print_matrix_fidelity, print_robust_stats)

target, generated, labels = target_and_generated_grids(G.graph, target_df, chars)
sizes = group_sizes(G.graph, chars, labels)

print_matrix_fidelity(target, generated, sizes, 'household', labels=labels)
print_robust_stats(target, generated, sizes, 'household')
```

Contact matrices are heavy-tailed, so medians are usually more informative than
means — a few large group pairs can carry most of the error while typical pairs
are fine. `print_robust_stats` reports how concentrated the error is, which
tells you which summary to trust.

Two things worth looking at first: whether generated and target contacts per
person agree (if not, `C` is off), and how many group pairs have a target but
zero generated contacts (these are pairs the community structure never brought
together).

## Reproducibility

`seed` propagates through node creation, community refinement and edge
placement, so a fixed seed reproduces a network exactly. Since ASNU samples
from a family of consistent networks, report results across several seeds
rather than one realisation.

Pin `numpy`, `numba` and `scipy` versions if you need reproducibility across
machines.

## Status

Version 0.1.0, API not yet stable. Anything not exported in `asnu.__all__` is
internal and may change.

Bug reports and contributions welcome via GitHub issues.

## Citation

If you use ASNU in published work, please cite the repository. A DOI will be
minted for tagged releases.

## License

See `LICENSE`.