# ASNU — Aggregated Social Network Unpacker

Generate explicit micro-level contact networks from aggregated mixing-pattern data.

ASNU takes two aggregated tables — demographic group sizes, and contact counts
between those groups — and produces a node-and-edge network that reproduces
those aggregates while carrying realistic community structure, reciprocity and
transitivity.

```python
import asnu

comm_file, loss = asnu.create_communities(
    'population.parquet', 'contacts.parquet',
    scale=0.1, fraction_of_communities=0.01, seed=42)

G = asnu.generate(
    'population.parquet', 'contacts.parquet',
    scale=0.1, reciprocity=0.3, transitivity=0.2,
    community_file=comm_file, seed=42)

G.graph.number_of_nodes()
```

---

## Why this exists

Epidemic and diffusion models need a network to run on, but the data that
describes real populations is almost never a network. Contact surveys
(POLYMOD, CoMix), time-use studies and register data all report **aggregated
mixing matrices**: how many contacts a 40–65-year-old woman has with
20–40-year-old men, summed over everyone. Individual-level contact data at
population scale does not exist, and for good reason — it would be
identifying.

Compartmental models consume mixing matrices directly, but they cannot
represent the structure that drives outbreak dynamics: clustering, household
saturation, superspreading, the difference between a contact network that is
one giant component and one that is thousands of tight groups. Agent-based and
network models can represent all of that, but need a network as input.

ASNU sits in the gap. It is a *reconstruction* problem: find an explicit
network whose aggregate mixing matrix matches the observed one. That problem is
underdetermined — many networks share a mixing matrix — so ASNU makes the
remaining degrees of freedom explicit and controllable: community structure,
reciprocity, triadic closure, and the community-size distribution.

**What ASNU is not.** It does not recover the true network. It samples one
network from the family consistent with your aggregates and your structural
choices. Conclusions should be robust across seeds and across reasonable
structural settings; if they are not, that is a finding about your model's
sensitivity rather than about the population.

---

## Installation

```bash
pip install git+https://github.com/kamielgulpen/asnu.git
```

Requires Python ≥ 3.10. Uses `numba` for the refinement kernel — the first run
on a new machine pays a one-off JIT compilation cost.

---

## Input format

**Population file** — one row per demographic group. Every column except
`pop_column` is a group characteristic; the combination defines the group.

| geslacht | lft   | n     |
|----------|-------|-------|
| v        | 20-40 | 61532 |
| v        | 40-65 | 43201 |
| m        | 20-40 | 60884 |

**Contacts file** — one row per ordered group pair. Source columns end in
`src_suffix`, destination columns in `dst_suffix`, and `link_column` holds the
contact count.

| geslacht_src | lft_src | geslacht_dst | lft_dst | n     |
|--------------|---------|--------------|---------|-------|
| v            | 20-40   | m            | 20-40   | 18422 |
| v            | 20-40   | v            | 40-65   | 9310  |

Both accept `.csv`, `.xlsx` and `.parquet`. `scale` shrinks the population
proportionally: `scale=0.1` builds a network a tenth the size, which is the
practical way to prototype before a full run.

---

## The two-stage design

Generation is split deliberately, because the expensive part is reusable.

**Stage 1 — `create_communities`** partitions the population into communities
so that the contacts the community structure can host match the contact budget.
This is the optimisation step and the slow one. The partition is written to
JSON and can be reused across many network realisations.

**Stage 2 — `generate`** places edges, using the partition to decide who is
plausibly in contact with whom, then applies reciprocity and triadic closure.

Splitting them means a sensitivity analysis over `reciprocity` and
`transitivity` does not re-run the optimisation, and `clone_communities` can
scale a partition found at small `scale` up to the full population.

---

## The constraint that governs everything

The single most important thing to understand before using ASNU: **your
contact budget determines your community sizes.** You cannot choose both.

If community `c` holds `t_c` people and everyone in it may contact everyone
else, the number of within-community ordered contacts it can host is
`t_c(t_c − 1)`. Summed over a partition of `N` people into `C`
equal-sized communities, the total contacts the structure can host is

```
total = Σ_c t_c(t_c − 1) = N(t − 1),    t = N/C
```

Matching a contact budget `ΣB` therefore requires

```
t = 1 + ΣB/N        communities of this mean size
C = N/t             this many of them
```

Pick `C` freely and you get one of two failures, both silent:

* `t` too small → the structure physically cannot host the budgeted contacts.
  The generator produces `N(t−1)` edges no matter what, and the shortfall is
  reported as loss that no amount of optimisation removes.
* `t` too large → the structure hosts more contacts than the data calls for,
  and the surplus lands on group pairs that should have none.

Check this before tuning anything else:

```python
sum_B = sum(G.maximum_num_links.values())
t = 1 + sum_B / N
print(f"mean community size should be {t:.2f}, so C = {N/t:,.0f}")
```

A related consequence: **matching the contact matrix and maximising clustering
pull in opposite directions.** Smaller communities match the budget more
precisely and cluster less; larger communities cluster more and over-generate
contacts. There is no setting that maximises both, and which you prioritise
depends on what your model is for.

---

## Key parameters

| Parameter | Effect |
|---|---|
| `scale` | Population scaling. Prototype at 0.01–0.1, run at 1.0. |
| `fraction_of_communities` | `C = fraction × N`. See the constraint above — derive it, don't guess. |
| `reciprocity` | Probability that `u→v` also creates `v→u`. 1.0 for undirected contact data. |
| `transitivity` | Probability of closing a triangle after each edge. Raises clustering. |
| `internal_transitivity` / `external_transitivity` | Separate closure rates within and across communities. |
| `bridge_probability` | Routes some edges between communities. Trades clustering for connectivity. |
| `fully_connect_communities` | Connect every community completely instead of sampling edges. Produces disjoint cliques (transitivity 1.0, no giant component) and ignores the contact budget. |
| `refine_swaps` | Local-search iterations. Gains saturate well before the default on most inputs. |
| `seed` | Reproducibility. Fixed seeds reproduce exactly. |

---

## Validating output

Always check the generated network against the input matrix rather than
trusting the reported loss. `examples/utils.py` provides the tooling:

```python
from utils import (target_and_generated_grids, group_sizes,
                   print_matrix_fidelity, print_robust_stats)

target, generated, labels = target_and_generated_grids(G.graph, target_df, chars)
sizes = group_sizes(G.graph, chars, labels)

print_matrix_fidelity(target, generated, sizes, 'household', labels=labels)
print_robust_stats(target, generated, sizes, 'household')
```

Contact matrices are heavy-tailed, so report medians alongside means — a
handful of large group pairs can carry most of the total error while the
typical pair is fine. `print_robust_stats` reports the concentration (Gini) so
you can tell which summary is representative.

Two diagnostics worth reading first:

* **Generated vs target contacts per person.** If these differ by more than a
  few percent, `C` is wrong and nothing downstream will fix it.
* **Cells with a target but zero generated contacts.** These are group pairs
  the community structure never brought together. A high count means the
  optimiser is concentrating on large pairs and abandoning small ones.

---

## Reproducibility

`seed` propagates through node creation, community refinement and edge
placement; a fixed seed reproduces a network exactly. Because ASNU samples from
a family of consistent networks, results should be reported across several
seeds rather than from one realisation.

Pin `numpy`, `numba` and `scipy` versions when reproducibility across machines
matters — the refinement kernel's behaviour depends on them.

---

## Status

Version 0.1.0. The API is not yet stable; anything not exported in
`asnu.__all__` is internal and may change without notice.

Contributions and bug reports welcome via GitHub issues.

## Citation

If you use ASNU in published work, please cite the repository. A DOI will be
minted for tagged releases.

## License

See `LICENSE`.