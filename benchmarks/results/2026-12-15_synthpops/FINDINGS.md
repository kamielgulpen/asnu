# Step 2 results: ASNU vs classic generators on a SynthPops truth

Run `2026-12-15_synthpops`. Full tables: `report_tables.md`. Figures:
`fig_structure.png`, `fig_sir.png`. Setup: `../../README.md`.

Scope: 3 SynthPops true networks of 5 000 people (mean degree 15.7,
clustering 0.28, mean path 4.05), aggregated to 32 age × sex groups;
5 realisations per generator; 200 SIR runs per network at T = 1.5, 3 and
6 × T_c. Ranges below are min–max over the 15 networks per generator (3 for
the truth), not confidence intervals. All ASNU settings were fixed from the
README before the run and not tuned.

`environment.txt` marks the commit "dirty": at run time `README.md` and
`report.py` were not yet committed. Neither is used by `run.py`.

## 1. All same-input generators reproduce the contact matrix exactly

SBM, DC-SBM and every ASNU variant except `asnu_cliques` hit the input
contact matrix with zero error. Matrix fidelity therefore does not separate
them; structure does. For scale: two independent SynthPops draws of the same
population differ by 0.39 (0.29–0.50) in relative L1 at this resolution, so
much of the matrix at 5 000 people and 32 groups is sampling noise.

## 2. ASNU without communities is an exact-count SBM

`asnu_flat` and `sbm` agree on every structural and epidemic metric within
their ranges (e.g. final size at 3 × T_c: 0.799 vs 0.799; peak step 28.2 vs
28.3), and both match the no-network mean-field final size (0.799). In this
mode ASNU adds nothing beyond the mixing-matrix ODE. That is expected and
serves as a check on the harness.

## 3. With the README community rule, ASNU over-clusters and stretches the network

`asnu_comm` (mean community size t = 1 + ΣB/N ≈ 16.7):

| | truth | asnu_comm |
|---|---|---|
| average clustering | 0.282 | 0.694 (0.671–0.725) |
| mean shortest path | 4.05 | 12.0 (9.6–17.1) |
| P(major), T = 1.5 T_c | 0.27 | 0.03 (0.01–0.07) |
| final size given major, T = 3 T_c | 0.703 | 0.390 (0.116–0.587) |
| peak prevalence given major, T = 3 T_c | 0.195 | 0.025 (0.012–0.036) |
| peak step given major, T = 3 T_c | 28 | 82 (51–113) |

Epidemics are strongly suppressed and slowed, and vary widely between
realisations. Adding `transitivity=0.3` (`asnu_comm_t`) makes all of this
worse (clustering 0.83, path 22). `fully_connect_communities` (`asnu_cliques`)
produces disjoint cliques (giant component 0.8 %) and no outbreaks at any T,
as the README warns.

**Cause: the structure is in ASNU, not in the input.** Rewiring `asnu_comm`
with swaps that keep both the degree sequence and the contact matrix
(`rewired_asnu_comm`) restores SBM-like behaviour on every metric (final size
at 3 × T_c 0.792, path 3.45). The suppression comes from how ASNU arranges
edges, not from anything the data asks for.

**Mechanism (one realisation, seed 1, diagnostic run outside the benchmark):**
87 % of edges fall inside communities. The 13 % between communities are
placed by the Phase B ring search and connect communities that are close on
the ring: median ring distance 3 communities (of 311), 90 % within 10. The
community graph is a one-dimensional ring lattice with diameter 15. That
long-range geometry is an artefact of the ring layout. `bridge_probability`
(0 here, the default) exists to add shortcuts. Its effect belongs to the
step 4 sensitivity analysis.

## 4. Layered ASNU is the closest ASNU variant

Given one contact matrix per setting (household, school, work), which is more
than plain ASNU receives, ASNU gets the mean path length right (4.05 vs 4.05)
and comes close on epidemics at moderate and high T:

| T = 3 T_c | truth | synthpops_resample | asnu_layered | sbm |
|---|---|---|---|---|
| final size given major | 0.703 | 0.695 | 0.747 | 0.799 |
| peak prevalence given major | 0.195 | 0.192 | 0.179 | 0.233 |
| attack-rate error by group | – | 0.050 | 0.053 | 0.096 |

It is still too clustered (0.47 vs 0.28) and under-predicts near threshold
(T = 1.5 T_c: final size 0.24 vs 0.38, attack-rate error 0.14). Overlapping
memberships (one person in a household, a school and a workplace) appear to be
what fixes the path length. A single partition cannot represent them.

## 5. Degree heterogeneity matters for this truth; assumed heterogeneity can mislead

With the true degrees as propensities, `dcsbm_oracle` has the smallest
attack-rate error of all generators at T = 3 and 6 × T_c (0.027 and 0.016)
and the final size closest to the truth at 6 × T_c (0.829 vs 0.815). It peaks
too early, though (11.9 vs 14.6 steps), because it has no clustering.

With an assumed lognormal spread (σ = 0.8) the degree SD is 16.9 against a
true 9.6 (max degree 234 vs 41). The epidemic then peaks far too early near
threshold (step 33 vs 74). A wrong degree assumption can be worse than none.
This is direct input for step 5.

## 6. Other reference points

* Households alone add almost nothing over the SBM (`households_oracle`:
  clustering 0.04). Household edges are 15 % of contacts in this truth.
* `bter_oracle` matches clustering (0.288 vs 0.282) but ignores groups
  (mixing error 0.62).
* Erdős–Rényi is worst on attack rates by group (error 0.18–0.21).

## Limitations

* The truth is SynthPops. Its structure (exact household cliques, sampled
  school and work contacts, no community layer) is a model, not data.
  Results say how well each generator recovers *this* kind of structure.
* One size (N = 5 000) and one grouping (32 groups).
* One ASNU setting per variant, taken from the README. Community count,
  `bridge_probability` and the transitivity variants are for step 4.
* T is scaled by the configuration-model threshold of the truth. The
  2 % major-outbreak cut-off sits just under the small outbreaks of
  `asnu_comm` at 1.5 × T_c (final size given major 0.029), so its P(major)
  there is sensitive to that cut-off.
* The truth has only 3 networks, so its SIR summaries carry sampling noise of
  the order shown by `synthpops_resample`.
