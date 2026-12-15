# Layer-by-layer results (truth seed 1)

Run `2026-12-15_layers`, produced by `layers.py`. Each SynthPops layer
(households H, schools S, workplaces W) is aggregated into its own contact
matrix and rebuilt alone. 2 realisations per setting; structure only. The
ASNU grid is the one from the calibration run; each layer is calibrated to its
own average clustering with the same pre-declared rule. The 0.25× community
size is infeasible for H (mean community size 0.8 people) and is listed in
`skipped.csv`.

Values below are means over realisations. `asnu_calibrated` is the per-layer
calibrated grid point; `asnu_readme` is size 1×, bridge 0, transitivity 0.

## The three layers are structurally different

| | H | S | W |
|---|---|---|---|
| edges | 5 520 | 12 082 | 20 115 |
| share of people with ≥1 contact | 0.886 | 0.244 | 0.510 |
| mean degree of active people | 2.5 | 19.8 | 15.8 |
| clustering of active people | 0.68 | 0.07 | 0.45 |
| non-trivial components | 1 475 households (sizes 2–7, exact cliques) | 4 schools (210–420) | 166 workplaces |

Layers barely share edges (H∩S 10, H∩W 15, S∩W 0).

## Households: ASNU with census household sizes reproduces the layer

`asnu_census` (fully connected communities whose number and size distribution
are the true household sizes, passed through `create_communities(size_counts=…)`):

| H | truth | asnu_census | asnu_calibrated | bter_oracle | sbm |
|---|---|---|---|---|---|
| average clustering | 0.605 | 0.605 | 0.602 | 0.605 | 0.001 |
| households (components) | 1 475 | 1 474 | 1 437 | 959 | 93 |
| component-size distance (W1) | – | 0.004 | 0.109 | 1.075 | 45.5 |
| degree-distribution distance (W1) | – | 0.007 | 0.098 | 0.208 | 0.095 |
| contact-matrix error | – | 0.062 | 0.000 | 0.489 | 0.000 |
| all components cliques | yes | yes | no | no | no |

The household size distribution is census information, so this is realistic
input. The trade-off is a 6 % contact-matrix error: the size-count term
competes with the age mix inside households. Plain calibrated ASNU keeps the
matrix exact and gets close on the rest.

## Schools and workplaces: ASNU spreads contacts over too many people

| | S truth | S asnu_calibrated | S dcsbm_oracle | W truth | W asnu_calibrated | W bter_oracle |
|---|---|---|---|---|---|---|
| share active | 0.244 | 0.594 | 0.244 | 0.510 | 0.730 | 0.505 |
| mean degree of active | 19.8 | 8.1 | 19.8 | 15.8 | 11.0 | 15.9 |
| degree-distribution distance | – | 2.05 | 0.34 | – | 2.31 | 0.37 |
| contact-matrix error | – | 0.000 | 0.000 | – | 0.000 | 0.349 |

Within an age × sex group only some people take part in a layer: among adults
only teachers are in S, and only the employed are in W. ASNU gives every member
of a group an equal chance of the group's contacts, so it creates many people
with a few school or work contacts instead of a few people with many. Only
generators that know true degrees (DC-SBM, BTER oracles) get participation
right, and of those only the DC-SBM keeps the contact matrix exact.

**This does not need degree data.** The share of each group that is active
in a layer (school enrolment and employment rate by age and sex) is standard
census information. An ASNU option that restricts a layer's edges to a given
active fraction per group would address it. That is a concrete, cheaper
alternative to full degree control for step 5.

## Schools: low clustering in large closed groups is out of reach

The S truth is four closed schools with near-random mixing inside (clustering
0.016). No grid point reaches it (best 0.051; 0 points within tolerance). Low
clustering in ASNU comes only from large communities plus many bridges, which
also destroys the closed-school structure (calibrated S: 28 components, giant
0.58 vs 4 schools, giant 0.08).

## Per-layer calibration used in the held-out run

| layer | size multiplier | bridge_probability | transitivity | clustering achieved / target |
|---|---|---|---|---|
| H | 0.5 | 0.0 | 0.3 | 0.602 / 0.605 (8 points within tolerance) |
| S | 4.0 | 0.8 | 0.0 | 0.051 / 0.016 (none within tolerance) |
| W | 0.25 | 0.8 | 0.1 | 0.225 / 0.228 (1 point within tolerance) |
