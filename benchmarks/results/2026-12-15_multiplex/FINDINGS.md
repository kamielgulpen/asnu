# Multiplex: how the layers relate, held-out evaluation

Run: `python multiplex_eval.py config.toml results/2026-12-15_multiplex`, then
`python report_multiplex.py results/2026-12-15_multiplex` (tables in
`report_tables.md`, figure `fig_multiplex_sir.png`). Settings are in the copied
`config.toml`, environment in `environment.txt`.

Design:

- **Truths:** SynthPops draws 2 and 3, 5,000 people, layers H, S and W. Seed 1 was used for
  every calibration step, so these two truths are held out.
- **Null:** for each truth, 20 copies where every layer is shuffled separately.
  People are permuted within their age × sex group, so each layer keeps its own
  contact matrix and degree sequence, but the link between a person's role in one
  layer and their role in another is broken.
- **Layered generators:** each layer is built from its own contact matrix and the
  layers are merged. The generators are ASNU (README rule, calibrated settings per
  layer, and census household sizes), SBM, the DC-SBM oracle and the BTER oracle.
- **Union generators:** built from the merged contact matrix only. These are calibrated ASNU
  (0.25×, bridge 0.8, transitivity 0.3 from the calibration step), SBM and the BTER
  oracle.
- **Realisations:** 5 per generator per truth.
- **SIR:** 200 runs per network. T is a multiple of the truth's configuration-model
  threshold T_c, so all networks of one seed share the same absolute T. There are two
  modes. In the first, T is equal in every layer. In the second, household T is 2×
  that of the other layers, capped at 0.95. The factor of 2 is an assumption, not
  an estimate, and union networks can't run this mode.

Ranges in brackets are the min–max over the per-seed means. With 2 truths they
show seed-to-seed spread, not a confidence interval.

## 1. The real layers are linked beyond age and sex

| measure | truth (seeds 2, 3) | shuffle null mean | z |
|---|---|---|---|
| Spearman correlation of S-degree and W-degree | −0.536, −0.541 | −0.321, −0.325 | −31, −32 |
| share of people with contacts in both S and W | 0.000 | 0.049, 0.051 | −43, −34 |
| efficiency of the union without H | 0.029, 0.034 | 0.123, 0.117 | −20, −13 |
| H–S, H–W degree correlation, efficiency of the full union | — | — | \|z\| ≤ 2.1 |

In SynthPops, school and work are disjoint: nobody has contacts in both. Age and
sex alone predict some overlap (5% of people in the null), but the truth has
none. As a result, **households are the only bridge between the school world and
the work world**. Without H, the truth's efficiency drops to 0.03, against 0.12
when roles are shuffled. The full union has the same efficiency as the null, so
this structure is invisible in whole-network summaries. It shows only when the
layers are looked at together.

This is a property of the SynthPops truth, not necessarily of real populations
(students who work, teachers who are parents). Here, though, it is the
structure a generator would have to reproduce.

## 2. Which generators keep it

| generator | S–W degree corr. | active in S and W | efficiency without H |
|---|---|---|---|
| truth | −0.54 | 0.000 | 0.03 |
| shuffle null | −0.32 | 0.050 | 0.12 |
| ASNU layered (README, calibrated, census) | −0.34 to −0.35 | 0.37–0.41 | 0.19–0.25 |
| SBM layered | −0.36 | 0.47 | 0.27 |
| DC-SBM layered oracle | −0.53 | 0.000 | 0.11 |
| BTER layered oracle | −0.54 | 0.000 | 0.09 |

- **ASNU and SBM sit at the null on degree correlation and far beyond it on
  overlap.** 37–47% of people have contacts in both school and work, against 0%
  in the truth. The extra overlap comes from the participation gap found in the
  layer analysis (`2026-12-15_layers`). Too many people are active in each layer,
  each with too few contacts. Each layer is generated independently, so who is
  active in S is independent of who is active in W.
- **The two oracles get both right** because they are given every person's true
  degree in every layer, including the zeros. That information isn't in the
  input ASNU receives.
- **Implication for step 5:** the missing control isn't the shape of the degree
  distribution. It's *who takes part in which layer*. A per-person (or
  per-group) layer-membership input, such as enrolment or employment status taken
  from census data and applied jointly across layers, would fix the overlap
  and the H-bridge. Per-group active fractions applied to each layer
  independently would fix participation but not the overlap, unless membership
  is drawn jointly.

## 3. Does the cross-layer structure matter for epidemics?

Compare the truth with its own shuffle null. Both have identical layers up to
relabelling within groups.

| equal T, T = 1.5 T_c | truth | shuffle null |
|---|---|---|
| final size given major | 0.387 | 0.423 |
| peak prevalence | 0.040 | 0.060 |
| peak step | 71 | 54 |

Near threshold, breaking the school/work separation makes the epidemic **24%
faster to peak, with a 50% higher peak**. At 3 and 6 T_c the shuffled final size is
*lower* (0.68 against 0.71, 0.79 against 0.82). The per-group attack-rate error of
the null is 0.03–0.04 in every setting. So a generator that reproduces every
layer exactly, but not how the layers relate, still carries an error of this size.
That is the floor for any generator given only per-layer, group-level inputs.

## 4. Held-out results by generator

Per-group attack-rate error (mean absolute difference from the truth, over the 32
groups), equal T:

| generator | 1.5 T_c | 3 T_c | 6 T_c | peak step at 1.5 T_c (truth 71) |
|---|---|---|---|---|
| shuffle null (floor) | 0.038 | 0.032 | 0.034 | 54 |
| ASNU union, calibrated | 0.038 | 0.061 | 0.048 | 42 |
| ASNU layered, README | 0.135 | 0.049 | 0.092 | 95 |
| ASNU layered, calibrated | 0.033 | 0.050 | 0.084 | 62 |
| ASNU layered, census | 0.034 | 0.052 | 0.086 | 66 |
| SBM (union or layered) | 0.024 | 0.090 | 0.110 | 82 |
| DC-SBM layered oracle | 0.060 | 0.020 | 0.012 | 61 |
| BTER layered oracle | 0.033 | 0.011 | 0.009 | 61 |
| BTER union oracle | 0.042 | 0.033 | 0.055 | 58 |

**Calibrated ASNU against BTER.** Calibrated ASNU was tuned on seed 1 to clustering
only and needs no degree data. Its structure carries over to the held-out
truths: union clustering 0.298 against 0.270, mean path 3.99 against 4.02,
contact-matrix error 0.000. Near threshold its attack-rate error equals the null
floor (0.038), and it is comparable to the union BTER oracle at 1.5 and 6 T_c.
BTER is better at 3 T_c (0.033 against 0.061). Calibrated ASNU fails on timing.
Its degree SD is 13.6 against 9.6, so epidemics peak too early (step 42 against 71)
and too high (0.073 against 0.040). BTER's advantage comes from oracle degrees,
and it pays for them with a contact-matrix error of 0.58 (union) or 0.29
(layered). That error is a property of BTER, which doesn't take a group mixing
matrix.

**Layered against union.** Building layer by layer is clearly better for the
oracle generators (BTER 0.011 against 0.033 at 3 T_c). For ASNU it helps near
threshold and in timing (peak step 62 against 42) but is worse at 6 T_c (0.084
against 0.048). There, too many people active in both S and W likely make the epidemic
too large (final size 0.90 against 0.82). The census household variant matches
the calibrated one, so getting households exactly right (`2026-12-15_layers`) is
not what limits ASNU here.

**Household-weighted mode** (household T = 2×): the ordering is the same. Errors
are smaller for every generator at 1.5 T_c (calibrated ASNU 0.018, BTER oracle 0.013,
null 0.016), because household transmission dominates and households are the
best-reproduced layer.

**The README default is the worst ASNU variant** in every setting. Near threshold
its error is 0.135, and its epidemics peak at step 95 against 71. This repeats the
step 2 finding: ring-local bridging slows spread.

## Limits

- One synthetic truth model (SynthPops, Seattle defaults). The disjoint S/W
  structure in section 1 comes from how SynthPops assigns roles.
- Two held-out truths. Seed-to-seed ranges are reported, but two points can't
  give a variance.
- The household T ratio of 2 is an illustrative assumption.
- The layered ASNU settings were chosen on seed 1 from the layer grid
  (`2026-12-15_layers`). The union calibrated point comes from
  `2026-12-15_calibration`. Neither was tuned on seeds 2 or 3.
