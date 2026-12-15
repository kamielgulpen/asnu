# Step 4 sensitivity grid and calibration (truth seed 1)

Run `2026-12-15_calibration`, produced by `calibrate.py` with
`config.toml` [calibration]. Grid: community size {0.25, 0.5, 1, 2, 4} × the
README rule, `bridge_probability` {0, 0.05, 0.1, 0.2, 0.4, 0.8},
`transitivity` {0, 0.1, 0.3}. 2 realisations per point, 100 SIR runs per
network per T. Communities are built once per (size, realisation) and reused,
as ASNU intends. Figure: `fig_sensitivity.png`. Truth seed 1: clustering
0.307, mean path 4.21.

All numbers here are on the calibration truth itself. Out-of-sample results
on seeds 2 and 3 come later.

## What each setting does

* **`bridge_probability` dominates.** It lowers clustering and path length
  and raises peak prevalence and P(major) almost monotonically. At its
  default of 0, every combination of the other settings has paths of 9.7–18.9
  (truth 4.2) and peak prevalence of 0.01–0.04 at T = 3 T_c (truth 0.19).
  Already at 0.05 the path drops to 4.7–6.9.
* **Community size** mainly sets clustering: at bridge 0.1 and transitivity
  0, clustering is 0.58 / 0.60 / 0.62 / 0.50 / 0.33 for 0.25× … 4×. Its
  effect on epidemics is small once bridges are present.
* **`transitivity`** hurts at bridge 0 (path up to 18.9, final size down to
  0.04–0.07 at T = 3 T_c). At high bridge it raises clustering back
  (0.25×, bridge 0.8: 0.21 → 0.27 → 0.31 for transitivity 0 → 0.1 → 0.3).
  That makes it the one setting that restores clustering after bridges have
  spread the edges out.

## Calibration

Rule fixed before the run: minimise |mean clustering − 0.307|. Two grid
points fall within the 0.02 tolerance:

| | 0.25×, bridge 0.8, trans 0.3 (selected) | 4×, bridge 0.1, trans 0 | truth |
|---|---|---|---|
| average clustering | 0.305 | 0.326 | 0.307 |
| mean path (held out) | 4.10 | 4.28 | 4.21 |
| degree SD (held out) | 12.4 | 9.1 | 9.6 |
| P(major), 1.5 T_c | 0.32 | 0.19 | 0.17 |
| final size given major, 1.5 T_c | 0.389 | 0.255 | 0.378 |
| final size given major, 3 T_c | 0.656 | 0.753 | 0.681 |
| peak prevalence given major, 3 T_c | 0.210 | 0.174 | 0.187 |
| attack-rate error by group, 1.5 / 3 / 6 T_c | 0.034 / 0.037 / 0.044 | 0.123 / 0.077 / 0.107 | – |

* Matching clustering also fixed path length, which was not a target.
* The selected point's attack-rate errors are close to the spread between
  two SynthPops draws in step 2 (0.034–0.056).
* **Clustering alone does not identify the epidemic.** The two consistent
  points differ by 3–4× in attack-rate error and disagree on P(major) near
  threshold. The pre-declared tie-break happened to pick the better one.
  Another target statistic (or per-layer calibration) is needed to make this
  robust.
* The selected point has a wider degree spread than the truth (SD 12.4 vs
  9.6): transitivity at high bridge rates adds edges to already-connected
  nodes.

## Implication for the package

The default `bridge_probability=0` gives the ring-lattice geometry in every
configuration tested. A non-zero default, or a warning, would avoid it.
Whether 0.05–0.2 is a sensible default range needs checking on other truths.
