# Step 2 benchmark: ASNU against classic network generators

This folder is separate from the `asnu` package. It compares ASNU with
other ways of building a contact network from the same aggregated input, on
network structure and on SIR epidemics.

## Design

**A known true network.** A SynthPops population (households, schools,
workplaces; Seattle defaults) is the truth. It is aggregated into exactly
what ASNU takes — group sizes and contact counts per pair of groups (age band
× sex, 32 groups) — and every generator rebuilds a network from that. Each
rebuild is compared with the truth. This is the one setting where the true
network is known; the caveat is that the truth is SynthPops's own model of
social structure (exact cliques, no community layer), not real contact data.
Step 3 (SocioPatterns) addresses real data.

**Generators** (`bench/generators.py`), in three families:

| family | generator | input |
|---|---|---|
| reference | `synthpops_resample` — a fresh SynthPops draw, new seed | SynthPops's full census inputs. The ceiling: the variation between two draws of the true process |
| reference | `meanfield` — multi-group final-size relation | contact matrix only, no network (epidemic outcomes only) |
| classic | `er` — Erdős–Rényi G(N, M) | edge count only |
| classic | `sbm` — SBM with exact edge counts per group pair | same as ASNU |
| classic | `dcsbm_assumed` — degree-corrected SBM, lognormal propensities (σ = 0.8) | same as ASNU + an **assumed** degree spread |
| oracle | `dcsbm_oracle` — DC-SBM with true degrees | + true degree sequence |
| oracle | `households_oracle` — true households + SBM for the rest | + true household partition |
| oracle | `bter_oracle` — simplified BTER | true degrees and clustering-by-degree; ignores groups |
| ASNU | `asnu_flat` — no communities | same input |
| ASNU | `asnu_comm` — communities, transitivity 0 | same input |
| ASNU | `asnu_comm_t` — communities, transitivity 0.3 | same input |
| ASNU | `asnu_cliques` — `fully_connect_communities=True` | same input |
| ASNU | `asnu_layered` — ASNU per layer (H, S, W), combined | **one contact matrix per layer** (more than plain ASNU gets) |
| ASNU | `rewired_asnu_comm` — `asnu_comm` with mixing-preserving edge swaps | same input; isolates the effect of ASNU's clustering |

Oracle generators read data from the truth that ASNU does not get. They are
reference points for "what would this extra data buy", not competitors.

ASNU settings follow the README: `reciprocity=1` (contacts are undirected and
the input is symmetric), community count from `t = 1 + ΣB/N`, `C = N/t`,
300 000 refinement swaps. They were fixed before any results were seen and
were not tuned to the truth.

**Epidemics** (`bench/sir.py`). Discrete-time SIR on the undirected network:
each step an infectious node infects each susceptible neighbour with
probability β, then recovers with probability γ = 0.2. Transmissibility T is
set at 1.5, 3 and 6 times the true network's configuration-model threshold
`T_c = <k>/(<k²> − <k>)`, and the same β is used on every network built from
that truth. 200 runs per network, one random initial case; a run with final
size above 2 % is a major outbreak.

The simulator is validated against exact results (`tests/test_sir.py`):
single-edge transmissibility, the ER final-size relation `z = 1 − exp(−cTz)`,
and per-group attack rates on a two-group SBM against the multi-group
final-size relation. A deliberately wrong β formula fails these tests.

**Replication.** 3 true networks (SynthPops seeds 1–3) × 5 realisations per
generator. Seeds are derived from (truth seed, generator, realisation) with
`numpy.random.SeedSequence`; every run is reproducible.

All settings are in `config.toml`; the code has no defaults for them.

## Metrics

Structure (`bench/metrics.py`): degree mean, SD and max; average clustering
and transitivity; giant-component fraction; mean shortest path (200 sampled
sources); contact-matrix error `Σ|B_gen − B_true| / ΣB_true`; Wasserstein-1
distance between degree distributions.

Epidemics: probability of a major outbreak; final size, peak prevalence and
peak time among major outbreaks; attack-rate error by group (population-
weighted mean of |attack rate − true attack rate|, against the true network
with the same seed).

## Running

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.lock.txt && .venv/bin/pip install -e ..
.venv/bin/python -m pytest tests
.venv/bin/python run.py config.toml results/<name>
.venv/bin/python report.py results/<name>
```

A full run takes about 7 minutes on 4 cores. Each results folder holds the
config used, package versions and git commit (`environment.txt`), raw SIR runs,
per-network metrics, `report_tables.md` and figures.

## Results

See `results/2026-12-15_synthpops/FINDINGS.md`.
