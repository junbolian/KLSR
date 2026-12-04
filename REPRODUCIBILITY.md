# Reproducibility notes — KLSR v1.1.0 (ASOC-D-26-05194, round 2)

This document records the random-seed scheme, the complete parameter configuration
for every algorithm, the analysis-script inventory, and the baseline implementations
needed to reproduce the CEC2017 ablation and diagnostic results in the paper. All
values below are the defaults set in the source files cited; no number here is
hand-entered independently of the code.

---

## (i) Implementation & version identifier

- Tag: **v1.1.0**, repository `github.com/junbolian/KLSR`.
- Operator: `KLSR.m`, `KLSR_fitModel.m` (local random-feature (RFF) ridge surrogate
  + stall-triggered reflection with monotone acceptance).
- Hosts and their KLSR-augmented counterparts: `CSO.m`/`CSO_KLSR.m`,
  `GA.m`/`GA_KLSR.m`, `JADE.m`/`JADE_KLSR.m`, `PSO.m`/`PSO_KLSR.m`.

---

## (ii) Random seeds

The seed scheme is set inside each driver script; the main four-host comparison
(`S6_run_compare_collect_raw.m`) is representative:

- A fixed **master seed** is set once, then per-run seeds are drawn with `randi`:
  `master_seed = 20260127; rng(master_seed); seeds = randi(2^31-1, R, 1);`
  (`S6_run_compare_collect_raw.m:46-49`).
- Each individual run is seeded with `rng(seed, 'twister')` before it starts
  (`S6_run_compare_collect_raw.m:131`), and **the same `seeds` vector is used for
  the baseline and the KLSR-augmented run** of every algorithm, so all compared
  methods see identical seeds on identical functions
  (`S6_run_compare_collect_raw.m:81, 91, 99`).
- The ablation and diagnostic drivers (`S11`, `S23`/`S30`, `S25`, `S27`/`S28`,
  `S29`, `S31`–`S33`) follow the same pattern (fixed master seed → `randi` per-run
  seeds, shared across all methods); each script states its own master seed and run
  count `R` at the top.
- **Application runs** (UAV / SVM / feature selection) use a per-run seed
  `rng(seed0 + r)` with `seed0 = 42`; see `DATASETS.md` for the per-study detail.

---

## (iii) Complete parameter configurations

### CEC2017 benchmark protocol (`S6_run_compare_collect_raw.m`)

| Setting | Value | Source |
|---|---|---|
| Dimension `d` | 50 (ablation/diagnostic studies also 10/30) | `S6:23` |
| Population `N` | 100 | `S6:24` |
| Independent runs `R` | 10 (four-host comparison); 30 (ablation/diagnostic studies) | `S6:25` |
| Evaluation budget `MaxFEs` | `10000 * d` (= 500 000 at d=50) | `S6:30` |
| Iterations `MaxIt` | `floor(MaxFEs / N)` (= 5000 at d=50, N=100) | `S6:31` |
| Functions | CEC2017 F01–F30 **excluding F02** (29 functions) | `S6:27-28` |
| Budget discipline | evaluations spent by KLSR are charged to the shared `MaxFEs` | — |

### KLSR operator defaults (identical across all four hosts)

Set at the top of each `*_KLSR.m` (e.g. `CSO_KLSR.m:11-40`) and in `KLSR.m:20-28`:

| Parameter | Value | Meaning |
|---|---|---|
| `tau` | 50 | surrogate refit period (generations) |
| `p0` → `p1` | 0.30 → 0.10 | reflection probability, annealed over the run |
| `stall_T` | 7 | per-individual stall length that arms a reflection |
| `only_on_stall` | true | reflections proposed only when progress plateaus |
| `stallG` | 20 | global-stall counter for triggering |
| `quota` | 0.10 | max fraction of the population reflected per call |
| `alpha` | [1, 0.5, 0.25] | mirror reflection step sizes (candidate order) |
| `max_evals` | 2 | extra objective evaluations per KLSR call (E=2) |
| `bound_mode` / `bound` | 'clip' | boundary handling = projection (clip to box) |
| `qmin` / `fit.quality_min` | 0.6 | surrogate R² gate below which the mirror is not used |
| `fit.D` | 128 | number of random Fourier features |
| `fit.sigma` | 1.0 | RFF kernel bandwidth |
| `fit.lambda` | 1e-3 | ridge regularization |
| `fit.k` | `min(3*d, 200)` | nearest neighbours used for the local fit |
| `fit.df` | inf | (feature degrees-of-freedom cap; off) |
| `arch_max` | 500 | evaluated-sample archive cap |
| `warmup` | `max(100, round(0.02*MaxIt))` | generations before the first fit |
| trust-region `tr.enable` | false | default = original scattered-archive fit |

### Host-optimizer parameters

| Host | Parameters | Source |
|---|---|---|
| CSO | `phi = 0.15`, `Vmax = 2.0` | `CSO_KLSR.m:8-9` |
| GA | `pc = 0.9`, `pm = 1/d`, SBX `eta_c = 15`, poly-mutation `eta_m = 20`, tournament `k = 2`, `elite_n = 1` | `GA_KLSR.m:12-14` |
| JADE | `c = 1/10`, `p = 0.05` (top `floor(p*N)`), initial `uCR = 0.5`, `uF = 0.5`, external archive | `JADE_KLSR.m:16-19` |
| PSO | `Vmax = 2`, `wMax = 0.9`, `wMin = 0.2`, `c1 = 2`, `c2 = 2` | `PSO_KLSR.m:2-3` |

---

## (iv) Dataset sources & preprocessing

See **`DATASETS.md`** (classification datasets, sources, missing-value handling,
stratification, class-imbalance treatment, categorical encoding, train/test split,
ELM initialization control, and shared partitions) and §5.2–5.3 of the manuscript.

---

## (v) Statistical-analysis scripts

| Study | Scripts |
|---|---|
| Same-budget geometry/component ablation | `S11_run_ablation.m`, `S12_ablation_stats.m` |
| Surrogate-vs-true gradient accuracy | `S14_grad_accuracy.m`, `S15_ideal_grad.m` |
| Where the geometry helps / sampling design | `S13_run_salvage.m`, `S16_where_geometry_helps.m`, `S17_sampling_sweep.m` |
| Cross-surrogate diagnostic (RFF / quadratic / GP, two regimes) | `S27_cross_surrogate.m`, `S28_cross_surrogate_real.m`, `KLSR_crossfit.m`, `run_cross_diag.m` |
| Stagnation-alleviation comparison (6 mechanisms) | `S23_stagnation_compare.m`, `S30_stagnation_broad.m`, `S30_resume.m`, `CSO_MECH.m` |
| Trigger / acceptance ablation | `S25_trigger_accept.m` |
| Convergence curves & timing/overhead | `S24_convergence.m`, `S26_convergence_timing.m` |
| Candidate order & boundary handling | `S29_order_boundary.m` |
| Surrogate hyper-parameter sensitivity | `S31_surrogate_sensitivity.m` |
| Design dispersion & R²-vs-cosine | `S32_archive_dispersion.m`, `S33_r2_vs_cos.m` |
| Surrogate-assisted baseline (expensive budget) | `DE_SAEA.m` |
| Serial batch runner | `run_round2_batch.m` |

Classical statistics used: Wilcoxon signed-rank (`signrank`) with Holm correction,
Friedman test, Cliff's δ, 95% confidence intervals, and Spearman rank correlation.

---

## (vi) Exact baseline implementations

`CSO.m`, `GA.m`, `JADE.m`, `PSO.m` are the exact baselines used in the paper. Each is
run from the same driver, under the same `N`, `MaxFEs`, functions, and per-run seeds
as its KLSR-augmented counterpart (`S6_run_compare_collect_raw.m:91,99,155`), so a
baseline and its KLSR version differ only by the operator.
