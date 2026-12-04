# Kernel Level–Set Reflection (KLSR)

This repository provides the reference implementation of **Kernel Level–Set Reflection (KLSR)**, a lightweight operator for evolutionary and swarm-based black-box optimization under fixed evaluation budgets. KLSR augments a host optimizer by learning a local “mirror” map from previously evaluated samples via random-feature ridge regression and then proposing conservative reflection steps subject to a monotone acceptance safeguard. The operator is activated through a stall-aware gate and is implemented without altering the host algorithm’s native update rules.

<p align="center">
  <img src="klsr_workflow.png" alt="KLSR workflow" width="700">
</p>

**Key contributions**:

- A stall-triggered reflection operator that plugs into a host optimizer without changing its native update rules.
- Proposals combine opposition (anchor) reflection about the personal and global bests with an optional surrogate “mirror” reflection from a local random-feature ridge fit.
- A monotone, non-worsening acceptance safeguard (descent-safety) and a stall-aware trigger keep integration safe under a shared evaluation budget.
- Applicable to both continuous and binary decision-variable encodings.
- Integrated with four metaheuristics (CSO, GA, JADE, PSO) and evaluated on CEC2017 as well as UAV path planning, SVM tuning, and feature selection.

**What the controlled study finds**:

Under a fixed evaluation budget and a same-budget ablation, the learned surrogate geometry does **not** beat simple opposition reflection on CEC2017: the surrogate gradient is near-random there (though accurate on smooth analytic functions), and the measured benefit traces to the stall-triggered **opposition** component rather than the geometry. A cross-surrogate check shows this is not specific to the chosen model — a random-feature ridge, a local quadratic, and a Gaussian process all recover the gradient direction on well-placed designs yet all collapse to the random level under the operator's own sampling conditions, so the limiting factor is the realized **sampling regime** (fitting at the converged incumbent on a scattered archive), not the surrogate model class. Under a matched budget, stall-triggered opposition reflection ranks first among the stagnation remedies tested — significantly ahead of uniform restart, quasi-opposition learning, and a diversity-preserving move — and is statistically **on par with** an informed restart around the current best (it does not dominate every mechanism). KLSR therefore doubles as a reusable diagnostic for testing when a local surrogate can guide escape from stagnation.

---

## Scope and Capabilities

KLSR is designed as a plug-in mechanism that preserves standard fixed-budget comparison protocols:

- **Budget discipline**: the total number of objective evaluations is unchanged; any extra evaluations spent by KLSR are charged to the shared budget, so an augmented run may finish fewer native iterations.
- **Stagnation-aware invocation**: reflections are proposed only when global progress plateaus.  
- **Host-agnostic integration**: KLSR operates as an add-on module rather than a redesign of baseline dynamics.  
- **Applicability across encodings**: both continuous and binary decision-variable settings are included.  

---

## Implemented Host Optimizers

Baseline implementations and their KLSR-augmented counterparts are provided for:

- Competitive Swarm Optimizer (CSO)  
- Genetic Algorithm (GA)  
- JADE (adaptive Differential Evolution)  
- Particle Swarm Optimization (PSO)  

---

## How to Run (Quick Guide)

The main entry points are:

- `main_KLSR_master.m`: primary runner. You can run a single algorithm or all algorithms in one go; choose dimensions; switch modes; and optionally save plots.
- `main_KLSR_compare.m`: legacy/backup script (earlier pipeline). It is kept for reference and consistency but is not required for typical runs.

### 1. Prerequisites

- MATLAB (64-bit).
- CEC2017 function available:
  - Windows: `cec17_func.mexw64` is already included.
  - Other OS: compile `cec17_func.cpp` using `mex`.
- Data folder `input_data17/` must exist in the repo (CEC2017 data).

### 2. Open MATLAB and set path

```matlab
cd('d:\paper\KLSR');   % or your repo path
addpath(genpath(pwd));
```

### 3. Run the master script

Edit options at the top of `main_KLSR_master.m` (single vs all algorithms, dims, mode, plot switch, etc.), then run:

```matlab
main_KLSR_master
```

Outputs are saved to the current working directory:

```
results_KLSR_<ALGO>_CEC2017_D<dim>_<mode>.mat
```

Example:

```
results_KLSR_PSO_CEC2017_D30_sig.mat
```

### 4. Notes

- Results are saved in the repo root unless you change the save path in the scripts.
- `main_KLSR_master.m` supports: single-algo or all-algo runs, plot on/off, and different modes.
- Random seeds are fixed in `main_KLSR_master.m` (`master_seed`), so results are reproducible.

### 5. Running S1–S10 (Sensitivity + Comparison Pipeline)

Typical order to run (adjust if you only need part of the pipeline):

- S1-S5: Sensitivity Analysis.
- S6-S8: Comparison.
- S9-S10: Statistics

---

## File Map (What Each Part Does)

Core entry points:

- `main_KLSR_master.m`: primary runner (baseline vs KLSR), supports single/all algorithms, modes, plots.
- `main_KLSR_compare.m`: legacy/backup comparison pipeline.

Algorithms:

- `CSO.m`, `GA.m`, `JADE.m`, `PSO.m`: baseline optimizers.
- `CSO_KLSR.m`, `GA_KLSR.m`, `JADE_KLSR.m`, `PSO_KLSR.m`: KLSR-augmented versions.
- `KLSR.m`, `KLSR_fitModel.m`: KLSR operator + local surrogate fitting.

CEC2017 benchmark:

- `Get_Functions_cec2017.m`: function handles + bounds for CEC2017.
- `cec17_func.mexw64`: Windows 64-bit compiled function.
- `cec17_func.cpp`: source for compiling on other OS.
- `input_data17/`: CEC2017 data files (required).

Sensitivity / comparison pipeline scripts:

- `S1_run_grid_collect_raw.m`: run grid search and collect raw results.
- `S2_summarize_table_sens.m`: summarize sensitivity table.
- `S3_plot_avg_rank_layout.m`: average rank plots.
- `S4_plot_boxplot_grid_layout.m`: boxplot grid plots.
- `S5_export_Table_sens.m`: export sensitivity table.
- `S6_run_compare_collect_raw.m`: run comparison experiments.
- `S7_summarize_compare_table.m`: summarize comparison table.
- `S8_export_table_compare.m`: export comparison table.
- `S9_stats_friedman_compare.m`: Friedman test for comparison.
- `S10_stats_cliffs_compare.m`: Cliff’s delta effect size stats.

Round-2 ablation & diagnostic scripts (reviewer-requested analyses):

- `S11_run_ablation.m`, `S12_ablation_stats.m`: same-budget geometry/component ablation (anchor vs full operator vs surrogate-only) and its mean-rank + Wilcoxon signed-rank statistics.
- `S13_run_salvage.m`, `S16_where_geometry_helps.m`, `S17_sampling_sweep.m`: isolate whether the surrogate level-set geometry can add value, where (if anywhere) it helps, and the effect of the sampling design.
- `S14_grad_accuracy.m`, `S15_ideal_grad.m`: surrogate-vs-true gradient direction accuracy `cos(∇f, ∇f̂)` vs in-sample R², measured under operator conditions and under ideal well-placed designs.
- `S23_stagnation_compare.m`, `S30_stagnation_broad.m`, `S30_resume.m`: matched-budget comparison of stall-triggered opposition reflection against other stagnation remedies (uniform restart, informed restart, quasi-opposition, diversity move).
- `S24_convergence.m`, `S26_convergence_timing.m`: median best-so-far convergence curves and the wall-clock timing/overhead of successful operator calls.
- `S25_trigger_accept.m`: trigger-rule and acceptance-rule ablation for the effective operator.
- `S27_cross_surrogate.m`, `S28_cross_surrogate_real.m`, `KLSR_crossfit.m`, `run_cross_diag.m`: cross-surrogate diagnostic — fit a random-feature ridge, a local quadratic, and a Gaussian process on identical designs, under an ideal regime and the operator's own sampling regime.
- `S29_order_boundary.m`: candidate-evaluation order (anchor-first vs mirror-first) and boundary-handling (projection vs reflection) ablation.
- `S31_surrogate_sensitivity.m`: sensitivity to the surrogate-specific hyper-parameters (feature count, ridge λ, bandwidth, R² gate).
- `S32_archive_dispersion.m`, `S33_r2_vs_cos.m`: relate the picked local design's dispersion, and the in-sample R², to gradient-direction accuracy.
- `CSO_MECH.m`: CSO host with pluggable structural-injection mechanisms (used by the stagnation comparison).
- `DE_SAEA.m`: DE with surrogate-assisted screening under an expensive (small-FE) budget, as a surrogate-assisted baseline.
- `run_round2_batch.m`: serial driver that runs the remaining round-2 experiments with incremental saves.

> Heavy result data and application bundles (CEC2017 raw `.mat`, UAV/SVM/feature-selection code and datasets, manuscript and response files) are intentionally excluded from version control via `.gitignore` and are distributed as tagged release assets instead.
