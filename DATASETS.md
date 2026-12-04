# Dataset sources & preprocessing — KLSR v1.1.0 (ASOC-D-26-05194, round 2)

This document records, for every classification dataset used in the application
studies, the source, missing-value handling, train/test split, stratification,
class-imbalance treatment, feature/label encoding, and random-seed control —
**exactly as implemented in the released application code**. Items that are *not*
handled in the code are stated as such; known data-leakage points are disclosed in
the "Limitations" section rather than hidden.

> Two application areas use classification datasets: **feature selection (FS)** with
> an ELM wrapper, and **SVM hyper-parameter tuning**. (The UAV study is path
> planning, not classification, and is not covered here.) The reported FS pipeline is
> `ELM/run/core/fs_feature_exp.m` driven by `ELM/main.m` → `run/datasets/run_<ds>.m`;
> the standalone `ELM/fs/*.m` scripts are earlier single-algorithm demos (70/30 split,
> `mapminmax`, clock-seeded) and are **not** the reported experiment.

---

## Shared protocol — Feature selection (`ELM/run/core/fs_feature_exp.m`)

- **Train/test split:** holdout with **test ratio 0.50** (`CFG.test_ratio = 0.50`).
- **Seed:** per repeated run `r`, `rng(seed0 + r, 'twister')` with **`seed0 = 42`**
  (i.e. the per-run seed is `42 + r`, not a bare 42), `CFG.runs = 10`.
- **Stratification:** **yes** — a custom class-wise split (`stratified_split`) shuffles
  each class separately and takes the same test fraction from each, guaranteeing both
  sides are non-empty for every class.
- **Shared partition:** the split is computed **once per run, before** the algorithm
  loop, so all eight optimizers {CSO, GA, JADE, PSO, each ± KLSR} use the **same
  train/test partition**. Note: the FS driver does **not** reseed the RNG per
  algorithm — the eight optimizers run off one continuous RNG stream.
- **Wrapper / objective:** ELM with **50 hidden units, sigmoid activation**,
  `pinv`-based output weights; a candidate feature mask is scored by its **holdout
  test error** (`1 − accuracy`). ELM input weights/biases are plain `rand` with **no
  internal seed** (randomness is governed only by the run-level `rng(42 + r)`).
- **Class imbalance:** no explicit handling (no reweighting/oversampling/SMOTE).

## Shared protocol — SVM hyper-parameter tuning (`SVM .../scripts/svm_*_main.m`)

- **Train/test split:** holdout with **test ratio 0.50**; an inner
  **validation = 0.25** of the training set is held out for the search objective.
  `runs = 10`.
- **Seed:** per run `r`, `rng(seed0 + r, 'twister')` with **`seed0 = 42`**; in
  addition each algorithm is reseeded `rng(seed0 + r + 1000·ai, 'twister')`, so every
  optimizer's stream is independently reproducible. *(This differs from the FS
  pipeline, which does not reseed per algorithm.)*
- **Stratification:** **no** — both the outer and inner splits are plain `randperm`
  over all samples, not stratified by class.
- **Shared partition:** the outer/inner partition is computed **once per run, before**
  the algorithm loop, so all eight optimizers share the **same partition**.
- **Normalization:** **z-score fit on the training set only** and applied to
  validation/test (`[Z,mu,sig]=zscore(X_tr); sig(sig==0)=1; Z=(X−mu)./sig;`);
  `fitcsvm` is called with `'Standardize', false`. This step is leakage-safe.
- **Classifier / hyper-parameters:** RBF-kernel SVM; the search variable is
  `x = [log2 C, log2 γ] ∈ [−5, 5]²`, with box-constraint `C = 2^x1` and
  `KernelScale σ = 1/√(2γ)`, `γ = 2^x2`. Objective during the search is the **inner
  validation error**; the **reported** score per run is the **holdout test error**
  (`1 − accuracy`). There is **no cross-validation**. The multiclass `seeds` dataset
  uses `fitcecoc` with a one-vs-all RBF `templateSVM`.
- **Class imbalance:** no explicit handling.
- A configurable `ROOT` path at the top of each script must be set per machine.

---

## Per-dataset detail

### Feature selection

| Dataset | Source file | Label encoding | Missing-value handling | Other encoding / scaling |
|---|---|---|---|---|
| alzheimers | `alzheimers_disease_data.csv` | `Diagnosis` 0/1 → 1/2 | none (drops `PatientID`, `DoctorInCharge`) | none |
| data_breast | `data_breast.csv` | `diagnosis` M→1, B→2 | **global column-mean fill before split** (drops `id`, `Unnamed: 32`) | none |
| data_csv | `data.csv` | `class` P→1, H→2 | none (drops `ID`) | none |
| indian_liver | `indian_liver_patient.csv` | `Dataset` kept 1/2 | **global column-mean fill before split** (Albumin/Globulin ratio) | `Gender` Male→1, Female→2; **global z-score before split** |
| m_of_n | `M-of-n.csv` | last col 0/1 → 1/2 | none | none |
| sonar | `Copy of sonar data.csv` | last col R→1, M→2 | none | none |

### SVM tuning

| Dataset | Source file | Label encoding | Missing-value handling | Other encoding |
|---|---|---|---|---|
| cervical | `cervicalcancerbehaviorrisk.csv` | `ca_cervix` 0/1 | none (data has none) | none |
| indian_liver | `indian_liver_patient.csv` | `Dataset` 1/2 → 0/1 | `Gender` NaN→mode; remaining filled **at load (global)** | `Gender` M/Male→1, F/Female→0 |
| pass_fail | `Pass-Fail Data.csv` | `pass` 0/1 | none (drops `student_id`) | none |
| pima | `pima-indians-diabetes.csv` | `Outcome` 0/1 | physiological zeros→NaN, then **train-median fill per split (leakage-safe)** | none |
| seeds | `seeds.csv` | `Type` 1/2/3 (multiclass) | none | none |
| sonar | `Copy of sonar data.csv` | last col M→1, R→2 (via `grp2idx`) | **global median fill at load (before split)** | none |

---

## Limitations (honest disclosure)

1. **Pre-split global imputation / normalization (data leakage).** Four datasets
   apply a preprocessing step computed over the *whole* dataset before the train/test
   split, so test-set statistics leak into training: FS `data_breast` (global mean
   imputation), FS `indian_liver` (global mean imputation **and** global z-score), SVM
   `indian_liver` and SVM `sonar` (global median imputation at load). Their reported
   accuracies are therefore mildly optimistic. SVM `pima` (train-median) and the SVM
   z-score step (train-fit) are leakage-safe.
2. **Feature-selection wrapper scores on the test partition.** As already stated in
   §5.3, the FS wrapper evaluates candidate subsets on the held-out test partition, so
   its accuracies are not an unbiased estimate of generalization; the FS study is
   retained only as a labelled illustration and supports no claim of the paper.
3. **Seed convention.** The per-run seed is `seed0 + r` with `seed0 = 42` (not a bare
   42); SVM additionally offsets by `1000·(algorithm index)`.
4. **Per-algorithm RNG.** The train/test partition is shared across all compared
   algorithms in both areas, but the FS pipeline does not reseed the RNG per algorithm
   (shared stream) whereas the SVM pipeline does.
5. **Label-polarity note.** The `sonar` label is encoded R→1, M→2 in the FS loader but
   M→1, R→2 in the SVM loader; this is internal and does not affect accuracy.
