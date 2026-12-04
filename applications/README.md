# KLSR application studies

Reference code and datasets for the three application studies in
"Kernel Level-Set Reflection for Stagnation Alleviation in Evolutionary
Optimization" (ASOC-D-26-05194). All scripts are MATLAB and use **repo-relative
paths** (resolved from each script's own location), so no machine-specific path
needs to be edited.

> Preprocessing, dataset sources, train/test splits, seeds, and the honest
> data-leakage disclosures are documented in [`../DATASETS.md`](../DATASETS.md).
> Seeds and full parameter configurations are in
> [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md).

## Layout

```
applications/
├── ELM/                         Feature selection (ELM wrapper)
│   ├── main.m                   sets CFG (test_ratio=0.50, seed0=42, runs=10)
│   ├── run/core/fs_feature_exp.m   reported FS pipeline (8 algorithms, shared split)
│   ├── run/datasets/run_*.m     per-dataset cleaning -> clean.csv
│   ├── fs/                      ELM train/predict + legacy single-algorithm demos
│   └── fs/data/                 datasets
├── SVM hyperparameter tuning/   RBF-SVM C/gamma tuning
│   ├── scripts/svm_*_main.m     one per dataset (test_ratio=0.50, seed0=42)
│   ├── klsr/                    optimizers (CSO/GA/JADE/PSO ± KLSR)
│   └── data/                    datasets
└── UAV/                         UAV path planning
    ├── run_uav_30runs_S*.m      30-run drivers for scenarios S1/S2/S3
    ├── alg/                     optimizers
    └── uav/                     map/path utilities
```

## How to run

- **Feature selection:** open MATLAB in `ELM/`, run `main.m`. It loops the datasets
  and the eight algorithms, writing per-dataset results under `run/results/`.
- **SVM tuning:** run any `SVM hyperparameter tuning/scripts/svm_<dataset>_main.m`.
  Each script resolves its data, optimizer, and output folders relative to the
  `SVM hyperparameter tuning/` directory, and writes to `results/`.
- **UAV:** open MATLAB in `UAV/` (so the relative `alg/`, `uav/`, and output paths
  resolve), then run `run_uav_30runs_S1.m` (and `S2`, `S3`).

## Important caveats (see `../DATASETS.md` for specifics)

- The **feature-selection wrapper scores candidate subsets on the held-out test
  partition**, so its accuracies are not an unbiased estimate of generalization; the
  FS study is retained only as a labelled illustration and supports no claim of the
  paper (manuscript §5.3).
- A few datasets apply **imputation or normalization computed over the whole dataset
  before the train/test split** (FS `data_breast`, FS `indian_liver`, SVM
  `indian_liver`, SVM `sonar`), so their reported accuracies are mildly optimistic.
  These are disclosed as limitations in `../DATASETS.md`.
- Per-run seed is `seed0 + r` with `seed0 = 42`; the SVM pipeline additionally offsets
  each algorithm's seed. The train/test partition is shared across all compared
  algorithms.

## Datasets

Standard public classification datasets (Alzheimer's, breast cancer, Indian liver,
M-of-n, sonar, cervical-cancer behaviour, Pass/Fail, Pima diabetes, seeds). Each is
included under the relevant `data/` folder in the form used by the scripts; original
sources are cited in the manuscript.
