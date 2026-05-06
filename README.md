# ONIGIRI-NC NeurIPS 2026 Experiments

This repository contains code for reproducing the experiments from the ONIGIRI-NC paper. The central hypothesis is that terminal class-mean geometry is not forced to be a single canonical simplex-ETF form; instead, it is selected by the task posterior geometry. The experiments test this prediction on synthetic Gaussian tasks, CIFAR-100 mixed-superclass tasks, and WOS-46985 text tasks.

## Paper Summary

The paper uses the normalized centered Gram matrix of class means as the geometry state:

```text
G_t = M_t^T M_t / tr(M_t^T M_t)
```

Here, `M_t` is the matrix of class means centered by the global mean. The main task-side object is the covariance of the Bayes posterior:

```text
B* = Cov(eta(X)),  eta(x) = P(Y = . | X = x)
```

The terminal prediction is the projected geometry law:

```text
G_infty ~= Proj_GK(rho B*)
```

`GK` is the centered spectrahedron: the set of symmetric PSD, centered, trace-one Gram matrices. On real datasets, `B*` is unavailable, so the code estimates it from scalar-temperature-calibrated model probabilities:

```text
Bhat = Cov(softmax(logits / T))
G_infty ~= Proj_GK(rho Bhat)
```

At each epoch, the code computes `G_t` from the penultimate representation and fits `rho` by a 401-point grid search over `rho in [0, 10]`, minimizing `||G_t - Proj_GK(rho B)||_F`.

## Repository Layout

| File | Purpose |
| --- | --- |
| `synthetic.py` / `synthetic.ipynb` | 10-class synthetic Gaussian task experiments |
| `synthetic_ver2.ipynb` | Extended/follow-up notebook version of the synthetic experiments |
| `cifar100.py` / `cifar100.ipynb` | CIFAR-100 10-class mixed-superclass sweep |
| `cifar100_0426.py` | Extended version of `cifar100.py` with additional aggregate per-epoch error/projection JSON and plots |
| `wos.py` / `wos.ipynb` | WOS-46985 50-class text classification sweep |

The Python files are executable scripts exported from notebooks.

## Dependencies

A Python 3.10+ environment with a CUDA GPU is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision transformers numpy pandas matplotlib tqdm
```

Additional notes:

- CIFAR-100 is downloaded automatically through `torchvision.datasets.CIFAR100(download=True)`.
- WOS-46985 raw text files must be prepared separately.
- The WOS tokenizer is `distilbert-base-uncased`, so the first run needs network access or a local Hugging Face cache.
- Mixed precision is enabled only on CUDA. CPU and MPS runs use full precision.

## Common Outputs

All scripts default to writing under `./results/...`. For local runs, pass `--outdir` explicitly when you want a different location.

Main artifacts:

- `config.json`: run configuration
- `run_config.json`: per-run class/task selection metadata
- `hard_ce_history.json`: compact epoch-wise metrics
- `hard_ce_final_metrics.json`: terminal checkpoint metrics
- `summary.csv`: cross-run terminal summary
- `cross_run_stats.json`: aggregate metrics
- `sampled_superclass_sets.json`: CIFAR/WOS class sampling record
- `*.png`: training curves, heatmaps, spectra, scatters, and projection-gap plots
- `<outdir>.zip`: zipped result directory

At the end of a run, some root-level plot/stat files are organized under `plots/` and `stats/`.

## Synthetic Experiments

`synthetic.py` creates balanced 10-class Gaussian classification tasks. Each class is sampled from an isotropic Gaussian in a flattened 16x16 input space. Three task families are used:

- `isotropic`: class means span a centered simplex-like subspace
- `latent_factor`: class means lie in a lower-rank latent subspace
- `hierarchical`: coarse group means plus fine perturbations create block/hierarchical structure

Because the Gaussian likelihood is known, the Bayes posterior `eta(x)` can be computed exactly. The synthetic experiments therefore evaluate both the oracle `B* = Cov(eta(X))` and empirical `Bhat`.

Default settings:

- `num_tasks=100`
- candidate pool `task_pool_size=10000`
- `train/val/test = 450/50/100` per class
- `bstar_mc_per_class=1000` in code
- AdamW optimizer, `lr=2e-3`, `weight_decay=2e-4`
- default script horizon `max_epochs=100`
- hard-label cross entropy objective
- current `synthetic.py` backbone: pre-LN ResNet18-style CNN

Example:

```bash
python synthetic.py \
  --outdir results/synthetic_resnet18 \
  --num-tasks 100 \
  --seeds 0 \
  --max-epochs 100
```

Quick smoke run:

```bash
python synthetic.py \
  --outdir results/synthetic_smoke \
  --num-tasks 1 \
  --seeds 0 \
  --max-epochs 3 \
  --batch-size 128 \
  --no-amp
```

Note: `synthetic.py` does not expose a CLI `--smoke-test` flag. The `CFG.smoke_test` value must be changed in code, or a small run can be created through CLI options as above.

## CIFAR-100 Experiments

`cifar100.py` builds a balanced 10-way task for each run by selecting 10 fine classes from CIFAR-100's 20 superclasses. The default mixture over the number of represented superclasses is:

```text
2:20%, 3:10%, 4:10%, ..., 10:10%
```

For each selected fine class, 450 images from the original training split are used for training, 50 for validation, and the original 100 test images are used for testing. Images are normalized with the CIFAR-100 mean and standard deviation.

Models:

- `resnet18`
- `resnet34`
- `resnet50`

All are pre-LayerNorm residual block variants. Terminal geometry is computed from the penultimate feature after final LayerNorm and average pooling.

Example:

```bash
python cifar100.py \
  --model resnet18 \
  --data-root ./data \
  --outdir results/cifar100_resnet18 \
  --num-runs 100 \
  --max-epochs 100
```

Model-scale sweep:

```bash
python cifar100.py --model resnet18 --outdir results/cifar100_resnet18 --num-runs 100
python cifar100.py --model resnet34 --outdir results/cifar100_resnet34 --num-runs 100
python cifar100.py --model resnet50 --outdir results/cifar100_resnet50 --num-runs 100
```

Quick smoke run:

```bash
python cifar100.py \
  --model resnet18 \
  --data-root ./data \
  --outdir results/cifar100_smoke \
  --num-runs 1 \
  --max-epochs 3 \
  --smoke-test
```

`cifar100_0426.py` targets the same experimental axis, but includes additional aggregate error-term curve JSON and plots. Use it when per-epoch aggregate artifacts are needed for regenerating figures.

## WOS-46985 Experiments

`wos.py` expects WOS-46985 in a text-file layout:

```text
<data-dir>/WOS46985/X.txt
<data-dir>/WOS46985/Y.txt
<data-dir>/WOS46985/YL1.txt
<data-dir>/WOS46985/YL2.txt
```

File roles:

- `X.txt`: document text
- `Y.txt`: fine label and prediction target
- `YL1.txt`: higher-level hierarchical label used for task sampling/metadata
- `YL2.txt`: additional hierarchy label loaded for reference

Default settings:

- Only fine classes with at least `min_total_per_class=150` total examples are eligible.
- Each run selects `target_num_classes=50` fine classes.
- Per-class split: 100 train, 20 validation, 30 test.
- Geometry train subset: 60 examples per class.
- Tokenizer: `distilbert-base-uncased`
- `max_seq_len=128`

The model is a pooled pre-LN Transformer classifier.

| model-name | depth |
| --- | ---: |
| `small` | 3 |
| `medium` | 6 |
| `large` | 9 |

Shared hyperparameters are `d_model=256`, `nhead=8`, `mlp_ratio=4`, `dropout=0.1`, AdamW `lr=2e-4`, `weight_decay=1e-2`, and `max_epochs=50`.

Example:

```bash
python wos.py \
  --model-name small \
  --data-dir /path/to/wos_parent \
  --outdir results/wos_small
```

Model-scale sweep:

```bash
python wos.py --model-name small  --data-dir /path/to/wos_parent --outdir results/wos_small
python wos.py --model-name medium --data-dir /path/to/wos_parent --outdir results/wos_medium
python wos.py --model-name large  --data-dir /path/to/wos_parent --outdir results/wos_large
```

Current `wos.py` does not expose CLI flags for `--num-runs`, `--max-epochs`, or `--batch-size`. To change them, edit the top-level `Config` values or extend the `main(cli_args=...)` path.

## Main Metrics

### Classification and Calibration

- `train_acc`, `val_acc`, `test_acc`
- `train_nll`, `val_nll`, `test_nll`
- `ece_train`, `ece_val`, `ece_test`
- `temperature`: scalar temperature fit on validation NLL using LBFGS

### Class Geometry

For each layer or checkpoint, the code computes the class-mean Gram matrix `G` and reports:

- `effective_rank`: exponentiated entropy of normalized eigenvalues
- `stable_rank`
- `hard_rank`
- `top5_mass`
- `spectral_entropy`
- `etf_defect`: Frobenius distance between the trace-normalized Gram matrix and `P_K / (K-1)`
- `wc_raw`, `s_b`, `wc_ratio`: NC1-style proxies from within-class spread and between-class trace

### Readout, Transport, and Terminal Defects

- `nc3_defect`: alignment defect between penultimate class means and classifier weights
- `span_defect`: mismatch between the classifier/readout span and the class-mean span
- `transdef`: residual-block depth-wise class-mean transport defect
- `readout_stationarity`, `bias_stationarity`: readout gradient stationarity proxies including weight decay
- `selection_score`: `wc_ratio + span_defect + transdef + readout_stationarity`

### Posterior Geometry and Projection

- `Bhat = Cov(p(x))`; synthetic runs also compute oracle `B* = Cov(eta(x))`
- `rho`: grid-selected value over `rho in [0, 10]` minimizing the projection gap
- `bayes_defect`: `||G - Proj_GK(rho B)||_F`
- `Bhat_effective_rank`, `Bhat_etf_defect`, `Bhat_top5_mass`, `Bhat_spectral_entropy`
- Synthetic summaries include oracle-vs-empirical comparison metrics such as `Bhat_fro_error`, `oracle_bayes_defect`, `proj_target_error`, and `oracle_empirical_gap`.

## Interpreting Results

Check the following claims:

1. Synthetic oracle validation
   - The spectral correlation between `G_T` and `Proj_GK(rho B*)` should be stronger than the correlation between `G_T` and raw `B*`.
   - The `oracle projection gap` should decrease over epochs.

2. Synthetic calibration diagnostics
   - Calibrated `Bhat` should be closer to `B*` than uncalibrated `Bhat`.
   - The code reuses the `hard_ce` run and compares the `hard_ce` and `hard_ce_calibrated_bhat` report settings.

3. CIFAR-100 empirical validation
   - Inspect effective-rank and ETF-defect scatter plots for calibrated `Bhat_T` vs. `G_T`, and for `Proj_GK(rho Bhat_T)` vs. `G_T`.
   - CIFAR-100 should show stronger terminal spectral agreement after projection.

4. WOS-46985 empirical validation
   - The projection gap may decrease during training while terminal spectral correlation remains weaker than CIFAR-100.
   - This is interpreted as a larger posterior-estimation gap and finite-defect effect in the text setting.

## Reproducibility Notes

- The default `RESULTS_ROOT` is `./results`; pass `--outdir` when you want a different output location.
- Full sweeps are compute-intensive. On an RTX 4090 24GB, the full reported experiment set is roughly 50 GPU-hours.
- CIFAR-100 and WOS construct a fresh class subset for each run. Keep `sampled_superclass_sets.json` and each `run_config.json` together with `summary.csv`.
- WOS raw data is not redistributed. Download WOS-46985 v2 separately and arrange it in the expected text-file structure.
- The current `synthetic.py` implementation does not exactly match every architecture detail described elsewhere; it uses a pre-LN ResNet-style CNN backbone. Check `synthetic_ver2.ipynb` as well if you need the residual MLP setting.
- Some default values differ between notebooks and exported Python files. Before fixing a reproduction run, verify each file's top-level `Config` and the generated `config.json`.
