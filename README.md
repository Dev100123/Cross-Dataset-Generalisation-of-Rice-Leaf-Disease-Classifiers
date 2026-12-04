# Cross-Dataset Generalisation of Rice Leaf Disease Classifiers

Code for the paper **“Cross-Dataset Generalisation of Rice Leaf Disease Classifiers: Evaluating
Intra-Crop Domain Shift and Target-Domain Adaptation”**
Flora Amato, Rajib Chandra Ghosh, Semanto Mondal, Alberto Moccardi — DIETI, University of Naples Federico II.

Deep models for rice leaf disease classification routinely report >90% accuracy, but almost always on a
held-out split of the _same_ dataset. This repository contains the full pipeline for a leakage-controlled,
**bidirectional cross-dataset** study on two independently collected Bangladeshi rice datasets that share
exactly four disease classes (brown spot, blast, leaf scald, sheath blight).

Headline results: in-domain macro-F1 is 0.87–0.91 on SIP and 0.66–0.71 on DHA, **zero-shot transfer
collapses below the 0.25 chance level for all five backbones**, model capacity does not help, and supervised
adaptation of the _encoder_ recovers most of the loss — much of it from a small fraction of target labels.

---

## 1. What is in this repository

| File                     | Purpose                                                                                                                                                                                                                                        |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `prep_rice_cv.py`        | Scans both dataset roots, canonicalises class names, runs perceptual-hash de-duplication, clusters near-duplicates, drops label-conflicting clusters, assigns grouped + class-stratified folds, and writes `manifest.csv`. **Run this first.** |
| `rice_data.py`           | Manifest loading, `Dataset`/`DataLoader` construction, train/eval transforms, cluster-safe leakage checks, few-shot `subsample()`, inverse-frequency class weights.                                                                            |
| `models.py`              | One `build_model(name)` factory for every backbone, with a uniform `set_trainable("full"/"encoder"/"head")` API and `model_info()` (params, checkpoint id).                                                                                    |
| `rice_model.py`          | The training engine: `fit()` (AdamW + cosine schedule + AMP + early stopping on val macro-F1 + best-weight restore), `evaluate()`, and `adabn()`.                                                                                              |
| `run_experiments.py`     | The main experiment runner. In-domain CV, source-model training, zero-shot, linear probe / encoder-FT / full-FT, few-shot budget sweep. Resume-aware.                                                                                          |
| `train_one.py`           | Convenience wrapper: run one backbone at the 100% budget only (the architecture-comparison row).                                                                                                                                               |
| `run_budget_sweep.py`    | Convenience wrapper: run one backbone across all label budgets (the few-shot curve).                                                                                                                                                           |
| `make_paper_outputs.py`  | Reads `results/*/results.csv` and emits the LaTeX tables and PDF/PNG figures used in the paper.                                                                                                                                                |
| `chance_baselines.py`    | Revision. Fold composition, exact image counts behind every label budget, and macro-F1 reference levels (uniform / prior-matched / single-class predictors) on the real test folds. No GPU.                                                    |
| `run_fewshot_repeats.py` | Revision. Few-shot curve with repeated random draws of the labelled subset and budget-matched validation (`fewshot_repeats.csv`).                                                                                                              |
| `analyze_features.py`    | Revision. Feature-level evidence for the representation shift: domain-classifier separability / proxy A-distance, label-free head recalibration, logistic-regression probes, t-SNE.                                                            |
| `analyze_stats.py`       | Revision. Paired Wilcoxon / t / Friedman tests, 95 % CIs and seed-to-seed spread over the shared folds.                                                                                                                                        |

Outputs are written to `results/<model>/results.csv` (one row per direction × regime × budget × fold × seed,
including per-class metrics and confusion matrices as JSON) and to `paper/` for the tables and figures.

---

## 2. Datasets

Both datasets are public and are **not** redistributed here.

| Short name | Source                                                                                                                      | Subset used                | Region          |
| ---------- | --------------------------------------------------------------------------------------------------------------------------- | -------------------------- | --------------- |
| **DHA**    | Dhan-Shomadhan (Hossain et al., 2021), [10.17632/znsxdctwtt.1](https://doi.org/10.17632/znsxdctwtt.1)                       | _Field Background_         | Dhaka Division  |
| **SIP**    | Rice Leaf Bacterial and Fungal Disease (Hasan et al., 2023), [10.17632/hx6f852hw4.2](https://doi.org/10.17632/hx6f852hw4.2) | _Original_ (non-augmented) | Sirajganj–Pabna |

Only the four classes shared by both taxonomies are kept; all other classes are discarded.
Class-name spelling differences between the two sources are normalised by `CLASS_MAP` in `prep_rice_cv.py`.

Expected layout for each root:

```
<dataset root>/
  Brown Spot/      *.jpg
  Rice Blast/      *.jpg
  Leaf Scald/      *.jpg
  Sheath Blight/   *.jpg
```

---

## 3. Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended. The reported results were produced on a single **NVIDIA V100 (32 GB)**;
batch sizes in `run_experiments.py` are tuned for that memory budget.

---

## 4. Reproducing the study

### Step 1 — prepare the data

Edit the three paths at the top of `prep_rice_cv.py` (`A_ROOT`, `B_ROOT`, `OUT_ROOT`), then:

```bash
python prep_rice_cv.py
```

This writes `<OUT_ROOT>/manifest.csv`, `<OUT_ROOT>/report.json`, and `<OUT_ROOT>/dup_check/*.jpg`.

**Inspect `dup_check/` before training.** Each sheet shows one near-duplicate cluster. If the images in a
sheet are the same leaf, `DUP_THRESHOLD` (default: pHash Hamming distance ≤ 8) is correct; if they are
different leaves, lower it to 4 or 2 and re-run. Clusters whose members carry conflicting labels are dropped
(`DROP_LABEL_CONFLICTS`), and the count is recorded in `report.json`.

### Step 2 — point the loader at the manifest

Set `MANIFEST` at the top of `rice_data.py` to the `manifest.csv` produced above.

### Step 3 — sanity checks

```bash
python rice_data.py      # prints split sizes, asserts no cluster crosses train/val/test
python models.py         # builds every backbone, checks the freeze modes
```

### Step 4 — the architecture comparison (100% target labels)

```bash
python train_one.py segformer_v0     # MiT-B0
python train_one.py convnext_tiny    # ConvNeXt-T
python train_one.py segformer_v5     # MiT-B5
python train_one.py vit              # ViT-B/16
python train_one.py convnext_large   # ConvNeXt-L
```

Every cell is checkpointed to `results/<model>/results.csv`; re-running skips finished cells, so the jobs are
safe to kill and restart.

### Step 5 — the few-shot label-budget curve

```bash
python run_budget_sweep.py segformer_v0   # 1%, 5%, 10%, 25%, 50%, 100%
```

The 100% cells from step 4 are reused; only the missing budgets are computed.

### Step 6 — tables and figures

```bash
python make_paper_outputs.py
```

---

## 5. Evaluation protocol

**Leakage control.** Images are hashed with a 64-bit perceptual hash and transitively grouped by
Hamming distance ≤ 8 using union-find, so near-duplicate shots of the same leaf form one _cluster_.
All splitting is done with `StratifiedGroupKFold` over these clusters, so the same leaf can never appear in
both training and test. `check_leak()` / `no_leak()` re-assert this at run time and abort on violation.

**Folds.** Both datasets use 5-fold cross-validation (seed 32). In each iteration one fold is the test set,
one is the validation set (early stopping and best-weight selection only), and the remaining three are
training data. Every fold serves as test exactly once; all reported numbers are mean ± std over the five folds.

**Fold assignment and library versions.** The shuffled assignment of `StratifiedGroupKFold` is seeded
(`--fold-seed 32`), but it is **not identical across scikit-learn versions**: with the same manifest,
scikit-learn 1.7.2 and 1.9.1 produce different partitions of the clusters into five folds, and the partition
of the original cluster run differs from both (its per-fold test sizes are recorded in the `n_test` column of
`results/<model>/results.csv`, e.g. 202/222/207/196/193 SIP and 53/52/52/52/52 DHA images for seed 32,
against 206/197/198/224/195 and 51/53/53/52/52 with scikit-learn 1.7.2). All runs added in the revision
(seeds 34 and 36, the few-shot repeats, the feature analysis) were made with scikit-learn 1.7.2; pin that
version to reproduce their folds exactly. Paired comparisons are only meaningful within one partition:
`analyze_stats.py` pairs cells by (seed, fold), and all cells of one seed come from one partition.

**Backbones.** All five are ImageNet-1k pretrained — pretraining data is pinned deliberately so that the
capacity comparison is not confounded by in21k/in22k checkpoints.

| Name in code     | Paper name | Checkpoint                         | Params  |
| ---------------- | ---------- | ---------------------------------- | ------- |
| `segformer_v0`   | MiT-B0     | `nvidia/mit-b0`                    | 3.3 M   |
| `convnext_tiny`  | ConvNeXt-T | `convnext_tiny.fb_in1k`            | 27.8 M  |
| `segformer_v5`   | MiT-B5     | `nvidia/mit-b5`                    | 81.5 M  |
| `vit`            | ViT-B/16   | `vit_base_patch16_224.augreg_in1k` | 85.8 M  |
| `convnext_large` | ConvNeXt-L | `convnext_large.fb_in1k`           | 196.2 M |

**Regimes**, evaluated in both directions (SIP→DHA and DHA→SIP):

| Regime in CSV | Meaning                                                                                               |
| ------------- | ----------------------------------------------------------------------------------------------------- |
| `in_domain`   | Trained and tested on the same dataset — the upper reference.                                         |
| `zero_shot`   | Source-trained model applied to the target test fold, no adaptation.                                  |
| `ft_head`     | Linear probe: encoder frozen, classifier head trained (lr 1e-3).                                      |
| `ft_encoder`  | Encoder fine-tuned, classifier head frozen.                                                           |
| `ft_full`     | All parameters fine-tuned.                                                                            |
| `adabn`       | BatchNorm-statistic recalibration on target images. Emitted **only** for BatchNorm backbones; see §7. |

**Training configuration** (identical across architectures unless noted):

|                                    | DHA            | SIP              |
| ---------------------------------- | -------------- | ---------------- |
| Train / val / test images per fold | ≈157 / 52 / 52 | ≈612 / 204 / 204 |
| Max epochs                         | 250            | 80               |
| Early-stopping patience            | 30             | 12               |
| Batch size (standard backbones)    | 16             | 32               |
| Batch size (ConvNeXt-L, MiT-B5)    | 8              | 16               |

Optimiser AdamW, weight decay 1e-4, cosine annealing, lr 1e-4 (1e-3 for linear probing), class-weighted
cross-entropy with inverse-frequency weights, label smoothing 0.05, AMP throughout, model selection on
validation macro-F1.

**Preprocessing** — held constant across all backbones (`rice_data.py`), 224×224 ImageNet-normalised input:

- train: `RandomResizedCrop(224, scale=(0.7, 1.0))`, horizontal flip, vertical flip, `ColorJitter(0.2, 0.2, 0.2, 0.05)`
- eval: resize shorter side to 255 (`int(1.14 × 224)`), centre crop 224

---

## 7. Notes, scope, and known caveats.

Read this section before drawing conclusions from the code.

- **Single seed.** All reported runs use seed 32. The ± values are the spread over the five
  cross-validation folds, **not** over random restarts. `make_paper_outputs.py` prints a warning when fewer
  than three seeds are present. Add training seeds with `python run_experiments.py --seeds 32 34 36`
  (`--fold-seed 32` keeps the fold assignment fixed within one software installation; see §5 for the
  scikit-learn version dependence, which means new seeds are paired with each other but not necessarily
  with the original cells).
- **The label budget applies to the training pool only.** `subsample()` reduces the target _training_ rows;
  the validation fold used for early stopping and best-weight selection is **not** subsampled. A run labelled
  “1%” therefore still consults a full-size labelled validation fold. `n_train_used` in `results.csv` records
  the true number of training images behind every budget point.
- **Budgets are fractions of clusters, not of images.** `subsample()` keeps whole duplicate clusters and always
  retains at least one cluster per class, so a nominal 1% is a lower bound rather than an exact image count.
  Use `n_train_used` for the exact figure.
- **De-duplication is run jointly over both datasets**, so a cluster can in principle span DHA and SIP.
  Splitting is then performed per dataset. Check `manifest.csv` for cross-dataset clusters if this matters
  for your use of the code:
  ```bash
  python -c "import csv,collections; d=collections.defaultdict(set); [d[r['cluster']].add(r['dataset']) for r in csv.DictReader(open('manifest.csv'))]; print(sum(len(v)>1 for v in d.values()), 'clusters span both datasets')"
  ```
- **`ResNet-50` and `AdaBN` are present in the code but are not part of the five reported backbones.**
  `models.py` can build `resnet50`, `rice_model.py` contains a standalone ResNet-50 builder, and `adabn()`
  recalibrates BatchNorm statistics on unlabelled target images. All five reported backbones use
  LayerNorm, so `has_bn()` is false for them and the `adabn` regime is skipped — those cells are simply
  absent from the results. These paths are exploratory leftovers, kept for completeness.
- **`train_from_scratch()` is a misnomer.** It builds with `pretrained=True` and fine-tunes end to end from
  ImageNet-1k weights. Nothing in the study is trained from random initialisation.
- **`rice_data.select()` implements an alternative protocol for SIP** (the fixed train/val/test split written
  by `prep_rice_cv.py`'s `assign_split_B`). The reported experiments do **not** use it — `run_experiments.py`
  rebuilds 5-fold cross-validation for both datasets via `build_folds()`, and the manifest's `split` column is
  unused there. `rice_data.py`'s `__main__` block is a standalone sanity check.
- **Paths are hard-coded.** `prep_rice_cv.py` and `rice_data.py` carry absolute paths from the machines the
  study was run on. Edit them before running.
- **De-duplication is O(n²)** in the number of images (~1.3k here, a few seconds). It will not scale to large
  corpora without an index.

---

## 8. Revision experiments (reviewer round 1)

Three reviewer points needed new runs; the rest of the revision is text. The scripts below reuse the
fold-assignment procedure (`--fold-seed 32`) and the subsampling code of the original runs, and
`results.csv` files are only appended to, never rewritten. Because the realised fold partition depends on
the scikit-learn version (§5), the new cells are paired with each other (same seed, same fold) rather than
with the submitted seed-32 cells.

| Reviewer point                                   | Command                                                                                              | Produces                                                                                                                                                                                                                                                                                                               |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 3 — small DHA, stability of backbone differences | `python run_experiments.py --seeds 32 34 36 --targets dhan_shomadhan` then `python analyze_stats.py` | two extra training seeds for every DHA-evaluated cell with the same fold-assignment procedure; paired Wilcoxon / t / Friedman tests, 95 % CIs, seed-to-seed spread → `paper/stats_summary.md`, `table_backbone_tests.tex`, `table_regime_tests.tex`                                                                    |
| 5 — encoder-FT vs linear probe                   | `python analyze_stats.py`                                                                            | paired regime differences per model and direction (same outputs)                                                                                                                                                                                                                                                       |
| 6 — is the shift in the features?                | `python analyze_features.py segformer_v0 --folds all`                                                | domain-classifier balanced accuracy / proxy A-distance for ImageNet, source, target-only and encoder-adapted features; label-free bias recalibration of the source head; logistic-regression probes; t-SNE → `results/<model>/feature_analysis.json`, `paper/table_feature_analysis.tex`, `paper/fig_tsne_<model>.pdf` |
| 7 — few-shot sampling                            | `python chance_baselines.py` and `python run_fewshot_repeats.py segformer_v0 --draws 5`              | exact image counts behind every budget and fold; five random draws per budget under full and budget-matched validation → `paper/table_budget_sizes.tex`, `results/<model>/fewshot_repeats.csv`, `paper/table_fewshot_repeats_<model>.tex` (via `make_paper_outputs.py`)                                                |
| 9 — chance level                                 | `python chance_baselines.py`                                                                         | macro-F1 of uniform / prior-matched / single-class predictors on the real test folds → `paper/table_chance.tex`, `paper/table_fold_composition.tex`                                                                                                                                                                    |

Suggested order on the cluster (the MiT-B0 scripts take minutes; the multi-seed run over all five
backbones is the long one):

```bash
python chance_baselines.py                                                   # no GPU needed
python run_experiments.py --seeds 32 34 36 --targets dhan_shomadhan --save-adapted --save-indomain
python run_experiments.py --models segformer_v0 --seeds 32 34 36 --save-adapted --save-indomain   # optional: SIP cells too
python run_fewshot_repeats.py segformer_v0 --draws 5
python analyze_features.py segformer_v0 --folds all
python analyze_stats.py
python make_paper_outputs.py
```

On a Windows machine with a CUDA build of torch (for an RTX 50-series GPU and Python 3.13:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`) the same six steps
run in order with `powershell -ExecutionPolicy Bypass -File .\run_revision.ps1`, which logs to
`results/revision_log.txt` and can be restarted after an interruption. Copy the submitted `results/`
folder (the five `results.csv` files and `results/ckpt/source_*_seed32.pt`) into the repo first,
otherwise the seed-32 cells are trained again. Data loading on Windows: `RICE_NUM_WORKERS` sets the
number of `DataLoader` workers (default 4, persistent across epochs; 0 disables multiprocessing), and
`fit()` decodes the validation images once per run and reuses the tensors in every epoch, because the
validation transform is deterministic (identical predictions, but several times faster on the small
training subsets of the few-shot sweep, whose runtime is dominated by JPEG decoding).

Notes

- `--seeds` adds training seeds only; seed 32 reproduces every original cell, and the seed spread
  isolates initialisation / data-order variance. `--targets` restricts the run to cells evaluated on the
  given dataset (in-domain on it and transfer into it).
- `run_fewshot_repeats.py` writes a separate `fewshot_repeats.csv` with the extra columns `draw`,
  `val_mode` and `n_val_used`. All five draws are trained by the script (draw 0 uses the training seed of the
  original run, so `subsample()` is called exactly as in `run_experiments.py`), so that the draws and the two
  validation protocols share one machine, one software stack and one fold partition and are exactly paired.
  The original `results.csv` cell is copied alongside with `val_mode=original` for reference only; it is not
  the same subset when the fold partition differs (§5).
- `analyze_features.py` trains the target-only and encoder-adapted model for the requested folds itself
  when the `--save-indomain` / `--save-adapted` checkpoints are absent (cheap for MiT-B0).
- The manifest path can be overridden with the `RICE_MANIFEST` environment variable instead of editing
  `rice_data.py`.

---

## 9. Citation

```bibtex
@article{amato2026crossdataset,
  title   = {Cross-Dataset Generalisation of Rice Leaf Disease Classifiers:
             Evaluating Intra-Crop Domain Shift and Target-Domain Adaptation},
  author  = {Amato, Flora and Ghosh, Rajib Chandra and Mondal, Semanto and Moccardi, Alberto},
  year    = {2026}
}
```
