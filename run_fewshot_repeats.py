"""
run_fewshot_repeats.py  (revision experiment, reviewer point 7)

Repeated random draws of the labelled target subset and budget-matched validation
for the few-shot label-efficiency curve of ONE backbone (default MiT-B0).

Every (direction, fold, budget) cell is run with D independent draws of the labelled
training subset, under two model-selection protocols:

  val_mode = full      early stopping / best-weight selection on the FULL validation
                       fold (protocol of the original submission)
  val_mode = matched   the validation fold is subsampled with the same budget and the
                       same rules as the training subset (whole near-duplicate clusters,
                       at least one cluster per class), so the total number of labelled
                       target images is budget-matched

Draw 0 uses the training seed of the original run (so subsample() is called exactly as
in run_experiments.py); draws 1..D-1 use derived seeds. ALL draws, including draw 0,
are trained here, so that the five draws and the two validation protocols share one
machine, one software stack and one fold assignment and are exactly paired. The
original cell of results/<model>/results.csv, when present, is copied into the output
with val_mode=original for reference: it is NOT guaranteed to be the same subset,
because the shuffled fold assignment of StratifiedGroupKFold (and hence every
downstream random draw) changes with the scikit-learn version and with the file
enumeration order of the machine that produced the manifest.
The training seed is kept fixed, so differences between draws isolate the effect of
WHICH images were labelled.

Output: results/<model>/fewshot_repeats.csv  (resume-aware; safe to kill and restart)
        results/<model>/fewshot_repeats_summary.txt

Run:
    python run_fewshot_repeats.py segformer_v0 --draws 5
    python run_fewshot_repeats.py segformer_v0 --draws 5 --budgets 0.01 0.05 0.10 0.25 --modes full
"""

import argparse
import csv
import json
import time
from collections import defaultdict

import numpy as np
import torch

from models import ALL_MODELS
from rice_data import load_manifest, make_loader, subsample
import run_experiments as RX
from run_experiments import (A, B, TRANSFER, FOLDS, FOLD_SEED, AGG, adapt, batch_for,
                             build_folds, metrics, no_leak, predict, source_model,
                             split_for_fold)

BUDGETS = [0.01, 0.05, 0.10, 0.25]
VAL_MODES = ["full", "matched"]
ORIGINAL = "original"      # val_mode tag of the cells copied from results.csv (reference only)
COLS = (["model", "direction", "regime", "budget", "fold", "seed", "draw", "val_mode",
         "n_test", "n_train_used", "n_val_used"] + AGG + ["per_class", "confusion"])


def out_csv(mname):
    return RX.OUT / mname / "fewshot_repeats.csv"


def draw_seed(seed, d):
    """draw 0 reproduces the original subsample(seed) call exactly."""
    return seed if d == 0 else seed + 1000 * d


def rkey(direction, regime, budget, fold, seed, draw, val_mode):
    return (direction, regime, f"{float(budget):.4f}", str(fold), str(seed), str(draw), val_mode)


def load_done(path):
    done = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add(rkey(r["direction"], r["regime"], r["budget"], r["fold"],
                              r["seed"], r["draw"], r["val_mode"]))
    return done


def load_original(mname):
    """Cells of results.csv, keyed like rkey without draw/val_mode -> row."""
    orig = {}
    p = RX.model_csv(mname)
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                orig[(r["direction"], r["regime"], f'{float(r["budget"]):.4f}',
                      str(r["fold"]), str(r["seed"]))] = r
    return orig


def append_row(path, row):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main(mname, draws, budgets, val_modes, modes, seeds, fold_seed):
    RX.OUT.mkdir(exist_ok=True); RX.CKPT.mkdir(parents=True, exist_ok=True)
    path = out_csv(mname)
    done = load_done(path)
    orig = load_original(mname)
    rows_all = load_manifest()
    DATA = {ds: [r for r in rows_all if r["dataset"] == ds] for ds in (A, B)}
    folds = {ds: build_folds(DATA[ds], fold_seed) for ds in (A, B)}

    n_cells = (len(seeds) * len(TRANSFER) * len(FOLDS) * len(budgets)
               * draws * len(val_modes) * len(modes))
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"model={mname} seeds={seeds} budgets={budgets} draws={draws} "
          f"val_modes={val_modes} modes={modes}")
    print(f"cells: {n_cells} ({len(done)} already recorded; the original seed cells of "
          f"results.csv are additionally copied with val_mode={ORIGINAL} for reference)\n")
    t0 = time.time()

    def emit(direction, regime, budget, fold, seed, draw, val_mode, y, p, n_tr, n_val):
        agg, pc, cm = metrics(y, p)
        row = {"model": mname, "direction": direction, "regime": regime, "budget": budget,
               "fold": fold, "seed": seed, "draw": draw, "val_mode": val_mode,
               "n_test": int(len(y)), "n_train_used": n_tr, "n_val_used": n_val, **agg,
               "per_class": json.dumps(pc), "confusion": json.dumps(cm)}
        append_row(path, row)
        done.add(rkey(direction, regime, budget, fold, seed, draw, val_mode))
        print(f"  {direction:26s} {regime:11s} b={budget:<5} f{fold} s{seed} d{draw} {val_mode:7s} "
              f"n_tr={n_tr:<4d} n_val={n_val:<4d} F1m={agg['f1_macro']:.4f}")

    for seed in seeds:
        for src, tgt in TRANSFER:
            direction = f"{src}->{tgt}"
            print(f"\n== {mname} | seed {seed} | {direction}")
            state = source_model(mname, DATA[src], folds[src], src, seed)
            for k in FOLDS:
                tr_pool, vl, te = split_for_fold(DATA[tgt], folds[tgt], k)
                te_loader = make_loader(te, False, batch_size=batch_for(mname, tgt))
                for budget in budgets:
                    for d in range(draws):
                        sub = subsample(tr_pool, budget, seed=draw_seed(seed, d))
                        for val_mode in val_modes:
                            vsub = vl if val_mode == "full" else \
                                subsample(vl, budget, seed=draw_seed(seed, d) + 1)
                            no_leak(sub, ("val", vsub), ("test", te))
                            for mode in modes:
                                regime = f"ft_{mode}"
                                if d == 0 and val_mode == "full":
                                    # keep the original run's cell next to the new ones (reference only)
                                    o = orig.get((direction, regime, f"{float(budget):.4f}",
                                                  str(k), str(seed)))
                                    if o is not None and \
                                            rkey(direction, regime, budget, k, seed, 0, ORIGINAL) not in done:
                                        row = dict(o)
                                        row.update({"draw": 0, "val_mode": ORIGINAL, "n_val_used": ""})
                                        append_row(path, row)
                                        done.add(rkey(direction, regime, budget, k, seed, 0, ORIGINAL))
                                        print(f"  {direction:26s} {regime:11s} b={budget:<5} f{k} s{seed} "
                                              f"d0 {ORIGINAL} [copied from results.csv for reference]")
                                if rkey(direction, regime, budget, k, seed, d, val_mode) in done:
                                    continue
                                m = adapt(mname, state, sub, vsub, tgt, mode, seed)
                                y, p = predict(m, te_loader)
                                emit(direction, regime, budget, k, seed, d, val_mode,
                                     y, p, len(sub), len(vsub))
                                del m; torch.cuda.empty_cache()

    summarize(path)
    print(f"\ntotal time this session: {(time.time()-t0)/60:.1f} min")


def summarize(path):
    """mean +- SD over folds x draws, and the SD across draws of the fold mean."""
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    cells = defaultdict(list)                          # key -> f1 of every (fold, draw)
    by_draw = defaultdict(lambda: defaultdict(list))   # key -> draw -> f1 per fold
    n_tr = defaultdict(list)
    for r in rows:
        kk = (r["direction"], r["regime"], f'{float(r["budget"]):.2f}', r["val_mode"])
        cells[kk].append(float(r["f1_macro"]))
        by_draw[kk][r["draw"]].append(float(r["f1_macro"]))
        n_tr[kk].append(int(float(r["n_train_used"])))
    lines = [f"{'direction':26s} {'regime':11s} {'bud':>5s} {'val':8s} {'n_tr':>5s} "
             f"{'f1_macro (folds x draws)':>26s} {'n':>4s} {'SD over draws of fold mean':>28s}",
             "-" * 124]
    for kk, v in sorted(cells.items()):
        v = np.array(v)
        fold_means = [np.mean(x) for x in by_draw[kk].values()]
        sd_draw = np.std(fold_means) if len(fold_means) > 1 else float("nan")
        lines.append(f"{kk[0]:26s} {kk[1]:11s} {kk[2]:>5s} {kk[3]:8s} {np.mean(n_tr[kk]):5.1f} "
                     f"{v.mean():>14.4f} +- {v.std():.4f} {len(v):4d} {sd_draw:>28.4f}")
    txt = "\n".join(lines)
    print("\n" + txt)
    (path.parent / "fewshot_repeats_summary.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="few-shot repeated draws + budget-matched validation")
    ap.add_argument("model", choices=ALL_MODELS)
    ap.add_argument("--draws", type=int, default=5, help="random draws per budget (draw 0 = original)")
    ap.add_argument("--budgets", nargs="+", type=float, default=BUDGETS)
    ap.add_argument("--val-modes", nargs="+", choices=VAL_MODES, default=VAL_MODES)
    ap.add_argument("--modes", nargs="+", choices=["head", "encoder", "full"], default=["full"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[32])
    ap.add_argument("--fold-seed", type=int, default=FOLD_SEED)
    a = ap.parse_args()
    main(a.model, a.draws, a.budgets, a.val_modes, a.modes, a.seeds, a.fold_seed)
