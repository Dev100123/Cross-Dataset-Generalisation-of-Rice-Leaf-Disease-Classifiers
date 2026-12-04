"""
chance_baselines.py  (revision, reviewer points 7 and 9)

Pure bookkeeping, no training. From manifest.csv and the SAME fold assignment and
subsampling code as run_experiments.py it computes

  1. the composition of every fold (training / validation / test images per class)
  2. the number of labelled training images behind each nominal label budget
     (whole near-duplicate clusters, >= 1 cluster per class) for every fold
  3. macro-F1 reference levels on the real test folds:
       - uniform random guessing: analytic expectation, Monte-Carlo mean and the
         95th percentile of a single fold
       - prior-matched random guessing (= 1/C exactly in expectation)
       - single-class (majority) prediction

Output (paper/): table_fold_composition.tex, table_budget_sizes.tex, table_chance.tex,
                 chance_and_budgets.json

Run:  python chance_baselines.py  [--mc 2000] [--fold-seed 32]
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rice_data import CLASSES, CLS2IDX, load_manifest, subsample
from run_experiments import A, B, BUDGETS, FOLDS, FOLD_SEED, build_folds, split_for_fold

PAPER = Path("paper")
SHORT = {A: "DHA", B: "SIP"}
NICE = ["Brown spot", "Blast", "Leaf scald", "Sheath blight"]
C = len(CLASSES)


def counts(rows):
    c = Counter(CLS2IDX[r["cls"]] for r in rows)
    return np.array([c.get(i, 0) for i in range(C)])


def macro_f1(y, p):
    """sklearn's macro-F1 with zero_division=0, in numpy for speed."""
    cm = np.bincount(y * C + p, minlength=C * C).reshape(C, C)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean())


def rng_range(vals):
    lo, hi = min(vals), max(vals)
    return f"{lo}" if lo == hi else f"{lo}--{hi}"


def main(mc, fold_seed):
    PAPER.mkdir(exist_ok=True)
    rows_all = load_manifest()
    DATA = {ds: [r for r in rows_all if r["dataset"] == ds] for ds in (A, B)}
    rng = np.random.default_rng(0)
    report = {}
    comp_lines, budget_lines = [], []

    for ds in (A, B):
        fold_of = build_folds(DATA[ds], fold_seed)
        prior = counts(DATA[ds]) / len(DATA[ds])
        rep = {"n_images": len(DATA[ds]), "n_clusters": len({r["cluster"] for r in DATA[ds]}),
               "class_counts": counts(DATA[ds]).tolist(), "prior": prior.round(4).tolist(),
               "folds": [], "budgets": {}, "chance": {}}
        split_sizes = defaultdict(list)
        split_cls = defaultdict(lambda: [[] for _ in range(C)])
        budget_n, budget_cls = defaultdict(list), defaultdict(list)
        ch = defaultdict(list)

        for k in FOLDS:
            tr, vl, te = split_for_fold(DATA[ds], fold_of, k)
            for name, part in (("Training", tr), ("Val./Test", te)):
                split_sizes[name].append(len(part))
                for i, n in enumerate(counts(part)):
                    split_cls[name][i].append(int(n))
            rep["folds"].append({"fold": k, "train": len(tr), "val": len(vl), "test": len(te),
                                 "train_per_class": counts(tr).tolist(),
                                 "test_per_class": counts(te).tolist()})
            for b in BUDGETS:
                sub = subsample(tr, b, seed=fold_seed)     # identical to the seed-32 draw of run_experiments
                budget_n[b].append(len(sub)); budget_cls[b].append(counts(sub).tolist())

            # chance levels on this test fold
            y = np.array([CLS2IDX[r["cls"]] for r in te]); n = len(y)
            p_fold = np.bincount(y, minlength=C) / n
            ch["uniform_analytic"].append(float(np.mean(2 * p_fold / (C * p_fold + 1))))
            u = [macro_f1(y, rng.integers(0, C, n)) for _ in range(mc)]
            pm = [macro_f1(y, rng.choice(C, n, p=p_fold)) for _ in range(mc)]
            ch["uniform_mc"].append(float(np.mean(u)))
            ch["uniform_p95"].append(float(np.percentile(u, 95)))
            ch["prior_mc"].append(float(np.mean(pm)))
            ch["majority"].append(macro_f1(y, np.full(n, int(np.argmax(p_fold)))))
            ch["majority_analytic"].append(float(2 * p_fold.max() / (C * (1 + p_fold.max()))))

        rep["chance"] = {k_: {"mean": float(np.mean(v)), "per_fold": v} for k_, v in ch.items()}
        rep["budgets"] = {str(b): {"n_per_fold": budget_n[b], "n_mean": float(np.mean(budget_n[b])),
                                   "per_class_mean": np.mean(budget_cls[b], axis=0).round(1).tolist()}
                          for b in BUDGETS}
        report[SHORT[ds]] = rep

        for name in ("Training", "Val./Test"):
            comp_lines.append(f"{SHORT[ds]} & {name} & {rng_range(split_sizes[name])} & "
                              + " & ".join(rng_range(split_cls[name][i]) for i in range(C)) + r" \\")
        for b in BUDGETS:
            pc = np.mean(budget_cls[b], axis=0)
            budget_lines.append(f"{SHORT[ds]} & {int(round(b * 100))}\\% & {np.mean(budget_n[b]):.1f} & "
                                f"{rng_range(budget_n[b])} & " + " & ".join(f"{x:.1f}" for x in pc) + r" \\")

        print(f"\n{SHORT[ds]}: {len(DATA[ds])} images, {rep['n_clusters']} clusters, prior {prior.round(3).tolist()}")
        for f_ in rep["folds"]:
            print(f"   fold {f_['fold']}: train {f_['train']} val {f_['val']} test {f_['test']}  "
                  f"test/class {f_['test_per_class']}")
        for k_, v in rep["chance"].items():
            print(f"   {k_:18s} {v['mean']:.4f}")
        for b in BUDGETS:
            print(f"   budget {b:<5} n={np.mean(budget_n[b]):6.1f}  per fold {budget_n[b]}  "
                  f"per class {rep['budgets'][str(b)]['per_class_mean']}")

    # ---- LaTeX ----
    head = " & ".join(rf"\textbf{{{n}}}" for n in NICE)
    tex = [r"\begin{table}[t]",
           r"\caption{Composition of the cross-validation folds (ranges over the five iterations). "
           r"Validation folds have the same composition as test folds because every fold serves once in each role}",
           r"\label{tab:fold_composition}",
           r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llccccc}", r"\toprule",
           r"\textbf{Dataset} & \textbf{Split} & \textbf{Images} & " + head + r" \\",
           r"\midrule", *comp_lines, r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (PAPER / "table_fold_composition.tex").write_text("\n".join(tex), encoding="utf-8")

    tex = [r"\begin{table}[t]",
           r"\caption{Number of labelled target training images behind each nominal label budget "
           r"(whole near-duplicate clusters, at least one cluster per class; mean and range over the "
           r"five folds, and mean per class)}",
           r"\label{tab:budget_sizes}",
           r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llcccccc}", r"\toprule",
           r"\textbf{Target} & \textbf{Budget} & \textbf{$n$ (mean)} & \textbf{$n$ (range)} & " + head + r" \\",
           r"\midrule", *budget_lines, r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (PAPER / "table_budget_sizes.tex").write_text("\n".join(tex), encoding="utf-8")

    rA, rB = report["DHA"]["chance"], report["SIP"]["chance"]
    tex = [r"\begin{table}[t]",
           r"\caption{Macro-F1 of uninformed reference predictors on the test folds used in this study "
           r"(mean over the five folds). Class priors are "
           + "/".join(f"{x:.2f}" for x in report["DHA"]["prior"]) + " (DHA) and "
           + "/".join(f"{x:.2f}" for x in report["SIP"]["prior"])
           + " (SIP) for brown spot/blast/leaf scald/sheath blight}",
           r"\label{tab:chance}",
           r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcc}", r"\toprule",
           r"\textbf{Reference predictor} & \textbf{DHA} & \textbf{SIP} \\", r"\midrule",
           f"Uniform random guessing (expected value) & {rA['uniform_mc']['mean']:.3f} & {rB['uniform_mc']['mean']:.3f} \\\\",
           f"Uniform random guessing (95th percentile, single fold) & {rA['uniform_p95']['mean']:.2f} & {rB['uniform_p95']['mean']:.2f} \\\\",
           f"Prior-matched random guessing (expected value) & {rA['prior_mc']['mean']:.3f} & {rB['prior_mc']['mean']:.3f} \\\\",
           f"Single-class (majority) prediction & {rA['majority']['mean']:.3f} & {rB['majority']['mean']:.3f} \\\\",
           r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (PAPER / "table_chance.tex").write_text("\n".join(tex), encoding="utf-8")
    (PAPER / "chance_and_budgets.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n-> {PAPER}/table_fold_composition.tex, table_budget_sizes.tex, table_chance.tex, chance_and_budgets.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=2000, help="Monte-Carlo draws per test fold")
    ap.add_argument("--fold-seed", type=int, default=FOLD_SEED)
    a = ap.parse_args()
    main(a.mc, a.fold_seed)
