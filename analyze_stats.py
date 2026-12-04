"""
analyze_stats.py  (revision, reviewer points 3 and 5)

Paired statistics over cross-validation folds. All backbones and regimes are evaluated
on the SAME folds (and seeds), so every comparison is paired by (seed, fold).

For each (direction, regime, budget) cell with >= 2 models:
  * mean, SD and 95% t-interval of macro-F1 per model over seeds x folds
  * seed-to-seed SD of the fold mean (if > 1 seed)
  * Friedman test across models; pairwise Wilcoxon signed-rank and paired t-tests,
    Holm-corrected within the cell
For each model and transfer direction (budget 100%):
  * encoder-FT vs linear probe, full FT vs encoder-FT, full FT vs target-only (in-domain)
    with mean difference, 95% CI, Wilcoxon and paired-t p-values

Caveat (also printed): with a single seed each comparison has n = 5 pairs and the exact
two-sided Wilcoxon p-value cannot fall below 0.0625. Add seeds
(python run_experiments.py --seeds 32 34 36) to make the tests informative.

Reads  results/*/results.csv
Writes paper/stats_summary.md, paper/table_regime_tests.tex, paper/table_backbone_tests.tex

Run:  python analyze_stats.py [--metric f1_macro]
"""

import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path("results")
PAPER = Path("paper")
A, B = "dhan_shomadhan", "bact_fungal"
SHORT = {A: "DHA", B: "SIP"}
MODEL_ORDER = ["segformer_v0", "convnext_tiny", "segformer_v5", "vit", "convnext_large", "resnet50"]
NICE = {"segformer_v0": "MiT-B0", "convnext_tiny": "ConvNeXt-T", "segformer_v5": "MiT-B5",
        "vit": "ViT-B/16", "convnext_large": "ConvNeXt-L", "resnet50": "ResNet-50"}
REGIME_NICE = {"in_domain": "target-only", "zero_shot": "zero-shot", "ft_head": "linear probe",
               "ft_encoder": "encoder-FT", "ft_full": "full FT", "adabn": "AdaBN"}


def nice_dir(d):
    s, t = d.split("->")
    return f"{SHORT.get(s, s)}$\\rightarrow${SHORT.get(t, t)}"


def load():
    frames = [pd.read_csv(p) for p in sorted(RESULTS.glob("*/results.csv"))]
    if not frames:
        raise SystemExit(f"no results under {RESULTS}/*/results.csv")
    df = pd.concat(frames, ignore_index=True)
    df["budget"] = df["budget"].astype(float).round(4)
    return df


def ci95(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (x.mean() - h, x.mean() + h)


def paired_p(x, y):
    """(Wilcoxon p, paired-t p) for paired samples; nan where undefined."""
    x = np.asarray(x, float); y = np.asarray(y, float); d = x - y
    pw = pt = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(d) >= 2 and np.any(d != 0):
            try:
                pw = float(stats.wilcoxon(d, alternative="two-sided").pvalue)
            except ValueError:
                pass
            if d.std(ddof=1) > 0:
                pt = float(stats.ttest_rel(x, y).pvalue)
    return pw, pt


def holm(pvals):
    """Holm step-down adjusted p-values (nan preserved)."""
    p = np.asarray(pvals, float); adj = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    if len(idx) == 0:
        return adj
    order = idx[np.argsort(p[idx])]; m = len(order); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p):
    if p is None or np.isnan(p):
        return "--"
    return f"{p:.3f}" if p >= 0.001 else "$<$0.001"


def backbone_tests(df, metric, lines, tex):
    tex += [r"\begin{table*}[t]\centering\small",
            r"\caption{Paired comparisons between backbones over cross-validation folds (macro-F1). "
            r"For each cell: Friedman test across backbones and the pairs whose Holm-corrected "
            r"Wilcoxon signed-rank $p$ is below 0.05. $n$ = number of (seed, fold) pairs}",
            r"\label{tab:backbone_tests}",
            r"\begin{tabular}{llrcl}", r"\toprule",
            r"Direction & Regime & $n$ & Friedman $p$ & Significant pairs (Holm, Wilcoxon) \\",
            r"\midrule"]
    cells = df[["direction", "regime", "budget"]].drop_duplicates().sort_values(
        ["direction", "regime", "budget"])
    for _, c in cells.iterrows():
        sub = df[(df.direction == c.direction) & (df.regime == c.regime) & (df.budget == c.budget)]
        piv = sub.pivot_table(index=["seed", "fold"], columns="model", values=metric).dropna()
        models = ([m for m in MODEL_ORDER if m in piv.columns]
                  + [m for m in piv.columns if m not in MODEL_ORDER])
        if len(models) < 2 or len(piv) < 2:
            continue
        piv = piv[models]
        lines.append(f"\n### {c.direction} | {c.regime} | budget {c.budget:g} | n = {len(piv)} pairs")
        lines.append("| model | mean | SD | 95% CI | seed-SD of fold mean |")
        lines.append("|---|---|---|---|---|")
        for m in models:
            v = piv[m].values; lo, hi = ci95(v)
            seed_means = piv[m].groupby(level="seed").mean()
            ssd = seed_means.std(ddof=1) if len(seed_means) > 1 else np.nan
            lines.append(f"| {NICE.get(m, m)} | {v.mean():.3f} | {v.std(ddof=1):.3f} | "
                         f"[{lo:.3f}, {hi:.3f}] | {'--' if np.isnan(ssd) else f'{ssd:.3f}'} |")
        pf = np.nan
        if len(models) >= 3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    pf = float(stats.friedmanchisquare(*[piv[m].values for m in models]).pvalue)
                except ValueError:
                    pass
        lines.append(f"\nFriedman test across backbones: p = {fmt_p(pf)}")
        pairs = list(itertools.combinations(models, 2))
        pw = [paired_p(piv[a].values, piv[b].values) for a, b in pairs]
        adj_w = holm([x[0] for x in pw]); adj_t = holm([x[1] for x in pw])
        lines.append("\n| pair | mean diff | Wilcoxon p (Holm) | paired-t p (Holm) |")
        lines.append("|---|---|---|---|")
        sig = []
        for (a, b), (w, t), aw, at in zip(pairs, pw, adj_w, adj_t):
            d = (piv[a] - piv[b]).mean()
            lines.append(f"| {NICE.get(a, a)} vs {NICE.get(b, b)} | {d:+.3f} | "
                         f"{fmt_p(w)} ({fmt_p(aw)}) | {fmt_p(t)} ({fmt_p(at)}) |")
            if not np.isnan(aw) and aw < 0.05:
                sig.append(f"{NICE.get(a, a)}/{NICE.get(b, b)}")
        tex.append(f"{nice_dir(c.direction)} & {REGIME_NICE.get(c.regime, c.regime)} & {len(piv)} & "
                   f"{fmt_p(pf)} & " + (", ".join(sig) if sig else "none") + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]


def regime_tests(df, metric, lines, tex):
    lines.append("\n## Regime comparisons per model and transfer direction (budget 100%)")
    lines.append("| model | direction | comparison | n | mean diff | 95% CI | Wilcoxon p | paired-t p |")
    lines.append("|---|---|---|---|---|---|---|---|")
    tex += [r"\begin{table*}[t]\centering\small",
            r"\caption{Paired differences in macro-F1 between adaptation regimes over cross-validation "
            r"folds (100\% target labels). Positive = first regime higher. CI = 95\% $t$-interval; "
            r"$p$ = Wilcoxon signed-rank / paired $t$-test}",
            r"\label{tab:regime_tests}",
            r"\begin{tabular}{llrrcc}", r"\toprule",
            r"Direction & Comparison & $n$ & Mean diff. & 95\% CI & $p$ (W / $t$) \\", r"\midrule"]
    comps = [("ft_encoder", "ft_head", "encoder-FT $-$ linear probe"),
             ("ft_full", "ft_encoder", "full FT $-$ encoder-FT"),
             ("ft_full", "in_domain", "full FT $-$ target-only")]
    models = ([m for m in MODEL_ORDER if m in set(df.model)]
              + [m for m in df.model.unique() if m not in MODEL_ORDER])
    transfer_dirs = sorted(d for d in df.direction.unique() if d.split("->")[0] != d.split("->")[1])
    for m in models:
        tex.append(r"\multicolumn{6}{l}{\textit{" + NICE.get(m, m) + r"}} \\")
        for direction in transfer_dirs:
            tgt = direction.split("->")[1]

            def series(regime, direction=direction, tgt=tgt, m=m):
                d = direction if regime != "in_domain" else f"{tgt}->{tgt}"
                s = df[(df.model == m) & (df.direction == d) & (df.regime == regime) & (df.budget == 1.0)]
                return s.set_index(["seed", "fold"])[metric]

            for r1, r2, label in comps:
                j = pd.concat([series(r1).rename("a"), series(r2).rename("b")], axis=1).dropna()
                if len(j) < 2:
                    continue
                d = (j.a - j.b).values; lo, hi = ci95(d)
                pw, pt = paired_p(j.a.values, j.b.values)
                lines.append(f"| {NICE.get(m, m)} | {direction} | {label} | {len(j)} | {d.mean():+.3f} | "
                             f"[{lo:+.3f}, {hi:+.3f}] | {fmt_p(pw)} | {fmt_p(pt)} |")
                tex.append(f"{nice_dir(direction)} & {label} & {len(j)} & {d.mean():+.3f} & "
                           f"[{lo:+.3f}, {hi:+.3f}] & {fmt_p(pw)} / {fmt_p(pt)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]


def main(metric):
    PAPER.mkdir(exist_ok=True)
    df = load()
    n_seeds = df.seed.nunique()
    lines = ["# Paired statistics over cross-validation folds", "",
             f"metric: {metric}; seeds present: {sorted(df.seed.unique().tolist())}; "
             f"pairs per comparison = seeds x folds = {n_seeds} x 5 = {5 * n_seeds}", ""]
    if n_seeds == 1:
        lines.append("> **Caveat:** single seed, n = 5 pairs: the exact two-sided Wilcoxon p-value cannot "
                     "fall below 0.0625, so only effect sizes and CIs are informative. Add seeds with "
                     "`python run_experiments.py --seeds 32 34 36`.")
    tex_b, tex_r = [], []
    lines.append("\n## Backbone comparisons per cell")
    backbone_tests(df, metric, lines, tex_b)
    regime_tests(df, metric, lines, tex_r)
    (PAPER / "stats_summary.md").write_text("\n".join(lines), encoding="utf-8")
    (PAPER / "table_backbone_tests.tex").write_text("\n".join(tex_b), encoding="utf-8")
    (PAPER / "table_regime_tests.tex").write_text("\n".join(tex_r), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {PAPER / 'stats_summary.md'}, table_backbone_tests.tex, table_regime_tests.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="f1_macro")
    main(ap.parse_args().metric)
