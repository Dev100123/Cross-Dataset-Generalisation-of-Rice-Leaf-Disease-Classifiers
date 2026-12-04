"""
analyze_features.py  (revision experiment, reviewer point 6)

Feature-level evidence on WHERE the cross-dataset shift lies, for one backbone (default
MiT-B0), computed from the saved source checkpoints
(results/ckpt/source_<model>_<dataset>_seed<seed>.pt written by run_experiments.py).

For each transfer direction src->tgt and each requested target fold k:

  (1) Domain separability. Pooled pre-logit features are extracted for the source
      validation fold (fold 0 of the source, never used for gradient updates) and the target
      TEST fold k. A class-balanced logistic-regression domain classifier (DHA vs SIP) is
      scored by 5-fold cross-validated balanced accuracy; proxy A-distance = 2(1 - 2 err)
      [Ben-David et al., 2010]. Done for four encoders:
          imagenet     ImageNet-1k weights, no rice training
          source       the source-trained model (what zero-shot transfer uses)
          target_only  trained on the target training folds from ImageNet weights
          encoder_ft   source model after encoder fine-tuning on the target (100% labels)
  (2) Label-free head recalibration. The source classifier's logit bias is adjusted
      (Saerens-style prior correction, NO labels used) so that its mean predicted class
      distribution on the unlabelled target training pool is uniform (or equals the target
      training prior). Zero-shot macro-F1 on the target test fold before / after. If the
      collapse persists, the failure is not a mis-set decision rule.
  (3) Representation deficit. A logistic-regression probe is fitted on frozen features of
      the target training folds and evaluated on the target test fold for the same four
      encoders. The gap between the source encoder and the target_only / encoder_ft
      encoders is the share of the loss attributable to the representation; the imagenet
      row shows whether source training helped or hurt the features for the target.
  (4) t-SNE of the source-model features of ALL images, coloured by dataset and by disease.

target_only / encoder_ft weights are loaded from results/ckpt/ if run_experiments.py was
run with --save-indomain / --save-adapted; otherwise they are trained here (cheap for
MiT-B0) and saved under the same names.

Output: results/<model>/feature_analysis.json
        paper/table_feature_analysis.tex
        paper/fig_tsne_<model>.pdf / .png

Run:
    python analyze_features.py segformer_v0                 # fold 0 of each direction
    python analyze_features.py segformer_v0 --folds all     # all five folds
    python analyze_features.py segformer_v0 --no-tsne
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models import ALL_MODELS, DEVICE, build_model
from rice_data import CLASSES, load_manifest, make_loader
import run_experiments as RX
from run_experiments import (A, B, FOLDS, FOLD_SEED, TRANSFER, adapt, adapted_ckpt, batch_for,
                             build_folds, indomain_ckpt, load_state, set_seed, source_model,
                             split_for_fold, train_from_scratch)

PAPER = Path("paper")
SHORT = {A: "DHA", B: "SIP"}
NICE = ["Brown spot", "Blast", "Leaf scald", "Sheath blight"]
MODEL_NICE = {"resnet50": "ResNet-50", "vit": "ViT-B/16", "convnext_tiny": "ConvNeXt-T",
              "convnext_large": "ConvNeXt-L", "segformer_v0": "MiT-B0", "segformer_v5": "MiT-B5"}
ENCODERS = ["imagenet", "source", "target_only", "encoder_ft"]
ENC_NICE = {"imagenet": "ImageNet-1k only", "source": "source-trained (zero-shot)",
            "target_only": "target-only", "encoder_ft": "source + encoder-FT on target"}
C = len(CLASSES)


# ----------------------------------------------------------------------------
# features / logits
# ----------------------------------------------------------------------------

def penultimate(model, x):
    """Pooled pre-logit features for every backbone built by models.py."""
    net = model.net
    if model.kind == "timm":
        return net.forward_head(net.forward_features(x), pre_logits=True)
    # HF SegformerForImageClassification: mean-pool the last hidden state, as its forward() does
    h = net.segformer(pixel_values=x)[0]
    return h.flatten(2).mean(-1) if h.dim() == 4 else h.mean(1)


@torch.no_grad()
def run(model, rows, bs, what="feat"):
    model.eval()
    outs, ys = [], []
    for x, y in make_loader(rows, False, batch_size=bs):
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", enabled=torch.cuda.is_available()):
            o = penultimate(model, x) if what == "feat" else model(x)
        outs.append(o.float().cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(outs), np.concatenate(ys)


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))


def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", labels=list(range(C)), zero_division=0))


def domain_separability(f_src, f_tgt, seed=0):
    X = np.concatenate([f_src, f_tgt])
    d = np.r_[np.zeros(len(f_src), int), np.ones(len(f_tgt), int)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = cross_val_predict(clf(), X, d, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    bacc = balanced_accuracy_score(d, pred)
    return {"domain_balanced_acc": float(bacc),
            "proxy_a_distance": float(np.clip(2 * (1 - 2 * (1 - bacc)), 0, 2))}


def probe(f_tr, y_tr, f_te, y_te):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = clf().fit(f_tr, y_tr).predict(f_te)
    return macro_f1(y_te, p)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_bias(logits_unlabelled, target_prior, n_iter=1000, step=0.5, tol=1e-7):
    """Additive logit bias b such that mean softmax(logits + b) == target_prior. Uses no labels."""
    b = np.zeros(logits_unlabelled.shape[1])
    for _ in range(n_iter):
        p = softmax(logits_unlabelled + b).mean(0)
        upd = np.log(target_prior) - np.log(np.maximum(p, 1e-12))
        b += step * upd
        if np.abs(upd).max() < tol:
            break
    return b - b.mean()


def pred_hist(p):
    return (np.bincount(p, minlength=C) / len(p)).round(3).tolist()


# ----------------------------------------------------------------------------
# encoders
# ----------------------------------------------------------------------------

def get_encoder(name, mname, src, tgt, src_state, DATA, folds, k, seed):
    if name == "imagenet":
        return build_model(mname, pretrained=True)
    if name == "source":
        return load_state(mname, src_state)
    if name == "target_only":
        p = indomain_ckpt(mname, tgt, k, seed)
        if p.exists():
            print(f"    [cached] {p.name}")
            return load_state(mname, torch.load(p, map_location="cpu"))
        tr, vl, _ = split_for_fold(DATA[tgt], folds[tgt], k)
        set_seed(seed)
        model, _ = train_from_scratch(mname, tr, vl, tgt)
        p.parent.mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), p)
        return model
    if name == "encoder_ft":
        p = adapted_ckpt(mname, src, tgt, "encoder", k, seed)
        if p.exists():
            print(f"    [cached] {p.name}")
            return load_state(mname, torch.load(p, map_location="cpu"))
        tr, vl, _ = split_for_fold(DATA[tgt], folds[tgt], k)
        model = adapt(mname, src_state, tr, vl, tgt, "encoder", seed)
        p.parent.mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), p)
        return model
    raise ValueError(name)


# ----------------------------------------------------------------------------
# aggregation / outputs
# ----------------------------------------------------------------------------

def aggregate(per_fold):
    m = {"recalibration": {}, "encoders": {}}
    for key in ("zero_shot_f1", "uniform_prior_f1", "train_prior_f1"):
        v = [r["recalibration"][key] for r in per_fold]
        m["recalibration"][key] = [float(np.mean(v)), float(np.std(v))]
    for enc in ENCODERS:
        m["encoders"][enc] = {}
        for key in ("domain_balanced_acc", "proxy_a_distance", "probe_f1"):
            v = [r["encoders"][enc][key] for r in per_fold]
            m["encoders"][enc][key] = [float(np.mean(v)), float(np.std(v))]
    return m


def nice_dir(d):
    s, t = d.split("->")
    return f"{SHORT[s]}$\\rightarrow${SHORT[t]}"


def ms(v):
    return f"{v[0]:.3f}$\\pm${v[1]:.3f}"


def write_tex(out, mname):
    L = [r"\begin{table*}[t]\centering\small",
         rf"\caption{{Feature-level analysis of the domain shift ({MODEL_NICE.get(mname, mname)}; "
         rf"mean$\pm$SD over target folds {out['folds']}). Domain bal.\ acc.: balanced accuracy of a "
         r"linear DHA-vs-SIP classifier on frozen pooled features (0.5 = indistinguishable); "
         r"$\hat d_{\mathcal{A}}$: proxy $\mathcal{A}$-distance $=2(1-2\,\mathrm{err})$; probe: macro-F1 "
         r"of a logistic-regression probe fitted on the target training folds and evaluated on the target "
         r"test fold. Bottom: zero-shot macro-F1 of the source model before and after a label-free "
         r"adjustment of the classifier bias that makes the mean predicted class distribution on "
         r"unlabelled target images uniform (or equal to the target training prior)}",
         r"\label{tab:feature_analysis}",
         r"\begin{tabular}{llccc}", r"\toprule",
         r"Direction & Encoder & Domain bal.\ acc. & $\hat d_{\mathcal{A}}$ & Probe macro-F1 \\",
         r"\midrule"]
    for direction, d in out["directions"].items():
        for i, enc in enumerate(ENCODERS):
            e = d["mean"]["encoders"][enc]
            first = nice_dir(direction) if i == 0 else ""
            L.append(f"{first} & {ENC_NICE[enc]} & {ms(e['domain_balanced_acc'])} & "
                     f"{ms(e['proxy_a_distance'])} & {ms(e['probe_f1'])} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", "", r"\vspace{1ex}", "",
          r"\begin{tabular}{lccc}", r"\toprule",
          r"Direction & Zero-shot & + uniform-prior bias & + target-prior bias \\", r"\midrule"]
    for direction, d in out["directions"].items():
        r = d["mean"]["recalibration"]
        L.append(f"{nice_dir(direction)} & {ms(r['zero_shot_f1'])} & {ms(r['uniform_prior_f1'])} & "
                 f"{ms(r['train_prior_f1'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (PAPER / "table_feature_analysis.tex").write_text("\n".join(L), encoding="utf-8")
    print(f"  {PAPER / 'table_feature_analysis.tex'}")


def tsne_figure(mname, src_states, DATA, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = DATA[A] + DATA[B]
    ds_lab = np.array([0] * len(DATA[A]) + [1] * len(DATA[B]))
    cols = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for row_i, src in enumerate((B, A)):               # SIP-trained encoder, then DHA-trained
        model = load_state(mname, src_states[src])
        f, y = run(model, rows, batch_for(mname, src))
        del model; torch.cuda.empty_cache()
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(
            StandardScaler().fit_transform(f))
        ax = axes[row_i, 0]
        for d, name, col in ((0, "DHA", "#D85A30"), (1, "SIP", "#1D9E75")):
            m_ = ds_lab == d
            ax.scatter(emb[m_, 0], emb[m_, 1], s=6, c=col, label=name, alpha=0.7)
        ax.set_title(f"{SHORT[src]}-trained encoder, coloured by dataset", fontsize=10)
        ax.legend(fontsize=8, markerscale=2)
        ax = axes[row_i, 1]
        for c in range(C):
            for d, mk in ((0, "o"), (1, "^")):
                m_ = (y == c) & (ds_lab == d)
                ax.scatter(emb[m_, 0], emb[m_, 1], s=6, c=cols[c], marker=mk, alpha=0.7,
                           label=f"{NICE[c]} ({'DHA' if d == 0 else 'SIP'})")
        ax.set_title(f"{SHORT[src]}-trained encoder, coloured by disease (o DHA, ^ SIP)", fontsize=10)
        if row_i == 0:
            ax.legend(fontsize=6, markerscale=2, ncol=2)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(PAPER / f"fig_tsne_{mname}.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {PAPER / f'fig_tsne_{mname}.pdf'}")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main(mname, seed, fold_list, do_tsne, fold_seed):
    RX.OUT.mkdir(exist_ok=True); RX.CKPT.mkdir(parents=True, exist_ok=True); PAPER.mkdir(exist_ok=True)
    rows_all = load_manifest()
    DATA = {ds: [r for r in rows_all if r["dataset"] == ds] for ds in (A, B)}
    folds = {ds: build_folds(DATA[ds], fold_seed) for ds in (A, B)}
    print(f"device: {DEVICE} | model {mname} | seed {seed} | target folds {fold_list}")

    out = {"model": mname, "seed": seed, "folds": fold_list, "directions": {}}
    src_states = {}
    for src, tgt in TRANSFER:
        direction = f"{src}->{tgt}"; bs = batch_for(mname, tgt)
        print(f"\n== {direction}")
        if src not in src_states:
            src_states[src] = source_model(mname, DATA[src], folds[src], src, seed)
        src_state = src_states[src]
        # source validation fold: held out from the source model's gradient updates
        S_rows = [DATA[src][i] for i, f in folds[src].items() if f == 0]
        per_fold = []
        for k in fold_list:
            tr_t, vl_t, te_t = split_for_fold(DATA[tgt], folds[tgt], k)
            rec = {"fold": k, "encoders": {}}

            # (2) label-free head recalibration of the source model
            src_model = load_state(mname, src_state)
            z_tr, y_tr = run(src_model, tr_t, bs, "logit")
            z_te, y_te = run(src_model, te_t, bs, "logit")
            prior_tr = np.bincount(y_tr, minlength=C) / len(y_tr)
            b_u = fit_bias(z_tr, np.full(C, 1.0 / C))
            b_p = fit_bias(z_tr, prior_tr)
            rec["recalibration"] = {
                "zero_shot_f1": macro_f1(y_te, z_te.argmax(1)),
                "zero_shot_pred_hist": pred_hist(z_te.argmax(1)),
                "uniform_prior_f1": macro_f1(y_te, (z_te + b_u).argmax(1)),
                "uniform_prior_pred_hist": pred_hist((z_te + b_u).argmax(1)),
                "train_prior_f1": macro_f1(y_te, (z_te + b_p).argmax(1)),
                "bias_uniform": b_u.round(3).tolist(), "bias_train_prior": b_p.round(3).tolist()}
            rc = rec["recalibration"]
            print(f"  fold {k}: zero-shot F1 {rc['zero_shot_f1']:.3f} (pred. hist {rc['zero_shot_pred_hist']}) "
                  f"-> uniform-prior bias {rc['uniform_prior_f1']:.3f}, target-prior bias {rc['train_prior_f1']:.3f}")
            del src_model; torch.cuda.empty_cache()

            # (1) domain separability + (3) representation probe, per encoder
            for enc in ENCODERS:
                model = get_encoder(enc, mname, src, tgt, src_state, DATA, folds, k, seed)
                fS, _ = run(model, S_rows, bs)
                fTe, yTe = run(model, te_t, bs)
                fTr, yTr = run(model, tr_t, bs)
                r = domain_separability(fS, fTe, seed=seed)
                r["probe_f1"] = probe(fTr, yTr, fTe, yTe)
                rec["encoders"][enc] = r
                print(f"    {enc:12s} domain bal.acc {r['domain_balanced_acc']:.3f}  "
                      f"A-dist {r['proxy_a_distance']:.2f}  probe F1 {r['probe_f1']:.3f}")
                del model; torch.cuda.empty_cache()
            per_fold.append(rec)
        out["directions"][direction] = {"per_fold": per_fold, "mean": aggregate(per_fold)}

    (RX.OUT / mname).mkdir(parents=True, exist_ok=True)
    (RX.OUT / mname / "feature_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  {RX.OUT / mname / 'feature_analysis.json'}")
    write_tex(out, mname)
    if do_tsne:
        tsne_figure(mname, src_states, DATA, seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="feature-level analysis of the domain shift")
    ap.add_argument("model", choices=ALL_MODELS)
    ap.add_argument("--seed", type=int, default=32, help="training seed of the source checkpoints")
    ap.add_argument("--folds", nargs="+", default=["0"], help="target fold ids, or 'all'")
    ap.add_argument("--fold-seed", type=int, default=FOLD_SEED)
    ap.add_argument("--no-tsne", action="store_true")
    a = ap.parse_args()
    fl = list(FOLDS) if a.folds == ["all"] else [int(f) for f in a.folds]
    main(a.model, a.seed, fl, not a.no_tsne, a.fold_seed)
