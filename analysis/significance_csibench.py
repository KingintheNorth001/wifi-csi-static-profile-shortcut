"""
Significance tests for the CSI-Bench results (CPU, seconds).

Part A (always): from the mean ± std (ddof=1, n=3 seeds) in results/kaggle/*.csv
  A1  ours vs each published model (fixed value): one-sample t-test, df=n-1, + 95% t-CI
  A2  sc_z vs global_z per architecture (k03): Welch t-test
  A3  CNN_w8_robust vs strong re-implemented baselines + sc_z: Welch t-test
  Holm-Bonferroni correction inside each family.
Part B (only if per-sample predictions exist in results/kaggle/preds/**.npz):
  B1  95% bootstrap CI of weighted-F1 per model/split (samples resampled, seed-averaged)
  B2  paired bootstrap of the difference CNN_w8_robust minus X (same resampled indices)

Output: results/kaggle/significance/{tests_summary_stats.csv, bootstrap_*.csv, significance.md}
"""
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "kaggle")
OUT = os.path.join(ROOT, "significance")
os.makedirs(OUT, exist_ok=True)
N_SEEDS = 3
SPLITS = {"Cross-device": "test_cross_device", "Cross-env": "test_cross_env",
          "Cross-user": "test_cross_user", "OOD3": "OOD3"}

# Published numbers (weighted-F1 / acc), see literature_verified.md
PUBLISHED = {
    "weighted_f1": {
        "CSI-Bench ViT": [63.65, 51.86, 51.48, 55.66],
        "CSI-Bench ResNet-18": [63.57, 50.90, 52.07, 55.51],
        "CSI-Bench Transformer": [57.80, 47.17, 46.67, 50.55],
        "Graph (Sensors 2026)": [50.16, 44.08, 52.19, 48.81],
    },
    "acc": {
        "CSI-Bench ViT": [66.33, 58.87, 59.00, 61.40],
        "CSI-Bench ResNet-18": [66.21, 57.98, 59.24, 61.14],
        "CSI-Bench Transformer": [61.82, 54.92, 54.72, 57.15],
    },
}


def parse(cell):
    m = re.match(r"\s*([-\d.]+)\s*±\s*([-\d.]+)", str(cell))
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def load_ours(fname):
    df = pd.read_csv(os.path.join(ROOT, fname))
    return {r["model"]: r for _, r in df.iterrows()}


def load_k03(fname):
    df = pd.read_csv(os.path.join(ROOT, "k03", fname))
    return {f"{r['arch']}|{r['transform']}": r for _, r in df.iterrows()}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def welch(m1, s1, m2, s2, n1=N_SEEDS, n2=N_SEEDS):
    v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
    se = np.sqrt(v1 + v2)
    if se == 0:
        return np.nan, np.nan
    t = (m1 - m2) / se
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    return t, 2 * stats.t.sf(abs(t), df)


rows = []
# ---------------- A1: ours vs published ----------------
for metric, fname in [("weighted_f1", "summary_weighted.csv"), ("acc", "summary_accuracy.csv")]:
    ours = load_ours(fname)
    for model in ["CNN_w8_robust", "CNN_w8", "CNN_w32"]:
        r = ours[model]
        for pub, vals in PUBLISHED[metric].items():
            for (sname, col), ref in zip(SPLITS.items(), vals):
                m, s = parse(r[col])
                se = s / np.sqrt(N_SEEDS)
                t = (m - ref) / se
                p = 2 * stats.t.sf(abs(t), N_SEEDS - 1)
                h = stats.t.ppf(0.975, N_SEEDS - 1) * se
                rows.append(dict(family=f"A1 ours vs published ({metric})", metric=metric, a=model, b=pub,
                                 split=sname, mean_a=m, mean_b=ref, diff=m - ref,
                                 ci95_a=f"[{m - h:.2f}, {m + h:.2f}]", t=t, p=p,
                                 test="one-sample t (df=2)"))

# ---------------- A2: sc_z vs global_z per architecture ----------------
for metric, fname in [("weighted_f1", "summary_weighted.csv"), ("macro_f1", "summary_macro.csv")]:
    k = load_k03(fname)
    for arch in ["ResNet18", "Transformer", "ViT"]:
        a, b = k[f"{arch}|sc_z"], k[f"{arch}|global_z"]
        for sname, col in list(SPLITS.items()) + [("ID", "test_id")]:
            (m1, s1), (m2, s2) = parse(a[col]), parse(b[col])
            t, p = welch(m1, s1, m2, s2)
            rows.append(dict(family=f"A2 sc_z vs global_z ({metric})", metric=metric, a=f"{arch}|sc_z",
                             b=f"{arch}|global_z", split=sname, mean_a=m1, mean_b=m2, diff=m1 - m2,
                             t=t, p=p, test="Welch t"))

# ---------------- A3: CNN_w8_robust vs re-implemented strong + sc_z ----------------
ours_w = load_ours("summary_weighted.csv")
k03_w = load_k03("summary_weighted.csv")
for arch in ["ResNet18", "Transformer", "ViT"]:
    for sname, col in SPLITS.items():
        (m1, s1), (m2, s2) = parse(ours_w["CNN_w8_robust"][col]), parse(k03_w[f"{arch}|sc_z"][col])
        t, p = welch(m1, s1, m2, s2)
        rows.append(dict(family="A3 CNN_w8_robust vs strong+sc_z (weighted_f1)", metric="weighted_f1",
                         a="CNN_w8_robust", b=f"{arch}|sc_z", split=sname, mean_a=m1, mean_b=m2,
                         diff=m1 - m2, t=t, p=p, test="Welch t"))

res = pd.DataFrame(rows)
res["p_holm"] = np.nan
for fam, g in res.groupby("family"):
    res.loc[g.index, "p_holm"] = holm(g["p"].fillna(1).values)
res["sig_0.05"] = res["p_holm"] < 0.05
res.to_csv(os.path.join(OUT, "tests_summary_stats.csv"), index=False)

# ---------------- Part B: bootstrap from per-sample predictions ----------------
from sklearn.metrics import f1_score  # noqa: E402

boot_md = ""
pred_files = glob.glob(os.path.join(ROOT, "**", "preds", "*.npz"), recursive=True)
if pred_files:
    B, rng = 2000, np.random.default_rng(0)
    groups = {}
    for f in pred_files:
        name = re.sub(r"_s\d+$", "", os.path.splitext(os.path.basename(f))[0])
        groups.setdefault(name, []).append(f)
    data = {n: [np.load(f) for f in sorted(fs)] for n, fs in groups.items()}
    ref_name = next((n for n in data if n.endswith("CNN_w8_robust")), None)
    cis, diffs = [], []
    for sname, col in SPLITS.items():
        if col == "OOD3":
            continue
        boot, idx = {}, None
        for name, seeds in data.items():
            if f"{col}_y" not in seeds[0]:
                continue
            y = seeds[0][f"{col}_y"]
            if idx is None:
                idx = rng.integers(0, len(y), size=(B, len(y)))
            if len(y) != idx.shape[1]:
                continue
            vals = np.array([np.mean([f1_score(y[i], s[f"{col}_p"][i], average="weighted") for s in seeds])
                             for i in idx]) * 100
            point = np.mean([f1_score(y, s[f"{col}_p"], average="weighted") for s in seeds]) * 100
            boot[name] = vals
            cis.append(dict(model=name, split=sname, wf1=point, lo=np.percentile(vals, 2.5),
                            hi=np.percentile(vals, 97.5), n_seeds=len(seeds)))
        if ref_name in boot:
            for name, vals in boot.items():
                if name == ref_name:
                    continue
                d = boot[ref_name] - vals
                diffs.append(dict(a=ref_name, b=name, split=sname, diff=d.mean(),
                                  lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                                  p_boot=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    pd.DataFrame(cis).to_csv(os.path.join(OUT, "bootstrap_ci.csv"), index=False)
    pd.DataFrame(diffs).to_csv(os.path.join(OUT, "bootstrap_paired_diff.csv"), index=False)
    boot_md = (f"\n## B. Bootstrap ({B} resamples of test samples, seed-averaged weighted-F1)\n\n"
               + pd.DataFrame(cis).round(2).to_markdown(index=False)
               + "\n\nPaired differences (same resampled indices):\n\n"
               + pd.DataFrame(diffs).round(3).to_markdown(index=False) + "\n")
else:
    boot_md = ("\n## B. Bootstrap\n\nNot run: no per-sample predictions found. Download "
               "`rescore_metrics/preds/` and `strong_baselines_scz/preds/` from the Kaggle output into "
               "`results/kaggle/` and rerun this script.\n")

# ---------------- report ----------------
def table(fam_prefix, cols=("a", "b", "split", "mean_a", "mean_b", "diff", "t", "p", "p_holm", "sig_0.05")):
    g = res[res["family"].str.startswith(fam_prefix)]
    return g[list(cols)].round(4).to_markdown(index=False)


key = res[(res["family"] == "A1 ours vs published (weighted_f1)") & (res["a"] == "CNN_w8_robust")]
md = ["# CSI-Bench significance tests", "",
      "n = 3 seeds per model (ours). Published values are single numbers, treated as fixed. "
      "Holm-Bonferroni within each family. With n=3 (df=2) the t-tests are conservative.", "",
      "## A1. CNN_w8_robust vs published (weighted-F1)", "",
      key[["b", "split", "mean_a", "ci95_a", "mean_b", "diff", "p", "p_holm", "sig_0.05"]].round(4)
      .to_markdown(index=False), "",
      "## A2. sc_z vs global_z (re-implemented ResNet-18 / Transformer / ViT)", "", table("A2"), "",
      "## A3. CNN_w8_robust vs strong architectures with sc_z (weighted-F1)", "", table("A3"), "",
      "Full table incl. accuracy, CNN_w8, CNN_w32: `tests_summary_stats.csv`.", boot_md]
open(os.path.join(OUT, "significance.md"), "w", encoding="utf-8").write("\n".join(md))
print("\n".join(md))
