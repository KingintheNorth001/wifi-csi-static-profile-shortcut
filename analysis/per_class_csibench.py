"""Per-class F1 and confusion matrices on CSI-Bench from saved Kaggle predictions (no retraining).

Inputs: the preds/ folders written by kaggle/k06_input_ablation.py and kaggle/k05_official_pipeline_scz.py
        (not in this repository): <KAGGLE_RESULTS>/input_ablation_k06/preds/<input>_s<seed>.npz (CNN_w8, 3 seeds)
        and <KAGGLE_RESULTS>/official_pipeline_scz_lrfix/preds/resnet18_<input>_s42.npz (official code, LR fixed).
        KAGGLE_RESULTS (environment variable) defaults to results/kaggle.
Labels: sorted train labels, identical to the official loader (checked against cache_info.json class counts).

usage: KAGGLE_RESULTS=/path/to/kaggle/outputs python analysis/per_class_csibench.py
Output: results/kaggle/per_class/{per_class_f1.csv, confusion_<model>_<split>.csv, summary.md}
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("KAGGLE_RESULTS", os.path.join(ROOT, "results", "kaggle"))
OUT = os.path.join(ROOT, "results", "kaggle", "per_class")
CLASSES = ["jumping", "running", "seated-breathing", "walking", "waving hand"]
SPLITS = {"test_id": "ID", "test_cross_device": "cross-device", "test_cross_env": "cross-env",
          "test_cross_user": "cross-user"}
MODELS = {  # label -> list of (npz path, key prefix)
    "CNN_w8 global_z": [(f"input_ablation_k06/preds/global_z_s{s}.npz", "") for s in (42, 43, 44)],
    "CNN_w8 sc_z": [(f"input_ablation_k06/preds/sc_z_s{s}.npz", "") for s in (42, 43, 44)],
    "CNN_w8 static_only": [(f"input_ablation_k06/preds/static_only_s{s}.npz", "") for s in (42, 43, 44)],
    "ResNet-18 official_z (official code)": [("official_pipeline_scz_lrfix/preds/resnet18_official_z_s42.npz", "official__")],
    "ResNet-18 sc_z (official code)": [("official_pipeline_scz_lrfix/preds/resnet18_sc_z_s42.npz", "official__")],
}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, md = [], ["# CSI-Bench per-class F1 (%)\n",
                    "Mean over seeds (CNN_w8: 3 seeds; official-code ResNet-18: seed 42). OOD3 = mean of the three OOD splits.\n"]
    for model, files in MODELS.items():
        loaded = [np.load(os.path.join(RES, f)) for f, _ in files]
        pre = files[0][1]
        for sp, role in SPLITS.items():
            per_seed = np.array([f1_score(z[pre + sp + "_y"], z[pre + sp + "_p"], labels=range(5), average=None,
                                          zero_division=0) * 100 for z in loaded])
            for c, name in enumerate(CLASSES):
                rows.append(dict(model=model, split=role, cls=name, f1_mean=per_seed[:, c].mean(),
                                 f1_std=per_seed[:, c].std(ddof=1) if len(per_seed) > 1 else 0.0,
                                 n=int((loaded[0][pre + sp + "_y"] == c).sum())))
            cm = sum(confusion_matrix(z[pre + sp + "_y"], z[pre + sp + "_p"], labels=range(5)) for z in loaded)
            pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
                os.path.join(OUT, f"confusion_{model.split(' (')[0].replace(' ', '_')}_{role}.csv"))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "per_class_f1.csv"), index=False)

    # wide table: rows = model x split (+ OOD3), cols = classes
    w = df.pivot_table(index=["model", "split"], columns="cls", values="f1_mean", sort=False)[CLASSES]
    ood = df[df.split != "ID"].groupby(["model", "cls"], sort=False).f1_mean.mean().unstack()[CLASSES]
    ood.index = pd.MultiIndex.from_tuples([(m, "OOD3") for m in ood.index])
    w = pd.concat([w, ood]).sort_index(level=0, sort_remaining=False)
    w["macro"] = w[CLASSES].mean(1)
    order = {s: i for i, s in enumerate(list(SPLITS.values()) + ["OOD3"])}
    w = w.reset_index().rename(columns={"level_0": "model", "level_1": "split"})
    w["_o"] = w.split.map(order); w["_m"] = w.model.map({m: i for i, m in enumerate(MODELS)})
    w = w.sort_values(["_m", "_o"]).drop(columns=["_o", "_m"])
    md.append(w.to_markdown(index=False, floatfmt=".1f"))

    # OOD error structure: where do errors go? (summed over the three OOD splits and seeds)
    md.append("\n## Where OOD errors go (rows = true class, % of that class's OOD windows)\n")
    for model, files in MODELS.items():
        loaded = [np.load(os.path.join(RES, f)) for f, _ in files]
        pre = files[0][1]
        cm = sum(confusion_matrix(z[pre + sp + "_y"], z[pre + sp + "_p"], labels=range(5))
                 for z in loaded for sp in list(SPLITS)[1:])
        pct = pd.DataFrame(cm / cm.sum(1, keepdims=True) * 100, index=CLASSES, columns=CLASSES)
        md.append(f"### {model}\n")
        md.append(pct.to_markdown(floatfmt=".1f") + "\n")
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
