"""
Gap 1: weighted-F1 + accuracy for the CSI-Bench models          (Kaggle, GPU, ~15-30 min)
=========================================================================================

Our paper tables are macro-F1. The literature frontier (Multiresolution Multiplex Graph,
Sensors 2026) is WEIGHTED-F1 (ID 95.96 | device 50.16 | env 44.08 | user 52.19 | OOD 48.81,
OOD = mean of the 3 cross splits), and the CSI-Bench paper gives accuracy / F1.
This cell rescores our models with every metric so the comparison is like-for-like.

No training. Sources:
  A. c06 input_ablation_round2/ablation_results.csv  -> already has acc + weighted_f1 (read only)
  B. c14 cross_architecture_results/results.csv       -> acc + per-class F1; weighted-F1 is
     rebuilt exactly from per-class F1 and the class support of each split (read only)
  C. c17 lightweight_cnn_robust/*.pth (CNN_w8_robust = proposed model)  -> re-evaluated
  D. c19 dg_baselines/*.pth                                            -> re-evaluated
For C and D the .pth checkpoints must be attached (the notebook output versions that
produced them, or a dataset made from them). Missing checkpoints are listed, not fatal.
Re-evaluated macro-F1 is compared with the stored macro-F1 as a sanity check.

Outputs (/kaggle/working/rescore_metrics):
  all_metrics_long.csv   one row per model x seed x split (acc, bal_acc, macro_f1, weighted_f1, %)
  summary_weighted.csv   mean ± std per model, weighted-F1, with OOD3 = mean(device, env, user)
  summary_accuracy.csv   same for accuracy
  literature_compare.md  our models next to the published numbers, per metric
  preds/*.npz            per-sample labels and predictions (for bootstrap CIs later)
"""

import os
import glob
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score

POOL_DIR = None
OUT_DIR = "/kaggle/working/rescore_metrics"
ROOTS = ["/kaggle/working", "/kaggle/input"]

ID = "test_id"
SPLITS = ["test_id", "test_cross_env", "test_cross_user", "test_cross_device", "test_cross_user_env"]
OOD3 = ["test_cross_device", "test_cross_env", "test_cross_user"]          # literature OOD
OOD4 = OOD3 + ["test_cross_user_env"]                                       # our OOD mean
SEEDS = [42, 43, 44]

# c17: name -> (kind, width, eps)    (sc_z always; eps 0.1 for robust, 1e-2 otherwise)
C17 = {"CNN_w8": ("cnn", 8, 1e-2), "CNN_w8_robust": ("cnn", 8, 0.1),
       "CNN_w16": ("cnn", 16, 1e-2), "CNN_w16_robust": ("cnn", 16, 0.1),
       "CNN_w32": ("cnn", 32, 1e-2), "CNN_w32_robust": ("cnn", 32, 0.1),
       "R1_robust": ("r1", None, 0.1)}
C19_METHODS, C19_INPUTS, C19_EPS = ["ERM", "DANN", "MixStyle", "GroupDRO", "CORAL"], ["sc_z", "global_z"], 0.1

EVAL_BATCH_SIZE, DROPOUT = 256, 0.20
NUM_WORKERS = min(4, max(0, (os.cpu_count() or 2) - 1))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# published numbers (see literature review); None = not reported
LIT = [
    # name, metric, ID, device, env, user
    ("Multiresolution Multiplex Graph (Sensors 2026)", "weighted_f1", 95.96, 50.16, 44.08, 52.19),
    ("CSI-Bench Transformer (NeurIPS 2025)", "f1 (paper)", 75.49, 57.80, 47.17, 46.67),
    ("CSI-Bench ViT (NeurIPS 2025)", "f1 (paper)", None, 63.65, 51.86, 51.48),
    ("CSI-Bench ResNet-18 (NeurIPS 2025)", "f1 (paper)", None, 63.57, 50.90, 52.07),
    ("CSI-Bench Transformer (NeurIPS 2025)", "acc", 75.4, 61.82, 54.92, 54.72),
    ("CSI-Bench ViT (NeurIPS 2025)", "acc", None, 66.33, 58.87, 59.00),
    ("CSI-Bench ResNet-18 (NeurIPS 2025)", "acc", None, 66.21, 57.98, 59.24),
]


# ============================================================
# MODELS (copied unchanged from c17 / c19)
# ============================================================

class SmallCNN(nn.Module):
    def __init__(self, nc, c, w):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, (3, 5), padding=(1, 2), bias=False), nn.BatchNorm2d(o), nn.GELU())

        self.encoder = nn.Sequential(block(c, w), nn.MaxPool2d((2, 2)), block(w, 2 * w), nn.MaxPool2d((2, 4)),
                                     block(2 * w, 4 * w), nn.MaxPool2d((2, 4)), block(4 * w, 8 * w))
        self.pool, self.dropout = nn.AdaptiveAvgPool2d(1), nn.Dropout(DROPOUT)
        self.classifier = nn.Sequential(nn.Linear(8 * w, 4 * w), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(4 * w, nc))

    def forward(self, x):
        return self.classifier(self.dropout(self.pool(self.encoder(x)).flatten(1)))


class SEBlock1D(nn.Module):
    def __init__(self, f, r=4):
        super().__init__()
        h = max(4, f // r)
        self.fc1, self.fc2 = nn.Linear(f, h), nn.Linear(h, f)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.gelu(self.fc1(x.mean(1))))).unsqueeze(1)


class R1Net(nn.Module):
    def __init__(self, nc, c, k, hidden=64):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(2 * k, 8), nn.Linear(8, k)
        self.input_proj = nn.Sequential(nn.Linear(c * k, 32), nn.GELU(), nn.Dropout(DROPOUT))
        self.lstm = nn.LSTM(32, hidden, batch_first=True, bidirectional=True)
        self.se, self.dropout = SEBlock1D(2 * hidden), nn.Dropout(DROPOUT)
        self.classifier = nn.Sequential(nn.Linear(4 * hidden, 64), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(64, nc))

    def forward(self, x):
        b, c, k, t = x.shape
        xf = x.float()
        sd = xf.std(dim=3).mean(1)
        dd = (xf[..., 1:] - xf[..., :-1]).std(dim=3).mean(1)
        s = torch.cat([torch.log(sd + 1e-4), torch.log(dd + 1e-4)], 1)
        g = torch.sigmoid(self.fc2(F.gelu(self.fc1(s - s.mean(1, keepdim=True)))))
        x = x * g.to(x.dtype).view(b, 1, k, 1)
        h, _ = self.lstm(self.input_proj(x.permute(0, 3, 1, 2).reshape(b, t, c * k)))
        h = self.se(h)
        return self.classifier(self.dropout(torch.cat([h.mean(1), h.max(1).values], 1)))


class CNNw(nn.Module):
    """c19 backbone (MixStyle layers are parameter-free and inactive at eval, so omitted)."""

    def __init__(self, nc, c, w=8):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, (3, 5), padding=(1, 2), bias=False), nn.BatchNorm2d(o), nn.GELU())

        self.b1, self.b2 = block(c, w), block(w, 2 * w)
        self.b3, self.b4 = block(2 * w, 4 * w), block(4 * w, 8 * w)
        self.p1, self.p2, self.p3 = nn.MaxPool2d((2, 2)), nn.MaxPool2d((2, 4)), nn.MaxPool2d((2, 4))
        self.pool, self.dropout = nn.AdaptiveAvgPool2d(1), nn.Dropout(DROPOUT)
        self.classifier = nn.Sequential(nn.Linear(8 * w, 4 * w), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(4 * w, nc))

    def forward(self, x):
        x = self.p2(self.b2(self.p1(self.b1(x))))
        x = self.b4(self.p3(self.b3(x)))
        return self.classifier(self.dropout(self.pool(x).flatten(1)))


# ============================================================
# HELPERS
# ============================================================

class PoolDataset(Dataset):
    def __init__(self, data, labels, idx):
        self.data, self.labels, self.idx = data, labels, np.asarray(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return torch.from_numpy(np.array(self.data[j], dtype=np.float32)), torch.tensor(int(self.labels[j]))


def find_pool_dir():
    if POOL_DIR:
        return POOL_DIR
    for base in ROOTS:
        hits = glob.glob(os.path.join(base, "**", "pool_info.json"), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError("pool_info.json not found: attach the domain pool.")


def find_file(folder, fname):
    for root in ROOTS:
        hits = glob.glob(os.path.join(root, "**", folder, "**", fname), recursive=True) + \
               glob.glob(os.path.join(root, "**", folder, fname), recursive=True)
        if hits:
            return sorted(set(hits))[0]
    return None


def scores(y, p):
    return {"acc": accuracy_score(y, p) * 100, "bal_acc": balanced_accuracy_score(y, p) * 100,
            "macro_f1": f1_score(y, p, average="macro", zero_division=0) * 100,
            "weighted_f1": f1_score(y, p, average="weighted", zero_division=0) * 100}


@torch.no_grad()
def predict(model, loader, mode, eps):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        if mode == "sc_z":
            x = (x - x.mean(dim=3, keepdim=True)) / (x.std(dim=3, keepdim=True) + eps)
        with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            P.append(model(x).argmax(1).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


def ms(s):
    if s is None:
        return ""
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{s.mean():.2f} ± {s.std():.2f}" if len(s) > 1 else (f"{s.mean():.2f}" if len(s) else "")


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(os.path.join(OUT_DIR, "preds"), exist_ok=True)
    pool = find_pool_dir()
    with open(os.path.join(pool, "pool_info.json")) as f:
        info = json.load(f)
    data = np.memmap(os.path.join(pool, "pool.dat"), dtype="float32", mode="r", shape=tuple(info["shape"]))
    labels = np.load(os.path.join(pool, "labels.npy"))
    valid = np.load(os.path.join(pool, "valid.npy"))
    inv = {v: k for k, v in info["label_mapping"].items()}
    nc = len(inv)
    _, C, K, T = info["shape"]
    sp = {k: np.array(v, dtype=np.int64) for k, v in info["splits"].items()}
    sp = {k: v[valid[v]] for k, v in sp.items()}
    tests = [s for s in SPLITS if s in sp]
    support = {s: np.bincount(labels[sp[s]], minlength=nc) for s in tests}

    rows, notes = [], []

    # ---- A. c06 (already has acc + weighted_f1)
    p = find_file("input_ablation_round2", "ablation_results.csv")
    if p:
        d = pd.read_csv(p)
        for _, r in d.iterrows():
            rows.append({"source": "c06", "model": r["config"], "seed": r["seed"], "split": r["split"],
                         "acc": r["acc"] * 100, "bal_acc": r["bal_acc"] * 100,
                         "macro_f1": r["macro_f1"] * 100, "weighted_f1": r["weighted_f1"] * 100})
        print(f"[c06] {len(d)} rows from {p}")
    else:
        notes.append("c06 ablation_results.csv not found")

    # ---- B. c14 (weighted-F1 rebuilt from per-class F1 x support)
    p = find_file("cross_architecture_results", "results.csv")
    if p:
        d = pd.read_csv(p)
        for _, r in d.iterrows():
            if r["split"] not in support:
                continue
            pc = np.array([r.get(f"f1_{inv[i]}", np.nan) for i in range(nc)], dtype=float)
            w = support[r["split"]]
            rows.append({"source": "c14", "model": f"{r['arch']}|{r['transform']}", "seed": r["seed"],
                         "split": r["split"], "acc": r["acc"] * 100, "bal_acc": r["bal_acc"] * 100,
                         "macro_f1": r["macro_f1"] * 100, "weighted_f1": float((pc * w).sum() / w.sum()) * 100})
        print(f"[c14] {len(d)} rows from {p}")
    else:
        notes.append("c14 results.csv not found")

    # ---- C/D. re-evaluate checkpoints
    loaders = {s: DataLoader(PoolDataset(data, labels, sp[s]), batch_size=EVAL_BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda") for s in tests}
    jobs = []
    stored17 = find_file("lightweight_cnn_robust", "results.csv")
    stored17 = pd.read_csv(stored17).set_index(["config", "seed"]) if stored17 else None
    for name, (kind, w, eps) in C17.items():
        for seed in SEEDS:
            jobs.append(("c17", name, seed, "lightweight_cnn_robust", f"{name}_s{seed}.pth",
                         (lambda kind=kind, w=w: SmallCNN(nc, C, w) if kind == "cnn" else R1Net(nc, C, K)),
                         "sc_z", eps, stored17, (name, seed)))
    stored19 = find_file("dg_baselines", "results.csv")
    stored19 = pd.read_csv(stored19).set_index(["method", "input", "seed"]) if stored19 else None
    for m in C19_METHODS:
        for inp in C19_INPUTS:
            for seed in SEEDS:
                jobs.append(("c19", f"{m}|{inp}", seed, "dg_baselines", f"{m}_{inp}_s{seed}.pth",
                             (lambda: CNNw(nc, C)), inp, C19_EPS, stored19, (m, inp, seed)))

    for src, name, seed, folder, fname, make, mode, eps, stored, key in jobs:
        ck = find_file(folder, fname)
        if ck is None:
            notes.append(f"missing checkpoint {folder}/{fname}")
            continue
        model = make().to(DEVICE)
        sd = torch.load(ck, map_location=DEVICE)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            notes.append(f"{fname}: missing weights {missing[:3]}... -> skipped")
            continue
        preds = {}
        for s in tests:
            y, pr = predict(model, loaders[s], mode, eps)
            preds[f"{s}_y"], preds[f"{s}_p"] = y.astype(np.int8), pr.astype(np.int8)
            r = {"source": src, "model": name, "seed": seed, "split": s, **scores(y, pr)}
            if stored is not None and key in stored.index and s in stored.columns:
                r["stored_macro_f1"] = float(stored.loc[key, s])
            rows.append(r)
        np.savez_compressed(os.path.join(OUT_DIR, "preds", f"{src}_{name.replace('|', '_')}_s{seed}.npz"), **preds)
        print(f"[{src}] {name} s{seed}: " + " | ".join(
            f"{r2['split'].replace('test_', '')} wF1 {r2['weighted_f1']:.1f}" for r2 in rows[-len(tests):]))
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    long = pd.DataFrame(rows)
    long.to_csv(os.path.join(OUT_DIR, "all_metrics_long.csv"), index=False)

    # sanity: re-evaluated macro-F1 vs stored (AMP can move it by ~0.1)
    if "stored_macro_f1" in long:
        diff = (long["macro_f1"] - long["stored_macro_f1"]).abs().dropna()
        print(f"\nSanity: |re-evaluated - stored macro-F1| max {diff.max():.3f}, mean {diff.mean():.3f} "
              f"over {len(diff)} rows" if len(diff) else "\nSanity: no stored values to compare")
        if len(diff) and diff.max() > 0.5:
            notes.append(f"re-evaluated macro-F1 differs from stored by up to {diff.max():.2f}: check eps / transform")

    # ---- summaries per metric
    def summary(metric):
        pv = long.pivot_table(index=["source", "model", "seed"], columns="split", values=metric)
        pv["OOD3"] = pv[[s for s in OOD3 if s in pv]].mean(axis=1)
        pv["OOD4"] = pv[[s for s in OOD4 if s in pv]].mean(axis=1)
        cols = [c for c in [ID] + OOD3 + ["test_cross_user_env", "OOD3", "OOD4"] if c in pv]
        g = pv.groupby(level=["source", "model"])
        tab = pd.DataFrame({c: g[c].apply(ms) for c in cols})
        tab["seeds"] = g.size()
        tab["_sort"] = g["OOD3"].mean()
        return tab.sort_values("_sort", ascending=False).drop(columns="_sort")

    sw, sa = summary("weighted_f1"), summary("acc")
    sw.to_csv(os.path.join(OUT_DIR, "summary_weighted.csv"))
    sa.to_csv(os.path.join(OUT_DIR, "summary_accuracy.csv"))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nWEIGHTED-F1 (%), OOD3 = mean(device, env, user) as in the literature\n", sw.to_string())
    print("\nACCURACY (%)\n", sa.to_string())

    # ---- literature comparison
    lit = pd.DataFrame([{"model": n, "metric": m, "ID": i, "Cross-device": d, "Cross-env": e, "Cross-user": u,
                         "OOD3": round(np.mean([d, e, u]), 2)} for n, m, i, d, e, u in LIT])
    ours = []
    for metric in ["weighted_f1", "macro_f1", "acc"]:
        pv = long.pivot_table(index=["source", "model", "seed"], columns="split", values=metric)
        for key in [("c17", "CNN_w8_robust"), ("c17", "CNN_w8"), ("c17", "CNN_w32"), ("c19", "ERM|sc_z"),
                    ("c06", "A_globalz_meangate"), ("c06", "C_scz_motiongate_timeaug")]:
            if key not in pv.index.droplevel("seed"):
                continue
            x = pv.xs(key, level=["source", "model"])
            ours.append({"model": f"OURS {key[1]}", "metric": metric,
                         "ID": ms(x.get(ID)), "Cross-device": ms(x.get("test_cross_device")),
                         "Cross-env": ms(x.get("test_cross_env")), "Cross-user": ms(x.get("test_cross_user")),
                         "OOD3": ms(x[[s for s in OOD3 if s in x]].mean(axis=1))})
    comp = pd.concat([pd.DataFrame(ours), lit.astype(object)], ignore_index=True)
    with open(os.path.join(OUT_DIR, "literature_compare.md"), "w") as f:
        f.write("# Our CSI-Bench models vs published results\n\n"
                "Compare rows with the SAME metric only. 'f1 (paper)' = the F1 reported by the CSI-Bench paper "
                "(check there whether it is macro or weighted). OOD3 = mean(cross-device, cross-env, cross-user).\n\n")
        f.write(comp.to_markdown(index=False))
        f.write("\n\n## Notes\n\n" + ("\n".join(f"- {n}" for n in notes) if notes else "- none") + "\n")
    print("\n" + comp.to_string(index=False))
    print("\nNotes:\n" + ("\n".join(" - " + n for n in notes) if notes else " - none"))
    print("Saved to", OUT_DIR)


if __name__ == "__main__":
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    main()
