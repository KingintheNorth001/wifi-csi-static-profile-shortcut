"""
Gap 3: does motion-centric input (sc_z) also help STRONG published architectures?
==================================================================================
                                                         (Kaggle, GPU, resumable)

Reviewers will ask whether sc_z only helps small models. The CSI-Bench paper's strongest
HAR baselines are ResNet-18 and ViT (cross-device/env/user F1 63.6/50.9/52.1 and
63.7/51.9/51.5), plus the Transformer it uses as the main baseline. ViT also beats our
CNN_w8_robust on cross-env (51.9 vs 49.1 macro-F1), so ViT + sc_z is worth knowing.

This cell trains ResNet-18, a Transformer and a ViT on global_z (= the pool as stored,
the paper's input) and on sc_z (per-subcarrier z-score over time), 3 seeds, with the
SAME recipe as cell 14 (cross-architecture, Table 4): AdamW + OneCycle, class-balanced
CE, label smoothing 0.03, 40 epochs, patience 7, model selection on val_id macro-F1,
no augmentation. The only per-architecture change is a lower peak LR for the two
attention models (from-scratch transformers diverge at 2e-3); it is identical for
global_z and sc_z, so the within-architecture comparison stays fair.

IMPORTANT (state in the paper): these are re-implementations of the architecture
families, not the CSI-Bench authors' code or hyper-parameters. The claim they support
is "sc_z improves OOD for ResNet/Transformer/ViT under one shared protocol", not
"we reproduce the CSI-Bench paper's numbers". If you want exact fidelity, put the
model classes from the official repo
(github.com/guozhen-jenn-zhu/CSI-Bench-Real-WiFi-Sensing-Benchmark) into MODEL_CLASSES.

Cost (rough, Kaggle P100/T4): ResNet-18 ~10-25 min/run, Transformer and ViT ~5-15 min/run.
18 runs in total. Results are saved after every run and finished runs are skipped,
so a session timeout loses at most one run: just re-run the cell.
Tip: run SEEDS=[42] first (6 runs) and look at the deltas before spending on 43/44.

Outputs (/kaggle/working/strong_baselines_scz):
  results.csv         one row per arch x transform x seed x split (acc, bal_acc, macro_f1, weighted_f1, per-class F1)
  summary_macro.csv   mean ± std, OOD3 (device/env/user) and OOD4, gap
  summary_delta.csv   sc_z minus global_z per architecture (OOD3, OOD4, ID), macro- and weighted-F1
  preds/*.npz         per-sample predictions (for bootstrap CIs)
"""

import os
import glob
import json
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import mmfi_data as MD   # MM-Fi port: virtual pool over the rfpose cache, setting from MMFI_SETTING

# ============================================================
# CONFIG
# ============================================================

POOL_DIR = MD.pool_dir()               # MM-Fi index of the current setting
OUT_DIR = MD.out_dir("strong_baselines_scz")

TRAIN_SPLIT, VAL_SPLIT, ID_TEST_SPLIT = "train_id", "val_id", "test_id"
TEST_SPLITS = MD.TEST_SPLITS
OOD3 = ["test_cross_device", "test_cross_env", "test_cross_user"]

ARCHS = ["ResNet18", "Transformer", "ViT"]
TRANSFORMS = ["global_z", "sc_z"]
SEEDS = [42, 43, 44]
RUN_ONLY_ARCHS = None                     # e.g. ["ViT"]

# ---- recipe of cell 14 (Table 4)
BATCH_SIZE, EVAL_BATCH_SIZE = 64, 256
EPOCHS, PATIENCE, MIN_DELTA = 40, 7, 1e-4
MAX_LR = {"ResNet18": 2e-3, "Transformer": 5e-4, "ViT": 5e-4}
WEIGHT_DECAY, MAX_GRAD_NORM, LABEL_SMOOTHING, DROPOUT = 5e-5, 1.0, 0.03, 0.20
SCZ_EPS = 1e-2                            # same floor as cell 14
NUM_WORKERS = 0                      # MM-Fi port (Windows, in-process mmap reads)

# ---- attention models
D_MODEL, N_HEADS, FF_DIM, ATTN_DROPOUT = 128, 4, 256, 0.1
TF_LAYERS, TF_TIME_PATCH = 4, 10          # Transformer: tokens = 10-packet time steps (500 -> 50 tokens)
VIT_LAYERS, VIT_PATCH = 6, (8, 25)        # ViT: 2-D patches (subcarrier x time): 56x500 -> 7x20 = 140 tokens

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# DATA (same as cell 14)
# ============================================================

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def find_pool_dir():
    if POOL_DIR:
        return POOL_DIR
    for base in ("/kaggle/working", "/kaggle/input"):
        hits = glob.glob(os.path.join(base, "**", "pool_info.json"), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError("pool_info.json not found.")


class PoolDataset(Dataset):
    def __init__(self, data, labels, idx):
        self.data, self.labels, self.idx = data, labels, np.asarray(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return torch.from_numpy(np.array(self.data[j], dtype=np.float32)), torch.tensor(int(self.labels[j]))


def make_loader(data, labels, idx, bs, shuffle, seed=42):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(PoolDataset(data, labels, idx), batch_size=bs, shuffle=shuffle, drop_last=shuffle,
                      generator=g if shuffle else None, num_workers=NUM_WORKERS,
                      pin_memory=DEVICE.type == "cuda", persistent_workers=NUM_WORKERS > 0)


def transform_torch(x, mode):
    if mode == "sc_z":
        return (x - x.mean(dim=3, keepdim=True)) / (x.std(dim=3, keepdim=True) + SCZ_EPS)
    return x                                # global_z: the pool is already per-sample z-scored


# ============================================================
# MODELS   input [B, C, K, T] = [B, 1, 56, 500]
# ============================================================

class BasicBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o)
        self.c2, self.b2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)
        self.down = (nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
                     if stride != 1 or i != o else nn.Identity())

    def forward(self, x):
        return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x))))) + self.down(x))


class ResNet18(nn.Module):
    """Standard ResNet-18 (same layout as torchvision's, 11.2M params), first conv takes C channels."""

    def __init__(self, nc, c, k, t):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(c, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                  nn.MaxPool2d(3, 2, 1))
        layers, i = [], 64
        for o, s in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            layers += [BasicBlock(i, o, s), BasicBlock(o, o, 1)]
            i = o
        self.layers, self.pool = nn.Sequential(*layers), nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, nc)

    def forward(self, x):
        return self.fc(self.pool(self.layers(self.stem(x))).flatten(1))


def _encoder(layers):
    layer = nn.TransformerEncoderLayer(D_MODEL, N_HEADS, FF_DIM, ATTN_DROPOUT, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class _TokenClassifier(nn.Module):
    def __init__(self, nc, n_tokens, layers):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, D_MODEL))
        self.pos = nn.Parameter(torch.randn(1, n_tokens + 1, D_MODEL) * 0.02)
        self.encoder, self.norm = _encoder(layers), nn.LayerNorm(D_MODEL)
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(D_MODEL, nc))

    def classify(self, tok):
        tok = torch.cat([self.cls.expand(tok.shape[0], -1, -1), tok], 1) + self.pos
        return self.head(self.norm(self.encoder(tok))[:, 0])


class Transformer(_TokenClassifier):
    """Temporal Transformer: one token per TF_TIME_PATCH packets, all subcarriers in the token."""

    def __init__(self, nc, c, k, t):
        super().__init__(nc, t // TF_TIME_PATCH, TF_LAYERS)
        self.p = TF_TIME_PATCH
        self.embed = nn.Linear(c * k * self.p, D_MODEL)

    def forward(self, x):
        b, c, k, t = x.shape
        t = (t // self.p) * self.p
        x = x[..., :t].reshape(b, c, k, t // self.p, self.p).permute(0, 3, 1, 2, 4).reshape(b, t // self.p, -1)
        return self.classify(self.embed(x))


class ViT(_TokenClassifier):
    """ViT on the subcarrier x time image with VIT_PATCH patches."""

    def __init__(self, nc, c, k, t):
        pk, pt = VIT_PATCH
        super().__init__(nc, (k // pk) * (t // pt), VIT_LAYERS)
        self.embed = nn.Conv2d(c, D_MODEL, kernel_size=VIT_PATCH, stride=VIT_PATCH)

    def forward(self, x):
        return self.classify(self.embed(x).flatten(2).transpose(1, 2))


MODEL_CLASSES = {"ResNet18": ResNet18, "Transformer": Transformer, "ViT": ViT}


# ============================================================
# TRAIN / EVAL (cell 14 recipe)
# ============================================================

@torch.no_grad()
def evaluate(model, loader, transform):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        x = transform_torch(x.to(DEVICE, non_blocking=True), transform)
        with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            P.append(model(x).argmax(1).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


def metrics(y, p, nc):
    pc = f1_score(y, p, average=None, labels=list(range(nc)), zero_division=0)
    return {"acc": accuracy_score(y, p), "bal_acc": balanced_accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, p, average="weighted", zero_division=0)}, pc


def train_dl(model, tr_loader, va_loader, tr_labels, nc, transform, lr, ckpt):
    w = compute_class_weight("balanced", classes=np.arange(nc), y=tr_labels)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE),
                               label_smoothing=LABEL_SMOOTHING)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=EPOCHS, steps_per_epoch=len(tr_loader),
                                          pct_start=0.10, anneal_strategy="cos",
                                          div_factor=10.0, final_div_factor=100.0)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best, best_ep, wait = -1.0, 0, 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        for x, y in tqdm(tr_loader, desc=f"Epoch {ep:02d}", leave=False):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            x = transform_torch(x, transform)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt); scaler.update(); sched.step()
        y, p = evaluate(model, va_loader, transform)
        f1 = f1_score(y, p, average="macro", zero_division=0)
        print(f"  Epoch {ep:02d} | loss {loss.item():.3f} | val F1 {f1*100:.2f}")
        if f1 > best + MIN_DELTA:
            best, best_ep, wait = f1, ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stop at {ep}; best epoch {best_ep}")
                break
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return best_ep


def ms(s):
    return s.mean().round(2).astype(str) + " ± " + s.std().fillna(0).round(2).astype(str)


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(os.path.join(OUT_DIR, "preds"), exist_ok=True)
    pool = find_pool_dir()
    with open(os.path.join(pool, "pool_info.json")) as f:
        info = json.load(f)
    data = MD.open_pool(pool)
    labels = np.load(os.path.join(pool, "labels.npy"))
    valid = np.load(os.path.join(pool, "valid.npy"))
    inv = {v: k for k, v in info["label_mapping"].items()}
    nc = len(inv)
    _, C, K, T = info["shape"]
    sp = {k: np.array(v, dtype=np.int64) for k, v in info["splits"].items()}
    sp = {k: v[valid[v]] for k, v in sp.items()}
    tests = [s for s in TEST_SPLITS if s in sp]
    print(f"pool {pool} | shape {info['shape']} | classes {nc} | device {DEVICE}")

    va_loader = make_loader(data, labels, sp[VAL_SPLIT], EVAL_BATCH_SIZE, False)
    te_loaders = {s: make_loader(data, labels, sp[s], EVAL_BATCH_SIZE, False) for s in tests}

    res_path = os.path.join(OUT_DIR, "results.csv")
    done = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    done_keys = set(zip(done["arch"], done["transform"], done["seed"])) if len(done) else set()

    archs = [a for a in ARCHS if not RUN_ONLY_ARCHS or a in RUN_ONLY_ARCHS]
    for seed in SEEDS:
        for arch in archs:
            for tf in TRANSFORMS:
                if (arch, tf, seed) in done_keys:
                    print(f"[skip] {arch} {tf} seed {seed}")
                    continue
                print("\n" + "=" * 90 + f"\n{arch} | {tf} | seed {seed} | lr {MAX_LR[arch]}\n" + "=" * 90)
                set_seed(seed)
                t0 = time.perf_counter()
                model = MODEL_CLASSES[arch](nc, C, K, T).to(DEVICE)
                n_params = sum(p.numel() for p in model.parameters())
                print("  params:", n_params)
                best_ep = train_dl(model, make_loader(data, labels, sp[TRAIN_SPLIT], BATCH_SIZE, True, seed),
                                   va_loader, labels[sp[TRAIN_SPLIT]], nc, tf, MAX_LR[arch],
                                   os.path.join(OUT_DIR, f"{arch}_{tf}_s{seed}.pth"))
                rows, preds = [], {}
                for s in tests:
                    y, p = evaluate(model, te_loaders[s], tf)
                    preds[f"{s}_y"], preds[f"{s}_p"] = y.astype(np.int8), p.astype(np.int8)
                    m, pc = metrics(y, p, nc)
                    rows.append({"arch": arch, "transform": tf, "seed": seed, "split": s, "params": n_params,
                                 "best_epoch": best_ep, "lr": MAX_LR[arch], **m,
                                 **{f"f1_{inv[i]}": pc[i] for i in range(nc)}})
                    print(f"  {s:<22s} macro-F1 {m['macro_f1']*100:6.2f} | weighted-F1 {m['weighted_f1']*100:6.2f}"
                          f" | acc {m['acc']*100:6.2f}")
                np.savez_compressed(os.path.join(OUT_DIR, "preds", f"{arch}_{tf}_s{seed}.npz"), **preds)
                print(f"  time {(time.perf_counter() - t0)/60:.1f} min")
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(res_path, index=False)
                del model
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

    if not len(done):
        return
    pd.set_option("display.width", 250, "display.max_columns", 30)
    deltas = []
    for metric in ["macro_f1", "weighted_f1"]:
        ps = done.pivot_table(index=["arch", "transform", "seed"], columns="split", values=metric) * 100
        ps["OOD3"] = ps[[s for s in OOD3 if s in ps]].mean(axis=1)
        ps["OOD4"] = ps[[s for s in tests if s != ID_TEST_SPLIT]].mean(axis=1)
        ps["gap_ID_OOD4"] = ps[ID_TEST_SPLIT] - ps["OOD4"]
        g = ps.groupby(level=["arch", "transform"])
        tab = ms(g)
        tab["seeds"] = g.size()
        if metric == "macro_f1":
            tab.to_csv(os.path.join(OUT_DIR, "summary_macro.csv"))
        else:
            tab.to_csv(os.path.join(OUT_DIR, "summary_weighted.csv"))
        print(f"\n{metric.upper()} (%) mean ± std over seeds\n" + tab.to_string())
        mean = g.mean()
        for arch in mean.index.get_level_values("arch").unique():
            if (arch, "sc_z") in mean.index and (arch, "global_z") in mean.index:
                a, b = mean.loc[(arch, "sc_z")], mean.loc[(arch, "global_z")]
                deltas.append({"arch": arch, "metric": metric, "OOD3 global_z": round(b["OOD3"], 2),
                               "OOD3 sc_z": round(a["OOD3"], 2), "Δ OOD3": round(a["OOD3"] - b["OOD3"], 2),
                               "Δ OOD4": round(a["OOD4"] - b["OOD4"], 2),
                               "Δ ID": round(a[ID_TEST_SPLIT] - b[ID_TEST_SPLIT], 2),
                               "Δ cross-env": round(a["test_cross_env"] - b["test_cross_env"], 2) if "test_cross_env" in a else float("nan")})
    if deltas:
        d = pd.DataFrame(deltas)
        d.to_csv(os.path.join(OUT_DIR, "summary_delta.csv"), index=False)
        print("\nEffect of sc_z (sc_z minus global_z)\n" + d.to_string(index=False))
    print("\nReference (ours, macro-F1): CNN_w8_robust OOD3 56.52 | cross-env 49.11; "
          "CSI-Bench ViT F1 OOD3 55.66 | cross-env 51.86")
    print("Saved to", OUT_DIR)


if __name__ == "__main__":
    main()
