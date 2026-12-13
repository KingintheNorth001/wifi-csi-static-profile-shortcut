"""
Input-Representation Ablation: does removing the static channel response
fix cross-domain collapse?            (Journal pipeline, Step 3)
=========================================================================

Hypothesis (from the feasibility run)
-------------------------------------
Per-sample global z-score keeps each subcarrier's STATIC amplitude level,
which mostly encodes the room/device frequency response (a domain
fingerprint). The original gate reads exactly that (per-subcarrier mean),
so the model can shortcut on "which room/device" -> OOD macro-F1 ~25%.

What this script compares (same model, same training, only input changes)
--------------------------------------------------------------------------
  transform   : how the cached [C,K,T] tensor is re-expressed
      global_z   = current input (baseline)
      sc_center  = subtract each subcarrier's temporal mean (removes static
                   response, keeps relative motion energy across subcarriers)
      sc_z       = per-subcarrier temporal z-score
      diff       = first temporal difference (motion only)
  gate        : mean  = original gate (input: per-subcarrier mean)
                motion= new gate (input: per-subcarrier log temporal std and
                        log std of temporal difference, centered per sample)
  augment     : random smooth per-subcarrier gain/offset (simulated
                frequency response of a new room/device) + time scaling

No re-preprocessing needed: transforms are applied on the GPU per batch.
Reported: ID + 4 official OOD splits, macro-F1 / balanced acc / acc,
and OOD-mean macro-F1. Results are saved after every config, and finished
configs are skipped on re-run (safe against Kaggle timeouts).

Run AFTER build_csibench_domain_pool.py (needs the pool folder).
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
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight


import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import mmfi_data as MD   # MM-Fi port: virtual pool over the rfpose cache, setting from MMFI_SETTING

# ============================================================
# CONFIG
# ============================================================

SEED = 42
POOL_DIR = MD.pool_dir()               # MM-Fi index of the current setting
OUT_DIR = MD.out_dir("input_ablation_round2")

TRAIN_SPLIT, VAL_SPLIT = "train_id", "val_id"
TEST_SPLITS = MD.TEST_SPLITS
ID_TEST_SPLIT = "test_id"

# name, transform, gate, augment ("none" | "freq_time" | "time"), lstm_hidden
# Round 2: longer training, 3 seeds, sc_z variants.
# (sc_z removes per-subcarrier gain/offset, so only time-scale aug matters for it.)
CONFIGS = [
    ("A_globalz_meangate",          "global_z", "mean",   "none", 64),   # baseline
    ("C_scz_motiongate",            "sc_z",     "motion", "none", 64),
    ("C_scz_motiongate_timeaug",    "sc_z",     "motion", "time", 64),
    ("C_scz_motiongate_h96",        "sc_z",     "motion", "none", 96),   # capacity check
]
SEEDS = [42, 43, 44]
RUN_ONLY = None                     # e.g. ["C_scz_motiongate"]

# ---- model (paper architecture)
LSTM_INPUT_PROJ_DIM, LSTM_HIDDEN_DIM, HEAD_HIDDEN_DIM = 32, 64, 64
GATE_HIDDEN = 8
USE_SE_BLOCK = True
DROPOUT = 0.20

# ---- training (screening budget; identical for every config)
BATCH_SIZE, EVAL_BATCH_SIZE = 64, 256
EPOCHS = 100
PATIENCE = 10
MIN_DELTA = 1e-4
MAX_LR, WEIGHT_DECAY = 2e-3, 5e-5
MAX_GRAD_NORM = 1.0
LABEL_SMOOTHING = 0.03
NUM_WORKERS = 0                      # MM-Fi port (Windows, in-process mmap reads)

# ---- augmentation strength
AUG_ANCHORS = 6           # smoothness of the random frequency response
AUG_GAIN_STD = 0.3
AUG_OFFSET_STD = 0.5
AUG_TIME_SCALE = (0.8, 1.2)
AUG_TIME_PROB = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# UTILS / DATA
# ============================================================

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_pool_dir():
    if POOL_DIR:
        return POOL_DIR
    for base in ("/kaggle/working", "/kaggle/input"):
        hits = glob.glob(os.path.join(base, "**", "pool_info.json"), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError("pool_info.json not found. Attach the saved pool dataset.")


class PoolDataset(Dataset):
    def __init__(self, data, labels, indices):
        self.data, self.labels, self.indices = data, labels, np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        return torch.from_numpy(np.array(self.data[j], dtype=np.float32)), torch.tensor(int(self.labels[j]))


def make_loader(data, labels, idx, bs, shuffle):
    g = torch.Generator(); g.manual_seed(SEED)
    return DataLoader(PoolDataset(data, labels, idx), batch_size=bs, shuffle=shuffle,
                      generator=g if shuffle else None, num_workers=NUM_WORKERS,
                      pin_memory=DEVICE.type == "cuda", drop_last=False)


# ============================================================
# INPUT TRANSFORMS + AUGMENTATION  (GPU, per batch)
# ============================================================

def input_transform(x, mode):
    if mode == "global_z":
        return x
    if mode == "sc_center":
        x = x - x.mean(dim=3, keepdim=True)
        return x / (x.flatten(1).std(dim=1).view(-1, 1, 1, 1) + 1e-6)
    if mode == "sc_z":
        # +1e-2 floor avoids blowing up near-constant (or zero-padded) subcarriers
        return (x - x.mean(dim=3, keepdim=True)) / (x.std(dim=3, keepdim=True) + 1e-2)
    if mode == "diff":
        d = F.pad(x[..., 1:] - x[..., :-1], (1, 0))
        return d / (d.flatten(1).std(dim=1).view(-1, 1, 1, 1) + 1e-6)
    raise ValueError(mode)


def smooth_random_curve(b, k, std, device):
    anchors = torch.randn(b, 1, AUG_ANCHORS, device=device) * std
    return F.interpolate(anchors, size=k, mode="linear", align_corners=True)   # [B,1,K]


def augment(x, mode="freq_time"):
    b, c, k, t = x.shape
    if mode == "time":
        return time_scale(x)
    gain = 1.0 + smooth_random_curve(b, k, AUG_GAIN_STD, x.device)
    offset = smooth_random_curve(b, k, AUG_OFFSET_STD, x.device)
    x = x * gain.view(b, 1, k, 1) + offset.view(b, 1, k, 1)
    return time_scale(x)


def time_scale(x):
    b, c, k, t = x.shape
    if random.random() < AUG_TIME_PROB:
        f = random.uniform(*AUG_TIME_SCALE)
        new_t = max(8, int(round(t * f)))
        y = F.interpolate(x.reshape(b, c * k, t), size=new_t, mode="linear", align_corners=False)
        y = y[..., :t] if new_t >= t else F.pad(y, (0, t - new_t))
        x = y.reshape(b, c, k, t)
    return x


# ============================================================
# MODEL
# ============================================================

class Gate(nn.Module):
    """mode='mean': original paper gate.  mode='motion': motion-statistics gate."""

    def __init__(self, k, mode, hidden=GATE_HIDDEN):
        super().__init__()
        self.mode = mode
        self.fc1 = nn.Linear(k * (2 if mode == "motion" else 1), hidden)
        self.fc2 = nn.Linear(hidden, k)

    def forward(self, x):
        b, c, k, t = x.shape
        xf = x.float()
        if self.mode == "mean":
            s = xf.mean(dim=(1, 3))
        else:
            sd = xf.std(dim=3).mean(1)
            dd = (xf[..., 1:] - xf[..., :-1]).std(dim=3).mean(1)
            s = torch.cat([torch.log(sd + 1e-4), torch.log(dd + 1e-4)], dim=1)
            s = s - s.mean(dim=1, keepdim=True)        # per-sample scale invariance
        g = torch.sigmoid(self.fc2(F.gelu(self.fc1(s))))
        return x * g.to(x.dtype).view(b, 1, k, 1)


class SEBlock1D(nn.Module):
    def __init__(self, features, reduction=4):
        super().__init__()
        hidden = max(4, features // reduction)
        self.fc1, self.fc2 = nn.Linear(features, hidden), nn.Linear(hidden, features)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.gelu(self.fc1(x.mean(1))))).unsqueeze(1)


class GatedLSTM(nn.Module):
    def __init__(self, num_classes, c, k, gate_mode, hidden=LSTM_HIDDEN_DIM):
        super().__init__()
        self.gate = Gate(k, gate_mode) if gate_mode != "none" else None
        self.input_proj = nn.Sequential(nn.Linear(c * k, LSTM_INPUT_PROJ_DIM), nn.GELU(), nn.Dropout(DROPOUT))
        self.lstm = nn.LSTM(LSTM_INPUT_PROJ_DIM, hidden, batch_first=True, bidirectional=True)
        d = 2 * hidden
        self.se = SEBlock1D(d) if USE_SE_BLOCK else None
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Sequential(nn.Linear(2 * d, HEAD_HIDDEN_DIM), nn.GELU(),
                                        nn.Dropout(DROPOUT), nn.Linear(HEAD_HIDDEN_DIM, num_classes))

    def forward(self, x):
        b, c, k, t = x.shape
        if self.gate is not None:
            x = self.gate(x)
        h, _ = self.lstm(self.input_proj(x.permute(0, 3, 1, 2).reshape(b, t, c * k)))
        if self.se is not None:
            h = self.se(h)
        return self.classifier(self.dropout(torch.cat([h.mean(1), h.max(1).values], 1)))


# ============================================================
# TRAIN / EVAL
# ============================================================

@torch.no_grad()
def evaluate(model, loader, transform):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        x = input_transform(x.to(DEVICE, non_blocking=True), transform)
        with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            P.append(model(x).argmax(1).cpu().numpy())
        Y.append(y.numpy())
    y, p = np.concatenate(Y), np.concatenate(P)
    return {"acc": accuracy_score(y, p), "bal_acc": balanced_accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, p, average="weighted", zero_division=0)}


def train(model, tr_loader, va_loader, tr_labels, num_classes, transform, aug, ckpt):
    w = compute_class_weight("balanced", classes=np.arange(num_classes), y=tr_labels)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE),
                               label_smoothing=LABEL_SMOOTHING)
    opt = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=MAX_LR, epochs=EPOCHS, steps_per_epoch=len(tr_loader),
                                          pct_start=0.10, anneal_strategy="cos",
                                          div_factor=10.0, final_div_factor=100.0)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best, best_ep, wait = -1.0, 0, 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in tqdm(tr_loader, desc=f"Epoch {ep:02d}", leave=False):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            if aug and aug != "none":
                x = augment(x, aug)
            x = input_transform(x, transform)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        m = evaluate(model, va_loader, transform)
        print(f"  Epoch {ep:02d} | loss {tot/n:.4f} | val acc {m['acc']*100:.2f} | val F1 {m['macro_f1']*100:.2f}")
        if m["macro_f1"] > best + MIN_DELTA:
            best, best_ep, wait = m["macro_f1"], ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stop at {ep}; best epoch {best_ep}")
                break
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return best_ep


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pool = find_pool_dir()
    with open(os.path.join(pool, "pool_info.json")) as f:
        info = json.load(f)
    data = MD.open_pool(pool)
    labels = np.load(os.path.join(pool, "labels.npy"))
    valid = np.load(os.path.join(pool, "valid.npy"))
    num_classes = len(info["label_mapping"])
    _, C, K, T = info["shape"]

    sp = {k: np.array(v, dtype=np.int64) for k, v in info["splits"].items()}
    sp = {k: v[valid[v]] for k, v in sp.items()}
    tests = [s for s in TEST_SPLITS if s in sp]
    print("Pool:", pool, "| Device:", DEVICE, "| tests:", {s: len(sp[s]) for s in tests})

    res_path = os.path.join(OUT_DIR, "ablation_results.csv")
    done = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    done_keys = set(zip(done["config"], done["seed"])) if len(done) and "seed" in done else set()

    tr_loader = make_loader(data, labels, sp[TRAIN_SPLIT], BATCH_SIZE, True)
    va_loader = make_loader(data, labels, sp[VAL_SPLIT], EVAL_BATCH_SIZE, False)
    te_loaders = {s: make_loader(data, labels, sp[s], EVAL_BATCH_SIZE, False) for s in tests}

    for name, transform, gate, aug, hidden in CONFIGS:
      for seed in SEEDS:
        if RUN_ONLY and name not in RUN_ONLY:
            continue
        if (name, seed) in done_keys:
            print(f"[skip] {name} seed {seed} already in results")
            continue
        print("\n" + "=" * 90 + f"\n{name} | seed {seed}: transform={transform}, gate={gate}, "
              f"augment={aug}, hidden={hidden}\n" + "=" * 90)
        set_seed(seed)
        tr_loader.generator.manual_seed(seed)
        model = GatedLSTM(num_classes, C, K, gate, hidden).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        t0 = time.perf_counter()
        best_ep = train(model, tr_loader, va_loader, labels[sp[TRAIN_SPLIT]], num_classes,
                        transform, aug, os.path.join(OUT_DIR, f"{name}_s{seed}.pth"))
        rows = []
        for s, ld in te_loaders.items():
            m = evaluate(model, ld, transform)
            rows.append({"config": name, "seed": seed, "transform": transform, "gate": gate, "augment": aug,
                         "params": n_params, "best_epoch": best_ep, "split": s, **m})
            print(f"  {s:<22s} acc {m['acc']*100:6.2f} | bal acc {m['bal_acc']*100:6.2f} | F1 {m['macro_f1']*100:6.2f}")
        print(f"  time {(time.perf_counter() - t0)/60:.1f} min | params {n_params}")
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(res_path, index=False)          # save after every config
        del model
        torch.cuda.empty_cache() if DEVICE.type == "cuda" else None

    # ---- summary
    if len(done):
        per_seed = done.pivot_table(index=["config", "seed"], columns="split", values="macro_f1") * 100
        ood = [c for c in per_seed.columns if c != ID_TEST_SPLIT]
        per_seed["OOD_mean"] = per_seed[ood].mean(axis=1)
        g = per_seed.groupby(level="config")
        mean, std = g.mean(), g.std().fillna(0)
        table = mean.round(2).astype(str) + " ± " + std.round(2).astype(str)
        table["n_seeds"] = g.size()
        table = table.loc[mean.sort_values("OOD_mean", ascending=False).index]
        print("\n" + "=" * 90 + "\nMACRO-F1 (%) mean ± std over seeds (sorted by OOD mean)\n" + "=" * 90)
        print(table.to_string())
        table.to_csv(os.path.join(OUT_DIR, "summary_macro_f1.csv"))
    print("\nSaved to", OUT_DIR)


if __name__ == "__main__":
    main()