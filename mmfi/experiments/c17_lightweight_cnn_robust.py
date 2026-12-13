"""
Lightweight Motion-Centric CNN + Noise-Robust Training      (Journal, Step 7)
=============================================================================

Motivation (previous runs)
--------------------------
  - OnlyCNN (680K) + motion-centric input reached 53.7 OOD macro-F1,
    clearly above R1 (78K BiLSTM, 45.9). Can a CNN under 100K keep that?
  - Motion-centric input (per-subcarrier z-score) is invariant to static
    shifts but amplifies noise on low-motion subcarriers
    (SNR 10 dB: baseline -1.4, R1 -32 F1 on ID).

What this script does
---------------------
  1. CNN width sweep on motion-centric input: base width 8 / 16 / 32
     (~43K / ~170K / ~680K parameters).
  2. Noise-robust variant of each model:
       - noise-floor normalisation: (x - mean_t) / (std_t + EPS_ROBUST)
         with a larger floor, so near-static subcarriers are not blown up
       - robust augmentation during training: Gaussian noise (5-30 dB SNR),
         random subcarrier dropout (<=20 %), short bursts
  3. R1 (78K BiLSTM) with the same robust recipe.
  All configs use time-scale augmentation, 60 epochs / patience 10,
  model selection on val_id, 3 seeds (resumable).

Every trained model is evaluated on
  - clean: test_id + the 4 official OOD splits
  - robustness on test_id (3000 samples, identical corruptions for all
    models): SNR 10 dB, subcarrier dropout 20 %, 3 bursts, static shift 0.5

Reference numbers from earlier runs (R1, not robust):
  ID 79.6 | OOD 45.9 | SNR10 47.1 | SC-drop20 34.5 | burst3 31.5 | static0.5 79.1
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
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight


import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import mmfi_data as MD   # MM-Fi port: virtual pool over the rfpose cache, setting from MMFI_SETTING

# ============================================================
# CONFIG
# ============================================================

POOL_DIR = MD.pool_dir()               # MM-Fi index of the current setting
OUT_DIR = MD.out_dir("lightweight_cnn_robust")

TRAIN_SPLIT, VAL_SPLIT, ID_TEST_SPLIT = "train_id", "val_id", "test_id"
TEST_SPLITS = MD.TEST_SPLITS

# name, model ("cnn" | "r1"), cnn base width, robust (bool)
CONFIGS = [
    ("CNN_w8",         "cnn", 8,  False),
    ("CNN_w8_robust",  "cnn", 8,  True),
    ("CNN_w16",        "cnn", 16, False),
    ("CNN_w16_robust", "cnn", 16, True),
    ("CNN_w32",        "cnn", 32, False),
    ("CNN_w32_robust", "cnn", 32, True),
    ("R1_robust",      "r1",  None, True),
]
SEEDS = [42, 43, 44]
RUN_ONLY = None

EPS_DEFAULT = 1e-2          # per-subcarrier std floor used so far
EPS_ROBUST = 0.1            # larger noise floor for robust variants

# ---- robust augmentation (training only)
AUG_NOISE_PROB, AUG_SNR_DB = 0.5, (5.0, 30.0)
AUG_DROP_PROB, AUG_DROP_MAX = 0.3, 0.2
AUG_BURST_PROB = 0.2
AUG_TIME_SCALE, AUG_TIME_PROB = (0.8, 1.2), 0.5

# ---- robustness evaluation (test_id subsample)
ROB_SAMPLES = 3000
ROB_CONDITIONS = [("snr10", "gaussian_snr_db", 10), ("scdrop20", "subcarrier_dropout", 0.2),
                  ("burst3", "burst_interference", 3), ("static0.5", "static_shift", 0.5)]

# ---- training
BATCH_SIZE, EVAL_BATCH_SIZE = 64, 256
EPOCHS, PATIENCE, MIN_DELTA = 60, 10, 1e-4
MAX_LR, WEIGHT_DECAY, MAX_GRAD_NORM, LABEL_SMOOTHING, DROPOUT = 2e-3, 5e-5, 1.0, 0.03, 0.20
NUM_WORKERS = 0                      # MM-Fi port (Windows, in-process mmap reads)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# DATA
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
                      pin_memory=DEVICE.type == "cuda")


# ============================================================
# TRANSFORM / CORRUPTION / AUGMENTATION
# ============================================================

def sc_z(x, eps):
    return (x - x.mean(dim=3, keepdim=True)) / (x.std(dim=3, keepdim=True) + eps)


def zscore(x):
    return (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (x.std(dim=(1, 2, 3), keepdim=True) + 1e-6)


def smooth_curve(b, k, std, g=None, anchors=6):
    a = torch.randn(b, 1, anchors, generator=g, device=DEVICE) * std
    return F.interpolate(a, size=k, mode="linear", align_corners=True).view(b, 1, k, 1)


def corrupt(x, name, sev, g=None):
    """Same corruption definitions as noise_robustness.py."""
    b, c, k, t = x.shape
    if name == "gaussian_snr_db":
        power = x.pow(2).mean(dim=(1, 2, 3), keepdim=True)
        snr = sev if torch.is_tensor(sev) else torch.tensor(float(sev), device=DEVICE)
        noise_std = torch.sqrt(power / (10 ** (snr / 10)))
        return zscore(x + torch.randn(x.shape, generator=g, device=DEVICE) * noise_std)
    if name == "subcarrier_dropout":
        keep = (torch.rand(b, 1, k, 1, generator=g, device=DEVICE) >= sev).float()
        return zscore(x * keep)
    if name == "burst_interference":
        out, std = x.clone(), x.std(dim=(1, 2, 3))
        ar = torch.arange(t, device=DEVICE).view(1, t)
        for _ in range(int(sev)):
            L = int(torch.randint(10, 41, (1,), generator=g, device=DEVICE))
            s0 = torch.randint(0, t - L + 1, (b,), generator=g, device=DEVICE)
            tmask = ((ar >= s0.view(b, 1)) & (ar < (s0 + L).view(b, 1))).float().view(b, 1, 1, t)
            kmask = (torch.rand(b, 1, k, 1, generator=g, device=DEVICE) < 0.3).float()
            amp = 5.0 * std.view(b, 1, 1, 1) * torch.randn(b, 1, k, 1, generator=g, device=DEVICE).abs()
            out = out + tmask * kmask * amp
        return zscore(out)
    if name == "static_shift":
        return zscore(x * (1.0 + smooth_curve(b, k, sev * 0.5, g)) + smooth_curve(b, k, sev, g))
    raise ValueError(name)


def time_scale(x):
    b, c, k, t = x.shape
    if random.random() < AUG_TIME_PROB:
        nt = max(8, int(round(t * random.uniform(*AUG_TIME_SCALE))))
        y = F.interpolate(x.reshape(b, c * k, t), size=nt, mode="linear", align_corners=False)
        y = y[..., :t] if nt >= t else F.pad(y, (0, t - nt))
        x = y.reshape(b, c, k, t)
    return x


def robust_augment(x):
    b = x.shape[0]
    if random.random() < AUG_NOISE_PROB:
        snr = torch.empty(b, 1, 1, 1, device=DEVICE).uniform_(*AUG_SNR_DB)
        x = corrupt(x, "gaussian_snr_db", snr)
    if random.random() < AUG_DROP_PROB:
        x = corrupt(x, "subcarrier_dropout", random.uniform(0.02, AUG_DROP_MAX))
    if random.random() < AUG_BURST_PROB:
        x = corrupt(x, "burst_interference", 1)
    return x


# ============================================================
# MODELS
# ============================================================

class SmallCNN(nn.Module):
    """OnlyCNN with configurable width (w=32 reproduces the 680K baseline)."""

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
    """Motion gate + BiLSTM + SE (78K), input already sc_z-normalised."""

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


def build(cfg, nc, c, k):
    _, kind, w, _ = cfg
    return SmallCNN(nc, c, w) if kind == "cnn" else R1Net(nc, c, k)


# ============================================================
# TRAIN / EVAL
# ============================================================

@torch.no_grad()
def predict(model, X_or_loader, eps, corruption=None, rob_seed=0):
    model.eval()
    P, Y = [], []
    if isinstance(X_or_loader, tuple):
        X, Yt = X_or_loader
        batches = [(X[s:s + EVAL_BATCH_SIZE], Yt[s:s + EVAL_BATCH_SIZE]) for s in range(0, len(X), EVAL_BATCH_SIZE)]
    else:
        batches = X_or_loader
    for bi, (x, y) in enumerate(batches):
        x = x.to(DEVICE, non_blocking=True)
        if corruption is not None:
            g = torch.Generator(device=DEVICE); g.manual_seed(rob_seed * 10000 + bi)
            x = corrupt(x, corruption[0], corruption[1], g)
        with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            P.append(model(sc_z(x, eps)).argmax(1).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


def train(model, tr_loader, va_loader, tr_labels, nc, robust, eps, ckpt):
    w = compute_class_weight("balanced", classes=np.arange(nc), y=tr_labels)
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
        for x, y in tqdm(tr_loader, desc=f"Epoch {ep:02d}", leave=False):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            x = time_scale(x)
            if robust:
                x = robust_augment(x)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = crit(model(sc_z(x, eps)), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt); scaler.update(); sched.step()
        yv, pv = predict(model, va_loader, eps)
        f1 = f1_score(yv, pv, average="macro", zero_division=0)
        print(f"  Epoch {ep:02d} | val F1 {f1*100:.2f}")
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
    nc = len(info["label_mapping"])
    _, C, K, T = info["shape"]
    sp = {k: np.array(v, dtype=np.int64) for k, v in info["splits"].items()}
    sp = {k: v[valid[v]] for k, v in sp.items()}
    tests = [s for s in TEST_SPLITS if s in sp]

    # fixed robustness subsample of test_id, loaded once
    rng = np.random.default_rng(0)
    rid = np.sort(rng.choice(sp[ID_TEST_SPLIT], size=min(ROB_SAMPLES, len(sp[ID_TEST_SPLIT])), replace=False))
    Xr, Yr = [], []
    for x, y in make_loader(data, labels, rid, 512, False):
        Xr.append(x); Yr.append(y)
    rob_set = (torch.cat(Xr), torch.cat(Yr))

    va_loader = make_loader(data, labels, sp[VAL_SPLIT], EVAL_BATCH_SIZE, False)
    te_loaders = {s: make_loader(data, labels, sp[s], EVAL_BATCH_SIZE, False) for s in tests}

    res_path = os.path.join(OUT_DIR, "results.csv")
    done = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    done_keys = set(zip(done["config"], done["seed"])) if len(done) else set()

    for seed in SEEDS:
        for cfg in CONFIGS:
            name, kind, w, robust = cfg
            if (RUN_ONLY and name not in RUN_ONLY) or (name, seed) in done_keys:
                continue
            eps = EPS_ROBUST if robust else EPS_DEFAULT
            print("\n" + "=" * 90 + f"\n{name} | seed {seed} | robust={robust} eps={eps}\n" + "=" * 90)
            set_seed(seed)
            model = build(cfg, nc, C, K).to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())
            print("  params:", n_params)
            t0 = time.perf_counter()
            train(model, make_loader(data, labels, sp[TRAIN_SPLIT], BATCH_SIZE, True, seed), va_loader,
                  labels[sp[TRAIN_SPLIT]], nc, robust, eps, os.path.join(OUT_DIR, f"{name}_s{seed}.pth"))
            row = {"config": name, "seed": seed, "params": n_params, "robust": robust}
            for s, ld in te_loaders.items():
                y, p = predict(model, ld, eps)
                row[s] = f1_score(y, p, average="macro", zero_division=0) * 100
            for ri, (tag, cname, sev) in enumerate(ROB_CONDITIONS):
                y, p = predict(model, rob_set, eps, corruption=(cname, sev), rob_seed=ri + 1)
                row[f"rob_{tag}"] = f1_score(y, p, average="macro", zero_division=0) * 100
            print("  " + " | ".join(f"{k} {v:.2f}" for k, v in row.items() if isinstance(v, float)))
            print(f"  time {(time.perf_counter() - t0)/60:.1f} min")
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(res_path, index=False)
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    if not len(done):
        return
    ood = [s for s in tests if s != ID_TEST_SPLIT]
    done["OOD_mean"] = done[ood].mean(axis=1)
    cols = [ID_TEST_SPLIT] + ood + ["OOD_mean"] + [f"rob_{t}" for t, _, _ in ROB_CONDITIONS]
    g = done.groupby("config")
    tab = g[cols].mean().round(2).astype(str) + " ± " + g[cols].std().fillna(0).round(2).astype(str)
    tab.insert(0, "params", g["params"].first())
    tab["n_seeds"] = g.size()
    tab = tab.loc[g["OOD_mean"].mean().sort_values(ascending=False).index]
    print("\n" + "=" * 110 + "\nMACRO-F1 (%) mean ± std over seeds  (rob_* = test_id under corruption)\n" + "=" * 110)
    print(tab.to_string())
    tab.to_csv(os.path.join(OUT_DIR, "summary.csv"))
    print("\nReference R1 (not robust): ID 79.6 | OOD 45.9 | snr10 47.1 | scdrop20 34.5 | burst3 31.5 | static0.5 79.1")
    print("Saved to", OUT_DIR)


if __name__ == "__main__":
    main()