"""
k06: WHICH part of sc_z matters, and do simpler / known alternatives do the same?   (Kaggle, GPU, resumable)
===============================================================================================================

Reviewer question: "sc_z is just per-subcarrier normalisation, which is known. What exactly does the work?"
Same backbone and recipe as c17 CNN_w8 (42.9K params; 60 epochs, patience 10, OneCycle 2e-3, balanced CE +
label smoothing 0.03, time-scale augmentation, model selection on val_id macro-F1). ONLY the input changes:

  name            input to the CNN                                          what it tests
  global_z        pool as stored (per-sample z-score = official CSI-Bench)  baseline (shortcut present)
  sc_z            (x - mean_t) / (std_t + 1e-2) per subcarrier              ours (= CNN_w8 in c17)
  center_only     x - mean_t per subcarrier, no scaling                     is removing the static profile enough?
  scale_only      x / (std_t + 1e-2) per subcarrier, NOT centred            is the per-subcarrier scaling enough?
  sc_minmax       per-subcarrier min-max over time                          another per-subcarrier normaliser
  sample_minmax   per-sample min-max                                        common global normaliser (keeps profile)
  first_diff      x[t] - x[t-1], then per-sample z                          temporal derivative (removes static part)
  highpass        x - moving average (51 packets), then per-sample z       DC / drift removal
  static_only     mean_t broadcast over time, then per-sample z             CONTROL: static profile alone, no motion
  global_z_staticaug  global_z + random static-profile shift/scale augmentation (p=0.5, severity U(0, 1))
                                                                            can AUGMENTATION replace the input change?

Metrics: macro-F1, weighted-F1 (paper metric) and accuracy on test_id and the 4 OOD splits; OOD3 = mean of
cross-device / cross-env / cross-user. Per-sample predictions saved (bootstrap later).

Attach the same pool as before (the output that contains pool_info.json, pool.dat, labels.npy, valid.npy).
Cost: about 10-20 min per run. 10 inputs x 3 seeds = 30 runs, so use 2-3 sessions: start with SEEDS=[42]
(all 10 inputs, about 2-3 h), then SEEDS=[43, 44]. The script stops itself at TIME_BUDGET_H; to resume, attach
this notebook's previous output and run again (results.csv is copied back from RESUME_FROM).

Outputs (/kaggle/working/input_ablation_k06): results.csv, summary_weighted_f1.csv, summary_macro_f1.csv,
summary_acc.csv, preds/*.npz
"""

import os
import glob
import json
import time
import random
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# CONFIG
# ============================================================

POOL_DIR = None                            # auto: first pool_info.json under /kaggle/working or /kaggle/input
OUT_DIR = "/kaggle/working/input_ablation_k06"
RESUME_FROM = "/kaggle/input"              # searched for an earlier input_ablation_k06/results.csv

TRAIN_SPLIT, VAL_SPLIT, ID_TEST_SPLIT = "train_id", "val_id", "test_id"
TEST_SPLITS = ["test_id", "test_cross_device", "test_cross_env", "test_cross_user", "test_cross_user_env"]
OOD3 = ["test_cross_device", "test_cross_env", "test_cross_user"]

INPUTS = ["global_z", "sc_z", "center_only", "scale_only", "sc_minmax", "sample_minmax",
          "first_diff", "highpass", "static_only", "global_z_staticaug"]
SEEDS = [42]                               # then [43, 44]
RUN_ONLY = None                            # e.g. ["center_only", "scale_only"]

WIDTH, SCZ_EPS, HP_KERNEL = 8, 1e-2, 51
STATIC_AUG_PROB, STATIC_AUG_SEV = 0.5, (0.0, 1.0)
AUG_TIME_SCALE, AUG_TIME_PROB = (0.8, 1.2), 0.5

BATCH_SIZE, EVAL_BATCH_SIZE = 64, 512
EPOCHS, PATIENCE, MIN_DELTA = 60, 10, 1e-4
MAX_LR, WEIGHT_DECAY, MAX_GRAD_NORM, LABEL_SMOOTHING, DROPOUT = 2e-3, 5e-5, 1.0, 0.03, 0.20
TIME_BUDGET_H = 11.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_START = time.time()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ============================================================
# INPUT TRANSFORMS  (x: [B, 1, K, T] float32 on DEVICE, already per-sample z-scored = global_z)
# ============================================================

def zs(x):
    return (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (x.std(dim=(1, 2, 3), keepdim=True) + 1e-6)


def transform(x, name):
    if name in ("global_z", "global_z_staticaug"):
        return x
    if name == "sc_z":
        return (x - x.mean(3, keepdim=True)) / (x.std(3, keepdim=True) + SCZ_EPS)
    if name == "center_only":
        return x - x.mean(3, keepdim=True)
    if name == "scale_only":
        return x / (x.std(3, keepdim=True) + SCZ_EPS)
    if name == "sc_minmax":
        lo, hi = x.amin(3, keepdim=True), x.amax(3, keepdim=True)
        return (x - lo) / (hi - lo + 1e-6)
    if name == "sample_minmax":
        lo, hi = x.amin(dim=(1, 2, 3), keepdim=True), x.amax(dim=(1, 2, 3), keepdim=True)
        return (x - lo) / (hi - lo + 1e-6)
    if name == "first_diff":
        return zs(F.pad(x[..., 1:] - x[..., :-1], (1, 0)))
    if name == "highpass":
        b, c, k, t = x.shape
        y = x.reshape(b, c * k, t)
        ma = F.avg_pool1d(F.pad(y, (HP_KERNEL // 2, HP_KERNEL // 2), mode="replicate"), HP_KERNEL, stride=1)
        return zs((y - ma).reshape(b, c, k, t))
    if name == "static_only":
        return zs(x.mean(3, keepdim=True).expand_as(x).contiguous())
    raise ValueError(name)


def smooth_curve(b, k, std, anchors=6):
    a = torch.randn(b, 1, anchors, device=DEVICE) * std
    return F.interpolate(a, size=k, mode="linear", align_corners=True).view(b, 1, k, 1)


def static_aug(x):
    """Random smooth per-subcarrier gain + offset (the c16/c17 'static_shift' corruption), per sample."""
    b, c, k, t = x.shape
    sev = torch.empty(b, 1, 1, 1, device=DEVICE).uniform_(*STATIC_AUG_SEV)
    apply = (torch.rand(b, 1, 1, 1, device=DEVICE) < STATIC_AUG_PROB).float()
    y = zs(x * (1.0 + smooth_curve(b, k, 0.5) * sev) + smooth_curve(b, k, 1.0) * sev)
    return apply * y + (1 - apply) * x


def time_scale(x):
    b, c, k, t = x.shape
    if random.random() < AUG_TIME_PROB:
        nt = max(8, int(round(t * random.uniform(*AUG_TIME_SCALE))))
        y = F.interpolate(x.reshape(b, c * k, t), size=nt, mode="linear", align_corners=False)
        y = y[..., :t] if nt >= t else F.pad(y, (0, t - nt))
        x = y.reshape(b, c, k, t)
    return x


# ============================================================
# MODEL (c17 SmallCNN, width 8 = CNN_w8)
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


# ============================================================
# DATA (whole pool in RAM as float16: ~4.3 GB for CSI-Bench HAR)
# ============================================================

def find_pool_dir():
    if POOL_DIR:
        return POOL_DIR
    for base in ("/kaggle/working", "/kaggle/input"):
        hits = glob.glob(os.path.join(base, "**", "pool_info.json"), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError("pool_info.json not found: attach the pool output.")


def load_pool():
    pool = find_pool_dir()
    info = json.load(open(os.path.join(pool, "pool_info.json")))
    data = np.memmap(os.path.join(pool, "pool.dat"), dtype="float32", mode="r", shape=tuple(info["shape"]))
    labels = np.load(os.path.join(pool, "labels.npy"))
    valid = np.load(os.path.join(pool, "valid.npy"))
    sp = {k: np.array(v, dtype=np.int64) for k, v in info["splits"].items()}
    sp = {k: v[valid[v]] for k, v in sp.items()}
    need = np.unique(np.concatenate([sp[s] for s in [TRAIN_SPLIT, VAL_SPLIT] + TEST_SPLITS if s in sp]))
    t0 = time.time()
    print(f"pool {pool} | shape {info['shape']} | loading {len(need)} samples (float16) ...", flush=True)
    X = torch.empty((len(need),) + tuple(info["shape"][1:]), dtype=torch.float16)
    # read CONTIGUOUS blocks of the memmap (fast sequential disk reads), keep only the needed rows
    CH = 8192
    keep = np.zeros(len(labels), dtype=bool); keep[need] = True
    w = 0
    for s in range(0, len(labels), CH):
        m = keep[s:s + CH]
        if m.any():
            blk = np.asarray(data[s:s + CH], dtype=np.float32)[m]
            X[w:w + len(blk)] = torch.from_numpy(blk).half(); w += len(blk)
        if (s // CH) % 2 == 0:
            print(f"  read {min(s + CH, len(labels))}/{len(labels)} ({time.time() - t0:.0f}s)", flush=True)
    pos = np.full(len(labels), -1, dtype=np.int64); pos[need] = np.arange(len(need))
    Y = torch.from_numpy(labels[need].astype(np.int64))
    sp = {k: pos[v] for k, v in sp.items()}
    if DEVICE.type == "cuda":                       # ~3 GB fp16: keep everything on the GPU (no per-batch copies)
        free = torch.cuda.mem_get_info()[0]
        if X.numel() * 2 < 0.6 * free:
            X, Y = X.to(DEVICE), Y.to(DEVICE)
            print(f"  data on GPU ({X.numel() * 2 / 1e9:.1f} GB)")
    print(f"  loaded in {time.time() - t0:.0f}s", flush=True)
    return X, Y, sp, len(info["label_mapping"])


def batches(X, Y, idx, bs, shuffle, gen=None):
    idx = torch.as_tensor(idx)
    if shuffle:
        idx = idx[torch.randperm(len(idx), generator=gen)]
        n = (len(idx) // bs) * bs                   # drop_last
    else:
        n = len(idx)
    idx = idx.to(X.device)
    for s in range(0, n, bs):
        j = idx[s:s + bs]
        yield X[j].to(DEVICE, non_blocking=True).float(), Y[j].to(DEVICE, non_blocking=True)


# ============================================================
# TRAIN / EVAL
# ============================================================

@torch.no_grad()
def predict(model, X, Y, idx, name):
    model.eval()
    P, T = [], []
    for x, y in batches(X, Y, idx, EVAL_BATCH_SIZE, False):
        with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            P.append(model(transform(x, name)).argmax(1).cpu().numpy())
        T.append(y.cpu().numpy())
    return np.concatenate(T), np.concatenate(P)


def train(model, X, Y, sp, nc, name, seed, ckpt):
    tr = sp[TRAIN_SPLIT]
    w = compute_class_weight("balanced", classes=np.arange(nc), y=Y[tr].cpu().numpy())
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE), label_smoothing=LABEL_SMOOTHING)
    steps = len(tr) // BATCH_SIZE
    opt = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=MAX_LR, epochs=EPOCHS, steps_per_epoch=steps, pct_start=0.10,
                                          anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    gen = torch.Generator(); gen.manual_seed(seed)
    best, best_ep, wait = -1.0, 0, 0
    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time()
        for x, y in batches(X, Y, tr, BATCH_SIZE, True, gen):
            x = time_scale(x)
            if name == "global_z_staticaug":
                x = static_aug(x)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = crit(model(transform(x, name)), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt); scaler.update(); sched.step()
        yv, pv = predict(model, X, Y, sp[VAL_SPLIT], name)
        f1 = f1_score(yv, pv, average="macro", zero_division=0)
        print(f"  ep {ep:02d} | loss {loss.item():.3f} | val macro-F1 {f1 * 100:.2f} | {time.time() - t0:.0f}s")
        if f1 > best + MIN_DELTA:
            best, best_ep, wait = f1, ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  early stop at {ep}; best epoch {best_ep}")
                break
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return best_ep


def summarise(res):
    def ms(s):
        return s.mean().round(2).astype(str) + " ± " + s.std().fillna(0).round(2).astype(str)
    for metric in ["weighted_f1", "macro_f1", "acc"]:
        p = res.pivot_table(index=["input", "seed"], columns="split", values=metric)
        p["OOD3"] = p[OOD3].mean(axis=1)
        g = p.groupby(level="input")
        tab = ms(g)[[c for c in TEST_SPLITS + ["OOD3"] if c in p.columns]]
        tab["seeds"] = g.size()
        tab = tab.loc[g["OOD3"].mean().sort_values(ascending=False).index]
        tab.to_csv(os.path.join(OUT_DIR, f"summary_{metric}.csv"))
        print(f"\n{metric} (%), sorted by OOD3\n" + tab.to_string())


def main():
    os.makedirs(os.path.join(OUT_DIR, "preds"), exist_ok=True)
    res_path = os.path.join(OUT_DIR, "results.csv")
    if RESUME_FROM and not os.path.exists(res_path):
        for prev in glob.glob(os.path.join(RESUME_FROM, "**", "input_ablation_k06", "results.csv"), recursive=True):
            print("Resuming from", prev)
            shutil.copy2(prev, res_path)
            for f in glob.glob(os.path.join(os.path.dirname(prev), "preds", "*.npz")):
                shutil.copy2(f, os.path.join(OUT_DIR, "preds", os.path.basename(f)))
            break
    X, Y, sp, nc = load_pool()
    done = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    keys = set(zip(done["input"], done["seed"])) if len(done) else set()
    for seed in SEEDS:
        for name in INPUTS:
            if (RUN_ONLY and name not in RUN_ONLY) or (name, seed) in keys:
                continue
            if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
                print("Time budget reached: save version, attach output, run again to continue.")
                break
            print("\n" + "=" * 80 + f"\n{name} | seed {seed}\n" + "=" * 80)
            set_seed(seed)
            model = SmallCNN(nc, X.shape[1], WIDTH).to(DEVICE)
            t0 = time.time()
            best_ep = train(model, X, Y, sp, nc, name, seed, os.path.join(OUT_DIR, f"{name}_s{seed}.pth"))
            rows, preds = [], {}
            for s in TEST_SPLITS:
                y, p = predict(model, X, Y, sp[s], name)
                preds[f"{s}_y"], preds[f"{s}_p"] = y.astype(np.int8), p.astype(np.int8)
                rows.append(dict(input=name, seed=seed, split=s, n=len(y), best_epoch=best_ep,
                                 acc=accuracy_score(y, p) * 100,
                                 macro_f1=f1_score(y, p, average="macro", zero_division=0) * 100,
                                 weighted_f1=f1_score(y, p, average="weighted", zero_division=0) * 100))
                print(f"  {s:<22s} wF1 {rows[-1]['weighted_f1']:6.2f} | mF1 {rows[-1]['macro_f1']:6.2f} | acc {rows[-1]['acc']:6.2f}")
            np.savez_compressed(os.path.join(OUT_DIR, "preds", f"{name}_s{seed}.npz"), **preds)
            print(f"  time {(time.time() - t0) / 60:.1f} min")
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(res_path, index=False)
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
    if len(done):
        summarise(done)
    print("\nReference (c17, weighted-F1): CNN_w8 sc_z OOD3 62.86 | CNN_w8_robust 63.47 | c19 ERM global_z 47.03")
    print("Saved to", OUT_DIR, f"| elapsed {(time.time() - T_START) / 3600:.2f} h")


if __name__ == "__main__":
    main()
