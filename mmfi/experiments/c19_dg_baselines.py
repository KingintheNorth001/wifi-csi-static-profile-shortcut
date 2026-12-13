"""
Domain-Generalization Baselines on the CNN_w8 Backbone     (Journal, Step 8)
============================================================================

Question for reviewers: do dedicated DG methods (a) beat the simple
motion-centric recipe, and (b) fix the static-channel shortcut on their own,
i.e. WITHOUT the motion-centric input?

Methods (all use the same 42.9K CNN_w8 backbone, time-scale + robust aug,
60 epochs / patience 10, model selection on val_id = training-domain
validation, as in DomainBed):
  ERM        plain training (= CNN_w8_robust when input is sc_z)
  DANN       gradient-reversal adversaries predicting user, environment and
             device from the pooled features (one head per domain factor)
  MixStyle   mixes per-channel feature statistics between samples
             after conv blocks 1 and 2 (training only)
  GroupDRO   online worst-group reweighting over training environments
  CORAL      aligns feature mean/covariance across environments in a batch

Inputs: sc_z (motion-centric, eps 0.1) and global_z (original).
Domain labels come from samples.csv (dom_user / dom_environment / dom_device).
3 seeds, resumable; results saved after every run.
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
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight


import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import mmfi_data as MD   # MM-Fi port: virtual pool over the rfpose cache, setting from MMFI_SETTING

# ============================================================
# CONFIG
# ============================================================

POOL_DIR = MD.pool_dir()               # MM-Fi index of the current setting
OUT_DIR = MD.out_dir("dg_baselines")

TRAIN_SPLIT, VAL_SPLIT, ID_TEST_SPLIT = "train_id", "val_id", "test_id"
TEST_SPLITS = MD.TEST_SPLITS

METHODS = ["ERM", "DANN", "MixStyle", "GroupDRO", "CORAL"]
INPUTS = ["sc_z", "global_z"]
SEEDS = [42, 43, 44]
RUN_ONLY = None                     # e.g. [("DANN", "sc_z")]

WIDTH = 8
EPS = 0.1

# ---- method hyper-parameters (DomainBed-style defaults)
DANN_WEIGHT = 0.5                   # max adversarial weight (ramped up)
DANN_FACTORS = ["user", "environment"]   # MM-Fi: one receiver, no device shift
MIXSTYLE_P, MIXSTYLE_ALPHA = 0.5, 0.1
GROUP_FACTOR = "environment"        # groups for GroupDRO and CORAL
GROUPDRO_ETA = 0.01
CORAL_WEIGHT = 1.0

# ---- augmentation (same as CNN_w8_robust)
AUG_NOISE_PROB, AUG_SNR_DB = 0.5, (5.0, 30.0)
AUG_DROP_PROB, AUG_DROP_MAX = 0.3, 0.2
AUG_BURST_PROB = 0.2
AUG_TIME_SCALE, AUG_TIME_PROB = (0.8, 1.2), 0.5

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
        return (torch.from_numpy(np.array(self.data[j], dtype=np.float32)),
                torch.tensor(int(self.labels[j])), torch.tensor(j))


def make_loader(data, labels, idx, bs, shuffle, seed=42):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(PoolDataset(data, labels, idx), batch_size=bs, shuffle=shuffle, drop_last=shuffle,
                      generator=g if shuffle else None, num_workers=NUM_WORKERS,
                      pin_memory=DEVICE.type == "cuda")


# ============================================================
# TRANSFORM / AUGMENTATION
# ============================================================

def input_transform(x, mode):
    if mode == "sc_z":
        return (x - x.mean(dim=3, keepdim=True)) / (x.std(dim=3, keepdim=True) + EPS)
    if mode == "static_only":      # shortcut control (2026-12-12): time-mean profile only, no motion, then z-scored
        return zscore(x.mean(dim=3, keepdim=True).expand_as(x).contiguous())
    return x


def zscore(x):
    return (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (x.std(dim=(1, 2, 3), keepdim=True) + 1e-6)


def time_scale(x):
    b, c, k, t = x.shape
    if random.random() < AUG_TIME_PROB:
        nt = max(8, int(round(t * random.uniform(*AUG_TIME_SCALE))))
        y = F.interpolate(x.reshape(b, c * k, t), size=nt, mode="linear", align_corners=False)
        y = y[..., :t] if nt >= t else F.pad(y, (0, t - nt))
        x = y.reshape(b, c, k, t)
    return x


def robust_augment(x):
    b, c, k, t = x.shape
    if random.random() < AUG_NOISE_PROB:
        snr = torch.empty(b, 1, 1, 1, device=x.device).uniform_(*AUG_SNR_DB)
        power = x.pow(2).mean(dim=(1, 2, 3), keepdim=True)
        x = zscore(x + torch.randn_like(x) * torch.sqrt(power / (10 ** (snr / 10))))
    if random.random() < AUG_DROP_PROB:
        x = zscore(x * (torch.rand(b, 1, k, 1, device=x.device) >= random.uniform(0.02, AUG_DROP_MAX)).float())
    if random.random() < AUG_BURST_PROB:
        L = random.randint(10, 40)
        s0 = torch.randint(0, t - L + 1, (b,), device=x.device)
        ar = torch.arange(t, device=x.device).view(1, t)
        tm = ((ar >= s0.view(b, 1)) & (ar < (s0 + L).view(b, 1))).float().view(b, 1, 1, t)
        km = (torch.rand(b, 1, k, 1, device=x.device) < 0.3).float()
        amp = 5.0 * x.std(dim=(1, 2, 3)).view(b, 1, 1, 1) * torch.randn(b, 1, k, 1, device=x.device).abs()
        x = zscore(x + tm * km * amp)
    return x


# ============================================================
# MODEL + DG COMPONENTS
# ============================================================

class MixStyle(nn.Module):
    def __init__(self, p=MIXSTYLE_P, alpha=MIXSTYLE_ALPHA, eps=1e-6):
        super().__init__()
        self.p, self.beta, self.eps = p, torch.distributions.Beta(alpha, alpha), eps
        self.active = False

    def forward(self, x):
        if not (self.training and self.active) or random.random() > self.p:
            return x
        b = x.size(0)
        mu = x.mean(dim=(2, 3), keepdim=True)
        sig = (x.var(dim=(2, 3), keepdim=True) + self.eps).sqrt()
        mu, sig = mu.detach(), sig.detach()
        xn = (x - mu) / sig
        lam = self.beta.sample((b, 1, 1, 1)).to(x.device, x.dtype)
        perm = torch.randperm(b, device=x.device)
        return xn * (lam * sig + (1 - lam) * sig[perm]) + (lam * mu + (1 - lam) * mu[perm])


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.w * g, None


class CNNw(nn.Module):
    def __init__(self, nc, c, w=WIDTH, use_mixstyle=False):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, (3, 5), padding=(1, 2), bias=False), nn.BatchNorm2d(o), nn.GELU())

        self.b1, self.b2 = block(c, w), block(w, 2 * w)
        self.b3, self.b4 = block(2 * w, 4 * w), block(4 * w, 8 * w)
        self.p1, self.p2, self.p3 = nn.MaxPool2d((2, 2)), nn.MaxPool2d((2, 4)), nn.MaxPool2d((2, 4))
        self.ms1, self.ms2 = MixStyle(), MixStyle()
        self.ms1.active = self.ms2.active = use_mixstyle
        self.pool, self.dropout = nn.AdaptiveAvgPool2d(1), nn.Dropout(DROPOUT)
        self.feat_dim = 8 * w
        self.classifier = nn.Sequential(nn.Linear(8 * w, 4 * w), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(4 * w, nc))

    def features(self, x):
        x = self.ms1(self.p1(self.b1(x)))
        x = self.ms2(self.p2(self.b2(x)))
        x = self.b4(self.p3(self.b3(x)))
        return self.pool(x).flatten(1)

    def forward(self, x, return_feat=False):
        f = self.features(x)
        out = self.classifier(self.dropout(f))
        return (out, f) if return_feat else out


def coral_penalty(fa, fb):
    ma, mb = fa.mean(0, keepdim=True), fb.mean(0, keepdim=True)
    ca = (fa - ma).t() @ (fa - ma) / max(len(fa) - 1, 1)
    cb = (fb - mb).t() @ (fb - mb) / max(len(fb) - 1, 1)
    return (ma - mb).pow(2).mean() + (ca - cb).pow(2).mean()


# ============================================================
# TRAIN / EVAL
# ============================================================

@torch.no_grad()
def predict(model, loader, inp):
    model.eval()
    P, Y = [], []
    for x, y, _ in loader:
        with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            P.append(model(input_transform(x.to(DEVICE, non_blocking=True), inp)).argmax(1).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


def train(method, inp, model, heads, tr_loader, va_loader, tr_labels, dom, n_groups, nc, ckpt):
    w = compute_class_weight("balanced", classes=np.arange(nc), y=tr_labels)
    cw = torch.tensor(w, dtype=torch.float32, device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=LABEL_SMOOTHING)
    crit_none = nn.CrossEntropyLoss(weight=cw, label_smoothing=LABEL_SMOOTHING, reduction="none")
    params = list(model.parameters()) + [p for h in heads.values() for p in h.parameters()]
    opt = optim.AdamW(params, lr=MAX_LR, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(tr_loader)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=MAX_LR, total_steps=total_steps, pct_start=0.10,
                                          anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    q = torch.ones(n_groups, device=DEVICE) / n_groups           # GroupDRO weights
    best, best_ep, wait, step = -1.0, 0, 0, 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        for h in heads.values():
            h.train()
        for x, y, idx in tqdm(tr_loader, desc=f"Epoch {ep:02d}", leave=False):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            idx = idx.to(DEVICE)
            x = robust_augment(time_scale(x))
            grp = dom[GROUP_FACTOR][idx]
            with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                logits, feat = model(input_transform(x, inp), return_feat=True)
                if method == "GroupDRO":
                    per = crit_none(logits, y)
                    gl = torch.zeros(n_groups, device=DEVICE)
                    for gi in grp.unique():
                        gl[gi] = per[grp == gi].mean()
                    with torch.no_grad():
                        present = torch.zeros(n_groups, dtype=torch.bool, device=DEVICE)
                        present[grp.unique()] = True
                        q = q * torch.exp(GROUPDRO_ETA * gl.detach() * present.float())
                        q = q / q.sum()
                    loss = (q * gl).sum()
                else:
                    loss = crit(logits, y)
                if method == "DANN":
                    p = step / total_steps
                    lam = DANN_WEIGHT * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)
                    rf = GradReverse.apply(feat, lam)
                    for fac, head in heads.items():
                        loss = loss + F.cross_entropy(head(rf), dom[fac][idx]) / len(heads)
                if method == "CORAL":
                    gs = grp.unique()
                    pen, n = 0.0, 0
                    for i in range(len(gs)):
                        for j in range(i + 1, len(gs)):
                            fa, fb = feat[grp == gs[i]].float(), feat[grp == gs[j]].float()
                            if len(fa) > 1 and len(fb) > 1:
                                pen = pen + coral_penalty(fa, fb); n += 1
                    if n:
                        loss = loss + CORAL_WEIGHT * pen / n
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
        yv, pv = predict(model, va_loader, inp)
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
    samples = pd.read_csv(os.path.join(pool, "samples.csv"), low_memory=False)
    nc = len(info["label_mapping"])
    _, C, K, T = info["shape"]
    sp = {k: np.array(v, dtype=np.int64) for k, v in info["splits"].items()}
    sp = {k: v[valid[v]] for k, v in sp.items()}
    tests = [s for s in TEST_SPLITS if s in sp]
    tr = sp[TRAIN_SPLIT]

    # domain ids for every pool index (values unseen in train -> 0, never used)
    dom, n_dom = {}, {}
    for fac in set(DANN_FACTORS + [GROUP_FACTOR]):
        vals = samples[f"dom_{fac}"].astype(str).values
        uniq = sorted(set(vals[tr]))
        m = {v: i for i, v in enumerate(uniq)}
        dom[fac] = torch.tensor([m.get(v, 0) for v in vals], dtype=torch.long, device=DEVICE)
        n_dom[fac] = len(uniq)
    print("Training-domain counts:", n_dom)

    va_loader = make_loader(data, labels, sp[VAL_SPLIT], EVAL_BATCH_SIZE, False)
    te_loaders = {s: make_loader(data, labels, sp[s], EVAL_BATCH_SIZE, False) for s in tests}

    res_path = os.path.join(OUT_DIR, "results.csv")
    done = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    done_keys = set(zip(done["method"], done["input"], done["seed"])) if len(done) else set()

    for seed in SEEDS:
        for inp in INPUTS:
            for method in METHODS:
                if (RUN_ONLY and (method, inp) not in RUN_ONLY) or (method, inp, seed) in done_keys:
                    continue
                print("\n" + "=" * 90 + f"\n{method} | input={inp} | seed {seed}\n" + "=" * 90)
                set_seed(seed)
                model = CNNw(nc, C, use_mixstyle=(method == "MixStyle")).to(DEVICE)
                heads = nn.ModuleDict({f: nn.Sequential(nn.Linear(model.feat_dim, 32), nn.GELU(),
                                                        nn.Linear(32, n_dom[f]))
                                       for f in DANN_FACTORS}).to(DEVICE) if method == "DANN" else nn.ModuleDict()
                t0 = time.perf_counter()
                best_ep = train(method, inp, model, heads,
                                make_loader(data, labels, tr, BATCH_SIZE, True, seed), va_loader,
                                labels[tr], dom, n_dom[GROUP_FACTOR], nc,
                                os.path.join(OUT_DIR, f"{method}_{inp}_s{seed}.pth"))
                row = {"method": method, "input": inp, "seed": seed, "best_epoch": best_ep,
                       "params": sum(p.numel() for p in model.parameters())}
                for s, ld in te_loaders.items():
                    y, p = predict(model, ld, inp)
                    row[s] = f1_score(y, p, average="macro", zero_division=0) * 100
                print("  " + " | ".join(f"{s} {row[s]:.2f}" for s in tests) +
                      f" | {(time.perf_counter() - t0)/60:.1f} min")
                done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                done.to_csv(res_path, index=False)
                del model, heads
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

    if not len(done):
        return
    ood = [s for s in tests if s != ID_TEST_SPLIT]
    done["OOD_mean"] = done[ood].mean(axis=1)
    cols = [ID_TEST_SPLIT] + ood + ["OOD_mean"]
    g = done.groupby(["input", "method"])
    tab = g[cols].mean().round(2).astype(str) + " ± " + g[cols].std().fillna(0).round(2).astype(str)
    tab["n_seeds"] = g.size()
    tab = tab.loc[g["OOD_mean"].mean().sort_values(ascending=False).index]
    print("\n" + "=" * 110 + "\nMACRO-F1 (%) mean ± std over seeds (CNN_w8 backbone, 42.9K params)\n" + "=" * 110)
    print(tab.to_string())
    tab.to_csv(os.path.join(OUT_DIR, "summary.csv"))
    print("\nSaved to", OUT_DIR)


if __name__ == "__main__":
    main()