"""
k11 / k11b: is the CSI-Bench shortcut a RECORDING fingerprint or a CONDITION fingerprint?   (Kaggle, GPU, resumable)
=================================================================================================================

Background. Every CSI-Bench window is one file, .../session_<N>__freq56.h5, and the metadata `session` = N is unique
per window (e.g. 26001, 712034, 1910005). If N = recording * D + segment (D = 1000 would give recordings 26, 712,
1910), windows can be grouped into recordings and a RECORDING-disjoint split can be built inside each condition
(same user, activity, environment and device in train and test, but an unseen recording). k08/k09 could only build a
CONDITION-disjoint split (591 conditions), which is stricter than needed.

PART D - diagnose the recording key (no training, ~1-2 min). For each divisor D in DIVISORS: number of groups
  key = condition | N // D, windows per group, groups per condition, and share of groups whose remainders N % D are
  consecutive integers (true D: ~100%; too-large D merges recordings and leaves gaps). Two physical checks against
  windows of the same condition but another group:
    profile ratio  = mean static-profile distance within a group / between groups of the same condition (< 1 if the
                     group shares something the condition does not, i.e. a recording fingerprint)
    boundary ratio = |last frame of segment s - first frame of segment s+1| / the same for random same-condition
                     pairs (<< 1 if consecutive segments are cut from one continuous stream)
  The chosen D = the largest one whose remainders are still gap-free (fill >= MIN_CONTIG), unless RECORDING_DIVISOR
  is set. (First k11 run: the old rule also asked for >= 3 groups per condition and so picked D = 10, i.e. blocks
  of 10 windows; on CSI-Bench D = 100 and 1000 give the same 1745 recordings, median 36 windows, median 2 per ID
  condition. k11b reruns only the recording split with those true recordings.) If none qualifies the script stops after Part D: send
  recording_report.txt back.

PART S - three re-splits of the same ID pool (train_id + val_id + test_id), 70/15/15, seed 0:
    window    : random windows, stratified by condition      (= what the official split does)
    recording : whole recordings, within each condition      (1 recording: train only; 2: one train, one test;
                                                              >= 3: 70/15/15 by recordings)
    condition : whole conditions, stratified by class        (= the k08 / k09 held-out-condition split)
  Runs (seed 42): CNN_w8 global_z / sc_z / static_only and ResNet18 global_z / sc_z on each split -> ID weighted- and
  macro-F1, OOD3, static-only index (SPSI = static_only / global_z, macro-F1) and the profile-swap test on each test
  set. Readout: if global_z stays high on the recording split, the profile encodes the condition (user, room,
  device, activity) and the official ID split measures condition recognition; if it falls toward the condition-split
  level, it encodes the individual recording.

Attach the same pool as k06-k09. 15 runs (~4-5 h on a P100; recording split first, CNN before ResNet). Stops at
TIME_BUDGET_H; resume by attaching this notebook's output and running again.
Outputs (/kaggle/working/recording_k11): recording_report.txt, recording_diagnosis.csv, recording_split.json,
results.csv, swap.csv, summary.csv
"""

import os
import re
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
OUT_DIR = "/kaggle/working/recording_k11b"   # k11b: true recordings (k11 used D = 10 blocks)
RESUME_FROM = "/kaggle/input"              # searched for an earlier recording_k11/results.csv

TRAIN_SPLIT, VAL_SPLIT, ID_TEST_SPLIT = "train_id", "val_id", "test_id"
TEST_SPLITS = ["test_id", "test_cross_device", "test_cross_env", "test_cross_user"]
OOD3 = ["test_cross_device", "test_cross_env", "test_cross_user"]

RUN_PARTS = ["D", "S"]                     # ["D"] = diagnosis only (no GPU training)
DIVISORS = [10, 100, 1000, 10000, 100000]
RECORDING_DIVISOR = None                   # None = auto from Part D; or force e.g. 1000
MIN_CONTIG, MIN_RECS_PER_COND = 0.90, 2
SPLIT_FRACS = (0.70, 0.15, 0.15)
MODES = ["recording"]                     # window + condition are done in k11 (add them back for a fresh run)
RUNS = [("CNN_w8", "global_z"), ("CNN_w8", "sc_z"), ("CNN_w8", "static_only"),
        ("ResNet18", "global_z"), ("ResNet18", "sc_z")]
SEEDS = [42]

RECIPES = {
    "CNN_w8":   dict(MAX_LR=2e-3, EPOCHS=60, PATIENCE=10, SCZ_EPS=1e-2, ROBUST=False),
    "ResNet18": dict(MAX_LR=2e-3, EPOCHS=40, PATIENCE=7,  SCZ_EPS=1e-2, ROBUST=False),
}

WIDTH, SCZ_EPS, HP_KERNEL = 8, 1e-2, 51
ROBUST = False
STATIC_AUG_PROB, STATIC_AUG_SEV = 0.5, (0.0, 1.0)
AUG_TIME_SCALE, AUG_TIME_PROB = (0.8, 1.2), 0.5
AUG_NOISE_PROB, AUG_SNR_DB = 0.5, (5.0, 30.0)
AUG_DROP_PROB, AUG_DROP_MAX = 0.3, 0.2
AUG_BURST_PROB = 0.2

# attention models (k03; not run by default, kept so build() works for every k09 architecture)
D_MODEL, N_HEADS, FF_DIM, ATTN_DROPOUT = 128, 4, 256, 0.1
TF_LAYERS, TF_TIME_PATCH = 4, 10
VIT_LAYERS, VIT_PATCH = 6, (8, 25)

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
# INPUT TRANSFORMS (shared with k06)   x: [B, 1, K, T], already per-sample z-scored (= global_z)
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
    return X, Y, sp, len(info["label_mapping"]), need, pool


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
        yield X[j].to(DEVICE, non_blocking=True).float(), Y[j].to(DEVICE, non_blocking=True), j



def make_input(x, inp):
    if inp == "dual":
        return torch.cat([transform(x, "sc_z"), x], dim=1)
    return transform(x, inp)


def n_channels(inp, c):
    return 2 * c if inp == "dual" else c


# ============================================================
# TRAIN / EVAL
# ============================================================

@torch.no_grad()
def predict(model, X, Y, idx, inp, static_test=False, logits=False):
    model.eval()
    P, T = [], []
    for x, y, _ in batches(X, Y, idx, EVAL_BATCH_SIZE, False):
        if static_test:                       # profile only: every time step = its time mean
            x = x.mean(3, keepdim=True).expand_as(x).contiguous()
        with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            o = model(make_input(x, inp)).float()
        P.append(F.log_softmax(o, 1).cpu() if logits else o.argmax(1).cpu().numpy())
        T.append(y.cpu().numpy())
    return (np.concatenate(T), torch.cat(P)) if logits else (np.concatenate(T), np.concatenate(P))

def train(model, X, Y, tr, va, nc, inp, seed, ckpt, bias_logp=None, lam=None):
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
        for x, y, j in batches(X, Y, tr, BATCH_SIZE, True, gen):
            x = time_scale(x)
            if inp == "global_z_staticaug":
                x = static_aug(x)
            if ROBUST:
                x = robust_augment(x)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                out = model(make_input(x, inp))
            out = out.float()
            if bias_logp is not None:         # product of experts (expert frozen, precomputed)
                out = F.log_softmax(out, 1) + lam * bias_logp[j.to(bias_logp.device)].to(out.device)
            loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt); scaler.update(); sched.step()
        yv, pv = predict(model, X, Y, va, inp)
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
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    return best_ep


# ============================================================
# PROFILE SWAP (k08/k09)
# ============================================================

def donor_pairs(y, ctx, mode, rng):
    """positions a (receivers) and b (donors, different label; same context if mode == 'same_context')."""
    a, b = [], []
    groups = [np.arange(len(y))] if mode == "any" else [np.flatnonzero(ctx == c) for c in np.unique(ctx)]
    for g in groups:
        for c in np.unique(y[g]):
            rec, cand = g[y[g] == c], g[y[g] != c]
            if len(cand) == 0:
                continue
            a.append(rec); b.append(cand[rng.integers(len(cand), size=len(rec))])
    return (np.concatenate(a), np.concatenate(b)) if a else (np.zeros(0, int), np.zeros(0, int))


@torch.no_grad()
def swap_eval(model, X, Y, idx, ctx, inp, mode):
    model.eval()
    y = Y[torch.as_tensor(idx).to(Y.device)].cpu().numpy()
    a, b = donor_pairs(y, ctx, mode, np.random.default_rng(0))
    if len(a) == 0:
        return None
    pa, pb = torch.as_tensor(idx[a]).to(X.device), torch.as_tensor(idx[b]).to(X.device)
    P0, P1 = [], []
    for s in range(0, len(a), EVAL_BATCH_SIZE):
        xa = X[pa[s:s + EVAL_BATCH_SIZE]].to(DEVICE).float()
        xb = X[pb[s:s + EVAL_BATCH_SIZE]].to(DEVICE).float()
        xs = zs(xa - xa.mean(3, keepdim=True) + xb.mean(3, keepdim=True))
        with torch.amp.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            P0.append(model(make_input(xa, inp)).argmax(1).cpu()); P1.append(model(make_input(xs, inp)).argmax(1).cpu())
    p0, p1 = torch.cat(P0).numpy(), torch.cat(P1).numpy()
    ya, yb = y[a], y[b]
    ok = p0 == ya
    return dict(n=len(a), acc_orig=ok.mean() * 100, follow_motion=(p1 == ya).mean() * 100,
                follow_profile=(p1 == yb).mean() * 100,
                flip_to_profile_if_correct=((p1 == yb) & ok).sum() / max(ok.sum(), 1) * 100,
                donor_label_base_rate=(p0 == yb).mean() * 100)


# ============================================================
# ROBUST AUGMENTATION (c17/c19 CNN_w8_robust)
# ============================================================

def robust_augment(x):
    b, c, k, t = x.shape
    if random.random() < AUG_NOISE_PROB:
        snr = torch.empty(b, 1, 1, 1, device=x.device).uniform_(*AUG_SNR_DB)
        power = x.pow(2).mean(dim=(1, 2, 3), keepdim=True)
        x = zs(x + torch.randn_like(x) * torch.sqrt(power / (10 ** (snr / 10))))
    if random.random() < AUG_DROP_PROB:
        x = zs(x * (torch.rand(b, 1, k, 1, device=x.device) >= random.uniform(0.02, AUG_DROP_MAX)).float())
    if random.random() < AUG_BURST_PROB:
        L = random.randint(10, 40)
        s0 = torch.randint(0, t - L + 1, (b,), device=x.device)
        ar = torch.arange(t, device=x.device).view(1, t)
        tm = ((ar >= s0.view(b, 1)) & (ar < (s0 + L).view(b, 1))).float().view(b, 1, 1, t)
        km = (torch.rand(b, 1, k, 1, device=x.device) < 0.3).float()
        amp = 5.0 * x.std(dim=(1, 2, 3)).view(b, 1, 1, 1) * torch.randn(b, 1, k, 1, device=x.device).abs()
        x = zs(x + tm * km * amp)
    return x


# ============================================================
# k03 MODELS   input [B, C, K, T] = [B, 1, 56, 500]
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
    def __init__(self, nc, c, k, t):
        pk, pt = VIT_PATCH
        super().__init__(nc, (k // pk) * (t // pt), VIT_LAYERS)
        self.embed = nn.Conv2d(c, D_MODEL, kernel_size=VIT_PATCH, stride=VIT_PATCH)

    def forward(self, x):
        return self.classify(self.embed(x).flatten(2).transpose(1, 2))


def build(arch, nc, c, k, t):
    if arch.startswith("CNN_w8"):
        return SmallCNN(nc, c, WIDTH)
    return {"ResNet18": ResNet18, "Transformer": Transformer, "ViT": ViT}[arch](nc, c, k, t)


def configure(arch):
    globals().update(RECIPES[arch])



# ============================================================
# PART D: RECORDING KEY DIAGNOSIS
# ============================================================

def condition_key(meta):
    """k08 rule: the sample id without its trailing number = user, activity, environment, device (591 conditions)."""
    return meta["id"].astype(str).str.replace(r"[_\-\.]?[A-Za-z]{0,4}\d+$", "", regex=True).values


def session_number(meta):
    for src, rx in (("session", r"^(\d+)$"), ("file_path", r"session_(\d+)"), ("id", r"(\d+)$")):
        if src in meta.columns:
            v = meta[src].astype(str).str.extract(rx)[0]
            if v.notna().all():
                print(f"session number taken from column '{src}'")
                return v.astype(np.int64).values
    raise ValueError("no per-window session number found in samples.csv (session / file_path / id)")


@torch.no_grad()
def window_features(X):
    prof, first, last = [], [], []
    for s in range(0, len(X), 4096):
        x = X[s:s + 4096].to(DEVICE).float()
        prof.append(x.mean(-1).flatten(1).cpu()); first.append(x[..., 0].flatten(1).cpu())
        last.append(x[..., -1].flatten(1).cpu())
    return torch.cat(prof).numpy(), torch.cat(first).numpy(), torch.cat(last).numpy()


def pair_ratio(F, a, b, c, d):
    """mean |F[a]-F[b]| / mean |F[c]-F[d]| (L2 distances)."""
    if len(a) == 0 or len(c) == 0:
        return float("nan")
    return float(np.linalg.norm(F[a] - F[b], axis=1).mean() / np.linalg.norm(F[c] - F[d], axis=1).mean())


def same_cond_other_group(idx, cond, grp, rng, tries=20):
    """for each window in idx a random window of the same condition but another group (-1 if none)."""
    by_cond = pd.Series(np.arange(len(cond))).groupby(cond).apply(lambda s: s.values).to_dict()
    out = np.full(len(idx), -1)
    for n, i in enumerate(idx):
        pool = by_cond[cond[i]]
        for _ in range(tries):
            j = pool[rng.integers(len(pool))]
            if grp[j] != grp[i]:
                out[n] = j; break
    return out


def part_d(X, meta, sp):
    rng = np.random.default_rng(0)
    cond, N = condition_key(meta), session_number(meta)
    meta["_cond"] = cond
    idpos = np.concatenate([sp[TRAIN_SPLIT], sp[VAL_SPLIT], sp[ID_TEST_SPLIT]])
    P, first, last = window_features(X)
    lines = [f"windows {len(N)} | conditions {len(set(cond))} (ID {len(set(cond[idpos]))}) | "
             f"session numbers: min {N.min()} max {N.max()} | unique {len(np.unique(N))}",
             f"examples: {list(zip(cond[:3], N[:3]))}"]

    # continuity of consecutive session numbers (independent of D)
    df = pd.DataFrame({"pos": np.arange(len(N)), "c": cond, "n": N})
    nxt = df.merge(df.assign(n=df["n"] - 1), on=["c", "n"], suffixes=("", "_next"))
    a, b = nxt["pos"].values, nxt["pos_next"].values
    sel = rng.choice(len(a), size=min(20000, len(a)), replace=False) if len(a) else np.zeros(0, int)
    a, b = a[sel], b[sel]
    rnd = same_cond_other_group(a, cond, N, rng)       # any other window of the same condition
    ok = rnd >= 0
    boundary = pair_ratio(np.concatenate([last, first]), a[ok], b[ok] + len(N), a[ok], rnd[ok] + len(N))
    lines.append(f"\nconsecutive session numbers within a condition: {len(nxt)} pairs")
    lines.append(f"boundary ratio |last frame(n) - first frame(n+1)| / same for random same-condition windows: "
                 f"{boundary:.3f}   (<< 1 = consecutive numbers are consecutive pieces of one stream)")

    rows = []
    for D in DIVISORS:
        g = pd.Series(cond).astype(str).values + "|" + (N // D).astype(str)
        r = pd.DataFrame({"g": g, "r": N % D})
        agg = r.groupby("g")["r"].agg(["min", "max", "count", "nunique"])
        fill = (agg["nunique"] / (agg["max"] - agg["min"] + 1)).mean()
        gid = pd.DataFrame({"c": cond[idpos], "g": g[idpos]}).groupby("c")["g"].nunique()
        w = rng.choice(len(N), size=min(8000, len(N)), replace=False)
        grp_members = pd.Series(np.arange(len(g))).groupby(g).apply(lambda s: s.values).to_dict()
        wi, wj = [], []
        for i in w:
            m = grp_members[g[i]]
            if len(m) > 1:
                j = m[rng.integers(len(m))]
                if j != i:
                    wi.append(i); wj.append(j)
        wi, wj = np.array(wi, int), np.array(wj, int)
        bj = same_cond_other_group(wi, cond, g, rng); okb = bj >= 0
        prof = pair_ratio(P, wi[okb], wj[okb], wi[okb], bj[okb])
        rows.append(dict(D=D, groups=len(agg), windows_per_group_median=float(agg["count"].median()),
                         groups_per_ID_condition_median=float(gid.median()),
                         ID_conditions_with_3plus_groups=int((gid >= MIN_RECS_PER_COND).sum()),
                         remainder_fill=round(float(fill), 3),
                         first_remainder_0_or_1=round(float(agg["min"].isin([0, 1]).mean()), 3),
                         profile_ratio_within_vs_between=round(prof, 3)))
    diag = pd.DataFrame(rows)
    diag.to_csv(os.path.join(OUT_DIR, "recording_diagnosis.csv"), index=False)
    lines.append("\n" + diag.to_string(index=False))
    # the true D is the LARGEST one whose remainders are still gap-free (a larger D merges recordings);
    # a smaller D only cuts recordings into blocks, so the number of groups per condition must not decide
    ok = diag[diag.remainder_fill >= MIN_CONTIG]
    D = RECORDING_DIVISOR or (int(ok["D"].max()) if len(ok) else None)
    if len(ok) == len(diag):
        lines.append("WARNING: every divisor passes -> the session number may be a running counter, not "
                     "recording*D+segment; the chosen groups are then time-contiguous blocks, not recordings.")
    lines.append(f"\nchosen divisor D = {D}" + ("  (forced)" if RECORDING_DIVISOR else ""))
    if D:
        rec = pd.Series(cond).astype(str).values + "|" + (N // D).astype(str)
        meta["_rec"] = rec
        lines.append(f"recordings: {len(set(rec))} (ID {len(set(rec[idpos]))}); test_id windows whose recording "
                     f"also occurs in train_id: {np.isin(rec[sp[ID_TEST_SPLIT]], rec[sp[TRAIN_SPLIT]]).mean() * 100:.1f}%")
        per = pd.DataFrame({"c": cond[idpos], "r": rec[idpos]}).groupby("c")["r"].nunique()
        lines.append(f"recordings per ID condition: " + ", ".join(f"{k}: {v}" for k, v in
                     per.clip(upper=5).value_counts().sort_index().items()) + "  (5 = 5 or more)")
        for o in OOD3:
            lines.append(f"{o} windows whose recording occurs in train_id: "
                         f"{np.isin(rec[sp[o]], rec[sp[TRAIN_SPLIT]]).mean() * 100:.1f}%")
    txt = "\n".join(lines)
    print("\nPART D: recording key\n" + txt)
    open(os.path.join(OUT_DIR, "recording_report.txt"), "w").write(txt)
    return D


# ============================================================
# PART S: THREE RE-SPLITS OF THE ID POOL
# ============================================================

def make_splits(meta, sp, Y):
    path = os.path.join(OUT_DIR, "recording_split.json")
    if os.path.exists(path):
        return {k: np.array(v, dtype=np.int64) for k, v in json.load(open(path)).items()}
    rng = np.random.default_rng(0)
    ids = np.concatenate([sp[TRAIN_SPLIT], sp[VAL_SPLIT], sp[ID_TEST_SPLIT]])
    y = Y[torch.as_tensor(ids).to(Y.device)].cpu().numpy()
    df = pd.DataFrame({"pos": ids, "c": meta["_cond"].values[ids], "r": meta["_rec"].values[ids], "y": y})
    f1, f2 = SPLIT_FRACS[0], SPLIT_FRACS[0] + SPLIT_FRACS[1]
    part = {m: pd.Series("", index=df.index) for m in ("window", "recording", "condition")}
    kept_train_only = 0
    for c, g in df.groupby("c"):
        ix = g.index.values.copy(); rng.shuffle(ix)                       # window: random windows per condition
        n1, n2 = int(round(len(ix) * f1)), int(round(len(ix) * f2))
        part["window"].loc[ix[:n1]], part["window"].loc[ix[n1:n2]], part["window"].loc[ix[n2:]] = "train", "val", "test"
        recs = g["r"].unique().copy(); rng.shuffle(recs)                  # recording: whole recordings per condition
        R = len(recs)
        if R < MIN_RECS_PER_COND:                                         # one recording: train only
            part["recording"].loc[g.index] = "train"; kept_train_only += 1
            continue
        if R == 2:                                                        # two: one train, one test (val from R >= 3)
            part["recording"].loc[g.index] = np.where(g["r"].values == recs[0], "test", "train")
            continue
        nte, nva = max(1, int(round(R * SPLIT_FRACS[2]))), max(1, int(round(R * SPLIT_FRACS[1])))
        lab = {r: ("test" if i < nte else ("val" if i < nte + nva else "train")) for i, r in enumerate(recs)}
        part["recording"].loc[g.index] = g["r"].map(lab).values
    cond_lab = df.groupby("c")["y"].agg(lambda v: v.value_counts().index[0])  # condition: k08 rule
    rng, cpart = np.random.default_rng(0), {}                                  # fresh rng -> identical to k08/k09
    for k in np.unique(cond_lab.values):
        cc = cond_lab.index[cond_lab.values == k].values.copy(); rng.shuffle(cc)
        n1 = int(round(len(cc) * SPLIT_FRACS[0])); n2 = n1 + max(1, int(round(len(cc) * SPLIT_FRACS[1])))
        for i, v in enumerate(cc):
            cpart[v] = "train" if i < n1 else ("val" if i < n2 else "test")
    part["condition"] = df["c"].map(cpart)
    out = {}
    print(f"recording split: {kept_train_only} conditions with < {MIN_RECS_PER_COND} recordings kept in train only")
    for m, p in part.items():
        for s in ("train", "val", "test"):
            out[f"{m}_{s}"] = df.loc[p == s, "pos"].values.astype(np.int64)
        tr, te = set(df.loc[p == "train", "c"]), df.loc[p == "test", "c"]
        trr, ter = set(df.loc[p == "train", "r"]), df.loc[p == "test", "r"]
        print(f"  {m:<9s} train {len(out[m + '_train']):6d} | val {len(out[m + '_val']):5d} | test "
              f"{len(out[m + '_test']):5d} | test windows with condition in train {te.isin(tr).mean() * 100:5.1f}% | "
              f"recording in train {ter.isin(trr).mean() * 100:5.1f}% | test class counts "
              f"{np.bincount(df.loc[p == 'test', 'y'], minlength=int(df['y'].max()) + 1).tolist()}")
    json.dump({k: v.tolist() for k, v in out.items()}, open(path, "w"))
    return out


def evaluate(model, X, Y, sp, inp, splits):
    rows = []
    for s in splits:
        y, p = predict(model, X, Y, sp[s], inp)
        rows.append(dict(split=s, n=len(y), acc=accuracy_score(y, p) * 100,
                         macro_f1=f1_score(y, p, average="macro", zero_division=0) * 100,
                         weighted_f1=f1_score(y, p, average="weighted", zero_division=0) * 100))
        print(f"  {s:<22s} wF1 {rows[-1]['weighted_f1']:6.2f} | mF1 {rows[-1]['macro_f1']:6.2f} | acc {rows[-1]['acc']:6.2f}")
    return rows


def summarise(res, swap):
    rows = []
    for (mode, arch, inp), g in res.groupby(["mode", "arch", "input"]):
        t = g[g.split == f"{mode}_test"]
        r = dict(mode=mode, arch=arch, input=inp, ID_wF1=t["weighted_f1"].mean(), ID_mF1=t["macro_f1"].mean(),
                 OOD3_wF1=g[g.split.isin(OOD3)].groupby("seed")["weighted_f1"].mean().mean(), seeds=g["seed"].nunique())
        if len(swap):
            s = swap[(swap["mode"] == mode) & (swap.arch == arch) & (swap.input == inp)]
            for dm in ("any", "same_context"):
                sd = s[s.donor_mode == dm]
                if len(sd):
                    r[f"swap_{dm}_follow_profile"] = sd["follow_profile"].mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(["window", "recording", "condition"])}
    t = t.sort_values(["arch", "input", "mode"], key=lambda c: c.map(order) if c.name == "mode" else c).round(2)
    t.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    print("\nSUMMARY (ID = the split's own test set; weighted / macro F1 %)\n" + t.to_string(index=False))
    print("\nREADOUT")
    for arch in t.arch.unique():
        for inp in t[t.arch == arch].input.unique():
            q = t[(t.arch == arch) & (t.input == inp)].set_index("mode")
            print(f"  {arch:<9s} {inp:<12s} ID macro-F1  " +
                  "  ->  ".join(f"{m} {q.loc[m, 'ID_mF1']:.1f}" for m in ["window", "recording", "condition"] if m in q.index))
    c = t[t.arch == "CNN_w8"].set_index(["mode", "input"])
    for m in ["window", "recording", "condition"]:
        if (m, "static_only") in c.index and (m, "global_z") in c.index:
            print(f"  SPSI ({m:<9s}) macro {c.loc[(m, 'static_only'), 'ID_mF1'] / c.loc[(m, 'global_z'), 'ID_mF1']:.2f}"
                  f" | weighted {c.loc[(m, 'static_only'), 'ID_wF1'] / c.loc[(m, 'global_z'), 'ID_wF1']:.2f}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res_path, swap_path = os.path.join(OUT_DIR, "results.csv"), os.path.join(OUT_DIR, "swap.csv")
    if RESUME_FROM and not os.path.exists(res_path):
        for prev in glob.glob(os.path.join(RESUME_FROM, "**", os.path.basename(OUT_DIR), "recording_split.json"), recursive=True):
            print("Resuming from", os.path.dirname(prev))
            for f in glob.glob(os.path.join(os.path.dirname(prev), "*.csv")) + \
                    glob.glob(os.path.join(os.path.dirname(prev), "*.json")) + \
                    glob.glob(os.path.join(os.path.dirname(prev), "*.txt")):
                shutil.copy2(f, os.path.join(OUT_DIR, os.path.basename(f)))
            break
    X, Y, sp, nc, need, pool = load_pool()
    meta = pd.read_csv(os.path.join(pool, "samples.csv"), low_memory=False).iloc[need].reset_index(drop=True)
    ctx = (meta["dom_user"].astype(str) + "|" + meta["dom_environment"].astype(str) + "|"
           + meta["dom_device"].astype(str)).values
    D = part_d(X, meta, sp)
    if "S" not in RUN_PARTS:
        return
    if not D:
        print("\nNo divisor gives recordings (see table). Training skipped: send recording_report.txt, or set "
              "RECORDING_DIVISOR by hand and run again.")
        return
    sp.update(make_splits(meta, sp, Y))
    _, C, K, T = (None,) + tuple(X.shape[1:])

    res = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    swap = pd.read_csv(swap_path) if os.path.exists(swap_path) else pd.DataFrame()
    done = set(zip(res["mode"], res["arch"], res["input"], res["seed"])) if len(res) else set()
    for seed in SEEDS:
        for mode in MODES:
            for arch, inp in RUNS:
                if (mode, arch, inp, seed) in done:
                    continue
                if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
                    print("Time budget reached: save version, attach output, run again to continue.")
                    summarise(res, swap) if len(res) else None
                    return
                if min(len(sp[f"{mode}_{x}"]) for x in ("train", "val", "test")) == 0:
                    print(f"{mode} split has an empty part -> skipped"); break
                configure(arch)
                print("\n" + "=" * 80 + f"\n{mode} | {arch} | {inp} | seed {seed} | lr {MAX_LR} ep {EPOCHS}\n" + "=" * 80)
                set_seed(seed)
                model = build(arch, nc, C, K, T).to(DEVICE)
                t0 = time.time()
                best_ep = train(model, X, Y, sp[f"{mode}_train"], sp[f"{mode}_val"], nc, inp, seed,
                                os.path.join(OUT_DIR, f"{mode}_{arch}_{inp}_s{seed}.pth"))
                test = f"{mode}_test"
                rows = [dict(mode=mode, arch=arch, input=inp, seed=seed, best_epoch=best_ep, **r)
                        for r in evaluate(model, X, Y, sp, inp, [test] + OOD3)]
                srows = []
                if inp != "static_only":
                    for dm in ("any", "same_context"):
                        r = swap_eval(model, X, Y, sp[test], ctx[sp[test]], inp, dm)
                        if r:
                            srows.append(dict(mode=mode, arch=arch, input=inp, seed=seed, split=test, donor_mode=dm, **r))
                            print(f"  swap {dm:<12s} acc {r['acc_orig']:5.1f} -> motion {r['follow_motion']:5.1f}"
                                  f" | profile {r['follow_profile']:5.1f}")
                swap = pd.concat([swap, pd.DataFrame(srows)], ignore_index=True); swap.to_csv(swap_path, index=False)
                res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True); res.to_csv(res_path, index=False)
                print(f"  time {(time.time() - t0) / 60:.1f} min")
                del model
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
    if len(res):
        summarise(res, swap)
    print("Saved to", OUT_DIR, f"| elapsed {(time.time() - T_START) / 3600:.2f} h")


if __name__ == "__main__":
    main()
