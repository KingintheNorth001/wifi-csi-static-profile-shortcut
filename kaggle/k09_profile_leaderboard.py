"""
k09: what the static profile encodes + a leakage-free leaderboard on CSI-Bench   (Kaggle, GPU, resumable)
=====================================================================================================

PART V - variance decomposition (no training, ~1 min)
  Per window: static profile mu_k (time mean per subcarrier) and motion-energy profile log sigma_k. For each factor
  (recording condition, user, environment, device, activity) epsilon^2 = unbiased share of the feature variance
  explained by the factor's group means; "activity within context" = the same after removing the mean of each
  user+environment+device context. MM-Fi result (local, analysis/profile_variance.py): the static profile is
  94% recording, 50% subject, 23% room and 1.7% action; the motion-energy profile is 22-30% action.

PART L - leaderboard on two splits, with the profile-swap test
  Architectures CNN_w8_robust (proposed), ResNet18, Transformer, ViT (k03 re-implementations and recipes), each with
  global_z and sc_z, trained on
    official : train_id / val_id -> test_id + OOD3, swap on test_id
    heldout  : the k08 held-out-condition split (same key + seed -> identical split) -> sess_test + OOD3, swap on sess_test
  Plain CNN_w8 is already in k08 (Part A = official, Part B = heldout); the summary merges it if k08's results.csv
  is attached. Question answered: does the ranking change when the in-distribution test has no leaked recordings,
  and do large architectures follow the swapped profile too?

Attach the same pool as k06-k08 (and optionally the k08 output). Seed 42 = 16 runs (~5-6 h on a P100; heldout runs
first). Stops at TIME_BUDGET_H; resume by attaching this notebook's output and running again.
Outputs (/kaggle/working/leaderboard_k09): variance.csv, results.csv, swap.csv, summary_leaderboard.csv,
metadata_report.txt, session_split.json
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
OUT_DIR = "/kaggle/working/leaderboard_k09"
RESUME_FROM = "/kaggle/input"              # searched for an earlier leaderboard_k09/results.csv
K08_RESULTS = None                         # auto: /kaggle/input/**/shortcut_k08/results.csv (for the CNN_w8 rows)

TRAIN_SPLIT, VAL_SPLIT, ID_TEST_SPLIT = "train_id", "val_id", "test_id"
TEST_SPLITS = ["test_id", "test_cross_device", "test_cross_env", "test_cross_user", "test_cross_user_env"]
OOD3 = ["test_cross_device", "test_cross_env", "test_cross_user"]

ARCHS = ["CNN_w8_robust", "ResNet18", "Transformer", "ViT"]
INPUTS = ["global_z", "sc_z"]
SPLIT_MODES = ["heldout", "official"]      # order = run order
SEEDS = [42]                               # then [43, 44]
RUN_PARTS = ["V", "L"]
SESSION_KEY = None                         # None = auto (same rule as k08 -> _id_strip1)
SESSION_FRACS = (0.70, 0.15, 0.15)

# per-architecture recipe (k03 recipe for the big models, c17 for the CNN); set into globals before each run
RECIPES = {
    "CNN_w8":        dict(MAX_LR=2e-3, EPOCHS=60, PATIENCE=10, SCZ_EPS=1e-2, ROBUST=False),
    "CNN_w8_robust": dict(MAX_LR=2e-3, EPOCHS=60, PATIENCE=10, SCZ_EPS=0.1,  ROBUST=True),
    "ResNet18":      dict(MAX_LR=2e-3, EPOCHS=40, PATIENCE=7,  SCZ_EPS=1e-2, ROBUST=False),
    "Transformer":   dict(MAX_LR=5e-4, EPOCHS=40, PATIENCE=7,  SCZ_EPS=1e-2, ROBUST=False),
    "ViT":           dict(MAX_LR=5e-4, EPOCHS=40, PATIENCE=7,  SCZ_EPS=1e-2, ROBUST=False),
}

WIDTH, SCZ_EPS, HP_KERNEL = 8, 1e-2, 51
ROBUST = False
STATIC_AUG_PROB, STATIC_AUG_SEV = 0.5, (0.0, 1.0)
AUG_TIME_SCALE, AUG_TIME_PROB = (0.8, 1.2), 0.5
AUG_NOISE_PROB, AUG_SNR_DB = 0.5, (5.0, 30.0)
AUG_DROP_PROB, AUG_DROP_MAX = 0.3, 0.2
AUG_BURST_PROB = 0.2

# attention models (k03)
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
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return best_ep


# ============================================================
# PART A: PROFILE SWAP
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
# PART B: SESSION KEY + SESSION-DISJOINT SPLIT
# ============================================================

NAME_HINT = re.compile(r"session|record|trial|seq|take|clip|capture|collect|episode|run|date|time|file|segment", re.I)


def candidate_keys(meta, n):
    out = []
    for c in meta.columns:
        if c.startswith("dom_") or c in ("label", "label_idx", "valid", "orig_K", "orig_T"):
            continue
        k = meta[c].astype(str).nunique()
        if 10 <= k <= n / 3 and (NAME_HINT.search(c) or c == "id"):
            out.append((c, k))
    # derived: sample id with its trailing index removed (e.g. ..._seg012 -> ...), twice
    if "id" in meta.columns:
        s = meta["id"].astype(str)
        for depth in (1, 2):
            s = s.str.replace(r"[_\-\.]?[A-Za-z]{0,4}\d+$", "", regex=True)
            k = s.nunique()
            if 10 <= k <= n / 3:
                meta[f"_id_strip{depth}"] = s
                out.append((f"_id_strip{depth}", k))
    return out


def metadata_report(meta, sp, path):
    lines = [f"samples.csv columns ({len(meta.columns)}):"]
    for c in meta.columns:
        v = meta[c].astype(str)
        lines.append(f"  {c:30s} nunique {v.nunique():7d} | e.g. {list(v.iloc[[0, len(v) // 2, -1]])}")
    n = len(meta)
    cands = candidate_keys(meta, n)
    key = SESSION_KEY or (min(cands, key=lambda t: t[1] if not t[0].startswith("_") else t[1] * 1.01)[0] if cands else None)
    # prefer a real column over a derived id; among real ones the one with the FEWEST groups (coarsest session)
    real = [c for c in cands if not c[0].startswith("_")]
    if SESSION_KEY is None and real:
        key = min(real, key=lambda t: t[1])[0]
    lines.append(f"\nsession-key candidates (name, nunique): {cands}\nchosen: {key}")
    if key:
        s = meta[key].astype(str).values
        tr, te = set(s[sp[TRAIN_SPLIT]]), s[sp[ID_TEST_SPLIT]]
        lab = meta["label_idx"].values if "label_idx" in meta.columns else None
        lines.append(f"test_id samples whose {key} also occurs in train_id: {np.mean([v in tr for v in te]) * 100:.1f}%")
        for o in OOD3:
            lines.append(f"{o} samples whose {key} occurs in train_id: {np.mean([v in tr for v in s[sp[o]]]) * 100:.1f}%")
        if lab is not None:
            g = pd.DataFrame({"k": s, "y": lab}).iloc[np.concatenate([sp[TRAIN_SPLIT], sp[VAL_SPLIT], sp[ID_TEST_SPLIT]])]
            pur = g.groupby("k")["y"].nunique()
            lines.append(f"ID sessions: {len(pur)}, samples per session median {g.groupby('k').size().median():.0f}, "
                         f"single-label sessions {np.mean(pur == 1) * 100:.1f}%")
    txt = "\n".join(lines)
    print(txt)
    open(path, "w").write(txt)
    return key


def session_split(meta, key, sp, Y):
    """re-split train_id+val_id+test_id by session (positions), stratified per class of the session majority label."""
    path = os.path.join(OUT_DIR, "session_split.json")
    if os.path.exists(path):
        return {k: np.array(v) for k, v in json.load(open(path)).items()}
    ids = np.concatenate([sp[TRAIN_SPLIT], sp[VAL_SPLIT], sp[ID_TEST_SPLIT]])
    s = meta[key].astype(str).values[ids]
    y = Y[torch.as_tensor(ids).to(Y.device)].cpu().numpy()
    df = pd.DataFrame({"pos": ids, "s": s, "y": y})
    sess_lab = df.groupby("s")["y"].agg(lambda v: v.value_counts().index[0])
    rng = np.random.default_rng(0)
    part = {}
    for c in np.unique(sess_lab.values):
        ss = sess_lab.index[sess_lab.values == c].values.copy()
        rng.shuffle(ss)
        n1 = int(round(len(ss) * SESSION_FRACS[0])); n2 = n1 + max(1, int(round(len(ss) * SESSION_FRACS[1])))
        for i, v in enumerate(ss):
            part[v] = "sess_train" if i < n1 else ("sess_val" if i < n2 else "sess_test")
    df["part"] = df["s"].map(part)
    out = {p: df.loc[df["part"] == p, "pos"].values.astype(np.int64) for p in ("sess_train", "sess_val", "sess_test")}
    for p, v in out.items():
        print(f"  {p}: {len(v)} samples, {df.loc[df['part'] == p, 's'].nunique()} sessions, "
              f"class counts {np.bincount(df.loc[df['part'] == p, 'y'], minlength=int(df['y'].max()) + 1).tolist()}")
    json.dump({k: v.tolist() for k, v in out.items()}, open(path, "w"))
    return out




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
# PART V: VARIANCE DECOMPOSITION
# ============================================================

def eps2(Fm, g):
    g = pd.factorize(pd.Series(g).astype(str))[0]
    n, k = len(g), g.max() + 1
    mu = Fm.mean(0)
    tot = ((Fm - mu) ** 2).sum()
    cnt = np.bincount(g, minlength=k).astype(float)
    sums = np.zeros((k, Fm.shape[1])); np.add.at(sums, g, Fm)
    ssb = (cnt[:, None] * (sums / cnt[:, None] - mu) ** 2).sum()
    return float((ssb - (k - 1) * (tot - ssb) / (n - k)) / tot), int(k)


def residual(Fm, g):
    g = pd.factorize(pd.Series(g).astype(str))[0]
    k = g.max() + 1
    cnt = np.bincount(g, minlength=k).astype(float)
    sums = np.zeros((k, Fm.shape[1])); np.add.at(sums, g, Fm)
    return Fm - (sums / cnt[:, None])[g]


@torch.no_grad()
def part_v(X, meta, key):
    path = os.path.join(OUT_DIR, "variance.csv")
    if os.path.exists(path):
        print(pd.read_csv(path).pivot_table(index="factor", columns="feature", values="eps2").round(3).to_string())
        return
    mu, ls = [], []
    for s in range(0, len(X), 4096):
        x = X[s:s + 4096].to(DEVICE).float()
        mu.append(x.mean(-1).flatten(1).cpu()); ls.append(torch.log(x.std(-1) + 1e-3).flatten(1).cpu())
    feats = {"static profile": torch.cat(mu).double().numpy(), "motion energy (log std)": torch.cat(ls).double().numpy()}
    m = meta.copy()
    m["ctx"] = m["dom_user"].astype(str) + "|" + m["dom_environment"].astype(str) + "|" + m["dom_device"].astype(str)
    act = "activity" if "activity" in m.columns else "label_idx"
    factors = {"user": "dom_user", "environment": "dom_environment", "device": "dom_device", "activity": act,
               "context (user+env+device)": "ctx"}
    if key:
        factors["recording condition"] = key
    nested = [("activity within context", act, "ctx"), ("activity within user", act, "dom_user"),
              ("activity within environment", act, "dom_environment"), ("activity within device", act, "dom_device")]
    rows = []
    for fname, Fm in feats.items():
        for name, col in factors.items():
            e, k = eps2(Fm, m[col].values); rows.append(dict(feature=fname, factor=name, groups=k, eps2=e))
        for name, col, within in nested:
            e, k = eps2(residual(Fm, m[within].values), m[col].values)
            rows.append(dict(feature=fname, factor=name, groups=k, eps2=e))
    df = pd.DataFrame(rows); df.insert(0, "dataset", "CSI-Bench")
    df.to_csv(path, index=False)
    print("\nPART V: share of variance explained (epsilon^2)\n" +
          df.pivot_table(index="factor", columns="feature", values="eps2").round(3).to_string())


# ============================================================
# PART L: LEADERBOARD
# ============================================================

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
    res = res.copy()
    k08 = K08_RESULTS or next(iter(glob.glob("/kaggle/input/**/shortcut_k08/results.csv", recursive=True)), None)
    if k08 and os.path.exists(k08):              # CNN_w8 rows from k08 (A = official, B = heldout)
        k = pd.read_csv(k08)
        k = k[k["arm"].isin(INPUTS)].rename(columns={"arm": "input"})
        k["mode"] = k["part"].map({"A": "official", "B": "heldout"}); k["arch"] = "CNN_w8"
        res = pd.concat([res, k[res.columns.intersection(k.columns)]], ignore_index=True)
    rows = []
    for (arch, inp), g in res.groupby(["arch", "input"]):
        r = dict(arch=arch, input=inp)
        o, h = g[g["mode"] == "official"], g[g["mode"] == "heldout"]
        if len(o):
            r["official_ID_wF1"] = o[o.split == "test_id"]["weighted_f1"].mean()
            r["OOD3_wF1"] = o[o.split.isin(OOD3)].groupby("seed")["weighted_f1"].mean().mean()
        if len(h):
            r["heldout_ID_wF1"] = h[h.split == "sess_test"]["weighted_f1"].mean()
            r["heldout_ID_mF1"] = h[h.split == "sess_test"]["macro_f1"].mean()
            r["heldout_OOD3_wF1"] = h[h.split.isin(OOD3)].groupby("seed")["weighted_f1"].mean().mean()
        r["seeds"] = g["seed"].nunique()
        if len(swap):
            s = swap[(swap.arch == arch) & (swap.input == inp) & (swap.donor_mode == "any")]
            so = s[s["mode"] == "official"]
            if len(so):
                r["swap_official_follow_motion"] = so["follow_motion"].mean()
                r["swap_official_follow_profile"] = so["follow_profile"].mean()
        rows.append(r)
    t = pd.DataFrame(rows).round(2)
    if "heldout_ID_wF1" in t.columns:
        t = t.sort_values("heldout_ID_wF1", ascending=False)
    t.to_csv(os.path.join(OUT_DIR, "summary_leaderboard.csv"), index=False)
    print("\nLEADERBOARD (weighted-F1 %, mean over seeds; sorted by held-out-condition ID)\n" + t.to_string(index=False))
    for col in ("official_ID_wF1", "heldout_ID_wF1"):
        if col in t.columns:
            print(f"rank by {col}: " + " > ".join(f"{a}/{i}" for a, i in t.sort_values(col, ascending=False)[["arch", "input"]].values))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res_path, swap_path = os.path.join(OUT_DIR, "results.csv"), os.path.join(OUT_DIR, "swap.csv")
    if RESUME_FROM and not os.path.exists(res_path):
        for prev in glob.glob(os.path.join(RESUME_FROM, "**", "leaderboard_k09", "results.csv"), recursive=True):
            print("Resuming from", prev)
            for f in glob.glob(os.path.join(os.path.dirname(prev), "*.csv")) + \
                    glob.glob(os.path.join(os.path.dirname(prev), "*.json")):
                shutil.copy2(f, os.path.join(OUT_DIR, os.path.basename(f)))
            break
    X, Y, sp, nc, need, pool = load_pool()
    meta = pd.read_csv(os.path.join(pool, "samples.csv"), low_memory=False).iloc[need].reset_index(drop=True)
    ctx = (meta["dom_user"].astype(str) + "|" + meta["dom_environment"].astype(str) + "|"
           + meta["dom_device"].astype(str)).values
    key = metadata_report(meta, sp, os.path.join(OUT_DIR, "metadata_report.txt"))
    if "V" in RUN_PARTS:
        part_v(X, meta, key)
    if "L" not in RUN_PARTS:
        return
    modes = [m for m in SPLIT_MODES if m == "official" or key]
    if "heldout" in SPLIT_MODES and not key:
        print("heldout mode skipped: no session key (set SESSION_KEY)")
    if key:
        sp.update(session_split(meta, key, sp, Y))
    _, C, K, T = (None,) + tuple(X.shape[1:])

    res = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    swap = pd.read_csv(swap_path) if os.path.exists(swap_path) else pd.DataFrame()
    keys = set(zip(res["mode"], res["arch"], res["input"], res["seed"])) if len(res) else set()
    for seed in SEEDS:
        for mode in modes:
            for arch in ARCHS:
                for inp in INPUTS:
                    if (mode, arch, inp, seed) in keys:
                        continue
                    if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
                        print("Time budget reached: save version, attach output, run again to continue.")
                        summarise(res, swap) if len(res) else None
                        return
                    configure(arch)
                    print("\n" + "=" * 80 + f"\n{mode} | {arch} | {inp} | seed {seed} | lr {MAX_LR} ep {EPOCHS}"
                          f" eps {SCZ_EPS} robust {ROBUST}\n" + "=" * 80)
                    set_seed(seed)
                    model = build(arch, nc, C, K, T).to(DEVICE)
                    tr, va = (sp["sess_train"], sp["sess_val"]) if mode == "heldout" else (sp[TRAIN_SPLIT], sp[VAL_SPLIT])
                    t0 = time.time()
                    best_ep = train(model, X, Y, tr, va, nc, inp, seed, os.path.join(OUT_DIR, f"{mode}_{arch}_{inp}_s{seed}.pth"))
                    test = "sess_test" if mode == "heldout" else ID_TEST_SPLIT
                    rows = [dict(mode=mode, arch=arch, input=inp, seed=seed, best_epoch=best_ep, **r)
                            for r in evaluate(model, X, Y, sp, inp, [test] + OOD3)]
                    srows = []
                    for dm in ("any", "same_context"):
                        r = swap_eval(model, X, Y, sp[test], ctx[sp[test]], inp, dm)
                        if r:
                            srows.append(dict(mode=mode, arch=arch, input=inp, seed=seed, split=test, donor_mode=dm, **r))
                            print(f"  swap {test:<10s} {dm:<12s} acc {r['acc_orig']:5.1f} -> motion {r['follow_motion']:5.1f}"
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
