"""
k08: causal shortcut tests on CSI-Bench                                         (Kaggle, GPU, resumable)
=====================================================================================================

PART A - profile-swap counterfactual (causal test of the shortcut)
  Train CNN_w8 (c17/k06 recipe) on global_z, global_z_staticaug and sc_z. Then, for every test sample A, a donor B
  with a DIFFERENT label is drawn and A gets B's static profile while keeping its own motion:
        x_swap = zscore( x_A - mean_t(x_A) + mean_t(x_B) )
  follow_profile = % predictions equal to y_B ; follow_motion = % equal to y_A.
  Two donor modes: "any" (random different-label donor from the same split) and "same_context" (donor also has the
  same user + environment + device, i.e. only the activity/session differs). sc_z is invariant by construction.
  MM-Fi result of the same test (local): global_z CNN follows the profile, sc_z does not.

PART B - session-disjoint in-distribution split (is the high ID score leakage?)
  The official test_id shares sessions/recordings with train_id. k08 looks for a session key in samples.csv (all
  CSI-Bench metadata columns are kept there) or derives one from the sample id, reports how many test_id samples
  share a session with train_id, and if a key is found re-splits train_id+val_id+test_id BY SESSION (70/15/15 of
  sessions) and trains global_z, sc_z and static_only on it. Expected if the shortcut is session fingerprinting:
  global_z and static_only lose most of their ID advantage; Shortcut Index (static_only / global_z ID) drops below 1.
  Set SESSION_KEY manually if the automatic choice in metadata_report.txt is wrong.

Attach the same pool as k06/k07. Cost per seed ~ 6 runs (10-20 min each); SEEDS=[42] first, then [43, 44].
Outputs (/kaggle/working/shortcut_k08): metadata_report.txt, results.csv (part, arm, seed, split, metrics),
swap.csv (arm, seed, split, donor_mode, follow_motion, follow_profile), summary_*.csv, session_split.json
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
OUT_DIR = "/kaggle/working/shortcut_k08"
RESUME_FROM = "/kaggle/input"              # searched for an earlier shortcut_k08/results.csv

TRAIN_SPLIT, VAL_SPLIT, ID_TEST_SPLIT = "train_id", "val_id", "test_id"
TEST_SPLITS = ["test_id", "test_cross_device", "test_cross_env", "test_cross_user", "test_cross_user_env"]
OOD3 = ["test_cross_device", "test_cross_env", "test_cross_user"]
SWAP_SPLITS = ["test_id", "test_cross_device", "test_cross_env", "test_cross_user"]

PART_A_ARMS = ["global_z", "global_z_staticaug", "sc_z"]
PART_B_ARMS = ["global_z", "sc_z", "static_only"]
SEEDS = [42]                               # then [43, 44]
RUN_PARTS = ["A", "B"]
SESSION_KEY = None                         # None = auto (see metadata_report.txt); or a samples.csv column name
SESSION_FRACS = (0.70, 0.15, 0.15)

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
# MAIN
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
    def ms(s):
        return s.mean().round(2).astype(str) + " ± " + s.std().fillna(0).round(2).astype(str)
    for part in sorted(res["part"].unique()):
        r = res[res["part"] == part]
        p = r.pivot_table(index=["arm", "seed"], columns="split", values="weighted_f1")
        if all(o in p.columns for o in OOD3):
            p["OOD3"] = p[OOD3].mean(axis=1)
        g = p.groupby(level="arm")
        tab = ms(g); tab["seeds"] = g.size()
        tab.to_csv(os.path.join(OUT_DIR, f"summary_part{part}_weighted_f1.csv"))
        print(f"\nPART {part} weighted-F1 (%)\n" + tab.to_string())
        if part == "B" and "static_only" in p.index.get_level_values(0) and "global_z" in p.index.get_level_values(0):
            m = g.mean()["sess_test"]
            print(f"Shortcut Index on the session-disjoint split: static_only/global_z = {m['static_only'] / m['global_z']:.2f}"
                  f"  (official test_id: 1.00)")
    if len(swap):
        t = swap.groupby(["donor_mode", "split", "arm"])[["acc_orig", "follow_motion", "follow_profile",
                                                         "flip_to_profile_if_correct"]].mean().round(1)
        t.to_csv(os.path.join(OUT_DIR, "summary_swap.csv"))
        print("\nPROFILE SWAP (% of predictions; mean over seeds)\n" + t.to_string())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res_path, swap_path = os.path.join(OUT_DIR, "results.csv"), os.path.join(OUT_DIR, "swap.csv")
    if RESUME_FROM and not os.path.exists(res_path):
        for prev in glob.glob(os.path.join(RESUME_FROM, "**", "shortcut_k08", "results.csv"), recursive=True):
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
    if "B" in RUN_PARTS and key:
        sp.update(session_split(meta, key, sp, Y))
    elif "B" in RUN_PARTS:
        print("PART B skipped: no session key found (set SESSION_KEY after reading metadata_report.txt)")

    res = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    swap = pd.read_csv(swap_path) if os.path.exists(swap_path) else pd.DataFrame()
    keys = set(zip(res["part"], res["arm"], res["seed"])) if len(res) else set()
    jobs = []
    for seed in SEEDS:
        if "B" in RUN_PARTS and key:
            jobs += [("B", a, seed) for a in PART_B_ARMS]
        if "A" in RUN_PARTS:
            jobs += [("A", a, seed) for a in PART_A_ARMS]
    for part, arm, seed in jobs:
        if (part, arm, seed) in keys:
            continue
        if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
            print("Time budget reached: save version, attach output, run again to continue.")
            break
        print("\n" + "=" * 80 + f"\nPART {part} | {arm} | seed {seed}\n" + "=" * 80)
        set_seed(seed)
        model = SmallCNN(nc, X.shape[1], WIDTH).to(DEVICE)
        tr, va = (sp["sess_train"], sp["sess_val"]) if part == "B" else (sp[TRAIN_SPLIT], sp[VAL_SPLIT])
        t0 = time.time()
        best_ep = train(model, X, Y, tr, va, nc, arm, seed, os.path.join(OUT_DIR, f"{part}_{arm}_s{seed}.pth"))
        splits = (["sess_test"] + OOD3) if part == "B" else TEST_SPLITS
        rows = [dict(part=part, arm=arm, seed=seed, best_epoch=best_ep, **r) for r in evaluate(model, X, Y, sp, arm, splits)]
        if part == "A":
            srows = []
            for s in SWAP_SPLITS:
                for mode in ("any", "same_context"):
                    r = swap_eval(model, X, Y, sp[s], ctx[sp[s]], arm, mode)
                    if r:
                        srows.append(dict(arm=arm, seed=seed, split=s, donor_mode=mode, **r))
                        print(f"  swap {s:<18s} {mode:<12s} acc {r['acc_orig']:5.1f} -> motion {r['follow_motion']:5.1f}"
                              f" | profile {r['follow_profile']:5.1f}")
            swap = pd.concat([swap, pd.DataFrame(srows)], ignore_index=True)
            swap.to_csv(swap_path, index=False)
        res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
        res.to_csv(res_path, index=False)
        print(f"  time {(time.time() - t0) / 60:.1f} min")
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    if len(res):
        summarise(res, swap)
    print("\nReference (k06, weighted-F1): sc_z ID 81.5 / OOD3 62.7 | global_z ID 94.6 / OOD3 43.9 | static_only ID 94.6")
    print("Saved to", OUT_DIR, f"| elapsed {(time.time() - T_START) / 3600:.2f} h")


if __name__ == "__main__":
    main()
