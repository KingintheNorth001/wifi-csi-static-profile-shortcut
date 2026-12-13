"""
k07: SP-Debias - debiasing against a PHYSICS-DEFINED shortcut expert          (Kaggle, GPU, resumable)
=====================================================================================================

Idea. k06 showed that a CNN fed ONLY the static per-subcarrier profile (time-mean, no motion) reaches the same
in-distribution score as the full input (94.6 wF1) but the worst OOD score (36.3). So we know the shortcut exactly
and can model it. Instead of deleting the profile from the input (sc_z, which also costs ~13 ID points), we train
the main model on the FULL information with a frozen "static expert" in a product of experts (PoE):

    training logits = log_softmax(main(x)) + lambda * log_softmax(static_expert(static(x)))      -> CE
    test            = main(x) alone (expert dropped: zero inference cost)

Where the static profile already explains the label, the PoE loss is small and the main model gets little
gradient; it must learn what the profile cannot explain (motion). The bias expert is trained with 2-fold
CROSS-FITTING on train_id, so its train predictions are out-of-fold (not over-confident memorisation).

Arms (same CNN_w8 + c17/k06 recipe; only input / loss change):
  name              input                      PoE lambda   role
  sc_z              sc_z (1 ch)                -            baseline (= k06 sc_z, 62.7 OOD3 / 81.5 ID)
  dual              [sc_z, global_z] (2 ch)    -            control: does adding global-z back bring the shortcut back?
  global_z_poe      global_z (1 ch)            1.0          does debiasing alone fix the raw input?
  dual_poe_l0.5     [sc_z, global_z]           0.5          main method, lambda sweep
  dual_poe_l1       [sc_z, global_z]           1.0          main method
  dual_poe_l2       [sc_z, global_z]           2.0          main method, lambda sweep
Success = OOD3 >= ~62 with ID clearly above sc_z (up-and-right of sc_z on Fig. 1).

Extra diagnostic split "test_id_static": test_id with every window replaced by its static profile
(static reliance: how much ID accuracy the model gets from the profile alone; lower = less shortcut).

Attach the same pool as k06. Cost per seed: 2 bias folds + 6 arms = 8 runs (~10-20 min each) -> ~2-2.5 h;
SEEDS=[42] first, then [43, 44]. Stops at TIME_BUDGET_H; resume by attaching this notebook's output.

Outputs (/kaggle/working/sp_debias_k07): results.csv, summary_{weighted_f1,macro_f1,acc}.csv, preds/*.npz,
bias_info.csv (out-of-fold train accuracy of the static expert per seed)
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
OUT_DIR = "/kaggle/working/sp_debias_k07"
RESUME_FROM = "/kaggle/input"              # searched for an earlier sp_debias_k07/results.csv

TRAIN_SPLIT, VAL_SPLIT, ID_TEST_SPLIT = "train_id", "val_id", "test_id"
TEST_SPLITS = ["test_id", "test_cross_device", "test_cross_env", "test_cross_user", "test_cross_user_env"]
OOD3 = ["test_cross_device", "test_cross_env", "test_cross_user"]

# name -> (input, poe_lambda or None)
ARMS = {"sc_z": ("sc_z", None), "dual": ("dual", None), "global_z_poe": ("global_z", 1.0),
        "dual_poe_l0.5": ("dual", 0.5), "dual_poe_l1": ("dual", 1.0), "dual_poe_l2": ("dual", 2.0)}
SEEDS = [42]                               # then [43, 44]
RUN_ONLY = None                            # e.g. ["dual_poe_l1"]
BIAS_FOLDS = 2                             # cross-fitting folds for the static expert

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
    """bias_logp: [len(X)] x nc tensor of frozen static-expert log-probs (rows only valid for tr), or None."""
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


def static_expert_logp(X, Y, sp, nc, seed):
    """2-fold cross-fitted static-only CNN_w8: out-of-fold log-probs on train_id. Cached per seed."""
    cache = os.path.join(OUT_DIR, f"bias_logp_s{seed}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    tr = sp[TRAIN_SPLIT]
    rng = np.random.RandomState(seed)
    fold = rng.randint(0, BIAS_FOLDS, size=len(tr))
    logp = torch.zeros(len(X), nc)
    for f in range(BIAS_FOLDS):
        print("\n" + "-" * 80 + f"\nstatic expert | seed {seed} | fold {f + 1}/{BIAS_FOLDS}\n" + "-" * 80)
        set_seed(seed * 10 + f)
        m = SmallCNN(nc, X.shape[1], WIDTH).to(DEVICE)
        train(m, X, Y, tr[fold != f], sp[VAL_SPLIT], nc, "static_only", seed, os.path.join(OUT_DIR, f"bias_s{seed}_f{f}.pth"))
        _, lp = predict(m, X, Y, tr[fold == f], "static_only", logits=True)
        logp[torch.as_tensor(tr[fold == f])] = lp
        del m
    oof_acc = (logp[torch.as_tensor(tr)].argmax(1).numpy() == Y[tr].cpu().numpy()).mean() * 100
    print(f"  static expert out-of-fold train accuracy: {oof_acc:.2f}%")
    info = os.path.join(OUT_DIR, "bias_info.csv")
    row = pd.DataFrame([dict(seed=seed, folds=BIAS_FOLDS, oof_train_acc=oof_acc)])
    (pd.concat([pd.read_csv(info), row]) if os.path.exists(info) else row).to_csv(info, index=False)
    torch.save(logp, cache)
    return logp


def summarise(res):
    def ms(s):
        return s.mean().round(2).astype(str) + " ± " + s.std().fillna(0).round(2).astype(str)
    cols = TEST_SPLITS + ["test_id_static"]
    for metric in ["weighted_f1", "macro_f1", "acc"]:
        p = res.pivot_table(index=["arm", "seed"], columns="split", values=metric)
        p["OOD3"] = p[OOD3].mean(axis=1)
        g = p.groupby(level="arm")
        tab = ms(g)[[c for c in cols + ["OOD3"] if c in p.columns]]
        tab["seeds"] = g.size()
        tab = tab.loc[g["OOD3"].mean().sort_values(ascending=False).index]
        tab.to_csv(os.path.join(OUT_DIR, f"summary_{metric}.csv"))
        print(f"\n{metric} (%), sorted by OOD3\n" + tab.to_string())


def main():
    os.makedirs(os.path.join(OUT_DIR, "preds"), exist_ok=True)
    res_path = os.path.join(OUT_DIR, "results.csv")
    if RESUME_FROM and not os.path.exists(res_path):
        for prev in glob.glob(os.path.join(RESUME_FROM, "**", "sp_debias_k07", "results.csv"), recursive=True):
            print("Resuming from", prev)
            d = os.path.dirname(prev)
            shutil.copy2(prev, res_path)
            for f in glob.glob(os.path.join(d, "preds", "*.npz")):
                shutil.copy2(f, os.path.join(OUT_DIR, "preds", os.path.basename(f)))
            for f in glob.glob(os.path.join(d, "bias_*")):          # cached static-expert log-probs + info
                shutil.copy2(f, os.path.join(OUT_DIR, os.path.basename(f)))
            break
    X, Y, sp, nc = load_pool()
    done = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    keys = set(zip(done["arm"], done["seed"])) if len(done) else set()
    for seed in SEEDS:
        todo = [a for a in ARMS if not (RUN_ONLY and a not in RUN_ONLY) and (a, seed) not in keys]
        if not todo:
            continue
        bias = None
        if any(ARMS[a][1] is not None for a in todo):
            bias = static_expert_logp(X, Y, sp, nc, seed).to(DEVICE)
        for arm in todo:
            if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
                print("Time budget reached: save version, attach output, run again to continue.")
                break
            inp, lam = ARMS[arm]
            print("\n" + "=" * 80 + f"\n{arm} | input {inp} | PoE lambda {lam} | seed {seed}\n" + "=" * 80)
            set_seed(seed)
            model = SmallCNN(nc, n_channels(inp, X.shape[1]), WIDTH).to(DEVICE)
            t0 = time.time()
            best_ep = train(model, X, Y, sp[TRAIN_SPLIT], sp[VAL_SPLIT], nc, inp, seed,
                            os.path.join(OUT_DIR, f"{arm}_s{seed}.pth"), bias if lam is not None else None, lam)
            rows, preds = [], {}
            for s in TEST_SPLITS + ["test_id_static"]:
                static = s == "test_id_static"
                y, p = predict(model, X, Y, sp[ID_TEST_SPLIT if static else s], inp, static_test=static)
                preds[f"{s}_y"], preds[f"{s}_p"] = y.astype(np.int8), p.astype(np.int8)
                rows.append(dict(arm=arm, input=inp, poe_lambda=lam, seed=seed, split=s, n=len(y), best_epoch=best_ep,
                                 acc=accuracy_score(y, p) * 100,
                                 macro_f1=f1_score(y, p, average="macro", zero_division=0) * 100,
                                 weighted_f1=f1_score(y, p, average="weighted", zero_division=0) * 100))
                print(f"  {s:<22s} wF1 {rows[-1]['weighted_f1']:6.2f} | mF1 {rows[-1]['macro_f1']:6.2f} | acc {rows[-1]['acc']:6.2f}")
            np.savez_compressed(os.path.join(OUT_DIR, "preds", f"{arm}_s{seed}.npz"), **preds)
            print(f"  time {(time.time() - t0) / 60:.1f} min")
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(res_path, index=False)
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
    if len(done):
        summarise(done)
    print("\nReference (k06, weighted-F1): sc_z ID 81.5 / OOD3 62.7 | global_z ID 94.6 / OOD3 43.9 | static_only ID 94.6 / OOD3 36.3")
    print("Saved to", OUT_DIR, f"| elapsed {(time.time() - T_START) / 3600:.2f} h")


if __name__ == "__main__":
    main()
