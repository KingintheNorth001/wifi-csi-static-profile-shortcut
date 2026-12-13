"""
k05: does sc_z still help inside the OFFICIAL CSI-Bench pipeline?
=================================================================          (Kaggle, GPU, resumable)

Reviewer question this answers: "your ResNet-18 baseline (global_z, 56 subcarriers, your recipe) is
much weaker than the paper's. Does sc_z still help with THEIR code, THEIR input and THEIR recipe?"

Everything below copies the official repo (github.com/guozhen-jenn-zhu/CSI-Bench-Real-WiFi-Sensing-
Benchmark, main, read 2026-12-10). The ONLY change between the two arms is the normalisation line:
  official_z : load/supervised/benchmark_dataset.py, per-sample z-score over time AND subcarriers
               (one mean/std per sample, torch.std unbiased, clamp 1e-8)
  sc_z       : per-subcarrier z-score over time ((x - mean_t) / (std_t + SCZ_EPS)), applied to the
               official per-sample-z data, before the official zero-pad/clip
Copied from the official code:
  - input  : h5 key CSI_amps, tensor.permute(2,1,0) -> (1, A, B), z-score, zero-pad/clip to (1, 500, 232)
  - models : ResNet18Classifier, TransformerClassifier (d_model 256, 8 heads, 4 layers), ViTClassifier
             (emb 128, depth 6, 4 heads), dropout 0.1 (model/supervised/models.py)
  - recipe : configs/csi_bench_local_config.json: AdamW lr 1e-3, wd 1e-5, batch 128, 100 epochs,
             warmup 5 + cosine, patience 15 on val LOSS, plain CrossEntropy, grad-clip 1.0
             (scripts/train_supervised.py, engine/supervised/task_trainer.py)
  - selection: training stops at patience -> best-val-loss weights; if it never early-stops, the
             LAST epoch's weights are tested (that is what the official trainer does).
             We evaluate both: selection = "official" and "best_val_loss".
  - metric : weighted-F1 + accuracy (we also store macro-F1)

TWO OFFICIAL QUIRKS (kept by default, so that the numbers are comparable with the paper; flip to test):
  1. OFFICIAL_SCHEDULER_QUIRK: the LambdaLR is defined in BATCH steps but stepped once per EPOCH, so
     warm-up lasts ~5 x len(train_loader) epochs: lr = 0 in epoch 1 and only ~1.2e-4 at epoch 100.
  2. Orientation: permute(2,1,0) of the stored array. If the h5 stores (time, subcarrier, 1), the 500-slot
     receives SUBCARRIERS and the 232-slot receives TIME (time clipped to 232 steps). Part 1 prints
     which raw axis ends where. FIX_ORIENTATION=True puts time into the 500-slot instead.

Deviations from the official code (state them in the paper): mixed precision (AMP) for speed
(USE_AMP=False to disable); a float16 sample cache (values after the official z-score); a fixed seed.

Data: attach the raw CSI-Bench dataset (guozhenjennzhu/csi-bench). It reads
Multitask/HumanActivityRecognition/{metadata/sample_metadata.csv, splits/*.json, the h5 files}.

Cost (rough, P100/T4): cache build 20-40 min (each session; it lives in /tmp). ResNet-18 at (500, 232):
about 1-1.5 min/epoch -> up to 2.5 h/run at 100 epochs. ViT and Transformer are cheaper.
Kaggle sessions stop at 12 h, so the script checkpoints every epoch and stops itself at TIME_BUDGET_H.
To continue in a new session: attach this notebook's previous output as a dataset and re-run; it copies
back results.csv and the checkpoints (RESUME_FROM), rebuilds the cache, and goes on.
Suggested sessions: (1) RUN_ONLY = resnet18 x both arms, seed 42; (2) vit + transformer, seed 42;
(3+) seeds 43, 44 if the seed-42 result is worth confirming.

Outputs (/kaggle/working/official_pipeline_scz): results.csv, summary_weighted.csv, summary_acc.csv,
summary_delta.csv, cache_info.json, history/*.csv, preds/*.npz, ckpt/ (deleted when a run finishes)
"""

import os
import glob
import json
import math
import time
import copy
import random
import shutil
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================

TASK_NAME = "HumanActivityRecognition"
RAW_SEARCH_PATTERNS = [
    "/kaggle/input/datasets/guozhenjennzhu/csi-bench/Multitask/{task}",
    "/kaggle/input/csi-bench/Multitask/{task}",
    "/kaggle/input/**/Multitask/{task}",
    "/kaggle/input/**/{task}",
]
OUT_DIR = "/kaggle/working/official_pipeline_scz"
CACHE_DIR = "/tmp/k05_cache"              # ~ up to 18 GB, NOT in /kaggle/working (20 GB cap)
RESUME_FROM = "/kaggle/input"             # searched recursively for an earlier official_pipeline_scz/

TRAIN_SPLIT, VAL_SPLIT = "train_id", "val_id"
TEST_SPLITS = ["test_id", "test_cross_device", "test_cross_env", "test_cross_user", "test_cross_user_env"]
OOD3 = ["test_cross_device", "test_cross_env", "test_cross_user"]

ARCHS = ["resnet18", "vit", "transformer"]
TRANSFORMS = ["official_z", "sc_z"]
SEEDS = [42]
RUN_ONLY = None                           # e.g. [("resnet18", "official_z", 42), ("resnet18", "sc_z", 42)]

# ---- official recipe (configs/csi_bench_local_config.json)
WIN_LEN, FEATURE_SIZE = 500, 232
BATCH_SIZE, EVAL_BATCH_SIZE = 128, 256
EPOCHS, PATIENCE, WARMUP_EPOCHS = 100, 15, 5
LR = {"resnet18": 1e-3, "vit": 1e-3, "transformer": 1e-3}
WEIGHT_DECAY, CLIP_NORM, DROPOUT = 1e-5, 1.0, 0.1
D_MODEL, EMB_DIM = 256, 128

OFFICIAL_SCHEDULER_QUIRK = True           # see docstring; False = scheduler stepped per batch (as intended)
FIX_ORIENTATION = False                   # see docstring; False = official permute(2,1,0)
SCZ_EPS = 1e-2                            # same as k03 / cell 14
USE_AMP = True
TIME_BUDGET_H = 11.0                      # stop cleanly before Kaggle's 12 h limit
NUM_WORKERS = min(4, max(0, (os.cpu_count() or 2) - 1))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_START = time.time()

PUBLISHED_WF1 = {  # CSI-Bench paper, weighted-F1 (device, env, user)
    "resnet18": (63.57, 50.90, 52.07), "vit": (63.65, 51.86, 51.48), "transformer": (57.80, 47.17, 46.67)}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ============================================================
# 1. RAW DATA -> CACHE (values after the OFFICIAL per-sample z-score, before padding)
# ============================================================

def find_task_dir():
    for pat in RAW_SEARCH_PATTERNS:
        for p in glob.glob(pat.format(task=TASK_NAME), recursive=True):
            if os.path.isdir(os.path.join(p, "splits")) and os.path.exists(
                    os.path.join(p, "metadata", "sample_metadata.csv")):
                return p
    raise FileNotFoundError("CSI-Bench HAR task folder not found: attach guozhenjennzhu/csi-bench.")


def resolve(task_dir, root, fp):
    for c in (os.path.join(task_dir, fp), os.path.join(task_dir, "metadata", fp), os.path.join(root, fp)):
        c = os.path.normpath(c)
        if os.path.exists(c):
            return c
    return None


def official_tensor(raw):
    """Exactly BenchmarkCSIDataset.__getitem__ up to (not incl.) the zero-pad. Returns (A, B) or None."""
    x = torch.from_numpy(np.asarray(raw)).float()
    if x.dim() == 3:
        x = x.permute(2, 1, 0)
    if x.dim() != 3 or x.shape[0] != 1:
        return None                                  # the official loader errors on these -> sample dropped
    mean = x.mean(dim=(1, 2), keepdim=True)
    std = torch.clamp(x.std(dim=(1, 2), keepdim=True), min=1e-8)
    return ((x - mean) / std)[0].numpy()             # (A = 500-slot, B = 232-slot), not yet clipped


def build_cache():
    task_dir = find_task_dir()
    root = os.path.dirname(os.path.dirname(task_dir))
    meta = pd.read_csv(os.path.join(task_dir, "metadata", "sample_metadata.csv"))
    id_col = "id" if "id" in meta.columns else "sample_id"
    splits = {}
    for s in [TRAIN_SPLIT, VAL_SPLIT] + TEST_SPLITS:
        with open(os.path.join(task_dir, "splits", f"{s}.json")) as f:
            splits[s] = list(json.load(f))
    lm_path = os.path.join(task_dir, "metadata", "label_mapping.json")
    if os.path.exists(lm_path):
        lm = json.load(open(lm_path))
        lm = lm.get("label_to_idx", lm) if isinstance(lm, dict) else lm
        label_to_idx = {str(k): int(v) for k, v in lm.items()} if isinstance(lm, dict) else None
    else:
        label_to_idx = None
    if not label_to_idx or not all(isinstance(v, int) for v in label_to_idx.values()):
        label_to_idx = {str(l): i for i, l in enumerate(sorted(meta["label"].astype(str).unique()))}

    info_path = os.path.join(CACHE_DIR, "cache_info.json")
    if os.path.exists(info_path):
        print("Cache found:", CACHE_DIR)
        return json.load(open(info_path)), task_dir

    os.makedirs(CACHE_DIR, exist_ok=True)
    all_ids = sorted(set().union(*[set(v) for v in splits.values()]))
    m = meta.set_index(id_col).loc[[i for i in all_ids if i in set(meta[id_col])]]
    paths = [resolve(task_dir, root, fp) for fp in m["file_path"].astype(str)]

    print(f"Pass 1/2: reading shapes of {len(m)} samples ...")

    def shape_of(p):
        if p is None:
            return None
        try:
            with h5py.File(p, "r") as f:
                return tuple(f["CSI_amps"].shape) if "CSI_amps" in f else None
        except Exception:
            return None

    with ThreadPoolExecutor(16) as ex:
        shapes = list(tqdm(ex.map(shape_of, paths), total=len(paths)))

    # where do the raw axes end up after permute(2,1,0)? (A, B) = (raw axis 1, raw axis 0)
    ab = []
    for sh in shapes:
        if sh is None or len(sh) != 3 or sh[2] != 1:
            ab.append(None)
        else:
            ab.append((sh[1], sh[0]))
    ok = [x for x in ab if x is not None]
    A_med, B_med = np.median([a for a, _ in ok]), np.median([b for _, b in ok])
    time_slot = "A" if A_med >= B_med else "B"       # time = the longer axis (HAR windows ~5 s)
    transpose = FIX_ORIENTATION and time_slot == "B"
    raw_shape_counts = pd.Series([str(s) for s in shapes]).value_counts().head(15).to_dict()
    print("Raw CSI_amps shapes (top):", raw_shape_counts)
    print(f"After official permute: 500-slot (A) median len {A_med:.0f}, 232-slot (B) median len {B_med:.0f}"
          f" -> time is in slot {time_slot}"
          + ("  !! OFFICIAL CODE PUTS TIME INTO THE 232-SLOT (time clipped to 232 steps)" if time_slot == "B" else ""))
    if transpose:
        print("FIX_ORIENTATION=True: transposing so that time goes into the 500-slot.")

    # Pass 2: data. Keep only the region that survives the official clip.
    keep = []
    for (a, b) in [x if x else (0, 0) for x in ab]:
        if transpose:
            a, b = b, a
        keep.append((min(a, WIN_LEN), min(b, FEATURE_SIZE)))
    sizes = np.array([a * b for a, b in keep], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    total = int(sizes.sum())
    print(f"Pass 2/2: cache {total * 2 / 1e9:.1f} GB float16 in {CACHE_DIR}")
    flat = np.memmap(os.path.join(CACHE_DIR, "flat.f16"), dtype=np.float16, mode="w+", shape=(max(total, 1),))
    valid = np.zeros(len(m), dtype=bool)

    def load(i):
        if ab[i] is None:
            return i, None
        try:
            with h5py.File(paths[i], "r") as f:
                x = official_tensor(np.array(f["CSI_amps"]))
        except Exception:
            return i, None
        if x is None:
            return i, None
        if transpose:
            x = x.T
        a, b = keep[i]
        return i, x[:a, :b]

    with ThreadPoolExecutor(16) as ex:
        for i, x in tqdm(ex.map(load, range(len(m))), total=len(m)):
            if x is not None and x.size == sizes[i]:
                flat[offsets[i]:offsets[i] + sizes[i]] = x.astype(np.float16).ravel()
                valid[i] = True
    flat.flush()

    ids = list(m.index)
    labels = [label_to_idx.get(str(l), -1) for l in m["label"].astype(str)]
    pos = {sid: k for k, sid in enumerate(ids)}
    info = dict(task_dir=task_dir, n=len(ids), ids=ids, labels=labels, offsets=offsets.tolist(),
                keep=[list(k) for k in keep], valid=valid.tolist(), label_to_idx=label_to_idx,
                time_slot=time_slot, transposed=bool(transpose), raw_shape_counts=raw_shape_counts,
                A_median=float(A_med), B_median=float(B_med), total=total,
                splits={s: [pos[i] for i in v if i in pos] for s, v in splits.items()},
                split_official_counts={s: len(v) for s, v in splits.items()},
                split_used_counts={s: int(sum(valid[pos[i]] for i in v if i in pos)) for s, v in splits.items()})
    json.dump(info, open(info_path, "w"))
    return info, task_dir


class CacheDataset(Dataset):
    def __init__(self, info, idx, transform):
        self.info, self.transform = info, transform
        self.idx = np.array([i for i in idx if info["valid"][i]])
        self.offsets, self.keep, self.labels = info["offsets"], info["keep"], info["labels"]
        self.time_axis = 0 if (info["time_slot"] == "A" or info["transposed"]) else 1
        self.flat = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        if self.flat is None:
            self.flat = np.memmap(os.path.join(CACHE_DIR, "flat.f16"), dtype=np.float16, mode="r")
        i = int(self.idx[k])
        a, b = self.keep[i]
        x = np.array(self.flat[self.offsets[i]:self.offsets[i] + a * b], dtype=np.float32).reshape(a, b)
        if self.transform == "sc_z":            # per subcarrier, over time, on the valid (unpadded) region
            mu = x.mean(axis=self.time_axis, keepdims=True)
            sd = x.std(axis=self.time_axis, keepdims=True)
            x = (x - mu) / (sd + SCZ_EPS)
        out = np.zeros((1, WIN_LEN, FEATURE_SIZE), dtype=np.float32)   # official zero-pad
        out[0, :a, :b] = x
        return torch.from_numpy(out), int(self.labels[i])


# ============================================================
# 2. OFFICIAL MODELS (model/supervised/models.py; torchvision only for ResNet-18)
# ============================================================

def make_resnet18(num_classes):
    from torchvision.models import resnet18
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    m.fc = nn.Linear(512, num_classes)
    return m


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class TransformerClassifier(nn.Module):
    def __init__(self, feature_size=232, d_model=256, nhead=8, num_layers=4, dropout=0.1, num_classes=2):
        super().__init__()
        self.input_proj = nn.Linear(feature_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                                           dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.classifier = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(d_model * 2, num_classes))

    def forward(self, x):
        x = self.pos_encoder(self.input_proj(x.squeeze(1)))
        return self.classifier(self.transformer(x).mean(dim=1))


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=1, patch_size=(4, 4), emb_dim=128):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, emb_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(emb_dim)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


class ViTEmbedding(nn.Module):
    def __init__(self, win_len, feature_size, emb_dim=128, in_channels=1):
        super().__init__()
        patch_h, patch_w = max(1, feature_size // 10), max(1, win_len // 10)
        self.embedding = PatchEmbedding(in_channels, (patch_h, patch_w), emb_dim)
        self.num_patches = (win_len // patch_w) * (feature_size // patch_h)
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.num_patches, emb_dim))
        nn.init.normal_(self.pos_embedding, std=0.02)

    def forward(self, x):
        x = self.embedding(x)
        if x.size(1) != self.pos_embedding.size(1):
            pe = F.interpolate(self.pos_embedding.transpose(1, 2), size=x.size(1), mode="linear").transpose(1, 2)
            return x + pe
        return x + self.pos_embedding


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout=0.0):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, emb_dim // num_heads
        self.qkv, self.proj, self.dropout = nn.Linear(emb_dim, emb_dim * 3), nn.Linear(emb_dim, emb_dim), nn.Dropout(dropout)

    def forward(self, x):
        B, N, E = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = self.dropout(((q @ k.transpose(-2, -1)) * self.head_dim ** -0.5).softmax(dim=-1))
        return self.dropout(self.proj((attn @ v).transpose(1, 2).reshape(B, N, E)))


class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.attn, self.norm1, self.norm2 = MultiHeadAttention(emb_dim, num_heads, dropout), nn.LayerNorm(emb_dim), nn.LayerNorm(emb_dim)
        h = int(emb_dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(emb_dim, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, emb_dim), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViTClassifier(nn.Module):
    def __init__(self, win_len=500, feature_size=232, in_channels=1, emb_dim=128, depth=6, num_heads=4,
                 mlp_ratio=4.0, dropout=0.1, num_classes=2):
        super().__init__()
        self.embedding = ViTEmbedding(win_len, feature_size, emb_dim, in_channels)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(emb_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)])
        self.enc_norm, self.norm = nn.LayerNorm(emb_dim), nn.LayerNorm(emb_dim)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.embedding(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.classifier(self.norm(self.enc_norm(x))[:, 0])


def build_model(arch, num_classes):
    if arch == "resnet18":
        return make_resnet18(num_classes)
    if arch == "transformer":
        return TransformerClassifier(FEATURE_SIZE, D_MODEL, 8, 4, DROPOUT, num_classes)
    if arch == "vit":
        return ViTClassifier(WIN_LEN, FEATURE_SIZE, 1, EMB_DIM, 6, 4, 4.0, DROPOUT, num_classes)
    raise ValueError(arch)


# ============================================================
# 3. TRAIN / EVAL (engine/supervised/task_trainer.py)
# ============================================================

def autocast():
    return torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP and DEVICE.type == "cuda")


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with autocast():
            out = model(x)
        loss_sum += F.cross_entropy(out.float(), y, reduction="sum").item()
        n += len(y)
        ys.append(y.cpu().numpy()); ps.append(out.argmax(1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), loss_sum / max(n, 1)


def run_one(arch, transform, seed, info, num_classes, loaders_eval):
    tag = f"{arch}_{transform}_s{seed}"
    ckpt_path = os.path.join(OUT_DIR, "ckpt", f"{tag}.pt")
    set_seed(seed)
    tr_ds = CacheDataset(info, info["splits"][TRAIN_SPLIT], transform)
    g = torch.Generator(); g.manual_seed(seed)
    train_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, generator=g, num_workers=NUM_WORKERS,
                              pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    val_loader = loaders_eval[(transform, VAL_SPLIT)]
    model = build_model(arch, num_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[arch], weight_decay=WEIGHT_DECAY)
    num_steps, warm = len(train_loader) * EPOCHS, len(train_loader) * WARMUP_EPOCHS

    def lam(step):
        if step < warm:
            return float(step) / float(max(1, warm))
        return 0.5 * (1.0 + math.cos(math.pi * float(step - warm) / float(max(1, num_steps - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lam)
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP and DEVICE.type == "cuda")
    state = dict(epoch=0, best_val_loss=float("inf"), best_epoch=0, no_improve=0, best_model=None, history=[],
                 stopped_early=False)
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); state = ck["state"]
        print(f"  resumed {tag} at epoch {state['epoch']}")
    print(f"  {tag}: params {sum(p.numel() for p in model.parameters()):,}, {len(tr_ds)} train samples")

    while state["epoch"] < EPOCHS and not state["stopped_early"]:
        if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
            print("  time budget reached: checkpoint saved, re-run in a new session to continue.")
            return None
        model.train()
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast():
                out = model(x)
                loss = F.cross_entropy(out.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_NORM)
            scaler.step(opt); scaler.update()
            if not OFFICIAL_SCHEDULER_QUIRK:
                sched.step()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); tn += len(y)
        yv, pv, vloss = predict(model, val_loader)
        lr_now = opt.param_groups[0]["lr"]
        if OFFICIAL_SCHEDULER_QUIRK:
            sched.step()                     # once per epoch, like the official trainer
        state["epoch"] += 1
        state["history"].append(dict(epoch=state["epoch"], lr=lr_now, train_loss=tl / tn, train_acc=tc / tn,
                                     val_loss=vloss, val_acc=accuracy_score(yv, pv), sec=time.time() - t0))
        if vloss < state["best_val_loss"]:
            state.update(best_val_loss=vloss, best_epoch=state["epoch"], no_improve=0,
                         best_model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        else:
            state["no_improve"] += 1
            if state["no_improve"] == PATIENCE:
                state["stopped_early"] = True
        h = state["history"][-1]
        print(f"    ep {h['epoch']:3d} lr {h['lr']:.2e} train {h['train_loss']:.3f}/{h['train_acc']:.3f} "
              f"val {h['val_loss']:.3f}/{h['val_acc']:.3f} ({h['sec']:.0f}s)")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), state=state), ckpt_path)

    os.makedirs(os.path.join(OUT_DIR, "history"), exist_ok=True)
    pd.DataFrame(state["history"]).to_csv(os.path.join(OUT_DIR, "history", f"{tag}.csv"), index=False)
    rows, preds = [], {}
    selections = {"official": state["best_model"] if state["stopped_early"] else
                  {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                  "best_val_loss": state["best_model"]}
    for sel, sd in selections.items():
        model.load_state_dict(sd)
        for s in TEST_SPLITS:
            y, p, _ = predict(model, loaders_eval[(transform, s)])
            rows.append(dict(arch=arch, transform=transform, seed=seed, selection=sel, split=s, n=len(y),
                             acc=accuracy_score(y, p) * 100,
                             weighted_f1=f1_score(y, p, average="weighted", zero_division=0) * 100,
                             macro_f1=f1_score(y, p, average="macro", zero_division=0) * 100,
                             best_epoch=state["best_epoch"], epochs_run=state["epoch"],
                             stopped_early=state["stopped_early"]))
            preds[f"{sel}__{s}_y"], preds[f"{sel}__{s}_p"] = y.astype(np.int8), p.astype(np.int8)
    os.makedirs(os.path.join(OUT_DIR, "preds"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT_DIR, "preds", f"{tag}.npz"), **preds)
    return rows


# ============================================================
# 4. SUMMARY
# ============================================================

def summarise(res):
    def ms(s):
        return f"{s.mean():.2f} ± {s.std():.2f}" if len(s) > 1 else f"{s.mean():.2f}"

    out = {}
    for metric in ["weighted_f1", "acc", "macro_f1"]:
        piv = res.pivot_table(index=["arch", "transform", "selection", "seed"], columns="split", values=metric)
        piv["OOD3"] = piv[OOD3].mean(axis=1)
        g = piv.groupby(level=["arch", "transform", "selection"])
        tab = g.agg(ms)
        tab["seeds"] = g.size()
        cols = [c for c in TEST_SPLITS + ["OOD3", "seeds"] if c in tab.columns]
        tab = tab[cols]
        tab.to_csv(os.path.join(OUT_DIR, f"summary_{metric}.csv"))
        print(f"\n{metric} (%)\n" + tab.to_string())
        out[metric] = g.mean()
    d = []
    for metric, mean in out.items():
        for (arch, sel) in {(a, s) for a, _, s in mean.index}:
            if (arch, "sc_z", sel) in mean.index and (arch, "official_z", sel) in mean.index:
                a, b = mean.loc[(arch, "sc_z", sel)], mean.loc[(arch, "official_z", sel)]
                row = dict(arch=arch, selection=sel, metric=metric, OOD3_official_z=round(b["OOD3"], 2),
                           OOD3_sc_z=round(a["OOD3"], 2), d_OOD3=round(a["OOD3"] - b["OOD3"], 2),
                           d_ID=round(a["test_id"] - b["test_id"], 2))
                if metric == "weighted_f1":
                    row["paper_OOD3"] = round(float(np.mean(PUBLISHED_WF1[arch])), 2)
                d.append(row)
    if d:
        d = pd.DataFrame(d).sort_values(["metric", "arch", "selection"])
        d.to_csv(os.path.join(OUT_DIR, "summary_delta.csv"), index=False)
        print("\nsc_z minus official_z (paper_OOD3 = published weighted-F1 of the same model)\n" + d.to_string(index=False))


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(os.path.join(OUT_DIR, "ckpt"), exist_ok=True)
    res_path = os.path.join(OUT_DIR, "results.csv")
    # resume from an attached earlier output
    if RESUME_FROM and not os.path.exists(res_path):
        for prev in glob.glob(os.path.join(RESUME_FROM, "**", "official_pipeline_scz"), recursive=True):
            print("Resuming from", prev)
            for f in glob.glob(os.path.join(prev, "**", "*"), recursive=True):
                if os.path.isfile(f):
                    dst = os.path.join(OUT_DIR, os.path.relpath(f, prev))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    if not os.path.exists(dst):
                        shutil.copy2(f, dst)
            break

    info, task_dir = build_cache()
    print("Task dir:", task_dir)
    print("Split counts official -> used:",
          {s: f"{info['split_official_counts'][s]} -> {info['split_used_counts'][s]}" for s in info["splits"]})
    print(f"Orientation: time in slot {info['time_slot']} (500-slot median {info['A_median']:.0f}, "
          f"232-slot median {info['B_median']:.0f}), transposed={info['transposed']}")
    json.dump({k: v for k, v in info.items() if k not in ("ids", "labels", "offsets", "keep", "valid", "splits")},
              open(os.path.join(OUT_DIR, "cache_info.json"), "w"), indent=1)
    num_classes = len(set(info["label_to_idx"].values()))

    loaders_eval = {}
    for t in TRANSFORMS:
        for s in [VAL_SPLIT] + TEST_SPLITS:
            loaders_eval[(t, s)] = DataLoader(CacheDataset(info, info["splits"][s], t), batch_size=EVAL_BATCH_SIZE,
                                              shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    done = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()
    jobs = [(a, t, s) for s in SEEDS for a in ARCHS for t in TRANSFORMS]
    if RUN_ONLY:
        jobs = [j for j in jobs if j in set(RUN_ONLY)]
    for arch, t, seed in jobs:
        if len(done) and ((done.arch == arch) & (done.transform == t) & (done.seed == seed)).any():
            print(f"skip {arch}/{t}/s{seed} (done)")
            continue
        print(f"\n=== {arch} | {t} | seed {seed} ===")
        rows = run_one(arch, t, seed, info, num_classes, loaders_eval)
        if rows is None:
            break
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(res_path, index=False)
        ck = os.path.join(OUT_DIR, "ckpt", f"{arch}_{t}_s{seed}.pt")
        if os.path.exists(ck):
            os.remove(ck)
        torch.cuda.empty_cache()
    if len(done):
        summarise(done)
    print("\nSaved to", OUT_DIR, f"| elapsed {(time.time() - T_START) / 3600:.2f} h")


if __name__ == "__main__":
    main()
