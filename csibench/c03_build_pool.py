"""
CSI-Bench HAR -- Domain-Aware Sample Pool Builder  (Journal pipeline, Step 1)
=============================================================================

Why this script exists
----------------------
Your Kaggle cache (csi-bench-har-normalized-splited) only contains the
in-distribution train/val/test tensors. It has NO user / environment /
device information, so cross-domain experiments are impossible with it alone.

This script:
  1. Finds the raw CSI-Bench HAR task folder (metadata + splits/).
  2. Reads EVERY split file in splits/ (train_id, val_id, test_id and any
     cross-domain test split CSI-Bench ships, e.g. cross-user / -env / -device).
  3. Builds ONE pool memmap with every sample referenced by any split, using
     the SAME preprocessing as the conference paper
     (amplitude -> [C,K,T] -> pad/truncate to 56x500 -> per-sample z-score).
     Samples already in your Kaggle cache are COPIED, not recomputed;
     only missing samples (e.g. cross-domain test splits) are processed from raw.
  4. Saves per-sample domain metadata, a validity mask, and the ORIGINAL
     subcarrier count per sample (needed later for frequency alignment).
  5. Prints a leakage / domain-overlap report for every split.

Fixes vs. the conference cache builder
--------------------------------------
  - Failed samples were left as all-zero tensors with label 0 (class 0).
    Here they get valid=False and label=-1 and are excluded downstream.

Outputs (OUT_DIR)
-----------------
  pool.dat        float32 memmap [N, C, 56, 500]
  labels.npy      int64 [N]   (-1 = invalid)
  valid.npy       bool  [N]
  samples.csv     one row per pool index (id, label, valid, dom_user,
                  dom_environment, dom_device, orig_K, orig_T, + metadata)
  pool_info.json  split name -> pool indices, label mapping, shape, domains

Attach to the Kaggle notebook:
  - the raw CSI-Bench dataset   (guozhenjennzhu/csi-bench)
  - your preprocessed cache     (raihan372chowdhury/csi-bench-har-normalized-splited)
Tip: after it finishes, "Save Version" and turn OUT_DIR into a Kaggle dataset
so you never rebuild it.
"""

import os
import gc
import glob
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

TASK_NAME = "HumanActivityRecognition"

RAW_SEARCH_PATTERNS = [
    "/kaggle/input/datasets/guozhenjennzhu/csi-bench/Multitask/{task}",
    "/kaggle/input/**/Multitask/{task}",
    "/kaggle/input/**/{task}",
]

# Your existing preprocessed cache (set to None to rebuild everything from raw)
EXISTING_CACHE_ROOT = "/kaggle/input/datasets/raihan372chowdhury/csi-bench-har-normalized-splited"
# official split file name -> folder name inside normalized_raw_cache/
EXISTING_SPLIT_MAP = {"train_id": "train", "val_id": "val", "test_id": "test"}

OUT_DIR = "/kaggle/working/csibench_domain_pool"

TARGET_SUBCARRIERS = 56
TARGET_TIME_LEN = 500

NUM_WORKERS = min(6, max(2, (os.cpu_count() or 4) - 1))
RECORD_ORIGINAL_SHAPE = False    # True = also read raw headers (slow on Kaggle)

# Only these split files go into the pool (None = every list-type json).
# train_id_p*, *_instance and *_info files are left out to save time.
SPLITS_TO_INCLUDE = [
    "train_id", "val_id", "test_id",
    "test_cross_env", "test_cross_user", "test_cross_device", "test_cross_user_env",
    "dev_env", "dev_user", "dev_user_env", "dev_brand",   # for tuning TTA, never for reporting
]
FORCE_REBUILD = False

# Leave None for auto-detection from metadata column names.
DOMAIN_COLUMN_OVERRIDES = {"user": None, "environment": None, "device": None}
DOMAIN_CANDIDATES = {
    "user": ["user", "subject", "person", "participant", "volunteer"],
    "environment": ["environment", "env", "room", "scene", "location", "site"],
    "device": ["device", "receiver", "hardware", "chip", "router", "rx"],
}


# ============================================================
# DATASET DISCOVERY
# ============================================================

def find_task_root():
    candidates = []
    for pattern in RAW_SEARCH_PATTERNS:
        for path in glob.glob(pattern.format(task=TASK_NAME), recursive=True):
            if os.path.isdir(path):
                candidates.append(path)
    for path in dict.fromkeys(candidates):
        if (os.path.isdir(os.path.join(path, "splits"))
                and os.path.exists(os.path.join(path, "metadata", "sample_metadata.csv"))):
            print("Raw CSI-Bench task root:", path)
            return path
    raise FileNotFoundError(
        "Raw CSI-Bench HAR folder not found. Attach the original CSI-Bench "
        "dataset to this notebook (needed for metadata and split files)."
    )


def load_all_splits(root):
    splits = {}
    for path in sorted(glob.glob(os.path.join(root, "splits", "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if SPLITS_TO_INCLUDE is not None and name not in SPLITS_TO_INCLUDE:
            continue
        with open(path) as f:
            content = json.load(f)
        if isinstance(content, list):
            splits[name] = [str(x) for x in content]
        else:
            print(f"  [skip] {name}.json is not a list of ids (type={type(content).__name__})")
    print("Split files found:", {k: len(v) for k, v in splits.items()})
    return splits


def detect_domain_columns(metadata):
    cols = [c for c in metadata.columns if c not in ("id", "file_path", "label")]
    print("Metadata columns:", list(metadata.columns))
    found = {}
    for dom, cands in DOMAIN_CANDIDATES.items():
        if DOMAIN_COLUMN_OVERRIDES.get(dom):
            found[dom] = DOMAIN_COLUMN_OVERRIDES[dom]
            continue
        match = None
        for cand in cands:                       # exact match first
            for c in cols:
                if c.lower() == cand:
                    match = c
                    break
            if match:
                break
        if match is None:                        # then substring match
            for cand in cands:
                for c in cols:
                    if cand in c.lower() and c not in found.values():
                        match = c
                        break
                if match:
                    break
        found[dom] = match
    print("Detected domain columns:", found)
    missing = [k for k, v in found.items() if v is None]
    if missing:
        print(f"  WARNING: no column found for {missing}. "
              f"Set DOMAIN_COLUMN_OVERRIDES manually if they exist.")
    return found


# ============================================================
# FILE RESOLUTION + RAW LOADING  (same logic as conference builder)
# ============================================================

def resolve_file_path(raw_path, metadata_dir, root_dir, multitask_dir, csi_bench_dir):
    raw = str(raw_path).replace("\\", "/").strip()
    while raw.startswith("../"):
        raw = raw[3:]
    if raw.startswith("./"):
        raw = raw[2:]

    candidates = [os.path.normpath(raw)] if os.path.isabs(raw) else []
    for base in (metadata_dir, root_dir, multitask_dir, csi_bench_dir, "/kaggle/input"):
        candidates.append(os.path.normpath(os.path.join(base, raw)))
    for sub in ("sub_Human_h5/", "sub_Human_mat/"):
        if sub in raw:
            suffix = raw.split(sub, 1)[1]
            candidates.append(os.path.normpath(os.path.join(multitask_dir, sub, suffix)))
            candidates.append(os.path.normpath(os.path.join(csi_bench_dir, "Multitask", sub, suffix)))

    for p in candidates:
        if os.path.exists(p):
            return p

    base = os.path.basename(raw)
    matches = set()
    for search_base in (multitask_dir, csi_bench_dir):
        matches.update(glob.glob(os.path.join(search_base, "**", base), recursive=True))
    if len(matches) == 1:
        return matches.pop()
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous file for '{base}': {sorted(matches)[:5]}")
    raise FileNotFoundError(f"Could not resolve: {raw_path}")


def _pick_h5_key(f):
    keys = list(f.keys())
    for key in ("csi", "data", "CSI", "amplitude"):
        if key in keys:
            return key
    if not keys:
        raise ValueError("Empty HDF5 file")
    return keys[0]


def load_h5(path):
    with h5py.File(path, "r") as f:
        return f[_pick_h5_key(f)][:]


def load_mat(path):
    try:
        import scipy.io as sio
        mat = sio.loadmat(path)
        best, best_size = None, 0
        for k, v in mat.items():
            if not k.startswith("_") and isinstance(v, np.ndarray) and v.size > best_size:
                best, best_size = v, v.size
        if best is not None:
            return best
    except Exception:
        pass
    return load_h5(path)


def load_raw_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".h5", ".hdf5"):
        return load_h5(path)
    if ext == ".mat":
        return load_mat(path)
    if ext == ".npy":
        return np.load(path)
    if ext == ".npz":
        d = np.load(path)
        return d[d.files[0]]
    try:
        return load_h5(path)
    except Exception:
        return np.load(path)


def raw_shape(path):
    """Shape of the raw array, reading only the header for HDF5 files."""
    if os.path.splitext(path)[1].lower() in (".h5", ".hdf5"):
        with h5py.File(path, "r") as f:
            return tuple(f[_pick_h5_key(f)].shape)
    return tuple(np.asarray(load_raw_file(path)).shape)


# ============================================================
# PREPROCESSING  (identical to the conference paper)
# ============================================================

def ckt_shape_from_raw_shape(shape, k_target=TARGET_SUBCARRIERS):
    """Mirror of to_ckt() on shapes only -> (C, K, T) before pad/truncate."""
    if len(shape) == 2:
        a, b = shape
        return (1, a, b) if a <= b else (1, b, a)
    if len(shape) == 3:
        s0, s1, s2 = shape
        if s0 <= 8 and s1 <= k_target * 2:
            return (s0, s1, s2)
        if s2 <= 8 and s0 <= k_target * 2:
            return (s2, s0, s1)
        if s2 <= 8 and s1 <= k_target * 2:
            return (s2, s1, s0)
        if s2 <= 16:
            return (s2, s0, s1)
    return None


def to_ckt(data, k_target):
    data = np.asarray(data)
    if np.iscomplexobj(data):
        data = np.abs(data)
    data = data.astype(np.float32, copy=False)
    if data.ndim == 2:
        a, b = data.shape
        return data[np.newaxis] if a <= b else data.T[np.newaxis]
    if data.ndim == 3:
        s0, s1, s2 = data.shape
        if s0 <= 8 and s1 <= k_target * 2:
            return data
        if s2 <= 8 and s0 <= k_target * 2:
            return np.transpose(data, (2, 0, 1))
        if s2 <= 8 and s1 <= k_target * 2:
            return np.transpose(data, (2, 1, 0))
        if s2 <= 16:
            return np.transpose(data, (2, 0, 1))
    raise ValueError(f"Unexpected CSI shape: {data.shape}")


def pad_or_truncate(x, axis, target):
    n = x.shape[axis]
    if n > target:
        return np.take(x, np.arange(target), axis=axis)
    if n < target:
        pad_shape = list(x.shape)
        pad_shape[axis] = target - n
        return np.concatenate([x, np.zeros(pad_shape, dtype=x.dtype)], axis=axis)
    return x


def preprocess_csi(path, k_target=TARGET_SUBCARRIERS, t_target=TARGET_TIME_LEN):
    x = to_ckt(load_raw_file(path), k_target)
    x = pad_or_truncate(x, 1, k_target)
    x = pad_or_truncate(x, 2, t_target)
    x = (x - x.mean(dtype=np.float32)) / (x.std(dtype=np.float32) + 1e-6)
    return np.ascontiguousarray(x, dtype=np.float32)


# ============================================================
# EXISTING CACHE (reuse)
# ============================================================

def nonzero_mask(data, chunk=512):
    n = data.shape[0]
    mask = np.zeros(n, dtype=bool)
    for s in tqdm(range(0, n, chunk), desc="  scanning for empty samples", leave=False):
        blk = np.asarray(data[s:s + chunk])
        mask[s:s + chunk] = np.abs(blk.reshape(len(blk), -1)).max(axis=1) > 0
    return mask


def index_existing_cache(split_ids, label_mapping, meta_dict):
    """Returns {sample_id: (memmap, row)} for reusable samples, and C."""
    reuse, channels = {}, None
    if not EXISTING_CACHE_ROOT or not os.path.isdir(EXISTING_CACHE_ROOT):
        print("No existing cache found -> everything will be processed from raw.")
        return reuse, channels

    for official, folder in EXISTING_SPLIT_MAP.items():
        if official not in split_ids:
            continue
        sdir = os.path.join(EXISTING_CACHE_ROOT, "normalized_raw_cache", folder)
        meta_path = os.path.join(sdir, "meta.json")
        if not os.path.exists(meta_path):
            print(f"  [{official}] not in existing cache.")
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        ids = split_ids[official]
        if (meta["n"] != len(ids) or meta["target_subcarriers"] != TARGET_SUBCARRIERS
                or meta["target_time_len"] != TARGET_TIME_LEN):
            print(f"  [{official}] cache does not match split file -> not reused.")
            continue

        data = np.memmap(os.path.join(sdir, "raw_normalized.dat"),
                         dtype="float32", mode="r", shape=tuple(meta["shape"]))
        labels = np.load(os.path.join(sdir, "labels.npy"))
        ok = nonzero_mask(data)

        expected = np.array([label_mapping.get(meta_dict[i]["label"], -1) for i in ids])
        mismatch = int(((expected != labels) & ok).sum())
        if mismatch > 0:
            print(f"  [{official}] {mismatch} label mismatches -> cache order differs, NOT reused.")
            continue

        for row, sid in enumerate(ids):
            if ok[row]:
                reuse[sid] = (data, row)
        channels = meta["channels"]
        print(f"  [{official}] reusing {ok.sum()}/{len(ids)} samples "
              f"({(~ok).sum()} empty/failed will be re-processed).")
    return reuse, channels


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    info_path = os.path.join(OUT_DIR, "pool_info.json")

    root = find_task_root()
    metadata_dir = os.path.join(root, "metadata")
    multitask_dir = os.path.dirname(root)
    csi_bench_dir = os.path.dirname(multitask_dir)

    metadata = pd.read_csv(os.path.join(metadata_dir, "sample_metadata.csv"))
    metadata["id"] = metadata["id"].astype(str)
    metadata["file_path"] = metadata["file_path"].astype(str)
    meta_dict = {r["id"]: r for _, r in metadata.iterrows()}

    split_ids = load_all_splits(root)
    if "train_id" not in split_ids:
        raise RuntimeError("splits/train_id.json not found.")

    # Same label mapping as the conference cache (sorted train labels)
    summary_path = os.path.join(EXISTING_CACHE_ROOT or "", "cache_build_summary.json")
    if EXISTING_CACHE_ROOT and os.path.exists(summary_path):
        with open(summary_path) as f:
            label_mapping = json.load(f)["label_mapping"]
    else:
        train_labels = sorted(metadata[metadata["id"].isin(set(split_ids["train_id"]))]["label"].unique())
        label_mapping = {lab: i for i, lab in enumerate(train_labels)}
    print("Label mapping:", label_mapping)

    domain_cols = detect_domain_columns(metadata)

    # Pool = ordered union of all split ids
    pool_ids, seen = [], set()
    for ids in split_ids.values():
        for sid in ids:
            if sid not in seen:
                seen.add(sid)
                pool_ids.append(sid)
    unknown = [s for s in pool_ids if s not in meta_dict]
    if unknown:
        print(f"WARNING: {len(unknown)} split ids missing from metadata -> dropped.")
        pool_ids = [s for s in pool_ids if s in meta_dict]
    pos = {sid: i for i, sid in enumerate(pool_ids)}
    N = len(pool_ids)
    print(f"Pool size: {N} unique samples")

    if os.path.exists(info_path) and not FORCE_REBUILD:
        with open(info_path) as f:
            old = json.load(f)
        if old.get("n") == N:
            print("Pool already built (set FORCE_REBUILD=True to redo).")
            report(OUT_DIR)
            return

    reuse, channels = index_existing_cache(split_ids, label_mapping, meta_dict)

    # Determine C if no cache
    def resolve(sid):
        return resolve_file_path(meta_dict[sid]["file_path"], metadata_dir,
                                 root, multitask_dir, csi_bench_dir)

    if channels is None:
        channels = preprocess_csi(resolve(pool_ids[0])).shape[0]
    shape = (N, channels, TARGET_SUBCARRIERS, TARGET_TIME_LEN)
    print("Pool shape:", shape)

    pool = np.memmap(os.path.join(OUT_DIR, "pool.dat"), dtype="float32", mode="w+", shape=shape)
    labels = np.full(N, -1, dtype=np.int64)
    valid = np.zeros(N, dtype=bool)

    # 1) copy reusable samples
    for sid in tqdm(pool_ids, desc="Copying cached samples"):
        if sid in reuse:
            src, row = reuse[sid]
            i = pos[sid]
            pool[i] = src[row]
            valid[i] = True

    # 2) process the rest from raw
    todo = [sid for sid in pool_ids if sid not in reuse]
    print(f"Processing {len(todo)} samples from raw files ...")
    errors = []

    def work(sid):
        try:
            x = preprocess_csi(resolve(sid))
            if x.shape[0] != channels:
                raise ValueError(f"channel mismatch {x.shape[0]} != {channels}")
            return sid, x, None
        except Exception as e:
            return sid, None, str(e)

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
        for sid, x, err in tqdm(ex.map(work, todo), total=len(todo), desc="Raw preprocessing"):
            if err is not None:
                errors.append((sid, err))
                continue
            pool[pos[sid]] = x
            valid[pos[sid]] = True
    pool.flush()

    # labels (invalid label names -> invalid sample)
    for sid in pool_ids:
        i = pos[sid]
        lab = label_mapping.get(meta_dict[sid]["label"], -1)
        labels[i] = lab if valid[i] else -1
        if lab < 0:
            valid[i] = False

    if errors:
        print(f"WARNING: {len(errors)} samples failed (marked invalid). First few:")
        for sid, e in errors[:5]:
            print("  ", sid, e)

    # 3) original subcarrier / time lengths (for frequency-alignment analysis)
    orig_k = np.full(N, -1, dtype=np.int64)
    orig_t = np.full(N, -1, dtype=np.int64)
    if RECORD_ORIGINAL_SHAPE:
        def shp(sid):
            try:
                return sid, ckt_shape_from_raw_shape(raw_shape(resolve(sid)))
            except Exception:
                return sid, None
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
            for sid, s in tqdm(ex.map(shp, pool_ids), total=N, desc="Reading raw shapes"):
                if s is not None:
                    orig_k[pos[sid]], orig_t[pos[sid]] = s[1], s[2]

    # 4) per-sample table
    rows = metadata.drop_duplicates("id").set_index("id").loc[pool_ids].reset_index()
    rows.insert(0, "pool_index", np.arange(N))
    rows["label_idx"] = labels
    rows["valid"] = valid
    for dom, col in domain_cols.items():
        rows[f"dom_{dom}"] = rows[col].astype(str) if col else "NA"
    rows["orig_K"] = orig_k
    rows["orig_T"] = orig_t
    rows.to_csv(os.path.join(OUT_DIR, "samples.csv"), index=False)

    np.save(os.path.join(OUT_DIR, "labels.npy"), labels)
    np.save(os.path.join(OUT_DIR, "valid.npy"), valid)

    info = {
        "n": N,
        "shape": list(shape),
        "channels": channels,
        "target_subcarriers": TARGET_SUBCARRIERS,
        "target_time_len": TARGET_TIME_LEN,
        "normalization": "per-sample z-score",
        "label_mapping": label_mapping,
        "domain_columns": domain_cols,
        "splits": {name: [pos[s] for s in ids if s in pos] for name, ids in split_ids.items()},
        "n_failed": len(errors),
        "raw_task_root": root,
    }
    with open(info_path, "w") as f:
        json.dump(info, f)

    del pool
    gc.collect()
    print("\nSaved pool to", OUT_DIR)
    report(OUT_DIR)


# ============================================================
# LEAKAGE / DOMAIN REPORT
# ============================================================

def report(out_dir):
    with open(os.path.join(out_dir, "pool_info.json")) as f:
        info = json.load(f)
    df = pd.read_csv(os.path.join(out_dir, "samples.csv"), low_memory=False)
    dom_cols = [c for c in df.columns if c.startswith("dom_")]
    splits = info["splits"]
    train = df.iloc[splits["train_id"]]
    train_ids = set(train["id"].astype(str))

    print("\n" + "=" * 90)
    print("SPLIT / DOMAIN REPORT")
    print("=" * 90)
    for name, idx in splits.items():
        s = df.iloc[idx]
        line = f"{name:<28s} n={len(s):>6d} valid={int(s['valid'].sum()):>6d}"
        for c in dom_cols:
            line += f" | {c[4:]}={s[c].nunique()}"
        print(line)
        print("   classes:", s[s["valid"]]["label"].value_counts().to_dict())
        if name != "train_id":
            overlap_ids = len(set(s["id"].astype(str)) & train_ids)
            print(f"   id overlap with train: {overlap_ids}")
            for c in dom_cols:
                seen = s[c].isin(set(train[c])).mean() * 100
                print(f"   {c[4:]:<12s}: {seen:5.1f}% of samples have a value seen in train")

    if "dom_device" in df.columns and (df["orig_K"] >= 0).any():
        print("\nOriginal subcarrier count per device (rows=device, cols=orig_K):")
        print(pd.crosstab(df["dom_device"], df["orig_K"]).to_string())
        print("-> If devices have different K, 'subcarrier index k' is NOT the same "
              "frequency across devices. Handle this before cross-device claims.")


if __name__ == "__main__":
    main()