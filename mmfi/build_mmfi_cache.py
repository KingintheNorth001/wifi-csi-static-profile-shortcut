"""Build the MM-Fi WiFi-CSI frame cache used by mmfi_data.py.

usage:  python mmfi/build_mmfi_cache.py <MM-Fi root folder> [--out data/mmfi_cache] [--workers 8]

Reads every <E>/<S>/<A>/wifi-csi/frameNNN.mat (any folder depth, e.g. MMFi/E01/E01/S01/A01) together with the
sequence's ground_truth.npy (its length = number of frames), and writes
    csi.npy    float32 [N, 3, 114, 10]   'CSIamp' of every frame (3 antennas, 114 subcarriers, 10 packets)
    meta.npz   env, subj, act, frame (1-based), valid (False = missing / empty / unreadable .mat)
    DONE       small JSON summary
Frame handling follows the official MM-Fi reader: inf -> NaN, NaN -> mean of that packet's finite values
(whole packet missing: frame mean), empty files skipped. No min-max here; mmfi_data.py z-scores each window.
Sequences are ordered by (environment, subject, action), frames in time order. About 4.4 GB for all 320,760 frames.
"""
import argparse, glob, io, json, os, re, sys, time
from pathlib import PurePath
import numpy as np

N_LINK, N_SC, N_PKT = 3, 114, 10
MODALITY_DIRS = ("wifi-csi", "rgb", "infra1", "infra2", "depth", "lidar", "mmwave")


def mat_vars(path):
    """variables of a .mat file: v5 via scipy, v7.3 via h5py (MATLAB axis order)."""
    try:
        from scipy import io as sio
        m = sio.loadmat(path)
        return {k: v for k, v in m.items() if not k.startswith("__")}
    except (NotImplementedError, ValueError):
        import h5py
        with h5py.File(path, "r") as f:
            return {k: np.asarray(f[k][()]).T for k in f.keys() if isinstance(f[k], h5py.Dataset)}


def read_csi(path):
    v = mat_vars(path)
    k = next((k for k in ("CSIamp", "csi_amp", "CSI_amp") if k in v), None)
    if k is None:
        raise KeyError(f"no CSIamp in {path}: variables {sorted(v)}")
    a = np.array(v[k], dtype=np.float64)
    if np.iscomplexobj(a):
        a = np.abs(a)
    if a.shape != (N_LINK, N_SC, N_PKT):
        raise ValueError(f"CSIamp shape {a.shape} in {path}, expected {(N_LINK, N_SC, N_PKT)}")
    a[np.isinf(a)] = np.nan
    if np.isnan(a).any():
        for i in range(N_PKT):
            col = a[:, :, i]
            bad = np.isnan(col)
            if bad.any() and (~bad).any():
                col[bad] = col[~bad].mean()
        if np.isnan(a).any():
            a[np.isnan(a)] = np.nanmean(a) if (~np.isnan(a)).any() else 0.0
    return a.astype(np.float32)


def last_match(parts, pat):
    m = [p for p in parts if re.fullmatch(pat, p)]
    return m[-1] if m else None


def discover(root):
    seqs, seen = [], {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if "wifi-csi" in dirnames and "ground_truth.npy" in filenames:
            parts = PurePath(dirpath).parts
            e, s, a = last_match(parts, r"E\d\d"), last_match(parts, r"S\d\d"), last_match(parts, r"A\d\d")
            if e and s and a:
                if (s, a) in seen:
                    print(f"duplicate {s}/{a}: {dirpath} (keeping {seen[(s, a)]})")
                else:
                    seen[(s, a)] = dirpath
                    seqs.append(dict(env=e, subj=s, act=a, dir=dirpath))
        dirnames[:] = [d for d in dirnames if d not in MODALITY_DIRS and not d.startswith(".")]
    return sorted(seqs, key=lambda q: (q["env"], q["subj"], q["act"]))


def n_frames(seq):
    return len(np.load(os.path.join(seq["dir"], "ground_truth.npy"), mmap_mode="r"))


def seq_job(args):
    k, seq, n = args
    csi = np.zeros((n, N_LINK, N_SC, N_PKT), np.float32)
    valid = np.zeros(n, bool)
    nfail = 0
    for i in range(n):
        p = os.path.join(seq["dir"], "wifi-csi", f"frame{i + 1:03d}.mat")
        if not os.path.isfile(p) or os.path.getsize(p) == 0:      # official reader skips empty files
            continue
        try:
            csi[i] = read_csi(p)
            valid[i] = True
        except Exception:
            nfail += 1
    return k, csi, valid, nfail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="MM-Fi dataset folder (holds E01..E04)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "data", "mmfi_cache"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    if os.path.isfile(os.path.join(a.out, "DONE")):
        sys.exit(f"cache already built: {a.out}")
    seqs = discover(a.root)
    if not seqs:
        sys.exit(f"no <E>/<S>/<A>/wifi-csi + ground_truth.npy under {a.root}")
    lens = [n_frames(q) for q in seqs]
    offs = np.concatenate([[0], np.cumsum(lens)])
    N = int(offs[-1])
    print(f"{len(seqs)} sequences, {N} frames -> {a.out} ({N * N_LINK * N_SC * N_PKT * 4 / 2 ** 30:.1f} GB)")
    os.makedirs(a.out, exist_ok=True)
    csi = np.lib.format.open_memmap(os.path.join(a.out, "csi.npy"), mode="w+", dtype=np.float32,
                                    shape=(N, N_LINK, N_SC, N_PKT))
    valid = np.zeros(N, bool)
    jobs = [(k, q, n) for k, (q, n) in enumerate(zip(seqs, lens))]
    t0, fails = time.time(), 0

    def take(res):
        nonlocal fails
        k, c, v, nf = res
        csi[offs[k]:offs[k + 1]], valid[offs[k]:offs[k + 1]] = c, v
        fails += nf

    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for j, res in enumerate(pool.imap_unordered(seq_job, jobs, chunksize=1)):
                take(res)
                if (j + 1) % 50 == 0 or j + 1 == len(jobs):
                    print(f"  {j + 1}/{len(jobs)} sequences ({(time.time() - t0) / 60:.1f} min)", flush=True)
    else:
        for job in jobs:
            take(seq_job(job))
    csi.flush()
    np.savez(os.path.join(a.out, "meta.npz"),
             env=np.concatenate([[q["env"]] * n for q, n in zip(seqs, lens)]),
             subj=np.concatenate([[q["subj"]] * n for q, n in zip(seqs, lens)]),
             act=np.concatenate([[q["act"]] * n for q, n in zip(seqs, lens)]),
             frame=np.concatenate([np.arange(1, n + 1) for n in lens]).astype(np.int32),
             valid=valid)
    with open(os.path.join(a.out, "DONE"), "w") as f:
        json.dump(dict(frames=N, valid=int(valid.sum()), sequences=len(seqs), unreadable=fails), f)
    print(f"done in {(time.time() - t0) / 60:.1f} min | valid frames {valid.sum()}/{N} | unreadable files {fails}")


if __name__ == "__main__":
    main()
