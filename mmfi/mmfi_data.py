"""MM-Fi WiFi-CSI HAR data layer: a virtual CSI-Bench pool that reads windows straight from the rfpose cache.

The CSI-Bench experiment scripts read
    info   = pool_info.json          (shape, label_mapping, splits)
    data   = np.memmap(pool.dat)     [N, C, K, T], each sample globally z-scored
    labels = labels.npy, valid = valid.npy, samples.csv (dom_user / dom_environment / dom_device)
This module writes the small files (index only, a few MB) for each official MM-Fi setting and provides
`open_pool()`, a drop-in replacement for the memmap that cuts windows out of
    <MMFI_CACHE>/csi.npy   float32 (320760, 3, 114, 10) raw CSIamp
so no 7 GB copy of the data is made.

Window = 50 consecutive frames of one sequence = 500 packets (~5 s at ~100 packets/s), stride 25 frames
(250 packets) -> 10 windows per 297-frame sequence (last 22 frames unused), [C, K, T] = [3, 114, 500].
Each window is z-scored over the whole [C, K, T] tensor, exactly like the CSI-Bench pool.

Splits (sequence level; all windows of a sequence are in exactly one split), one pool view per setting:
    s1  official random split  -> official test named  test_s1_random   (seen subjects + rooms)
    s2  official cross-subject -> official test named  test_cross_user  (S05 S10 ... S40)
    s3  official cross-env     -> official test named  test_cross_env   (E04 = S31-S40, also unseen subjects)
    The setting's training sequences are split 70/15/15 (stratified by action, seed 0) into
    train_id / val_id / test_id, so every model also has an in-distribution test.

Usage:  python mmfi_data.py build          (writes the index for s1, s2, s3, t1 + leakage report)
        MMFI_SETTING=s2 python experiments/<script>.py   (scripts call pool_dir() / open_pool() / out_dir())
"""
import csv, json, os, subprocess, sys
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.environ.get("MMFI_CACHE", os.path.join(_REPO, "data", "mmfi_cache"))   # from build_mmfi_cache.py
INDEX_ROOT = os.environ.get("MMFI_INDEX", os.path.join(_REPO, "data", "mmfi_index"))
RUNS_ROOT = os.environ.get("MMFI_RUNS", os.path.join(_REPO, "runs", "mmfi"))
SETTINGS = ["s1", "s2", "s3"]
OFFICIAL_TEST = {"s1": "test_s1_random", "s2": "test_cross_user", "s3": "test_cross_env"}
# every script gets this list; it only uses the splits that exist in the current setting
TEST_SPLITS = ["test_id", "test_s1_random", "test_cross_user", "test_cross_env"]

N_FR, N_LINK, N_SC, N_PKT = 297, 3, 114, 10
WIN_FRAMES, STRIDE_FRAMES = 50, 25                  # 500 packets, stride 250 packets
T = WIN_FRAMES * N_PKT
SPLIT_FRACS = (0.70, 0.15, 0.15)                    # train_id / val_id / test_id of the training sequences
SPLIT_SEED = 0

ACTIONS = [f"A{i:02d}" for i in range(1, 28)]
SUBJECTS = [f"S{i:02d}" for i in range(1, 41)]
S2_TEST = ["S05", "S10", "S15", "S20", "S25", "S30", "S35", "S40"]   # official cross_subject_split
# official MM-Fi action names (P1 daily A02-05,A13,14,17-23,27; P2 rehabilitation others)
ACTION_NAMES = {
    "A01": "stretching_relaxing", "A02": "chest_expansion_h", "A03": "chest_expansion_v", "A04": "twist_left",
    "A05": "twist_right", "A06": "mark_time", "A07": "limb_extension_left", "A08": "limb_extension_right",
    "A09": "lunge_toward_left_front", "A10": "lunge_toward_right_front", "A11": "limb_extension_both",
    "A12": "squat", "A13": "raising_left_hand", "A14": "raising_right_hand", "A15": "lunge_toward_left_side",
    "A16": "lunge_toward_right_side", "A17": "waving_left_hand", "A18": "waving_right_hand",
    "A19": "picking_up_things", "A20": "throwing_toward_left", "A21": "throwing_toward_right",
    "A22": "kicking_toward_left", "A23": "kicking_toward_right", "A24": "body_extension_left",
    "A25": "body_extension_right", "A26": "jumping_up", "A27": "bowing",
}


DIAG_SETTINGS = ["t1"]                               # diagnostic views (not part of the official queue)
OFFICIAL_TEST["t1"] = "test_cross_env"


def setting():
    s = os.environ.get("MMFI_SETTING", "s1").lower()
    if s not in SETTINGS + DIAG_SETTINGS:
        sys.exit(f"MMFI_SETTING={s!r}: use s1 | s2 | s3 (or diagnostic t1)")
    return s


def pool_dir(s=None):
    p = os.path.join(INDEX_ROOT, s or setting())
    if not os.path.exists(os.path.join(p, "pool_info.json")):
        sys.exit(f"{p}\\pool_info.json missing - run: python mmfi_data.py build")
    return p


def out_dir(name, s=None):
    p = os.path.join(RUNS_ROOT, s or setting(), name)
    os.makedirs(p, exist_ok=True)
    return p


# ----------------------------------------------------------------------------------------------------------
# virtual pool
# ----------------------------------------------------------------------------------------------------------
class MMFiWindows:
    """Behaves like the CSI-Bench pool memmap: .shape, len(), data[j], data[array] -> float32 [.., C, K, T]."""

    def __init__(self, cache_dir, win_seq, win_f0, normalize=True):
        self.cache_path = os.path.join(cache_dir, "csi.npy")
        self.win_seq, self.win_f0 = np.asarray(win_seq, np.int64), np.asarray(win_f0, np.int64)
        self.normalize = normalize
        self.shape = (len(self.win_seq), N_LINK, N_SC, T)
        self.dtype = np.dtype("float32")
        self._a = None
        # preload: build every window once in RAM (7.4 GB, ~30 s) -> data[j] is a plain memory copy.
        # Values are identical to the on-the-fly path (same _one code). MMFI_PRELOAD=0 disables it.
        self.preload = os.environ.get("MMFI_PRELOAD", "1") == "1"
        self._ram = None

    def _arr(self):
        if self._a is None:
            self._a = np.load(self.cache_path, mmap_mode="r")
        return self._a

    def _build_ram(self):
        import time
        t0 = time.time()
        self._a = np.load(self.cache_path)                         # whole cache in RAM (4.4 GB) while building
        ram = np.empty(self.shape, np.float32)
        for j in range(len(self.win_seq)):
            ram[j] = self._one(j)
        self._a, self._ram = None, ram
        print(f"[mmfi_data] {len(ram)} windows built in RAM ({ram.nbytes / 2**30:.1f} GB) in {time.time() - t0:.0f} s",
              flush=True)

    def __getstate__(self):                       # DataLoader workers re-open the mmap instead of copying it
        d = dict(self.__dict__); d["_a"] = None; d["_ram"] = None
        return d

    def __len__(self):
        return self.shape[0]

    def _get(self, j):
        if self.preload:
            if self._ram is None:
                self._build_ram()
            return self._ram[j].copy()
        return self._one(j)

    def _one(self, j):
        r = int(self.win_seq[j]) * N_FR + int(self.win_f0[j])
        x = np.asarray(self._arr()[r:r + WIN_FRAMES], dtype=np.float32)          # (50, 3, 114, 10)
        x = x.transpose(1, 2, 0, 3).reshape(N_LINK, N_SC, T)                       # time-ordered packets
        if self.normalize:
            x = (x - x.mean(dtype=np.float32)) / (x.std(dtype=np.float32) + 1e-6)
        return np.ascontiguousarray(x, dtype=np.float32)

    def __getitem__(self, j):
        if isinstance(j, (int, np.integer)):
            return self._get(int(j))
        if isinstance(j, slice):
            j = range(*j.indices(len(self)))
        return np.stack([self._get(int(i)) for i in np.asarray(list(j) if isinstance(j, range) else j).ravel()])


def open_pool(pool, normalize=True):
    """drop-in for np.memmap(os.path.join(pool, 'pool.dat'), ...)."""
    with open(os.path.join(pool, "pool_info.json")) as f:
        info = json.load(f)
    w = np.load(os.path.join(pool, "windows.npz"))
    return MMFiWindows(info.get("cache_dir", CACHE_DIR), w["seq"], w["f0"], normalize)


def window_sequences(pool):
    """window index -> sequence id string (for sequence-level evaluation)."""
    w = np.load(os.path.join(pool, "windows.npz"))
    return w["seq_id"]


# ----------------------------------------------------------------------------------------------------------
# index builder
# ----------------------------------------------------------------------------------------------------------
def official_s1_test_pairs(seed=0):
    """official MM-Fi decode_config random_split (P3): per action np.random.seed(rs); permutation of the 40
    subjects; last 20% are the test subjects of that action; rs += 1 per action."""
    pairs, rs = set(), seed
    for a in ACTIONS:
        idx = np.random.RandomState(rs).permutation(len(SUBJECTS))
        for i in idx[int(np.floor(0.8 * len(SUBJECTS))):]:
            pairs.add((SUBJECTS[i], a))
        rs += 1
    return pairs


def strat_split(ids, act, fracs, rng):
    parts = [[] for _ in fracs]
    for a in sorted(set(act[ids])):
        x = rng.permutation(ids[act[ids] == a])
        cuts = np.round(np.cumsum(fracs)[:-1] * len(x)).astype(int)
        for p, ch in zip(parts, np.split(x, cuts)):
            p.extend(ch.tolist())
    return [np.array(sorted(p), np.int64) for p in parts]


def build():
    meta = np.load(os.path.join(CACHE_DIR, "meta.npz"))
    x = np.load(os.path.join(CACHE_DIR, "csi.npy"), mmap_mode="r")
    N = x.shape[0]
    assert x.shape[1:] == (N_LINK, N_SC, N_PKT) and N % N_FR == 0, x.shape
    S = N // N_FR
    assert (meta["frame"].reshape(S, N_FR) == np.arange(1, N_FR + 1)).all(), "cache not in sequence order"
    for k in ("env", "subj", "act"):
        v = meta[k].reshape(S, N_FR)
        assert (v == v[:, :1]).all(), k
    s_env, s_subj, s_act = (meta[k][::N_FR].astype(str) for k in ("env", "subj", "act"))
    assert len(set(zip(s_env, s_subj, s_act))) == S == 1080

    starts = np.arange(0, N_FR - WIN_FRAMES + 1, STRIDE_FRAMES)                  # 0, 25, ..., 225
    win_seq = np.repeat(np.arange(S), len(starts))
    win_f0 = np.tile(starts, S)
    W = len(win_seq)
    lab_map = {a: i for i, a in enumerate(ACTIONS)}
    labels = np.array([lab_map[s_act[s]] for s in win_seq], np.int64)
    seq_id = np.array([f"{s_env[s]}_{s_subj[s]}_{s_act[s]}" for s in win_seq])
    print(f"[index] {S} sequences x {len(starts)} windows (T={T} packets, stride {STRIDE_FRAMES * N_PKT}) = {W}")

    s1_pairs = official_s1_test_pairs(0)
    test_mask = {"s1": np.array([(s_subj[s], s_act[s]) in s1_pairs for s in range(S)]),
                 "s2": np.isin(s_subj, S2_TEST),
                 "s3": s_env == "E04"}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = None
    report, all_ok = [], True
    for st in SETTINGS:
        rng = np.random.RandomState(SPLIT_SEED)
        seqs = np.arange(S)
        te = seqs[test_mask[st]]
        tr, va, ti = strat_split(seqs[~test_mask[st]], s_act, SPLIT_FRACS, rng)
        seq_split = {"train_id": tr, "val_id": va, "test_id": ti, OFFICIAL_TEST[st]: te}
        win_of = lambda ss: np.where(np.isin(win_seq, ss))[0].tolist()
        splits = {k: win_of(v) for k, v in seq_split.items()}

        # leakage report
        allseq = np.concatenate(list(seq_split.values()))
        overlap = len(allseq) - len(set(allseq.tolist()))
        seen = np.concatenate([tr, va])
        ok = overlap == 0 and len(allseq) == S
        report.append(f"[{st}] sequences {len(allseq)}/{S}, overlap between splits {overlap}")
        for k, v in seq_split.items():
            u, e = set(s_subj[v]), set(s_env[v])
            report.append(f"  {k:16s} seqs {len(v):4d} windows {len(splits[k]):6d} | subjects {len(u):2d} "
                          f"(seen in train/val {len(u & set(s_subj[seen])):2d}) | rooms {sorted(e)} "
                          f"(seen {len(e & set(s_env[seen]))}) | classes {len(set(s_act[v]))}")
        if st == "s2":
            leak = set(s_subj[te]) & set(s_subj[seen]); ok &= not leak
            report.append(f"  unseen check: test subjects in train/val: {sorted(leak) or 'none (OK)'}")
        if st == "s3":
            leak = (set(s_env[te]) & set(s_env[seen])) | (set(s_subj[te]) & set(s_subj[seen])); ok &= not leak
            report.append(f"  unseen check: test rooms/subjects in train/val: {sorted(leak) or 'none (OK)'}")
        if st == "s1":
            leak = set(zip(s_subj[te], s_act[te])) & set(zip(s_subj[seen], s_act[seen])); ok &= not leak
            report.append(f"  unseen check: test (subject, action) pairs in train/val: {len(leak) or 'none (OK)'}")
        all_ok &= ok

        d = os.path.join(INDEX_ROOT, st)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "labels.npy"), labels)
        np.save(os.path.join(d, "valid.npy"), np.ones(W, bool))
        np.savez(os.path.join(d, "windows.npz"), seq=win_seq, f0=win_f0, seq_id=seq_id)
        with open(os.path.join(d, "samples.csv"), "w", newline="") as f:
            cw = csv.writer(f)
            cw.writerow(["pool_index", "sequence_id", "label", "valid", "dom_user", "dom_environment", "dom_device",
                         "activity", "action_name", "frame_start", "window_start"])
            for j in range(W):
                s = win_seq[j]
                cw.writerow([j, seq_id[j], labels[j], 1, s_subj[s], s_env[s], "mmfi_rx", s_act[s],
                             ACTION_NAMES[s_act[s]], int(win_f0[j]) + 1, int(win_f0[j]) * N_PKT])
        info = dict(
            dataset="MM-Fi WiFi CSI amplitude (HAR, protocol P3, 27 actions)", setting=st,
            official_test=OFFICIAL_TEST[st], shape=[W, N_LINK, N_SC, T], dtype="float32",
            label_mapping=lab_map, action_names=ACTION_NAMES, splits=splits,
            domain_columns=["dom_user", "dom_environment", "dom_device"], cache_dir=CACHE_DIR,
            normalization="per-sample (window) z-score over [C,K,T], eps 1e-6",
            window=dict(frames=WIN_FRAMES, packets=T, stride_frames=STRIDE_FRAMES, stride_packets=STRIDE_FRAMES * N_PKT,
                        approx_seconds=T / 100.0, windows_per_sequence=len(starts)),
            split_protocol=dict(official="MM-Fi decode_config (s1 random per action seed 0; s2 test " + " ".join(S2_TEST) +
                                "; s3 train E01-E03 test E04)", id_fracs=SPLIT_FRACS, id_seed=SPLIT_SEED,
                                stratified_by="action", unit="sequence"),
            bad_values="raw -inf (log 0) replaced by packet mean in the cache (official loader), ~0.001% of values",
            notes="Subjects are nested in rooms: E01=S01-10, E02=S11-20, E03=S21-30, E04=S31-40.",
            git_commit=commit, leakage="PASS" if ok else "FAIL")
        with open(os.path.join(d, "pool_info.json"), "w") as f:
            json.dump(info, f, indent=1)
    report.append(f"[leakage] {'PASS' if all_ok else 'FAIL'}")
    print("\n".join(report))
    with open(os.path.join(INDEX_ROOT, "leakage_report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    return all_ok


def build_temporal():
    """Diagnostic view t1 = within-recording temporal split (CSI-Bench-like 'ID': same recording, later in time).
    Recordings of E01-E03 that are NOT official S1 test pairs ('R_tr'):
        train_id  windows starting at frames   0..100 (frames   1-150)
        val_id    window  starting at frame  150      (frames 151-200)    no overlap with train
        test_id   windows starting at frames 200, 225 (frames 201-275)    no overlap with train
    test_s1_random : all windows of the E01-E03 recordings that ARE official S1 test pairs
                     (seen subjects + room, unseen subject-action recording)
    test_cross_env : all windows of E04 (unseen room + subjects)
    Same windows / labels / domains as s1-s3; only pool_info.json splits differ."""
    src = os.path.join(INDEX_ROOT, "s1")
    w = np.load(os.path.join(src, "windows.npz"))
    win_seq, win_f0 = w["seq"], w["f0"]
    meta = np.load(os.path.join(CACHE_DIR, "meta.npz"))
    s_env, s_subj, s_act = (meta[k][::N_FR].astype(str) for k in ("env", "subj", "act"))
    pairs = official_s1_test_pairs(0)
    is_pair = np.array([(s_subj[s], s_act[s]) in pairs for s in range(len(s_env))])
    seen_room = s_env != "E04"
    r_tr, r_ho = seen_room & ~is_pair, seen_room & is_pair
    ws, wr = r_tr[win_seq], np.arange(len(win_seq))
    splits = {"train_id": wr[ws & (win_f0 <= 100)].tolist(),
              "val_id": wr[ws & (win_f0 == 150)].tolist(),
              "test_id": wr[ws & (win_f0 >= 200)].tolist(),
              "test_s1_random": wr[r_ho[win_seq]].tolist(),
              "test_cross_env": wr[~seen_room[win_seq]].tolist()}
    # overlap check: train frames [f0, f0+50) never intersect val/test frames of the same recording
    assert max(win_f0[splits["train_id"]]) + WIN_FRAMES <= min(win_f0[splits["val_id"]])
    allw = sum(len(v) for v in splits.values()); assert allw == len(set(sum(splits.values(), [])))
    d = os.path.join(INDEX_ROOT, "t1")
    os.makedirs(d, exist_ok=True)
    import shutil
    for f in ("labels.npy", "valid.npy", "windows.npz", "samples.csv"):
        shutil.copy(os.path.join(src, f), os.path.join(d, f))
    info = json.load(open(os.path.join(src, "pool_info.json")))
    info.update(setting="t1", official_test="test_cross_env", splits=splits,
                split_protocol=dict(kind="DIAGNOSTIC within-recording temporal split", doc=build_temporal.__doc__))
    json.dump(info, open(os.path.join(d, "pool_info.json"), "w"), indent=1)
    for k, v in splits.items():
        sq = set(win_seq[v].tolist())
        print(f"  [t1] {k:16s} windows {len(v):5d} recordings {len(sq):4d} rooms {sorted(set(s_env[list(sq)]))}")


def selftest():
    """window from the virtual pool == the same packets read straight from the cache, z-scored."""
    p = pool_dir("s1")
    d = open_pool(p)
    raw = np.load(os.path.join(CACHE_DIR, "csi.npy"), mmap_mode="r")
    j = 1234
    s, f0 = int(d.win_seq[j]), int(d.win_f0[j])
    ref = np.concatenate([raw[s * N_FR + f0 + i] for i in range(WIN_FRAMES)], axis=2)   # concat packets in time
    ref = (ref - ref.mean()) / (ref.std() + 1e-6)
    assert np.allclose(d[j], ref, atol=1e-4), "window mismatch"
    assert d[np.array([j, j + 1])].shape == (2, N_LINK, N_SC, T)
    assert abs(float(d[j].mean())) < 1e-4 and abs(float(d[j].std()) - 1) < 1e-3
    print("[selftest] OK: shape", d.shape, "| window", j, "= seq", s, "frames", f0 + 1, "-", f0 + WIN_FRAMES)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        ok = build()
        build_temporal()          # diagnostic view t1 (within-recording temporal split)
        selftest()
        sys.exit(0 if ok else 1)
    selftest()
