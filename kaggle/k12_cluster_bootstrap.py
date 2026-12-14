"""k12 - cluster bootstrap over recording conditions for saved CSI-Bench predictions (CPU only, no training).

Why. The paper's paired bootstrap (k05) and Welch tests treat windows as independent. Windows of one recording
condition (same user, activity, environment, device) are correlated, so those intervals are too narrow. k12
re-computes every interval by resampling whole clusters, at three levels:
    window      each window is its own cluster (= the old bootstrap; for comparison)
    recording   condition | session // 1000   (1,745 recordings, decoded in k11/k11b)
    condition   sample id without its trailing number = user|activity|env|device   (591 conditions, as k08/k09/k11)
    context     user|env|device (coarsest; activity varies inside)
Two models are compared PAIRED: every bootstrap replicate uses the same clusters for both. With several seeds the
statistic of a replicate is the mean over seeds (seeds share the test windows, so they share the clusters).

Inputs (attach on Kaggle):
  1. the CSI-Bench pool output used by k06-k11 (pool_info.json, labels.npy, valid.npy, samples.csv);
  2. a small dataset with the local folder kaggle/results/{input_ablation_k06,sp_debias_k07,official_pipeline_scz,
     official_pipeline_scz_lrfix}/preds (about 1.2 MB; keep the folder names);
  3. optional: the raw CSI-Bench dataset (Multitask/HumanActivityRecognition/splits/*.json). Only needed if the k05
     predictions turn out not to follow the pool's split order (k12 checks the labels and says so).

Statistics (all for weighted-F1 and macro-F1, B = 2000):
  - comparisons: k06 every input vs sc_z (3 seeds), k07 every arm vs sc_z (seed 42), k05 official_z vs sc_z for
    ResNet-18 / ViT / Transformer (quirk and LR-fixed runs, seed 42); per split and OOD3 (= mean of cross-device,
    cross-env, cross-user; each split resampled on its own clusters).
  - SPSI on the official test_id = F1(static_only) / F1(global_z), k06, 3 seeds.
  Each row: point estimate, 95% percentile CI, two-sided bootstrap p (2 x share of replicates on the other side of
  0, or of 1 for SPSI), number of clusters, and CI width relative to the window bootstrap.

Output: /kaggle/working/cluster_bootstrap_k12/{bootstrap.csv, summary.md, order_check.txt, decoded_recordings.csv}
        decoded_recordings.csv = id, split, condition, session N, recording N // 1000, segment N % 1000 (for release)
Runtime: a few minutes on CPU (bootstrap works on per-cluster confusion matrices).
"""
import glob, json, os, re
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================
POOL_DIR = None                        # None = search /kaggle/input and /kaggle/working for pool_info.json
PREDS_ROOT = None                      # None = search for a folder that contains input_ablation_k06/preds
RAW_SPLITS_DIR = None                  # None = search for .../HumanActivityRecognition/splits (optional)
OUT_DIR = "/kaggle/working/cluster_bootstrap_k12"
B = 2000
SEED = 0
LEVELS = ["window", "recording", "condition", "context"]
RECORDING_DIVISOR = 1000               # k11b: session number = recording * 1000 + segment
NC = 5
OOD = ["test_cross_device", "test_cross_env", "test_cross_user"]
SPLITS = ["test_id"] + OOD


# ============================================================
# DATA
# ============================================================
def find_dir(patterns, test):
    if isinstance(patterns, str):
        patterns = [patterns]
    for base in ("/kaggle/input", "/kaggle/working", os.getcwd()):
        for pat in patterns:
            for h in sorted(glob.glob(os.path.join(base, "**", pat), recursive=True)):
                if test(h):
                    return h
    return None


def load_meta():
    pool = POOL_DIR or os.path.dirname(find_dir("pool_info.json", os.path.isfile) or "")
    if not pool or not os.path.exists(os.path.join(pool, "samples.csv")):
        raise FileNotFoundError("pool with pool_info.json + samples.csv not found: attach the k06-k11 pool output.")
    info = json.load(open(os.path.join(pool, "pool_info.json")))
    labels = np.load(os.path.join(pool, "labels.npy"))
    valid = np.load(os.path.join(pool, "valid.npy"))
    meta = pd.read_csv(os.path.join(pool, "samples.csv"), low_memory=False)
    sp = {k: np.array(v, dtype=np.int64) for k, v in info["splits"].items()}
    sp = {k: v[valid[v]] for k, v in sp.items()}
    cond = meta["id"].astype(str).str.replace(r"[_\-\.]?[A-Za-z]{0,4}\d+$", "", regex=True).values
    N = None
    for src, rx in (("session", r"^(\d+)$"), ("file_path", r"session_(\d+)"), ("id", r"(\d+)$")):
        if src in meta.columns:
            v = meta[src].astype(str).str.extract(rx)[0]
            if v.notna().all():
                N = v.astype(np.int64).values
                print(f"session number from column '{src}'")
                break
    rec = pd.Series(cond).astype(str).values + "|" + (N // RECORDING_DIVISOR).astype(str)
    ctx = (meta["dom_user"].astype(str) + "|" + meta["dom_environment"].astype(str) + "|"
           + meta["dom_device"].astype(str)).values
    keys = {"window": np.arange(len(meta)).astype(str), "recording": rec, "condition": cond, "context": ctx}
    print(f"pool {pool}: {len(meta)} samples; conditions {len(set(cond))}, recordings {len(set(rec))}, "
          f"contexts {len(set(ctx))}")
    # decoded metadata for release (review point 1): one row per window
    split_of = np.full(len(meta), "", dtype=object)
    for k, v in sp.items():
        split_of[v] = k
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(dict(id=meta["id"].astype(str), split=split_of, condition=cond, session=N,
                      recording=N // RECORDING_DIVISOR, segment=N % RECORDING_DIVISOR,
                      recording_key=rec)).to_csv(os.path.join(OUT_DIR, "decoded_recordings.csv"), index=False)
    return pool, meta, labels, sp, keys


def raw_order(meta, labels):
    """official split json order -> pool positions (only used if the pool order does not match a preds file)."""
    d = RAW_SPLITS_DIR or find_dir(["**/HumanActivityRecognition/splits"], os.path.isdir)
    if not d:
        return None
    pos = {str(i): k for k, i in enumerate(meta["id"].astype(str))}
    out = {}
    for s in SPLITS:
        f = os.path.join(d, f"{s}.json")
        if os.path.exists(f):
            out[s] = np.array([pos[str(i)] for i in json.load(open(f)) if str(i) in pos])
    return out


# ============================================================
# BOOTSTRAP on per-cluster confusion matrices
# ============================================================
def f1_from_cm(cm):
    """cm [..., NC, NC] (rows = true) -> (weighted-F1, macro-F1) in %, sklearn conventions (zero_division=0)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    sup, pred = cm.sum(-1).astype(float), cm.sum(-2).astype(float)
    den = sup + pred
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    present = den > 0                                                  # labels in y_true or y_pred (sklearn)
    macro = (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1)
    weighted = (f1 * sup).sum(-1) / np.maximum(sup.sum(-1), 1)
    return weighted * 100, macro * 100


def cluster_cms(y, p, groups):
    """per-cluster confusion matrices [G, NC, NC] for one prediction vector."""
    _, g = np.unique(groups, return_inverse=True)
    cm = np.zeros((g.max() + 1, NC, NC), dtype=np.int64)
    np.add.at(cm, (g, y, p), 1)
    return cm


class Boot:
    """the same B multinomial cluster draws for every model on one (split, level)."""
    def __init__(self, n_groups, rng):
        self.w = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=B).astype(np.float32)

    def stat(self, cms):
        """cms: list over seeds of [G, NC, NC] -> (point [2], boot [B, 2]) of the seed-mean (wF1, mF1)."""
        pts, bts = [], []
        for cm in cms:
            pts.append(np.array(f1_from_cm(cm.sum(0))))
            rep = (self.w @ cm.reshape(len(cm), -1).astype(np.float32)).reshape(B, NC, NC)
            bts.append(np.stack(f1_from_cm(rep), -1))
        return np.mean(pts, 0), np.mean(bts, 0)


def ci_p(point, boot, null):
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    side = np.where(point >= null, (boot <= null).mean(0), (boot >= null).mean(0))
    return lo, hi, np.minimum(1.0, 2 * side)


# ============================================================
# PREDICTIONS
# ============================================================
def load_preds(root):
    """{family: {arm: {seed: {split: (y, p)}}}}"""
    out = {}
    specs = [("k06", "input_ablation_k06/preds", ""), ("k07", "sp_debias_k07/preds", ""),
             ("k05", "official_pipeline_scz/preds", "official__"),
             ("k05_lrfix", "official_pipeline_scz_lrfix/preds", "official__")]
    for fam, sub, pre in specs:
        d = os.path.join(root, sub)
        if not os.path.isdir(d):
            print("missing", d); continue
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            m = re.match(r"(.+)_s(\d+)\.npz$", os.path.basename(f))
            z = np.load(f)
            arm, seed = m.group(1), int(m.group(2))
            out.setdefault(fam, {}).setdefault(arm, {})[seed] = {
                s: (z[pre + s + "_y"].astype(np.int64), z[pre + s + "_p"].astype(np.int64))
                for s in SPLITS if pre + s + "_y" in z.files}
    return out


def check_order(preds, labels, sp, raw, lines):
    """map each family to the pool positions its prediction vectors follow (checked through the labels)."""
    order = {}
    for fam, arms in preds.items():
        any_run = next(iter(next(iter(arms.values())).values()))
        ok_pool = all(len(sp[s]) == len(any_run[s][0]) and (labels[sp[s]] == any_run[s][0]).all() for s in any_run)
        ok_raw = raw is not None and all(s in raw and len(raw[s]) == len(any_run[s][0])
                                         and (labels[raw[s]] == any_run[s][0]).all() for s in any_run)
        if ok_pool:
            order[fam] = sp
        elif ok_raw:
            order[fam] = raw
        lines.append(f"{fam}: labels match pool split order = {ok_pool}; official json order = {ok_raw}"
                     + ("" if fam in order else "  -> SKIPPED (attach the raw dataset for its split files)"))
    return order


# ============================================================
# MAIN
# ============================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pool, meta, labels, sp, keys = load_meta()
    root = PREDS_ROOT or os.path.dirname(os.path.dirname(
        find_dir("input_ablation_k06/preds", os.path.isdir) or "/x/x"))
    preds = load_preds(root)
    lines = [f"preds root: {root}"]
    order = check_order(preds, labels, sp, raw_order(meta, labels), lines)
    open(os.path.join(OUT_DIR, "order_check.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    comps = []   # (family, arm, reference)
    for fam, ref in (("k06", "sc_z"), ("k07", "sc_z")):
        for arm in preds.get(fam, {}):
            if arm != ref and fam in order:
                comps.append((fam, arm, ref))
    for fam in ("k05", "k05_lrfix"):
        for arm in preds.get(fam, {}):
            if arm.endswith("_official_z") and fam in order:
                comps.append((fam, arm, arm.replace("_official_z", "_sc_z")))

    rng = np.random.default_rng(SEED)
    rows = []
    for level in LEVELS:
        boots, ngroups = {}, {}
        for s in SPLITS:
            g = keys[level][sp[s]]
            ngroups[s] = len(np.unique(g))
            boots[s] = Boot(ngroups[s], rng)
        print(f"level {level}: clusters per split {ngroups}", flush=True)

        cache = {}

        def stat(fam, arm, s):
            if (fam, arm, s) in cache:
                return cache[(fam, arm, s)]
            runs = preds[fam][arm]
            pos = order[fam][s]
            g = keys[level][pos]
            cache[(fam, arm, s)] = boots[s].stat([cluster_cms(r[s][0], r[s][1], g) for r in runs.values()])
            return cache[(fam, arm, s)]

        def ood3(fam, arm):
            parts = [stat(fam, arm, s) for s in OOD]
            return np.mean([p[0] for p in parts], 0), np.mean([p[1] for p in parts], 0)

        # paired differences arm - reference (negative = worse than the reference)
        for fam, arm, ref in comps:
            seeds = sorted(set(preds[fam][arm]) & set(preds[fam][ref]))
            if seeds != sorted(preds[fam][arm]) or seeds != sorted(preds[fam][ref]):
                preds[fam][arm] = {k: preds[fam][arm][k] for k in seeds}
                preds[fam][ref] = {k: preds[fam][ref][k] for k in seeds}
            for s in SPLITS + ["OOD3"]:
                (pa, ba), (pr, br) = (ood3(fam, arm), ood3(fam, ref)) if s == "OOD3" else \
                    (stat(fam, arm, s), stat(fam, ref, s))
                d, bd = pa - pr, ba - br
                lo, hi, p = ci_p(d, bd, 0.0)
                for j, met in enumerate(("weighted_f1", "macro_f1")):
                    rows.append(dict(kind="diff", family=fam, arm=arm, reference=ref, seeds=len(seeds), split=s,
                                     level=level, metric=met, arm_value=pa[j], ref_value=pr[j], estimate=d[j],
                                     ci_lo=lo[j], ci_hi=hi[j], p=p[j],
                                     clusters=sum(ngroups[x] for x in OOD) if s == "OOD3" else ngroups[s]))
        # SPSI on the official test_id: static_only / global_z (k06, 3 seeds)
        if "k06" in order and {"static_only", "global_z"} <= set(preds["k06"]):
            (ps, bs), (pg, bg) = stat("k06", "static_only", "test_id"), stat("k06", "global_z", "test_id")
            r, br = ps / pg, bs / bg
            lo, hi, p = ci_p(r, br, 1.0)
            for j, met in enumerate(("weighted_f1", "macro_f1")):
                rows.append(dict(kind="spsi", family="k06", arm="static_only", reference="global_z", seeds=3,
                                 split="test_id", level=level, metric=met, arm_value=ps[j], ref_value=pg[j],
                                 estimate=r[j], ci_lo=lo[j], ci_hi=hi[j], p=p[j], clusters=ngroups["test_id"]))

    df = pd.DataFrame(rows)
    w = df[df.level == "window"].set_index(["kind", "family", "arm", "split", "metric"])
    df["width_vs_window"] = [
        (r.ci_hi - r.ci_lo) / max(1e-9, w.loc[(r.kind, r.family, r.arm, r.split, r.metric), "ci_hi"]
                                  - w.loc[(r.kind, r.family, r.arm, r.split, r.metric), "ci_lo"])
        for r in df.itertuples()]
    df.to_csv(os.path.join(OUT_DIR, "bootstrap.csv"), index=False)

    md = ["# k12 cluster bootstrap (B = %d)\n" % B, *("    " + l for l in lines), ""]
    key = df[(df.metric == "weighted_f1") & (df.split.isin(["test_id", "OOD3"]))]
    for (kind, fam, arm, ref), g in key.groupby(["kind", "family", "arm", "reference"], sort=False):
        md.append(f"## {fam}: {arm} {'/' if kind == 'spsi' else '-'} {ref} (weighted-F1)")
        t = g.pivot_table(index="level", columns="split", values=["estimate", "ci_lo", "ci_hi", "p", "clusters"],
                          aggfunc="first").reindex(LEVELS)
        for s in [x for x in ("test_id", "OOD3") if ("estimate", x) in t.columns]:
            md.append(f"- {s}: " + "; ".join(
                f"{lv} {t.loc[lv, ('estimate', s)]:+.2f} [{t.loc[lv, ('ci_lo', s)]:.2f}, {t.loc[lv, ('ci_hi', s)]:.2f}] "
                f"p={t.loc[lv, ('p', s)]:.3g} (n={int(t.loc[lv, ('clusters', s)])})" for lv in LEVELS))
        md.append("")
    m = df[df.level == "condition"].groupby("kind").width_vs_window.median()
    md.append("Median CI width, condition-level / window-level: " + ", ".join(f"{k} {v:.1f}x" for k, v in m.items()))
    open(os.path.join(OUT_DIR, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
