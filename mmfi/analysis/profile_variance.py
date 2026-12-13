"""What does the static profile encode? Variance decomposition of per-window features by grouping factor (MM-Fi).

Features per window (input as the global-z models see it, i.e. the per-sample z-scored pool):
  static  = mu_{c,k}            time mean per antenna-subcarrier (the static profile)
  motion  = log sigma_{c,k}     log temporal std per antenna-subcarrier (motion energy profile; contrast)

For a factor with k groups, epsilon^2 = (SS_between - (k-1) MS_within) / SS_total, summed over feature dimensions
(unbiased share of variance explained; corrects the inflation from many small groups).
"Within" rows: the factor's epsilon^2 on residuals after removing the group means of a coarser factor
(e.g. action within subject = does the profile change with the action for the same person in the same room?).

usage: python analysis/profile_variance.py      -> <runs>/all/analysis/profile_variance_mmfi.csv
The same decomposition for CSI-Bench runs on Kaggle (kaggle/k09_profile_leaderboard.py).
"""
import os, sys, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import mmfi_data as MD  # noqa: E402


def eps2(F, g):
    """F: [n, d] features, g: [n] group labels -> epsilon^2 (share of total variance, summed over d)."""
    g = pd.factorize(pd.Series(g).astype(str))[0]
    n, k = len(g), g.max() + 1
    mu = F.mean(0)
    tot = ((F - mu) ** 2).sum()
    cnt = np.bincount(g, minlength=k).astype(float)
    sums = np.zeros((k, F.shape[1])); np.add.at(sums, g, F)
    gm = sums / cnt[:, None]
    ssb = (cnt[:, None] * (gm - mu) ** 2).sum()
    ssw = tot - ssb
    return float((ssb - (k - 1) * ssw / (n - k)) / tot), int(k)


def residual(F, g):
    g = pd.factorize(pd.Series(g).astype(str))[0]
    k = g.max() + 1
    cnt = np.bincount(g, minlength=k).astype(float)
    sums = np.zeros((k, F.shape[1])); np.add.at(sums, g, F)
    return F - (sums / cnt[:, None])[g]


def decompose(feats, meta, factors, nested):
    """factors: {name: column}; nested: [(name, factor_col, within_col)] -> long DataFrame."""
    rows = []
    for fname, F in feats.items():
        for name, col in factors.items():
            e, k = eps2(F, meta[col].values)
            rows.append(dict(feature=fname, factor=name, groups=k, eps2=e))
        for name, col, within in nested:
            Fr = residual(F, meta[within].values)
            e, k = eps2(Fr, meta[col].values)
            rows.append(dict(feature=fname, factor=name, groups=k, eps2=e))
    return pd.DataFrame(rows)


def main():
    pool = MD.pool_dir("t1")
    info = json.load(open(os.path.join(pool, "pool_info.json")))
    meta = pd.read_csv(os.path.join(pool, "samples.csv"), low_memory=False)
    data = MD.open_pool(pool)
    n = len(meta)
    mu, ls = [], []
    for s in range(0, n, 400):
        x = np.asarray(data[np.arange(s, min(s + 400, n))], dtype=np.float32)      # [b, C, K, T]
        mu.append(x.mean(-1).reshape(len(x), -1)); ls.append(np.log(x.std(-1) + 1e-3).reshape(len(x), -1))
        print(f"  {min(s + 400, n)}/{n}", flush=True)
    feats = {"static profile": np.concatenate(mu).astype(np.float64), "motion energy (log std)": np.concatenate(ls).astype(np.float64)}
    meta["subject_action"] = meta["dom_user"].astype(str) + "_" + meta["activity"].astype(str)
    factors = {"recording": "sequence_id", "subject": "dom_user", "room": "dom_environment", "action": "activity"}
    nested = [("action within subject", "activity", "dom_user"),
              ("action within room", "activity", "dom_environment")]
    df = decompose(feats, meta, factors, nested)
    df.insert(0, "dataset", "MM-Fi")
    out = MD.out_dir("analysis", "all")
    df.to_csv(os.path.join(out, "profile_variance_mmfi.csv"), index=False)
    print(df.pivot_table(index="factor", columns="feature", values="eps2").round(3).to_string())
    print("saved", os.path.join(out, "profile_variance_mmfi.csv"))


if __name__ == "__main__":
    main()
