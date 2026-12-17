"""Controls for the MM-Fi profile-swap test (review of 2026-12-18; no retraining, saved checkpoints).

The main swap (analysis/profile_swap_mmfi.py) is
    x_swap = zscore( x_A - mean_t(x_A) + mean_t(x_B) ),   donor B of a DIFFERENT action.
The final zscore applies one global offset and one global scale per window, so A's motion is kept only up to
that affine map. This script runs, on the same pairs and checkpoints:
    rez_diff     the main swap (reproduces profile_swap.csv)
    norez_diff   no re-standardisation: x_A - mean_t(x_A) + mean_t(x_B) fed as is (pool is already per-sample z)
    rez_same     donor of the SAME action (another recording): the swap operation itself, without a label conflict
and reports, for the main swap, how far the re-standardisation moves the window (global scale factor; the
per-window correlation of A's motion before and after, which is 1 by construction for a positive scale).

usage: python mmfi/analysis/profile_swap_controls_mmfi.py [--setting t1] [--splits test_id]
out:   <runs>/all/analysis/profile_swap_controls.csv and profile_swap_controls_summary.csv
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
import mmfi_data as MD  # noqa: E402
from profile_swap_mmfi import zscore, models, probs, DEV  # noqa: E402


def make_pairs(seq, y, rng, same):
    """recording-level donor pairs; same=False: different action, same=True: same action, other recording."""
    recs = pd.Series(np.arange(len(seq))).groupby(seq).apply(list)
    rlab = {r: y[w[0]] for r, w in recs.items()}
    names = np.array(list(recs.index))
    labs = np.array([rlab[r] for r in names])
    a_idx, b_idx, rec_a = [], [], []
    for r in names:
        cand = names[(labs == rlab[r]) & (names != r)] if same else names[labs != rlab[r]]
        if len(cand) == 0:
            continue
        d = cand[rng.integers(len(cand))]
        wa, wb = recs[r], recs[d]
        n = min(len(wa), len(wb))
        a_idx += wa[:n]; b_idx += wb[:n]; rec_a += [r] * n
    return np.array(a_idx), np.array(b_idx), np.array(rec_a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="t1")
    ap.add_argument("--splits", nargs="+", default=["test_id"])
    a = ap.parse_args()
    os.environ["MMFI_SETTING"] = a.setting
    pool = MD.pool_dir(a.setting)
    info = json.load(open(os.path.join(pool, "pool_info.json")))
    data, labels = MD.open_pool(pool), np.load(os.path.join(pool, "labels.npy"))
    seq_of = MD.window_sequences(pool)
    nc, (_, C, K, T) = len(info["label_mapping"]), info["shape"]
    out = MD.out_dir("analysis", "all")
    rows, geo = [], []
    for split in a.splits:
        idx = np.array(info["splits"][split])
        y, seq = labels[idx], seq_of[idx]
        X = torch.from_numpy(data[idx]).float()
        stat = X.mean(dim=3, keepdim=True)
        variants = {}
        for vname, same, rez in (("rez_diff", False, True), ("norez_diff", False, False), ("rez_same", True, True)):
            ia, ib, rec = make_pairs(seq, y, np.random.default_rng(0), same)
            raw = X[ia] - stat[ia] + stat[ib]
            variants[vname] = (ia, ib, rec, zscore(raw) if rez else raw)
            if vname == "rez_diff":
                # how much does the re-standardisation change the window? (one scale per window)
                s = 1.0 / (raw.std(dim=(1, 2, 3)) + 1e-6)
                ma = X[ia] - stat[ia]
                ms = variants[vname][3] - variants[vname][3].mean(dim=3, keepdim=True)
                c = torch.nn.functional.cosine_similarity(ma.flatten(1), ms.flatten(1), dim=1)
                geo.append(dict(split=split, scale_median=float(s.median()), scale_p5=float(s.quantile(.05)),
                                scale_p95=float(s.quantile(.95)), motion_corr_min=float(c.min())))
        print(f"{split}: {len(idx)} windows, {len(set(seq))} recordings; device {DEV}; {geo[-1]}")
        for name, inp, d, prefix, make, tf in models(nc, C, K):
            if not (name.startswith("ResNet18") or name in ("CNN_w8 ERM",)):
                continue                        # the models reported in the paper
            for seed in (42, 43, 44):
                ck = os.path.join(MD.RUNS_ROOT, a.setting, d, f"{prefix}_s{seed}.pth")
                if not os.path.exists(ck):
                    continue
                m = make().to(DEV)
                m.load_state_dict(torch.load(ck, map_location=DEV))
                for vname, (ia, ib, rec, Xs) in variants.items():
                    ya, yb = y[ia], y[ib]
                    p0, p1 = probs(m, X[ia], tf), probs(m, Xs, tf)
                    g0 = pd.DataFrame(p0).groupby(rec).mean(); g1 = pd.DataFrame(p1).groupby(rec).mean()
                    sa = pd.Series(ya).groupby(rec).first().loc[g1.index].values
                    sb = pd.Series(yb).groupby(rec).first().loc[g1.index].values
                    q0, q1 = g0.values.argmax(1), g1.values.argmax(1)
                    r = dict(setting=a.setting, split=split, variant=vname, model=name, input=inp, seed=seed,
                             seq_acc_orig=(q0 == sa).mean() * 100, seq_acc_swap=(q1 == sa).mean() * 100,
                             seq_follow_profile=(q1 == sb).mean() * 100 if vname != "rez_same" else np.nan,
                             n_rec=len(sa))
                    rows.append(r)
                    print(f"  {name:12s} {inp:9s} s{seed} {vname:10s} acc {r['seq_acc_orig']:5.1f} -> {r['seq_acc_swap']:5.1f}"
                          f" | donor {r['seq_follow_profile']:5.1f}")
                del m
        del X, variants
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "profile_swap_controls.csv"), index=False)
    num = ["seq_acc_orig", "seq_acc_swap", "seq_follow_profile"]
    s = df.groupby(["split", "model", "input", "variant"])[num].agg(["mean", "std"]).round(1)
    s.columns = [f"{x}_{y}" for x, y in s.columns]
    s.to_csv(os.path.join(out, "profile_swap_controls_summary.csv"))
    pd.DataFrame(geo).to_csv(os.path.join(out, "profile_swap_controls_geometry.csv"), index=False)
    print(s.to_string())
    print(pd.DataFrame(geo).to_string())
    print("saved", os.path.join(out, "profile_swap_controls.csv"))


if __name__ == "__main__":
    main()
