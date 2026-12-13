"""Profile-swap counterfactual test on MM-Fi (no retraining; uses saved checkpoints).

For every recording A in a test split, a donor recording B with a DIFFERENT action is drawn. Each window of A
keeps its own motion (x_A minus its per-subcarrier time mean) but gets the static profile of the paired window of B:
    x_swap = zscore( x_A - mean_t(x_A) + mean_t(x_B) )          (pool is per-sample z-scored, so re-z-score)
If a model's prediction on x_swap equals y_B it follows the PROFILE; if it equals y_A it follows the MOTION.
sc_z models are invariant by construction (sc_z removes mean_t), reported as a check.

usage: python analysis/profile_swap_mmfi.py [--setting t1] [--splits test_id test_s1_random]
out:   <runs>/all/analysis/profile_swap.csv (per model/seed/split) and profile_swap_summary.csv
"""
import argparse, importlib, json, os, sys
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
import mmfi_data as MD  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")


def zscore(x):
    return (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (x.std(dim=(1, 2, 3), keepdim=True) + 1e-6)


def make_pairs(seq, y, rng):
    """recording-level donor pairs (different action); windows paired by position within the recording."""
    recs = pd.Series(np.arange(len(seq))).groupby(seq).apply(list)
    rlab = {r: y[w[0]] for r, w in recs.items()}
    names = np.array(list(recs.index))
    labs = np.array([rlab[r] for r in names])
    a_idx, b_idx, rec_a = [], [], []
    for r in names:
        cand = names[labs != rlab[r]]
        d = cand[rng.integers(len(cand))]
        wa, wb = recs[r], recs[d]
        n = min(len(wa), len(wb))
        a_idx += wa[:n]; b_idx += wb[:n]; rec_a += [r] * n
    return np.array(a_idx), np.array(b_idx), np.array(rec_a)


def models(nc, C, K):
    c19 = importlib.import_module("c19_dg_baselines")
    c22 = importlib.import_module("c22_strong_baselines_scz")
    for inp in ["global_z", "sc_z", "static_only"]:
        for meth in c19.METHODS:
            yield ("CNN_w8 " + meth, inp, "dg_baselines", f"{meth}_{inp}",
                   lambda mm=meth: c19.CNNw(nc, C, use_mixstyle=(mm == "MixStyle")),
                   lambda x, t=inp: c19.input_transform(x, t))
    for tf in ["global_z", "sc_z"]:
        yield ("ResNet18", tf, "strong_baselines_scz", f"ResNet18_{tf}",
               lambda: c22.MODEL_CLASSES["ResNet18"](nc, C, K, 500), lambda x, t=tf: c22.transform_torch(x, t))


@torch.no_grad()
def probs(model, X, tf, bs=128):
    model.eval()
    out = []
    for s in range(0, len(X), bs):
        x = tf(X[s:s + bs].to(DEV))
        with torch.autocast(device_type=DEV.type, enabled=DEV.type == "cuda"):
            out.append(torch.softmax(model(x).float(), 1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="t1")
    ap.add_argument("--splits", nargs="+", default=["test_id", "test_s1_random"])
    a = ap.parse_args()
    os.environ["MMFI_SETTING"] = a.setting
    pool = MD.pool_dir(a.setting)
    info = json.load(open(os.path.join(pool, "pool_info.json")))
    data, labels = MD.open_pool(pool), np.load(os.path.join(pool, "labels.npy"))
    seq_of = MD.window_sequences(pool)
    nc, (_, C, K, T) = len(info["label_mapping"]), info["shape"]
    out = MD.out_dir("analysis", "all")
    rows = []
    for split in a.splits:
        idx = np.array(info["splits"][split])
        y, seq = labels[idx], seq_of[idx]
        ia, ib, rec = make_pairs(seq, y, np.random.default_rng(0))
        X = torch.from_numpy(data[idx]).float()
        ya, yb = y[ia], y[ib]
        stat = X.mean(dim=3, keepdim=True)
        Xs = zscore(X[ia] - stat[ia] + stat[ib])
        print(f"{split}: {len(idx)} windows, {len(set(seq))} recordings, {len(ia)} swapped windows; device {DEV}")
        for name, inp, d, prefix, make, tf in models(nc, C, K):
            for seed in (42, 43, 44):
                ck = os.path.join(MD.RUNS_ROOT, a.setting, d, f"{prefix}_s{seed}.pth")
                if not os.path.exists(ck):
                    continue
                m = make().to(DEV)
                m.load_state_dict(torch.load(ck, map_location=DEV))
                p0 = probs(m, X[ia], tf)
                p1 = probs(m, Xs, tf)
                # sequence level: average softmax over the windows of each swapped recording
                g0 = pd.DataFrame(p0).groupby(rec).mean(); g1 = pd.DataFrame(p1).groupby(rec).mean()
                sa = pd.Series(ya).groupby(rec).first().loc[g1.index].values
                sb = pd.Series(yb).groupby(rec).first().loc[g1.index].values
                q0, q1 = g0.values.argmax(1), g1.values.argmax(1)
                w0, w1 = p0.argmax(1), p1.argmax(1)
                r = dict(setting=a.setting, split=split, model=name, input=inp, seed=seed,
                         win_acc_orig=(w0 == ya).mean() * 100,
                         win_follow_motion=(w1 == ya).mean() * 100, win_follow_profile=(w1 == yb).mean() * 100,
                         seq_acc_orig=(q0 == sa).mean() * 100,
                         seq_follow_motion=(q1 == sa).mean() * 100, seq_follow_profile=(q1 == sb).mean() * 100,
                         # among recordings the model got right originally
                         seq_flip_to_profile_if_correct=((q1 == sb) & (q0 == sa)).sum() / max((q0 == sa).sum(), 1) * 100,
                         n_rec=len(sa))
                rows.append(r)
                print(f"  {name:18s} {inp:11s} s{seed}  seq acc {r['seq_acc_orig']:5.1f} -> motion {r['seq_follow_motion']:5.1f}"
                      f" | profile {r['seq_follow_profile']:5.1f}  (win: {r['win_follow_motion']:5.1f} / {r['win_follow_profile']:5.1f})")
                del m
        del X, Xs
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "profile_swap.csv"), index=False)
    num = [c for c in df.columns if c not in ("setting", "split", "model", "input", "seed")]
    s = df.groupby(["split", "model", "input"])[num].agg(["mean", "std"]).round(1)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.to_csv(os.path.join(out, "profile_swap_summary.csv"))
    print(s[[c for c in s.columns if c.startswith("seq_") and c.endswith("_mean")]].to_string())
    print("saved", os.path.join(out, "profile_swap.csv"))


if __name__ == "__main__":
    main()
