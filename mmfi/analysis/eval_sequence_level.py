"""Window- and sequence-level evaluation of every saved checkpoint (no retraining).

Sequence level: the softmax outputs of the 10 windows of a recording are averaged, arg-max = recording label.
Models are rebuilt with the classes of the ported experiment scripts themselves (imported as modules), so
architecture / input transform are exactly those used in training.

usage: python analysis/eval_sequence_level.py [--settings s1 s2 s3 t1]
Output: <runs>/analysis/sequence_level.csv  (one row per setting / experiment / config / seed / split),
        cached per checkpoint, so re-running only evaluates new checkpoints.
"""
import argparse, glob, importlib, os, sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, accuracy_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
import mmfi_data as MD  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def registry(m, stem, nc, C, K):
    """yield (config, ckpt_glob_prefix, model_factory, transform_fn) for one experiment module."""
    if stem in ("c06_input_ablation_r2", "c13_r1_nogate", "c05_input_ablation_r1"):
        for cfg in m.CONFIGS:
            name, tf, gate = cfg[0], cfg[1], cfg[2]
            hidden = cfg[4] if len(cfg) > 4 else None        # c05 GatedLSTM has no hidden argument
            yield name, name, (lambda g=gate, h=hidden: m.GatedLSTM(nc, C, K, g, h) if h else m.GatedLSTM(nc, C, K, g)), \
                (lambda x, t=tf: m.input_transform(x, t))
    elif stem == "c14_cross_architecture":
        for arch in m.ARCHS:
            if arch == "ExtraTrees":
                continue
            for tf in m.TRANSFORMS:
                yield f"{arch}|{tf}", f"{arch}_{tf}", (lambda a=arch: m.MODEL_CLASSES[a](nc, C, K)), \
                    (lambda x, t=tf: m.transform_torch(x, t))
    elif stem == "c17_lightweight_cnn_robust":
        for cfg in m.CONFIGS:
            eps = m.EPS_ROBUST if cfg[3] else m.EPS_DEFAULT
            yield cfg[0], cfg[0], (lambda c=cfg: m.build(c, nc, C, K)), (lambda x, e=eps: m.sc_z(x, e))
    elif stem == "c19_dg_baselines":
        for inp in list(m.INPUTS) + ["static_only"]:      # static_only = shortcut control (ERM only)
            for meth in m.METHODS:
                yield f"{meth}|{inp}", f"{meth}_{inp}", \
                    (lambda mm=meth: m.CNNw(nc, C, use_mixstyle=(mm == "MixStyle"))), \
                    (lambda x, t=inp: m.input_transform(x, t))
    elif stem == "c22_strong_baselines_scz":          # = kaggle/k03 (ResNet-18 / Transformer / ViT), [B, C, K, T]
        T = 500
        for arch in m.ARCHS:
            for tf in m.TRANSFORMS:
                yield f"{arch}|{tf}", f"{arch}_{tf}", (lambda a=arch: m.MODEL_CLASSES[a](nc, C, K, T)),                     (lambda x, t=tf: m.transform_torch(x, t))


EXPERIMENTS = ["c06_input_ablation_r2", "c17_lightweight_cnn_robust", "c14_cross_architecture",
               "c13_r1_nogate", "c19_dg_baselines", "c05_input_ablation_r1", "c22_strong_baselines_scz"]


@torch.no_grad()
def probs(model, X, tf, bs=256):
    model.eval()
    out = []
    for s in range(0, len(X), bs):
        x = tf(X[s:s + bs].to(DEV, non_blocking=True))
        with torch.autocast(device_type=DEV.type, enabled=DEV.type == "cuda"):
            out.append(torch.softmax(model(x).float(), 1).cpu())
    return torch.cat(out).numpy()


def scores(y, p, seq):
    yw, pw = y, p.argmax(1)
    df = pd.DataFrame(p).groupby(seq).mean()
    ys = pd.Series(y).groupby(seq).first().loc[df.index].values
    ps = df.values.argmax(1)
    # macro-F1 = main metric (as CSI-Bench tables); weighted-F1 / accuracy for comparison with published work
    # (Multiresolution-graph CSI-Bench paper reports weighted-F1; WiDistill MM-Fi reports top-1 accuracy)
    return dict(win_f1=f1_score(yw, pw, average="macro", zero_division=0) * 100,
                win_wf1=f1_score(yw, pw, average="weighted", zero_division=0) * 100, win_acc=accuracy_score(yw, pw) * 100,
                seq_f1=f1_score(ys, ps, average="macro", zero_division=0) * 100,
                seq_wf1=f1_score(ys, ps, average="weighted", zero_division=0) * 100, seq_acc=accuracy_score(ys, ps) * 100,
                n_windows=len(y), n_sequences=len(ys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=MD.SETTINGS + MD.DIAG_SETTINGS)
    a = ap.parse_args()
    out = MD.out_dir("analysis", "all")
    path = os.path.join(out, "sequence_level.csv")
    res = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    done = set(res["ckpt"]) if len(res) else set()
    for st in a.settings:
        os.environ["MMFI_SETTING"] = st
        pool = MD.pool_dir(st)
        import json
        info = json.load(open(os.path.join(pool, "pool_info.json")))
        data, labels = MD.open_pool(pool), np.load(os.path.join(pool, "labels.npy"))
        seq_of = MD.window_sequences(pool)
        nc, (_, C, K, T) = len(info["label_mapping"]), info["shape"]
        # every test split of the setting (t1 has test_id, test_s1_random and test_cross_env)
        splits = {s: np.array(info["splits"][s]) for s in MD.TEST_SPLITS if s in info["splits"]}
        cache = {}
        for stem in EXPERIMENTS:
            exp_dir = os.path.join(MD.RUNS_ROOT, st, {
                "c06_input_ablation_r2": "input_ablation_round2", "c17_lightweight_cnn_robust": "lightweight_cnn_robust",
                "c14_cross_architecture": "cross_architecture_results", "c13_r1_nogate": "r1_nogate_results",
                "c19_dg_baselines": "dg_baselines", "c05_input_ablation_r1": "input_ablation_results",
                "c22_strong_baselines_scz": "strong_baselines_scz"}[stem])
            if not os.path.isdir(exp_dir):
                continue
            m = importlib.import_module(stem)
            for cfg, prefix, make, tf in registry(m, stem, nc, C, K):
                for ck in sorted(glob.glob(os.path.join(exp_dir, f"{prefix}_s*.pth"))):
                    seed = ck.rsplit("_s", 1)[1].split(".")[0]
                    if not seed.isdigit() or ck in done:
                        continue
                    model = make().to(DEV)
                    model.load_state_dict(torch.load(ck, map_location=DEV))
                    rows = []
                    for s, idx in splits.items():
                        if s not in cache:
                            cache[s] = torch.from_numpy(data[idx])
                        r = scores(labels[idx], probs(model, cache[s], tf), seq_of[idx])
                        rows.append(dict(setting=st, experiment=stem, config=cfg, seed=int(seed), split=s,
                                         split_role="ID" if s == "test_id" else s, ckpt=ck, **r))
                        print(f"  {st} {stem:28s} {cfg:28s} s{seed} {s:16s} win F1 {r['win_f1']:6.2f} | seq F1 {r['seq_f1']:6.2f}")
                    res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
                    res.to_csv(path, index=False)
                    del model
        del cache
    print("saved", path)


if __name__ == "__main__":
    main()
