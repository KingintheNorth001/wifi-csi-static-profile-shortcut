"""Per-class F1 and confusion matrices on MM-Fi (review point: which activities stay hard). No retraining.

Models: CNN_w8 ERM global_z / sc_z (c19), CNN_w8_robust (c17), ResNet-18 global_z / sc_z (c22); 3 seeds each.
Splits: t1 (test_id = same recording, test_s1_random = unseen recording, test_cross_env = unseen room) and the
official tests s1 (test_s1_random), s2 (test_cross_user), s3 (test_cross_env).
Sequence level (softmax of a recording's 10 windows averaged), as in eval_sequence_level.py.

usage: python mmfi/analysis/per_class_mmfi.py
Output (<runs>/all/analysis/per_class/):
  seq_preds.csv        one row per setting/model/seed/split/sequence (y, pred)
  per_class_f1.csv     F1 per class, mean and std over seeds
  confusion_<setting>_<split>_<model>.csv   counts summed over the 3 seeds (rows = true, cols = predicted)
  summary.md           hardest / easiest classes and most-confused pairs
"""
import json, os, sys, importlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
import mmfi_data as MD  # noqa: E402
from eval_sequence_level import registry, probs  # noqa: E402

MODELS = [  # (label, experiment stem, results folder, config, checkpoint prefix)
    ("CNN_w8 global_z", "c19_dg_baselines", "dg_baselines", "ERM|global_z", "ERM_global_z"),
    ("CNN_w8 sc_z", "c19_dg_baselines", "dg_baselines", "ERM|sc_z", "ERM_sc_z"),
    ("CNN_w8_robust sc_z", "c17_lightweight_cnn_robust", "lightweight_cnn_robust", "CNN_w8_robust", "CNN_w8_robust"),
    ("ResNet-18 global_z", "c22_strong_baselines_scz", "strong_baselines_scz", "ResNet18|global_z", "ResNet18_global_z"),
    ("ResNet-18 sc_z", "c22_strong_baselines_scz", "strong_baselines_scz", "ResNet18|sc_z", "ResNet18_sc_z"),
]
SPLITS = {"t1": ["test_id", "test_s1_random", "test_cross_env"], "s1": ["test_s1_random"],
          "s2": ["test_cross_user"], "s3": ["test_cross_env"]}
ROLE = {("t1", "test_id"): "t1 same recording", ("t1", "test_s1_random"): "t1 unseen recording",
        ("t1", "test_cross_env"): "t1 unseen room", ("s1", "test_s1_random"): "S1 official",
        ("s2", "test_cross_user"): "S2 official", ("s3", "test_cross_env"): "S3 official"}
SEEDS = [42, 43, 44]


def main():
    out = os.path.join(MD.RUNS_ROOT, "all", "analysis", "per_class")
    os.makedirs(out, exist_ok=True)
    pred_path = os.path.join(out, "seq_preds.csv")
    if os.path.exists(pred_path):
        preds = pd.read_csv(pred_path)
    else:
        rows = []
        for st, splits in SPLITS.items():
            pool = MD.pool_dir(st)
            info = json.load(open(os.path.join(pool, "pool_info.json")))
            data, labels = MD.open_pool(pool), np.load(os.path.join(pool, "labels.npy"))
            seq_of = MD.window_sequences(pool)
            nc, (_, C, K, T) = len(info["label_mapping"]), info["shape"]
            X = {s: torch.from_numpy(data[np.array(info["splits"][s])]) for s in splits}
            for label, stem, folder, cfg, prefix in MODELS:
                m = importlib.import_module(stem)
                make, tf = next((mk, t) for c, _, mk, t in registry(m, stem, nc, C, K) if c == cfg)
                for seed in SEEDS:
                    ck = os.path.join(MD.RUNS_ROOT, st, folder, f"{prefix}_s{seed}.pth")
                    if not os.path.exists(ck):
                        print("missing", ck); continue
                    model = make().to(MD_DEV)
                    model.load_state_dict(torch.load(ck, map_location=MD_DEV))
                    for s in splits:
                        idx = np.array(info["splits"][s])
                        p = pd.DataFrame(probs(model, X[s], tf)).groupby(seq_of[idx]).mean()
                        y = pd.Series(labels[idx]).groupby(seq_of[idx]).first().loc[p.index].values
                        rows += [dict(setting=st, split=s, role=ROLE[(st, s)], model=label, seed=seed, seq=q,
                                      y=int(a), pred=int(b)) for q, a, b in zip(p.index, y, p.values.argmax(1))]
                        print(f"{st} {s:15s} {label:20s} s{seed}  seq macro-F1 "
                              f"{f1_score(y, p.values.argmax(1), average='macro') * 100:5.1f}", flush=True)
                    del model
            del X
        preds = pd.DataFrame(rows)
        preds.to_csv(pred_path, index=False)

    info = json.load(open(os.path.join(MD.pool_dir("t1"), "pool_info.json")))
    code = {v: k for k, v in info["label_mapping"].items()}
    names = [f"{code[i]} {info['action_names'][code[i]]}" for i in range(len(code))]
    nc = len(names)

    f1rows, md = [], ["# MM-Fi per-class results (sequence level, 3 seeds)\n"]
    for (role, model), g in preds.groupby(["role", "model"], sort=False):
        per_seed = np.array([f1_score(gs.y, gs.pred, labels=range(nc), average=None, zero_division=0) * 100
                             for _, gs in g.groupby("seed")])
        for c in range(nc):
            f1rows.append(dict(role=role, model=model, cls=names[c], f1_mean=per_seed[:, c].mean(),
                               f1_std=per_seed[:, c].std(ddof=1) if len(per_seed) > 1 else 0.0,
                               n_seq_per_seed=int((g.y == c).sum() / len(per_seed))))
        cm = confusion_matrix(g.y, g.pred, labels=range(nc))
        tag = role.replace(" ", "_")
        pd.DataFrame(cm, index=names, columns=names).to_csv(
            os.path.join(out, f"confusion_{tag}_{model.replace(' ', '_')}.csv"))
    f1 = pd.DataFrame(f1rows)
    f1.to_csv(os.path.join(out, "per_class_f1.csv"), index=False)

    # summary: per role x model, macro mean, best/worst 3 classes, top confused pairs (summed over seeds)
    for (role, model), g in f1.groupby(["role", "model"], sort=False):
        s = g.sort_values("f1_mean")
        md.append(f"## {role} | {model}: macro-F1 {g.f1_mean.mean():.1f}; "
                  f"classes with F1 = 0: {(g.f1_mean == 0).sum()}/{nc}")
        md.append("- hardest: " + "; ".join(f"{r.cls} {r.f1_mean:.1f}" for r in s.head(3).itertuples()))
        md.append("- easiest: " + "; ".join(f"{r.cls} {r.f1_mean:.1f}" for r in s.tail(3).itertuples()))
        pg = preds[(preds.role == role) & (preds.model == model)]
        cm = confusion_matrix(pg.y, pg.pred, labels=range(nc))
        np.fill_diagonal(cm, 0)
        top = np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:3], cm.shape))[0]
        md.append("- most confused (true -> pred, count over seeds): " +
                  "; ".join(f"{names[a]} -> {names[b]} ({cm[a, b]})" for a, b in top) + "\n")

    # left/right mirror pairs: share of errors that go to the mirrored action (sc_z models, unseen data)
    mirror = {}
    for i, n in enumerate(names):
        for a, b in (("left", "right"), ("right", "left")):
            if a in n:
                j = [k for k, m in enumerate(names) if m.split(" ", 1)[1] == n.split(" ", 1)[1].replace(a, b)]
                if j:
                    mirror[i] = j[0]
    md.append("## Mirror confusions (errors on a left/right action that go to its mirror)\n")
    for (role, model), pg in preds.groupby(["role", "model"], sort=False):
        e = pg[(pg.y != pg.pred) & pg.y.isin(list(mirror))]
        share = (e.pred == e.y.map(mirror)).mean() * 100 if len(e) else float("nan")
        md.append(f"- {role} | {model}: {share:.1f}% of {len(e)} errors (chance about {100 / (nc - 1):.1f}%)")
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("saved", out)


MD_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    main()
