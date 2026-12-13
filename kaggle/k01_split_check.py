"""
Gap 2: are our CSI-Bench splits the official ones?            (Kaggle, CPU, ~1 min)
==================================================================================

Checks the domain pool (csibench_domain_pool) against the official split files
shipped with the raw CSI-Bench dataset (Multitask/HumanActivityRecognition/splits/*.json):

  1. every official id of every split is in the pool (missing = 0 expected)
  2. how many were dropped as invalid (failed to load) -> must be reported in the paper
  3. no id overlap between train_id and any test split
  4. domain overlap: what % of each OOD split has a user / env / device seen in training
     (cross-user should have 0 % seen users, cross-env 0 % seen envs, cross-device 0 % seen devices)
  5. class counts per split (needed to explain macro- vs weighted-F1)

Compare the "official" column printed here with the split sizes in the CSI-Bench paper
(NeurIPS 2025 Datasets & Benchmarks, HAR task table). If they match and nothing is
missing, our protocol is the official one.

Attach: the raw CSI-Bench dataset and the saved domain pool (output of cell 03).
Output: /kaggle/working/split_check/split_check.csv and split_check.md
"""

import os
import glob
import json

import numpy as np
import pandas as pd

TASK_NAME = "HumanActivityRecognition"
RAW_SEARCH_PATTERNS = [
    "/kaggle/input/datasets/guozhenjennzhu/csi-bench/Multitask/{task}",
    "/kaggle/input/**/Multitask/{task}",
    "/kaggle/input/**/{task}",
]
POOL_DIR = None
OUT_DIR = "/kaggle/working/split_check"
REPORT_SPLITS = ["train_id", "val_id", "test_id",
                 "test_cross_env", "test_cross_user", "test_cross_device", "test_cross_user_env"]
# which domain factor must be UNSEEN in each OOD split
MUST_BE_UNSEEN = {"test_cross_env": ["environment"], "test_cross_user": ["user"],
                  "test_cross_device": ["device"], "test_cross_user_env": ["user", "environment"]}


def find_pool_dir():
    if POOL_DIR:
        return POOL_DIR
    for base in ("/kaggle/working", "/kaggle/input"):
        hits = glob.glob(os.path.join(base, "**", "pool_info.json"), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError("pool_info.json not found: attach the domain pool.")


def find_task_root():
    for pattern in RAW_SEARCH_PATTERNS:
        for path in glob.glob(pattern.format(task=TASK_NAME), recursive=True):
            if os.path.isdir(os.path.join(path, "splits")):
                return path
    raise FileNotFoundError("Raw CSI-Bench HAR folder (with splits/) not found: attach the raw dataset.")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pool, root = find_pool_dir(), find_task_root()
    print("pool:", pool, "\nraw :", root)
    with open(os.path.join(pool, "pool_info.json")) as f:
        info = json.load(f)
    df = pd.read_csv(os.path.join(pool, "samples.csv"), low_memory=False)
    df["id"] = df["id"].astype(str)
    valid = np.load(os.path.join(pool, "valid.npy"))
    inv = {v: k for k, v in info["label_mapping"].items()}
    dom_cols = [c for c in df.columns if c.startswith("dom_")]

    official = {}
    for p in sorted(glob.glob(os.path.join(root, "splits", "*.json"))):
        name = os.path.splitext(os.path.basename(p))[0]
        with open(p) as f:
            c = json.load(f)
        if isinstance(c, list):
            official[name] = [str(x) for x in c]

    tr_idx = np.array(info["splits"]["train_id"], dtype=np.int64)
    tr_idx = tr_idx[valid[tr_idx]]
    train = df.iloc[tr_idx]
    train_ids = set(train["id"])

    rows, problems = [], []
    for name in REPORT_SPLITS:
        off = official.get(name)
        idx = np.array(info["splits"].get(name, []), dtype=np.int64)
        pool_ids = set(df["id"].iloc[idx])
        v = idx[valid[idx]] if len(idx) else idx
        s = df.iloc[v]
        r = {"split": name,
             "official": len(off) if off is not None else np.nan,
             "in_pool": len(idx),
             "missing_from_pool": (len(set(off) - pool_ids) if off is not None else np.nan),
             "extra_not_official": (len(pool_ids - set(off)) if off is not None else np.nan),
             "invalid_dropped": int(len(idx) - len(v)),
             "used": len(v)}
        r["used_%"] = round(100 * r["used"] / r["official"], 2) if off else np.nan
        for c in dom_cols:
            r[f"n_{c[4:]}"] = s[c].nunique()
            if name != "train_id":
                r[f"seen_{c[4:]}_%"] = round(s[c].isin(set(train[c])).mean() * 100, 1)
        if name != "train_id":
            r["id_overlap_train"] = len(set(s["id"]) & train_ids)
        lab = pd.Series(np.load(os.path.join(pool, "labels.npy"))[v]).map(inv).value_counts()
        for k in sorted(inv.values()):
            r[f"cls_{k}"] = int(lab.get(k, 0))
        rows.append(r)

        if off is None:
            problems.append(f"{name}: no official split file found")
        elif r["missing_from_pool"]:
            problems.append(f"{name}: {r['missing_from_pool']} official ids missing from the pool")
        if r["extra_not_official"]:
            problems.append(f"{name}: {r['extra_not_official']} pool ids not in the official file")
        if name != "train_id" and r["id_overlap_train"]:
            problems.append(f"{name}: {r['id_overlap_train']} ids overlap with train_id")
        for fac in MUST_BE_UNSEEN.get(name, []):
            key = f"seen_{fac}_%"
            if key in r and r[key] > 0:
                problems.append(f"{name}: {r[key]}% of samples have a {fac} seen in training")

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT_DIR, "split_check.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(tab.to_string(index=False))

    # class balance -> how far weighted-F1 can drift from macro-F1
    cls = [c for c in tab.columns if c.startswith("cls_")]
    share = tab.set_index("split")[cls].div(tab.set_index("split")[cls].sum(1), axis=0) * 100
    print("\nClass share per split (%):\n", share.round(1).to_string())

    verdict = "PASS: pool = official splits (minus invalid samples listed above)" if not problems \
        else "CHECK:\n  - " + "\n  - ".join(problems)
    print("\n" + verdict)
    with open(os.path.join(OUT_DIR, "split_check.md"), "w") as f:
        f.write("# CSI-Bench split check\n\n" + tab.to_markdown(index=False) +
                "\n\n## Class share per split (%)\n\n" + share.round(1).to_markdown() +
                "\n\n## Verdict\n\n" + verdict.replace("\n", "\n\n") + "\n")
    print("Saved to", OUT_DIR)


if __name__ == "__main__":
    main()
