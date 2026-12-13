"""Static-profile probe: is the per-subcarrier static amplitude a DOMAIN fingerprint rather than an ACTION cue?

For every window of the MM-Fi pool (globally z-scored [3, 114, 500], i.e. the baseline input) two
342-dim descriptors are computed:
    static  = temporal mean per (antenna, subcarrier)          -> what global-z keeps and sc_z removes
    motion  = log temporal std per (antenna, subcarrier)       -> what the motion gate / sc_z input sees
A standardised multinomial logistic regression is probed on three targets, always with group-disjoint folds so
that the answer cannot come from memorising the same sequence:
    room     5-fold GroupKFold over subjects    (chance 25 %)
    subject  5-fold GroupKFold over actions     (chance 2.5 %; subjects are nested in rooms)
    action   5-fold GroupKFold over subjects    (chance 3.7 %)
Window-level macro-F1 and accuracy are reported (mean +- std over folds).
Output: <runs>/analysis/static_profile_probe.csv / .md
"""
import os, sys, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mmfi_data as MD  # noqa: E402


def main():
    t0 = time.time()
    pool = MD.pool_dir("s1")                     # windows / labels / domains are identical in every setting
    data = MD.open_pool(pool)
    s = pd.read_csv(os.path.join(pool, "samples.csv"))
    N = len(data)
    static, motion = np.empty((N, 342), np.float32), np.empty((N, 342), np.float32)
    for j in range(N):
        x = data[j]
        static[j] = x.mean(axis=2).ravel()
        motion[j] = np.log(x.std(axis=2) + 1e-4).ravel()
    print(f"[probe] descriptors for {N} windows in {time.time() - t0:.0f} s")
    room, subj, act = s["dom_environment"].values, s["dom_user"].values, s["activity"].values
    tasks = [("room", room, subj, 0.25), ("subject", subj, act, 1 / 40), ("action", act, subj, 1 / 27)]
    rows = []
    for feat_name, X in (("static", static), ("motion", motion)):
        for task, y, groups, chance in tasks:
            f1s, accs = [], []
            for tr, te in GroupKFold(5).split(X, y, groups):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
                clf.fit(X[tr], y[tr])
                p = clf.predict(X[te])
                f1s.append(f1_score(y[te], p, average="macro", zero_division=0) * 100)
                accs.append(accuracy_score(y[te], p) * 100)
            rows.append(dict(descriptor=feat_name, target=task, chance_acc=round(chance * 100, 1),
                             acc=f"{np.mean(accs):.1f} ± {np.std(accs):.1f}",
                             macro_f1=f"{np.mean(f1s):.1f} ± {np.std(f1s):.1f}",
                             acc_mean=np.mean(accs), f1_mean=np.mean(f1s)))
            print(f"  {feat_name:6s} -> {task:7s} acc {np.mean(accs):5.1f} (chance {chance*100:.1f}) | F1 {np.mean(f1s):5.1f}")
    df = pd.DataFrame(rows)
    out = MD.out_dir("analysis", "all")
    df.to_csv(os.path.join(out, "static_profile_probe.csv"), index=False)
    with open(os.path.join(out, "static_profile_probe.md"), "w", encoding="utf-8") as f:
        f.write("## Static-profile probe (logistic regression, group-disjoint 5-fold)\n\n")
        f.write(df[["descriptor", "target", "chance_acc", "acc", "macro_f1"]].to_markdown(index=False) + "\n")
    print(f"[probe] saved to {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
