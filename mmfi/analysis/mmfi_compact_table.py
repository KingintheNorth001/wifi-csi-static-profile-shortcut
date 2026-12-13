"""
The ONE compact MM-Fi table for the paper (CPU, seconds).

Rows: conference model (global-z BiLSTM), CNN_w8 ERM global_z, CNN_w8 ERM sc_z, CNN_w8_robust (proposed),
      MixStyle sc_z (best DG, reference).
Cols: t1 diagnostic view (same recording / unseen recording / unseen room) and official S1/S2/S3 tests.
Metrics: macro-F1 window and sequence level, and sequence accuracy (all mean ± std over 3 seeds).
Weighted-F1 equals macro-F1 on MM-Fi (balanced classes), so it is not repeated.

Also: paired seed-level check sc_z vs global_z (CNN_w8 ERM) and Welch t-tests.
Input : <runs>/all/analysis/sequence_level.csv
Output: <runs>/all/journal_summary/mmfi_compact_table.{md,csv}
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mmfi_data as MD  # noqa: E402

R = MD.RUNS_ROOT
d = pd.read_csv(os.path.join(R, "all", "analysis", "sequence_level.csv"))

ROWS = [("Conference model (global-z BiLSTM)", "A_globalz_meangate"),
        ("CNN_w8, global-z (ERM)", "ERM|global_z"),
        ("CNN_w8, sc_z (ERM)", "ERM|sc_z"),
        ("ResNet-18, global-z (11.2M)", "ResNet18|global_z"),
        ("ResNet-18, sc_z (11.2M)", "ResNet18|sc_z"),
        ("CNN_w8_robust, sc_z (proposed, 43.9K)", "CNN_w8_robust"),
        ("MixStyle, sc_z (best DG)", "MixStyle|sc_z")]
COLS = [("t1 same recording", "t1", "test_id"), ("t1 unseen recording", "t1", "test_s1_random"),
        ("t1 unseen room", "t1", "test_cross_env"), ("S1 official", "s1", "test_s1_random"),
        ("S2 cross-subject", "s2", "test_cross_user"), ("S3 cross-env", "s3", "test_cross_env")]
METRICS = {"win_f1": "window macro-F1", "seq_f1": "sequence macro-F1", "seq_acc": "sequence accuracy"}


def cell(cfg, st, sp, m):
    v = d[(d.config == cfg) & (d.setting == st) & (d.split == sp)][m]
    if v.empty:
        return np.nan, np.nan, 0
    return v.mean(), v.std(), len(v)


out, md = [], ["# MM-Fi compact table (paper)", "",
               "Mean ± std over 3 seeds. Chance = 3.7% (27 actions). t1 = within-recording diagnostic split "
               "(train/test on different frames of the same recordings; unseen recording = official S1 test pairs; "
               "unseen room = E04). S1/S2/S3 = official MM-Fi P3 protocols (every official test item is an unseen "
               "(subject, action) recording). Weighted-F1 = macro-F1 here (balanced classes).", ""]
for m, mname in METRICS.items():
    tab = []
    for label, cfg in ROWS:
        r = {"Model": label}
        for cname, st, sp in COLS:
            mu, sd, n = cell(cfg, st, sp, m)
            r[cname] = f"{mu:.1f} ± {sd:.1f}" if n else "–"
            out.append(dict(metric=m, model=label, config=cfg, column=cname, mean=mu, std=sd, n=n))
        a, _, _ = cell(cfg, "t1", "test_id", m)
        b, _, _ = cell(cfg, "t1", "test_s1_random", m)
        r["t1 gap (same − unseen rec.)"] = f"{a - b:.1f}"
        tab.append(r)
    md += [f"## {mname} (%)", "", pd.DataFrame(tab).to_markdown(index=False), ""]

# sc_z vs global_z, same backbone (CNN_w8 ERM), Welch t over seeds
tests = []
for cname, st, sp in COLS:
    for m in ["win_f1", "seq_f1"]:
        x = d[(d.config == "ERM|sc_z") & (d.setting == st) & (d.split == sp)][m].values
        y = d[(d.config == "ERM|global_z") & (d.setting == st) & (d.split == sp)][m].values
        if len(x) and len(y):
            t, p = stats.ttest_ind(x, y, equal_var=False)
            tests.append(dict(column=cname, metric=m, sc_z=x.mean(), global_z=y.mean(), diff=x.mean() - y.mean(), p=p))
tt = pd.DataFrame(tests).round(3)
md += ["## sc_z vs global_z, same CNN_w8 backbone (ERM), Welch t over 3 seeds", "",
       "In-distribution (t1 same recording) is expected to DROP: the shortcut is removed.", "",
       tt.to_markdown(index=False), ""]

# same test for ResNet-18 (c22)
tests2 = []
for cname, st, sp in COLS:
    for m in ["win_f1", "seq_f1"]:
        x = d[(d.config == "ResNet18|sc_z") & (d.setting == st) & (d.split == sp)][m].values
        y = d[(d.config == "ResNet18|global_z") & (d.setting == st) & (d.split == sp)][m].values
        if len(x) and len(y):
            t, p = stats.ttest_ind(x, y, equal_var=False)
            tests2.append(dict(column=cname, metric=m, sc_z=x.mean(), global_z=y.mean(), diff=x.mean() - y.mean(), p=p))
md += ["## sc_z vs global_z, ResNet-18 (11.2M), Welch t over 3 seeds", "", pd.DataFrame(tests2).round(3).to_markdown(index=False), ""]

# how many DG x setting comparisons sc_z wins (official tests + t1 unseen rec / room, window F1)
wins, total = 0, 0
for meth in ["ERM", "DANN", "MixStyle", "GroupDRO", "CORAL"]:
    for cname, st, sp in COLS[1:]:
        a, _, n1 = cell(f"{meth}|sc_z", st, sp, "win_f1")
        b, _, n2 = cell(f"{meth}|global_z", st, sp, "win_f1")
        if n1 and n2:
            total += 1; wins += a > b
md += [f"sc_z > global_z in {wins}/{total} (DG method × OOD test) comparisons (window macro-F1).", ""]

os.makedirs(os.path.join(R, "all", "journal_summary"), exist_ok=True)
pd.DataFrame(out).to_csv(os.path.join(R, "all", "journal_summary", "mmfi_compact_table.csv"), index=False)
open(os.path.join(R, "all", "journal_summary", "mmfi_compact_table.md"), "w", encoding="utf-8").write("\n".join(md))
print("\n".join(md))
