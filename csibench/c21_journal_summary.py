"""
Journal Results Summary (CSI-Bench)
===================================
Collects the important results from all experiment folders and writes:

  journal_summary/summary.md        all tables + headline numbers (Markdown)
  journal_summary/tables.xlsx       one sheet per table
  journal_summary/csv/*.csv         one CSV per table
  journal_summary.zip

All numbers are macro-F1 (%) as mean ± std over seeds unless noted.
OOD mean = average of cross-env, cross-user, cross-device, cross-user-env.
Missing folders are skipped with a note, so it is safe to run at any time.
"""

import os
import glob
import json
import shutil

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ============================================================
# CONFIG: folder names of each experiment (searched under ROOTS)
# ============================================================

ROOTS = ["/kaggle/working", "/kaggle/input"]
OUT_DIR = "/kaggle/working/journal_summary"

FOLDERS = {
    "pool": "csibench_domain_pool",
    "round2": "input_ablation_round2",
    "round1": "input_ablation_results",
    "nogate": "r1_nogate_results",
    "lightweight": "lightweight_cnn_robust",
    "cross_arch": "cross_architecture_results",
    "dg": "dg_baselines",
    "noise": "noise_robustness",
    "tta": "tta_drift_best",
    "masking": "subcarrier_masking",
    "edge": "edge_benchmark",
    "sps": "shortcut_invariant_results",
    "frontend": "motion_frontend_results",
    "feas": "feasibility_results",
}

ID = "test_id"
OOD = ["test_cross_env", "test_cross_user", "test_cross_device", "test_cross_user_env"]
SPLIT_NAMES = {"test_id": "ID", "test_cross_env": "Cross-env", "test_cross_user": "Cross-user",
               "test_cross_device": "Cross-device", "test_cross_user_env": "Cross-user-env"}

NOTES = []


# ============================================================
# HELPERS
# ============================================================

def find(key, fname):
    for root in ROOTS:
        hits = glob.glob(os.path.join(root, "**", FOLDERS[key], "**", fname), recursive=True) + \
               glob.glob(os.path.join(root, "**", FOLDERS[key], fname), recursive=True)
        if hits:
            return sorted(set(hits))[0]
    NOTES.append(f"Missing: {FOLDERS[key]}/{fname}")
    return None


def read(key, fname):
    p = find(key, fname)
    return pd.read_csv(p) if p else None


def pct(s):
    s = pd.to_numeric(s, errors="coerce")
    return s * 100 if s.max() <= 1.0001 else s


def ms(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    if len(x) == 0:
        return ""
    return f"{x.mean():.2f} ± {x.std():.2f}" if len(x) > 1 else f"{x.mean():.2f}"


def wide_from_long(df, keys, split_col="split", val_col="macro_f1"):
    """Long (one row per split) -> wide per (keys + seed)."""
    d = df.copy()
    d[val_col] = pct(d[val_col])
    return d.pivot_table(index=keys + ["seed"], columns=split_col, values=val_col).reset_index()


def summarize_wide(w, keys, extra_first=None):
    """w: one row per (keys, seed) with split columns -> mean ± std table."""
    w = w.copy()
    ood = [c for c in OOD if c in w.columns]
    w["OOD mean"] = w[ood].mean(axis=1)
    if ID in w.columns:
        w["Gap (ID-OOD)"] = w[ID] - w["OOD mean"]
    cols = [c for c in [ID] + ood + ["OOD mean", "Gap (ID-OOD)"] if c in w.columns]
    rows = []
    for k, g in w.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        r = dict(zip(keys, k))
        if extra_first:
            for c in extra_first:
                if c in g:
                    r[c] = g[c].iloc[0]
        for c in cols:
            r[SPLIT_NAMES.get(c, c)] = ms(g[c])
        r["_ood"] = g["OOD mean"].mean()
        r["seeds"] = len(g)
        rows.append(r)
    t = pd.DataFrame(rows)
    return t


def md(df, title, note=None):
    if df is None or len(df) == 0:
        return f"## {title}\n\n_Not available._\n\n"
    try:
        body = df.to_markdown(index=False)
    except Exception:
        body = "```\n" + df.to_string(index=False) + "\n```"
    return f"## {title}\n\n" + (f"{note}\n\n" if note else "") + body + "\n\n"


# ============================================================
# TABLES
# ============================================================

def t_dataset():
    p = find("pool", "pool_info.json")
    s = find("pool", "samples.csv")
    if not p or not s:
        return None
    info = json.load(open(p))
    df = pd.read_csv(s, low_memory=False)
    train = set(df.iloc[info["splits"]["train_id"]]["id"].astype(str))
    rows = []
    for name in ["train_id", "val_id", ID] + OOD:
        if name not in info["splits"]:
            continue
        d = df.iloc[info["splits"][name]]
        d = d[d["valid"]]
        r = {"Split": name, "Samples": len(d)}
        for c in ["dom_user", "dom_environment", "dom_device"]:
            r[c[4:] + "s"] = d[c].nunique()
        if name != "train_id":
            r["ID overlap w/ train"] = len(set(d["id"].astype(str)) & train)
        rows.append(r)
    return pd.DataFrame(rows)


def load_round2_style(key):
    df = read(key, "ablation_results.csv")
    if df is None or "seed" not in df:
        return None
    return wide_from_long(df, ["config"]).merge(df.groupby("config")["params"].first().reset_index(), on="config")


def t_main():
    parts = []
    r2 = load_round2_style("round2")
    if r2 is not None:
        m = {"A_globalz_meangate": "Conference model (global-z, gated BiLSTM)",
             "C_scz_motiongate_timeaug": "R1: motion-centric gated BiLSTM"}
        r2 = r2[r2["config"].isin(m)].assign(Model=lambda d: d["config"].map(m))
        parts.append(r2)
    ng = load_round2_style("nogate")
    if ng is not None:
        parts.append(ng.assign(Model="R1 without gate"))
    lw = read("lightweight", "results.csv")
    if lw is not None:
        m = {"CNN_w8_robust": "PROPOSED: motion-centric CNN_w8 + robust training",
             "CNN_w8": "CNN_w8 (no robust training)", "CNN_w32_robust": "CNN_w32 + robust training",
             "CNN_w32": "CNN_w32 (680K)", "R1_robust": "R1 + robust training"}
        lw = lw[lw["config"].isin(m)].assign(Model=lambda d: d["config"].map(m))
        parts.append(lw)
    if not parts:
        return None
    w = pd.concat(parts, ignore_index=True)
    t = summarize_wide(w, ["Model"], extra_first=["params"]).rename(columns={"params": "Params"})
    return t.sort_values("_ood", ascending=False).drop(columns="_ood")


def t_input_ablation():
    out = []
    r1 = read("round1", "ablation_results.csv")
    if r1 is not None:
        r1 = r1.assign(seed=r1.get("seed", 42))
        w = wide_from_long(r1, ["config"])
        out.append(summarize_wide(w, ["config"]).assign(round="round 1 (40 ep, 1 seed)"))
    r2 = load_round2_style("round2")
    if r2 is not None:
        out.append(summarize_wide(r2, ["config"]).assign(round="round 2 (100 ep, 3 seeds)"))
    if not out:
        return None
    return pd.concat(out).sort_values(["round", "_ood"], ascending=[True, False]).drop(columns="_ood")


def t_cross_arch():
    df = read("cross_arch", "results.csv")
    if df is None:
        return None, None
    w = wide_from_long(df, ["arch", "transform"])
    t = summarize_wide(w, ["arch", "transform"]).drop(columns="_ood")
    w["OOD"] = w[[c for c in OOD if c in w]].mean(axis=1)
    m = w.groupby(["arch", "transform"])[["OOD", ID]].mean().unstack("transform")
    delta = pd.DataFrame({
        "OOD global_z": m[("OOD", "global_z")], "OOD sc_z": m[("OOD", "sc_z")],
        "Δ OOD": m[("OOD", "sc_z")] - m[("OOD", "global_z")],
        "Δ ID": m[(ID, "sc_z")] - m[(ID, "global_z")]}).round(2).reset_index()
    return t, delta


def t_dg():
    df = read("dg", "results.csv")
    if df is None:
        return None
    t = summarize_wide(df, ["input", "method"])
    return t.sort_values(["input", "_ood"], ascending=[False, False]).drop(columns="_ood")


def t_robust_lightweight():
    lw = read("lightweight", "results.csv")
    if lw is None:
        return None
    rob = [c for c in lw.columns if c.startswith("rob_")]
    g = lw.groupby("config")
    t = pd.DataFrame({"Params": g["params"].first(), "Clean ID": g[ID].apply(ms)})
    for c in rob:
        t[c.replace("rob_", "ID @ ")] = g[c].apply(ms)
    return t.reset_index()


def t_noise_family():
    df = read("noise", "robustness_per_seed.csv")
    if df is None:
        return None
    d = df[df.corruption != "clean"]
    t = d.groupby(["split", "corruption", "model"])["drop"].mean().unstack("model").round(2).reset_index()
    return t


def t_static_shift():
    df = read("noise", "robustness_per_seed.csv")
    if df is None:
        return None
    d = df[df.corruption.isin(["clean", "static_shift"])]
    g = d.groupby(["split", "corruption", "severity", "model"])["macro_f1"].apply(ms).unstack("model")
    return g.reset_index()


def t_tta():
    df = read("tta", "tta_per_seed.csv")
    if df is None:
        return None
    df["macro_f1"] = pct(df["macro_f1"])
    t = df.groupby(["split", "method"])["macro_f1"].apply(ms).unstack("method")
    order = [m for m in ["none", "full", "head", "se", "gate"] if m in t.columns]
    return t[order].reset_index()


def t_per_class():
    rows = []
    ca = read("cross_arch", "results.csv")
    if ca is not None:
        fc = [c for c in ca.columns if c.startswith("f1_")]
        d = ca[ca["split"].isin(OOD)]
        g = d.groupby(["arch", "transform"])[fc].mean() * (100 if d[fc].max().max() <= 1.0001 else 1)
        g.columns = [c[3:] for c in g.columns]
        rows.append(g.round(1).reset_index().assign(source="cross-arch (OOD mean)"))
    pc = read("tta", "per_class_f1_per_seed.csv")
    if pc is not None:
        d = pc[pc["split"].isin(OOD)].drop(columns=["seed", "split"])
        r = (d.mean() * (100 if d.max().max() <= 1.0001 else 1)).round(1).to_frame().T
        r.insert(0, "arch", "R1 (gated BiLSTM)"); r.insert(1, "transform", "sc_z")
        rows.append(r.assign(source="R1 (OOD mean)"))
    return pd.concat(rows, ignore_index=True) if rows else None


def t_gate_analysis():
    out = {}
    mk = read("masking", "masking_summary_per_seed.csv")
    if mk is not None:
        met = ["rho_gate_vs_importance", "rho_importance_vs_ID", "rho_gate_vs_ID_gate"]
        out["masking"] = mk.groupby(["model", "split"])[met].agg(ms).reset_index()
    gd = read("tta", "gate_drift_groups.csv")
    if gd is not None:
        rows = []
        for seed, d in gd.groupby("seed"):
            rho, p = spearmanr(d["gate_drift_l1"], d["f1_drop_vs_id"])
            rows.append({"seed": seed, "groups": len(d), "Spearman rho (drift vs F1 drop)": round(rho, 3),
                         "p-value": f"{p:.2g}"})
        out["drift"] = pd.DataFrame(rows)
    return out


def t_edge():
    df = read("edge", "edge_benchmark.csv")
    if df is None:
        return None, None
    hw = find("edge", "hardware.json")
    hwtxt = None
    if hw:
        h = json.load(open(hw))
        hwtxt = f"Hardware: {h.get('cpu')} | {h.get('cores')} cores | torch {h.get('torch')}"
    keep = [c for c in ["model", "params", "size_fp32_kb", "MMACs", "act_peak_kb",
                        "lat_1thr_ms", "lat_1thr_p95_ms", "lat_allthr_ms"] if c in df]
    return df[keep], hwtxt


def t_negative():
    rows = []
    fe = read("feas", "tta_results.csv")
    if fe is not None:
        fe["macro_f1"] = pct(fe["macro_f1"])
        for m, g in fe.groupby("method"):
            rows.append({"Experiment": "TTA on conference model", "Variant": m,
                         "OOD mean": round(g[g["split"].isin(OOD)]["macro_f1"].mean(), 2)})
    for key, label in [("sps", "Static-profile swap + consistency (domain-val selection)"),
                       ("frontend", "Zero-DC filter-bank front-end + Doppler")]:
        df = read(key, "results.csv")
        if df is None:
            continue
        w = wide_from_long(df, ["config"])
        t = summarize_wide(w, ["config"])
        for _, r in t.iterrows():
            rows.append({"Experiment": label, "Variant": r["config"],
                         "OOD mean": r.get("OOD mean", ""), "ID": r.get("ID", "")})
    return pd.DataFrame(rows) if rows else None


# ============================================================
# HEADLINES
# ============================================================

def headlines(main, cross_delta, dg):
    h = []

    def val(t, name, col):
        r = t[t["Model"] == name]
        return float(r[col].iloc[0].split(" ± ")[0]) if len(r) and r[col].iloc[0] else None

    if main is not None:
        base = "Conference model (global-z, gated BiLSTM)"
        prop = "PROPOSED: motion-centric CNN_w8 + robust training"
        b_ood, p_ood = val(main, base, "OOD mean"), val(main, prop, "OOD mean")
        b_id, p_id = val(main, base, "ID"), val(main, prop, "ID")
        if b_ood and p_ood:
            h.append(f"- OOD macro-F1: conference model {b_ood:.1f} -> proposed {p_ood:.1f} "
                     f"(+{p_ood - b_ood:.1f} points, x{p_ood / b_ood:.2f}).")
        if b_id and p_id and b_ood and p_ood:
            h.append(f"- ID-OOD gap: {b_id - b_ood:.1f} -> {p_id - p_ood:.1f} points.")
    if cross_delta is not None:
        dl = cross_delta[cross_delta["arch"] != "ExtraTrees"]["Δ OOD"]
        if len(dl):
            h.append(f"- Change in OOD F1 from motion-centric input across deep architectures: "
                     f"{dl.min():+.1f} to {dl.max():+.1f} points.")
    if dg is not None:
        try:
            best_g = dg[dg["input"] == "global_z"]["OOD mean"].str.split(" ± ").str[0].astype(float).max()
            erm_s = dg[(dg["input"] == "sc_z") & (dg["method"] == "ERM")]["OOD mean"].str.split(" ± ").str[0].astype(float).iloc[0]
            h.append(f"- Best DG method on the original input reaches {best_g:.1f} OOD F1, "
                     f"vs {erm_s:.1f} for plain ERM on the motion-centric input.")
        except Exception:
            pass
    return "\n".join(h)


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(os.path.join(OUT_DIR, "csv"), exist_ok=True)
    tables = {}
    tables["T1_dataset_splits"] = t_dataset()
    tables["T2_main_results"] = t_main()
    tables["T3_input_ablation"] = t_input_ablation()
    tables["T4_cross_architecture"], tables["T4b_cross_architecture_delta"] = t_cross_arch()
    tables["T5_dg_baselines"] = t_dg()
    tables["T6_robustness_lightweight"] = t_robust_lightweight()
    tables["T7_noise_mean_drop"] = t_noise_family()
    tables["T7b_static_shift"] = t_static_shift()
    tables["T8_tta"] = t_tta()
    tables["T9_per_class_ood"] = t_per_class()
    ga = t_gate_analysis()
    tables["T10_masking"] = ga.get("masking")
    tables["T10b_gate_drift"] = ga.get("drift")
    tables["T11_edge"], hwtxt = t_edge()
    tables["T12_negative_results"] = t_negative()

    titles = {
        "T1_dataset_splits": "Table 1. CSI-Bench HAR splits and domain counts",
        "T2_main_results": "Table 2. Main results (macro-F1 %, mean ± std over seeds)",
        "T3_input_ablation": "Table 3. Input-representation ablation",
        "T4_cross_architecture": "Table 4. Cross-architecture: original (global_z) vs motion-centric (sc_z) input",
        "T4b_cross_architecture_delta": "Table 4b. Effect of motion-centric input per architecture",
        "T5_dg_baselines": "Table 5. Domain-generalization baselines (CNN_w8 backbone)",
        "T6_robustness_lightweight": "Table 6. Robustness of lightweight models (ID test under corruption)",
        "T7_noise_mean_drop": "Table 7. Mean F1 drop per corruption family (conference model vs R1)",
        "T7b_static_shift": "Table 7b. Controlled static-shift test",
        "T8_tta": "Table 8. Source-free test-time adaptation on R1 (negative result)",
        "T9_per_class_ood": "Table 9. Per-class OOD F1",
        "T10_masking": "Table 10. Subcarrier masking: gate faithfulness and importance stability",
        "T10b_gate_drift": "Table 10b. Gate drift vs F1 drop (R1, one group per user|env|device)",
        "T11_edge": "Table 11. CPU efficiency (batch 1, one CSI window)",
        "T12_negative_results": "Table 12. Other negative / partial results",
    }

    text = "# CSI-Bench HAR: journal results summary\n\n"
    text += "Macro-F1 (%) as mean ± std over seeds. OOD mean = cross-env, cross-user, cross-device, cross-user-env.\n\n"
    hl = headlines(tables["T2_main_results"], tables["T4b_cross_architecture_delta"], tables["T5_dg_baselines"])
    if hl:
        text += "## Headline numbers\n\n" + hl + "\n\n"
    for k, t in tables.items():
        note = hwtxt if k == "T11_edge" else None
        text += md(t, titles[k], note)
        if t is not None and len(t):
            t.to_csv(os.path.join(OUT_DIR, "csv", f"{k}.csv"), index=False)
    if NOTES:
        text += "## Missing inputs\n\n" + "\n".join(f"- {n}" for n in NOTES) + "\n"

    with open(os.path.join(OUT_DIR, "summary.md"), "w") as f:
        f.write(text)
    try:
        with pd.ExcelWriter(os.path.join(OUT_DIR, "tables.xlsx")) as xw:
            for k, t in tables.items():
                if t is not None and len(t):
                    t.to_excel(xw, sheet_name=k[:31], index=False)
    except Exception as e:
        print("Excel export skipped:", e)
    shutil.make_archive(OUT_DIR, "zip", OUT_DIR)
    print(text)
    print("Saved:", OUT_DIR, "and", OUT_DIR + ".zip")


if __name__ == "__main__":
    main()