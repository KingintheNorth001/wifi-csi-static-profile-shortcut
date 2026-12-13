"""MM-Fi journal summary: collects all experiment folders (s1/s2/s3) into the CSI-Bench table layout.

Columns (macro-F1 %, mean ± std over seeds; a seed's OOD mean pairs the same seed across settings):
    ID (S1)        official S1 random-split test            (seen subjects and rooms)
    ID (test_id)   held-out training-domain sequences, mean over s1/s2/s3 (same models as the OOD columns)
    Cross-subject  official S2 test (unseen subjects, seen rooms)
    Cross-env      official S3 test (unseen room E04 + unseen subjects)
    OOD mean       mean(Cross-subject, Cross-env)
    Gap            ID (S1) − OOD mean
t1 (diagnostic within-recording view) gets its own tables (Table 2t, 5t): ID = same recording, later frames;
unseen recording = test_s1_random; unseen room = test_cross_env (E04).
Stages cut from the plan (c14, c16, c11, c07, extras) are listed once as 'skipped by plan', not as missing.
Missing folders/files are skipped with a note, so it is safe to run at any time while the queue is running.

Output: <runs>/all/journal_summary/summary.md, tables.xlsx, csv/*.csv
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mmfi_data as MD  # noqa: E402

R = MD.RUNS_ROOT
OUT = os.path.join(R, "all", "journal_summary")
OFF = MD.OFFICIAL_TEST                                    # s1 -> test_s1_random, s2 -> test_cross_user, s3 -> test_cross_env
COLS = ["ID (S1)", "ID (test_id)", "Cross-subject", "Cross-env", "OOD mean", "Gap (ID-OOD)"]
NOTES, TABLES = [], {}
ALL_ST = MD.SETTINGS + MD.DIAG_SETTINGS
T1 = MD.DIAG_SETTINGS[0]                                  # "t1"
T1_COLS = {"test_id": "t1 ID (same recording)", "test_s1_random": "t1 unseen recording", "test_cross_env": "t1 unseen room (E04)"}
SKIPPED = ("cross_architecture_results", "noise_robustness", "tta_drift_best", "subcarrier_masking",
           "input_ablation_results", "r1_nogate_results", "shortcut_invariant_results", "motion_frontend_results",
           "feasibility_results")                         # cut from the MM-Fi plan (2026-12-02)


def ms(v):
    v = pd.Series(v, dtype=float).dropna()
    if not len(v):
        return ""
    return f"{v.mean():.2f} ± {v.std():.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def read(st, exp, fname):
    p = os.path.join(R, st, exp, fname)
    if os.path.exists(p):
        return pd.read_csv(p)
    NOTES.append(f"skipped by plan: {exp}" if exp in SKIPPED else f"missing: {st}/{exp}/{fname}")
    return None


def long_to_seed_split(df, key, val="macro_f1", scale=100.0):
    """long rows (key..., seed, split, val) -> {(key, seed): {split: value %}}"""
    out = {}
    if df is None:
        return out
    if "seed" not in df:
        df = df.assign(seed=42)
    for _, r in df.iterrows():
        k = tuple(r[c] for c in key) if isinstance(key, list) else r[key]
        out.setdefault((k, int(r["seed"])), {})[r["split"]] = float(r[val]) * scale
    return out


def wide_to_seed_split(df, key):
    out = {}
    if df is None:
        return out
    for _, r in df.iterrows():
        k = tuple(r[c] for c in key) if isinstance(key, list) else r[key]
        out[(k, int(r["seed"]))] = {c: float(r[c]) for c in df.columns if str(c).startswith("test_") and pd.notna(r[c])}
    return out


def combine(per_setting):
    """per_setting: {st: {(key, seed): {split: f1}}} -> per (key, seed) row with the 6 journal columns."""
    keys = sorted({ks for d in per_setting.values() for ks in d}, key=str)
    rows = []
    for k, seed in keys:
        g = lambda st, sp: per_setting.get(st, {}).get((k, seed), {}).get(sp, np.nan)
        r = {"key": k, "seed": seed, "ID (S1)": g("s1", OFF["s1"]),
             "ID (test_id)": np.nanmean([g(s, "test_id") for s in MD.SETTINGS]) if any(
                 not np.isnan(g(s, "test_id")) for s in MD.SETTINGS) else np.nan,
             "Cross-subject": g("s2", OFF["s2"]), "Cross-env": g("s3", OFF["s3"]),
             "ID s2 (same model)": g("s2", "test_id"), "ID s3 (same model)": g("s3", "test_id")}
        r["OOD mean"] = np.nanmean([r["Cross-subject"], r["Cross-env"]]) if not (
            np.isnan(r["Cross-subject"]) and np.isnan(r["Cross-env"])) else np.nan
        r["Gap (ID-OOD)"] = r["ID (S1)"] - r["OOD mean"]
        r["Gap s2 (same model)"] = r["ID s2 (same model)"] - r["Cross-subject"]
        r["Gap s3 (same model)"] = r["ID s3 (same model)"] - r["Cross-env"]
        rows.append(r)
    return pd.DataFrame(rows)


def table(per_seed, key_name="Model", extra_cols=()):
    if per_seed is None or not len(per_seed):
        return pd.DataFrame()
    cols = COLS + ["Gap s2 (same model)", "Gap s3 (same model)"] + list(extra_cols)
    g = per_seed.groupby("key", sort=False)
    t = pd.DataFrame({c: g[c].apply(ms) for c in cols if c in per_seed})
    t["seeds"] = g.size()
    t["_ood"] = g["OOD mean"].mean()
    t = t.sort_values("_ood", ascending=False).drop(columns="_ood")
    t.index = [" | ".join(map(str, k)) if isinstance(k, tuple) else str(k) for k in t.index]
    t.index.name = key_name
    return t


def t1_table(d, key_name="Model", rename=None):
    """d: {(key, seed): {split: f1}} for t1 -> mean ± std of ID / unseen recording / unseen room and gaps."""
    rows = []
    for (k, seed), v in d.items():
        k = rename.get(k, None) if rename else k
        if k is None:
            continue
        r = {"key": k, "seed": seed}
        r.update({c: v.get(sp, np.nan) for sp, c in T1_COLS.items()})
        r["Gap ID - unseen recording"] = r[T1_COLS["test_id"]] - r[T1_COLS["test_s1_random"]]
        r["Gap ID - unseen room"] = r[T1_COLS["test_id"]] - r[T1_COLS["test_cross_env"]]
        rows.append(r)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    ps = pd.DataFrame(rows)
    cols = list(T1_COLS.values()) + ["Gap ID - unseen recording", "Gap ID - unseen room"]
    g = ps.groupby("key", sort=False)
    t = pd.DataFrame({c: g[c].apply(ms) for c in cols})
    t["seeds"] = g.size()
    t["_o"] = g[T1_COLS["test_s1_random"]].mean()
    t = t.sort_values("_o", ascending=False).drop(columns="_o")
    t.index = [" | ".join(map(str, k)) if isinstance(k, tuple) else str(k) for k in t.index]
    t.index.name = key_name
    return t, ps


def add(name, df, note=""):
    if df is not None and len(df):
        TABLES[name] = (df, note)


# --------------------------------------------------------------------------------------------------------
def main():
    os.makedirs(os.path.join(OUT, "csv"), exist_ok=True)

    # Table 1: splits
    rows = []
    for st in ALL_ST:
        p = os.path.join(MD.INDEX_ROOT, st, "pool_info.json")
        if not os.path.exists(p):
            continue
        info = json.load(open(p))
        s = pd.read_csv(os.path.join(MD.INDEX_ROOT, st, "samples.csv"))
        tr = s.iloc[info["splits"]["train_id"]]
        for sp, idx in info["splits"].items():
            d = s.iloc[idx]
            rows.append({"setting": st, "split": sp, "windows": len(d), "sequences": d["sequence_id"].nunique(),
                         "subjects": d["dom_user"].nunique(), "rooms": d["dom_environment"].nunique(),
                         "subjects seen in train (%)": round(d["dom_user"].isin(set(tr["dom_user"])).mean() * 100, 1),
                         "rooms seen in train (%)": round(d["dom_environment"].isin(set(tr["dom_environment"])).mean() * 100, 1)})
    add("Table 1. MM-Fi splits (official P3 settings s1-s3; diagnostic within-recording view t1)", pd.DataFrame(rows).set_index(["setting", "split"]))

    # per-experiment per-seed results
    abl = {st: long_to_seed_split(read(st, "input_ablation_round2", "ablation_results.csv"), "config") for st in ALL_ST}
    abl1 = {st: long_to_seed_split(read(st, "input_ablation_results", "ablation_results.csv"), "config") for st in MD.SETTINGS}
    nog = {st: long_to_seed_split(read(st, "r1_nogate_results", "ablation_results.csv"), "config") for st in MD.SETTINGS}
    lw_raw = {st: read(st, "lightweight_cnn_robust", "results.csv") for st in ALL_ST}
    lw = {st: wide_to_seed_split(d, "config") for st, d in lw_raw.items()}
    xa = {st: long_to_seed_split(read(st, "cross_architecture_results", "results.csv"), ["arch", "transform"]) for st in MD.SETTINGS}
    dg = {st: wide_to_seed_split(read(st, "dg_baselines", "results.csv"), ["input", "method"]) for st in ALL_ST}
    abl_t1, lw_t1, dg_t1 = abl.pop(T1, {}), lw.pop(T1, {}), dg.pop(T1, {})

    # Table 2: main results
    pick = [("abl", "A_globalz_meangate", "Conference model (global-z, gated BiLSTM)"),
            ("abl", "C_scz_motiongate_timeaug", "R1: motion-centric gated BiLSTM"),
            ("nog", "C_scz_nogate_timeaug", "R1 without gate"),
            ("lw", "R1_robust", "R1 + robust training"),
            ("lw", "CNN_w8", "CNN_w8 (no robust training)"),
            ("lw", "CNN_w8_robust", "PROPOSED: motion-centric CNN_w8 + robust training"),
            ("lw", "CNN_w32", "CNN_w32"), ("lw", "CNN_w32_robust", "CNN_w32 + robust training")]
    src = {"abl": abl, "nog": nog, "lw": lw}
    main_ps = {st: {} for st in MD.SETTINGS}
    for s, cfg, disp in pick:
        for st in MD.SETTINGS:
            for (k, seed), v in src[s][st].items():
                if k == cfg:
                    main_ps[st][(disp, seed)] = v
    ps = combine(main_ps)
    params = {}
    for st, d in lw_raw.items():
        if d is not None:
            params.update(dict(zip(d["config"], d["params"])))
    t2 = table(ps)
    if len(t2):
        t2.insert(0, "Params", [params.get(next((c for s_, c, dd in pick if dd == i), ""), "") for i in t2.index])
    add("Table 2. Main results (macro-F1 %)", t2, "ID (S1) = official S1 test; Cross-subject = S2; Cross-env = S3 (E04, also unseen subjects). "
        "Same-model gaps use each setting's held-out test_id.")
    if len(ps):
        ps.to_csv(os.path.join(OUT, "csv", "main_per_seed.csv"), index=False)

    # Table 2t: t1 within-recording view (CSI-Bench-style ID -> OOD on MM-Fi)
    rn = {cfg: disp for _, cfg, disp in pick}
    t2t, ps2t = t1_table({**abl_t1, **lw_t1}, rename=rn)
    if len(t2t):
        t2t.insert(0, "Params", [params.get(next((c for s_, c, dd in pick if dd == i), ""), "") for i in t2t.index])
    add("Table 2t. Within-recording view t1 (macro-F1 %): ID = same recording, later frames", t2t,
        "Train on frames 1-150 of E01-E03 recordings that are not official S1 test pairs; test_id = frames 201-275 of the "
        "same recordings; unseen recording = official S1 test pairs (seen rooms); unseen room = E04.")
    if len(ps2t):
        ps2t.to_csv(os.path.join(OUT, "csv", "t1_main_per_seed.csv"), index=False)

    # Table 3: input ablation (round 2 = 100 ep, 3 seeds; round 1 = 40 ep, 1 seed)
    t3a, t3b = table(combine(abl), "config"), table(combine(abl1), "config")
    if len(t3a):
        t3a["round"] = "round 2 (100 ep, 3 seeds)"
    if len(t3b):
        t3b["round"] = "round 1 (40 ep, 1 seed)"
    add("Table 3. Input-representation ablation", pd.concat([t3b, t3a]))

    # Table 4 / 4b: cross-architecture
    psx = combine(xa)
    t4 = table(psx, "arch | transform")
    add("Table 4. Cross-architecture: original (global_z) vs motion-centric (sc_z) input", t4)
    if len(psx):
        g = psx.assign(arch=[k[0] for k in psx["key"]], tf=[k[1] for k in psx["key"]]).groupby(["arch", "tf"])[
            ["OOD mean", "ID (S1)", "Cross-subject", "Cross-env"]].mean()
        d = []
        for a in sorted({i[0] for i in g.index}):
            if (a, "global_z") in g.index and (a, "sc_z") in g.index:
                G, S = g.loc[(a, "global_z")], g.loc[(a, "sc_z")]
                d.append({"arch": a, "OOD global_z": G["OOD mean"], "OOD sc_z": S["OOD mean"],
                          "Δ OOD": S["OOD mean"] - G["OOD mean"], "Δ Cross-subject": S["Cross-subject"] - G["Cross-subject"],
                          "Δ Cross-env": S["Cross-env"] - G["Cross-env"], "Δ ID (S1)": S["ID (S1)"] - G["ID (S1)"]})
        add("Table 4b. Effect of motion-centric input per architecture", pd.DataFrame(d).set_index("arch").round(2))

    # Table 5: DG baselines
    add("Table 5. Domain-generalization baselines (CNN_w8 backbone)", table(combine(dg), "input | method"),
        "DANN adversaries on user and environment (MM-Fi has one receiver); GroupDRO / CORAL groups = environment.")

    add("Table 5t. DG baselines in the within-recording view t1", t1_table(dg_t1, "input | method")[0],
        "If the shortcut persists, global_z keeps a large ID - unseen-recording gap for every DG method.")

    # Table 6: robustness of lightweight models (test_id of each setting under corruption)
    rows = []
    for st, d in lw_raw.items():
        if d is None:
            continue
        rc = [c for c in d.columns if c.startswith("rob_")]
        for cfg, g in d.groupby("config"):
            r = {"setting": st, "config": cfg, "Params": int(g["params"].iloc[0]), "Clean ID (test_id)": ms(g["test_id"])}
            r.update({f"ID @ {c[4:]}": ms(g[c]) for c in rc})
            rows.append(r)
    add("Table 6. Robustness of lightweight models (test_id under corruption)", pd.DataFrame(rows).set_index(["setting", "config"]) if rows else None)

    # Table 7 / 7b: corruption robustness A vs R1
    for st in MD.SETTINGS:
        fam = read(st, "noise_robustness", "robustness_family_drop.csv")
        add(f"Table 7 [{st}]. Mean F1 drop per corruption family (baseline vs R1)", fam.set_index(fam.columns[0]) if fam is not None else None)
        rs = read(st, "noise_robustness", "robustness_summary.csv")
        if rs is not None and "corruption" in rs:
            add(f"Table 7b [{st}]. Controlled static-shift test", rs[rs["corruption"].isin(["clean", "static_shift"])].set_index(rs.columns[0]))

    # Table 8 / per-class / drift
    for st in MD.SETTINGS:
        tt = read(st, "tta_drift_best", "tta_summary.csv")
        add(f"Table 8 [{st}]. Source-free test-time adaptation on R1", tt.set_index(tt.columns[0]) if tt is not None else None)
        pc = read(st, "tta_drift_best", "per_class_f1_per_seed.csv")
        if pc is not None:
            g = pc[pc["split"] != "test_id"].drop(columns=["seed"]).groupby("split").mean().T.round(1)
            g["ID (test_id)"] = pc[pc["split"] == "test_id"].drop(columns=["seed", "split"]).mean().round(1)
            add(f"Table 9 [{st}]. Per-class F1 of R1 (OOD vs ID)", g.sort_values(g.columns[0]))
        dr = read(st, "tta_drift_best", "gate_drift_groups.csv")
        if dr is not None and {"seed", "drift_l1", "f1_drop"} <= set(dr.columns):
            from scipy.stats import spearmanr
            rr = [{"seed": s, "groups": len(g), "Spearman rho (drift vs F1 drop)": round(spearmanr(g["drift_l1"], g["f1_drop"])[0], 3),
                   "p-value": round(spearmanr(g["drift_l1"], g["f1_drop"])[1], 5)} for s, g in dr.groupby("seed")]
            add(f"Table 10b [{st}]. Gate drift vs F1 drop (R1, one group per subject|room)", pd.DataFrame(rr).set_index("seed"))

    # Table 10: subcarrier masking
    for st in MD.SETTINGS:
        mk = read(st, "subcarrier_masking", "masking_summary.csv")
        add(f"Table 10 [{st}]. Subcarrier masking: gate faithfulness and importance stability", mk.set_index(list(mk.columns[:2])) if mk is not None else None)

    # Table 11: edge
    e = os.path.join(R, "all", "edge_benchmark", "edge_benchmark.csv")
    if os.path.exists(e):
        add("Table 11. CPU efficiency (batch 1, one 3x114x500 window)", pd.read_csv(e).set_index("model"))

    # Table 12: negative / partial results
    neg = []
    for exp, label in (("shortcut_invariant_results", "Static-profile swap + consistency"),
                       ("motion_frontend_results", "Zero-DC filter-bank front-end + Doppler")):
        ps12 = combine({st: long_to_seed_split(read(st, exp, "results.csv"), "config") for st in MD.SETTINGS})
        t = table(ps12, "Variant")
        if len(t):
            t.insert(0, "Experiment", label)
            neg.append(t)
    for st in MD.SETTINGS:
        tr = read(st, "feasibility_results", "tta_results.csv")
        if tr is not None and {"split", "method", "macro_f1"} <= set(tr.columns):
            t = tr.pivot_table(index="method", columns="split", values="macro_f1") * (100 if tr["macro_f1"].max() <= 1 else 1)
            t.insert(0, "Experiment", f"TTA on conference model [{st}]")
            neg.append(t.round(2))
    if neg:
        add("Table 12. Other negative / partial results", pd.concat(neg))

    # Table 13: static-profile probe;  Table 14: sequence level
    p = os.path.join(R, "all", "analysis", "static_profile_probe.csv")
    if os.path.exists(p):
        add("Table 13. Static-profile probe (logistic regression, group-disjoint 5-fold)",
            pd.read_csv(p)[["descriptor", "target", "chance_acc", "acc", "macro_f1"]].set_index(["descriptor", "target"]))
    p = os.path.join(R, "all", "analysis", "sequence_level.csv")
    if os.path.exists(p):
        sq = pd.read_csv(p)
        def role(r):
            if r["setting"] == T1:
                return T1_COLS.get(r["split"], r["split"])
            if r["split"] == "test_id":
                return f"test_id {r['setting']}"
            return {"s1": "ID (S1)", "s2": "Cross-subject", "s3": "Cross-env"}[r["setting"]]
        sq["role"] = sq.apply(role, axis=1)
        roles = ["ID (S1)", "Cross-subject", "Cross-env"] + list(T1_COLS.values())
        rows, rows_b = [], []
        for (exp, cfg), g in sq.groupby(["experiment", "config"]):
            r = {"experiment": exp, "config": cfg}
            rb = dict(r)
            for ro in roles:
                gg = g[(g["role"] == ro)]
                r[f"{ro} win"], r[f"{ro} seq"] = ms(gg["win_f1"]), ms(gg["seq_f1"])
                rb[f"{ro} acc"], rb[f"{ro} wF1"] = ms(gg["win_acc"]), ms(gg["win_wf1"])
            cs, ce = g[g["role"] == "Cross-subject"].groupby("seed")["seq_f1"].mean(), g[g["role"] == "Cross-env"].groupby("seed")["seq_f1"].mean()
            r["OOD mean seq"] = ms((cs + ce) / 2) if len(cs) and len(ce) else ""
            rows.append(r)
            rows_b.append(rb)
        add("Table 14. Window- vs sequence-level macro-F1 (softmax averaged over the 10 windows of a recording)",
            pd.DataFrame(rows).set_index(["experiment", "config"]))
        add("Table 14b. Window-level accuracy and weighted-F1 (for comparison with published MM-Fi / CSI-Bench numbers)",
            pd.DataFrame(rows_b).set_index(["experiment", "config"]))

    # write
    md = ["# MM-Fi journal results summary", "",
          "Macro-F1 (%) as mean ± std over seeds. Official MM-Fi P3 (27 actions). One model per setting: "
          "S1 random split (ID), S2 cross-subject, S3 cross-environment (E04, also unseen subjects). "
          "OOD mean = mean(Cross-subject, Cross-env); Gap = ID (S1) − OOD mean. Chance = 3.7 %.", ""]
    with pd.ExcelWriter(os.path.join(OUT, "tables.xlsx")) as xw:
        for i, (name, (df, note)) in enumerate(TABLES.items()):
            md += [f"## {name}", ""] + ([note, ""] if note else []) + [df.to_markdown(), ""]
            fn = f"{i:02d}_" + "".join(ch if ch.isalnum() else "_" for ch in name.split(".")[0] + name.split("[")[-1][:3])
            df.to_csv(os.path.join(OUT, "csv", fn + ".csv"))
            df.to_excel(xw, sheet_name=fn[:31])
    sk = sorted({n for n in NOTES if n.startswith("skipped")})
    mi = sorted({n for n in NOTES if not n.startswith("skipped")})
    if sk:
        md += ["## Stages skipped by plan (MM-Fi is a secondary dataset)", ""] + [f"- {n[17:]}" for n in sk] + [""]
    if mi:
        md += ["## Missing inputs", ""] + [f"- {n}" for n in mi]
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"{len(TABLES)} tables -> {OUT}\\summary.md ({len(mi)} missing inputs, {len(sk)} skipped by plan)")


if __name__ == "__main__":
    main()
