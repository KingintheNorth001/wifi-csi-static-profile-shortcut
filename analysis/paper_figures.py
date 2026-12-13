"""Paper figures (static, PDF + PNG) from the final result tables.

Fig. input_ablation: ID vs OOD3 weighted-F1 for the ten k06 inputs (CSI-Bench, CNN_w8, 3 seeds).
Fig. mmfi_shortcut : MM-Fi t1 diagnostic, same recording -> unseen recording -> unseen room (sequence macro-F1).

usage: python analysis/paper_figures.py      -> figures/*.pdf|png
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)
K06 = os.path.join(ROOT, "results", "kaggle", "input_ablation_k06", "results.csv")
MMFI = os.path.join(ROOT, "results", "mmfi", "sequence_level.csv")

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (dataviz reference palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})


def style(ax):
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(OUT, name))


# ---------------------------------------------------------------- Fig. input ablation
def fig_input_ablation():
    d = pd.read_csv(K06)
    p = d.pivot_table(index=["input", "seed"], columns="split", values="weighted_f1")
    p["OOD3"] = p[["test_cross_device", "test_cross_env", "test_cross_user"]].mean(1)
    g = p.groupby("input").agg(["mean", "std"])
    removes = {"sc_z", "center_only", "sc_minmax", "first_diff", "highpass"}
    label = {"sc_z": "sc_z", "center_only": "centre only", "sc_minmax": "per-subcarrier min-max",
             "first_diff": "first difference", "highpass": "high-pass", "scale_only": "scale only",
             "global_z_staticaug": "global-z + static aug.", "sample_minmax": "per-sample min-max",
             "global_z": "global-z (CSI-Bench)", "static_only": "static profile only"}
    # label offsets (points) chosen to avoid collisions
    off = {"sc_z": (-6, 4, "right"), "center_only": (6, 3, "left"), "sc_minmax": (0, -8, "center"),
           "first_diff": (6, 4, "left"), "highpass": (-6, -9, "right"), "scale_only": (-6, 4, "right"),
           "global_z_staticaug": (6, 7, "left"), "sample_minmax": (-6, -2, "right"),
           "global_z": (-6, -8, "right"), "static_only": (-6, -3, "right")}
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    style(ax)
    for inp in g.index:
        rm = inp in removes
        x, y = g.loc[inp, ("test_id", "mean")], g.loc[inp, ("OOD3", "mean")]
        ax.errorbar(x, y, xerr=g.loc[inp, ("test_id", "std")], yerr=g.loc[inp, ("OOD3", "std")],
                    fmt="o" if rm else "s", ms=5.5, color=BLUE if rm else ORANGE, mec="white", mew=0.8,
                    elinewidth=0.8, capsize=0, zorder=3)
        dx, dy, ha = off[inp]
        ax.annotate(label[inp], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=6.5, color=INK, fontweight="bold" if inp == "sc_z" else "normal")
    ax.set_xlabel("In-distribution weighted-F1 (%)")
    ax.set_ylabel("OOD3 weighted-F1 (%)")
    ax.set_xlim(70, 98); ax.set_ylim(32, 67)
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=5.5, label="removes static profile"),
         plt.Line2D([], [], marker="s", ls="", color=ORANGE, mec="white", ms=5.5, label="keeps static profile")]
    ax.legend(handles=h, loc="lower left", frameon=False, fontsize=6.5, handletextpad=0.3, borderaxespad=0.2)
    save(fig, "fig_input_ablation")


# ---------------------------------------------------------------- Fig. MM-Fi shortcut
def fig_mmfi_shortcut():
    d = pd.read_csv(MMFI)
    d = d[d.setting == "t1"]
    splits = [("test_id", "Same\nrecording"), ("test_s1_random", "Unseen\nrecording"), ("test_cross_env", "Unseen\nroom")]
    panels = [("ResNet-18 (11.2M)", [("ResNet18|global_z", "global-z", ORANGE, "s", "-"),
                                     ("ResNet18|sc_z", "sc_z", BLUE, "o", "-")]),
              ("CNN_w8 (43.9K)", [("ERM|global_z", "global-z", ORANGE, "s", "-"),
                                  ("ERM|sc_z", "sc_z", BLUE, "o", "-"),
                                  ("CNN_w8_robust", "sc_z, robust (proposed)", BLUE, "D", "--")]),
              ("BiLSTM (90.6K, conference)", [("A_globalz_meangate", "global-z", ORANGE, "s", "-")])]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    for ax, (title, rows) in zip(axes, panels):
        style(ax)
        ax.axhline(100 / 27, color=INK2, lw=0.7, ls=":", zorder=1)
        ends, hand = [], []
        for cfg, lab, col, mk, ls in rows:
            s = d[d.config == cfg].groupby("split")["seq_f1"].agg(["mean", "std"])
            if s.empty:
                raise SystemExit(f"missing config {cfg}")
            m = [s.loc[k, "mean"] for k, _ in splits]
            e = [s.loc[k, "std"] for k, _ in splits]
            ax.errorbar(range(3), m, yerr=e, color=col, marker=mk, ls=ls, lw=1.6, ms=5, mec="white", mew=0.8,
                        elinewidth=0.8, capsize=0, zorder=3, label=lab)
            ax.annotate(f"{m[0]:.0f}", (0, m[0]), xytext=(-5, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=6.5, color=INK)
            ends.append(m[2])
            hand.append(plt.Line2D([], [], color=col, marker=mk, ls=ls, lw=1.6, ms=5, mec="white", label=lab))
        ys = sorted(range(len(ends)), key=lambda i: ends[i])
        pos = [ends[i] for i in ys]
        for j in range(1, len(pos)):
            pos[j] = max(pos[j], pos[j - 1] + 4.5)
        for j, i in enumerate(ys):
            ax.annotate(f"{ends[i]:.0f}", (2, ends[i]), xytext=(2.12, pos[j]), textcoords="data", ha="left",
                        va="center", fontsize=6.5, color=INK)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in splits])
        ax.set_xlim(-0.45, 2.45); ax.set_ylim(0, 100)
        ax.legend(handles=hand, loc="upper right", frameon=False, fontsize=6.5, handlelength=2.2)
    axes[0].set_ylabel("Sequence macro-F1 (%)")
    axes[1].annotate("chance 3.7%", (0.35, 100 / 27), xytext=(0, 3), textcoords="offset points", ha="center",
                     va="bottom", fontsize=6, color=INK2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_mmfi_shortcut")


# ---------------------------------------------------------------- Fig. profile swap
K08 = os.path.join(ROOT, "results", "kaggle", "shortcut_k08", "swap.csv")
MMFI_SWAP = os.path.join(ROOT, "results", "mmfi", "profile_swap.csv")
OTHER = "#d9d9d9"


def fig_profile_swap():
    """After the swap (own motion + a different-class donor's static profile), what does the model predict?"""
    k = pd.read_csv(K08)
    k = k[(k.split == "test_id") & (k.donor_mode == "any")].groupby("arm")[["acc_orig", "follow_motion", "follow_profile"]].mean()
    m = pd.read_csv(MMFI_SWAP)
    m = m[m.split == "test_id"].groupby(["model", "input"])[["seq_acc_orig", "seq_follow_motion", "seq_follow_profile"]].mean()
    m.columns = ["acc_orig", "follow_motion", "follow_profile"]
    panels = [("CSI-Bench, CNN_w8 (in-distribution test)", [
                  ("global-z", k.loc["global_z"]), ("global-z + static aug.", k.loc["global_z_staticaug"]),
                  ("sc_z", k.loc["sc_z"])]),
              ("MM-Fi, seen recordings (sequence level)", [
                  ("ResNet-18, global-z", m.loc[("ResNet18", "global_z")]),
                  ("CNN_w8, global-z", m.loc[("CNN_w8 ERM", "global_z")]),
                  ("static profile only", m.loc[("CNN_w8 ERM", "static_only")]),
                  ("CNN_w8, sc_z", m.loc[("CNN_w8 ERM", "sc_z")]),
                  ("ResNet-18, sc_z", m.loc[("ResNet18", "sc_z")])])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 1]})
    for ax, (title, rows) in zip(axes, panels):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for i, (lab, r) in enumerate(rows):
            y = len(rows) - 1 - i
            segs = [(r.follow_motion, BLUE, "white"), (r.follow_profile, ORANGE, "white"),
                    (100 - r.follow_motion - r.follow_profile, OTHER, INK2)]
            x0 = 0
            for w, col, tc in segs:
                ax.barh(y, w, left=x0, height=0.62, color=col, edgecolor="white", linewidth=1.0, zorder=2)
                if w >= 7 and col != OTHER:
                    ax.text(x0 + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=6.5, color=tc, zorder=3)
                x0 += w
            ax.plot([r.acc_orig] * 2, [y - 0.42, y + 0.42], color=INK, lw=1.4, zorder=4, solid_capstyle="butt")
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for l, _ in rows][::-1])
        ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(True, axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("Predictions after the profile swap (%)")
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE, label="own activity (follows motion)"),
         plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="donor's activity (follows profile)"),
         plt.Rectangle((0, 0), 1, 1, color=OTHER, label="other class"),
         plt.Line2D([], [], color=INK, lw=1.4, label="accuracy before swap")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=2.0, rect=(0, 0.06, 1, 1))
    save(fig, "fig_profile_swap")


# ---------------------------------------------------------------- Fig. profile variance (both datasets)
K09 = os.path.join(ROOT, "results", "kaggle", "leaderboard_k09")
MMFI_VAR = os.path.join(os.path.dirname(MMFI), "profile_variance_mmfi.csv")


def fig_profile_variance():
    """Share of variance (epsilon^2) each factor explains, static profile vs motion energy."""
    c = pd.read_csv(os.path.join(K09, "variance.csv"))
    m = pd.read_csv(MMFI_VAR)
    panels = [("CSI-Bench (55,684 windows, 591 recording conditions)", c, [
                  ("recording condition", "recording condition"), ("context (user+env+device)", "context (user+env+device)"),
                  ("device", "device"), ("user", "user"), ("environment", "environment"),
                  ("activity", "activity"), ("activity within context", "activity within context")]),
              ("MM-Fi (10,800 windows, 1,080 recordings)", m, [
                  ("recording", "recording"), ("subject", "subject"), ("room", "room"),
                  ("action", "action"), ("action within subject", "action within subject"),
                  ("action within room", "action within room")])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, (title, d, rows) in zip(axes, panels):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        v = d.pivot_table(index="factor", columns="feature", values="eps2")
        n = len(rows)
        for i, (lab, key) in enumerate(rows):
            y = n - 1 - i
            for dy, feat, col in [(0.19, "static profile", ORANGE), (-0.19, "motion energy (log std)", BLUE)]:
                val = max(v.loc[key, feat], 0) * 100
                ax.barh(y + dy, val, height=0.34, color=col, edgecolor="white", linewidth=0.8, zorder=2)
                ax.text(val + 1.2, y + dy, f"{val:.1f}" if val < 10 else f"{val:.0f}", va="center", fontsize=6, color=INK2)
        ax.set_yticks(range(n)); ax.set_yticklabels([l for l, _ in rows][::-1])
        ax.set_xlim(0, 105); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(True, axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("Variance explained, ε² (%)")
    h = [plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="static profile (per-subcarrier mean)"),
         plt.Rectangle((0, 0), 1, 1, color=BLUE, label="motion energy (per-subcarrier log std)")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(w_pad=2.0, rect=(0, 0.05, 1, 1))
    save(fig, "fig_profile_variance")


# ---------------------------------------------------------------- Fig. leaderboard inversion
def fig_leaderboard():
    d = pd.read_csv(os.path.join(K09, "leaderboard_with_k08.csv"))
    name = {"CNN_w8": "CNN", "CNN_w8_robust": "CNN-robust", "ResNet18": "ResNet-18", "Transformer": "Transformer", "ViT": "ViT"}
    specs = [("official_ID_wF1", "heldout_ID_mF1", "Official ID test, weighted-F1 (%)",
              "Held-out conditions, macro-F1 (%)", "a  Official ranking vs held-out conditions"),
             ("swap_official_follow_profile", "OOD3_wF1", "Follows the donor profile after swap (%)",
              "OOD3 weighted-F1 (%)", "b  Swap test predicts out-of-distribution score")]
    off = {  # (dx, dy, ha) in points, per panel
        0: {("ResNet18", "global_z"): (0, 6, "center"), ("ViT", "global_z"): None,
            ("Transformer", "global_z"): (-5, 5, "right"), ("CNN_w8", "global_z"): (-4, 3, "right"),
            ("CNN_w8_robust", "global_z"): (-4, -7, "right"), ("ResNet18", "sc_z"): (-4, -8, "right"),
            ("CNN_w8", "sc_z"): (4, 2, "left"), ("CNN_w8_robust", "sc_z"): (4, 2, "left"),
            ("Transformer", "sc_z"): (4, -6, "left"), ("ViT", "sc_z"): (4, 2, "left")},
        1: {("ResNet18", "global_z"): (-4, 3, "right"), ("ViT", "global_z"): (4, 4, "left"),
            ("Transformer", "global_z"): (4, -7, "left"), ("CNN_w8", "global_z"): (-4, -8, "right"),
            ("CNN_w8_robust", "global_z"): (4, 3, "left"), ("ResNet18", "sc_z"): (4, 3, "left"),
            ("CNN_w8", "sc_z"): None, ("CNN_w8_robust", "sc_z"): (5, -9, "left"),
            ("Transformer", "sc_z"): (4, -3, "left"), ("ViT", "sc_z"): (4, 2, "left")}}
    joint = {(0, "Transformer", "global_z"): "Transformer, ViT", (1, "CNN_w8_robust", "sc_z"): "CNN, CNN-robust"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for k, (ax, (xc, yc, xl, yl, title)) in enumerate(zip(axes, specs)):
        style(ax)
        for inp, col in [("global_z", ORANGE), ("sc_z", BLUE)]:
            s = d[d.input == inp]
            ax.scatter(s[xc], s[yc], s=34, color=col, edgecolor="white", linewidth=1.2, zorder=3,
                       label="global-z (CSI-Bench default)" if inp == "global_z" else "sc_z")
            for _, r in s.iterrows():
                o = off[k][(r.arch, r.input)]
                if o is None:
                    continue
                dx, dy, ha = o
                lab = joint.get((k, r.arch, r.input), name[r.arch])
                ax.annotate(lab, (r[xc], r[yc]), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, fontsize=6, color=INK2)
        from scipy.stats import spearmanr
        rho = spearmanr(d[xc], d[yc])[0]
        ax.text(*((0.03, 0.04, "left", "bottom") if k == 0 else (0.98, 0.97, "right", "top"))[:2], f"Spearman ρ = {rho:.2f} (n = {len(d)})", transform=ax.transAxes,
                ha="left" if k == 0 else "right", va="bottom" if k == 0 else "top", fontsize=6.5, color=INK)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
    axes[0].set_xlim(68, 101)
    axes[1].set_xlim(-3, 66)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(w_pad=2.5, rect=(0, 0.05, 1, 1))
    save(fig, "fig_leaderboard")


def fig_overview():
    """Method overview drawn on two real MM-Fi t1 windows (antenna 1): decomposition, three audits, the fix."""
    import sys, json
    import numpy as np
    from matplotlib.patches import FancyBboxPatch
    os.environ.setdefault("MMFI_PRELOAD", "0")
    sys.path.insert(0, os.path.join(ROOT, "mmfi"))
    import mmfi_data as MD
    pool = MD.pool_dir("t1")
    meta = pd.read_csv(os.path.join(pool, "samples.csv"), low_memory=False)
    data = MD.open_pool(pool)
    ia = meta.index[(meta.sequence_id == "E01_S01_A12")][2]      # donor-free sample A
    ib = meta.index[(meta.sequence_id == "E01_S03_A05")][2]      # donor B: other subject, other action
    xa, xb = data[int(ia)][0], data[int(ib)][0]                  # antenna 1: (114, 500), global-z
    mua, mub = xa.mean(1, keepdims=True), xb.mean(1, keepdims=True)
    mot = xa - mua
    scz = mot / (xa.std(1, keepdims=True) + 1e-2)
    fig = plt.figure(figsize=(7.0, 3.3))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.62], hspace=0.62, wspace=0.42, left=0.06, right=0.99, top=0.9, bottom=0.03)

    def heat(ax, a, title, col=INK, lim=None):
        lim = lim or np.percentile(np.abs(a), 99)
        ax.imshow(a, aspect="auto", cmap="gray_r" if a.min() >= -lim * 0.2 and False else "Greys", vmin=-lim, vmax=lim,
                  interpolation="nearest", origin="lower")
        ax.set_title(title, fontsize=7.5, color=col, loc="left")
        ax.set_xlabel("time (packets)", fontsize=6.5); ax.set_ylabel("subcarrier", fontsize=6.5)
        ax.tick_params(labelsize=6)
        for s in ax.spines.values():
            s.set_edgecolor(col); s.set_linewidth(1.0)

    lim = np.percentile(np.abs(xa), 99)
    heat(fig.add_subplot(gs[0, 0]), xa, "a  Input window (global-z)", lim=lim)
    ax = fig.add_subplot(gs[0, 1]); style(ax)
    k = np.arange(len(mua))
    ax.plot(mua[:, 0], k, color=ORANGE, lw=1.6, label="recording A")
    ax.plot(mub[:, 0], k, color=INK2, lw=1.0, ls="--", label="recording B")
    ax.set_ylim(0, len(k) - 1); ax.set_title("b  Static profile \u03bc (time mean)", fontsize=7.5, color=ORANGE, loc="left")
    ax.set_xlabel("mean amplitude (z)", fontsize=6.5); ax.set_ylabel("subcarrier", fontsize=6.5); ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.8, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62), handlelength=1.8)
    heat(fig.add_subplot(gs[0, 2]), mot, "c  Motion part  x \u2212 \u03bc", col=BLUE, lim=np.percentile(np.abs(mot), 99))
    heat(fig.add_subplot(gs[0, 3]), scz, "d  Fix: sc_z = (x \u2212 \u03bc) / \u03c3", col=BLUE, lim=np.percentile(np.abs(scz), 99))
    fig.text(0.5 * (0.06 + 0.99), 0.965, "x  =  \u03bc (static profile: fingerprints the recording)  +  (x \u2212 \u03bc) (motion)",
             ha="center", fontsize=7.5, color=INK)
    boxes = [("Audit 1: static-only control",
              ["Train on μ alone (no motion).", "SPSI = ID(static) / ID(full).",
               "SPSI ≈ 1: the in-distribution", "score needs no motion at all."]),
             ("Audit 2: profile swap",
              ["x_swap = z(x_A − μ_A + μ_B),", "with labels y_A ≠ y_B.",
               "Predicts y_A: uses the motion;", "predicts y_B: uses the profile."]),
             ("Audit 3: variance of μ",
              ["ε² of μ by recording factor.", "Recording 85–94%, activity < 2%:",
               "μ identifies the recording,", "not the activity."]),
             ("Fix: remove μ at the input",
              ["sc_z standardises each subcarrier", "over time, so μ is gone and the",
               "model is swap-invariant. Needs no", "labels, domains or calibration."])]
    axb = fig.add_subplot(gs[1, :]); axb.axis("off"); axb.set_xlim(-0.004, 1.004); axb.set_ylim(0, 1)
    w, gap = 0.235, (1 - 4 * 0.235) / 3
    for j, (head, lines) in enumerate(boxes):
        x0 = j * (w + gap)
        col = BLUE if j == 3 else ORANGE
        axb.add_patch(FancyBboxPatch((x0, 0.02), w, 0.96, boxstyle="round,pad=0.0,rounding_size=0.03",
                                     facecolor="white", edgecolor=col, lw=1.1))
        axb.text(x0 + 0.012, 0.86, head, fontsize=6.4, color=INK, weight="bold", va="top")
        axb.text(x0 + 0.012, 0.64, chr(10).join(lines), fontsize=5.8, color=INK2, va="top", linespacing=1.5)
    save(fig, "fig_overview")


if __name__ == "__main__":
    fig_input_ablation()
    fig_mmfi_shortcut()
    fig_profile_swap()
    fig_profile_variance()
    fig_leaderboard()
    fig_overview()


# ---------------------------------------------------------------- Fig. overview (method)
