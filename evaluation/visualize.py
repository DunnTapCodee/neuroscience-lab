"""Generate publication-grade comparison figures directly from official CSV results."""
from __future__ import annotations

import argparse
from pathlib import Path
from scripts._common import ROOT

BASELINE_COLOR = "#3B6EA5"   # Steel blue — Baseline (MedNeXt-M NoAug)
PROPOSED_COLOR = "#D96B27"   # Warm orange — Full Model (AG-MedNeXt-M + OurAug)
BASELINE_LABEL = "Baseline: MedNeXt-M (NoAug)"
PROPOSED_LABEL = "Full Model: AG-MedNeXt-M + OurAug"
GAIN_COLOR = "#2E8B57"       # Sea green — Improved
DROP_COLOR = "#C0392B"       # Crimson — Worsened
TIE_COLOR = "#95A5A6"        # Muted gray — Tied
REGIONS = ["WT", "TC", "ET", "AVG"]
WARMUP_CASE = "BraTS-SSA-00125-000"
OUTLIER_CASE = "BraTS-SSA-00227-000"


def _short_case(case_id: str) -> str:
    """Shorten BraTS-SSA-00171-000 -> 00171 for crisp chart annotations."""
    parts = case_id.split("-")
    return parts[2] if len(parts) >= 3 else case_id


def _load_data(combined_dir: Path, raw_root: Path):
    import pandas as pd

    pc_path = combined_dir / "metrics_per_case_all.csv"
    sm_path = combined_dir / "metrics_summary_all.csv"
    cmp_path = combined_dir / "comparison_summary.csv"
    diff_path = combined_dir / "per_case_diff.csv"
    tim_path = combined_dir / "timings_all.csv"

    if pc_path.is_file() and sm_path.is_file() and tim_path.is_file():
        pc = pd.read_csv(pc_path)
        sm = pd.read_csv(sm_path)
        tim = pd.read_csv(tim_path)
    else:
        pc0 = pd.read_csv(raw_root / "noaug" / "metrics_per_case.csv")
        pc1 = pd.read_csv(raw_root / "ouraug" / "metrics_per_case.csv")
        pc = pd.concat([pc0, pc1], ignore_index=True)
        sm0 = pd.read_csv(raw_root / "noaug" / "metrics_summary.csv")
        sm1 = pd.read_csv(raw_root / "ouraug" / "metrics_summary.csv")
        sm = pd.concat([sm0, sm1], ignore_index=True)
        t0_p = raw_root / "noaug" / "timings_full.csv"
        if not t0_p.is_file():
            t0_p = raw_root / "noaug" / "timings.csv"
        t1_p = raw_root / "ouraug" / "timings_full.csv"
        if not t1_p.is_file():
            t1_p = raw_root / "ouraug" / "timings.csv"
        tim = pd.concat([pd.read_csv(t0_p), pd.read_csv(t1_p)], ignore_index=True)

    cmp_df = pd.read_csv(cmp_path) if cmp_path.is_file() else None
    diff_df = pd.read_csv(diff_path) if diff_path.is_file() else None
    return pc, sm, cmp_df, diff_df, tim


def _style_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#888888")
    ax.set_axisbelow(True)


def _setup_rc():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "savefig.dpi": 300,
        }
    )
    return plt


def _plot_fig1_overview(plt, sm, out_path: Path):
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    panels = [
        (axes[0, 0], "LesionWise_Score_Dice", "(a) Lesion-wise Dice (higher is better)", "Score", False),
        (axes[0, 1], "LesionWise_Score_NSD @ 1.0", "(b) Lesion-wise NSD @ 1.0 mm (higher is better)", "Score", False),
        (axes[1, 0], "Legacy_Dice", "(c) Legacy Dice (higher is better)", "Score", False),
        (axes[1, 1], "LesionWise_Score_HD95", "(d) Lesion-wise HD95 — Median bars (lower is better)", "Distance (mm)", True),
    ]
    x = np.arange(len(REGIONS))
    w = 0.36

    for ax, metric, title, ylabel, is_hd95 in panels:
        sub = sm[sm["metric"] == metric]
        b_df = sub[sub["configuration"] == "NoAug"].set_index("region").reindex(REGIONS)
        p_df = sub[sub["configuration"] == "OurAug"].set_index("region").reindex(REGIONS)

        if not is_hd95:
            b_vals, p_vals = b_df["mean"].values, p_df["mean"].values
            b_med, p_med = b_df["median"].values, p_df["median"].values
            bars_b = ax.bar(x - w / 2, b_vals, w, color=BASELINE_COLOR, edgecolor="white", linewidth=0.6, label="Baseline (NoAug) — Mean")
            bars_p = ax.bar(x + w / 2, p_vals, w, color=PROPOSED_COLOR, edgecolor="white", linewidth=0.6, label="Full Model (OurAug) — Mean")
            ax.scatter(x - w / 2, b_med, marker="D", s=34, color="#1B365D", zorder=5, label="Median (NoAug)")
            ax.scatter(x + w / 2, p_med, marker="D", s=34, color="#7A3106", zorder=5, label="Median (OurAug)")
            for bar, val in zip(bars_b, b_vals):
                ax.text(bar.get_x() + bar.get_width() / 2, val - 0.045, f"{val:.3f}", ha="center", va="top", color="white", fontsize=8, fontweight="bold")
            for bar, val in zip(bars_p, p_vals):
                ax.text(bar.get_x() + bar.get_width() / 2, val - 0.045, f"{val:.3f}", ha="center", va="top", color="white", fontsize=8, fontweight="bold")
            for i in range(len(REGIONS)):
                diff = p_vals[i] - b_vals[i]
                y_top = max(b_vals[i], p_vals[i], b_med[i], p_med[i]) + 0.025
                col = GAIN_COLOR if diff > 0 else DROP_COLOR
                ax.text(x[i], min(y_top, 1.03), f"Δ{diff:+.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)
            ax.set_ylim(0, 1.12)
        else:
            b_med, p_med = b_df["median"].values, p_df["median"].values
            b_mean, p_mean = b_df["mean"].values, p_df["mean"].values
            bars_b = ax.bar(x - w / 2, b_med, w, color=BASELINE_COLOR, edgecolor="white", linewidth=0.6, label="Baseline (NoAug) — Median")
            bars_p = ax.bar(x + w / 2, p_med, w, color=PROPOSED_COLOR, edgecolor="white", linewidth=0.6, label="Full Model (OurAug) — Median")
            for bar, val in zip(bars_b, b_med):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1B365D")
            for bar, val in zip(bars_p, p_med):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#7A3106")
            ax.set_ylim(0, 4.95)
            # Add clean summary box for Mean HD95 (heavily skewed by 374 mm penalty)
            mean_lines = ["Mean HD95 (incl. 374 mm penalty):"]
            for i, reg in enumerate(REGIONS):
                mean_lines.append(f"  {reg}: {b_mean[i]:.1f} → {p_mean[i]:.1f} mm")
            ax.text(
                0.03,
                0.96,
                "\n".join(mean_lines),
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=7.9,
                bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.95),
            )

        ax.set_xticks(x)
        ax.set_xticklabels(REGIONS, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=10)
        _style_ax(ax, "y")

    # Shared clean legend at top with explicit handles (avoid bar/scatter order mismatch)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=BASELINE_COLOR, edgecolor="white", label="Baseline: MedNeXt-M (Mean)"),
        Patch(facecolor=PROPOSED_COLOR, edgecolor="white", label="Full: AG-MedNeXt-M + OurAug (Mean)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#1B365D", markersize=7, label="Baseline Median"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#7A3106", markersize=7, label="Full Model Median"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DDDDDD",
    )
    n_cases = int(sm["n_cases"].max())
    fig.suptitle(f"BraTS-SSA Evaluation Overview — Baseline (MedNeXt-M NoAug) vs Full Model (AG-MedNeXt-M + OurAug) (n = {n_cases})", y=0.98, fontsize=12.2)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_boxplots(plt, pc, out_path: Path):
    import numpy as np

    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))
    panels = [
        (axes[0, 0], "LesionWise_Score_Dice", "(a) Lesion-wise Dice Distribution", "Score", False),
        (axes[0, 1], "LesionWise_Score_NSD @ 1.0", "(b) Lesion-wise NSD @ 1.0 mm Distribution", "Score", False),
        (axes[1, 0], "Legacy_Dice", "(c) Legacy Dice Distribution", "Score", False),
        (axes[1, 1], "LesionWise_Score_HD95", "(d) Lesion-wise HD95 Distribution (symlog scale)", "Distance (mm)", True),
    ]
    base_pos = np.arange(len(REGIONS)) * 1.4
    offset = 0.25

    for ax, metric, title, ylabel, is_hd95 in panels:
        avg_df = pc.groupby(["configuration", "case"], as_index=False)[metric].mean()
        for cfg_idx, (cfg, color, off) in enumerate(
            [("NoAug", BASELINE_COLOR, -offset), ("OurAug", PROPOSED_COLOR, offset)]
        ):
            data = []
            for reg in REGIONS:
                if reg == "AVG":
                    vals = avg_df[avg_df["configuration"] == cfg][metric].values
                else:
                    vals = pc[(pc["configuration"] == cfg) & (pc["Labels"] == reg)][metric].values
                data.append(vals)
            positions = base_pos + off
            bp = ax.boxplot(
                data,
                positions=positions,
                widths=0.42,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color="#111111", linewidth=1.7),
                whiskerprops=dict(color="#555555", linewidth=1.0),
                capprops=dict(color="#555555", linewidth=1.0),
                boxprops=dict(edgecolor="#333333", linewidth=0.9),
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.58)
            for pos, vals in zip(positions, data):
                jitter = rng.uniform(-0.11, 0.11, size=len(vals))
                ax.scatter(
                    np.full_like(vals, pos, dtype=float) + jitter,
                    vals,
                    s=15,
                    color=color,
                    alpha=0.72,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=4,
                )

        ax.set_xticks(base_pos)
        ax.set_xticklabels(REGIONS, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=10)
        if is_hd95:
            ax.set_yscale("symlog", linthresh=5.0)
            ticks = [0, 1, 2, 5, 10, 50, 200, 374]
            ax.set_yticks(ticks)
            ax.set_yticklabels([str(t) for t in ticks])
            ax.set_ylim(-0.4, 520)
        else:
            ax.set_ylim(-0.04, 1.06)
        _style_ax(ax, "y")

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=BASELINE_COLOR, edgecolor="#333333", alpha=0.65, label=BASELINE_LABEL),
        Patch(facecolor=PROPOSED_COLOR, edgecolor="#333333", alpha=0.65, label=PROPOSED_LABEL),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=True, edgecolor="#DDDDDD")
    n_cases = pc["case"].nunique()
    fig.suptitle(f"Per-Case Metric Distributions (n = {n_cases}): MedNeXt-M (NoAug) vs AG-MedNeXt-M + OurAug", y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_paired_delta(plt, pc, cmp_df, out_path: Path):
    import numpy as np

    avg = pc.groupby(["configuration", "case"], as_index=False)["LesionWise_Score_Dice"].mean()
    piv = avg.pivot(index="case", columns="configuration", values="LesionWise_Score_Dice")
    piv["diff"] = piv["OurAug"] - piv["NoAug"]
    piv = piv.sort_values("diff", ascending=True).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.2), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(piv))
    colors = [GAIN_COLOR if d > 0 else DROP_COLOR for d in piv["diff"]]
    ax1.bar(x, piv["diff"], width=0.76, color=colors, edgecolor="white", linewidth=0.35)
    ax1.axhline(0, color="#333333", linewidth=1.0)
    mean_d = piv["diff"].mean()
    med_d = piv["diff"].median()
    ax1.axhline(mean_d, color="#1B365D", linestyle="--", linewidth=1.2, label=f"Mean Δ = {mean_d:+.4f}")
    ax1.axhline(med_d, color="#7A3106", linestyle=":", linewidth=1.3, label=f"Median(Δᵢ) = {med_d:+.4f}")

    # Annotate top 5 gains and top 4 drops with staggered offsets to avoid collisions
    ann_cfg = {
        0:  (0, -10, "top"),     # 00227
        1:  (8, -32, "top"),     # 00206
        2:  (10, -10, "top"),    # 00157
        3:  (36, -24, "top"),    # 00129
        30: (-42, 34, "bottom"), # 00137
        31: (-44, 74, "bottom"), # 00210
        32: (-28, 44, "bottom"), # 00139
        33: (2, 26, "bottom"),   # 00180
        34: (0, 12, "bottom"),   # 00171
    }
    n_tot = len(piv)
    for pos, (dx, dy, va) in ann_cfg.items():
        if pos >= n_tot:
            continue
        val = piv.loc[pos, "diff"]
        short = _short_case(piv.loc[pos, "case"])
        col = "#145A32" if val >= 0 else "#78281F"
        ax1.annotate(
            f"{short}\n({val:+.2f})",
            xy=(pos, val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=6.9,
            color=col,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.7) if abs(dx) >= 10 or abs(dy) >= 24 else None,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([_short_case(c) for c in piv["case"]], rotation=90, fontsize=7.2)
    ax1.set_ylabel("Δ AVG Lesion-wise Dice (Full Model − Baseline)")
    ax1.set_xlabel("Evaluation Case ID (sorted, BraTS-SSA-XXXXX-000)")
    ax1.set_ylim(-0.56, 0.69)
    ax1.set_title("(a) Paired Case-Level Δ AVG Lesion-wise Dice (n = 35)", pad=10)
    ax1.legend(loc="upper left", frameon=True, edgecolor="#DDDDDD")
    _style_ax(ax1, "y")

    # Right panel: Win / Tie / Loss stacked horizontal bars
    wtl_items = [
        ("WT", "LesionWise_Score_Dice", "WT — LW Dice"),
        ("TC", "LesionWise_Score_Dice", "TC — LW Dice"),
        ("ET", "LesionWise_Score_Dice", "ET — LW Dice"),
        ("AVG", "LesionWise_Score_Dice", "AVG — LW Dice"),
        ("AVG", "LesionWise_Score_NSD @ 1.0", "AVG — LW NSD@1.0"),
        ("AVG", "LesionWise_Score_HD95", "AVG — LW HD95"),
        ("AVG", "Legacy_Dice", "AVG — Legacy Dice"),
        ("AVG", "Legacy_HD95", "AVG — Legacy HD95"),
    ]
    if cmp_df is not None:
        idx = cmp_df.set_index(["region", "metric"])
        y = np.arange(len(wtl_items))[::-1]
        labels = []
        wins, ties, losses = [], [], []
        for reg, met, lbl in wtl_items:
            row = idx.loc[(reg, met)]
            labels.append(lbl)
            wins.append(int(row["n_improved"]))
            ties.append(int(row["n_tied"]))
            losses.append(int(row["n_worsened"]))
        wins_a, ties_a, losses_a = np.array(wins), np.array(ties), np.array(losses)
        ax2.barh(y, wins_a, color=GAIN_COLOR, height=0.62, edgecolor="white", label="Full Model Improved (Win)")
        ax2.barh(y, ties_a, left=wins_a, color=TIE_COLOR, height=0.62, edgecolor="white", label="Tie")
        ax2.barh(y, losses_a, left=wins_a + ties_a, color=DROP_COLOR, height=0.62, edgecolor="white", label="Baseline Better (Loss)")
        for yi, w_v, t_v, l_v in zip(y, wins_a, ties_a, losses_a):
            if w_v >= 3:
                ax2.text(w_v / 2, yi, str(w_v), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            if t_v >= 3:
                ax2.text(w_v + t_v / 2, yi, str(t_v), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            if l_v >= 3:
                ax2.text(w_v + t_v + l_v / 2, yi, str(l_v), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontweight="bold")
        ax2.set_xlim(0, 35)
        ax2.set_xlabel("Number of Cases (total = 35)")
        ax2.set_title("(b) Case-Level Win / Tie / Loss Summary", pad=10)
        ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.23), ncol=3, fontsize=8.0, frameon=True, edgecolor="#DDDDDD")
        _style_ax(ax2, "x")

    fig.suptitle("Paired Case-Level Comparison: Full Model (AG-MedNeXt-M + OurAug) vs Baseline (MedNeXt-M NoAug)", y=0.99, fontsize=12.6)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4_fp_fn_volume(plt, pc, out_path: Path):
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7), gridspec_kw={"width_ratios": [1.0, 1.3]})

    # (a) FP and FN lesion counts by region + Total
    cats = ["WT", "TC", "ET", "TOTAL"]
    fp0, fp1, fn0, fn1 = [], [], [], []
    for reg in ("WT", "TC", "ET"):
        s0 = pc[(pc["configuration"] == "NoAug") & (pc["Labels"] == reg)]
        s1 = pc[(pc["configuration"] == "OurAug") & (pc["Labels"] == reg)]
        fp0.append(int(s0["Num_FP"].sum()))
        fp1.append(int(s1["Num_FP"].sum()))
        fn0.append(int(s0["Num_FN"].sum()))
        fn1.append(int(s1["Num_FN"].sum()))
    fp0.append(sum(fp0))
    fp1.append(sum(fp1))
    fn0.append(sum(fn0))
    fn1.append(sum(fn1))

    x = np.arange(len(cats))
    w = 0.20
    b_fp0 = ax1.bar(x - 1.5 * w, fp0, w, color=BASELINE_COLOR, edgecolor="white", label="FP — Baseline")
    b_fp1 = ax1.bar(x - 0.5 * w, fp1, w, color=PROPOSED_COLOR, edgecolor="white", label="FP — Full Model")
    b_fn0 = ax1.bar(x + 0.5 * w, fn0, w, color="#8FB3D9", edgecolor="white", hatch="//", label="FN — Baseline")
    b_fn1 = ax1.bar(x + 1.5 * w, fn1, w, color="#F2B88B", edgecolor="white", hatch="//", label="FN — Full Model")

    for bars in (b_fp0, b_fp1, b_fn0, b_fn1):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{int(h)}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#222222")

    fp_drop = (fp1[-1] - fp0[-1]) / fp0[-1] * 100.0
    ax1.annotate(
        f"Total FP: {fp0[-1]} → {fp1[-1]} ({fp_drop:.0f}%)",
        xy=(3 - 0.5 * w, fp1[-1] + 0.9),
        xytext=(1.15, 13.0),
        fontsize=8.4,
        fontweight="bold",
        color=GAIN_COLOR,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EAFAF1", edgecolor=GAIN_COLOR),
        arrowprops=dict(arrowstyle="->", color=GAIN_COLOR, lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontweight="bold")
    ax1.set_ylabel("Total Lesion Count (across 35 cases)")
    ax1.set_ylim(0, 18.2)
    ax1.set_title("(a) Lesion-wise False Positives (FP) & False Negatives (FN)", pad=10)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.1, frameon=True, edgecolor="#DDDDDD")
    _style_ax(ax1, "y")

    # (b) WT Volume (log scale) vs Δ AVG LW Dice
    wt0 = pc[(pc["configuration"] == "NoAug") & (pc["Labels"] == "WT")].set_index("case")
    avg0 = pc[pc["configuration"] == "NoAug"].groupby("case")["LesionWise_Score_Dice"].mean()
    avg1 = pc[pc["configuration"] == "OurAug"].groupby("case")["LesionWise_Score_Dice"].mean()
    df_v = wt0[["GT_Complete_Volume"]].copy()
    df_v["diff"] = avg1 - avg0
    df_v = df_v.sort_values("GT_Complete_Volume")

    # Balanced tertile boundaries (12 / 11 / 12)
    c1 = (len(df_v) + 2) // 3
    c2 = len(df_v) - c1
    t_bounds = [
        (df_v["GT_Complete_Volume"].min() * 0.8, df_v["GT_Complete_Volume"].iloc[c1 - 1], "Small (n=12)", df_v["diff"].iloc[:c1].mean(), "#EBF5FB", 0.635),
        (df_v["GT_Complete_Volume"].iloc[c1 - 1], df_v["GT_Complete_Volume"].iloc[c2 - 1], "Medium (n=11)", df_v["diff"].iloc[c1:c2].mean(), "#FEF9E7", 0.535),
        (df_v["GT_Complete_Volume"].iloc[c2 - 1], df_v["GT_Complete_Volume"].max() * 1.25, "Large (n=12)", df_v["diff"].iloc[c2:].mean(), "#F4ECF7", 0.635),
    ]
    for lo, hi, lbl, m_diff, bg, y_lbl in t_bounds:
        ax2.axvspan(lo, hi, color=bg, alpha=0.65, zorder=0)
        mid = np.sqrt(lo * hi)
        ax2.text(mid, y_lbl, f"{lbl}\nΔ={m_diff:+.4f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#333333")

    ax2.axhline(0, color="#333333", linewidth=1.0, zorder=1)
    cols = [GAIN_COLOR if d > 0 else DROP_COLOR for d in df_v["diff"]]
    ax2.scatter(df_v["GT_Complete_Volume"], df_v["diff"], s=58, c=cols, edgecolors="white", linewidths=0.7, alpha=0.92, zorder=4)

    # Key case callouts with explicit offsets and subtle leader lines
    offsets = {
        "BraTS-SSA-00171-000": (-16, -2),
        "BraTS-SSA-00180-000": (-14, 14),
        "BraTS-SSA-00139-000": (-16, 16),
        "BraTS-SSA-00210-000": (12, 16),
        "BraTS-SSA-00227-000": (12, -2),
        "BraTS-SSA-00206-000": (-16, -16),
        "BraTS-SSA-00157-000": (-16, -14),
    }
    for cid, (dx, dy) in offsets.items():
        if cid in df_v.index:
            vx = df_v.loc[cid, "GT_Complete_Volume"]
            vy = df_v.loc[cid, "diff"]
            ax2.annotate(
                _short_case(cid),
                xy=(vx, vy),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.3,
                fontweight="bold",
                color="#222222",
                ha="left" if dx >= 0 else "right",
                va="center",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, alpha=0.8),
            )

    ax2.set_xscale("log")
    ax2.set_xlim(df_v["GT_Complete_Volume"].min() * 0.78, df_v["GT_Complete_Volume"].max() * 1.28)
    ax2.set_ylim(-0.48, 0.66)
    ax2.set_xlabel("Ground-Truth WT Volume (voxels, log scale)")
    ax2.set_ylabel("Δ AVG Lesion-wise Dice (Full Model − Baseline)")
    ax2.set_title("(b) Performance Change vs Tumor Volume (WT Tertiles)", pad=10)
    _style_ax(ax2, "y")

    fig.suptitle("Diagnostic Analysis: Lesion Detection Errors & Tumor Volume — MedNeXt-M vs AG-MedNeXt-M + OurAug", y=0.99, fontsize=12.4)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig5_outlier_sensitivity(plt, pc, out_path: Path):
    import numpy as np

    cases_all = sorted(pc["case"].unique())
    cases_no_out = [c for c in cases_all if c != OUTLIER_CASE]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    # Left: Δ Mean on overlap/surface metrics (n=35 vs n=34)
    m_pos = [
        ("LesionWise_Score_Dice", "AVG\nLW Dice"),
        ("LesionWise_Score_NSD @ 1.0", "AVG\nNSD@1.0"),
        ("LesionWise_Score_NSD @ 0.5", "AVG\nNSD@0.5"),
        ("Legacy_Dice", "AVG\nLegacy Dice"),
    ]
    d35, d34 = [], []
    for m, _ in m_pos:
        avg = pc.groupby(["configuration", "case"], as_index=False)[m].mean()
        piv = avg.pivot(index="case", columns="configuration", values=m)
        diff = piv["OurAug"] - piv["NoAug"]
        d35.append(diff.loc[cases_all].mean())
        d34.append(diff.loc[cases_no_out].mean())

    x1 = np.arange(len(m_pos))
    w = 0.34
    b1 = ax1.bar(x1 - w / 2, d35, w, color="#5D6D7E", edgecolor="white", label=f"Full Cohort (n = {len(cases_all)})")
    b2 = ax1.bar(x1 + w / 2, d34, w, color=GAIN_COLOR, edgecolor="white", label=f"Excl. {_short_case(OUTLIER_CASE)} (n = {len(cases_no_out)})")
    ax1.axhline(0, color="#222222", linewidth=1.0)
    for bar, val in list(zip(b1, d35)) + list(zip(b2, d34)):
        va = "bottom" if val >= 0 else "top"
        dy = 0.0011 if val >= 0 else -0.0011
        ax1.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.4f}", ha="center", va=va, fontsize=7.8, fontweight="bold", color="#222222")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in m_pos], fontweight="bold")
    ax1.set_ylabel("Δ Mean Score (Full − Baseline; > 0 favors Full)")
    ax1.set_ylim(-0.014, 0.032)
    ax1.set_title("(a) Overlap & Surface Metrics — Δ Mean Sensitivity", pad=10)
    ax1.legend(loc="upper right", frameon=True, edgecolor="#DDDDDD")
    _style_ax(ax1, "y")

    # Right: Δ Mean on HD95 metrics (n=35 vs n=34)
    m_hd = [
        ("LesionWise_Score_HD95", "AVG Lesion-wise HD95\n(lower favors Full)"),
        ("Legacy_HD95", "AVG Legacy HD95\n(lower favors Full)"),
    ]
    h35, h34 = [], []
    for m, _ in m_hd:
        avg = pc.groupby(["configuration", "case"], as_index=False)[m].mean()
        piv = avg.pivot(index="case", columns="configuration", values=m)
        diff = piv["OurAug"] - piv["NoAug"]
        h35.append(diff.loc[cases_all].mean())
        h34.append(diff.loc[cases_no_out].mean())

    x2 = np.arange(len(m_hd))
    b3 = ax2.bar(x2 - w / 2, h35, w, color="#5D6D7E", edgecolor="white", label=f"Full Cohort (n = {len(cases_all)})")
    b4 = ax2.bar(x2 + w / 2, h34, w, color=GAIN_COLOR, edgecolor="white", label=f"Excl. {_short_case(OUTLIER_CASE)} (n = {len(cases_no_out)})")
    ax2.axhline(0, color="#222222", linewidth=1.0)
    for bar, val in list(zip(b3, h35)) + list(zip(b4, h34)):
        va = "bottom" if val >= 0 else "top"
        dy = 0.5 if val >= 0 else -0.5
        ax2.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.2f} mm", ha="center", va=va, fontsize=8.4, fontweight="bold", color="#222222")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in m_hd], fontweight="bold")
    ax2.set_ylabel("Δ Mean HD95 (mm; < 0 favors Full)")
    ax2.set_ylim(-15.5, 11.5)
    ax2.set_title("(b) HD95 Distance Metrics — Δ Mean Sensitivity", pad=10)
    ax2.legend(loc="upper left", frameon=True, edgecolor="#DDDDDD")
    _style_ax(ax2, "y")

    fig.suptitle(f"Single-Outlier Sensitivity (Full vs Baseline): Impact of Missed Tiny Tumor {OUTLIER_CASE}", y=0.99, fontsize=12.6)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig6_runtime_vram(plt, tim, out_path: Path):
    import numpy as np

    t0 = tim[tim["configuration"] == "NoAug"].sort_values("case").reset_index(drop=True)
    t1 = tim[tim["configuration"] == "OurAug"].sort_values("case").reset_index(drop=True)
    x = np.arange(len(t0))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.6, 7.8), sharex=True)

    # (a) Per-case inference time
    ax1.plot(x, t0["inference_seconds"], marker="o", markersize=4.5, linewidth=1.6, color=BASELINE_COLOR, label=f"Baseline: MedNeXt-M (timings.csv) — Med {t0['inference_seconds'].median():.2f} s | Mean {t0['inference_seconds'].mean():.2f} s")
    ax1.plot(x, t1["inference_seconds"], marker="s", markersize=4.5, linewidth=1.6, color=PROPOSED_COLOR, label=f"Full: AG-MedNeXt-M + OurAug (timings_full.csv) — Med {t1['inference_seconds'].median():.2f} s | Mean {t1['inference_seconds'].mean():.2f} s")
    if WARMUP_CASE in t1["case"].values:
        wi = int(t1.index[t1["case"] == WARMUP_CASE][0])
        wy = float(t1.loc[wi, "inference_seconds"])
        ax1.annotate(
            f"Warmup ({_short_case(WARMUP_CASE)})\nFull Model: {wy:.2f} s",
            xy=(wi, wy),
            xytext=(wi + 2.8, wy - 1.5),
            fontsize=8.3,
            fontweight="bold",
            color="#7A3106",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF5E7", edgecolor=PROPOSED_COLOR),
            arrowprops=dict(arrowstyle="->", color=PROPOSED_COLOR, lw=1.2),
        )
    ax1.set_ylabel("Inference Time (s / case)")
    ax1.set_ylim(0, 17.5)
    ax1.set_title("(a) Per-Case GPU Inference Time (n = 35 evaluation cases)", pad=9)
    ax1.legend(loc="upper right", fontsize=8.4, frameon=True, edgecolor="#DDDDDD")
    _style_ax(ax1, "y")

    # (b) Peak GPU Allocated & Reserved VRAM
    ax2.plot(x, t0["peak_torch_allocated_GiB"], marker="o", markersize=4.0, linewidth=1.5, color=BASELINE_COLOR, label=f"Baseline Alloc (max {t0['peak_torch_allocated_GiB'].max():.3f} GiB)")
    ax2.plot(x, t1["peak_torch_allocated_GiB"], marker="s", markersize=3.8, linewidth=1.5, linestyle="--", color=PROPOSED_COLOR, label=f"Full Model Alloc (max {t1['peak_torch_allocated_GiB'].max():.3f} GiB)")
    ax2.plot(x, t0["peak_torch_reserved_GiB"], linewidth=1.2, linestyle=":", color="#244C75", alpha=0.85, label=f"Baseline Res (max {t0['peak_torch_reserved_GiB'].max():.3f} GiB)")
    ax2.plot(x, t1["peak_torch_reserved_GiB"], linewidth=1.2, linestyle="-.", color="#9C430C", alpha=0.85, label=f"Full Model Res (max {t1['peak_torch_reserved_GiB'].max():.3f} GiB)")
    if WARMUP_CASE in t1["case"].values:
        wi = int(t1.index[t1["case"] == WARMUP_CASE][0])
        wy = float(t1.loc[wi, "peak_torch_reserved_GiB"])
        ax2.annotate(
            f"Warmup peak\nAlloc {t1.loc[wi, 'peak_torch_allocated_GiB']:.2f} / Res {wy:.2f} GiB",
            xy=(wi, wy),
            xytext=(wi + 2.8, wy - 0.16),
            fontsize=8.0,
            fontweight="bold",
            color="#7A3106",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF5E7", edgecolor=PROPOSED_COLOR),
            arrowprops=dict(arrowstyle="->", color=PROPOSED_COLOR, lw=1.1),
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([_short_case(c) for c in t0["case"]], rotation=90, fontsize=7.6)
    ax2.set_xlabel("Evaluation Case ID (BraTS-SSA-XXXXX-000)")
    ax2.set_ylabel("Peak GPU Memory (GiB)")
    ax2.set_ylim(1.9, 3.6)
    ax2.set_title("(b) Peak PyTorch GPU Memory Usage (Steady-State ≈ 2.11 GiB Allocated for Both Arms)", pad=9)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.3, frameon=True, edgecolor="#DDDDDD")
    _style_ax(ax2, "y")

    fig.suptitle("Inference Latency & GPU Memory — Baseline (MedNeXt-M) vs Full Model (AG-MedNeXt-M + OurAug)", y=0.99, fontsize=12.6)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(combined_dir: Path, raw_root: Path, out_dir: Path) -> list[Path]:
    plt = _setup_rc()
    pc, sm, cmp_df, _, tim = _load_data(combined_dir, raw_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        ("fig1_metrics_overview.png", lambda p: _plot_fig1_overview(plt, sm, p)),
        ("fig2_distributions_boxplot.png", lambda p: _plot_fig2_boxplots(plt, pc, p)),
        ("fig3_per_case_paired_delta.png", lambda p: _plot_fig3_paired_delta(plt, pc, cmp_df, p)),
        ("fig4_lesion_fp_fn_and_volume.png", lambda p: _plot_fig4_fp_fn_volume(plt, pc, p)),
        ("fig5_outlier_sensitivity.png", lambda p: _plot_fig5_outlier_sensitivity(plt, pc, p)),
        ("fig6_runtime_and_vram.png", lambda p: _plot_fig6_runtime_vram(plt, tim, p)),
    ]
    saved = []
    for name, fn in outputs:
        dest = out_dir / name
        fn(dest)
        saved.append(dest)
        print("Saved:", dest)
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--combined-dir", type=Path, default=ROOT / "results" / "combined")
    p.add_argument("--raw-root", type=Path, default=ROOT / "results" / "noaug_vs_ouraug")
    p.add_argument("--output-dir", type=Path, default=ROOT / "results" / "combined" / "figures")
    p.add_argument("--output", type=Path, default=None, help="Optional legacy single-figure output path for fig1")
    a = p.parse_args()

    if a.output is not None:
        plt = _setup_rc()
        _, sm, _, _, _ = _load_data(a.combined_dir, a.raw_root)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        _plot_fig1_overview(plt, sm, a.output)
        print("Saved:", a.output)
        return

    generate_all_figures(a.combined_dir, a.raw_root, a.output_dir)


if __name__ == "__main__":
    main()
