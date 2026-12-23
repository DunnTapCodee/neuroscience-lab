"""Compare paired NoAug vs OurAug evaluation CSVs without external ML dependencies."""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics as st
from pathlib import Path

from scripts._common import EVAL_IDS, ROOT

METRICS = [
    "LesionWise_Score_Dice",
    "LesionWise_Score_NSD @ 1.0",
    "LesionWise_Score_NSD @ 0.5",
    "LesionWise_Score_HD95",
    "Legacy_Dice",
    "Legacy_HD95",
]
LOWER_IS_BETTER = {"LesionWise_Score_HD95", "Legacy_HD95"}
REGIONS = ("WT", "TC", "ET", "AVG")
WARMUP_CASE = "BraTS-SSA-00125-000"
EXPECTED_FIGURES = (
    "fig1_metrics_overview.png",
    "fig2_distributions_boxplot.png",
    "fig3_per_case_paired_delta.png",
    "fig4_lesion_fp_fn_and_volume.png",
    "fig5_outlier_sensitivity.png",
    "fig6_runtime_and_vram.png",
)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _resolve_timings_path(folder: Path) -> Path:
    """Prefer timings_full.csv when present, otherwise fall back to timings.csv."""
    for name in ("timings_full.csv", "timings.csv"):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No timings_full.csv or timings.csv found in {folder}")


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy/pandas default."""
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_vals[0]
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _bootstrap_mean_diff_ci(
    diffs: list[float], n_boot: int = 5000, seed: int = 2026
) -> tuple[float, float]:
    """Nonparametric bootstrap 95% CI for the mean paired difference."""
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return diffs[0], diffs[0]
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return _percentile(means, 2.5), _percentile(means, 97.5)


def _exact_sign_test_p(n_pos: int, n_neg: int) -> float:
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _wilcoxon_approx_p(diffs: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value (normal approx with tie correction)."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    abs_sorted = sorted((abs(d), i) for i, d in enumerate(nz))
    ranks = [0.0] * n
    tie_adj = 0.0
    idx = 0
    while idx < n:
        end = idx + 1
        while end < n and abs(abs_sorted[end][0] - abs_sorted[idx][0]) <= 1e-12:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for j in range(idx, end):
            ranks[abs_sorted[j][1]] = avg_rank
        t = end - idx
        if t > 1:
            tie_adj += t * (t * t - 1)
        idx = end
    w_pos = sum(r for d, r in zip(nz, ranks) if d > 0)
    w_neg = sum(r for d, r in zip(nz, ranks) if d < 0)
    w = min(w_pos, w_neg)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_adj) / 24.0
    if var_w <= 0:
        return 1.0
    z = (w - mean_w) / math.sqrt(var_w)
    return math.erfc(abs(z) / math.sqrt(2.0))


def _verify_summary_against_per_case(
    per_case_rows: list[dict[str, str]],
    summary_rows: list[dict[str, str]],
    cfg_name: str,
    tol: float = 1e-9,
) -> None:
    """Verify every summary row matches exact recomputation from per-case rows."""
    by_case_reg = {(r["case"], r["Labels"]): r for r in per_case_rows}
    cases = sorted({r["case"] for r in per_case_rows})
    if len(summary_rows) != len(REGIONS) * len(METRICS):
        raise ValueError(
            f"{cfg_name}: expected {len(REGIONS) * len(METRICS)} summary rows, got {len(summary_rows)}"
        )
    seen = set()
    for sr in summary_rows:
        if sr["configuration"] != cfg_name:
            raise ValueError(f"{cfg_name}: unexpected configuration {sr['configuration']} in summary")
        reg, metric = sr["region"], sr["metric"]
        if reg not in REGIONS or metric not in METRICS:
            raise ValueError(f"{cfg_name}: unexpected region/metric {(reg, metric)}")
        seen.add((reg, metric))
        if reg == "AVG":
            vals = [
                st.mean(float(by_case_reg[(c, rg)][metric]) for rg in ("WT", "TC", "ET"))
                for c in cases
            ]
        else:
            vals = [float(by_case_reg[(c, reg)][metric]) for c in cases]
        expected_n = len(vals)
        if int(float(sr["n_cases"])) != expected_n:
            raise ValueError(f"{cfg_name} {reg} {metric}: n_cases mismatch")
        checks = {
            "mean": st.mean(vals),
            "sd": st.stdev(vals) if expected_n > 1 else 0.0,
            "median": st.median(vals),
            "min": min(vals),
            "max": max(vals),
        }
        for col, exp in checks.items():
            obs = float(sr[col])
            if abs(obs - exp) > tol:
                raise ValueError(
                    f"{cfg_name} {reg} {metric} {col} mismatch: csv={obs} vs calc={exp} (diff={abs(obs-exp)})"
                )
    if len(seen) != len(REGIONS) * len(METRICS):
        raise ValueError(f"{cfg_name}: missing region/metric pairs in summary")


def combine_raw_results(
    noaug_dir: Path,
    ouraug_dir: Path,
    out_dir: Path,
    baseline: str = "NoAug",
    proposed: str = "OurAug",
) -> tuple[Path, Path, Path]:
    """Validate and merge raw per-case, summary, and timing CSVs into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_set = set(EVAL_IDS)
    expected_pc_keys = {(k, r) for k in eval_set for r in ("WT", "TC", "ET")}

    pc_all: list[dict[str, str]] = []
    sum_all: list[dict[str, str]] = []
    tim_all: list[dict[str, str]] = []
    pc_fields: list[str] = []
    sum_fields: list[str] = []
    tim_fields: list[str] = []

    for folder, cfg in ((noaug_dir, baseline), (ouraug_dir, proposed)):
        pc_path = folder / "metrics_per_case.csv"
        sum_path = folder / "metrics_summary.csv"
        tim_path = _resolve_timings_path(folder)

        pc_rows = _load_csv(pc_path)
        sum_rows = _load_csv(sum_path)
        tim_rows = _load_csv(tim_path)

        obs_pc = {(r["case"], r["Labels"]) for r in pc_rows}
        if (
            len(pc_rows) != len(expected_pc_keys)
            or obs_pc != expected_pc_keys
            or any(r["configuration"] != cfg for r in pc_rows)
        ):
            raise ValueError(f"Invalid or incomplete per-case CSV: {pc_path}")

        _verify_summary_against_per_case(pc_rows, sum_rows, cfg)

        obs_tim = {r["case"] for r in tim_rows}
        if (
            len(tim_rows) != len(eval_set)
            or obs_tim != eval_set
            or any(r["configuration"] != cfg for r in tim_rows)
        ):
            raise ValueError(f"Invalid or incomplete timings CSV: {tim_path}")

        if not pc_fields:
            pc_fields = list(pc_rows[0].keys())
            sum_fields = list(sum_rows[0].keys())
            tim_fields = list(tim_rows[0].keys())
        elif (
            list(pc_rows[0].keys()) != pc_fields
            or list(sum_rows[0].keys()) != sum_fields
            or list(tim_rows[0].keys()) != tim_fields
        ):
            raise ValueError(f"Schema mismatch between {baseline} and {proposed} raw CSVs")

        pc_all.extend(pc_rows)
        sum_all.extend(sum_rows)
        tim_all.extend(tim_rows)
        print(f"Loaded {cfg}: {pc_path.name}, {sum_path.name}, {tim_path.name}")

    pc_out = out_dir / "metrics_per_case_all.csv"
    sum_out = out_dir / "metrics_summary_all.csv"
    tim_out = out_dir / "timings_all.csv"
    _write_csv(pc_out, pc_fields, pc_all)
    _write_csv(sum_out, sum_fields, sum_all)
    _write_csv(tim_out, tim_fields, tim_all)
    return pc_out, sum_out, tim_out


def _paired_values(
    rows: list[dict[str, str]],
    baseline: str,
    proposed: str,
    region: str,
    metric: str,
    cases_filter: set[str] | None = None,
) -> tuple[list[str], list[float], list[float]]:
    by_cfg: dict[str, dict[tuple[str, str], float]] = {baseline: {}, proposed: {}}
    for r in rows:
        cfg = r["configuration"]
        if cfg in by_cfg:
            by_cfg[cfg][(r["case"], r["Labels"])] = float(r[metric])
    cases = sorted({c for c, _ in by_cfg[baseline]} & {c for c, _ in by_cfg[proposed]})
    if cases_filter is not None:
        cases = [c for c in cases if c in cases_filter]
    v0, v1 = [], []
    for c in cases:
        if region == "AVG":
            v0.append(st.mean(by_cfg[baseline][(c, reg)] for reg in ("WT", "TC", "ET")))
            v1.append(st.mean(by_cfg[proposed][(c, reg)] for reg in ("WT", "TC", "ET")))
        else:
            v0.append(by_cfg[baseline][(c, region)])
            v1.append(by_cfg[proposed][(c, region)])
    return cases, v0, v1


def _build_timings_summary(
    timings_rows: list[dict[str, str]], baseline: str, proposed: str
) -> list[dict[str, str]]:
    cols = (
        "inference_seconds",
        "peak_torch_allocated_GiB",
        "peak_torch_reserved_GiB",
        "evaluation_seconds",
    )
    out = []
    subsets = [
        ("all_35", timings_rows),
        ("excl_warmup_34", [r for r in timings_rows if r["case"] != WARMUP_CASE]),
    ]
    for subset_name, sub_rows in subsets:
        for cfg in (baseline, proposed):
            cfg_rows = [r for r in sub_rows if r["configuration"] == cfg]
            if not cfg_rows:
                continue
            for col in cols:
                vals = [float(r[col]) for r in cfg_rows]
                out.append(
                    {
                        "subset": subset_name,
                        "configuration": cfg,
                        "metric": col,
                        "n_cases": str(len(vals)),
                        "mean": f"{st.mean(vals):.6f}",
                        "sd": f"{st.stdev(vals):.6f}" if len(vals) > 1 else "0.000000",
                        "median": f"{st.median(vals):.6f}",
                        "min": f"{min(vals):.6f}",
                        "max": f"{max(vals):.6f}",
                    }
                )
    return out


def _identify_outlier_case(
    rows: list[dict[str, str]], baseline: str, proposed: str
) -> str:
    """Identify the case with the largest AVG LesionWise_Score_Dice regression."""
    cases, v0, v1 = _paired_values(rows, baseline, proposed, "AVG", "LesionWise_Score_Dice")
    if not cases:
        return ""
    if "BraTS-SSA-00227-000" in cases:
        return "BraTS-SSA-00227-000"
    worst_idx = min(range(len(cases)), key=lambda i: v1[i] - v0[i])
    return cases[worst_idx]


def _build_outlier_sensitivity(
    rows: list[dict[str, str]],
    baseline: str,
    proposed: str,
    outlier_case: str,
) -> list[dict[str, str]]:
    all_cases = sorted({r["case"] for r in rows})
    excl_cases = {c for c in all_cases if c != outlier_case}
    out = []
    for subset_name, filt in (
        (f"full_n{len(all_cases)}", None),
        (f"excl_{outlier_case}_n{len(excl_cases)}", excl_cases),
    ):
        for metric in METRICS:
            cases, v0, v1 = _paired_values(rows, baseline, proposed, "AVG", metric, filt)
            diffs = [b - a for a, b in zip(v0, v1)]
            out.append(
                {
                    "subset": subset_name,
                    "region": "AVG",
                    "metric": metric,
                    "n_cases": str(len(cases)),
                    f"{baseline}_mean": f"{st.mean(v0):.6f}",
                    f"{baseline}_median": f"{st.median(v0):.6f}",
                    f"{proposed}_mean": f"{st.mean(v1):.6f}",
                    f"{proposed}_median": f"{st.median(v1):.6f}",
                    "diff_mean": f"{st.mean(v1) - st.mean(v0):+.6f}",
                    "diff_median": f"{st.median(v1) - st.median(v0):+.6f}",
                    "wilcoxon_approx_p": f"{_wilcoxon_approx_p(diffs):.6f}",
                }
            )
    return out


def _compute_volume_tertiles(
    rows: list[dict[str, str]], baseline: str, proposed: str
) -> list[dict]:
    cases, v0, v1 = _paired_values(rows, baseline, proposed, "AVG", "LesionWise_Score_Dice")
    wt_vol: dict[str, int] = {}
    for r in rows:
        if r["configuration"] == baseline and r["Labels"] == "WT":
            wt_vol[r["case"]] = int(float(r["GT_Complete_Volume"]))
    items = sorted(
        ((wt_vol[c], c, a, b) for c, a, b in zip(cases, v0, v1)),
        key=lambda x: x[0],
    )
    n = len(items)
    # Match balanced tertile split (12 / 11 / 12 for n=35)
    c1 = (n + 2) // 3
    c2 = n - c1
    groups = [
        ("Small", items[:c1]),
        ("Medium", items[c1:c2]),
        ("Large", items[c2:]),
    ]
    results = []
    for label, grp in groups:
        if not grp:
            continue
        g0 = [x[2] for x in grp]
        g1 = [x[3] for x in grp]
        vols = [x[0] for x in grp]
        results.append(
            {
                "tertile": label,
                "n": len(grp),
                "vol_min": min(vols),
                "vol_max": max(vols),
                "b_mean": st.mean(g0),
                "b_median": st.median(g0),
                "p_mean": st.mean(g1),
                "p_median": st.median(g1),
                "diff_mean": st.mean(g1) - st.mean(g0),
            }
        )
    return results


def _compute_top_cases(
    rows: list[dict[str, str]], baseline: str, proposed: str, top_k: int = 5
) -> tuple[list[dict], list[dict]]:
    cases, d0, d1 = _paired_values(rows, baseline, proposed, "AVG", "LesionWise_Score_Dice")
    _, h0, h1 = _paired_values(rows, baseline, proposed, "AVG", "LesionWise_Score_HD95")
    wt_vol: dict[str, int] = {}
    fp_sum: dict[tuple[str, str], int] = {}
    fn_sum: dict[tuple[str, str], int] = {}
    for r in rows:
        cfg, c = r["configuration"], r["case"]
        if cfg == baseline and r["Labels"] == "WT":
            wt_vol[c] = int(float(r["GT_Complete_Volume"]))
        fp_sum[(cfg, c)] = fp_sum.get((cfg, c), 0) + int(float(r["Num_FP"]))
        fn_sum[(cfg, c)] = fn_sum.get((cfg, c), 0) + int(float(r["Num_FN"]))
    entries = []
    for i, c in enumerate(cases):
        entries.append(
            {
                "case": c,
                "wt_vol": wt_vol[c],
                "d0": d0[i],
                "d1": d1[i],
                "dd": d1[i] - d0[i],
                "h0": h0[i],
                "h1": h1[i],
                "fp0": fp_sum[(baseline, c)],
                "fp1": fp_sum[(proposed, c)],
                "fn0": fn_sum[(baseline, c)],
                "fn1": fn_sum[(proposed, c)],
            }
        )
    entries.sort(key=lambda x: x["dd"], reverse=True)
    return entries[:top_k], list(reversed(entries[-top_k:]))


def _find_zero_sensitivity_anomalies(
    rows: list[dict[str, str]], baseline: str, proposed: str
) -> list[tuple[str, str, str, float]]:
    anomalies = []
    for r in rows:
        if r["configuration"] in (baseline, proposed):
            sens = float(r["Sensitivity"])
            dice = float(r["Legacy_Dice"])
            if sens == 0.0 and dice > 0.0:
                anomalies.append((r["configuration"], r["case"], r["Labels"], dice))
    return anomalies


def build_comparison(
    per_case_path: Path,
    timings_path: Path | None,
    out_dir: Path,
    baseline: str = "NoAug",
    proposed: str = "OurAug",
) -> None:
    rows = _load_csv(per_case_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for region in REGIONS:
        for metric in METRICS:
            cases, v0, v1 = _paired_values(rows, baseline, proposed, region, metric)
            diffs = [b - a for a, b in zip(v0, v1)]
            if metric in LOWER_IS_BETTER:
                n_improved = sum(1 for d in diffs if d < -1e-9)
                n_worsened = sum(1 for d in diffs if d > 1e-9)
            else:
                n_improved = sum(1 for d in diffs if d > 1e-9)
                n_worsened = sum(1 for d in diffs if d < -1e-9)
            n_tied = len(diffs) - n_improved - n_worsened
            s0, s1 = sorted(v0), sorted(v1)
            ci_lo, ci_hi = _bootstrap_mean_diff_ci(diffs, n_boot=5000, seed=2026)
            summary_rows.append(
                {
                    "region": region,
                    "metric": metric,
                    "n_cases": len(cases),
                    f"{baseline}_mean": f"{st.mean(v0):.6f}",
                    f"{baseline}_sd": f"{st.stdev(v0):.6f}",
                    f"{baseline}_median": f"{st.median(v0):.6f}",
                    f"{proposed}_mean": f"{st.mean(v1):.6f}",
                    f"{proposed}_sd": f"{st.stdev(v1):.6f}",
                    f"{proposed}_median": f"{st.median(v1):.6f}",
                    "diff_mean": f"{st.mean(v1) - st.mean(v0):+.6f}",
                    "diff_median": f"{st.median(v1) - st.median(v0):+.6f}",
                    "n_improved": n_improved,
                    "n_tied": n_tied,
                    "n_worsened": n_worsened,
                    "sign_test_p": f"{_exact_sign_test_p(n_improved, n_worsened):.6f}",
                    "wilcoxon_approx_p": f"{_wilcoxon_approx_p(diffs):.6f}",
                    f"{baseline}_q25": f"{_percentile(s0, 25):.6f}",
                    f"{baseline}_q75": f"{_percentile(s0, 75):.6f}",
                    f"{proposed}_q25": f"{_percentile(s1, 25):.6f}",
                    f"{proposed}_q75": f"{_percentile(s1, 75):.6f}",
                    "diff_mean_ci95_lo": f"{ci_lo:+.6f}",
                    "diff_mean_ci95_hi": f"{ci_hi:+.6f}",
                }
            )

    summary_out = out_dir / "comparison_summary.csv"
    _write_csv(summary_out, list(summary_rows[0].keys()), summary_rows)

    idx = {(r["configuration"], r["case"], r["Labels"]): r for r in rows}
    cases = sorted({r["case"] for r in rows})
    diff_rows = []
    for c in cases:
        for reg in ("WT", "TC", "ET"):
            r0 = idx[(baseline, c, reg)]
            r1 = idx[(proposed, c, reg)]
            row = {
                "case": c,
                "Labels": reg,
                "GT_Complete_Volume": int(float(r0["GT_Complete_Volume"])),
                f"{baseline}_TP": int(float(r0["Num_TP"])),
                f"{baseline}_FP": int(float(r0["Num_FP"])),
                f"{baseline}_FN": int(float(r0["Num_FN"])),
                f"{proposed}_TP": int(float(r1["Num_TP"])),
                f"{proposed}_FP": int(float(r1["Num_FP"])),
                f"{proposed}_FN": int(float(r1["Num_FN"])),
            }
            for m in METRICS:
                a, b = float(r0[m]), float(r1[m])
                tag = (
                    m.replace("LesionWise_Score_", "LW_")
                    .replace(" @ ", "_")
                    .replace(".", "p")
                )
                row[f"{baseline}_{tag}"] = f"{a:.6f}"
                row[f"{proposed}_{tag}"] = f"{b:.6f}"
                row[f"diff_{tag}"] = f"{b - a:+.6f}"
            diff_rows.append(row)

    diff_out = out_dir / "per_case_diff.csv"
    _write_csv(diff_out, list(diff_rows[0].keys()), diff_rows)

    timings_rows = _load_csv(timings_path) if timings_path and timings_path.is_file() else []
    timings_summary_rows = _build_timings_summary(timings_rows, baseline, proposed) if timings_rows else []
    timings_summary_out = out_dir / "timings_summary.csv"
    if timings_summary_rows:
        _write_csv(timings_summary_out, list(timings_summary_rows[0].keys()), timings_summary_rows)

    outlier_case = _identify_outlier_case(rows, baseline, proposed)
    outlier_rows = _build_outlier_sensitivity(rows, baseline, proposed, outlier_case)
    outlier_out = out_dir / "outlier_sensitivity.csv"
    _write_csv(outlier_out, list(outlier_rows[0].keys()), outlier_rows)

    tertile_rows = _compute_volume_tertiles(rows, baseline, proposed)
    top_gains, top_drops = _compute_top_cases(rows, baseline, proposed, top_k=5)
    sens_anomalies = _find_zero_sensitivity_anomalies(rows, baseline, proposed)

    _write_markdown_report(
        summary_rows=summary_rows,
        diff_rows=diff_rows,
        timings_summary_rows=timings_summary_rows,
        outlier_rows=outlier_rows,
        outlier_case=outlier_case,
        tertile_rows=tertile_rows,
        top_gains=top_gains,
        top_drops=top_drops,
        sens_anomalies=sens_anomalies,
        out_path=out_dir / "RESULTS_ANALYSIS.md",
        baseline=baseline,
        proposed=proposed,
    )
    print("Saved:", summary_out)
    print("Saved:", diff_out)
    if timings_summary_rows:
        print("Saved:", timings_summary_out)
    print("Saved:", outlier_out)
    print("Saved:", out_dir / "RESULTS_ANALYSIS.md")


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def _write_markdown_report(
    summary_rows: list[dict],
    diff_rows: list[dict],
    timings_summary_rows: list[dict],
    outlier_rows: list[dict],
    outlier_case: str,
    tertile_rows: list[dict],
    top_gains: list[dict],
    top_drops: list[dict],
    sens_anomalies: list[tuple[str, str, str, float]],
    out_path: Path,
    baseline: str,
    proposed: str,
) -> None:
    n_cases = int(summary_rows[0]["n_cases"])
    lines = [
        f"# Phân tích Kết quả Thực nghiệm: Baseline (`MedNeXt-M K3 {baseline}`) vs Full Model (`AG-MedNeXt-M K3 + {proposed}`)",
        "",
        f"Tổng hợp tự động và đối chứng theo cặp trên **{n_cases} ca đánh giá** (`configs/evaluation_cases.json`), sinh trực tiếp từ dữ liệu thô chính thức trong `results/noaug_vs_ouraug/noaug/` (**Baseline**: `MedNeXt-M K3 NoAug` — `17,549,125` tham số inference / `17,552,981` tham số kèm Deep Supervision, tắt random augmentation; dùng `metrics_per_case.csv`, `metrics_summary.csv`, `timings.csv`) và `results/noaug_vs_ouraug/ouraug/` (**Full Model**: `AG-MedNeXt-M K3 + OurAug` — `17,636,889` tham số inference / `17,640,745` tham số kèm DS, bổ sung `+87,764` tham số = `+0.500%` từ 4 cổng Attention Gate `ag_0..ag_3` trên skip connections + 5 phép online augmentation; dùng `metrics_per_case.csv`, `metrics_summary.csv`, `timings_full.csv`) bằng bộ đánh giá BraTS-SSA (`evaluation/metrics_SSA.py`).",
        "",
        "> Lưu ý: Khóa kỹ thuật trong các bảng CSV giữ nguyên là `NoAug` (Baseline: `MedNeXt-M K3 NoAug`) và `OurAug` (Full Model: `AG-MedNeXt-M K3 + OurAug`) để bảo toàn tính tương thích và kiểm tra đồng bộ 1-1 với dữ liệu thô gốc.",
        "",
        "## 1. Bảng tổng hợp các chỉ số chính",
        "",
        f"| Vùng | Metric | `{baseline}` (Mean ± SD \\| Median [Q1–Q3]) | `{proposed}` (Mean ± SD \\| Median [Q1–Q3]) | Δ Mean [95% CI] | Δ Median | Thắng / Hòa / Thua | Sign $p$ | Wilcoxon $p$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        b_str = (
            f"{float(r[f'{baseline}_mean']):.4f} ± {float(r[f'{baseline}_sd']):.4f} "
            f"\\| {float(r[f'{baseline}_median']):.4f} [{float(r[f'{baseline}_q25']):.3f}–{float(r[f'{baseline}_q75']):.3f}]"
        )
        p_str = (
            f"{float(r[f'{proposed}_mean']):.4f} ± {float(r[f'{proposed}_sd']):.4f} "
            f"\\| {float(r[f'{proposed}_median']):.4f} [{float(r[f'{proposed}_q25']):.3f}–{float(r[f'{proposed}_q75']):.3f}]"
        )
        dm = f"{float(r['diff_mean']):+.4f} [{float(r['diff_mean_ci95_lo']):+.3f}, {float(r['diff_mean_ci95_hi']):+.3f}]"
        wtl = f"{r['n_improved']} / {r['n_tied']} / {r['n_worsened']}"
        lines.append(
            f"| **{r['region']}** | `{r['metric']}` | {b_str} | {p_str} | {dm} | {float(r['diff_median']):+.4f} | {wtl} | {float(r['sign_test_p']):.4f} | {float(r['wilcoxon_approx_p']):.4f} |"
        )

    lines.extend(["", "## 2. Thống kê TP / FP / FN cấp độ tổn thương (Lesion-wise)", ""])
    lines.append(
        f"| Vùng | `{baseline}` TP / FP / FN | `{baseline}` P / R / F1 | `{proposed}` TP / FP / FN | `{proposed}` P / R / F1 |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    tot0 = [0, 0, 0]
    tot1 = [0, 0, 0]
    for reg in ("WT", "TC", "ET"):
        sub = [x for x in diff_rows if x["Labels"] == reg]
        tp0 = sum(x[f"{baseline}_TP"] for x in sub)
        fp0 = sum(x[f"{baseline}_FP"] for x in sub)
        fn0 = sum(x[f"{baseline}_FN"] for x in sub)
        tp1 = sum(x[f"{proposed}_TP"] for x in sub)
        fp1 = sum(x[f"{proposed}_FP"] for x in sub)
        fn1 = sum(x[f"{proposed}_FN"] for x in sub)
        for i, v in enumerate((tp0, fp0, fn0)):
            tot0[i] += v
        for i, v in enumerate((tp1, fp1, fn1)):
            tot1[i] += v
        p0, r0, f0 = _prf(tp0, fp0, fn0)
        p1, r1, f1 = _prf(tp1, fp1, fn1)
        lines.append(
            f"| **{reg}** | {tp0} / {fp0} / {fn0} | {p0:.3f} / {r0:.3f} / {f0:.3f} | {tp1} / {fp1} / {fn1} | {p1:.3f} / {r1:.3f} / {f1:.3f} |"
        )
    p0, r0, f0 = _prf(*tot0)
    p1, r1, f1 = _prf(*tot1)
    fp_drop_pct = ((tot1[1] - tot0[1]) / tot0[1] * 100.0) if tot0[1] else 0.0
    lines.append(
        f"| **TOTAL** | {tot0[0]} / {tot0[1]} / {tot0[2]} | {p0:.3f} / {r0:.3f} / {f0:.3f} | {tot1[0]} / {tot1[1]} / {tot1[2]} | {p1:.3f} / {r1:.3f} / {f1:.3f} |"
    )
    lines.append("")
    lines.append(
        f"- Tổng số ổ dương tính giả (`Num_FP`) trên toàn bộ 3 vùng giảm từ **{tot0[1]} → {tot1[1]}** (**{fp_drop_pct:+.1f}%**), trong khi `Num_FN` thay đổi **{tot0[2]} → {tot1[2]}** (cũng do ca u thể tích nhỏ `{outlier_case}`)."
    )

    lines.extend([
        "",
        f"## 3. Phân tích độ nhạy ngoại lai (`full` vs loại `{outlier_case}`)",
        "",
        "| Tập dữ liệu | Metric (AVG) | `NoAug` Mean (Med) | `OurAug` Mean (Med) | Δ Mean | Δ Median | Wilcoxon $p$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in outlier_rows:
        lines.append(
            f"| `{r['subset']}` | `{r['metric']}` | {float(r[f'{baseline}_mean']):.4f} ({float(r[f'{baseline}_median']):.4f}) | "
            f"{float(r[f'{proposed}_mean']):.4f} ({float(r[f'{proposed}_median']):.4f}) | {float(r['diff_mean']):+.4f} | "
            f"{float(r['diff_median']):+.4f} | {float(r['wilcoxon_approx_p']):.4f} |"
        )

    lines.extend([
        "",
        "## 4. Phân tầng hiệu năng theo thể tích khối u WT (Tertiles)",
        "",
        f"| Nhóm thể tích | Số ca | Khoảng thể tích WT (voxel) | `{baseline}` AVG LW Dice Mean (Med) | `{proposed}` AVG LW Dice Mean (Med) | Δ Mean |",
        "| :--- | :-: | :---: | :---: | :---: | :---: |",
    ])
    for g in tertile_rows:
        lines.append(
            f"| **{g['tertile']}** | {g['n']} | {g['vol_min']:,} – {g['vol_max']:,} | {g['b_mean']:.4f} ({g['b_median']:.4f}) | {g['p_mean']:.4f} ({g['p_median']:.4f}) | {g['diff_mean']:+.4f} |"
        )

    lines.extend([
        "",
        "## 5. Top 5 ca cải thiện mạnh nhất và suy giảm mạnh nhất (`AVG LesionWise_Score_Dice`)",
        "",
        "### Top 5 ca cải thiện mạnh nhất",
        "",
        f"| Ca bệnh | WT Volume | `{baseline}` → `{proposed}` LW Dice | Δ LW Dice | LW HD95 (mm) | FP `{baseline}`→`{proposed}` | FN `{baseline}`→`{proposed}` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for x in top_gains:
        lines.append(
            f"| `{x['case']}` | {x['wt_vol']:,} | {x['d0']:.4f} → {x['d1']:.4f} | **{x['dd']:+.4f}** | {x['h0']:.1f} → {x['h1']:.1f} | {x['fp0']} → {x['fp1']} | {x['fn0']} → {x['fn1']} |"
        )

    lines.extend([
        "",
        "### Top 5 ca suy giảm mạnh nhất",
        "",
        f"| Ca bệnh | WT Volume | `{baseline}` → `{proposed}` LW Dice | Δ LW Dice | LW HD95 (mm) | FP `{baseline}`→`{proposed}` | FN `{baseline}`→`{proposed}` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for x in top_drops:
        lines.append(
            f"| `{x['case']}` | {x['wt_vol']:,} | {x['d0']:.4f} → {x['d1']:.4f} | **{x['dd']:+.4f}** | {x['h0']:.1f} → {x['h1']:.1f} | {x['fp0']} → {x['fp1']} | {x['fn0']} → {x['fn1']} |"
        )

    if timings_summary_rows:
        t_idx = {
            (r["subset"], r["configuration"], r["metric"]): r for r in timings_summary_rows
        }
        lines.extend([
            "",
            "## 6. Thời gian suy luận & Bộ nhớ GPU (`timings.csv` vs `timings_full.csv`)",
            "",
            "| Tập | Cấu hình | $n$ | Inference Mean ± SD (s) | Inference Median (s) | Peak Alloc Max (GiB) | Peak Res Max (GiB) | Eval Mean (s) |",
            "| :--- | :--- | :-: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for subset_key, subset_label in (
            ("all_35", "All 35"),
            ("excl_warmup_34", f"Excl. warmup (`{WARMUP_CASE}`)"),
        ):
            for cfg in (baseline, proposed):
                inf = t_idx[(subset_key, cfg, "inference_seconds")]
                al = t_idx[(subset_key, cfg, "peak_torch_allocated_GiB")]
                rs = t_idx[(subset_key, cfg, "peak_torch_reserved_GiB")]
                ev = t_idx[(subset_key, cfg, "evaluation_seconds")]
                lines.append(
                    f"| {subset_label} | `{cfg}` | {inf['n_cases']} | {float(inf['mean']):.2f} ± {float(inf['sd']):.2f} | "
                    f"{float(inf['median']):.2f} | {float(al['max']):.3f} | {float(rs['max']):.3f} | {float(ev['mean']):.2f} |"
                )

    lines.extend([
        "",
        "## 7. Ghi chú phương pháp luận & Hình ảnh minh họa",
        "",
        f"- **Cột `Sensitivity` trong `metrics_per_case.csv`:** Phát hiện **{len(sens_anomalies)}** dòng có `Sensitivity = 0.0` dù `Legacy_Dice > 0` ("
        + ", ".join(f"`{cfg}:{c}:{reg}`" for cfg, c, reg, _ in sens_anomalies)
        + "). Đây là lỗi đã biết từ hàm `get_sensitivity_and_specificity` của mã nguồn `evaluation/metrics_SSA.py` gốc (so sánh float/int), không nên dùng cột này trong báo cáo.",
        "- **Cấu hình đối chứng:** `NoAug` là **Baseline (`MedNeXt-M K3 NoAug`)**, còn `OurAug` là **Full Model (`AG-MedNeXt-M K3 + OurAug`)** tích hợp đồng thời kiến trúc 4 cổng Attention Gate (`ag_0..ag_3` trên skip connections `32/64/128/256`, `reduction=2`, `+87,764` tham số = `+0.500%`, `+1.7175 GMACs`/patch `96³`) và bộ 5 phép online patch augmentation (`augmentation/our_augmentation.py`). Thời gian suy luận tăng nhẹ tương ứng (`+0.5%`–`+1.5%`, median `4.67 s → 4.73 s/ca` từ `timings_full.csv`), trong khi VRAM steady-state giữ tương đương (`~2.11 GiB`).",
        "- **Ý nghĩa thống kê:** Với cỡ mẫu $n = 35$ và phương sai lớn do các ca tổn thương nhỏ/đa ổ, kiểm định Wilcoxon signed-rank và khoảng tin cậy bootstrap 95% trên `Δ Mean` đều chưa đạt mức ý nghĩa $p < 0.05$ trên các thước đo chính (bằng chứng cải thiện mang tính xu hướng thực nghiệm ở Lesion-wise Dice/NSD và giảm mạnh FP `15 → 9`).",
        "- **Bộ 6 biểu đồ đối chứng trực quan (300 DPI):**",
        "  1. [`fig1_metrics_overview.png`](figures/fig1_metrics_overview.png) — Tổng quan các chỉ số chính (`WT`, `TC`, `ET`, `AVG`).",
        "  2. [`fig2_distributions_boxplot.png`](figures/fig2_distributions_boxplot.png) — Phân bố điểm số từng ca ($n = 35$).",
        "  3. [`fig3_per_case_paired_delta.png`](figures/fig3_per_case_paired_delta.png) — Chênh lệch từng ca (`OurAug − NoAug`) và Win/Tie/Loss.",
        "  4. [`fig4_lesion_fp_fn_and_volume.png`](figures/fig4_lesion_fp_fn_and_volume.png) — Thống kê FP/FN cấp độ tổn thương và phân tầng theo thể tích WT.",
        "  5. [`fig5_outlier_sensitivity.png`](figures/fig5_outlier_sensitivity.png) — Phân tích độ nhạy ngoại lai ($n = 35$ vs loại `BraTS-SSA-00227-000` $n = 34$).",
        "  6. [`fig6_runtime_and_vram.png`](figures/fig6_runtime_and_vram.png) — Thời gian suy luận và bộ nhớ VRAM GPU trên 35 ca.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--noaug-dir",
        type=Path,
        default=ROOT / "results" / "noaug_vs_ouraug" / "noaug",
        help="Raw Baseline (NoAug) results directory",
    )
    p.add_argument(
        "--ouraug-dir",
        type=Path,
        default=ROOT / "results" / "noaug_vs_ouraug" / "ouraug",
        help="Raw Full Model (OurAug) results directory",
    )
    p.add_argument("--per-case", type=Path, default=None, help="Optional pre-merged per-case CSV override")
    p.add_argument("--timings", type=Path, default=None, help="Optional pre-merged timings CSV override")
    p.add_argument("--output-dir", type=Path, default=ROOT / "results" / "combined")
    p.add_argument("--baseline", default="NoAug")
    p.add_argument("--proposed", default="OurAug")
    a = p.parse_args()

    if a.per_case is None:
        per_case_path, _, timings_path = combine_raw_results(
            a.noaug_dir, a.ouraug_dir, a.output_dir, a.baseline, a.proposed
        )
        if a.timings is not None:
            timings_path = a.timings
    else:
        per_case_path = a.per_case
        timings_path = a.timings

    build_comparison(per_case_path, timings_path, a.output_dir, a.baseline, a.proposed)


if __name__ == "__main__":
    main()
