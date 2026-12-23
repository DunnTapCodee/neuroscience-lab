"""Verify original source, cohort isolation and saved ablation metrics; no ML deps needed."""
import ast
import csv
import hashlib
import json
from scripts._common import ROOT, EVAL_IDS, sha256_file, verified, weights_path
from evaluation.compare_experiments import EXPECTED_FIGURES, _resolve_timings_path


def _read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _sha256_lf(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for rel, info in manifest["files"].items():
        path = ROOT / rel
        expected_sha = info["sha256"]
        if sha256_file(path) != expected_sha and _sha256_lf(path) != expected_sha:
            raise RuntimeError(f"Changed source/config: {rel}")

    for path in ROOT.rglob("*.py"):
        if any(x.startswith(".venv") or x in ("data", "outputs") for x in path.relative_to(ROOT).parts):
            continue
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))

    cohort = json.loads((ROOT / "configs" / "experiments" / "cohort.json").read_text(encoding="utf-8"))
    if len(cohort["training"]) != 60 or len(set(cohort["training"])) != 60:
        raise RuntimeError("Expected 60 unique training cases in configs/experiments/cohort.json")
    if set(cohort["evaluation"]) != set(EVAL_IDS) or set(cohort["training"]) & set(EVAL_IDS):
        raise RuntimeError("Cohort evaluation cases must match EVAL_IDS and stay disjoint from training")

    configs = {"NoAug", "OurAug"}
    combined_dir = ROOT / "results" / "combined"
    per_case_path = combined_dir / "metrics_per_case_all.csv"
    rows = _read_csv(per_case_path)
    expected = {(c, k, r) for c in configs for k in EVAL_IDS for r in ("WT", "TC", "ET")}
    observed = {(x["configuration"], x["case"], x["Labels"]) for x in rows}
    if observed != expected or len(rows) != len(expected):
        raise RuntimeError("Saved metrics_per_case_all.csv is not complete/matched")

    summary_rows = _read_csv(combined_dir / "metrics_summary_all.csv")
    expected_summary = {(c, r) for c in configs for r in ("WT", "TC", "ET", "AVG")}
    observed_summary = {(x["configuration"], x["region"]) for x in summary_rows}
    if observed_summary != expected_summary or any(int(x["n_cases"]) != len(EVAL_IDS) for x in summary_rows):
        raise RuntimeError("Saved metrics_summary_all.csv is not complete/matched")

    timings_rows = _read_csv(combined_dir / "timings_all.csv")
    expected_timings = {(c, k) for c in configs for k in EVAL_IDS}
    observed_timings = {(x["configuration"], x["case"]) for x in timings_rows}
    if observed_timings != expected_timings or len(timings_rows) != len(expected_timings):
        raise RuntimeError("Saved timings_all.csv is not complete/matched")

    # Verify results/combined/ stays strictly synchronized with official raw tables
    raw_pc_all, raw_sum_all, raw_tim_all = [], [], []
    for sub_dir, cfg_name in [("noaug", "NoAug"), ("ouraug", "OurAug")]:
        base = ROOT / "results" / "noaug_vs_ouraug" / sub_dir
        sub_pc = _read_csv(base / "metrics_per_case.csv")
        sub_sum = _read_csv(base / "metrics_summary.csv")
        sub_tim = _read_csv(_resolve_timings_path(base))
        if {(x["configuration"], x["case"], x["Labels"]) for x in sub_pc} != {
            (cfg_name, k, r) for k in EVAL_IDS for r in ("WT", "TC", "ET")
        }:
            raise RuntimeError(f"Incomplete per-case CSV in {base}")
        raw_pc_all.extend(sub_pc)
        raw_sum_all.extend(sub_sum)
        raw_tim_all.extend(sub_tim)

    if rows != raw_pc_all:
        raise RuntimeError("results/combined/metrics_per_case_all.csv is out of sync with raw tables")
    if summary_rows != raw_sum_all:
        raise RuntimeError("results/combined/metrics_summary_all.csv is out of sync with raw tables")
    if timings_rows != raw_tim_all:
        raise RuntimeError("results/combined/timings_all.csv is out of sync with raw timings CSVs")

    fig_dir = combined_dir / "figures"
    missing_figs = [name for name in EXPECTED_FIGURES if not (fig_dir / name).is_file()]
    if missing_figs:
        raise RuntimeError(f"Missing expected figures in {fig_dir}: {', '.join(missing_figs)}")

    print(
        f"OK: {len(manifest['files'])} original source/config hashes, Python syntax, "
        f"60/35 cohort separation, {len(rows)} saved metric rows ({', '.join(sorted(configs))}), "
        f"raw-to-combined sync, and {len(EXPECTED_FIGURES)} figures."
    )
    for f in range(5):
        path = weights_path(f)
        print(f"fold {f}:", "SHA-256 OK" if verified(path, f) else "not included / needs import or download")
    print("No training/inference was executed by this check.")


if __name__ == "__main__":
    main()
