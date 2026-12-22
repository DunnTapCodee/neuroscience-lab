"""Verify original source, cohort isolation and saved ablation metrics; no ML deps needed."""
import ast
import csv
import json
from scripts._common import ROOT, EVAL_IDS, MANIFEST, sha256_file, verified, weights_path


def _read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for rel, info in manifest["files"].items():
        path = ROOT / rel
        if sha256_file(path) != info["sha256"]:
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
    per_case_path = ROOT / "results" / "combined" / "metrics_per_case_all.csv"
    rows = _read_csv(per_case_path)
    expected = {(c, k, r) for c in configs for k in EVAL_IDS for r in ("WT", "TC", "ET")}
    observed = {(x["configuration"], x["case"], x["Labels"]) for x in rows}
    if observed != expected or len(rows) != len(expected):
        raise RuntimeError("Saved metrics_per_case_all.csv is not complete/matched")

    summary_rows = _read_csv(ROOT / "results" / "combined" / "metrics_summary_all.csv")
    expected_summary = {(c, r) for c in configs for r in ("WT", "TC", "ET", "AVG")}
    observed_summary = {(x["configuration"], x["region"]) for x in summary_rows}
    if observed_summary != expected_summary or any(int(x["n_cases"]) != len(EVAL_IDS) for x in summary_rows):
        raise RuntimeError("Saved metrics_summary_all.csv is not complete/matched")

    timings_rows = _read_csv(ROOT / "results" / "combined" / "timings_all.csv")
    expected_timings = {(c, k) for c in configs for k in EVAL_IDS}
    observed_timings = {(x["configuration"], x["case"]) for x in timings_rows}
    if observed_timings != expected_timings or len(timings_rows) != len(expected_timings):
        raise RuntimeError("Saved timings_all.csv is not complete/matched")

    for sub_dir, cfg_name in [("noaug", "NoAug"), ("ouraug", "OurAug")]:
        base = ROOT / "results" / "noaug_vs_ouraug" / sub_dir
        sub_pc = _read_csv(base / "metrics_per_case.csv")
        if {(x["configuration"], x["case"], x["Labels"]) for x in sub_pc} != {
            (cfg_name, k, r) for k in EVAL_IDS for r in ("WT", "TC", "ET")
        }:
            raise RuntimeError(f"Incomplete per-case CSV in {base}")

    print(
        f"OK: {len(manifest['files'])} original source/config hashes, Python syntax, "
        f"60/35 cohort separation, {len(rows)} saved metric rows ({', '.join(sorted(configs))})."
    )
    for f in range(5):
        path = weights_path(f)
        print(f"fold {f}:", "SHA-256 OK" if verified(path, f) else "not included / needs import or download")
    print("No training/inference was executed by this check.")


if __name__ == "__main__":
    main()
