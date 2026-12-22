#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download the same public processed BraTS-Africa archive as Kaggle V2/V3.
Arrange the 60 public 2023 training IDs and exact 35 V2/V3 IDs.
Requires Python 3.10+ and curl (Windows 10/11: curl.exe).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from urllib.parse import quote

TRAIN_IDS = """
00002 00007 00008 00010 00011 00012 00014 00015 00025 00026
00028 00037 00041 00044 00046 00047 00049 00050 00051 00055
00056 00057 00068 00074 00076 00078 00080 00081 00092 00093
00095 00096 00097 00110 00112 00113 00115 00116 00117 00119
00120 00121 00122 00127 00131 00133 00135 00141 00144 00146
00150 00152 00161 00202 00213 00215 00220 00221 00223 00230
""".split()
EVAL_IDS = """
00125 00126 00129 00130 00132 00134 00136 00137 00138 00139
00140 00143 00148 00154 00155 00157 00158 00163 00169 00171
00174 00175 00179 00180 00188 00192 00198 00206 00207 00210
00218 00225 00226 00227 00228
""".split()
CASES = {
    "training": ["BraTS-SSA-" + x + "-000" for x in TRAIN_IDS],
    "evaluation": ["BraTS-SSA-" + x + "-000" for x in EVAL_IDS],
}
SUFFIXES = ("t1n", "t1c", "t2f", "t2w", "seg")
ZIP_NAME = "PKG - BraTS-Africa.zip"
ZIP_BYTES = 1687608118
MIRRORS = [
    ("krohn/brats-africa", "92a31dc194ce879447cf2cd4da88b477319873fe"),
    ("Astride1/brats-africa", "main"),
]
DATA_SOURCE = "https://www.cancerimagingarchive.net/collection/brats-africa/"
TRAIN_SOURCE = "https://huggingface.co/datasets/MedOtter/brats2023-ssa/tree/main/ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData_V2"
COHORT_NOTE = ("60 public BraTS-SSA 2023 training IDs and the exact 35 V2/V3 evaluation IDs. "
               "The original SPARK checkpoint training roster and the official 2025 "
               "validation membership have not been independently verified.")
CITATION = ("Adewole et al. (2024). Expanding the Brain Tumor Segmentation (BraTS) "
            "data to include African Populations (BraTS-Africa) (version 1) [Dataset]. "
            "The Cancer Imaging Archive. https://doi.org/10.7937/v8h6-8x67")
assert len(CASES["training"]) == len(set(CASES["training"])) == 60
assert len(CASES["evaluation"]) == len(set(CASES["evaluation"])) == 35
assert not set(CASES["training"]) & set(CASES["evaluation"])


def check_archive(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != ZIP_BYTES:
        raise ValueError(f"Unexpected archive size: {path.stat().st_size:,}; expected {ZIP_BYTES:,}.")
    if not zipfile.is_zipfile(path):
        raise ValueError("Not a valid ZIP archive: " + str(path))


def download(cache: Path) -> tuple[Path, str]:
    cache.mkdir(parents=True, exist_ok=True)
    final = cache / ZIP_NAME
    if final.exists():
        try:
            check_archive(final)
            print("Using existing archive:", final)
            return final, "local cached archive"
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"Cached archive invalid. Move it aside and retry: {final}: {exc}") from exc
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl not found. Download the archive manually, then use --archive.")
    for repo, rev in MIRRORS:
        part = cache / f"{repo.split('/')[0]}-BraTS-Africa.zip.part"
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{quote(ZIP_NAME)}?download=true"
        if part.exists() and part.stat().st_size == ZIP_BYTES:
            try:
                check_archive(part)
                part.replace(final)
                return final, repo
            except (ValueError, OSError):
                print("Existing partial file invalid; move it aside:", part)
                continue
        if part.exists() and part.stat().st_size > ZIP_BYTES:
            print("Existing partial file larger than expected; move it aside:", part)
            continue
        print(f"Downloading {repo} ({ZIP_BYTES / 1e9:.2f} GB). Interrupted downloads can resume.")
        cmd = [curl, "--fail", "--location", "--retry", "3", "--retry-delay", "2",
               "--connect-timeout", "30", "--continue-at", "-", "--output", str(part), url]
        try:
            subprocess.run(cmd, check=True)
            check_archive(part)
            part.replace(final)
            return final, repo
        except (subprocess.CalledProcessError, ValueError, OSError) as exc:
            print(f"Download failed for {repo}: {exc}")
    raise RuntimeError("Could not download a complete archive. Keep partial files for retry, or use --archive with a manually downloaded ZIP.")


def read_index(z: zipfile.ZipFile) -> dict[tuple[str, str], zipfile.ZipInfo]:
    index = {}
    for info in z.infolist():
        p = PurePosixPath(info.filename)
        if info.is_dir() or len(p.parts) < 3 or p.parts[-3] != "95_Glioma":
            continue
        case = p.parts[-2]
        for suffix in SUFFIXES:
            if p.name == f"{case}-{suffix}.nii.gz":
                key = (case, suffix)
                if key in index:
                    raise ValueError(f"Duplicate archive entry {key}")
                if info.file_size <= 0:
                    raise ValueError(f"Empty archive entry {key}")
                index[key] = info
    expected = {(c, s) for cases in CASES.values() for c in cases for s in SUFFIXES}
    actual = set(index)
    if actual != expected:
        raise ValueError(f"Archive cohort differs. Missing: {sorted(expected-actual)[:10]}. Unexpected: {sorted(actual-expected)[:10]}. "
                         f"Expected 475 files; found {len(actual)}.")
    return index


def check_existing_dirs(root: Path) -> None:
    for split, cases in CASES.items():
        d = root / "data" / split
        if d.exists():
            extra = sorted(p.name for p in d.iterdir() if p.is_dir() and p.name.startswith("BraTS-SSA-")
                           and p.name not in set(cases))
            if extra:
                raise RuntimeError(f"Unexpected patient IDs already in {d}: {extra}. Move them out before running.")


def fingerprint(path: Path) -> tuple[str, int, int]:
    sha = hashlib.sha256()
    crc = 0
    n = 0
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            n += len(chunk)
            sha.update(chunk)
            crc = zlib.crc32(chunk, crc)
    return sha.hexdigest(), crc, n


def extract(root: Path, archive: Path) -> list[dict]:
    check_existing_dirs(root)
    rows = []
    with zipfile.ZipFile(archive) as z:
        index = read_index(z)
        print("Archive check: 95 exact patient IDs, 475 files. No train/evaluation ID overlap.")
        for split, cases in CASES.items():
            print(f"Extracting {split}: {len(cases)} patients")
            for i, case in enumerate(cases, 1):
                for suffix in SUFFIXES:
                    info = index[(case, suffix)]
                    dest = root / "data" / split / case / f"{case}-{suffix}.nii.gz"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists():
                        sha, crc, n = fingerprint(dest)
                        if (n, crc) != (info.file_size, info.CRC):
                            raise RuntimeError(f"Existing file differs from archive; not overwriting: {dest}")
                    else:
                        # Write only a whitelisted filename and never extract arbitrary paths.
                        temp = dest.with_name(dest.name + ".part")
                        if temp.exists():
                            temp.unlink()
                        try:
                            with z.open(info) as fi, temp.open("wb") as fo:
                                shutil.copyfileobj(fi, fo, length=1024 * 1024)
                            sha, crc, n = fingerprint(temp)
                            if (n, crc) != (info.file_size, info.CRC):
                                raise ValueError(f"CRC or length mismatch: {dest}")
                            with temp.open("rb") as f:
                                if f.read(2) != b"\x1f\x8b":
                                    raise ValueError(f"Not a gzip file: {dest}")
                            temp.replace(dest)
                        except Exception:
                            temp.unlink(missing_ok=True)
                            raise
                    rows.append({"split": split, "case_id": case, "modality": suffix,
                                 "file": dest.relative_to(root).as_posix(),
                                 "bytes": n, "sha256": sha})
                print(f"[{i:02}/{len(cases)}] {case}")
    return rows


def write_report(root: Path, rows: list[dict], archive: Path, mirror: str) -> None:
    data = root / "data"
    with (data / "dataset_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "case_id", "modality", "file", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)
    report = {
        "dataset": "BraTS-Africa v1 (processed public MRI and segmentations)",
        "source": DATA_SOURCE, "mirror": mirror, "training_id_source": TRAIN_SOURCE,
        "license": "CC BY 4.0", "citation": CITATION, "cohort_note": COHORT_NOTE,
        "archive_name": archive.name, "archive_bytes": archive.stat().st_size,
        "patient_counts": {k: len(v) for k, v in CASES.items()},
        "files": len(rows), "cross_split_id_overlap": 0, "total_dataset_bytes": sum(r["bytes"] for r in rows),
        "validation": "exact expected 95 IDs and 475 archive entries; CRC32 and byte length checked per output file; SHA256 recorded",
        "cases": CASES,
    }
    (data / "dataset_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (data / "README_DATA.md").write_text(
        f"# BraTS-Africa data\n\n{CITATION}\n\n"
        f"Source: {DATA_SOURCE}\n\n"
        f"License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
        f"Training IDs: {TRAIN_SOURCE}\n\n{COHORT_NOTE}\n\n"
        "Only the organization of the public processed files was changed. MRI and segmentation contents were not modified. "
        "See dataset_manifest.csv and dataset_report.json for file checksums and cohort information.\n",
        encoding="utf-8")
    print("\nSUCCESS: training = 60 patients / 300 files; evaluation = 35 patients / 175 files.")
    print("Total:", len(rows), "files. Manifest:", data / "dataset_manifest.csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parent,
                   help="BraTS_MedNeXt project root; default: directory containing this script.")
    p.add_argument("--archive", type=Path, help="Use a previously downloaded source ZIP instead of downloading.")
    args = p.parse_args()
    root = args.project.resolve()
    if not (root / "data").is_dir() or not (root / "configs").is_dir():
        raise RuntimeError(f"Not the expected BraTS_MedNeXt project directory: {root}. "
                           "Copy this script to the project root or pass --project.")
    if args.archive:
        archive, mirror = args.archive.resolve(), "manually supplied archive; verify source separately"
    else:
        archive, mirror = download(root / ".brats_download")
    check_archive(archive)
    rows = extract(root, archive)
    write_report(root, rows, archive, mirror)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
