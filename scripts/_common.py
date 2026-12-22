"""Project-wide paths, hash verification and nnU-Net environment (new glue code)."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
WEIGHTS = ROOT / "checkpoints"
MODALITIES = ("t1n", "t1c", "t2f", "t2w")
MANIFEST = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8"))
EVAL_IDS = json.loads((CONFIG / "evaluation_cases.json").read_text(encoding="utf-8"))["cases"]

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def weights_path(fold):
    return WEIGHTS / f"fold_{fold}" / "checkpoint_best.pth"

def verified(path, fold):
    path = Path(path)
    info = MANIFEST["folds"][str(fold)]
    return path.is_file() and path.stat().st_size == info["bytes"] and sha256_file(path) == info["sha256"]

def require_weights(fold):
    path = weights_path(fold)
    if not verified(path, fold):
        raise RuntimeError(f"Missing/invalid official fold {fold}: {path}. Run python -m scripts.fetch_checkpoints --folds {fold}")
    return path

def configure_framework():
    """Configure before importing nnunetv2. Preserve external path overrides."""
    models = str(ROOT / "models")
    if models not in sys.path:
        sys.path.insert(0, models)
    old = os.environ.get("PYTHONPATH")
    if old and models in old.split(os.pathsep):
        os.environ["PYTHONPATH"] = old
    else:
        os.environ["PYTHONPATH"] = models + (os.pathsep + old if old else "")
    for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        default = ROOT / "data" / name
        os.environ.setdefault(name, str(default))
        Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("nnUNet_compile", "false")
    # Use the exact framework release from the original V2/V3 runs.
    from importlib.metadata import version
    found = version("nnunetv2")
    if found != "2.6.0":
        raise RuntimeError(f"Expected nnunetv2 2.6.0, found {found}. Use a dedicated environment.")

def patient_cases(root, require_seg=False):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    cases = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name.startswith("BraTS-SSA-"))
    if not cases:
        raise RuntimeError(f"No BraTS-SSA subject directories in {root}")
    for case in cases:
        for m in MODALITIES + (("seg",) if require_seg else ()):
            if not case_file(root, case, m).is_file():
                raise FileNotFoundError(case_file(root, case, m))
    return cases

def case_file(root, case, modality):
    return Path(root) / case / f"{case}-{modality}.nii.gz"
