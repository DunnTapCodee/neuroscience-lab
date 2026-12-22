"""Run a NEW paired MedNeXt-M K3 ablation. No pretrained weights are loaded."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import shutil
import sys
from scripts._common import ROOT, MODALITIES, EVAL_IDS, configure_framework, sha256_file

COHORT = ROOT / "configs" / "experiments" / "cohort.json"
NAMES = {
    "noaug": "nnUNetTrainer_MedNext_NoAug",
    "ouraug": "nnUNetTrainer_MedNext_OurAug",
    "ag_noaug": "nnUNetTrainer_AGMedNext_NoAug",
    "ag_ouraug": "nnUNetTrainer_AGMedNext_OurAug",
}
PEER_MODE = {
    "noaug": "ouraug",
    "ouraug": "noaug",
    "ag_noaug": "ag_ouraug",
    "ag_ouraug": "ag_noaug",
}


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write_json(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def register():
    """Use a dedicated venv. Never replace conflicting files in site-packages."""
    import nnunetv2
    target = Path(nnunetv2.__file__).resolve().parent / "training" / "nnUNetTrainer"
    if sha256_file(target / "nnUNetTrainer.py") != sha256_file(ROOT / "trainers/reference/nnUNetTrainer.py"):
        raise RuntimeError("Installed base trainer differs from the project's verified 2.6.0 reference.")
    for name in ("nnUNetTrainer_MedNext_Study", *NAMES.values()):
        src, dst = ROOT / "trainers" / (name + ".py"), target / (name + ".py")
        if dst.exists() and sha256_file(src) != sha256_file(dst):
            raise FileExistsError(f"Conflicting trainer: {dst}. Use a fresh dedicated environment.")
        if not dst.exists():
            shutil.copy2(src, dst)
        print("Registered:", dst)


def validate_splits(splits, train_ids):
    all_ids = set(train_ids)
    if len(splits) != 5 or len(all_ids) != 60:
        raise RuntimeError("Expected 5 folds and exactly 60 unique training patients")
    seen = []
    for split in splits:
        tr, va = split["train"], split["val"]
        if (len(tr) != 48 or len(va) != 12 or len(set(tr)) != 48 or len(set(va)) != 12
                or set(tr) & set(va) or (set(tr) | set(va)) != all_ids):
            raise RuntimeError("Invalid 48/12 fold")
        seen.extend(va)
    if len(seen) != 60 or set(seen) != all_ids:
        raise RuntimeError("Each training patient must occur in validation precisely once")


def prepare_protocol(dataset_id, fold):
    import numpy as np
    import nibabel as nib
    from nnunetv2.utilities.crossval_split import generate_crossval_split
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

    cohort = read_json(COHORT)
    ids = sorted(cohort["training"])
    if len(ids) != 60 or len(set(ids)) != 60 or len(set(cohort["evaluation"])) != 35:
        raise RuntimeError("Invalid cohort manifest")
    if set(cohort["evaluation"]) != set(EVAL_IDS) or set(ids) & set(EVAL_IDS):
        raise RuntimeError("Expected original 60/35 separation; evaluation cannot enter training")
    name = f"Dataset{dataset_id:03d}_BraTSMedNeXt"
    raw = Path(os.environ["nnUNet_raw"]) / name
    pre = Path(os.environ["nnUNet_preprocessed"]) / name
    pp = pre / "nnUNetPlans.json"
    if not pp.is_file():
        raise FileNotFoundError(f"{pp}; first run scripts.preprocess on data/training")
    if sorted(read_json(raw / "training_cases.json")) != ids:
        raise RuntimeError("Raw cases differ from fixed 60-patient training list")
    if sorted(p.name[:-7] for p in (raw / "labelsTr").glob("*.nii.gz")) != ids:
        raise RuntimeError("Raw labels differ from training cohort")
    ds = read_json(pre / "dataset.json")
    if (ds["numTraining"] != 60 or ds["labels"] != {"background":0,"NETC":1,"ED":2,"ET":3}
            or [ds["channel_names"][str(i)] for i in range(4)] != list(MODALITIES)):
        raise RuntimeError("Wrong dataset labels, channel order or number of cases")
    plans = read_json(pp)
    pm = PlansManager(plans)
    cm = pm.get_configuration("3d_fullres")
    if pm.dataset_name != name or pm.plans_name != "nnUNetPlans":
        raise RuntimeError("Unexpected dataset/plans name")
    if (plans["image_reader_writer"] != "SimpleITKIO" or list(plans["transpose_forward"]) != [0,1,2]
            or not np.allclose(cm.spacing, [1,1,1])):
        raise RuntimeError("OurAug XYZ adapter expects SimpleITKIO, identity transpose and 1 mm isotropic spacing. Do not bypass: review plans.")
    patch = list(map(int, cm.patch_size))
    if len(patch) != 3 or any(p % 16 != 0 for p in patch):
        raise RuntimeError(f"MedNeXt requires 3D patch divisible by 16: {patch}")
    for case in ids:
        im = nib.load(str(raw / "imagesTr" / f"{case}_0000.nii.gz"))
        a = im.affine[:3,:3]
        if (not np.allclose(a, np.diag(np.diag(a)), atol=1e-3)
                or not np.allclose(np.abs(np.diag(a)), 1, atol=1e-3)):
            raise RuntimeError(f"Non-axis aligned / non-1mm MRI: {case}; review spatial transform assumptions.")
    data_folder = pre / cm.data_identifier
    cls = infer_dataset_class(str(data_folder))
    found = sorted(map(str, cls.get_identifiers(str(data_folder))))
    if found != ids:
        raise RuntimeError("Preprocessed patient IDs differ from expected cohort")
    expected = [{k: list(map(str, s[k])) for k in ("train","val")}
                for s in generate_crossval_split(ids, seed=12345, n_splits=5)]
    validate_splits(expected, ids)
    split_path = pre / "splits_final.json"
    if split_path.exists():
        actual = read_json(split_path)
        validate_splits(actual, ids)
        if [{k: sorted(s[k]) for k in ("train","val")} for s in actual] != [
                {k: sorted(s[k]) for k in ("train","val")} for s in expected]:
            raise RuntimeError("Existing split differs from seed=12345 split. Preserve it and choose a fresh dataset ID for this protocol.")
    else:
        write_json(split_path, expected)
    return name, {
        "training_cases": ids,
        "external_evaluation_cases": cohort["evaluation"],
        "split_seed":12345,
        "split_sha256": sha256_file(split_path),
        "fold": fold,
        "fold_training_cases": expected[fold]["train"],
        "fold_validation_cases": expected[fold]["val"],
        "plans_sha256": sha256_file(pp),
        "dataset_sha256":sha256_file(pre/"dataset.json"),
        "patch_size":patch,
        "batch_size":int(cm.batch_size),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=NAMES, default="noaug")
    p.add_argument("--fold", type=int, choices=range(5), default=0)
    p.add_argument("--dataset-id", type=int, default=2025)
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--data-workers", type=int, default=0, help="Use same value in both arms; 0 avoids asynchronous DA workers")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--pilot", action="store_true", help="Separate trainer, one epoch with 2 train + 1 val iterations, then full 12-case internal validation")
    budget.add_argument("--quick", action="store_true", help="Separate short-budget experiment: 5 epochs with 100 train + 20 val iterations")
    p.add_argument("--register-only", action="store_true")
    p.add_argument("--resume", action="store_true", help="Continue only an existing run with identical configuration")
    a = p.parse_args(argv)
    if a.data_workers < 0:
        p.error("--data-workers must be nonnegative")
    configure_framework()
    # Ensure imports work in spawned validation/data workers as well as main.
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([str(ROOT), str(ROOT/"models"), *os.environ.get("PYTHONPATH","").split(os.pathsep)]))
    os.environ["nnUNet_compile"] = "false"
    os.environ["nnUNet_n_proc_DA"] = str(a.data_workers)
    register()
    if a.register_only:
        return

    import numpy as np
    import torch
    from augmentation.our_augmentation import augmentation_config
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Use GPU for both full trainings.")
    name, protocol = prepare_protocol(a.dataset_id, a.fold)
    suffix = "Pilot" if a.pilot else "Quick" if a.quick else ""
    trainer = NAMES[a.mode] + suffix
    peer = NAMES[PEER_MODE[a.mode]] + suffix
    base = Path(os.environ["nnUNet_results"]) / name
    out = base / (trainer+"__nnUNetPlans__3d_fullres") / f"fold_{a.fold}"
    peer_out = base / (peer+"__nnUNetPlans__3d_fullres") / f"fold_{a.fold}"
    seed = 2026 + a.fold
    protocol.update({
        "seed":seed,
        "model":"AG-MedNeXt-M kernel 3" if a.mode.startswith("ag_") else "MedNeXt-M kernel 3",
        "epochs": 1 if a.pilot else 5 if a.quick else 50,
        "training_iterations_per_epoch":2 if a.pilot else 100 if a.quick else 250,
        "validation_iterations_per_epoch":1 if a.pilot else 20 if a.quick else 50,
        "optimizer":"SGD Nesterov momentum 0.99 / PolyLR",
        "initial_learning_rate":0.01,
        "weight_decay":3e-5,
        "device":a.device,
        "gpu":torch.cuda.get_device_name(0) if a.device=="cuda" else None,
        "data_workers":a.data_workers,
        "versions":{k:version(k) for k in ("nnunetv2","batchgeneratorsv2","torch","torchio","numpy","scipy")},
        "cuda_version":torch.version.cuda,
        "pretrained":False,
        "test_time_mirroring":False,
        "code_sha256":{str(f.relative_to(ROOT)).replace(os.sep,"/"):sha256_file(f) for f in sorted([
            ROOT/"scripts/train_ablation.py",
            ROOT/"trainers/nnUNetTrainer_MedNext_Study.py",
            ROOT/"trainers/reference/nnUNetTrainer.py",
            *(ROOT/"trainers"/(n+".py") for n in NAMES.values()),
            ROOT/"augmentation/our_augmentation.py",
            *list((ROOT/"models/nnunet_mednext/network_architecture/mednextv1").glob("*.py"))])},
    })
    record={"mode":a.mode, "trainer":trainer, "protocol":protocol,
            "augmentation":augmentation_config() if a.mode in ("ouraug", "ag_ouraug") else None}
    # Normalise tuples to lists for consistent JSON comparison on subsequent runs.
    record=json.loads(json.dumps(record))
    cfg=out/"ablation_run_config.json"
    peer_cfg=peer_out/"ablation_run_config.json"
    if peer_cfg.exists() and read_json(peer_cfg)["protocol"] != record["protocol"]:
        raise RuntimeError(f"Paired arm has different protocol: {peer_cfg}. Use the same data, plans, code, device and hyperparameters.")
    if a.resume:
        if not cfg.is_file() or read_json(cfg)!=record:
            raise RuntimeError("Resume requires identical saved protocol")
        if not any((out/f).is_file() for f in ("checkpoint_latest.pth","checkpoint_final.pth","checkpoint_best.pth")):
            raise FileNotFoundError("No training checkpoint to resume")
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Run directory already exists: {out}. Use --resume or archive this run first.")
        write_json(cfg,record)

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if a.device=="cuda":
        torch.cuda.manual_seed_all(seed)
    # Same initial weights are checked separately; GPU kernels and worker
    # scheduling do not promise bitwise deterministic training.
    torch.backends.cudnn.benchmark=False
    print(f"NEW training: {trainer}, fold={a.fold}, 48 train / 12 internal val; 35 held aside.",flush=True)
    print(f"Patch={protocol['patch_size']}; batch={protocol['batch_size']}; epochs={protocol['epochs']}; seed={seed}",flush=True)
    from nnunetv2.run.run_training import run_training_entry
    sys.argv=["nnUNetv2_train",str(a.dataset_id),"3d_fullres",str(a.fold),"-tr",trainer,"-device",a.device]
    if a.resume:
        sys.argv.append("--c")
    run_training_entry()
    own_init, other_init = out/"initialization.json", peer_out/"initialization.json"
    if own_init.exists() and other_init.exists():
        if read_json(own_init)["initial_weights_sha256"] != read_json(other_init)["initial_weights_sha256"]:
            raise RuntimeError("Paired initial weights differ; do not interpret this pair as a controlled ablation.")
        print("Paired initial weights match.")
    print("Results:",out)


if __name__=="__main__":
    main()
