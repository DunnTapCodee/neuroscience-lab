"""Prepare labeled TRAINING data for nnU-Net v2; never use the 35 evaluation IDs."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from scripts._common import ROOT, MODALITIES, EVAL_IDS, case_file, patient_cases, configure_framework

def prepare(source, raw, dataset_id):
    cases=patient_cases(source,require_seg=True)
    overlap=set(cases)&set(EVAL_IDS)
    if overlap:
        raise RuntimeError("Evaluation IDs are not allowed in training: "+", ".join(sorted(overlap)))
    if len(cases)<5:
        raise RuntimeError("At least five distinct training subjects are required for 5-fold CV.")
    name=f"Dataset{dataset_id:03d}_BraTSMedNeXt"
    dest=raw/name
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}; reuse it or select a new dataset ID.")
    (dest/"imagesTr").mkdir(parents=True)
    (dest/"labelsTr").mkdir()
    for case in cases:
        for i,m in enumerate(MODALITIES):
            shutil.copy2(case_file(source,case,m),dest/"imagesTr"/f"{case}_{i:04d}.nii.gz")
        shutil.copy2(case_file(source,case,"seg"),dest/"labelsTr"/f"{case}.nii.gz")
    # Use literal voxel labels, not the misleading shorthand in the historical
    # pretrained dataset.json. BraTS-SSA evaluator: 1 NETC, 2 edema, 3 ET.
    dataset={"channel_names":{str(i):m for i,m in enumerate(MODALITIES)},
             "labels":{"background":0,"NETC":1,"ED":2,"ET":3},
             "numTraining":len(cases),"file_ending":".nii.gz"}
    (dest/"dataset.json").write_text(json.dumps(dataset,indent=2)+"\n")
    (dest/"training_cases.json").write_text(json.dumps(cases,indent=2)+"\n")
    print(f"Prepared {len(cases)} subjects: {dest}")
    return dest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=ROOT/"data"/"training")
    p.add_argument("--dataset-id",type=int,default=2025)
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--reuse-raw",action="store_true",help="Plan/preprocess an already prepared dataset.")
    a=p.parse_args()
    if a.dataset_id<1: p.error("Dataset ID must be positive")
    configure_framework()
    raw=Path(os.environ["nnUNet_raw"])
    if not a.reuse_raw: prepare(a.input,raw,a.dataset_id)
    if a.prepare_only: return
    from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints import plan_and_preprocess_entry
    sys.argv=["nnUNetv2_plan_and_preprocess","-d",str(a.dataset_id),"-c","3d_fullres","--verify_dataset_integrity"]
    plan_and_preprocess_entry()

if __name__=="__main__":
    main()
