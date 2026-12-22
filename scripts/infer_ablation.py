"""Evaluate only newly trained MedNeXt ablation checkpoints, never official weights."""
import argparse
import json
import os
from pathlib import Path
import time
from scripts._common import ROOT, MODALITIES, EVAL_IDS, case_file, patient_cases, configure_framework, sha256_file
from scripts.train_ablation import NAMES, read_json, write_json


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=NAMES,required=True)
    p.add_argument("--fold",type=int,choices=range(5),default=0)
    p.add_argument("--dataset-id",type=int,default=2025)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--input",type=Path,default=ROOT/"data/evaluation")
    p.add_argument("--output",type=Path)
    p.add_argument("--limit",type=int,default=0)
    a=p.parse_args(argv)
    if a.limit<0 or a.threads<1:
        p.error("Invalid limit/threads")
    configure_framework()
    import torch
    import numpy as np
    import nibabel as nib
    from nnunet_mednext import create_ag_mednext_v1, create_mednext_v1
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    torch.set_num_threads(a.threads)
    torch.backends.cudnn.benchmark=False
    if a.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available")
    device=torch.device(a.device)
    trainer=NAMES[a.mode]+("Quick" if a.quick else "")
    base=Path(os.environ["nnUNet_results"])/f"Dataset{a.dataset_id:03d}_BraTSMedNeXt"/(trainer+"__nnUNetPlans__3d_fullres")
    fold=base/f"fold_{a.fold}"
    record=read_json(fold/"ablation_run_config.json")
    init=read_json(fold/"initialization.json")
    if record["trainer"]!=trainer or record["protocol"]["pretrained"] is not False:
        raise RuntimeError("Not a new ablation training run")
    path=fold/"checkpoint_best.pth"
    if not (fold/"checkpoint_final.pth").is_file():
        raise RuntimeError("Finish training before external evaluation")
    # Only trust checkpoints created by your own local/Kaggle training run.
    ckpt=torch.load(str(path),map_location="cpu",weights_only=False)
    if ckpt["trainer_name"]!=trainer or ckpt["init_args"]["fold"]!=a.fold:
        raise RuntimeError("Wrong checkpoint trainer or fold")
    state=ckpt["network_weights"]
    del ckpt
    ds=read_json(base/"dataset.json")
    if ds["labels"]!={"background":0,"NETC":1,"ED":2,"ET":3} or [ds["channel_names"][str(i)] for i in range(4)]!=list(MODALITIES):
        raise RuntimeError("Invalid dataset labels/channels")
    pm=PlansManager(read_json(base/"plans.json"))
    cm=pm.get_configuration("3d_fullres")
    # Training checkpoints retain DS heads; load all weights strictly before
    # disabling extra heads for inference. No conversion to historical weights.
    factory=create_ag_mednext_v1 if a.mode.startswith("ag_") else create_mednext_v1
    net=factory(4,4,"M",kernel_size=3,deep_supervision=True)
    net.load_state_dict(state,strict=True)
    net.do_ds=False
    net.outside_block_checkpointing=False
    net.eval()
    pred=nnUNetPredictor(tile_step_size=.5,use_gaussian=True,use_mirroring=False,
                        perform_everything_on_device=a.device=="cuda",device=device,verbose=False,
                        verbose_preprocessing=False,allow_tqdm=True)
    pred.manual_initialization(net,pm,cm,None,ds,trainer,None)
    cases=patient_cases(a.input,require_seg=True)
    if set(cases)!=set(EVAL_IDS) or set(cases)!=set(record["protocol"]["external_evaluation_cases"]):
        raise RuntimeError("Expected all 35 external cases, disjoint from training")
    if set(cases)&set(record["protocol"]["training_cases"]):
        raise RuntimeError("External cohort overlaps training")
    if a.limit: cases=cases[:a.limit]
    tag=f"{a.mode}_fold{a.fold}"+("_quick" if a.quick else "")
    out=a.output or ROOT/"outputs"/"ablation"/tag
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite prediction directory {out}")
    out.mkdir(parents=True,exist_ok=True)
    report={"trainer":trainer,"fold":a.fold,"source":"own_training","checkpoint_sha256":sha256_file(path),
            "initial_weights_sha256":init["initial_weights_sha256"],"protocol":record["protocol"],
            "augmentation":record["augmentation"],"status":"running","cases":[]}
    rp=out/"run_report.json"
    write_json(rp,report)
    reader=pm.image_reader_writer_class()
    for i,case in enumerate(cases,1):
        print(f"[{i}/{len(cases)}] {case}",flush=True)
        t=time.perf_counter()
        inp=[str(case_file(a.input,case,m)) for m in MODALITIES]
        images,props=reader.read_images(inp)
        pred.predict_single_npy_array(images,props,None,str(out/case),False)
        m=nib.load(str(out/f"{case}.nii.gz"))
        ref=nib.load(inp[0])
        if m.shape!=ref.shape or not np.allclose(m.affine,ref.affine,atol=1e-3):
            raise RuntimeError(f"Incorrect geometry {case}")
        if not set(np.unique(np.asanyarray(m.dataobj))).issubset({0,1,2,3}):
            raise RuntimeError(f"Incorrect labels {case}")
        report["cases"].append({"case":case,"seconds":time.perf_counter()-t})
        write_json(rp,report)
    report["status"]="complete";write_json(rp,report)
    print("Saved:",out)


if __name__=="__main__":
    main()
