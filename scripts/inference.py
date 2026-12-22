"""Official pretrained MedNeXt-M/k3 inference; one fold or fold ensemble."""
import argparse
import json
import time
from pathlib import Path
from scripts._common import ROOT, CONFIG, MODALITIES, MANIFEST, patient_cases, case_file, require_weights, configure_framework, sha256_file

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=ROOT/"data"/"evaluation")
    p.add_argument("--output",type=Path)
    p.add_argument("--folds",type=int,choices=range(5),nargs="+",default=[0])
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--limit",type=int,default=1,help="0 to run all complete cases")
    p.add_argument("--mirror",action="store_true",help="Enable test-time mirroring (V2/V3 used no mirroring)")
    p.add_argument("--smoke-test",action="store_true",help="Strict weight load + synthetic forward, no MRI")
    args=p.parse_args(argv)
    if args.limit<0 or args.threads<1: p.error("Invalid limit/threads")
    folds=list(dict.fromkeys(args.folds))
    paths=[require_weights(f) for f in folds]
    for file,sha in MANIFEST["configs"].items():
        if sha256_file(CONFIG/file)!=sha:
            raise RuntimeError(f"Changed official configuration: {file}")
    configure_framework()
    import torch
    import numpy as np
    import nibabel as nib
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunet_mednext import create_mednext_v1
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark=False
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU; use --device cpu or install a matching CUDA PyTorch build.")
    device=torch.device("cuda:0" if args.device=="cuda" else "cpu")
    params=[]; metadata=[]
    # Only deserialise files that matched the known official SHA-256 above.
    for f,path in zip(folds,paths):
        ckpt=torch.load(str(path),map_location="cpu",weights_only=False)
        if ckpt["trainer_name"]!="nnUNetTrainer_MedNext_M_3" or ckpt["init_args"]["configuration"]!="3d_fullres":
            raise RuntimeError(f"Unexpected trainer/config for fold {f}")
        params.append(ckpt["network_weights"])
        metadata.append({"fold":f,"sha256":MANIFEST["folds"][str(f)]["sha256"],
                         "epoch_in_checkpoint":ckpt.get("current_epoch"),
                         "mirror_axes":ckpt.get("inference_allowed_mirroring_axes")})
        del ckpt
    network=create_mednext_v1(4,4,"M",kernel_size=3,deep_supervision=False)
    network.outside_block_checkpointing=False
    for state in params:
        network.load_state_dict(state,strict=True)
    network.eval()
    print("Strict checkpoint load OK; MedNeXt-M parameters:",sum(x.numel() for x in network.parameters()))
    if args.smoke_test:
        network.load_state_dict(params[0],strict=True)
        network.to(device)
        with torch.inference_mode():
            y=network(torch.zeros((1,4,32,32,32),device=device))
        assert tuple(y.shape)==(1,4,32,32,32)
        print("Synthetic forward OK:",tuple(y.shape),"(not a clinical/accuracy test)")
        return
    ds=json.loads((CONFIG/"dataset.json").read_text())
    pm=PlansManager(json.loads((CONFIG/"plans.json").read_text()))
    config=pm.get_configuration("3d_fullres")
    assert list(config.patch_size)==[128,160,112]
    assert [ds["channel_names"][str(i)] for i in range(4)]==list(MODALITIES)
    axes=metadata[0]["mirror_axes"]
    if any(x["mirror_axes"]!=axes for x in metadata):
        raise RuntimeError("Folds disagree about mirroring axes")
    predictor=nnUNetPredictor(tile_step_size=.5,use_gaussian=True,use_mirroring=args.mirror,
                            perform_everything_on_device=args.device=="cuda",
                            device=device,verbose=False,verbose_preprocessing=False,allow_tqdm=True)
    predictor.manual_initialization(network,pm,config,params,ds,"nnUNetTrainer_MedNext_M_3",axes)
    target=args.output or ROOT/"outputs"/("fold"+str(folds[0]) if len(folds)==1 else "ensemble_"+"_".join(map(str,folds)))
    target.mkdir(parents=True,exist_ok=True)
    cases=patient_cases(args.input)
    if args.limit: cases=cases[:args.limit]
    reader=pm.image_reader_writer_class()
    report={"folds":folds,"device":str(device),"torch":torch.__version__,"mirroring":args.mirror,
            "patch_size":list(config.patch_size),"checkpoint_info":metadata,"cases":[],"status":"running"}
    def save():
        (target/"run_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    save()
    for i,case in enumerate(cases,1):
        print(f"[{i}/{len(cases)}] {case}",flush=True)
        start=time.perf_counter()
        inp=[str(case_file(args.input,case,m)) for m in MODALITIES]
        image,props=reader.read_images(inp)
        predictor.predict_single_npy_array(image,props,None,str(target/case),False)
        pred=target/f"{case}.nii.gz"
        a,b=nib.load(str(pred)),nib.load(inp[0])
        if a.shape!=b.shape or not np.allclose(a.affine,b.affine,atol=1e-3):
            raise RuntimeError(f"Output geometry differs from MRI: {case}")
        if not set(np.unique(np.asanyarray(a.dataobj))).issubset({0,1,2,3}):
            raise RuntimeError(f"Invalid output labels: {case}")
        report["cases"].append({"case":case,"seconds":time.perf_counter()-start})
        save()
    report["status"]="complete";save()
    print("Saved:",target)

if __name__ == "__main__":
    main()
