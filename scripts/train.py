"""Optional training entrypoint. This is a new wrapper, not a validated reproduction."""
import argparse
import os
import shutil
import sys
from pathlib import Path
from scripts._common import ROOT, configure_framework, sha256_file

def register():
    """Install only our two trainer modules into the dedicated nnU-Net v2.6.0 venv."""
    import nnunetv2
    target=Path(nnunetv2.__file__).resolve().parent/"training"/"nnUNetTrainer"
    base=target/"nnUNetTrainer.py"
    ref=ROOT/"trainers"/"reference"/"nnUNetTrainer.py"
    if sha256_file(base)!=sha256_file(ref):
        raise RuntimeError("Installed base trainer differs from the verified SPARK/v2.6.0 version.")
    for name in ("nnUNetTrainer_MedNext.py","nnUNetTrainer_MedNext_Study.py"):
        src=ROOT/"trainers"/name
        dest=target/name
        if dest.exists() and sha256_file(dest)!=sha256_file(src):
            raise FileExistsError(f"Conflicting existing trainer: {dest}; create a fresh venv")
        if not dest.exists():
            shutil.copy2(src,dest)
        print("Registered:",dest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-id",type=int,default=2025)
    p.add_argument("--fold",type=int,choices=range(5),default=0)
    p.add_argument("--epochs",type=int,choices=(50,500,1000),default=50)
    p.add_argument("--mode",choices=("study","paper","original"),default="study",
                   help="study=stock SGD/PolyLR; paper=SGD/cosine 1e-4; original=unmodified SPARK trainer")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--register-only",action="store_true")
    p.add_argument("--continue-training",action="store_true")
    a=p.parse_args()
    configure_framework()
    register()
    if a.register_only:return
    if a.mode=="original" and a.continue_training:
        p.error("Original SPARK checkpoint saver discards deep-supervision heads; safe resume not guaranteed.")
    import torch
    if a.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU required by default. This project does not recommend training on laptop CPU.")
    print("This is a NEW experiment on your own training dataset, not the historical pretrained run.")
    trainer={"study":"nnUNetTrainer_MedNext_Study","paper":"nnUNetTrainer_MedNext_Paper",
             "original":"nnUNetTrainer_MedNext_"}[a.mode]+str(a.epochs)
    from nnunetv2.run.run_training import run_training_entry
    sys.argv=["nnUNetv2_train",str(a.dataset_id),"3d_fullres",str(a.fold),
              "-tr",trainer,"-device",a.device]
    if a.continue_training:sys.argv.append("--c")
    run_training_entry()

if __name__=="__main__":
    main()
