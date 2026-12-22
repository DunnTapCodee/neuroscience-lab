"""Run the unmodified SPARK offline augmentation in a separate experiment directory."""
import argparse
import os
from pathlib import Path
from scripts._common import ROOT, EVAL_IDS, patient_cases

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True,help="ONLY the training subjects for ONE fold")
    p.add_argument("--output",type=Path,required=True,help="New empty trial directory")
    p.add_argument("--copies",type=int,default=5)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    source=a.input.resolve(); dest=a.output.resolve()
    cases=patient_cases(source,require_seg=True)
    if set(cases)&set(EVAL_IDS):
        raise RuntimeError("Do not augment the evaluation cohort.")
    if a.copies<1: p.error("--copies must be positive")
    # Output must be separated from source; original author script generates new IDs.
    if dest.exists() or dest==source or source in dest.parents:
        raise RuntimeError("Choose a NEW output directory outside the input dataset.")
    dest.mkdir(parents=True)
    import random
    import numpy as np
    import torch
    from augmentation.brats_transform_augmentations import augment_brats_data
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    old=Path.cwd()
    try:
        os.chdir(dest)
        augment_brats_data(source,a.copies)
    finally:
        os.chdir(old)
    (dest/"README.txt").write_text("Augmented subjects came from the selected fold training subjects only.\n"
                                   "Do not split the augmented copies as independent patients.\n"
                                   "The source algorithm uses generated IDs; do not mix across folds.\n",encoding="utf-8")
    print("Generated:",dest)

if __name__=="__main__":
    main()
