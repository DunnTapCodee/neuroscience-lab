"""Fuse the five official MedNeXt folds using nnU-Net logit averaging."""
import sys
from scripts.inference import main
if __name__ == "__main__":
    if "--folds" in sys.argv[1:]:
        raise SystemExit("ensemble.py always uses folds 0 1 2 3 4")
    main(["--folds","0","1","2","3","4",*sys.argv[1:]])
