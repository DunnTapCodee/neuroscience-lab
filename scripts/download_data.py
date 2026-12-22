"""Extract the same candidate 35-case evaluation cohort as Kaggle V2/V3."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path
from scripts._common import ROOT, CONFIG, MODALITIES, case_file

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit",type=int,default=1,help="1 by default; 35 for the full cohort")
    p.add_argument("--archive",type=Path,help="Local original TCIA mirror ZIP")
    p.add_argument("--out",type=Path,default=ROOT/"data"/"evaluation")
    args=p.parse_args()
    info=json.loads((CONFIG/"evaluation_cases.json").read_text())
    if not 1<=args.limit<=len(info["cases"]):
        p.error("--limit must be between 1 and 35")
    cases=info["cases"][:args.limit]
    needed=[(c,m) for c in cases for m in MODALITIES+("seg",)]
    if all(case_file(args.out,c,m).is_file() for c,m in needed):
        print("Requested cases already present.");return
    archive=args.archive
    if archive is None:
        from huggingface_hub import hf_hub_download
        print("Downloading the full mirror archive (~1.68 GB), then extracting only the selected cases.",flush=True)
        archive=Path(hf_hub_download(repo_id=info["source_repo"],filename=info["zip_name"],
                                     repo_type="dataset",cache_dir=str(ROOT/"data"/"hf_cache")))
    if archive.stat().st_size!=info["zip_bytes"]:
        raise RuntimeError("Unexpected archive size: use the mirror used in V2/V3.")
    with zipfile.ZipFile(archive) as z:
        for c,m in needed:
            entry=f"PKG - BraTS-Africa/BraTS-Africa/95_Glioma/{c}/{c}-{m}.nii.gz"
            dest=case_file(args.out,c,m)
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix(".partial")
            try:
                with z.open(entry) as fi,temp.open("wb") as fo: shutil.copyfileobj(fi,fo)
                temp.replace(dest)
            finally: temp.unlink(missing_ok=True)
    print(f"Ready: {len(cases)} cases in {args.out}")
    print(info["cohort_note"])

if __name__ == "__main__":
    main()
