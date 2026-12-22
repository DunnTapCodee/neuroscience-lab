"""SSA evaluator wrapper; preserves the exact evaluator used in Kaggle V2/V3."""
import argparse
import os
import tempfile
from pathlib import Path
from scripts._common import ROOT, patient_cases, case_file

METRICS=["LesionWise_Score_Dice","LesionWise_Score_NSD @ 1.0","LesionWise_Score_NSD @ 0.5",
         "LesionWise_Score_HD95","Legacy_Dice","Legacy_HD95"]

def configure():
    import numpy as np
    from types import SimpleNamespace
    if not hasattr(np,"Inf"): np.Inf=np.inf
    if not hasattr(np,"NaN"): np.NaN=np.nan
    from evaluation import metrics_SSA as ssa
    import surface_distance
    def distances(gt,pred,spacing):
        return surface_distance.compute_surface_distances(np.asarray(gt,dtype=np.bool_),
                                                          np.asarray(pred,dtype=np.bool_),spacing)
    ssa.surface_distance=SimpleNamespace(compute_surface_distances=distances,
                                         compute_robust_hausdorff=surface_distance.compute_robust_hausdorff)
    return ssa

def evaluate(pred,gt):
    import numpy as np
    import nibabel as nib
    pred,gt=Path(pred).resolve(),Path(gt).resolve()
    a,b=nib.load(str(pred)),nib.load(str(gt))
    if len(a.shape)!=3 or a.shape!=b.shape or not np.allclose(a.affine,b.affine,atol=1e-3):
        raise RuntimeError(f"Geometry mismatch: {pred}")
    for image in (a,b):
        if not set(np.unique(np.asanyarray(image.dataobj))).issubset({0,1,2,3}):
            raise RuntimeError("Invalid labels; this evaluator expects BraTS-SSA integer labels 0,1,2,3.")
    ssa=configure()
    old=Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            data,_=ssa.get_LesionWiseResults(str(pred),str(gt),"BraTS-SSA")
        finally:
            os.chdir(old)
    if set(data.Labels)!={"WT","TC","ET"} or len(data)!=3:
        raise RuntimeError("Unexpected metric rows")
    return data

def smoke_test():
    import numpy as np
    import nibabel as nib
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        gt=np.zeros((28,28,28),np.uint8)
        gt[3:17,3:17,3:17]=2;gt[5:15,5:15,5:15]=1;gt[8:13,8:13,8:13]=3
        a,b=root/"gt.nii.gz",root/"pred.nii.gz"
        nib.save(nib.Nifti1Image(gt,np.eye(4)),str(a))
        nib.save(nib.Nifti1Image(gt.copy(),np.eye(4)),str(b))
        same=evaluate(b,a)
        assert np.allclose(same["LesionWise_Score_Dice"],1)
        assert np.allclose(same["LesionWise_Score_NSD @ 1.0"],1,atol=1e-6)
        assert np.allclose(same["LesionWise_Score_HD95"],0)
        shifted=np.roll(gt,2,axis=0)
        nib.save(nib.Nifti1Image(shifted,np.eye(4)),str(b))
        diff=evaluate(b,a)
        assert (diff["LesionWise_Score_Dice"]<1).all()
        assert (diff["LesionWise_Score_HD95"]>0).all()
        missed=gt.copy();missed[missed==3]=1
        nib.save(nib.Nifti1Image(missed,np.eye(4)),str(b))
        assert np.isclose(evaluate(b,a).set_index("Labels").loc["ET","LesionWise_Score_Dice"],0)
    print("Evaluator synthetic smoke test OK (not an experimental result).")

def summarize(df):
    import pandas as pd
    import numpy as np
    rows=[]
    metrics=[m for m in METRICS if m in df]
    for conf,g in df.groupby("configuration"):
        for region in ("WT","TC","ET","AVG"):
            sub=g[g.Labels==region].set_index("case") if region!="AVG" else g.groupby("case")[metrics].mean()
            for m in metrics:
                v=pd.to_numeric(sub[m],errors="coerce").replace([np.inf,-np.inf],np.nan)
                v=v.dropna()
                rows.append({"configuration":conf,"region":region,"metric":m,"n_cases":len(v),
                             "mean":v.mean(),"sd":v.std(ddof=1),"median":v.median(),"min":v.min(),"max":v.max()})
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions",type=Path,default=ROOT/"outputs"/"fold0")
    p.add_argument("--data",type=Path,default=ROOT/"data"/"evaluation")
    p.add_argument("--output",type=Path,default=ROOT/"outputs"/"metrics_fold0")
    p.add_argument("--name",default="fold0")
    p.add_argument("--limit",type=int,default=1,help="0 = all cases")
    p.add_argument("--smoke-test",action="store_true")
    a=p.parse_args()
    if a.limit<0:p.error("--limit cannot be negative")
    if a.smoke_test: smoke_test();return
    import pandas as pd
    cases=patient_cases(a.data,require_seg=True)
    if a.limit: cases=cases[:a.limit]
    a.output.mkdir(parents=True,exist_ok=True)
    frames=[]
    for case in cases:
        pred=a.predictions/f"{case}.nii.gz"
        result=evaluate(pred,case_file(a.data,case,"seg"))
        result.insert(0,"case",case);result.insert(0,"configuration",a.name)
        frames.append(result)
        print(case,flush=True)
    df=pd.concat(frames,ignore_index=True)
    df.to_csv(a.output/"metrics_per_case.csv",index=False)
    summarize(df).to_csv(a.output/"metrics_summary.csv",index=False)
    print("Evaluated:",len(cases),"cases; saved:",a.output)
    print("Evaluator: BraTS-2024 SSA implementation, not verified equivalent to the official 2025 platform.")

if __name__=="__main__":
    main()
