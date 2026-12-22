"""Reuse a local checkpoint ZIP/folder or fetch only the official model layer."""
import argparse
import shutil
import tarfile
import zipfile
from pathlib import Path
from scripts._common import MANIFEST, require_weights, verified, weights_path

def save_checked(stream, fold):
    dest = weights_path(fold)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".pth.partial")
    try:
        with temp.open("wb") as f:
            shutil.copyfileobj(stream, f)
        if not verified(temp, fold):
            raise RuntimeError(f"SHA-256/size mismatch: fold {fold}; refusing invalid weights")
        temp.replace(dest)
        print(f"Verified fold {fold}: {dest}", flush=True)
    finally:
        temp.unlink(missing_ok=True)

def from_local(source, folds):
    source = Path(source)
    if source.is_dir():
        for fold in folds:
            file = Path(f"fold_{fold}/checkpoint_best.pth")
            candidates = [source/file, source/"mednext-1000e"/file, source/"checkpoints"/file]
            matches = [p for p in candidates if p.is_file()]
            if not matches:
                raise FileNotFoundError(f"No {file} under {source}")
            with matches[0].open("rb") as stream:
                save_checked(stream, fold)
    elif zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as z:
            for fold in folds:
                file = f"fold_{fold}/checkpoint_best.pth"
                matches = [x for x in z.namelist() if x == file or x.endswith("/"+file)]
                if len(matches) != 1:
                    raise RuntimeError(f"Expected exactly one {file} in {source}; found {len(matches)}")
                with z.open(matches[0]) as stream:
                    save_checked(stream, fold)
    else:
        raise RuntimeError(f"Expected the official model ZIP or folder: {source}")

def from_registry(folds):
    import requests
    repo = MANIFEST["source_repo"]
    token = requests.get("https://auth.docker.io/token",
                         params={"service":"registry.docker.io","scope":f"repository:{repo}:pull"},timeout=60)
    token.raise_for_status()
    headers = {"Authorization": "Bearer " + token.json()["token"]}
    pending = {MANIFEST["layer_prefix"]+f"fold_{f}/checkpoint_best.pth":f for f in folds}
    print("Fetching the pinned public Docker layer (no Docker installation needed).", flush=True)
    with requests.get(f"https://registry-1.docker.io/v2/{repo}/blobs/{MANIFEST['layer']}",
                      headers=headers,stream=True,timeout=(30,180)) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw,mode="r|*") as archive:
            for member in archive:
                name = member.name.removeprefix("./")
                if not member.isfile() or name not in pending:
                    continue
                fold = pending[name]
                with archive.extractfile(member) as stream:
                    save_checked(stream, fold)
                del pending[name]
                if not pending:
                    break
    if pending:
        raise RuntimeError(f"Layer incomplete; missing {list(pending)}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folds",type=int,nargs="+",choices=range(5),default=[0])
    p.add_argument("--source",type=Path,help="Existing official ZIP or directory; avoids network")
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    folds=list(dict.fromkeys(args.folds))
    if args.verify_only:
        for fold in folds:
            print(require_weights(fold))
        return
    needed=[f for f in folds if not verified(weights_path(f),f)]
    if needed:
        if args.source: from_local(args.source,needed)
        else: from_registry(needed)
    for fold in folds:
        print("Ready:",require_weights(fold))

if __name__ == "__main__":
    main()
