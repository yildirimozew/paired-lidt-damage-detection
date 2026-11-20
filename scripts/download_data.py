#!/usr/bin/env python3
"""Download public dataset archives, verify hashes, and extract safely."""
import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

from lidt_detection.datasets import load_manifest

ROOT = Path(__file__).resolve().parents[1]


def download_archive(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "lidt-damage-detection"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",action="store_true",help="Also retrieve archived predictions")
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    metadata=json.loads((ROOT/"data/assets.json").read_text())
    for name,asset in metadata["assets"].items():
        if name=="predictions" and not args.predictions:
            continue
        if not args.verify_only:
            downloads=ROOT/"data/downloads"
            downloads.mkdir(parents=True,exist_ok=True)
            archive=downloads/asset["filename"]
            if not archive.exists():
                download_archive(asset["url"], archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest()!=asset["sha256"]:
                raise ValueError(f"Archive checksum mismatch: {archive}")
            with zipfile.ZipFile(archive) as zipped:
                destination=ROOT if name!="predictions" else ROOT/"data"
                for member in zipped.infolist():
                    target=(destination/member.filename).resolve()
                    if not target.is_relative_to(destination.resolve()):
                        raise ValueError("Unsafe archive member")
                zipped.extractall(destination)
        if name!="predictions":
            rows=load_manifest(ROOT/f"data/{name}.csv",verify=True)
            if len(rows)!=asset["pairs"]:
                raise ValueError("Dataset count mismatch")
            print(f"{name}: verified {len(rows)} pairs")


if __name__=="__main__":main()
