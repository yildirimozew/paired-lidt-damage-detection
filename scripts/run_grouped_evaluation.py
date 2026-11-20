#!/usr/bin/env python3
"""Train fixed outer models plus two independent inner calibration models per fold."""
import argparse
from pathlib import Path

import torch

from lidt_detection.datasets import load_manifest
from lidt_detection.evaluation import grouped_evaluation


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=Path("data/development.csv"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[20260722,20260723,20260724])
    parser.add_argument("--epochs",type=int,default=22)
    parser.add_argument("--model",choices=["convnext_base","variance","p99","logistic"],default="convnext_base")
    parser.add_argument("--scratch",action="store_true")
    args=parser.parse_args()
    rows=load_manifest(args.manifest,verify=True)
    if rows.session_id.str.startswith("external_").any():
        raise ValueError("Do not train or tune on the independent evaluation set")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in args.seeds:
        grouped_evaluation(rows,args.output,seed=seed,epochs=args.epochs,
                           model_name=args.model,pretrained=not args.scratch,device=device)


if __name__=="__main__": main()
