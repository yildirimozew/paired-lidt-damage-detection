#!/usr/bin/env python3
"""Evaluate fixed model settings without fitting anything to independent labels."""
import argparse
from pathlib import Path

import pandas as pd

from lidt_detection.datasets import load_manifest
from lidt_detection.inference import DamagePredictor
from lidt_detection.evaluation import metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=Path("data/independent_evaluation.csv"))
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    rows=load_manifest(args.manifest,verify=True)
    if not rows.source_domain.eq("app_raw_224").all():
        raise ValueError("This independent evaluation expects annotation-free camera inputs")
    predictor=DamagePredictor(args.checkpoint,args.config)
    results=[]
    for row in rows.itertuples(index=False):
        prediction=predictor.predict_pair(row.before_path,row.after_path)
        results.append(dict(sample_id=row.sample_id,session_id=row.session_id,
            morphology=row.morphology,binary_label=row.binary_label,
            probability=prediction.damage_probability,prediction=int(prediction.decision=="damage"),
            temperature=prediction.temperature,threshold=prediction.threshold))
    output=pd.DataFrame(results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    output.to_csv(args.output,index=False)
    print(metrics(output))


if __name__=="__main__":main()
