#!/usr/bin/env python3
"""Create five reproducible acquisition-session folds from a manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from lidt_detection.training import make_folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260722)
    args = parser.parse_args()
    rows = pd.read_csv(args.manifest)
    required = {"sample_id", "session_id", "label"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    rows["binary_label"] = rows.label.map({"no_damage": 0, "damage": 1})
    if rows.binary_label.isna().any():
        raise ValueError("Labels must be 'damage' or 'no_damage'")
    if "outer_fold" in rows:
        if set(rows.outer_fold) != set(range(5)) or rows.groupby("session_id").outer_fold.nunique().max()!=1:
            raise ValueError("Invalid predefined outer folds")
        rows["fold"] = rows.outer_fold
    else:
        rows["fold"] = make_folds(rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows[["sample_id", "session_id", "binary_label", "fold"]].to_csv(args.output, index=False)


if __name__ == "__main__":
    main()

