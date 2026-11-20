"""Read portable manifests; verify released bytes without using image metadata."""
import hashlib
from pathlib import Path

import pandas as pd


def load_manifest(path: str | Path, *, verify: bool = False) -> pd.DataFrame:
    path = Path(path).resolve()
    rows = pd.read_csv(path)
    required = {"sample_id", "session_id", "source_domain", "label", "before_path", "after_path"}
    if not required.issubset(rows):
        raise ValueError(f"Missing manifest columns: {sorted(required-set(rows))}")
    rows["binary_label"] = rows.label.map({"no_damage": 0, "damage": 1})
    if rows.binary_label.isna().any() or not rows.sample_id.is_unique:
        raise ValueError("Labels must be damage/no_damage and sample IDs unique")
    for role in ("before", "after"):
        rows[role+"_path"] = rows[role+"_path"].map(
            lambda value: str((path.parent / value).resolve())
        )
        for row in rows.itertuples(index=False):
            image = Path(getattr(row, role+"_path"))
            if not image.is_file():
                raise FileNotFoundError(f"Download/extract dataset assets first: {image}")
            if verify:
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                if digest != getattr(row, role+"_sha256"):
                    raise ValueError(f"Image checksum mismatch: {image}")
    return rows
