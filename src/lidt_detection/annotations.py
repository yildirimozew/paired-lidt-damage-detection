"""Estimate annotation rectangles from training images only."""
from collections import defaultdict

import numpy as np
import pandas as pd

from .preprocessing import load_mono8


def estimate_annotation_profile(rows: pd.DataFrame) -> dict[str, list[list[float]]]:
    """Return [x0, y0, x1, y1] fractions per source domain, not per label."""
    profiles = {}
    for domain, subset in rows.groupby("source_domain", sort=True):
        if str(domain) == "app_raw_224":
            profiles[str(domain)] = []
            continue
        images = defaultdict(list)
        for row in subset.itertuples(index=False):
            for path in (row.before_path, row.after_path):
                image = load_mono8(path)
                images[(str(row.session_id), image.shape)].append(image)
        regions = defaultdict(list)
        for (_session, (height, width)), frames in images.items():
            template = np.median(np.stack(frames), axis=0)
            for y_start, y_end in ((0, round(height * .32)), (round(height * .55), height)):
                coordinates = np.argwhere(template[y_start:y_end, :round(width * .95)] >= 160)
                if len(coordinates) < 8:
                    continue
                (lo_y, lo_x), (hi_y, hi_x) = coordinates.min(axis=0), coordinates.max(axis=0)
                y0, y1 = max(0, y_start + int(lo_y)-3), min(height, y_start + int(hi_y)+4)
                x0, x1 = max(0, int(lo_x)-3), min(width, int(hi_x)+4)
                region = "top" if (y0+y1)/(2*height) < .5 else "bottom"
                regions[region].append((x0/width, y0/height, x1/width, y1/height))
        boxes = [np.median(regions[r], axis=0).tolist() for r in ("top", "bottom") if regions[r]]
        if not boxes:
            raise ValueError(f"No annotation rectangles detected for annotated domain {domain}")
        profiles[str(domain)] = boxes
    return profiles
