"""
coords_to_h3.py — attach H3 cell IDs to the consistency-prediction sites.

WHAT THIS DOES
--------------
data/consistency_predictions.csv holds predictions made by hand, before
looking at any computed score: for a named place, a lat/lon, a predicted
confidence ("high"/"low") and the reasoning behind it. This script's only
job is to work out which hexagon each point falls into and add that as an
h3_index column, so the predictions can later be joined against
hexagon_scores.csv for comparison.

WHY IT DOES NOTHING ELSE
-------------------------
The predictions are only a meaningful check if they were made blind. This
script must never read hexagon_scores.csv, query grid_cells, or otherwise
look up a confidence score, quadrant or record count for these cells --
doing so here, even just to print it, would contaminate a file that is
supposed to record a judgement made before that information existed.
Comparing predictions against actual outcomes is a deliberately separate,
later step.

RUN IT WITH:
    python scripts/coords_to_h3.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))
import config

CSV_PATH = config.DATA_DIR / "consistency_predictions.csv"


def main():
    if not CSV_PATH.exists():
        sys.exit(f"\n{CSV_PATH} not found.\n")

    df = pd.read_csv(CSV_PATH)

    outside = ~(
        df["lat"].between(config.MIN_LAT, config.MAX_LAT)
        & df["lon"].between(config.MIN_LON, config.MAX_LON)
    )
    if outside.any():
        label_col = "location" if "location" in df.columns else df.columns[0]
        print(f"WARNING: {outside.sum()} point(s) fall outside the study-area "
              f"bounding box (lat {config.MIN_LAT}-{config.MAX_LAT}, "
              f"lon {config.MIN_LON}-{config.MAX_LON}):")
        for _, row in df.loc[outside].iterrows():
            print(f"  {row[label_col]}: ({row['lat']}, {row['lon']})")

    df["h3_index"] = [
        config.latlng_to_cell(lat, lon)
        for lat, lon in zip(df["lat"], df["lon"])
    ]

    df.to_csv(CSV_PATH, index=False)
    print(f"\n{len(df)} points assigned an h3_index. Saved to {CSV_PATH.name}.")


if __name__ == "__main__":
    main()
