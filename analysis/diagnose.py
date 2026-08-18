"""
diagnose.py — investigate two suspicious properties of the current scores.

This is not part of the pipeline. It is a one-off investigation script, run
because the first full analysis produced two results that looked more like
measurement problems than findings:

  1. Median confidence came out at 0.092. Half the study area scoring below
     0.09 out of 1 suggests the score is compressed against the floor rather
     than spread across its range.

  2. Removing the observer indicator changed the flagged set by exactly
     nothing (Jaccard 1.000). An indicator that makes literally no difference
     is more likely to have been flattened by the normalisation than to be
     genuinely uninformative.

Both questions matter for the dissertation, because "observer count doesn't
help" and "my normalisation destroyed observer count" are different claims and
only one of them is true.

RUN IT WITH:
    python analysis/diagnose.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))
import config


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def minmax(s):
    lo, hi = s.min(), s.max()
    return pd.Series(0.5, index=s.index) if hi == lo else (s - lo) / (hi - lo)


def rank_normalise(s):
    """
    Percentile rank instead of min-max.

    Min-max asks "how far is this value between the smallest and largest?",
    so a single extreme hexagon squashes everything else toward zero. Rank
    normalisation asks "what fraction of hexagons does this one exceed?",
    which spreads values evenly across 0-1 regardless of outliers.

    The trade-off is honest and worth stating: ranks discard the magnitude of
    differences. A cell with 800 observers and one with 90 become adjacent
    ranks even though the gap is enormous. Which is preferable depends on
    whether you think the confidence score should express "how much effort"
    or "how much effort relative to everywhere else". For a comparative map,
    the latter is arguably the right question.
    """
    return s.rank(pct=True)


def main():
    df = pd.read_csv(config.DATA_DIR / "hexagon_scores.csv")
    print(f"Loaded {len(df):,} hexagons")

    # ------------------------------------------------------------------
    section("1. RAW INDICATOR DISTRIBUTIONS")
    # ------------------------------------------------------------------
    raw_cols = ["observation_count", "species_count", "observer_count",
                "month_count", "road_proximity_ratio", "rarefaction_slope"]
    raw_cols = [c for c in raw_cols if c in df.columns]
    print(df[raw_cols].describe(percentiles=[.25, .5, .75, .9, .99]).round(3).to_string())

    print("\nSkew (0 = symmetric; above ~2 means a long tail dominates):")
    for c in raw_cols:
        print(f"  {c:<24}{df[c].skew():>8.2f}")

    # ------------------------------------------------------------------
    section("2. IS MIN-MAX NORMALISATION COMPRESSING THE INDICATORS?")
    # ------------------------------------------------------------------
    print("If the median of a normalised indicator sits far below 0.5, most")
    print("hexagons are crushed against the floor by a few extreme values.\n")

    print(f"{'indicator':<20}{'max raw':>10}{'median raw':>12}"
          f"{'median minmax':>15}{'median rank':>13}")
    print("-" * 70)
    for name, col in [("observers", "observer_count"),
                      ("temporal", "month_count")]:
        mm = minmax(df[col])
        rk = rank_normalise(df[col])
        print(f"{name:<20}{df[col].max():>10.0f}{df[col].median():>12.0f}"
              f"{mm.median():>15.3f}{rk.median():>13.3f}")

    # ------------------------------------------------------------------
    section("3. WOULD RANK NORMALISATION CHANGE THE CONCLUSIONS?")
    # ------------------------------------------------------------------
    alt = df.copy()
    alt["score_1_observers"] = rank_normalise(df["observer_count"])
    alt["score_2_temporal"] = rank_normalise(df["month_count"])
    alt["score_3_roads"] = 1.0 - df["road_proximity_ratio"]
    alt["score_4_rarefaction"] = 1.0 - df["rarefaction_slope"]
    alt["confidence_score"] = alt[["score_1_observers", "score_2_temporal",
                                   "score_3_roads", "score_4_rarefaction"]].mean(axis=1)

    print(f"{'':<22}{'min-max':>12}{'rank-based':>14}")
    print("-" * 50)
    print(f"{'median confidence':<22}{df['confidence_score'].median():>12.3f}"
          f"{alt['confidence_score'].median():>14.3f}")
    print(f"{'IQR of confidence':<22}"
          f"{df['confidence_score'].quantile(.75) - df['confidence_score'].quantile(.25):>12.3f}"
          f"{alt['confidence_score'].quantile(.75) - alt['confidence_score'].quantile(.25):>14.3f}")

    def q2(frame):
        mr = frame["species_count"].median()
        mc = frame["confidence_score"].median()
        return set(frame.loc[(frame["species_count"] > mr) &
                             (frame["confidence_score"] <= mc), "h3_index"])

    a, b = q2(df), q2(alt)
    j = len(a & b) / len(a | b) if (a | b) else 1.0
    print(f"\nQ2 under min-max:      {len(a):,} hexagons")
    print(f"Q2 under rank-based:   {len(b):,} hexagons")
    print(f"Jaccard between them:  {j:.3f}")

    # re-run the ablation under rank normalisation
    print("\nAblation under rank normalisation:")
    cols = {"observers": "score_1_observers", "temporal": "score_2_temporal",
            "roads": "score_3_roads", "rarefaction": "score_4_rarefaction"}
    base = q2(alt)
    for drop in cols:
        keep = [c for k, c in cols.items() if k != drop]
        tmp = alt.copy()
        tmp["confidence_score"] = tmp[keep].mean(axis=1)
        s = q2(tmp)
        jj = len(base & s) / len(base | s) if (base | s) else 1.0
        print(f"  remove {drop:<14}Jaccard {jj:.3f}")

    # ------------------------------------------------------------------
    section("4. IS THE 50 METRE ROAD BUFFER TOO GENEROUS?")
    # ------------------------------------------------------------------
    r = df["road_proximity_ratio"]
    print(f"Mean ratio:                    {r.mean():.3f}")
    print(f"Hexagons at exactly 1.000:     {(r >= 0.999).sum():,} "
          f"({(r >= 0.999).mean():.1%})")
    print(f"Hexagons above 0.95:           {(r > 0.95).sum():,} "
          f"({(r > 0.95).mean():.1%})")
    print(f"Standard deviation:            {r.std():.3f}")
    print("\nAn indicator where most cells sit at the maximum cannot separate")
    print("them. In a dense city almost everything is within 50m of something")
    print("tagged as a highway — including every pavement. A tighter buffer")
    print("would need testing to see whether discrimination improves.")
    print(f"\nCurrent setting: ROAD_BUFFER_METRES = {config.ROAD_BUFFER_METRES}")
    print("To test alternatives, change it in etl/config.py and re-run step 3.")

    # ------------------------------------------------------------------
    section("5. HOW FAR DOES CONFIDENCE JUST TRACK RICHNESS?")
    # ------------------------------------------------------------------
    from scipy.stats import spearmanr
    rho_all, _ = spearmanr(df["species_count"], df["confidence_score"])
    rho_obs, _ = spearmanr(df["observation_count"], df["confidence_score"])
    rho_rich_obs, _ = spearmanr(df["species_count"], df["observation_count"])
    print(f"richness vs confidence:        rho = {rho_all:.3f}")
    print(f"record count vs confidence:    rho = {rho_obs:.3f}")
    print(f"richness vs record count:      rho = {rho_rich_obs:.3f}")
    print("\nThe last figure explains why the record-count baseline flags so few")
    print("cells. If richness and record count are nearly collinear, then almost")
    print("no hexagon can have high richness AND low record count — so that")
    print("baseline is structurally incapable of finding artifacts. That is a")
    print("result in favour of the composite, not a bug, and it should be")
    print("reported as such.")


if __name__ == "__main__":
    main()
