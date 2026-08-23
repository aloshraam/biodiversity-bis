"""
step3_indicators.py — compute the four indicators and the confidence score.

For every hexagon: compute four raw indicators, normalise each to 0-1,
combine into one Sampling Confidence Score, and classify into Q1-Q4.

Run with: python etl/step3_indicators.py
"""

import numpy as np
import pandas as pd
from sqlalchemy import text

import config


def normalise(series, method=None):
    """
    Rescale a set of numbers onto 0-1 so the indicators can be combined.

    "minmax": (value - min) / (max - min). Sensitive to outliers — on this
        dataset observer_count (median 5, max 1983) collapses to ~0.003 at
        the median, making the indicator effectively inert.
    "rank": percentile rank. Spreads evenly regardless of outliers, at the
        cost of discarding magnitude (800 vs 90 observers become adjacent
        ranks). Default via config.NORMALISATION.
    """
    method = method or config.NORMALISATION

    if series.isna().all():
        return pd.Series(0.5, index=series.index)

    # Guard sits before the branch so both methods agree when every
    # populated hexagon holds the same value: 0.5 (neutral), not the
    # tie-averaged rank a plain .rank(pct=True) would otherwise return.
    lo, hi = series.min(), series.max()
    if pd.isna(lo) or hi == lo:
        return pd.Series(0.5, index=series.index)

    if method == "rank":
        return series.rank(pct=True)

    return (series - lo) / (hi - lo)


def compute_road_proximity(engine):
    """
    Fraction of each hexagon's observations within config.ROAD_BUFFER_METRES
    of a road. Uses ::geography casting so the distance is true metres
    rather than raw degrees (which vary with latitude).

    High ratio = observers stayed on paths = lower confidence, so this
    gets inverted later.
    """
    print("Computing road proximity (this is the slow one) ...")

    sql = text(f"""
        SELECT
            o.h3_index,
            COUNT(*) AS total_obs,
            COUNT(*) FILTER (
                WHERE EXISTS (
                    SELECT 1 FROM habitats h
                    WHERE h.feature_type = 'road'
                      AND ST_DWithin(
                            o.geom::geography,
                            h.geom::geography,
                            {config.ROAD_BUFFER_METRES}
                          )
                )
            ) AS near_road
        FROM observations o
        WHERE o.h3_index IS NOT NULL
        GROUP BY o.h3_index
    """)

    with engine.begin() as conn:
        df = pd.read_sql(sql, conn)

    df["road_proximity_ratio"] = df["near_road"] / df["total_obs"]
    print(f"  done for {len(df):,} hexagons "
          f"(mean ratio {df['road_proximity_ratio'].mean():.2f})")
    return df[["h3_index", "road_proximity_ratio"]]


def rarefaction_slope(species_sequence, tail_fraction=0.25):
    """
    Gradient of the cumulative-species curve over its final quarter:

        slope = (species at end - species at 75% point) / (observations in that stretch)

    Near 0 = curve flattened, sampling looks saturated. Near 1 = still
    finding new species when recording stopped. High slope = low
    confidence, inverted later.
    """
    n = len(species_sequence)
    if n < 5:
        return 1.0   # too few records to measure; treat as unsaturated

    seen = set()
    cumulative = []
    for sp in species_sequence:
        seen.add(sp)
        cumulative.append(len(seen))

    # cut is the 1-based start of the tail; (n - cut) observations follow
    # it. Using (n - cut + 1) here double-counts one observation and made
    # a fully unsaturated curve score 0.91 instead of 1.0.
    cut = max(1, int(n * (1 - tail_fraction)))
    delta_species = cumulative[-1] - cumulative[cut - 1]
    delta_obs = n - cut
    if delta_obs <= 0:
        return 1.0
    return min(1.0, delta_species / delta_obs)


def compute_rarefaction(engine):
    """Rarefaction curve and terminal slope for every hexagon."""
    print("Computing rarefaction slopes ...")

    sql = text("""
        SELECT h3_index, species_id, observed_on
        FROM observations
        WHERE h3_index IS NOT NULL
        ORDER BY h3_index, observed_on, id
    """)
    with engine.begin() as conn:
        obs = pd.read_sql(sql, conn)

    slopes = (
        obs.groupby("h3_index")["species_id"]
           .apply(lambda s: rarefaction_slope(list(s)))
           .rename("rarefaction_slope")
           .reset_index()
    )
    print(f"  done for {len(slopes):,} hexagons "
          f"(mean slope {slopes['rarefaction_slope'].mean():.2f})")
    return slopes


def compute_effort(engine):
    """Distinct observers and distinct year-months per hexagon."""
    print("Computing observer and temporal indicators ...")
    sql = text("""
        SELECT
            h3_index,
            COUNT(DISTINCT observer_id) AS observer_count,
            COUNT(DISTINCT to_char(observed_on, 'YYYY-MM')) AS month_count
        FROM observations
        WHERE h3_index IS NOT NULL
        GROUP BY h3_index
    """)
    with engine.begin() as conn:
        df = pd.read_sql(sql, conn)
    print(f"  done for {len(df):,} hexagons")
    return df


def build_scores(engine, weights=None):
    """Join the four indicators, normalise, and produce the composite score."""
    weights = weights or config.DEFAULT_WEIGHTS

    effort = compute_effort(engine)
    roads = compute_road_proximity(engine)
    rare = compute_rarefaction(engine)

    df = effort.merge(roads, on="h3_index", how="left") \
               .merge(rare, on="h3_index", how="left")

    df["road_proximity_ratio"] = df["road_proximity_ratio"].fillna(0.0)
    df["rarefaction_slope"] = df["rarefaction_slope"].fillna(1.0)

    df["score_1_observers"] = normalise(df["observer_count"])
    df["score_2_temporal"] = normalise(df["month_count"])

    # Inverted: raw quantity rises as reliability falls.
    df["score_3_roads"] = 1.0 - df["road_proximity_ratio"]
    df["score_4_rarefaction"] = 1.0 - df["rarefaction_slope"]

    df["confidence_score"] = (
        weights["observers"]   * df["score_1_observers"]
        + weights["temporal"]  * df["score_2_temporal"]
        + weights["roads"]     * df["score_3_roads"]
        + weights["rarefaction"] * df["score_4_rarefaction"]
    ).clip(0, 1)

    return df


def classify_quadrants(df, richness):
    """
    Sort hexagons into Q1-Q4 against the study-area medians (a fixed
    cutoff wouldn't be comparable across cities). Q2 — high richness, low
    confidence — is the finding this project is looking for.
    """
    df = df.merge(richness, on="h3_index", how="left")

    med_rich = df["species_count"].median()
    med_conf = df["confidence_score"].median()

    high_r = df["species_count"] > med_rich
    high_c = df["confidence_score"] > med_conf

    df["quadrant"] = np.select(
        [high_r & high_c, high_r & ~high_c, ~high_r & high_c],
        ["Q1", "Q2", "Q3"],
        default="Q4",
    )

    print(f"\nMedians: richness {med_rich:.0f} species, "
          f"confidence {med_conf:.3f}")
    print("\nQuadrant distribution")
    print("-" * 58)
    labels = {
        "Q1": "genuine hotspot (high richness, high confidence)",
        "Q2": "LIKELY ARTIFACT (high richness, low confidence)",
        "Q3": "well-sampled, genuinely low diversity",
        "Q4": "data gap (low richness, low confidence)",
    }
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        n = (df["quadrant"] == q).sum()
        print(f"  {q}  {n:>6,}  {n / len(df):>6.1%}   {labels[q]}")
    return df


def write_back(engine, df):
    """Save the indicators and score into grid_cells."""
    print("\nWriting scores to the database ...")
    cols = [
        "h3_index", "road_proximity_ratio", "rarefaction_slope",
        "score_1_observers", "score_2_temporal", "score_3_roads",
        "score_4_rarefaction", "confidence_score",
    ]
    with engine.begin() as conn:
        df[cols].to_sql("score_staging", conn, if_exists="replace", index=False)
        conn.execute(text("""
            UPDATE grid_cells g SET
                road_proximity_ratio = s.road_proximity_ratio,
                rarefaction_slope    = s.rarefaction_slope,
                score_1_observers    = s.score_1_observers,
                score_2_temporal     = s.score_2_temporal,
                score_3_roads        = s.score_3_roads,
                score_4_rarefaction  = s.score_4_rarefaction,
                confidence_score     = s.confidence_score,
                updated_at           = NOW()
            FROM score_staging s
            WHERE g.h3_index = s.h3_index
        """))
        conn.execute(text("DROP TABLE score_staging"))
    print("  saved")


def main():
    engine = config.get_engine()

    df = build_scores(engine)

    with engine.begin() as conn:
            richness = pd.read_sql(
                text("SELECT h3_index, species_count, observation_count "
                     "FROM grid_cells"), conn)

    df = classify_quadrants(df, richness)
    write_back(engine, df)

    out = config.DATA_DIR / "hexagon_scores.csv"
    df.to_csv(out, index=False)
    print(f"\nResults also saved to {out.name}")
    print("\nDone. Next: python analysis/step4_analysis.py")


if __name__ == "__main__":
    main()
