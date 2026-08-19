"""
step3_indicators.py — compute the four indicators and the confidence score.

This is the heart of the project. Everything before this was plumbing;
everything after it is analysis and presentation.

WHAT THIS SCRIPT DOES
---------------------
For every hexagon it computes four numbers, normalises each to a 0-1 scale,
combines them into one Sampling Confidence Score, and classifies each hexagon
into one of four quadrants.

RUN IT WITH:
    python etl/step3_indicators.py
"""

import numpy as np
import pandas as pd
from sqlalchemy import text

import config


# =============================================================================
# NORMALISATION
# =============================================================================
def normalise(series, method=None):
    """
    Rescale a set of numbers onto 0-1 so the indicators can be combined.

    Why normalise at all? The four indicators are in completely different
    units: a count of people, a count of months, a proportion and a curve
    gradient. Adding them raw would be meaningless — observer counts in the
    hundreds would swamp a proportion between 0 and 1.

    Two methods, selected by config.NORMALISATION:

    "minmax": (value - min) / (max - min). Intuitive, preserves the relative
        size of differences, and highly sensitive to outliers. On this dataset
        it failed badly. Observer count has a median of 5 and a maximum of
        1,983; dividing by that maximum put the median cell at 0.003, so the
        indicator contributed essentially nothing to the composite.

    "rank": percentile rank. Each hexagon is scored by the fraction of other
        hexagons it exceeds, so the values spread evenly across 0-1 no matter
        how extreme the tail is. The cost is that magnitude is discarded —
        800 observers and 90 observers become adjacent ranks.

    Which is correct is a judgement, not a fact, and it belongs in the
    dissertation rather than in a footnote. The argument for ranks here is
    that the score is a comparative claim about a city, not an absolute
    measure of effort.
    """
    method = method or config.NORMALISATION

    if series.isna().all():
        return pd.Series(0.5, index=series.index)

    # The constant-input guard sits BEFORE the branch, not inside the min-max
    # arm, so that both methods agree. If every populated hexagon holds the
    # same raw value the indicator cannot discriminate between them, and 0.5
    # (neutral) is the honest output. Percentile rank would otherwise return
    # the tie-averaged rank — 0.667 for three identical cells, 1.0 for a
    # single cell — an arbitrary constant that differs from the min-max answer
    # and would make the two methods incomparable in the sensitivity analysis.
    # No indicator is constant in the Dublin dataset, so this changes none of
    # the reported results; it removes a latent inconsistency.
    lo, hi = series.min(), series.max()
    if pd.isna(lo) or hi == lo:
        return pd.Series(0.5, index=series.index)

    if method == "rank":
        return series.rank(pct=True)

    return (series - lo) / (hi - lo)


# =============================================================================
# INDICATOR 3 — ROAD PROXIMITY
# =============================================================================
def compute_road_proximity(engine):
    """
    For each hexagon, what fraction of its observations sit within
    config.ROAD_BUFFER_METRES of a road?

    The heavy lifting is done by PostGIS. ST_DWithin asks "are these two
    geometries within X of each other" and uses the spatial index to avoid
    comparing every point against every road.

    One subtlety: our coordinates are in degrees (SRID 4326), and a degree is
    not a fixed number of metres. ST_DWithin with `geography` casting handles
    this correctly by computing true distances on the globe. Using raw degrees
    would make the buffer wrong, and wrong in a way that varies with latitude.

    A high ratio means observers stayed on the paths, which counts against
    confidence — so this indicator gets inverted later.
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


# =============================================================================
# INDICATOR 4 — RAREFACTION SLOPE
# =============================================================================
def rarefaction_slope(species_sequence, tail_fraction=0.25):
    """
    Measure whether new species were still turning up when recording stopped.

    Walk through a hexagon's observations in date order, keeping a running
    count of how many distinct species have been seen. Early on the count
    climbs steeply — nearly everything is new. If sampling is thorough, the
    curve eventually flattens because you keep re-seeing the same species.

    We measure the gradient over the final quarter of the curve:

        slope = (species at end - species at 75% point) / (observations in that stretch)

    A slope near 0 means the curve has flattened: sampling looks saturated,
    and the species count is probably close to the truth. A slope near 1 means
    almost every new observation is still finding something new: there is
    plenty more out there that nobody has recorded.

    High slope therefore means LOW confidence, so this is inverted later.
    """
    n = len(species_sequence)
    if n < 5:
        # Too few records to say anything. Return the worst case: we treat an
        # unmeasurable curve as maximally unsaturated, because a hexagon with
        # three records genuinely is under-sampled.
        return 1.0

    seen = set()
    cumulative = []
    for sp in species_sequence:
        seen.add(sp)
        cumulative.append(len(seen))

    # `cut` is the 1-based position where the tail begins, so cumulative[cut-1]
    # is the species count at that point. The tail then spans (n - cut) further
    # observations. Using (n - cut + 1) here would count one observation too
    # many and make a fully unsaturated curve score 0.91 instead of 1.0.
    cut = max(1, int(n * (1 - tail_fraction)))
    delta_species = cumulative[-1] - cumulative[cut - 1]
    delta_obs = n - cut
    if delta_obs <= 0:
        return 1.0
    return min(1.0, delta_species / delta_obs)


def compute_rarefaction(engine):
    """Build a rarefaction curve for every hexagon and take its terminal slope."""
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


# =============================================================================
# INDICATORS 1 AND 2 — OBSERVERS AND TEMPORAL SPREAD
# =============================================================================
def compute_effort(engine):
    """
    Count distinct observers and distinct months per hexagon.

    Observer breadth: fifty different people looking is better evidence than
    one person looking fifty times, because each person brings different
    interests, expertise and routes.

    Temporal spread: counted in distinct year-months rather than raw date
    range. A hexagon visited in January 2020 and January 2024 has a four-year
    range but only one month of seasonal coverage, and would miss everything
    that only appears in summer. Counting distinct months captures what we
    actually care about.
    """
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


# =============================================================================
# COMBINE
# =============================================================================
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

    # --- normalise each indicator onto 0-1 ------------------------------
    df["score_1_observers"] = normalise(df["observer_count"])
    df["score_2_temporal"] = normalise(df["month_count"])

    # These two are inverted: the raw quantity rises as reliability falls.
    df["score_3_roads"] = 1.0 - df["road_proximity_ratio"]
    df["score_4_rarefaction"] = 1.0 - df["rarefaction_slope"]

    # --- the composite ---------------------------------------------------
    df["confidence_score"] = (
        weights["observers"]   * df["score_1_observers"]
        + weights["temporal"]  * df["score_2_temporal"]
        + weights["roads"]     * df["score_3_roads"]
        + weights["rarefaction"] * df["score_4_rarefaction"]
    ).clip(0, 1)

    return df


def classify_quadrants(df, richness):
    """
    Sort every hexagon into Q1-Q4 by comparing it against the study-area medians.

    Why the median rather than a fixed cut-off? Because "high richness" only
    means anything relative to the area you're looking at. Twenty species is
    remarkable for a city car park and unremarkable for a nature reserve. The
    median splits each measure at its own midpoint, which keeps the
    classification meaningful when the pipeline is pointed at a different city.

    Q2 is the finding: high apparent richness, low confidence. Those are the
    hotspots your project exists to flag.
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

    # Keep a copy for the analysis step and for your appendices.
    out = config.DATA_DIR / "hexagon_scores.csv"
    df.to_csv(out, index=False)
    print(f"\nResults also saved to {out.name}")
    print("\nDone. Next: python analysis/step4_analysis.py")


if __name__ == "__main__":
    main()