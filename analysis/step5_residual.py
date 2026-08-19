"""
step5_residual.py — flag artifacts on residuals rather than on raw confidence.

THE PROBLEM THIS SOLVES
-----------------------
The first version flagged a hexagon as a likely artifact (Q2) if its species
richness was above the study-area median and its confidence was below it.
Analysis showed confidence and richness correlate at rho = 0.818, because two
of the four indicators rise with record count and record count largely
determines richness. So the rule was partly re-selecting on richness itself.

That correlation is not in itself a fault. Well-sampled places genuinely do
have more species, more observers and more months. The claim the project makes
is not that confidence is independent of richness, but that some cells break
the pattern — and those are the interesting ones.

The fix is to make that claim directly. Instead of asking "is this cell's
confidence below average?", ask "is this cell's confidence below what its
sampling volume would predict?". Fit confidence against log record count, take
the residual, and flag the cells sitting furthest below the fitted line. Those
are cells that are unreliable *for their size*, which is the statement the
dissertation actually wants to make.

This is a standard move — flagging on residuals rather than on levels — and it
removes the shared sampling-effort component explicitly rather than hoping it
does not matter.

RUN IT WITH:
    python analysis/step5_residual.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))
import config


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def jaccard(a, b):
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


# =============================================================================
# MERGED RECORDING-BREADTH INDICATOR
# =============================================================================
def add_recording_breadth(df):
    """
    Combine observer count and temporal spread into one indicator.

    These two correlate at rho = 0.906 — places visited by many people are
    almost always places visited across many months. Treating them as separate
    inputs and weighting each at 0.25 gives that single shared signal half the
    composite, which is not a decision anyone made deliberately.

    Averaging the two normalised values leaves three genuinely distinct
    indicators: recording breadth, spatial dispersion, and discovery
    saturation. That is a more honest description of what is being measured.

    The alternative — dropping one outright — discards information. Averaging
    keeps whatever independent signal each carries while halving the weight of
    what they share.
    """
    df = df.copy()
    df["score_breadth"] = df[["score_1_observers", "score_2_temporal"]].mean(axis=1)
    return df


def three_indicator_score(df, weights=(1/3, 1/3, 1/3)):
    """Recompute confidence from the three merged indicators."""
    w_b, w_r, w_s = weights
    return (
        w_b * df["score_breadth"]
        + w_r * df["score_3_roads"]
        + w_s * df["score_4_rarefaction"]
    ).clip(0, 1)


# =============================================================================
# RESIDUAL FLAGGING
# =============================================================================
def stratified_flags(df, score_col="confidence_score", n_bins=10, percentile=20):
    """
    Flag cells that are unreliable *compared with cells of similar size*.

    WHY THIS REPLACED THE LINEAR-FIT VERSION
    ----------------------------------------
    The first attempt fitted a straight line, confidence ~ log(records), and
    flagged the largest negative residuals. On this data it produced a
    predicted confidence of 1.060 for the best-sampled hexagon in Dublin —
    24,774 observations from 382 observers across 312 months. Confidence is
    bounded at 1.0, so a linear fit necessarily overshoots at the top of the
    range, and the cells with the most sampling effort were being flagged as
    unreliable precisely because they were exceptionally well sampled.

    Fitting an unbounded straight line to a bounded outcome causes this. Rather
    than patching it by clipping predictions, this version avoids extrapolation
    altogether.

    The method: sort hexagons by record count, divide them into equal-sized
    bins, and within each bin flag the lowest-confidence cells. A hexagon is
    flagged if it is poorly sampled relative to others of comparable size.

    This is non-parametric, so it cannot predict an impossible value; it makes
    no assumption that the relationship is linear, or even monotonic; and it
    states the claim the dissertation actually wants to make — "this cell is
    less reliable than others with a similar volume of records" — rather than
    approximating it.

    The cost is a coarser comparison: within a bin, all cells are treated as
    comparable even though record counts still vary. More bins sharpens the
    comparison but leaves fewer cells in each to compare against.
    """
    df = df.copy()

    # qcut splits into bins holding roughly equal numbers of hexagons, rather
    # than equal-width ranges. Record counts span 1 to 24,774 and are heavily
    # skewed, so equal-width bins would put almost everything in the first one.
    df["size_bin"] = pd.qcut(
        df["observation_count"].rank(method="first"),
        q=n_bins, labels=False,
    )

    df["flagged_stratified"] = False
    print(f"  {n_bins} bins by record count. Within each bin a cell is flagged")
    print(f"  if its richness is above the bin median AND its confidence is in")
    print(f"  the bottom {percentile}% of the bin.\n")
    print(f"  {'bin':>4}{'cells':>7}{'records':>16}{'rich >':>9}"
          f"{'conf <=':>10}{'flagged':>9}")
    print("  " + "-" * 55)

    for b in sorted(df["size_bin"].dropna().unique()):
        m = df["size_bin"] == b
        sub = df.loc[m]

        # Both thresholds are computed inside the bin, so "rich" and
        # "unreliable" both mean "relative to cells of comparable size".
        rich_cut = sub["species_count"].median()
        conf_cut = np.percentile(sub[score_col], percentile)

        # Strict > on richness, so a cell must genuinely exceed its peers
        # rather than merely tie with them. Ties matter here: in the smallest
        # bins hundreds of cells hold a single observation and share identical
        # scores, and using >= would sweep all of them in at once.
        flag = m & (df["species_count"] > rich_cut) & (df[score_col] <= conf_cut)
        df.loc[flag, "flagged_stratified"] = True

        rng = f"{sub.observation_count.min():.0f}-{sub.observation_count.max():.0f}"
        print(f"  {int(b):>4}{len(sub):>7}{rng:>16}{rich_cut:>9.0f}"
              f"{conf_cut:>10.3f}{flag.sum():>9}")

    n = df["flagged_stratified"].sum()
    print(f"\n  total flagged: {n:,} hexagons ({n / len(df):.1%} of the study area)")
    print("\n  A flagged cell reports more species than its similarly-sized")
    print("  neighbours while resting on weaker sampling than they do. That is")
    print("  the definition of an apparent hotspot the dissertation argues for.")
    return df


def residual_flags(df, score_col="confidence_score", percentile=10):
    """
    Flag cells whose confidence falls furthest below what their record count
    predicts.

    Steps:
      1. Take log of record count. Log because record counts span 1 to 24,774
         and are heavily skewed; on a raw scale a handful of huge cells would
         dominate the fit entirely.
      2. Fit a straight line: confidence ~ log(record count).
      3. Residual = actual confidence minus predicted confidence.
      4. Flag the most negative residuals — cells doing worse than their
         sampling volume says they should.

    Choosing the bottom 10% is a threshold, and thresholds should be stated
    rather than hidden. It is set to produce a flagged set of comparable size
    to the median-split rule so the two can be compared fairly.
    """
    df = df.copy()
    x = np.log1p(df["observation_count"])
    y = df[score_col]

    slope, intercept, r, p, se = stats.linregress(x, y)
    df["predicted_confidence"] = intercept + slope * x
    df["residual"] = y - df["predicted_confidence"]

    cutoff = np.percentile(df["residual"], percentile)
    df["flagged_residual"] = df["residual"] <= cutoff

    print(f"  fit: confidence = {intercept:.3f} + {slope:.3f} * log(records)")
    print(f"  r = {r:.3f}, r-squared = {r**2:.3f}")
    print(f"  {r**2:.1%} of the variation in confidence is explained by "
          f"sampling volume alone")
    print(f"  residual cutoff at the {percentile}th percentile: {cutoff:.3f}")
    print(f"  flagged: {df['flagged_residual'].sum():,} hexagons")
    return df


def median_flags(df, score_col="confidence_score"):
    """The original rule, for comparison."""
    mr = df["species_count"].median()
    mc = df[score_col].median()
    return set(df.loc[(df["species_count"] > mr) & (df[score_col] <= mc), "h3_index"])


def write_back(engine, df):
    """
    Save the adopted flagging rule into grid_cells, following the same
    staging-table pattern step3_indicators.write_back() uses.

    The column is added here with IF NOT EXISTS rather than only in
    database/init.sql, because init.sql only runs against a fresh database.
    An existing database — like the one this project has been running
    against — never re-executes it, so without this the column would never
    appear outside a full rebuild.
    """
    print("\nWriting flagged_stratified to the database ...")
    with engine.begin() as conn:
        conn.execute(text("""
            ALTER TABLE grid_cells
            ADD COLUMN IF NOT EXISTS flagged_stratified BOOLEAN DEFAULT FALSE
        """))
        df[["h3_index", "flagged_stratified"]].to_sql(
            "flag_staging", conn, if_exists="replace", index=False)
        conn.execute(text("""
            UPDATE grid_cells g SET
                flagged_stratified = s.flagged_stratified,
                updated_at         = NOW()
            FROM flag_staging s
            WHERE g.h3_index = s.h3_index
        """))
        conn.execute(text("DROP TABLE flag_staging"))
    print("  saved")


def main():
    engine = config.get_engine()
    path = config.DATA_DIR / "hexagon_scores.csv"
    if not path.exists():
        sys.exit(f"\n{path} not found. Run etl/step3_indicators.py first.\n")

    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} hexagons")

    # ------------------------------------------------------------------
    section("1. MERGING THE TWO REDUNDANT INDICATORS")
    # ------------------------------------------------------------------
    from scipy.stats import spearmanr
    rho, _ = spearmanr(df["score_1_observers"], df["score_2_temporal"])
    print(f"observers vs temporal: rho = {rho:.3f}")
    print("These are close enough to one measurement that giving each a")
    print("quarter of the composite hands their shared signal half the weight.\n")

    df = add_recording_breadth(df)
    df["confidence_3ind"] = three_indicator_score(df)

    rho_old, _ = spearmanr(df["species_count"], df["confidence_score"])
    rho_new, _ = spearmanr(df["species_count"], df["confidence_3ind"])
    print(f"richness vs confidence, four indicators:  rho = {rho_old:.3f}")
    print(f"richness vs confidence, three indicators: rho = {rho_new:.3f}")
    print(f"change: {rho_new - rho_old:+.3f}")

    # ------------------------------------------------------------------
    section("2. HOW MUCH OF CONFIDENCE IS JUST SAMPLING VOLUME?")
    # ------------------------------------------------------------------
    df = residual_flags(df, "confidence_3ind")

    over = (df["predicted_confidence"] > 1.0).sum()
    if over:
        print(f"\n  WARNING: the linear fit predicts confidence above 1.0 for "
              f"{over:,} hexagons.")
        print("  Confidence is bounded at 1.0, so a straight line necessarily")
        print("  overshoots at the top of the range. Those cells get large")
        print("  negative residuals purely because they are heavily sampled.")
        print("  The stratified method below avoids this.")

    # ------------------------------------------------------------------
    section("3. STRATIFIED FLAGGING (used in preference to residuals)")
    # ------------------------------------------------------------------
    df = stratified_flags(df, "confidence_3ind")

    # ------------------------------------------------------------------
    section("4. COMPARING THE THREE RULES")
    # ------------------------------------------------------------------
    med_set = median_flags(df, "confidence_3ind")
    res_set = set(df.loc[df["flagged_residual"], "h3_index"])
    str_set = set(df.loc[df["flagged_stratified"], "h3_index"])
    df["flag_median"] = df["h3_index"].isin(med_set)

    print(f"median-split: {len(med_set):>5,}   residual: {len(res_set):>5,}   "
          f"stratified: {len(str_set):>5,}")
    print(f"Jaccard, median vs stratified:   {jaccard(med_set, str_set):.3f}")
    print(f"Jaccard, residual vs stratified: {jaccard(res_set, str_set):.3f}")

    print("\nDoes each rule secretly select on richness or on size?")
    print("A rule free of that bias shows flagged and unflagged medians close "
          "together.\n")
    print(f"{'rule':<16}{'richness flagged':>18}{'unflagged':>12}"
          f"{'records flagged':>18}{'unflagged':>12}")
    print("-" * 76)
    for label, col in [("median-split", "flag_median"),
                       ("residual", "flagged_residual"),
                       ("stratified", "flagged_stratified")]:
        f_, u_ = df[df[col]], df[~df[col]]
        print(f"{label:<16}{f_['species_count'].median():>18.0f}"
              f"{u_['species_count'].median():>12.0f}"
              f"{f_['observation_count'].median():>18.0f}"
              f"{u_['observation_count'].median():>12.0f}")

    # ------------------------------------------------------------------
    section("5. WHAT DO THE STRATIFIED-FLAGGED CELLS LOOK LIKE?")
    # ------------------------------------------------------------------
    cols = ["h3_index", "observation_count", "species_count", "observer_count",
            "month_count", "road_proximity_ratio", "rarefaction_slope",
            "confidence_3ind"]
    flagged = df[df["flagged_stratified"]]

    print("Largest flagged cells (most records among those flagged):\n")
    print(flagged.nlargest(8, "observation_count")[cols].round(3).to_string(index=False))

    print("\nLowest-confidence flagged cells:\n")
    print(flagged.nsmallest(8, "confidence_3ind")[cols].round(3).to_string(index=False))

    print("\nThese are your worked examples. Look for the pattern: high record")
    print("counts produced by very few observers, concentrated on roads, with a")
    print("rarefaction slope near 1.0 meaning new species were still appearing")
    print("when recording stopped.")

    # ------------------------------------------------------------------
    write_back(engine, df)

    out = config.DATA_DIR / "hexagon_scores_v2.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved to {out.name}")


if __name__ == "__main__":
    main()