"""
step5_residual.py — flag artifacts on residuals rather than on raw confidence.

The median-split rule (richness above median, confidence below) partly
re-selects on richness itself, since confidence and richness correlate at
rho = 0.818 (two of the four indicators rise with record count, and
record count largely determines richness). This flags cells whose
confidence is below what their sampling volume would predict instead —
unreliable for their size, not just unreliable in absolute terms.

Run with: python analysis/step5_residual.py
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


def add_recording_breadth(df):
    """Average observer count and temporal spread (rho = 0.906, near-redundant)
    into one indicator, leaving three genuinely distinct signals."""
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


def stratified_flags(df, score_col="confidence_score", n_bins=10, percentile=20):
    """
    Flag cells unreliable compared with cells of similar size: bin by
    record count, and within each bin flag cells with above-median
    richness and confidence in the bottom `percentile`%.

    Replaces an earlier linear-fit version (confidence ~ log(records))
    which, being an unbounded line fit to a 0-1 outcome, predicted
    confidence above 1.0 for the best-sampled hexagon and flagged
    heavily-sampled cells as unreliable purely for being large. This
    version makes no linearity assumption and can't extrapolate past 1.0.
    """
    df = df.copy()

    # qcut gives equal-sized bins rather than equal-width ones — record
    # counts span 1 to 24,774 and are heavily skewed.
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

        rich_cut = sub["species_count"].median()
        conf_cut = np.percentile(sub[score_col], percentile)

        # Strict > on richness: in the smallest bins hundreds of cells
        # share a single observation and an identical score, and >=
        # would sweep all of them in at once.
        flag = m & (df["species_count"] > rich_cut) & (df[score_col] <= conf_cut)
        df.loc[flag, "flagged_stratified"] = True

        rng = f"{sub.observation_count.min():.0f}-{sub.observation_count.max():.0f}"
        print(f"  {int(b):>4}{len(sub):>7}{rng:>16}{rich_cut:>9.0f}"
              f"{conf_cut:>10.3f}{flag.sum():>9}")

    n = df["flagged_stratified"].sum()
    print(f"\n  total flagged: {n:,} hexagons ({n / len(df):.1%} of the study area)")
    return df


def residual_flags(df, score_col="confidence_score", percentile=10):
    """
    Fit confidence ~ log(record count), flag the most negative residuals.
    Bottom 10% chosen to give a flagged set comparable in size to the
    median-split rule.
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
    Save flagged_stratified into grid_cells, same staging-table pattern as
    step3_indicators.write_back(). Adds the column with IF NOT EXISTS since
    an existing database never re-runs init.sql.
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

    section("1. MERGING THE TWO REDUNDANT INDICATORS")
    from scipy.stats import spearmanr
    rho, _ = spearmanr(df["score_1_observers"], df["score_2_temporal"])
    print(f"observers vs temporal: rho = {rho:.3f}\n")

    df = add_recording_breadth(df)
    df["confidence_3ind"] = three_indicator_score(df)

    rho_old, _ = spearmanr(df["species_count"], df["confidence_score"])
    rho_new, _ = spearmanr(df["species_count"], df["confidence_3ind"])
    print(f"richness vs confidence, four indicators:  rho = {rho_old:.3f}")
    print(f"richness vs confidence, three indicators: rho = {rho_new:.3f}")
    print(f"change: {rho_new - rho_old:+.3f}")

    section("2. HOW MUCH OF CONFIDENCE IS JUST SAMPLING VOLUME?")
    df = residual_flags(df, "confidence_3ind")

    over = (df["predicted_confidence"] > 1.0).sum()
    if over:
        print(f"\n  WARNING: the linear fit predicts confidence above 1.0 for "
              f"{over:,} hexagons. The stratified method below avoids this.")

    section("3. STRATIFIED FLAGGING (used in preference to residuals)")
    df = stratified_flags(df, "confidence_3ind")

    section("4. COMPARING THE THREE RULES")
    med_set = median_flags(df, "confidence_3ind")
    res_set = set(df.loc[df["flagged_residual"], "h3_index"])
    str_set = set(df.loc[df["flagged_stratified"], "h3_index"])
    df["flag_median"] = df["h3_index"].isin(med_set)

    print(f"median-split: {len(med_set):>5,}   residual: {len(res_set):>5,}   "
          f"stratified: {len(str_set):>5,}")
    print(f"Jaccard, median vs stratified:   {jaccard(med_set, str_set):.3f}")
    print(f"Jaccard, residual vs stratified: {jaccard(res_set, str_set):.3f}")

    print(f"\n{'rule':<16}{'richness flagged':>18}{'unflagged':>12}"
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

    section("5. WHAT DO THE STRATIFIED-FLAGGED CELLS LOOK LIKE?")
    cols = ["h3_index", "observation_count", "species_count", "observer_count",
            "month_count", "road_proximity_ratio", "rarefaction_slope",
            "confidence_3ind"]
    flagged = df[df["flagged_stratified"]]

    print("Largest flagged cells (most records among those flagged):\n")
    print(flagged.nlargest(8, "observation_count")[cols].round(3).to_string(index=False))

    print("\nLowest-confidence flagged cells:\n")
    print(flagged.nsmallest(8, "confidence_3ind")[cols].round(3).to_string(index=False))

    write_back(engine, df)

    out = config.DATA_DIR / "hexagon_scores_v2.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved to {out.name}")


if __name__ == "__main__":
    main()
