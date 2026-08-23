"""
step7_consistency.py — internal consistency check for objective 6.

Joins the 12 blind predictions (data/consistency_predictions.csv — "high"
or "low" confidence, made by hand before any computed score was looked at;
see scripts/coords_to_h3.py) to the actual computed scores, and reports
whether they agree.

"Actual high/low" is defined against the study-area median confidence
(the median is printed, not just used silently). Two ways a site is
excluded rather than counted wrong:
  1. no matching hexagon — h3_index never entered grid_cells, i.e. the
     site was never sampled at all (Newlands golf course).
  2. fewer than 5 observations — too little data for the actual value to
     mean much either way (mirrors the n<5 short-circuit in
     rarefaction_slope).
Both are listed and subtracted from the accuracy figure, never dropped
silently.

Section 5 is POST-HOC, not part of the pre-registered test above: with
only 1 of 11 scorable sites below the median, the binary test has almost
no power to confirm a "low" prediction, which is a property of the test
design rather than of the predictions. Section 5 asks the same question
with confidence treated as a continuous rank instead of a single
threshold, and is labelled post-hoc everywhere it appears — in this
docstring, the section heading, and the companion output file.

Run with: python analysis/step7_consistency.py
"""

import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))
import config

MIN_OBSERVATIONS = 5


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def post_hoc_rank_analysis(included, median_confidence):
    """
    POST-HOC — not the pre-registered test; see the module docstring.

    The permutation test's statistic is the mean confidence_score of
    whichever sites are labelled "high" in a given split, with group
    sizes (6 predicted-high, 5 predicted-low) held fixed across every
    split to match what actually happened.
    """
    high = included[included["predicted_confidence"] == "high"]
    low = included[included["predicted_confidence"] == "low"]
    n_total, n_high = len(included), len(high)

    below = int((included["confidence_score"] <= median_confidence).sum())
    print(f"Only {below} of {n_total} scorable sites falls at or below the "
          f"study-area median ({median_confidence:.4f}) — the median-split "
          f"test above has almost no power to confirm a \"low\" prediction "
          f"on this sample. A test-design limitation, not a finding about "
          f"the predictions.\n")

    print(f"predicted-high (n={len(high)}): mean confidence = "
          f"{high['confidence_score'].mean():.4f}, "
          f"median = {high['confidence_score'].median():.4f}")
    print(f"predicted-low  (n={len(low)}): mean confidence = "
          f"{low['confidence_score'].mean():.4f}, "
          f"median = {low['confidence_score'].median():.4f}")

    ranked = included.sort_values("confidence_score", ascending=False).copy()
    ranked["rank"] = range(1, len(ranked) + 1)
    print("\nFull rank ordering (1 = highest actual confidence):")
    print(ranked[["rank", "location", "predicted_confidence", "confidence_score"]]
          .rename(columns={"predicted_confidence": "predicted"})
          .round(3).to_string(index=False))

    u_stat, p_mw = mannwhitneyu(
        high["confidence_score"], low["confidence_score"], alternative="greater"
    )
    print(f"\nMann-Whitney U (one-sided, predicted-high > predicted-low): "
          f"U = {u_stat:.1f}, p = {p_mw:.4f}")

    # Exact permutation: every way of choosing n_high of the n_total actual
    # values to stand in for "predicted high", group sizes fixed.
    values = included["confidence_score"].to_numpy()
    observed_mean = high["confidence_score"].mean()
    n_perms = 0
    n_ge = 0
    for combo in combinations(range(n_total), n_high):
        n_perms += 1
        if values[list(combo)].mean() >= observed_mean - 1e-9:
            n_ge += 1
    p_perm = n_ge / n_perms

    print(f"Exact one-sided permutation p-value over all C({n_total},{n_high}) "
          f"= {n_perms} splits: p = {p_perm:.4f}")

    summary = {
        "n_scorable": n_total,
        "n_below_or_at_median": below,
        "n_predicted_high": len(high),
        "n_predicted_low": len(low),
        "mean_confidence_predicted_high": high["confidence_score"].mean(),
        "median_confidence_predicted_high": high["confidence_score"].median(),
        "mean_confidence_predicted_low": low["confidence_score"].mean(),
        "median_confidence_predicted_low": low["confidence_score"].median(),
        "mannwhitney_u": u_stat,
        "mannwhitney_p_one_sided": p_mw,
        "n_permutations": n_perms,
        "permutation_p_one_sided": p_perm,
    }
    return ranked, summary


def load():
    pred_path = config.DATA_DIR / "consistency_predictions.csv"
    scores_path = config.DATA_DIR / "hexagon_scores.csv"

    if not pred_path.exists():
        sys.exit(f"\n{pred_path} not found. Run scripts/coords_to_h3.py first.\n")
    if not scores_path.exists():
        sys.exit(f"\n{scores_path} not found. Run etl/step3_indicators.py first.\n")

    predictions = pd.read_csv(pred_path)
    if "h3_index" not in predictions.columns:
        sys.exit(f"\n{pred_path} has no h3_index column. "
                 f"Run scripts/coords_to_h3.py first.\n")

    scores = pd.read_csv(scores_path)
    return predictions, scores


def main():
    predictions, scores = load()

    df = predictions.merge(
        scores[["h3_index", "confidence_score", "quadrant", "observation_count"]],
        on="h3_index", how="left",
    )

    section("1. DEFINING \"ACTUAL HIGH\" AND \"ACTUAL LOW\"")
    median_confidence = scores["confidence_score"].median()
    print(f"Study-area median confidence: {median_confidence:.4f}")
    print(f'"actual high" = confidence_score > {median_confidence:.4f}')
    print(f'"actual low"  = confidence_score <= {median_confidence:.4f}')

    df["no_match"] = df["confidence_score"].isna()
    df["too_few_observations"] = (
        ~df["no_match"] & (df["observation_count"] < MIN_OBSERVATIONS)
    )
    df["excluded"] = df["no_match"] | df["too_few_observations"]

    df["exclusion_reason"] = ""
    df.loc[df["no_match"], "exclusion_reason"] = (
        "no matching hexagon — never entered the grid (unsampled)"
    )
    df.loc[df["too_few_observations"], "exclusion_reason"] = df.loc[
        df["too_few_observations"], "observation_count"
    ].apply(lambda n: f"only {int(n)} observation(s), below the "
                       f"{MIN_OBSERVATIONS}-record minimum")

    scored = ~df["excluded"]
    df["actual_confidence"] = pd.NA
    df.loc[scored, "actual_confidence"] = df.loc[scored, "confidence_score"].apply(
        lambda c: "high" if c > median_confidence else "low"
    )
    df["correct"] = pd.NA
    df.loc[scored, "correct"] = (
        df.loc[scored, "predicted_confidence"] == df.loc[scored, "actual_confidence"]
    )

    included = df[scored]

    section("2. PREDICTED VS ACTUAL")
    table = included[[
        "location", "predicted_confidence", "confidence_score",
        "quadrant", "observation_count", "correct",
    ]].rename(columns={
        "predicted_confidence": "predicted",
        "confidence_score": "actual_confidence_score",
        "observation_count": "n_observations",
    })
    print(table.round(3).to_string(index=False))

    section("3. EXCLUDED SITES (not counted toward accuracy)")
    excluded_rows = df[df["excluded"]]
    if len(excluded_rows):
        for _, row in excluded_rows.iterrows():
            print(f"  {row['location']}: {row['exclusion_reason']}")
    else:
        print("  none")

    section("4. CONFUSION MATRIX AND ACCURACY")
    matrix = pd.crosstab(
        included["predicted_confidence"], included["actual_confidence"],
        rownames=["predicted"], colnames=["actual"],
    ).reindex(index=["high", "low"], columns=["high", "low"], fill_value=0)
    print(matrix.to_string())

    n_total = len(included)
    n_correct = int(included["correct"].sum()) if n_total else 0
    if n_total:
        print(f"\nAccuracy: {n_correct}/{n_total} = {n_correct / n_total:.1%}")
    else:
        print("\nAccuracy: no sites left to score.")
    print(f"({len(excluded_rows)} site(s) excluded from this figure — see section 3.)")

    section("5. POST-HOC RANK ANALYSIS (exploratory — not the pre-registered test)")
    ranked, post_hoc_summary = post_hoc_rank_analysis(included, median_confidence)

    df["rank"] = pd.NA
    df.loc[ranked.index, "rank"] = ranked["rank"]

    out = config.DATA_DIR / "consistency_results.csv"
    df.to_csv(out, index=False)
    print(f"\nFull table — predictions, actual values, exclusions, and the "
          f"post-hoc rank — saved to {out.name} for Appendix D.")

    summary_out = config.DATA_DIR / "consistency_posthoc_summary.csv"
    pd.DataFrame([post_hoc_summary]).to_csv(summary_out, index=False)
    print(f"Post-hoc group statistics saved to {summary_out.name} for "
          f"Appendix D — labelled post-hoc there too.")


if __name__ == "__main__":
    main()
