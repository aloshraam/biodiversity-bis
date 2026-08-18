"""
step4_analysis.py — the analysis your supervisor asked for.

Keith's email asked for four specific things. Each has a section below:

  1. "examining relationships between the four indicators"
        -> Are your four indicators actually measuring four different things,
           or are some of them saying the same thing twice?

  2. "testing alternative weighting schemes"
        -> Does the answer change if you weight the indicators differently?

  3. "clearly demonstrating which indicators contribute meaningful
     additional information"
        -> The ablation study: remove each one and see what breaks.

  4. "whether the resulting measure actually provides additional information
     beyond simpler measures such as raw record count"
        -> The baseline comparison. This is the big one.

Everything it prints belongs in Chapter 4.

RUN IT WITH:
    python analysis/step4_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))
import config


def jaccard(set_a, set_b):
    """
    How much do two sets overlap? 1.0 = identical, 0.0 = nothing in common.

    Formula: size of the intersection divided by size of the union.

    We use it to compare which hexagons get flagged as artifacts under
    different weightings. If two weightings flag almost the same cells, the
    Jaccard index is near 1 and your conclusion doesn't depend on the weights
    you happened to choose — which is exactly what you want to be able to say.
    """
    set_a, set_b = set(set_a), set(set_b)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def flagged_cells(df, score_col="confidence_score"):
    """Return the set of hexagons classed as likely artifacts (Q2)."""
    med_r = df["species_count"].median()
    med_c = df[score_col].median()
    mask = (df["species_count"] > med_r) & (df[score_col] <= med_c)
    return set(df.loc[mask, "h3_index"])


# =============================================================================
# 1. RELATIONSHIPS BETWEEN THE INDICATORS
# =============================================================================
def indicator_correlations(df):
    """
    Are the four indicators independent, or are some redundant?

    This is the analysis Keith added that wasn't in your plan, and it's a
    sharp question. If observer breadth and temporal spread correlate at 0.95,
    then hexagons with many observers almost always have many months too, and
    you don't really have four independent pieces of evidence — you have two,
    counted twice, which quietly double-weights whatever they share.

    How to read the output:
      below 0.3   independent, each contributing something different
      0.3 to 0.7  related but not redundant, which is normal and fine
      above 0.7   substantially overlapping; say so openly and discuss it
      above 0.9   effectively the same measure; consider dropping one

    A high correlation is not a failure. It is a finding, and reporting it
    honestly is worth more marks than a suspiciously tidy result.
    """
    print("\n" + "=" * 70)
    print("1. RELATIONSHIPS BETWEEN THE FOUR INDICATORS")
    print("=" * 70)

    cols = ["score_1_observers", "score_2_temporal",
            "score_3_roads", "score_4_rarefaction"]
    names = ["observers", "temporal", "roads", "rarefaction"]

    corr = df[cols].corr(method="spearman")
    corr.index = names
    corr.columns = names

    print("\nSpearman correlation matrix:\n")
    print(corr.round(3).to_string())

    print("\nPairs worth commenting on:")
    flagged = False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = corr.iloc[i, j]
            if abs(r) > 0.7:
                flagged = True
                print(f"  {names[i]} vs {names[j]}: r = {r:.3f}  "
                      f"-> substantial overlap, discuss in the dissertation")
    if not flagged:
        print("  none above 0.7 — the four indicators are measuring "
              "distinct things")

    return corr


# =============================================================================
# 2. ALTERNATIVE WEIGHTINGS
# =============================================================================
def sensitivity(df):
    """
    Recompute the score under different weightings and see what changes.

    Two measures are reported:

      Jaccard  — do the same hexagons get flagged as artifacts?
      Spearman — do the hexagons stay in roughly the same rank order?

    Your success criterion S2 requires Jaccard >= 0.70. If you clear it, you
    can state that the findings are robust to the weighting choice. If you
    don't, that is still reportable — it means the score is sensitive to
    weighting, which is genuinely important for anyone who might use it.
    """
    print("\n" + "=" * 70)
    print("2. SENSITIVITY TO ALTERNATIVE WEIGHTINGS")
    print("=" * 70)

    base_flagged = flagged_cells(df)
    print(f"\nDefault weighting flags {len(base_flagged):,} hexagons as Q2\n")

    rows = []
    for name, w in config.ALTERNATIVE_WEIGHTS.items():
        alt = df.copy()
        alt["confidence_score"] = (
            w["observers"] * alt["score_1_observers"]
            + w["temporal"] * alt["score_2_temporal"]
            + w["roads"] * alt["score_3_roads"]
            + w["rarefaction"] * alt["score_4_rarefaction"]
        ).clip(0, 1)

        j = jaccard(base_flagged, flagged_cells(alt))
        rho, _ = spearmanr(df["confidence_score"], alt["confidence_score"])
        rows.append({"weighting": name, "jaccard": j, "spearman_rho": rho})

    res = pd.DataFrame(rows)
    print(res.round(3).to_string(index=False))

    min_j = res["jaccard"].min()
    print(f"\nWorst-case Jaccard: {min_j:.3f}  "
          f"(criterion S2 requires >= 0.70) "
          f"{'PASS' if min_j >= 0.70 else 'FAIL — report and discuss'}")
    return res


# =============================================================================
# 3. ABLATION
# =============================================================================
def ablation(df):
    """
    Drop each indicator in turn and see how much the answer moves.

    Remove one indicator, re-weight the remaining three equally, recompute,
    and measure how many of the originally flagged hexagons are still flagged.

    Reading it:
      Jaccard stays high  -> that indicator wasn't adding much
      Jaccard drops a lot -> that indicator is doing real work

    This directly answers Keith's request to demonstrate "which indicators
    contribute meaningful additional information". Do note the honest
    interpretation: if removing an indicator changes almost nothing, the
    intellectually correct response is to say so, not to bury it.
    """
    print("\n" + "=" * 70)
    print("3. ABLATION — WHICH INDICATORS ACTUALLY MATTER")
    print("=" * 70)

    base_flagged = flagged_cells(df)
    cols = {
        "observers":   "score_1_observers",
        "temporal":    "score_2_temporal",
        "roads":       "score_3_roads",
        "rarefaction": "score_4_rarefaction",
    }

    rows = []
    for drop in cols:
        keep = [c for k, c in cols.items() if k != drop]
        alt = df.copy()
        alt["confidence_score"] = alt[keep].mean(axis=1).clip(0, 1)

        j = jaccard(base_flagged, flagged_cells(alt))
        rho, _ = spearmanr(df["confidence_score"], alt["confidence_score"])
        rows.append({
            "indicator_removed": drop,
            "jaccard_vs_full": j,
            "spearman_rho": rho,
            "interpretation": "contributes little" if j > 0.85
                              else "contributes moderately" if j > 0.70
                              else "contributes substantially",
        })

    res = pd.DataFrame(rows).sort_values("jaccard_vs_full")
    print("\n" + res.round(3).to_string(index=False))
    print("\n(Lower Jaccard = removing it changed more = it mattered more)")
    return res


# =============================================================================
# 4. THE BASELINE COMPARISON — THE CENTRAL QUESTION
# =============================================================================
def baseline_comparison(df):
    """
    Does the four-indicator score tell you anything a plain record count doesn't?

    This is what Keith singled out, and it is the question your dissertation
    lives or dies on. If simply counting observations per hexagon reproduces
    your classification, then three of your four indicators are decoration.

    Two baselines:
      naive richness  — what any existing biodiversity map already shows
      record count    — the simplest possible measure of sampling effort

    What a good result looks like: a moderate correlation with record count
    (they should agree broadly — more records genuinely does mean better
    sampling) but a meaningful set of hexagons where they DISAGREE. Those
    disagreements are your contribution. Find a few, look at where they are,
    and explain them. A hexagon with 300 records from one observer along one
    path is the story you want to tell.

    If the correlation comes out above about 0.95 and the Jaccard above 0.9,
    be honest: the composite adds little, and you should say so and explain
    why. That is a legitimate, publishable, examinable finding.
    """
    print("\n" + "=" * 70)
    print("4. COMPARISON AGAINST SIMPLER BASELINES")
    print("=" * 70)

    # Baseline: confidence approximated by record count alone.
    df = df.copy()
    lo, hi = df["observation_count"].min(), df["observation_count"].max()
    df["baseline_recordcount"] = (
        (df["observation_count"] - lo) / (hi - lo) if hi > lo else 0.5
    )

    rho, p = spearmanr(df["confidence_score"], df["baseline_recordcount"])
    print(f"\nComposite score vs record-count baseline:")
    print(f"  Spearman rho = {rho:.3f}  (p = {p:.3g})")

    base_flagged = flagged_cells(df)
    rc_flagged = flagged_cells(df, "baseline_recordcount")
    j = jaccard(base_flagged, rc_flagged)
    print(f"  Jaccard overlap of flagged sets = {j:.3f}")

    only_composite = base_flagged - rc_flagged
    only_baseline = rc_flagged - base_flagged
    print(f"\n  Flagged by composite only:  {len(only_composite):,} hexagons")
    print(f"  Flagged by record count only: {len(only_baseline):,} hexagons")

    if j > 0.90:
        print("\n  -> Very high overlap. The composite is adding little beyond")
        print("     record count. Report this honestly and explain why.")
    elif j > 0.70:
        print("\n  -> Broad agreement with meaningful disagreement. This is the")
        print("     expected and most interesting outcome. Investigate the")
        print("     cells below.")
    else:
        print("\n  -> Substantial disagreement. Check for a bug before")
        print("     celebrating: verify a few cells by hand.")

    # Show the most interesting disagreements — these are your worked examples.
    if only_composite:
        print("\n  Hexagons the composite flags but record count misses")
        print("  (these are your best examples for the dissertation):\n")
        sample = (
            df[df["h3_index"].isin(only_composite)]
            .nlargest(10, "observation_count")
            [["h3_index", "observation_count", "species_count",
              "observer_count", "month_count", "road_proximity_ratio",
              "confidence_score"]]
        )
        print(sample.round(3).to_string(index=False))

    # Baseline: naive richness on its own.
    rho_r, _ = spearmanr(df["species_count"], df["confidence_score"])
    print(f"\nRichness vs confidence: Spearman rho = {rho_r:.3f}")
    print("  (a strong positive value would mean confidence is just tracking")
    print("   richness, which would undermine the whole premise — you want")
    print("   this to be weak or moderate)")

    return {"spearman_vs_recordcount": rho, "jaccard_vs_recordcount": j}


# =============================================================================
# 5. PERMUTATION TEST
# =============================================================================
def permutation_test(df, n=1000, seed=42):
    """
    Is the Q2 proportion bigger than you'd expect by chance?

    The logic: shuffle the confidence scores randomly across hexagons a
    thousand times, breaking any real relationship between richness and
    confidence. Each time, count how many cells land in Q2. That gives you a
    picture of what Q2 looks like when nothing real is going on.

    If your actual Q2 count sits above the 95th percentile of that pile, the
    association is unlikely to be chance (p < 0.05).

    The seed is fixed so the result is identical every time you run it. That
    is a reproducibility requirement, not a detail.
    """
    print("\n" + "=" * 70)
    print("5. MONTE CARLO PERMUTATION TEST")
    print("=" * 70)

    rng = np.random.default_rng(seed)
    observed = len(flagged_cells(df))

    scores = df["confidence_score"].to_numpy()
    null = []
    for _ in range(n):
        shuffled = df.copy()
        shuffled["confidence_score"] = rng.permutation(scores)
        null.append(len(flagged_cells(shuffled)))

    null = np.array(null)

    # TWO-SIDED test. The original version only asked "is the observed count
    # unusually HIGH?", which assumed the direction of the effect in advance.
    # In this dataset the observed count is far BELOW the null, so the
    # one-sided test returned p = 1.0 and reported "not significant" for a
    # result that is in fact strongly significant — it was simply pointing
    # the other way. Assuming a direction before seeing the data is exactly
    # the kind of error a permutation test is supposed to protect you from.
    p_high = float((null >= observed).mean())
    p_low = float((null <= observed).mean())
    p = min(1.0, 2 * min(p_high, p_low))

    lo, hi = np.percentile(null, [2.5, 97.5])
    direction = "FEWER" if observed < null.mean() else "MORE"

    print(f"\n  Observed Q2 count:          {observed:,}")
    print(f"  Null distribution mean:     {null.mean():,.0f}")
    print(f"  Null 95% interval:          {lo:,.0f} to {hi:,.0f}")
    print(f"  Two-sided p-value:          {p:.4f}")
    print(f"\n  There are {direction} Q2 cells than random reassignment produces.")

    if p < 0.05:
        print("  This is statistically significant (p < 0.05).")
        if observed < null.mean():
            print("\n  INTERPRETATION: high richness and high confidence occur")
            print("  together more often than chance, so the Q2 corner is")
            print("  depleted. Both quantities rise with sampling effort, which")
            print("  is the association this depletion reflects. It does not mean")
            print("  artifacts are absent — it means they are rarer than a random")
            print("  model predicts, and the cells that ARE in Q2 stand out more.")
    else:
        print("  Not distinguishable from chance.")

    return {"observed": observed, "p_value": p,
            "null_mean": float(null.mean()), "direction": direction}


def main():
    path = config.DATA_DIR / "hexagon_scores.csv"
    if not path.exists():
        sys.exit(f"\n{path} not found. Run etl/step3_indicators.py first.\n")

    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} hexagons")

    indicator_correlations(df)
    sensitivity(df)
    ablation(df)
    baseline_comparison(df)
    permutation_test(df)

    print("\n" + "=" * 70)
    print("Analysis complete. These numbers go into Chapter 4.")
    print("=" * 70)


if __name__ == "__main__":
    main()
