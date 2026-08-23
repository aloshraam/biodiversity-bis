"""
step4_analysis.py — indicator correlations, sensitivity, ablation, baseline
comparison and a permutation test.

Run with: python analysis/step4_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))
import config


def jaccard(set_a, set_b):
    """Overlap of two sets: intersection / union. 1.0 = identical."""
    set_a, set_b = set(set_a), set(set_b)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def flagged_cells(df, score_col="confidence_score"):
    """Hexagons classed as likely artifacts (Q2): high richness, low confidence."""
    med_r = df["species_count"].median()
    med_c = df[score_col].median()
    mask = (df["species_count"] > med_r) & (df[score_col] <= med_c)
    return set(df.loc[mask, "h3_index"])


def indicator_correlations(df):
    """Spearman correlation between the four indicators — checks for redundancy."""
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

    print("\nPairs above 0.7:")
    flagged = False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = corr.iloc[i, j]
            if abs(r) > 0.7:
                flagged = True
                print(f"  {names[i]} vs {names[j]}: r = {r:.3f}")
    if not flagged:
        print("  none — the four indicators are measuring distinct things")

    return corr


def sensitivity(df):
    """Recompute the score under alternative weightings; Jaccard + Spearman vs default."""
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


def ablation(df):
    """Drop each indicator, re-weight the rest equally, measure the Jaccard shift."""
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


def baseline_comparison(df):
    """Composite score vs a record-count-only baseline, and vs raw richness."""
    print("\n" + "=" * 70)
    print("4. COMPARISON AGAINST SIMPLER BASELINES")
    print("=" * 70)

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
        print("\n  -> Very high overlap: the composite adds little beyond record count.")
    elif j > 0.70:
        print("\n  -> Broad agreement with meaningful disagreement.")
    else:
        print("\n  -> Substantial disagreement — verify a few cells by hand.")

    if only_composite:
        print("\n  Hexagons the composite flags but record count misses:\n")
        sample = (
            df[df["h3_index"].isin(only_composite)]
            .nlargest(10, "observation_count")
            [["h3_index", "observation_count", "species_count",
              "observer_count", "month_count", "road_proximity_ratio",
              "confidence_score"]]
        )
        print(sample.round(3).to_string(index=False))

    rho_r, _ = spearmanr(df["species_count"], df["confidence_score"])
    print(f"\nRichness vs confidence: Spearman rho = {rho_r:.3f}")

    return {"spearman_vs_recordcount": rho, "jaccard_vs_recordcount": j}


def permutation_test(df, n=1000, seed=42):
    """
    Shuffle confidence scores across hexagons n times, breaking any real
    richness-confidence relationship, and see where the actual Q2 count
    falls in that null distribution. Two-sided.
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
        print("  Statistically significant (p < 0.05).")
        if observed < null.mean():
            print("\n  Richness and confidence both rise with sampling effort, so")
            print("  they co-occur more than chance would predict and the Q2")
            print("  corner is depleted — not evidence that artifacts are absent.")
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
    print("Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
