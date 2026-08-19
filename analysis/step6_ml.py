"""
step6_ml.py — machine learning component.

AVOIDING THE OBVIOUS MISTAKE
----------------------------
The tempting thing to do is train a model to predict the confidence score from
the four indicators. Do not. The score is *defined* as a weighted sum of those
indicators, so a model would reach near-perfect accuracy by learning
arithmetic you already specified. It would look impressive and mean nothing.

This script does two things that are not circular.

  MODEL 1 — Supervised.
      Predict whether a hexagon is flagged as an artifact, using only features
      the score never saw: record count, road density in the cell, area of the
      cell covered by roads, and how far it is from the city centre. The
      question being answered is "what does an artifact cell look like from the
      outside?", and the feature importances are a genuine finding that can be
      set against the ablation results.

  MODEL 2 — Unsupervised.
      Cluster hexagons on their sampling characteristics without telling the
      algorithm anything about artifacts. If distinct sampling profiles emerge
      on their own, that supports the premise that recording behaviour comes in
      recognisable types rather than varying smoothly.

RUN IT WITH:
    python analysis/step6_ml.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))
import config


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# =============================================================================
# INDEPENDENT FEATURES
# =============================================================================
def build_features(engine, df):
    """
    Assemble predictors that the confidence score did not use.

    This separation is the whole point. If a feature went into the score, it
    cannot be used to test the score without circularity.

    road_length_m   total length of road inside the hexagon. Related to the
                    road-proximity indicator but not the same: proximity asks
                    where the observations are, this asks what the terrain is
                    like regardless of where anyone stood.
    road_count      number of distinct road segments intersecting the cell.
    dist_centre_km  distance from Dublin city centre, a proxy for how urban
                    the surroundings are.
    obs_count       raw record count. Deliberately included, because if it
                    dominates the model that tells you the flag is largely a
                    function of sampling volume — worth knowing either way.
    """
    print("Building independent features from PostGIS ...")

    sql = text("""
        SELECT
            g.h3_index,
            COALESCE(SUM(ST_Length(
                ST_Intersection(h.geom, g.geom)::geography)), 0) AS road_length_m,
            COUNT(h.id) AS road_count
        FROM grid_cells g
        LEFT JOIN habitats h
               ON h.feature_type = 'road'
              AND ST_Intersects(h.geom, g.geom)
        GROUP BY g.h3_index
    """)
    with engine.begin() as conn:
        roads = pd.read_sql(sql, conn)
        centroids = pd.read_sql(text("""
            SELECT h3_index,
                   ST_X(ST_Centroid(geom)) AS lon,
                   ST_Y(ST_Centroid(geom)) AS lat
            FROM grid_cells
        """), conn)

    feat = df.merge(roads, on="h3_index", how="left") \
             .merge(centroids, on="h3_index", how="left")

    # Distance from Dublin city centre (College Green, roughly).
    centre_lat, centre_lon = 53.3446, -6.2601
    feat["dist_centre_km"] = np.sqrt(
        ((feat["lat"] - centre_lat) * 111.0) ** 2
        + ((feat["lon"] - centre_lon) * 111.0 * np.cos(np.radians(centre_lat))) ** 2
    )

    feat["road_length_m"] = feat["road_length_m"].fillna(0)
    feat["road_count"] = feat["road_count"].fillna(0)
    print(f"  built for {len(feat):,} hexagons")
    return feat


# =============================================================================
# MODEL 1 — SUPERVISED
# =============================================================================
def supervised(feat, label_col):
    """
    Random Forest predicting artifact membership from independent features.

    Reported with cross-validation rather than a single train/test split,
    because a single split on 2,357 rows is noisy enough that the number would
    not be trustworthy.

    Interpreting the accuracy needs care. The classes are imbalanced — roughly
    one cell in ten is flagged — so a model that predicted "not an artifact"
    every time would already score about 90%. Balanced accuracy is reported
    alongside, which corrects for that and is the number to quote.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.metrics import make_scorer, balanced_accuracy_score

    features = ["observation_count", "road_length_m", "road_count",
                "dist_centre_km"]
    X = feat[features].fillna(0)
    y = feat[label_col].astype(int)

    print(f"Predicting '{label_col}' from: {', '.join(features)}")
    print(f"Class balance: {y.sum():,} flagged, {(~y.astype(bool)).sum():,} not "
          f"({y.mean():.1%} positive)\n")

    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight="balanced",   # counteract the imbalance
        random_state=42,
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    bal = cross_val_score(model, X, y, cv=cv,
                          scoring=make_scorer(balanced_accuracy_score))

    print(f"Accuracy (5-fold):          {acc.mean():.3f} +/- {acc.std():.3f}")
    print(f"Balanced accuracy (5-fold): {bal.mean():.3f} +/- {bal.std():.3f}")
    print(f"Baseline (always predict majority): {max(y.mean(), 1 - y.mean()):.3f}")

    if bal.mean() < 0.60:
        print("\n  Balanced accuracy near 0.5 means these external features")
        print("  barely predict artifact status. That is a real result: it")
        print("  would say artifacts are not simply a function of how urban")
        print("  or road-dense a place is.")

    model.fit(X, y)
    imp = (pd.DataFrame({"feature": features,
                         "importance": model.feature_importances_})
           .sort_values("importance", ascending=False))
    print("\nFeature importance:")
    print(imp.round(3).to_string(index=False))
    return imp


# =============================================================================
# MODEL 2 — UNSUPERVISED
# =============================================================================
def unsupervised(feat, k_range=range(2, 7)):
    """
    Cluster hexagons on sampling characteristics, with no labels at all.

    k is chosen by silhouette score, which measures how well separated the
    clusters are: roughly, above 0.5 is strong structure, 0.25 to 0.5 is
    moderate, below 0.25 means the data does not really form clusters. A weak
    score is worth reporting honestly — it would mean sampling behaviour varies
    continuously rather than falling into types.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score

    features = ["score_breadth", "score_3_roads", "score_4_rarefaction"] \
        if "score_breadth" in feat.columns else \
        ["score_1_observers", "score_2_temporal", "score_3_roads",
         "score_4_rarefaction"]

    X = StandardScaler().fit_transform(feat[features].fillna(0))

    print(f"Clustering on: {', '.join(features)}\n")
    print(f"{'k':>3}{'silhouette':>14}")
    print("-" * 20)
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        s = silhouette_score(X, km.labels_)
        scores[k] = s
        print(f"{k:>3}{s:>14.3f}")

    best_k = max(scores, key=scores.get)
    print(f"\nBest separation at k = {best_k} (silhouette {scores[best_k]:.3f})")

    km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
    feat = feat.copy()
    feat["cluster"] = km.labels_

    print("\nCluster profiles:")
    profile = feat.groupby("cluster").agg(
        n=("h3_index", "size"),
        obs=("observation_count", "median"),
        species=("species_count", "median"),
        observers=("observer_count", "median"),
        months=("month_count", "median"),
        road_ratio=("road_proximity_ratio", "median"),
    ).round(2)
    print(profile.to_string())

    print("\nDescribe each cluster in words for the dissertation — for example")
    print("'many observers, spread across months, low road confinement' is a")
    print("well-explored area, whereas 'high record count, one observer, all")
    print("road-adjacent' is the signature of a single intensive walk.")
    return feat


def main():
    v2 = config.DATA_DIR / "hexagon_scores_v2.csv"
    v1 = config.DATA_DIR / "hexagon_scores.csv"
    path = v2 if v2.exists() else v1
    if not path.exists():
        sys.exit("\nNo scores found. Run etl/step3_indicators.py first.\n")

    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} hexagons from {path.name}")

    engine = config.get_engine()
    feat = build_features(engine, df)

    label = None
    for candidate in ("flagged_stratified", "flagged_residual"):
        if candidate in feat.columns:
            label = candidate
            break
    if label is None:
        med_r = feat["species_count"].median()
        med_c = feat["confidence_score"].median()
        feat["flag_q2"] = (feat["species_count"] > med_r) & \
                          (feat["confidence_score"] <= med_c)
        label = "flag_q2"

    section("MODEL 1 — PREDICTING ARTIFACTS FROM INDEPENDENT FEATURES")
    supervised(feat, label)

    section("MODEL 2 — UNSUPERVISED SAMPLING PROFILES")
    feat = unsupervised(feat)

    out = config.DATA_DIR / "hexagon_ml.csv"
    feat.to_csv(out, index=False)
    print(f"\nSaved to {out.name}")


if __name__ == "__main__":
    main()