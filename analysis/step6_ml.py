"""
step6_ml.py — machine learning component.

Not predicting confidence_score from the four indicators — it's defined
as a weighted sum of them, so that would just be learning arithmetic.
Two non-circular tasks instead:

  Model 1 (supervised): predict artifact-flag membership from features the
      score never saw (record count, road density, distance from centre).
  Model 2 (unsupervised): cluster hexagons on sampling characteristics with
      no artifact labels at all, to see if distinct profiles emerge.

Run with: python analysis/step6_ml.py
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


def build_features(engine, df):
    """
    Predictors the confidence score didn't use — using one would make any
    test of the score circular.

    road_length_m   total road length inside the hexagon (terrain, not
                    where observations actually landed)
    road_count      number of road segments intersecting the cell
    dist_centre_km  distance from Dublin city centre
    obs_count       raw record count, included deliberately as a check on
                    whether the flag mostly tracks sampling volume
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

    centre_lat, centre_lon = 53.3446, -6.2601   # roughly College Green
    feat["dist_centre_km"] = np.sqrt(
        ((feat["lat"] - centre_lat) * 111.0) ** 2
        + ((feat["lon"] - centre_lon) * 111.0 * np.cos(np.radians(centre_lat))) ** 2
    )

    feat["road_length_m"] = feat["road_length_m"].fillna(0)
    feat["road_count"] = feat["road_count"].fillna(0)
    print(f"  built for {len(feat):,} hexagons")
    return feat


def supervised(feat, label_col):
    """
    Random Forest predicting artifact membership from independent features,
    cross-validated (a single split on 2,350 rows would be too noisy).
    Balanced accuracy is reported alongside plain accuracy since the
    classes are imbalanced (~1 in 10 flagged, so "always predict no" scores
    ~90% on plain accuracy alone).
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
        class_weight="balanced",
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

    model.fit(X, y)
    imp = (pd.DataFrame({"feature": features,
                         "importance": model.feature_importances_})
           .sort_values("importance", ascending=False))
    print("\nFeature importance:")
    print(imp.round(3).to_string(index=False))
    return imp


def unsupervised(feat, k_range=range(2, 7)):
    """Cluster hexagons on sampling characteristics with no labels. k chosen
    by silhouette score (>0.5 strong, 0.25-0.5 moderate, <0.25 weak)."""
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
