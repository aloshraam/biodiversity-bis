"""
buffer_sweep.py — choose the road-proximity buffer with evidence, not a guess.

WHY THIS EXISTS
---------------
The road indicator was originally set to 50 metres, reasoning that this is
roughly "close enough to have seen it from the path". Diagnostics showed that
74% of hexagons then score exactly 1.000 — in a dense city almost every point
is within 50m of something tagged as a highway, pavements included. An
indicator where three-quarters of cases are identical cannot separate them.

Rather than substituting another guess, this script computes the indicator at
several buffer distances and reports how well each one discriminates. The
chosen value is then defensible in a viva: it was selected because it spread
the data, and here is the table showing that.

The measure of "discriminates well" used here is the standard deviation of the
ratio across hexagons, together with the proportion of cells stuck at the
ceiling. A good indicator has a wide spread and few cells pinned at 1.0.

RUN IT WITH:
    python analysis/buffer_sweep.py

Takes roughly a minute per buffer distance.
"""

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))
import config

BUFFERS = [5, 10, 15, 20, 30, 50]


def ratio_at(engine, metres):
    """Compute the road-proximity ratio for every hexagon at a given buffer."""
    sql = text(f"""
        SELECT
            o.h3_index,
            COUNT(*) AS total_obs,
            COUNT(*) FILTER (
                WHERE EXISTS (
                    SELECT 1 FROM habitats h
                    WHERE h.feature_type = 'road'
                      AND ST_DWithin(o.geom::geography, h.geom::geography, {metres})
                )
            ) AS near_road
        FROM observations o
        WHERE o.h3_index IS NOT NULL
        GROUP BY o.h3_index
    """)
    with engine.begin() as conn:
        df = pd.read_sql(sql, conn)
    df["ratio"] = df["near_road"] / df["total_obs"]
    return df[["h3_index", "ratio"]]


def main():
    engine = config.get_engine()

    print(f"Testing buffers: {BUFFERS} metres")
    print("Each one re-queries every observation, so this takes a few minutes.\n")

    rows = []
    for m in BUFFERS:
        print(f"  {m:>3}m ...", end="", flush=True)
        r = ratio_at(engine, m)["ratio"]
        rows.append({
            "buffer_m": m,
            "mean": r.mean(),
            "std_dev": r.std(),
            "at_ceiling": (r >= 0.999).mean(),
            "at_floor": (r <= 0.001).mean(),
            "iqr": r.quantile(0.75) - r.quantile(0.25),
        })
        print(f" mean {r.mean():.3f}, sd {r.std():.3f}, "
              f"{(r >= 0.999).mean():.1%} at ceiling")

    res = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(res.round(3).to_string(index=False))

    best = res.loc[res["std_dev"].idxmax()]
    print(f"\nWidest spread at {best['buffer_m']:.0f}m "
          f"(sd {best['std_dev']:.3f}, {best['at_ceiling']:.1%} at ceiling)")

    out = config.DATA_DIR / "buffer_sweep.csv"
    res.to_csv(out, index=False)
    print(f"\nSaved to {out.name} — this table belongs in your appendix.")


if __name__ == "__main__":
    main()
