"""
main.py — the BioSignal REST API.

WHAT THIS IS
------------
A thin read-only layer over the PostGIS database. It turns hexagon rows into
GeoJSON that a map can draw, and nothing more. All the science happened in the
ETL and analysis steps; this exists so the results can be looked at.

WHY IT IS SEPARATE FROM THE PIPELINE
------------------------------------
Two reasons worth stating in Chapter 3. The API depends on the database, but
the pipeline does not depend on the API — dependencies point one way only, so
you can run the analysis with the web layer switched off entirely, and you can
swap the frontend without touching the scoring code. Second, the API is
read-only: nothing here can modify a score. That means the map cannot silently
change your results, which matters when the results are the dissertation.

RUN IT WITH:
    uvicorn backend.main:app --reload --port 8000

Then open http://localhost:8000 for the map, or
http://localhost:8000/docs for the automatically generated API documentation.
"""

import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))
import config

app = FastAPI(
    title="BioSignal API",
    description=(
        "Sampling confidence for citizen science biodiversity records, "
        "computed per H3 hexagon over Dublin."
    ),
    version="1.0.0",
)

# The React frontend will run on a different port during development, so the
# browser treats it as a different origin and blocks requests by default.
# In production the frontend is served from this same app and none of this
# applies, but permitting it here avoids a confusing wall during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

engine = config.get_engine()
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


# =============================================================================
# HEALTH AND SUMMARY
# =============================================================================
@app.get("/api/health", tags=["meta"])
def health():
    """Confirm the API is up and can reach the database."""
    try:
        with engine.begin() as conn:
            n = conn.execute(text("SELECT COUNT(*) FROM grid_cells")).scalar()
        return {"status": "ok", "hexagons": n}
    except Exception as exc:
        raise HTTPException(503, f"database unreachable: {exc}")


@app.get("/api/summary", tags=["meta"])
def summary():
    """
    Study-area totals and the quadrant breakdown.

    The quadrant split is computed here rather than read from a stored column
    so that it always reflects the current contents of the table. A cached
    figure that silently disagreed with the map would be worse than useless.
    """
    with engine.begin() as conn:
        row = conn.execute(text("""
            SELECT
                COUNT(*)                          AS hexagons,
                SUM(observation_count)            AS observations,
                MAX(species_count)                AS max_species,
                AVG(confidence_score)::numeric(6,4) AS mean_confidence,
                PERCENTILE_CONT(0.5) WITHIN GROUP (
                    ORDER BY species_count)       AS median_richness,
                PERCENTILE_CONT(0.5) WITHIN GROUP (
                    ORDER BY confidence_score)    AS median_confidence
            FROM grid_cells
            WHERE confidence_score IS NOT NULL
        """)).mappings().one()

        quads = conn.execute(text("""
            WITH m AS (
                SELECT
                    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY species_count) AS mr,
                    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY confidence_score) AS mc
                FROM grid_cells WHERE confidence_score IS NOT NULL
            )
            SELECT
                CASE
                    WHEN species_count >  m.mr AND confidence_score >  m.mc THEN 'Q1'
                    WHEN species_count >  m.mr AND confidence_score <= m.mc THEN 'Q2'
                    WHEN species_count <= m.mr AND confidence_score >  m.mc THEN 'Q3'
                    ELSE 'Q4'
                END AS quadrant,
                COUNT(*) AS n
            FROM grid_cells, m
            WHERE confidence_score IS NOT NULL
            GROUP BY 1 ORDER BY 1
        """)).mappings().all()

    return {
        "totals": dict(row),
        "quadrants": {q["quadrant"]: q["n"] for q in quads},
    }


# =============================================================================
# THE MAP LAYER
# =============================================================================
@app.get("/api/hexagons", tags=["map"])
def hexagons(
    min_observations: int = Query(1, ge=0,
        description="Hide hexagons with fewer records than this"),
    quadrant: Optional[str] = Query(None, pattern="^Q[1-4]$",
        description="Return only one quadrant"),
    flagged_only: bool = Query(False,
        description="Return only hexagons flagged by the adopted stratified "
                     "artifact-flagging rule (see analysis/step5_residual.py)"),
    limit: int = Query(5000, ge=1, le=20000),
):
    """
    Hexagons as GeoJSON, ready for a map to draw.

    ST_AsGeoJSON does the geometry conversion inside the database. Fetching
    raw geometry and converting it in Python would move considerably more data
    across the connection for no benefit.

    Coordinates are rounded to five decimal places — roughly a metre. The
    hexagons are 100m across, so further precision would only inflate the
    payload; on 2,357 cells this roughly halves the response size.
    """
    clauses = ["confidence_score IS NOT NULL", "observation_count >= :minobs"]
    params = {"minobs": min_observations, "limit": limit}

    if quadrant:
        clauses.append("""
            CASE
                WHEN species_count >  m.mr AND confidence_score >  m.mc THEN 'Q1'
                WHEN species_count >  m.mr AND confidence_score <= m.mc THEN 'Q2'
                WHEN species_count <= m.mr AND confidence_score >  m.mc THEN 'Q3'
                ELSE 'Q4'
            END = :quadrant
        """)
        params["quadrant"] = quadrant

    if flagged_only:
        clauses.append("flagged_stratified IS TRUE")

    sql = text(f"""
        WITH m AS (
            SELECT
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY species_count) AS mr,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY confidence_score) AS mc
            FROM grid_cells WHERE confidence_score IS NOT NULL
        )
        SELECT
            h3_index,
            ST_AsGeoJSON(geom, 5)::json AS geometry,
            observation_count,
            species_count,
            unique_observer_count,
            road_proximity_ratio,
            rarefaction_slope,
            score_1_observers, score_2_temporal,
            score_3_roads, score_4_rarefaction,
            confidence_score,
            flagged_stratified,
            CASE
                WHEN species_count >  m.mr AND confidence_score >  m.mc THEN 'Q1'
                WHEN species_count >  m.mr AND confidence_score <= m.mc THEN 'Q2'
                WHEN species_count <= m.mr AND confidence_score >  m.mc THEN 'Q3'
                ELSE 'Q4'
            END AS quadrant
        FROM grid_cells, m
        WHERE {' AND '.join(clauses)}
        ORDER BY observation_count DESC
        LIMIT :limit
    """)

    with engine.begin() as conn:
        rows = conn.execute(sql, params).mappings().all()

    features = []
    for r in rows:
        props = {k: v for k, v in r.items() if k != "geometry"}
        props = {k: (float(v) if hasattr(v, "quantize") else v)
                 for k, v in props.items()}
        features.append({
            "type": "Feature",
            "geometry": r["geometry"],
            "properties": props,
        })

    return {"type": "FeatureCollection", "features": features}


# =============================================================================
# PER-CELL DETAIL
# =============================================================================
@app.get("/api/hexagon/{h3_index}", tags=["map"])
def hexagon_detail(h3_index: str, top_species: int = Query(15, ge=1, le=100)):
    """
    Everything known about one hexagon, including its commonest species.

    This is what fills the panel when a user clicks a cell. Species are fetched
    only on demand rather than bundled into the map layer — including them for
    all 2,357 cells would make the map response enormous when a user will
    realistically inspect a handful.
    """
    with engine.begin() as conn:
        cell = conn.execute(text("""
            SELECT * FROM grid_cells WHERE h3_index = :h
        """), {"h": h3_index}).mappings().first()

        if not cell:
            raise HTTPException(404, f"no hexagon with index {h3_index}")

        species = conn.execute(text("""
            SELECT s.scientific_name, s.kingdom, s.class,
                   COUNT(*) AS observations
            FROM observations o
            JOIN species s ON s.id = o.species_id
            WHERE o.h3_index = :h
            GROUP BY s.scientific_name, s.kingdom, s.class
            ORDER BY observations DESC
            LIMIT :n
        """), {"h": h3_index, "n": top_species}).mappings().all()

        timeline = conn.execute(text("""
            SELECT to_char(observed_on, 'YYYY') AS year, COUNT(*) AS n
            FROM observations
            WHERE h3_index = :h AND observed_on IS NOT NULL
            GROUP BY 1 ORDER BY 1
        """), {"h": h3_index}).mappings().all()

    detail = {k: (float(v) if hasattr(v, "quantize") else v)
              for k, v in cell.items() if k != "geom"}
    return {
        "cell": detail,
        "top_species": [dict(s) for s in species],
        "observations_by_year": [dict(t) for t in timeline],
    }


# =============================================================================
# FRONTEND
# =============================================================================
@app.get("/", include_in_schema=False)
def index():
    """Serve the map."""
    page = FRONTEND / "index.html"
    if not page.exists():
        return {"message": "API is running. Frontend not found.",
                "docs": "/docs", "health": "/api/health"}
    return FileResponse(page)