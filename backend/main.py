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
from datetime import date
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


@app.get("/api/taxa", tags=["meta"])
def taxa():
    """
    Distinct kingdoms and classes present in the data, each with a record
    count, so the frontend can populate its filter dropdowns from what the
    database actually contains rather than a hardcoded list that could drift
    out of sync with it.

    Classes are returned alongside their kingdom so the frontend can narrow
    the class dropdown to whichever kingdom is selected.
    """
    with engine.begin() as conn:
        kingdoms = conn.execute(text("""
            SELECT s.kingdom, COUNT(*) AS records
            FROM observations o
            JOIN species s ON s.id = o.species_id
            WHERE s.kingdom IS NOT NULL
            GROUP BY s.kingdom
            ORDER BY records DESC
        """)).mappings().all()

        classes = conn.execute(text("""
            SELECT s.kingdom, s.class, COUNT(*) AS records
            FROM observations o
            JOIN species s ON s.id = o.species_id
            WHERE s.class IS NOT NULL
            GROUP BY s.kingdom, s.class
            ORDER BY records DESC
        """)).mappings().all()

    return {
        "kingdoms": [dict(k) for k in kingdoms],
        "classes": [dict(c) for c in classes],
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
    kingdom: Optional[str] = Query(None,
        description="Recompute species_count live, restricted to this kingdom"),
    taxon_class: Optional[str] = Query(None,
        description="Recompute species_count live, restricted to this taxonomic class"),
    year_from: Optional[int] = Query(None, ge=1800,
        description="Recompute species_count live, from this year onward"),
    year_to: Optional[int] = Query(None, ge=1800,
        description="Recompute species_count live, up to and including this year"),
    limit: int = Query(5000, ge=1, le=20000),
):
    """
    Hexagons as GeoJSON, ready for a map to draw.

    ST_AsGeoJSON does the geometry conversion inside the database. Fetching
    raw geometry and converting it in Python would move considerably more data
    across the connection for no benefit.

    Coordinates are rounded to five decimal places — roughly a metre. The
    hexagons are ~350m across (flat-to-flat), so further precision would only inflate the
    payload; on 2,350 cells this roughly halves the response size.

    DESIGN DECISION — kingdom, taxon_class, year_from and year_to filter the
    RICHNESS layer only. When any is supplied, species_count is recomputed
    live from observations actually matching the filter (a genuine richness
    count for that subset). confidence_score, quadrant and flagged_stratified
    are NOT recomputed — they describe how much sampling effort stands behind
    a cell, and that does not change because the caller is looking at a
    subset of taxa or years. The response's "filtered" field tells the
    caller whether species_count reflects a filter or the whole dataset; the
    frontend uses it to warn when a filter is active but the visible layer
    doesn't respond to it.

    When no filter is supplied, this reads straight from the precomputed
    grid_cells columns — the same fast path this endpoint always used.
    """
    if year_from is not None and year_to is not None and year_from > year_to:
        raise HTTPException(400,
            f"year_from ({year_from}) must not be after year_to ({year_to})")

    filtered = any([kingdom, taxon_class, year_from is not None, year_to is not None])

    clauses = ["confidence_score IS NOT NULL", "observation_count >= :minobs"]
    params = {"minobs": min_observations, "limit": limit}

    if quadrant:
        clauses.append("""
            CASE
                WHEN grid_cells.species_count >  m.mr AND confidence_score >  m.mc THEN 'Q1'
                WHEN grid_cells.species_count >  m.mr AND confidence_score <= m.mc THEN 'Q2'
                WHEN grid_cells.species_count <= m.mr AND confidence_score >  m.mc THEN 'Q3'
                ELSE 'Q4'
            END = :quadrant
        """)
        params["quadrant"] = quadrant

    if flagged_only:
        clauses.append("flagged_stratified IS TRUE")

    richness_cte = ""
    richness_join = ""
    species_count_col = "grid_cells.species_count"

    if filtered:
        obs_clauses = ["o.h3_index IS NOT NULL"]
        if kingdom:
            obs_clauses.append("s.kingdom = :kingdom")
            params["kingdom"] = kingdom
        if taxon_class:
            obs_clauses.append("s.class = :taxon_class")
            params["taxon_class"] = taxon_class
        if year_from is not None:
            obs_clauses.append("o.observed_on >= :year_from_date")
            params["year_from_date"] = date(year_from, 1, 1)
        if year_to is not None:
            obs_clauses.append("o.observed_on <= :year_to_date")
            params["year_to_date"] = date(year_to, 12, 31)

        # Date-range comparisons rather than EXTRACT(YEAR FROM ...) so this
        # can use idx_obs_observed_on instead of scanning every row.
        richness_cte = f""",
        filtered_richness AS (
            SELECT o.h3_index, COUNT(DISTINCT o.species_id) AS species_count
            FROM observations o
            JOIN species s ON s.id = o.species_id
            WHERE {' AND '.join(obs_clauses)}
            GROUP BY o.h3_index
        )"""
        richness_join = "LEFT JOIN filtered_richness fr ON fr.h3_index = grid_cells.h3_index"
        species_count_col = "COALESCE(fr.species_count, 0)"

    sql = text(f"""
        WITH m AS (
            SELECT
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY species_count) AS mr,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY confidence_score) AS mc
            FROM grid_cells WHERE confidence_score IS NOT NULL
        ){richness_cte}
        SELECT
            grid_cells.h3_index,
            ST_AsGeoJSON(grid_cells.geom, 5)::json AS geometry,
            observation_count,
            {species_count_col} AS species_count,
            unique_observer_count,
            road_proximity_ratio,
            rarefaction_slope,
            score_1_observers, score_2_temporal,
            score_3_roads, score_4_rarefaction,
            confidence_score,
            flagged_stratified,
            CASE
                WHEN grid_cells.species_count >  m.mr AND confidence_score >  m.mc THEN 'Q1'
                WHEN grid_cells.species_count >  m.mr AND confidence_score <= m.mc THEN 'Q2'
                WHEN grid_cells.species_count <= m.mr AND confidence_score >  m.mc THEN 'Q3'
                ELSE 'Q4'
            END AS quadrant
        FROM grid_cells
        CROSS JOIN m
        {richness_join}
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

    return {"type": "FeatureCollection", "features": features, "filtered": filtered}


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