"""
main.py — the BioSignal REST API.

A thin read-only layer over PostGIS: turns hexagon rows into GeoJSON for
the map. Read-only and one-directional (API depends on the pipeline, not
the other way round) so the map can never change a score.

Run with:
    uvicorn backend.main:app --reload --port 8000

Then open http://localhost:8000 for the map, or
http://localhost:8000/docs for the API documentation.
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

# Allows a frontend running on a different port (e.g. during development)
# to call this API; harmless once frontend and API are served together.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

engine = config.get_engine()
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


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
    """Study-area totals and the quadrant breakdown, computed live so it
    can't drift out of sync with the map."""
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
    """Distinct kingdoms and classes present in the data, with record
    counts, so the frontend can populate its filter dropdowns from what's
    actually there. Classes carry their kingdom so the class dropdown can
    be narrowed to the selected one."""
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

    Coordinates are rounded to five decimal places (~1m) — the hexagons
    are ~350m across flat-to-flat, so more precision only inflates the
    payload.

    DESIGN DECISION — kingdom, taxon_class, year_from and year_to filter
    the RICHNESS layer only. species_count is recomputed live from
    observations matching the filter when any of these are set;
    confidence_score, quadrant and flagged_stratified are never
    recomputed, since they describe sampling effort, not which taxa are
    being looked at. The "filtered" field on the response tells the
    caller whether species_count reflects a filter or the whole dataset.
    With no filter, this reads straight from the precomputed grid_cells
    columns, same as before filtering existed.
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

        # Date-range comparisons (not EXTRACT(YEAR FROM ...)) so this can
        # use idx_obs_observed_on instead of scanning every row.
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


@app.get("/api/hexagon/{h3_index}", tags=["map"])
def hexagon_detail(h3_index: str, top_species: int = Query(15, ge=1, le=100)):
    """Everything known about one hexagon, including its commonest
    species. Species are fetched on demand rather than bundled into the
    map layer, which would bloat the response for cells nobody clicks."""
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


@app.get("/", include_in_schema=False)
def index():
    """Serve the map."""
    page = FRONTEND / "index.html"
    if not page.exists():
        return {"message": "API is running. Frontend not found.",
                "docs": "/docs", "health": "/api/health"}
    return FileResponse(page)
