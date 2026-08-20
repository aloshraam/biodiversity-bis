-- =============================================================================
-- Bias-Aware Urban Biodiversity Mapping — Database Schema (Week 1)
-- Target DB: PostgreSQL 16 + PostGIS 3.4
-- Study area: Dublin city centre, Ireland (~10 x 10 km bounding box)
-- All geometries use SRID 4326 (WGS84, lon/lat) for compatibility with GBIF & Leaflet.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- Extensions
-- -----------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS pg_trgm;   -- fuzzy species name search

-- -----------------------------------------------------------------------------
-- Clean slate (idempotent — safe to re-run during development)
-- Drop order respects foreign key dependencies.
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS observations CASCADE;
DROP TABLE IF EXISTS grid_cells   CASCADE;
DROP TABLE IF EXISTS habitats     CASCADE;
DROP TABLE IF EXISTS species      CASCADE;

-- =============================================================================
-- 1. SPECIES — taxonomic reference table
-- =============================================================================
-- One row per unique species observed in the study area. Populated from the
-- distinct taxonKey values in the GBIF download during the Week 2 ETL.
-- =============================================================================
CREATE TABLE species (
    id                  SERIAL       PRIMARY KEY,
    gbif_taxon_key      BIGINT       UNIQUE NOT NULL,
    scientific_name     TEXT         NOT NULL,
    common_name         TEXT,
    kingdom             TEXT,
    phylum              TEXT,
    class               TEXT,
    taxon_order         TEXT,          -- "order" is reserved in SQL
    family              TEXT,
    genus               TEXT,
    taxon_rank          TEXT,          -- SPECIES, SUBSPECIES, GENUS, etc.
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_species_kingdom        ON species (kingdom);
CREATE INDEX idx_species_class          ON species (class);
CREATE INDEX idx_species_name_trgm      ON species USING GIN (scientific_name gin_trgm_ops);

COMMENT ON TABLE  species                  IS 'Distinct taxa observed in the study area, resolved to the GBIF backbone.';
COMMENT ON COLUMN species.gbif_taxon_key   IS 'GBIF backbone taxonKey — stable, unique per accepted taxon.';
COMMENT ON COLUMN species.taxon_order      IS 'Taxonomic order (column renamed because "order" is a reserved word).';


-- =============================================================================
-- 2. HABITATS — OSM features (roads, parks, water) for spatial bias analysis
-- =============================================================================
-- Used by the confidence score to compute road-proximity ratio (score_3).
-- Loaded in Week 3 from an Overpass API GeoJSON download for the same bbox.
-- =============================================================================
CREATE TABLE habitats (
    id                  BIGSERIAL                PRIMARY KEY,
    osm_id              BIGINT,
    feature_type        TEXT                     NOT NULL,   -- 'road' | 'park' | 'water'
    osm_class           TEXT,                                -- OSM highway/landuse/natural value
    name                TEXT,
    geom                GEOMETRY(Geometry, 4326) NOT NULL,   -- mixed: LineString / Polygon
    CONSTRAINT chk_habitats_feature_type
        CHECK (feature_type IN ('road', 'park', 'water', 'other'))
);

CREATE INDEX idx_habitats_geom  ON habitats USING GIST (geom);
CREATE INDEX idx_habitats_type  ON habitats (feature_type);

COMMENT ON TABLE  habitats              IS 'OpenStreetMap features used for spatial bias signals (roads, parks, water).';
COMMENT ON COLUMN habitats.feature_type IS 'Coarse category derived from OSM tags. Roads drive the road-proximity signal in score_3.';


-- =============================================================================
-- 3. GRID_CELLS — H3 hexagonal grid (resolution 9, ~350 m flat-to-flat)
-- =============================================================================
-- Populated in Week 2 by Python: for each observation compute its H3 index,
-- then write one row per distinct hex covering any observation in the bbox.
-- Confidence score columns are populated in Week 3.
-- =============================================================================
CREATE TABLE grid_cells (
    h3_index                TEXT                      PRIMARY KEY,
    resolution              SMALLINT                  NOT NULL DEFAULT 9,
    geom                    GEOMETRY(Polygon, 4326)   NOT NULL,

    -- Aggregated observation metrics (Week 2)
    observation_count       INTEGER                   NOT NULL DEFAULT 0,
    species_count           INTEGER                   NOT NULL DEFAULT 0,
    unique_observer_count   INTEGER                   NOT NULL DEFAULT 0,
    first_observation_date  DATE,
    last_observation_date   DATE,

    -- Raw confidence signals (Week 3)
    road_proximity_ratio    NUMERIC(6,4),    -- 0..1 : fraction of observations within the
                                              -- configured road buffer distance (see
                                              -- ROAD_BUFFER_METRES in etl/config.py)
    rarefaction_slope       NUMERIC(10,6),   -- slope of cumulative unique species over time

    -- Normalised sub-scores 0..1 (Week 3)
    score_1_observers       NUMERIC(6,4),
    score_2_temporal        NUMERIC(6,4),
    score_3_roads           NUMERIC(6,4),
    score_4_rarefaction     NUMERIC(6,4),

    -- Final combined confidence score 0..1 (Week 3)
    confidence_score        NUMERIC(6,4),

    -- Adopted artifact flag (Week 4) — stratified-by-record-count rule, written
    -- by analysis/step5_residual.py, not by step3. See that file for the method.
    flagged_stratified      BOOLEAN                   DEFAULT FALSE,

    updated_at              TIMESTAMPTZ               NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_confidence_range
        CHECK (confidence_score IS NULL OR (confidence_score BETWEEN 0 AND 1))
);

CREATE INDEX idx_grid_cells_geom        ON grid_cells USING GIST (geom);
CREATE INDEX idx_grid_cells_confidence  ON grid_cells (confidence_score);
CREATE INDEX idx_grid_cells_richness    ON grid_cells (species_count);

COMMENT ON TABLE  grid_cells                 IS 'H3 resolution-9 hexagons covering the study area, with aggregated richness and confidence signals.';
COMMENT ON COLUMN grid_cells.h3_index        IS 'Uber H3 cell ID (15-char hex string). Primary key across all layers.';
COMMENT ON COLUMN grid_cells.confidence_score IS 'Final per-cell sampling confidence score = 0.25*(s1+s2+s3+s4).';


-- =============================================================================
-- 4. OBSERVATIONS — GBIF occurrence records (the atomic fact table)
-- =============================================================================
-- One row per GBIF occurrence. Loaded in Week 2 from the Dublin GBIF download.
-- h3_index is assigned at load time and links each point to a grid cell.
-- =============================================================================
CREATE TABLE observations (
    id                    BIGSERIAL                PRIMARY KEY,
    gbif_occurrence_id    BIGINT                   UNIQUE NOT NULL,
    species_id            INTEGER                  NOT NULL REFERENCES species(id) ON DELETE CASCADE,
    h3_index              TEXT                     REFERENCES grid_cells(h3_index) ON DELETE SET NULL,

    observer_id           TEXT,             -- GBIF "recordedBy" — treated as opaque identifier
    observed_at           TIMESTAMP,
    observed_on           DATE GENERATED ALWAYS AS (observed_at::date) STORED,

    geom                  GEOMETRY(Point, 4326)    NOT NULL,
    coord_uncertainty_m   NUMERIC(10,2),
    basis_of_record       TEXT,             -- HUMAN_OBSERVATION, OBSERVATION, etc.
    dataset_key           TEXT,             -- GBIF dataset UUID (iNaturalist, eBird, ...)

    created_at            TIMESTAMPTZ              NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_obs_geom        ON observations USING GIST (geom);
CREATE INDEX idx_obs_h3          ON observations (h3_index);
CREATE INDEX idx_obs_species     ON observations (species_id);
CREATE INDEX idx_obs_observer    ON observations (observer_id);
CREATE INDEX idx_obs_observed_on ON observations (observed_on);

COMMENT ON TABLE  observations                  IS 'Atomic GBIF occurrence records for the Dublin study area.';
COMMENT ON COLUMN observations.h3_index         IS 'H3 resolution-9 cell containing the point; assigned by the ETL, indexed for fast joins.';
COMMENT ON COLUMN observations.observer_id      IS 'Opaque observer identifier from GBIF recordedBy. Used to count unique observers per cell.';


-- =============================================================================
-- Week-1 smoke test — confirms PostGIS is installed and the schema is valid.
-- You should see one row with postgis_version() and 4 table names.
-- =============================================================================
DO $$
BEGIN
    RAISE NOTICE 'PostGIS version: %', PostGIS_Version();
    RAISE NOTICE 'Schema created: species, habitats, grid_cells, observations';
END $$;
