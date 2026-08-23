-- BioSignal database schema.
-- PostgreSQL 16 + PostGIS 3.4. SRID 4326 (WGS84) throughout.
-- Study area: Dublin city centre, Ireland (~10 x 10 km bounding box).

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS pg_trgm;   -- fuzzy species name search

-- Idempotent: safe to re-run.
DROP TABLE IF EXISTS observations CASCADE;
DROP TABLE IF EXISTS grid_cells   CASCADE;
DROP TABLE IF EXISTS habitats     CASCADE;
DROP TABLE IF EXISTS species      CASCADE;


-- SPECIES — one row per distinct taxon, from GBIF's speciesKey.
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


-- HABITATS — OSM features (roads, parks, water) for the bias indicators.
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


-- GRID_CELLS — H3 hexagonal grid (resolution 9, ~350 m flat-to-flat).
-- One row per hexagon that contains at least one observation.
CREATE TABLE grid_cells (
    h3_index                TEXT                      PRIMARY KEY,
    resolution              SMALLINT                  NOT NULL DEFAULT 9,
    geom                    GEOMETRY(Polygon, 4326)   NOT NULL,

    observation_count       INTEGER                   NOT NULL DEFAULT 0,
    species_count           INTEGER                   NOT NULL DEFAULT 0,
    unique_observer_count   INTEGER                   NOT NULL DEFAULT 0,
    first_observation_date  DATE,
    last_observation_date   DATE,

    road_proximity_ratio    NUMERIC(6,4),    -- 0..1 : fraction of observations within the
                                              -- configured road buffer distance (see
                                              -- ROAD_BUFFER_METRES in etl/config.py)
    rarefaction_slope       NUMERIC(10,6),   -- slope of cumulative unique species over time

    score_1_observers       NUMERIC(6,4),
    score_2_temporal        NUMERIC(6,4),
    score_3_roads           NUMERIC(6,4),
    score_4_rarefaction     NUMERIC(6,4),

    confidence_score        NUMERIC(6,4),    -- 0.25*(s1+s2+s3+s4)

    -- Adopted artifact flag, written by analysis/step5_residual.py (not step3).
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


-- OBSERVATIONS — one row per GBIF occurrence.
CREATE TABLE observations (
    id                    BIGSERIAL                PRIMARY KEY,
    gbif_occurrence_id    BIGINT                   UNIQUE NOT NULL,
    species_id            INTEGER                  NOT NULL REFERENCES species(id) ON DELETE CASCADE,
    h3_index              TEXT                     REFERENCES grid_cells(h3_index) ON DELETE SET NULL,

    observer_id           TEXT,             -- GBIF "recordedBy" — opaque identifier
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


-- Smoke test: confirms PostGIS is installed and the schema is valid.
DO $$
BEGIN
    RAISE NOTICE 'PostGIS version: %', PostGIS_Version();
    RAISE NOTICE 'Schema created: species, habitats, grid_cells, observations';
END $$;
