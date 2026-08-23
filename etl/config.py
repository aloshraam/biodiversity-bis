"""config.py — shared settings for the pipeline."""

import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


# Study area bounding box (Dublin). Must match the GBIF download filters,
# or the loaded records won't line up with the hexagon grid.
MIN_LAT = 53.28
MAX_LAT = 53.42
MIN_LON = -6.40
MAX_LON = -6.15


# H3 resolution 9: ~0.105 km2, ~350m flat-to-flat (edge 200.8m). Res 8
# (~920m) mixes well-walked and untouched ground in one cell; res 10
# (~130m) leaves most cells with 0-1 observations.
H3_RESOLUTION = 9


# Distance (metres) within which an observation counts as road-adjacent.
# Chosen by sweeping 5/10/15/20/30/50m (analysis/buffer_sweep.py,
# data/buffer_sweep.csv): 50m saturates 74% of cells at ratio 1.0; 15m
# gives the widest spread (sd 0.356) while staying above typical GPS error.
# If this changes, rerun buffer_sweep.py and update the numbers above.
ROAD_BUFFER_METRES = 15


# How each raw indicator is rescaled to 0-1: "minmax" or "rank".
# minmax collapses observer_count (skew 23.7, median 5, max 1983) to
# near-zero for most cells, so rank is the default.
NORMALISATION = "rank"


# Weights for the composite score. Equal by default; alternatives below
# are swapped in for the sensitivity analysis.
DEFAULT_WEIGHTS = {
    "observers":   0.25,
    "temporal":    0.25,
    "roads":       0.25,
    "rarefaction": 0.25,
}

ALTERNATIVE_WEIGHTS = {
    "observer_heavy":    {"observers": 0.40, "temporal": 0.20, "roads": 0.20, "rarefaction": 0.20},
    "spatial_heavy":     {"observers": 0.20, "temporal": 0.20, "roads": 0.40, "rarefaction": 0.20},
    "effort_pair":       {"observers": 0.30, "temporal": 0.30, "roads": 0.20, "rarefaction": 0.20},
    "coverage_pair":     {"observers": 0.20, "temporal": 0.20, "roads": 0.30, "rarefaction": 0.30},
}


DATA_DIR = PROJECT_ROOT / "data"
GBIF_CSV = DATA_DIR / "gbif_dublin.csv"   # tab-separated despite the extension
ROADS_GEOJSON = DATA_DIR / "osm_roads.geojson"


DB_USER = os.getenv("POSTGRES_USER", "biosignal")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "changeme")
DB_NAME = os.getenv("POSTGRES_DB", "biodiversity")
DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")

# quote_plus escapes '@' etc. in credentials so a special character
# doesn't get parsed as part of the URL structure.
_user = quote_plus(DB_USER)
_password = quote_plus(DB_PASSWORD)

DB_URL = f"postgresql+psycopg2://{_user}:{_password}@{DB_HOST}:{DB_PORT}/{DB_NAME}"


def get_engine():
    """Return a SQLAlchemy engine connected to the PostGIS database."""
    from sqlalchemy import create_engine
    return create_engine(DB_URL, future=True)


# The h3 library renamed these functions in v4; support both.
def latlng_to_cell(lat, lon, resolution=H3_RESOLUTION):
    """Return the H3 cell index containing a given latitude/longitude."""
    import h3
    if hasattr(h3, "latlng_to_cell"):
        return h3.latlng_to_cell(lat, lon, resolution)
    return h3.geo_to_h3(lat, lon, resolution)


def cell_to_polygon_coords(cell):
    """Return the hexagon's corners as (lon, lat) pairs."""
    import h3
    if hasattr(h3, "cell_to_boundary"):
        boundary = h3.cell_to_boundary(cell)
    else:
        boundary = h3.h3_to_geo_boundary(cell)
    return [(lon, lat) for lat, lon in boundary]   # h3 gives (lat, lon)
