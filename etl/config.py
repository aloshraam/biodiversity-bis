"""
config.py — every setting the pipeline needs, in one place.

WHY THIS FILE EXISTS
--------------------
If the bounding box were typed into four different scripts, changing the study
area would mean editing four files and probably forgetting one. Keeping the
settings in a single module means there is exactly one place to change them,
and every script is guaranteed to agree about what the study area is.

This also matters for your dissertation: an examiner asking "what exactly was
your study area?" can be pointed at this file rather than at scattered numbers.
"""

import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

# Load the .env file sitting in the project root (one level above this folder).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


# =============================================================================
# STUDY AREA
# =============================================================================
# A bounding box is just two corners of a rectangle on the map.
# These values cover Dublin city and its surroundings, including Phoenix Park,
# Dublin Zoo, Bull Island and Trinity College.
#
# IMPORTANT: these must match the filters you used on the GBIF website.
# If they don't, you'll load records from outside your stated study area, and
# your hexagon grid won't line up with your data.
MIN_LAT = 53.28
MAX_LAT = 53.42
MIN_LON = -6.40
MAX_LON = -6.15


# =============================================================================
# HEXAGON GRID
# =============================================================================
# H3 resolution 9 hexagons have an area of ~0.105 km2 and are ~350m across
# flat-to-flat (edge length is 200.8m -- edge and flat-to-flat width differ
# by a factor of sqrt(3), so quoting the wrong one understates the cell by
# almost half. Verified against our own h3 install, not the H3 docs table.)
#
# Why 9 and not 8 or 10?
#   Resolution 8 (~0.74 km2, ~920m flat-to-flat) is too coarse: a single
#     cell could contain both a well-walked path and an untouched field,
#     which averages the bias away.
#   Resolution 10 (~0.015 km2, ~130m flat-to-flat) is too fine: most cells
#     would hold zero or one observation, and you cannot compute a
#     meaningful rarefaction curve from one record.
# Resolution 9 is the compromise. If your data turns out sparse, dropping to 8
# is a legitimate change — just record that you made it, and why.
H3_RESOLUTION = 9


# =============================================================================
# ROAD PROXIMITY
# =============================================================================
# An observation is counted as "road-adjacent" if it falls within this many
# metres of any road, path or track.
#
# The literature (Geurts et al. 2023) uses a 1km buffer, but in a city
# essentially everything is within 1km of a road, so that threshold tells you
# nothing. A sweep of six distances (5/10/15/20/30/50m — see
# analysis/buffer_sweep.py, results in data/buffer_sweep.csv) showed the
# choice controls how much the indicator can actually discriminate between
# cells. At 50m, 74.4% of cells sat at the ceiling (ratio 1.0) and the
# interquartile range collapsed to 0.005 — almost no cell could be told
# apart from another. 15m gives the widest spread of any buffer tested:
# standard deviation 0.356, with 17.0% of cells at the ceiling and 13.3% at
# the floor (ratio 0.0), while staying above typical urban GPS error.
# If this value changes, rerun analysis/buffer_sweep.py and update these
# numbers rather than leaving them to describe the old value.
ROAD_BUFFER_METRES = 15


# =============================================================================
# NORMALISATION STRATEGY
# =============================================================================
# How each raw indicator is rescaled to 0-1 before the indicators are combined.
#
#   "minmax"  (value - min) / (max - min)
#   "rank"    percentile rank among all populated hexagons
#
# This defaulted to "minmax" originally. Diagnostic analysis showed that choice
# was untenable for this data: observer count has a median of 5 and a maximum
# of 1,983, a skew of 23.7. Under min-max the median normalised value was
# 0.003, so the indicator was effectively absent from the composite — removing
# it entirely changed the flagged set by nothing at all.
#
# Rank normalisation spreads values evenly regardless of outliers. Its cost is
# that it discards the magnitude of differences: a hexagon with 800 observers
# and one with 90 land on adjacent ranks. That is a real trade-off, and it is
# arguably the right one here, because the confidence score is a comparative
# statement — "better sampled than most of this city" — rather than an
# absolute measure of effort.
#
# Keeping this configurable means the comparison between the two is part of
# the sensitivity analysis rather than a decision buried in the code.
NORMALISATION = "rank"


# =============================================================================
# CONFIDENCE SCORE WEIGHTS
# =============================================================================
# The four indicators are combined as a weighted sum. Equal weights are the
# default because no published work establishes that one matters more than
# another.
#
# These live here rather than inside the scoring code on purpose: your
# sensitivity analysis works by swapping this dictionary for a different one.
# That is what lets you say the analysis is a configuration change rather than
# a code change — which is the software engineering point your supervisor's
# feedback is driving at.
DEFAULT_WEIGHTS = {
    "observers":   0.25,
    "temporal":    0.25,
    "roads":       0.25,
    "rarefaction": 0.25,
}

# Alternative weightings used in the sensitivity analysis (Chapter 4).
ALTERNATIVE_WEIGHTS = {
    "observer_heavy":    {"observers": 0.40, "temporal": 0.20, "roads": 0.20, "rarefaction": 0.20},
    "spatial_heavy":     {"observers": 0.20, "temporal": 0.20, "roads": 0.40, "rarefaction": 0.20},
    "effort_pair":       {"observers": 0.30, "temporal": 0.30, "roads": 0.20, "rarefaction": 0.20},
    "coverage_pair":     {"observers": 0.20, "temporal": 0.20, "roads": 0.30, "rarefaction": 0.30},
}


# =============================================================================
# FILE PATHS
# =============================================================================
DATA_DIR = PROJECT_ROOT / "data"

# Put your GBIF download here and make sure the name matches.
# GBIF's "Simple CSV" download is actually TAB-separated despite the name,
# and usually arrives as a .csv inside a .zip.
GBIF_CSV = DATA_DIR / "gbif_dublin.csv"

# The road data is downloaded automatically by step2; this is where it lands.
ROADS_GEOJSON = DATA_DIR / "osm_roads.geojson"


# =============================================================================
# DATABASE CONNECTION
# =============================================================================
# Reads from your .env file. Falls back to sensible defaults so the scripts
# still run if you haven't set everything.
DB_USER = os.getenv("POSTGRES_USER", "biosignal")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "changeme")
DB_NAME = os.getenv("POSTGRES_DB", "biodiversity")
DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")

# The username and password are percent-encoded before being placed in the URL.
# A database URL uses '@' to separate credentials from the host, so a password
# containing '@' (or ':', '/', '#') silently breaks the parsing — the driver
# reads part of the password as the hostname and reports a confusing DNS error
# rather than an authentication one. quote_plus escapes those characters.
_user = quote_plus(DB_USER)
_password = quote_plus(DB_PASSWORD)

DB_URL = f"postgresql+psycopg2://{_user}:{_password}@{DB_HOST}:{DB_PORT}/{DB_NAME}"


def get_engine():
    """Return a SQLAlchemy engine connected to the PostGIS database."""
    from sqlalchemy import create_engine
    return create_engine(DB_URL, future=True)


# =============================================================================
# H3 COMPATIBILITY
# =============================================================================
# The h3 library renamed most of its functions in version 4. These two helpers
# work with either version, so the pipeline doesn't break depending on which
# one pip happens to install.
def latlng_to_cell(lat, lon, resolution=H3_RESOLUTION):
    """Return the H3 cell index containing a given latitude/longitude."""
    import h3
    if hasattr(h3, "latlng_to_cell"):        # h3 v4
        return h3.latlng_to_cell(lat, lon, resolution)
    return h3.geo_to_h3(lat, lon, resolution)  # h3 v3


def cell_to_polygon_coords(cell):
    """
    Return the hexagon's corners as a list of (lon, lat) pairs.

    Note the order: H3 gives you (lat, lon), but geometry libraries and
    GeoJSON expect (lon, lat). Getting this backwards puts Dublin in the
    Indian Ocean, which is a classic and very confusing bug.
    """
    import h3
    if hasattr(h3, "cell_to_boundary"):      # h3 v4
        boundary = h3.cell_to_boundary(cell)
    else:                                    # h3 v3
        boundary = h3.h3_to_geo_boundary(cell)
    return [(lon, lat) for lat, lon in boundary]