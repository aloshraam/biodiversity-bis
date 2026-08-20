# BioSignal

[![Tests](https://github.com/aloshraam/biodiversity-bis/actions/workflows/tests.yml/badge.svg)](https://github.com/aloshraam/biodiversity-bis/actions/workflows/tests.yml)

BioSignal is a spatial information system for quantifying sampling confidence
in citizen science biodiversity data. Citizen science records (iNaturalist,
via GBIF) are spatially biased — people record species where they can walk —
so maps built from raw records show "hotspots" that are often just
well-trafficked places rather than genuinely biodiverse ones. BioSignal
ingests GBIF records, overlays an H3 hexagonal grid, and computes a per-cell
**Sampling Confidence Score** from four sampling-effort indicators (observer
count, temporal spread, road-proximity ratio, rarefaction slope), flagging
cells with high apparent richness but low confidence as likely sampling
artifacts rather than real biodiversity hotspots.

This is an MSc dissertation project (Computer Science, Software Engineering)
at Maynooth University.

## Data

- **Study area:** Dublin, Ireland (lat 53.28–53.42, lon −6.40 to −6.15)
- **Sources:** species occurrence records from [GBIF](https://www.gbif.org/)
  (originating in iNaturalist), road/path geometry from OpenStreetMap via the
  [Overpass API](https://overpass-api.de/)
- **Current scale:** 368,398 retained observations, 3,697 species, 2,350
  hexagons at H3 resolution 9 (~350m flat-to-flat, ~0.105 km2 each)

## Prerequisites

- Docker Desktop
- Python 3.12
- On this machine, bare `pip` resolves to a different Python install than
  `python` does — always use `python -m pip`, never `pip` directly.

## Setup

```bash
cp .env.example .env        # fill in your own DB credentials
docker compose up -d        # starts PostGIS + pgAdmin
python -m pip install -r requirements.txt
```

`.env` sets `POSTGRES_PORT=15432` rather than the default 5432, because a
native PostgreSQL install already occupies 5432 (and 5433) on this machine —
the container is mapped to 15432 to avoid the conflict.

## Running the pipeline

Put your GBIF download at `data/gbif_dublin.csv`, then run in order:

```bash
python etl/step1_load_gbif.py       # load + clean GBIF records, assign hexagons
python etl/step2_fetch_roads.py     # download OSM road/path data
python etl/step3_indicators.py      # compute the four indicators + confidence score
python analysis/step4_analysis.py   # correlations, sensitivity, ablation, baseline, permutation test
python analysis/step5_residual.py   # stratified artifact-flagging rule
python analysis/step6_ml.py         # Random Forest + K-Means

uvicorn backend.main:app --reload --port 8000   # then http://localhost:8000
```

Each step depends on the one before it, so run them in order the first time.

## Tests

```bash
pytest tests/ -v
```

70 tests currently pass, covering the scoring logic (`etl/step3_indicators.py`)
and the GBIF date-parsing logic (`etl/step1_load_gbif.py`). For a coverage
report:

```bash
pytest tests/ --cov=etl --cov-report=term-missing
```

## Repository map

| Path | Contents |
|---|---|
| `etl/` | Data loading and cleaning: GBIF ingest, road fetch, indicator/score computation, shared config |
| `analysis/` | Statistical evaluation of the score: correlations, sensitivity, ablation, baseline comparison, flagging rules, ML |
| `backend/` | FastAPI service exposing the scored hexagons |
| `frontend/` | Leaflet web map (plain HTML/JS, no build step) |
| `database/` | PostGIS schema (`init.sql`) |
| `tests/` | Automated tests for the ETL and scoring modules |

For a full step-by-step walkthrough with explanations, see [GUIDE.md](GUIDE.md).
