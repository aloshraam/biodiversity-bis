"""
step1_load_gbif.py — read the GBIF file, clean it, and load it into PostGIS.

WHAT THIS SCRIPT DOES
---------------------
1. Reads your GBIF download.
2. Throws away records that can't be used, and reports how many and why.
3. Works out which hexagon each remaining observation falls in.
4. Writes three tables: species, grid_cells, observations.

WHY IT MATTERS TO THE DISSERTATION
----------------------------------
The counts printed at the end belong in Appendix B ("records before and after
each cleaning rule"). Examiners ask how much data you discarded and on what
grounds. Guessing afterwards is not an option, so this script records it.

RUN IT WITH:
    python etl/step1_load_gbif.py
"""

import sys
import pandas as pd
from sqlalchemy import text

import config


# =============================================================================
# STEP 1a — READ THE FILE
# =============================================================================
def read_gbif():
    """
    Load the GBIF export into a pandas DataFrame.

    GBIF's "Simple CSV" is tab-separated, not comma-separated, despite the
    file extension. Trying to read it with the default comma separator gives
    you one giant column and a lot of confusion, so we try tab first and fall
    back to comma if that produces nonsense.
    """
    if not config.GBIF_CSV.exists():
        sys.exit(
            f"\nCould not find {config.GBIF_CSV}\n"
            f"Put your GBIF download there and name it 'gbif_dublin.csv',\n"
            f"or change GBIF_CSV in etl/config.py to match your filename.\n"
        )

    print(f"Reading {config.GBIF_CSV.name} ...")

    df = pd.read_csv(
        config.GBIF_CSV,
        sep="\t",
        low_memory=False,
        on_bad_lines="skip",   # a handful of malformed rows shouldn't stop the run
    )

    # If we only got one column, the file was comma-separated after all.
    if df.shape[1] == 1:
        print("  (file looked comma-separated, re-reading)")
        df = pd.read_csv(config.GBIF_CSV, sep=",", low_memory=False,
                         on_bad_lines="skip")

    print(f"  {len(df):,} rows, {df.shape[1]} columns")
    return df

# =============================================================================
# DATE PARSING
# =============================================================================


def parse_event_dates(df):
    """
    Turn GBIF's eventDate column into real dates, robustly.

    GBIF's eventDate is not one format. A single download can contain:
        2020-05-14                  a plain date
        2020-05-14T09:32:00         a timestamp
        2020-05-14T09:32:00+01:00   a timestamp with an offset
        2020-05-14/2020-05-16       an interval
        1998                        year only, for older museum records
        1998/1999                   a year-range interval

    pandas 2.x infers a single format from the first non-null value and coerces
    everything else to NaT. With errors="coerce" that happens silently. On this
    dataset it discarded 99% of rows.

    Layered strategy:
      1. For intervals, keep the start date.
      2. Parse with format="mixed" so each value is handled on its own terms.
      3. For anything still unparsed, rebuild from GBIF's year/month columns.

    Day is set to 1 when rebuilding, which is safe because the temporal
    indicator counts distinct year-months. Records with a year but no month are
    still rejected — assigning an arbitrary month would fabricate seasonal
    coverage that was never observed. This applies even when the bare year
    sits directly in eventDate itself (e.g. "1998"), or is what's left after
    splitting a year-range interval (e.g. "1998/1999" -> "1998"): pandas'
    format="mixed" would otherwise fabricate a January 1st on its own, so
    these are routed through the same rebuild step as any other unresolved
    value and rejected unless year/month columns supply a real month.

    Returns
    -------
    parsed : pd.Series of parsed timestamps, NaT where unusable.
    too_coarse : pd.Series[bool], True for rows that ended up NaT specifically
        because a year was known — from eventDate itself or from the year
        column — but no valid month was available. This is a distinct GBIF
        data-quality signature ("we know the year, not the month") from
        having no date information at all, so clean() reports it separately.
    """
    raw = df["eventDate"].astype("string")
    raw = raw.str.split("/").str[0].str.strip()

    parsed = pd.to_datetime(raw, format="mixed", errors="coerce", utc=True)
    parsed = parsed.dt.tz_localize(None).copy()

    # A bare year like "1998" — whether written directly, or left over after
    # splitting a year-range interval like "1998/1999" — parses under
    # format="mixed" as 1998-01-01. Route these through the year/month
    # rebuild below instead of accepting a fabricated January here.
    bare_year = raw.str.fullmatch(r"\d{4}").astype("boolean").fillna(False)
    parsed[bare_year] = pd.NaT

    unresolved = parsed.isna()
    year_known = bare_year.copy()
    month_ok = pd.Series(False, index=df.index)

    if {"year", "month"} <= set(df.columns):
        year = pd.to_numeric(df["year"], errors="coerce")
        month = pd.to_numeric(df["month"], errors="coerce")
        year_known |= year.notna()
        month_ok = month.between(1, 12)

        usable = unresolved & year.notna() & month_ok
        if usable.any():
            rebuilt = pd.to_datetime(
                {
                    "year": year[usable].astype(int),
                    "month": month[usable].astype(int),
                    "day": 1,
                },
                errors="coerce",
            )
            parsed.loc[rebuilt.index] = rebuilt.to_numpy()
            print(f"  recovered {usable.sum():,} dates from year/month columns")

    too_coarse = parsed.isna() & year_known & ~month_ok
    return parsed, too_coarse

# =============================================================================
# STEP 1b — CLEAN
# =============================================================================


def clean(df):
    """
    Remove records that cannot support the analysis, counting each exclusion.

    Every rule here has a reason, and each reason is something you can say out
    loud in a viva:

      No coordinates      -> cannot be placed in a hexagon at all.
      Outside the bbox    -> not in the study area; GBIF sometimes returns
                             a slightly wider set than you asked for.
      No species-level ID -> a record identified only to family tells you
                             nothing about species richness.
      No date             -> the temporal spread indicator needs a date.
      Absence records     -> "this species was NOT here" is a different kind
                             of statement and would corrupt a richness count.

    Note what is NOT excluded: records with high coordinate uncertainty are
    kept. That is a deliberate choice worth defending — uncertainty is itself
    a form of unreliability, and dropping those records would hide exactly the
    kind of data weakness this project exists to measure.
    """
    log = []           # (rule, rows removed, rows remaining)
    start = len(df)

    def drop(mask, label):
        """Apply a keep-mask and record how many rows it removed."""
        nonlocal df
        before = len(df)
        df = df[mask].copy()
        log.append((label, before - len(df), len(df)))

    # --- required columns -----------------------------------------------
    # Different GBIF exports vary slightly, so check before relying on them.
    required = ["decimalLatitude", "decimalLongitude", "speciesKey", "eventDate"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        sys.exit(
            f"\nYour file is missing these expected columns: {missing}\n"
            f"Columns present: {list(df.columns)[:25]} ...\n"
            f"You may have downloaded a format other than 'Simple CSV'.\n"
        )

    # --- coordinates present --------------------------------------------
    drop(df["decimalLatitude"].notna() & df["decimalLongitude"].notna(),
         "missing coordinates")

    # --- inside the study area ------------------------------------------
    drop(
        df["decimalLatitude"].between(config.MIN_LAT, config.MAX_LAT)
        & df["decimalLongitude"].between(config.MIN_LON, config.MAX_LON),
        "outside study-area bounding box",
    )

    # --- identified to species ------------------------------------------
    drop(df["speciesKey"].notna(), "not identified to species level")

    # --- has a usable date ----------------------------------------------
    df["event_date"], too_coarse = parse_event_dates(df)
    drop(~too_coarse, "date known only to year (no usable month)")
    drop(df["event_date"].notna(), "missing or unparseable date")

    # --- presence records only ------------------------------------------
    if "occurrenceStatus" in df.columns:
        drop(df["occurrenceStatus"].fillna("PRESENT").str.upper() == "PRESENT",
             "absence records")

    # --- de-duplicate ----------------------------------------------------
    if "gbifID" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset="gbifID").copy()
        log.append(("duplicate gbifID", before - len(df), len(df)))

    # --- report -----------------------------------------------------------
    print("\nCleaning summary")
    print("-" * 58)
    print(f"{'starting records':<38}{start:>10,}")
    for label, removed, remaining in log:
        print(f"  - {label:<34}{removed:>10,}")
    print("-" * 58)
    print(f"{'records retained':<38}{len(df):>10,}")
    if start:
        print(f"{'retention rate':<38}{len(df) / start:>9.1%}")

    if len(df) == 0:
        sys.exit("\nNo records survived cleaning. Check your bounding box "
                 "in etl/config.py against the filters you used on GBIF.")

    return df


# =============================================================================
# STEP 1c — ASSIGN EACH OBSERVATION TO A HEXAGON
# =============================================================================
def assign_hexagons(df):
    """
    Work out which H3 cell each observation falls in.

    This is the step that turns a scatter of points into something you can
    compute per-area statistics on. H3 does it arithmetically from the
    coordinates — there is no spatial join, no polygon intersection test.
    That is precisely why H3 was chosen over drawing our own grid: assigning
    300,000 points takes seconds rather than minutes.
    """
    print(f"\nAssigning observations to H3 resolution-{config.H3_RESOLUTION} cells ...")

    df["h3_index"] = [
        config.latlng_to_cell(lat, lon)
        for lat, lon in zip(df["decimalLatitude"], df["decimalLongitude"])
    ]

    n_cells = df["h3_index"].nunique()
    print(f"  {len(df):,} observations fall into {n_cells:,} distinct hexagons")
    print(f"  median observations per hexagon: "
          f"{df.groupby('h3_index').size().median():.0f}")
    return df


# =============================================================================
# STEP 1d — WRITE TO THE DATABASE
# =============================================================================
def load_species(conn, df):
    """
    Populate the species table and return a lookup from GBIF taxonKey to our
    own integer id.

    Why a separate table rather than repeating the species name on every
    observation row? Normalisation. If 40,000 observations are all of the
    same blackbird, storing the taxonomy once and pointing at it keeps the
    database smaller and makes taxonomic filtering in the web map fast.
    """
    print("\nLoading species ...")

    cols = {
        "speciesKey": "gbif_taxon_key",
        "species": "scientific_name",
        "kingdom": "kingdom",
        "phylum": "phylum",
        "class": "class",
        "order": "taxon_order",
        "family": "family",
        "genus": "genus",
        "taxonRank": "taxon_rank",
    }
    present = {k: v for k, v in cols.items() if k in df.columns}

    species = (
        df[list(present.keys())]
        .drop_duplicates(subset="speciesKey")
        .rename(columns=present)
    )
    species["gbif_taxon_key"] = species["gbif_taxon_key"].astype("int64")
    species = species[species["scientific_name"].notna()]

    conn.execute(text("TRUNCATE species RESTART IDENTITY CASCADE"))
    species.to_sql("species", conn, if_exists="append", index=False)

    lookup = pd.read_sql("SELECT id, gbif_taxon_key FROM species", conn)
    print(f"  {len(species):,} distinct species")
    return dict(zip(lookup["gbif_taxon_key"], lookup["id"]))


def load_grid_cells(conn, df):
    """
    Create one row per hexagon that contains at least one observation.

    We only create cells that contain data. Empty hexagons across the rest of
    the bounding box could be generated too, and they are interesting (they
    are the most extreme data gaps), but they would inflate the table
    considerably. Generating them is a good extension once the core pipeline
    works — see the note in the guide.
    """
    print("\nBuilding hexagon grid ...")
    from shapely.geometry import Polygon

    rows = []
    for cell in df["h3_index"].unique():
        poly = Polygon(config.cell_to_polygon_coords(cell))
        rows.append({"h3_index": cell, "wkt": poly.wkt})

    grid = pd.DataFrame(rows)
    grid["resolution"] = config.H3_RESOLUTION

    conn.execute(text("TRUNCATE grid_cells CASCADE"))
    grid.to_sql("grid_cells_staging", conn, if_exists="replace", index=False)
    conn.execute(text("""
        INSERT INTO grid_cells (h3_index, resolution, geom)
        SELECT h3_index, resolution, ST_GeomFromText(wkt, 4326)
        FROM grid_cells_staging
    """))
    conn.execute(text("DROP TABLE grid_cells_staging"))

    print(f"  {len(grid):,} hexagons created")


def load_observations(conn, df, species_lookup):
    """Write the observation rows themselves."""
    print("\nLoading observations ...")

    obs = pd.DataFrame({
        "gbif_occurrence_id": df["gbifID"].astype("int64")
            if "gbifID" in df.columns else range(1, len(df) + 1),
        "species_id": df["speciesKey"].astype("int64").map(species_lookup),
        "h3_index": df["h3_index"],
        "observer_id": df["recordedBy"] if "recordedBy" in df.columns else None,
        "observed_at": df["event_date"],
        "lat": df["decimalLatitude"],
        "lon": df["decimalLongitude"],
        "coord_uncertainty_m": df["coordinateUncertaintyInMeters"]
            if "coordinateUncertaintyInMeters" in df.columns else None,
        "basis_of_record": df["basisOfRecord"] if "basisOfRecord" in df.columns else None,
        "dataset_key": df["datasetKey"] if "datasetKey" in df.columns else None,
    })

    # A species_id could be missing if a taxonKey had no usable name.
    obs = obs[obs["species_id"].notna()].copy()
    obs["species_id"] = obs["species_id"].astype("int64")

    obs.to_sql("obs_staging", conn, if_exists="replace", index=False,
               chunksize=10_000)
    conn.execute(text("""
        INSERT INTO observations (
            gbif_occurrence_id, species_id, h3_index, observer_id,
            observed_at, geom, coord_uncertainty_m, basis_of_record, dataset_key
        )
        SELECT
            gbif_occurrence_id, species_id, h3_index, observer_id,
            observed_at, ST_SetSRID(ST_MakePoint(lon, lat), 4326),
            coord_uncertainty_m, basis_of_record, dataset_key
        FROM obs_staging
        ON CONFLICT (gbif_occurrence_id) DO NOTHING
    """))
    conn.execute(text("DROP TABLE obs_staging"))

    print(f"  {len(obs):,} observations loaded")


def summarise_cells(conn):
    """
    Fill in the per-hexagon summary columns.

    These are simple counts, but they are the raw material for everything
    later: species_count is the "richness" half of your richness-confidence
    comparison, and unique_observer_count is the first of the four indicators.
    Doing the aggregation in SQL rather than in Python is deliberate — the
    database is far better at it, and it keeps the numbers next to the data.
    """
    print("\nSummarising hexagons ...")
    conn.execute(text("""
        UPDATE grid_cells g SET
            observation_count      = s.obs_count,
            species_count          = s.species_count,
            unique_observer_count  = s.observer_count,
            first_observation_date = s.first_date,
            last_observation_date  = s.last_date,
            updated_at             = NOW()
        FROM (
            SELECT h3_index,
                   COUNT(*)                        AS obs_count,
                   COUNT(DISTINCT species_id)      AS species_count,
                   COUNT(DISTINCT observer_id)     AS observer_count,
                   MIN(observed_on)                AS first_date,
                   MAX(observed_on)                AS last_date
            FROM observations
            WHERE h3_index IS NOT NULL
            GROUP BY h3_index
        ) s
        WHERE g.h3_index = s.h3_index
    """))


def main():
    df = read_gbif()
    df = clean(df)
    df = assign_hexagons(df)

    engine = config.get_engine()
    with engine.begin() as conn:
        species_lookup = load_species(conn, df)
        load_grid_cells(conn, df)
        load_observations(conn, df, species_lookup)
        summarise_cells(conn)

    print("\nDone. Next: python etl/step2_fetch_roads.py")


if __name__ == "__main__":
    main()
