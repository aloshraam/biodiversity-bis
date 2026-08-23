"""
step1_load_gbif.py — read the GBIF file, clean it, and load it into PostGIS.

Reads the GBIF download, drops unusable records (reporting how many and
why), assigns each remaining observation to an H3 hexagon, and writes the
species/grid_cells/observations tables.

Run with: python etl/step1_load_gbif.py
"""

import sys
import pandas as pd
from sqlalchemy import text

import config


def read_gbif():
    """Load the GBIF export into a DataFrame. It's tab-separated despite
    the .csv extension; fall back to comma if that's not what we got."""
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
        on_bad_lines="skip",
    )

    if df.shape[1] == 1:
        print("  (file looked comma-separated, re-reading)")
        df = pd.read_csv(config.GBIF_CSV, sep=",", low_memory=False,
                         on_bad_lines="skip")

    print(f"  {len(df):,} rows, {df.shape[1]} columns")
    return df


def parse_event_dates(df):
    """
    Parse GBIF's eventDate column, which mixes several formats:
        2020-05-14                  plain date
        2020-05-14T09:32:00         timestamp
        2020-05-14T09:32:00+01:00   timestamp with offset
        2020-05-14/2020-05-16       interval
        1998                        year only
        1998/1999                   year-range interval

    pandas' format="mixed" handles each value on its own terms rather than
    inferring one format from the first row. Anything still unresolved is
    rebuilt from GBIF's year/month columns, day forced to 1.

    A bare year (written directly, or left over after splitting a
    year-range interval) is deliberately routed through the same rebuild
    step rather than accepted as-is: pandas would otherwise resolve "1998"
    to 1998-01-01 on its own, fabricating a month that was never observed.
    It's rejected unless year/month columns supply a real month.

    Returns (parsed, too_coarse) — too_coarse marks rows that ended up NaT
    specifically because a year was known but no valid month was, as
    distinct from having no date information at all.
    """
    raw = df["eventDate"].astype("string")
    raw = raw.str.split("/").str[0].str.strip()

    parsed = pd.to_datetime(raw, format="mixed", errors="coerce", utc=True)
    parsed = parsed.dt.tz_localize(None).copy()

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


def clean(df):
    """
    Remove records that can't support the analysis, counting each exclusion:
      no coordinates      -> can't be placed in a hexagon
      outside the bbox    -> not in the study area
      no species-level ID -> can't contribute to a richness count
      no usable date       -> the temporal indicator needs one
      absence records     -> not a presence observation

    Records with high coordinate uncertainty are kept deliberately —
    dropping them would hide the kind of data weakness this project
    measures.
    """
    log = []
    start = len(df)

    def drop(mask, label):
        nonlocal df
        before = len(df)
        df = df[mask].copy()
        log.append((label, before - len(df), len(df)))

    required = ["decimalLatitude", "decimalLongitude", "speciesKey", "eventDate"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        sys.exit(
            f"\nYour file is missing these expected columns: {missing}\n"
            f"Columns present: {list(df.columns)[:25]} ...\n"
            f"You may have downloaded a format other than 'Simple CSV'.\n"
        )

    drop(df["decimalLatitude"].notna() & df["decimalLongitude"].notna(),
         "missing coordinates")

    drop(
        df["decimalLatitude"].between(config.MIN_LAT, config.MAX_LAT)
        & df["decimalLongitude"].between(config.MIN_LON, config.MAX_LON),
        "outside study-area bounding box",
    )

    drop(df["speciesKey"].notna(), "not identified to species level")

    df["event_date"], too_coarse = parse_event_dates(df)
    drop(~too_coarse, "date known only to year (no usable month)")
    drop(df["event_date"].notna(), "missing or unparseable date")

    if "occurrenceStatus" in df.columns:
        drop(df["occurrenceStatus"].fillna("PRESENT").str.upper() == "PRESENT",
             "absence records")

    if "gbifID" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset="gbifID").copy()
        log.append(("duplicate gbifID", before - len(df), len(df)))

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


def assign_hexagons(df):
    """Assign each observation to an H3 cell."""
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


def load_species(conn, df):
    """Populate the species table; return a taxonKey -> id lookup."""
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
    """Create one row per hexagon that contains at least one observation."""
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
    """Fill in the per-hexagon summary columns (counts, dates)."""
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
