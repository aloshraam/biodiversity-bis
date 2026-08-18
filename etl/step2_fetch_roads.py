"""
step2_fetch_roads.py — download Dublin's road network and load it into PostGIS.

WHAT THIS SCRIPT DOES
---------------------
Asks OpenStreetMap (via the Overpass API) for every road, path, track and
cycleway inside your bounding box, then stores the lines in the habitats table.

WHY YOU NEED IT
---------------
One of your four indicators measures what fraction of a hexagon's observations
sit right next to a road. To compute that you need to know where the roads are.
This is your second and final dataset, and unlike GBIF you don't download it by
hand — this script fetches it in about ten seconds.

Note that footpaths and cycleways are included, not just motor roads. That is
deliberate: a birdwatcher on a park trail is exhibiting exactly the access-driven
behaviour the indicator is trying to detect, and a trail is a road for our
purposes even though it isn't one for a car.

RUN IT WITH:
    python etl/step2_fetch_roads.py
"""

import json
import sys
import time

import requests
from sqlalchemy import text

import config


# Several public Overpass endpoints. The main instance at overpass-api.de is
# frequently saturated; the mirrors are independently operated and often
# respond when it will not. We try them in order.
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.osm.ch/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

# The kinds of way we count as "roads" for the proximity indicator.
#
# Footpaths, cycleways and tracks are included on purpose. A birdwatcher on a
# park trail is displaying exactly the access-driven behaviour the indicator is
# meant to detect; a trail is a road for our purposes even though it isn't one
# for a car. Excluded, by contrast: 'construction', 'proposed', 'raceway' and
# similar, which either don't exist yet or aren't walked by recorders.
WANTED_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential",
    "service", "living_street", "pedestrian", "footway",
    "path", "cycleway", "track", "steps", "bridleway", "corridor",
}


def build_query():
    """
    Write the Overpass query.

    Read it as:
      - return JSON, allow up to 300 seconds, restrict everything to this
        bounding box (south, west, north, east)
      - find every 'way' carrying a 'highway' tag of any kind
      - return the geometry, not just the IDs

    Note there is no regex here, deliberately. An earlier version filtered
    server-side with ["highway"~"^(motorway|trunk|...)$"], which forced
    Overpass to evaluate a regular expression against every way in the box.
    That consistently produced HTTP 504 timeouts on the public mirrors. Asking
    for all highways is a far cheaper query for the server to plan, and the
    filtering costs nothing once the data is local — see WANTED_HIGHWAYS below.
    """
    return (
        f"[out:json][timeout:300]"
        f"[bbox:{config.MIN_LAT},{config.MIN_LON},{config.MAX_LAT},{config.MAX_LON}];\n"
        f"way[highway];\n"
        f"out geom;"
    )


def fetch():
    """
    Call Overpass, trying each mirror in turn and reporting exactly what failed.

    Overpass is free, shared and community-run, so refusals are routine. The
    earlier version of this function reported every failure identically as
    "server busy", which hid the real cause. It now prints the HTTP status and
    the start of the response body, because a 400 (bad query) and a 429 (rate
    limited) need completely different responses from you.
    """
    query = build_query()

    for url in OVERPASS_ENDPOINTS:
        host = url.split("/")[2]
        print(f"Trying {host} ...")
        try:
            resp = requests.post(
                url,
                data={"data": query},
                timeout=300,
                headers={"User-Agent": "BioSignal-MSc-Project/1.0"},
            )
        except requests.RequestException as exc:
            print(f"  network error: {type(exc).__name__}: {exc}")
            continue

        if resp.status_code == 200:
            try:
                data = resp.json()
            except ValueError:
                print("  got HTTP 200 but the body was not JSON:")
                print(f"  {resp.text[:300].strip()}")
                continue
            n = len(data.get("elements", []))
            # An empty result is a failure, not a success. Dublin has tens of
            # thousands of ways; zero means this mirror has a stale or partial
            # database. Accepting it would write an empty road file and make
            # every road-proximity score silently zero.
            if n == 0:
                print("  returned 0 ways — treating as failure "
                      "(this mirror's data looks incomplete)")
                continue
            print(f"  success — received {n:,} ways")
            return data

        # Anything else: say what actually happened.
        reason = {
            400: "bad query syntax",
            429: "rate limited (too many requests)",
            504: "query timed out on the server",
        }.get(resp.status_code, "unexpected response")
        print(f"  HTTP {resp.status_code} — {reason}")
        print(f"  {resp.text[:300].strip()}")
        time.sleep(5)

    sys.exit(
        "\nAll Overpass endpoints failed.\n\n"
        "Manual fallback — this works reliably and takes about a minute:\n"
        "  1. Open https://overpass-turbo.eu\n"
        "  2. Paste the query printed below into the left-hand panel\n"
        "  3. Click Run, wait for the map to fill with lines\n"
        "  4. Click Export -> download as GeoJSON\n"
        f"  5. Save it as {config.ROADS_GEOJSON}\n"
        "  6. Re-run this script — it will detect the file and skip the download\n\n"
        "QUERY:\n" + query + "\n"
    )


def to_geojson(data):
    """
    Convert Overpass's output into GeoJSON and save a copy.

    Saving the raw download matters for reproducibility. OpenStreetMap changes
    daily; if you re-run this in three months you will get slightly different
    roads and your numbers will shift. Keeping the file — and noting the date
    in Appendix B — means your results stay reproducible.
    """
    features = []
    skipped = 0
    for el in data.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        # Local filtering, replacing the server-side regex that caused timeouts.
        if el.get("tags", {}).get("highway") not in WANTED_HIGHWAYS:
            skipped += 1
            continue
        coords = [[p["lon"], p["lat"]] for p in el["geometry"]]
        if len(coords) < 2:
            continue      # a line needs at least two points
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {
                "osm_id": el.get("id"),
                "highway": el.get("tags", {}).get("highway"),
                "name": el.get("tags", {}).get("name"),
            },
        })

    if skipped:
        print(f"  filtered out {skipped:,} ways of unwanted highway types")

    if not features:
        sys.exit("\nNo usable road segments after filtering — aborting rather "
                 "than writing an empty road file.\n")

    fc = {"type": "FeatureCollection", "features": features}
    config.DATA_DIR.mkdir(exist_ok=True)
    config.ROADS_GEOJSON.write_text(json.dumps(fc))
    print(f"  saved {len(features):,} road segments to {config.ROADS_GEOJSON.name}")
    return fc


def load_to_db(fc):
    """Write the road lines into the habitats table."""
    print("\nLoading roads into PostGIS ...")
    engine = config.get_engine()

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM habitats WHERE feature_type = 'road'"))

        rows = [
            {
                "osm_id": f["properties"]["osm_id"],
                "osm_class": f["properties"]["highway"],
                "name": f["properties"]["name"],
                "wkt": "LINESTRING(" + ",".join(
                    f"{x} {y}" for x, y in f["geometry"]["coordinates"]
                ) + ")",
            }
            for f in fc["features"]
        ]

        # Insert in batches. One statement per row would mean tens of thousands
        # of round trips to the database; batching keeps it to a few dozen.
        batch = 1000
        for i in range(0, len(rows), batch):
            conn.execute(
                text("""
                    INSERT INTO habitats (osm_id, feature_type, osm_class, name, geom)
                    VALUES (:osm_id, 'road', :osm_class, :name,
                            ST_GeomFromText(:wkt, 4326))
                """),
                rows[i:i + batch],
            )

        count = conn.execute(
            text("SELECT COUNT(*) FROM habitats WHERE feature_type = 'road'")
        ).scalar()
        print(f"  {count:,} road segments in the database")

        # ---------------------------------------------------------------
        # Spatial index on the GEOGRAPHY cast.
        #
        # This one line is the difference between step 3 finishing in a
        # couple of minutes and appearing to hang.
        #
        # The proximity query uses ST_DWithin(geom::geography, ...) because
        # distances must be in metres, and our coordinates are in degrees
        # (a degree of longitude is a different distance in Dublin than at
        # the equator). But the existing GIST index is built on the
        # *geometry* column, and PostGIS cannot use a geometry index to
        # answer a geography query. Without this second index the planner
        # falls back to comparing all 372,000 observations against every
        # road segment.
        # ---------------------------------------------------------------
        print("  building geography index for the proximity query ...")
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_habitats_geog
            ON habitats USING GIST ((geom::geography))
            WHERE feature_type = 'road'
        """))
        conn.execute(text("ANALYZE habitats"))
        print("  index ready")


def load_existing_geojson():
    """
    Use a previously downloaded road file if one is present.

    This exists so the pipeline is not hostage to a free public API. If
    Overpass is unreachable you can export the same data by hand from
    overpass-turbo.eu, drop it in data/, and everything downstream works
    identically. It also means re-running the pipeline doesn't hit the API
    again unnecessarily.
    """
    if not config.ROADS_GEOJSON.exists():
        return None

    fc = json.loads(config.ROADS_GEOJSON.read_text())

    # Guard against a previous failed run having left an empty file behind.
    if not fc.get("features"):
        print(f"{config.ROADS_GEOJSON.name} exists but is empty — ignoring it "
              f"and downloading fresh.")
        config.ROADS_GEOJSON.unlink()
        return None

    print(f"Found existing {config.ROADS_GEOJSON.name} — using it "
          f"instead of calling Overpass.")
    print("  (delete that file if you want a fresh download)")

    # overpass-turbo exports both the ways and their individual nodes; the
    # nodes are Points and useless to us, so keep only the lines.
    lines = [
        f for f in fc.get("features", [])
        if f.get("geometry", {}).get("type") in ("LineString", "MultiLineString")
    ]

    # Normalise MultiLineString into separate LineStrings so the loader can
    # treat every feature the same way.
    flat = []
    for f in lines:
        geom = f["geometry"]
        props = f.get("properties", {})
        base = {
            "osm_id": props.get("osm_id") or props.get("@id") or props.get("id"),
            "highway": props.get("highway"),
            "name": props.get("name"),
        }
        if geom["type"] == "LineString":
            flat.append({"geometry": geom, "properties": base})
        else:
            for part in geom["coordinates"]:
                flat.append({
                    "geometry": {"type": "LineString", "coordinates": part},
                    "properties": base,
                })

    print(f"  {len(flat):,} road segments read from file")
    return {"type": "FeatureCollection", "features": flat}


def main():
    fc = load_existing_geojson()
    if fc is None:
        data = fetch()
        fc = to_geojson(data)
    load_to_db(fc)
    print("\nDone. Next: python etl/step3_indicators.py")


if __name__ == "__main__":
    main()