"""
step2_fetch_roads.py — download Dublin's road network and load it into PostGIS.

Fetches every road, path, track and cycleway inside the bounding box from
OpenStreetMap via Overpass, and stores them in the habitats table. Used by
the road-proximity indicator.

Footpaths and cycleways are included, not just motor roads — someone on a
park trail shows the same access-driven behaviour the indicator looks for.

Run with: python etl/step2_fetch_roads.py
"""

import json
import sys
import time

import requests
from sqlalchemy import text

import config


# Public Overpass mirrors, tried in order — the main instance saturates often.
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.osm.ch/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

# Highway types counted as "roads". Excludes construction/proposed/raceway.
WANTED_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential",
    "service", "living_street", "pedestrian", "footway",
    "path", "cycleway", "track", "steps", "bridleway", "corridor",
}


def build_query():
    """
    Overpass query for every 'way' with a highway tag in the bounding box.

    No server-side regex filter — an earlier version filtered by highway
    type in the query itself, which caused HTTP 504 timeouts on the public
    mirrors. Filtering by WANTED_HIGHWAYS happens locally instead.
    """
    return (
        f"[out:json][timeout:300]"
        f"[bbox:{config.MIN_LAT},{config.MIN_LON},{config.MAX_LAT},{config.MAX_LON}];\n"
        f"way[highway];\n"
        f"out geom;"
    )


def fetch():
    """Call Overpass, trying each mirror in turn, reporting the actual failure reason."""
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
            # A 200 with zero elements means this mirror's data is stale,
            # not that there are no roads — treat it as a failure too.
            if n == 0:
                print("  returned 0 ways — treating as failure "
                      "(this mirror's data looks incomplete)")
                continue
            print(f"  success — received {n:,} ways")
            return data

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
    """Convert Overpass output to GeoJSON and save a copy for reproducibility."""
    features = []
    skipped = 0
    for el in data.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        if el.get("tags", {}).get("highway") not in WANTED_HIGHWAYS:
            skipped += 1
            continue
        coords = [[p["lon"], p["lat"]] for p in el["geometry"]]
        if len(coords) < 2:
            continue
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

        # Geography-cast spatial index — the proximity query needs metre
        # distances via ::geography, which the plain geometry GIST index
        # can't serve. Without this the query scans everything.
        print("  building geography index for the proximity query ...")
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_habitats_geog
            ON habitats USING GIST ((geom::geography))
            WHERE feature_type = 'road'
        """))
        conn.execute(text("ANALYZE habitats"))
        print("  index ready")


def load_existing_geojson():
    """Reuse a previously downloaded road file if one exists."""
    if not config.ROADS_GEOJSON.exists():
        return None

    fc = json.loads(config.ROADS_GEOJSON.read_text())

    if not fc.get("features"):
        print(f"{config.ROADS_GEOJSON.name} exists but is empty — ignoring it "
              f"and downloading fresh.")
        config.ROADS_GEOJSON.unlink()
        return None

    print(f"Found existing {config.ROADS_GEOJSON.name} — using it "
          f"instead of calling Overpass.")
    print("  (delete that file if you want a fresh download)")

    # overpass-turbo exports nodes alongside ways; keep only the lines.
    lines = [
        f for f in fc.get("features", [])
        if f.get("geometry", {}).get("type") in ("LineString", "MultiLineString")
    ]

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
