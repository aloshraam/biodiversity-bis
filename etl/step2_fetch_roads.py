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


OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# The kinds of way we count as "roads" for the proximity indicator.
HIGHWAY_TYPES = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|"
    "service|living_street|pedestrian|footway|path|cycleway|track|steps"
)


def build_query():
    """
    Write the Overpass query.

    Overpass has its own small query language. Read it as:
      - return JSON, time out after 180 seconds
      - look only inside this bounding box (south, west, north, east)
      - find every 'way' whose 'highway' tag matches our list
      - give me the geometry, not just the IDs
    """
    return f"""
    [out:json][timeout:180];
    way["highway"~"^({HIGHWAY_TYPES})$"]
       ({config.MIN_LAT},{config.MIN_LON},{config.MAX_LAT},{config.MAX_LON});
    out geom;
    """


def fetch(retries=3):
    """
    Call the Overpass API, retrying if the server is busy.

    Overpass is a free, shared, community-run service. It is not unusual to be
    rate-limited at busy times, which is why this retries rather than failing
    on the first refusal. Be polite to it: don't run this in a loop.
    """
    query = build_query()

    for attempt in range(1, retries + 1):
        print(f"Requesting road data from Overpass (attempt {attempt}) ...")
        try:
            resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=300)
        except requests.RequestException as exc:
            print(f"  network error: {exc}")
            resp = None

        if resp is not None and resp.status_code == 200:
            data = resp.json()
            print(f"  received {len(data.get('elements', [])):,} ways")
            return data

        wait = attempt * 20
        print(f"  server busy or unreachable, waiting {wait}s ...")
        time.sleep(wait)

    sys.exit(
        "\nCould not reach Overpass after several attempts.\n"
        "Options: wait a few minutes and re-run, or download manually from\n"
        "https://overpass-turbo.eu using the query printed above, export as\n"
        f"GeoJSON, and save it to {config.ROADS_GEOJSON}\n"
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
    for el in data.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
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


def main():
    data = fetch()
    fc = to_geojson(data)
    load_to_db(fc)
    print("\nDone. Next: python etl/step3_indicators.py")


if __name__ == "__main__":
    main()
