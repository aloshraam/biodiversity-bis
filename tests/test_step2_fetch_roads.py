"""
test_step2_fetch_roads.py — automated tests for the Overpass road fetch.

WHY THIS FILE EXISTS
--------------------
Bug #4 in the development log: Overpass answered with HTTP 200 and zero
ways, the script treated the 200 as success, and wrote an empty road file.
Every hexagon's road-proximity ratio would then have come out as "nowhere
near a road" for a reason that had nothing to do with where anyone actually
recorded a species — a silent, plausible-looking wrong answer, exactly the
kind this project keeps finding. fetch() now distinguishes "the server
answered" from "the server had anything to say": a 200 with zero elements
is treated the same as a timeout, and the next mirror is tried instead.

The regression test below is the one that matters. It stubs every mirror to
return a 200 with an empty elements list and asserts fetch() refuses to
hand that back as data — the same way test_completely_unsaturated_gives_one
in test_indicators.py asserts the rarefaction slope isn't allowed to
silently return the wrong number for a case that used to be miscounted.

No test in this file makes a network call. Every case that would otherwise
reach Overpass stubs requests.post instead.

RUN THEM WITH:
    pytest tests/test_step2_fetch_roads.py -v
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))

import config
import step2_fetch_roads as step2


class FakeResponse:
    """Stands in for requests.Response — only what fetch() actually reads."""

    def __init__(self, status_code=200, json_data=None, text=""):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text

    def json(self):
        if self._json_data is None:
            raise ValueError("response body is not JSON")
        return self._json_data


def _way(highway="residential", way_id=1, name="Test Street"):
    """A minimal Overpass 'way' element carrying the fields to_geojson reads."""
    return {
        "type": "way",
        "id": way_id,
        "tags": {"highway": highway, "name": name},
        "geometry": [
            {"lat": 53.34, "lon": -6.26},
            {"lat": 53.35, "lon": -6.27},
        ],
    }


def _node(node_id):
    """A minimal Overpass 'node' element — what to_geojson must ignore."""
    return {"type": "node", "id": node_id, "lat": 53.34, "lon": -6.26}


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch):
    """fetch() sleeps 5s between failed mirrors; tests shouldn't sit through it."""
    monkeypatch.setattr(step2.time, "sleep", lambda *_: None)


@pytest.fixture
def output_path(monkeypatch, tmp_path):
    """
    Point config's data paths at a scratch directory.

    This keeps every test out of the real data/ folder, and lets a test
    prove a rejected response genuinely wrote nothing — not just that a
    function raised.
    """
    path = tmp_path / "osm_roads.geojson"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "ROADS_GEOJSON", path)
    return path


# =============================================================================
# BUG #4 REGRESSION — HTTP 200 with zero ways must not be treated as success
# =============================================================================
class TestZeroWaysRegression:
    """
    Dublin has tens of thousands of ways. A 200 response with an empty
    elements list does not mean "Dublin has no roads" — it means this
    mirror's database is stale or partial. The old code did not make that
    distinction: any 200 was success, so an empty body flowed straight
    through to a written file of zero road segments.
    """

    def test_fetch_refuses_a_200_with_no_elements(self, monkeypatch):
        # Every mirror answers 200 with elements: [] — the exact shape of
        # bug #4. fetch() must not return this as usable data.
        monkeypatch.setattr(
            step2.requests, "post",
            lambda *a, **k: FakeResponse(status_code=200, json_data={"elements": []}),
        )
        with pytest.raises(SystemExit):
            step2.fetch()

    def test_no_file_is_written_when_every_mirror_returns_zero_ways(
        self, monkeypatch, output_path
    ):
        # main()'s pipeline is fetch() then to_geojson(). If fetch() exits
        # loudly instead of returning {"elements": []}, to_geojson() never
        # runs and no empty file reaches disk — confirm that's actually true.
        monkeypatch.setattr(
            step2.requests, "post",
            lambda *a, **k: FakeResponse(status_code=200, json_data={"elements": []}),
        )
        with pytest.raises(SystemExit):
            step2.fetch()
        assert not output_path.exists()


# =============================================================================
# A VALID RESPONSE
# =============================================================================
class TestValidResponseProducesExpectedGeometry:
    def test_valid_way_becomes_a_linestring_feature(self, monkeypatch, output_path):
        monkeypatch.setattr(
            step2.requests, "post",
            lambda *a, **k: FakeResponse(status_code=200, json_data={
                "elements": [_way(highway="residential", way_id=42, name="Test Street")]
            }),
        )
        data = step2.fetch()
        fc = step2.to_geojson(data)

        assert len(fc["features"]) == 1
        feature = fc["features"][0]
        assert feature["geometry"]["type"] == "LineString"
        # Overpass gives {lat, lon}; GeoJSON coordinates are [lon, lat] —
        # confirm the order is actually flipped, not just carried through.
        assert feature["geometry"]["coordinates"] == [[-6.26, 53.34], [-6.27, 53.35]]
        assert feature["properties"]["osm_id"] == 42
        assert feature["properties"]["highway"] == "residential"
        assert feature["properties"]["name"] == "Test Street"

    def test_result_is_saved_to_disk(self, monkeypatch, output_path):
        monkeypatch.setattr(
            step2.requests, "post",
            lambda *a, **k: FakeResponse(status_code=200, json_data={"elements": [_way()]}),
        )
        data = step2.fetch()
        step2.to_geojson(data)

        assert output_path.exists()
        saved = json.loads(output_path.read_text())
        assert len(saved["features"]) == 1

    def test_unwanted_highway_type_is_filtered_out(self, monkeypatch, output_path):
        # "construction" is deliberately excluded — see WANTED_HIGHWAYS —
        # because it doesn't exist yet and no one walks it.
        monkeypatch.setattr(
            step2.requests, "post",
            lambda *a, **k: FakeResponse(status_code=200, json_data={
                "elements": [
                    _way(highway="construction", way_id=1),
                    _way(highway="residential", way_id=2),
                ]
            }),
        )
        data = step2.fetch()
        fc = step2.to_geojson(data)

        assert len(fc["features"]) == 1
        assert fc["features"][0]["properties"]["osm_id"] == 2


# =============================================================================
# NODES BUT NO WAYS
# =============================================================================
class TestNodesWithoutWays:
    """
    A response can be non-empty and still contain nothing usable. Overpass
    can return nodes — the individual points a way is built from — without
    any 'way' element at all. fetch()'s guard only counts elements, so this
    passes fetch() (the list isn't empty); it's to_geojson()'s own "nothing
    survived filtering" guard that has to catch it instead. Two separate
    defenses for two different shapes of "nothing useful came back", and
    this is the test that keeps them from collapsing into one untested gap.
    """

    def test_fetch_accepts_it_since_it_only_counts_elements(self, monkeypatch):
        monkeypatch.setattr(
            step2.requests, "post",
            lambda *a, **k: FakeResponse(status_code=200, json_data={
                "elements": [_node(1), _node(2)]
            }),
        )
        data = step2.fetch()   # does not raise: len(elements) == 2
        assert len(data["elements"]) == 2

    def test_to_geojson_refuses_data_with_no_way_elements(self, monkeypatch, output_path):
        with pytest.raises(SystemExit):
            step2.to_geojson({"elements": [_node(1), _node(2)]})
        assert not output_path.exists()


# =============================================================================
# NON-200 RESPONSE
# =============================================================================
class TestNonTwoHundredResponse:
    def test_fetch_gives_up_after_every_mirror_errors(self, monkeypatch):
        monkeypatch.setattr(
            step2.requests, "post",
            lambda *a, **k: FakeResponse(status_code=429, text="rate limited"),
        )
        with pytest.raises(SystemExit):
            step2.fetch()

    def test_a_working_mirror_after_failures_is_still_used(self, monkeypatch):
        # Confirms fetch() actually walks OVERPASS_ENDPOINTS in order rather
        # than giving up after the first failure: the first two mirrors
        # return server errors, the third succeeds.
        calls = {"n": 0}

        def fake_post(*a, **k):
            calls["n"] += 1
            if calls["n"] < 3:
                return FakeResponse(status_code=504, text="timeout")
            return FakeResponse(status_code=200, json_data={"elements": [_way()]})

        monkeypatch.setattr(step2.requests, "post", fake_post)

        data = step2.fetch()
        assert calls["n"] == 3
        assert len(data["elements"]) == 1
