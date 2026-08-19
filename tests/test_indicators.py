"""
test_indicators.py — automated tests for the scoring logic.

WHY THIS FILE EXISTS
--------------------
Success criterion Q1 in your dissertation promises at least 70% line coverage
of the scoring module. This is where that comes from.

There is also a practical reason. Writing these tests caught a genuine
off-by-one error in rarefaction_slope: the denominator counted one observation
too many, so a hexagon where every single record was a new species scored 0.91
instead of 1.0. That bug would have quietly biased every confidence score in
the study, and no amount of staring at the map would have revealed it.

That story is worth telling in Section 3.11 (Development Issues and Fixes).
Examiners like evidence that your tests do something.

A NOTE ON THE NORMALISATION TESTS
---------------------------------
An earlier version of this file called normalise() without specifying a
method, so the tests silently inherited whatever config.NORMALISATION happened
to be. When the default changed from "minmax" to "rank" — a deliberate change,
documented in Section 3.11 — four tests broke, because they were asserting
min-max behaviour against a rank implementation.

The lesson is the one this project keeps relearning: a test that depends on
global configuration is not testing the function, it is testing the config.
Every test below names the method it is exercising, and one separate test
checks that the default wiring points where config says it should.

RUN THEM WITH:
    pytest tests/ -v

WITH A COVERAGE REPORT:
    python -m pip install pytest-cov
    pytest tests/ --cov=step3_indicators --cov-report=term-missing
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))

import config
import step3_indicators as step3
from step3_indicators import (
    build_scores,
    classify_quadrants,
    normalise,
    rarefaction_slope,
)


# =============================================================================
# RAREFACTION SLOPE
# =============================================================================
class TestRarefactionSlope:
    """
    The slope should be near 0 when sampling is saturated (we keep re-seeing
    the same species) and near 1 when it is not (every record is something new).
    """

    def test_saturated_curve_gives_low_slope(self):
        # 63 observations, only 3 species, all found immediately.
        sequence = [1, 2, 3] + [1, 2, 3] * 20
        assert rarefaction_slope(sequence) < 0.1

    def test_completely_unsaturated_gives_one(self):
        # Every observation is a species never seen before. This is the
        # regression test for the off-by-one in the denominator: with
        # (n - cut + 1) instead of (n - cut) this returned 0.91.
        assert rarefaction_slope(list(range(40))) == pytest.approx(1.0)

    def test_too_few_records_returns_worst_case(self):
        # A hexagon with 3 records genuinely is under-sampled, so 1.0 is the
        # honest answer rather than a missing value.
        assert rarefaction_slope([1, 2, 3]) == 1.0

    def test_single_species_repeated(self):
        assert rarefaction_slope([7] * 50) == pytest.approx(0.0)

    def test_partly_saturated_sits_in_between(self):
        # Half the tail observations are species never seen before.
        assert rarefaction_slope([1, 1, 2, 2, 3, 3, 4, 4]) == pytest.approx(0.5)

    def test_five_records_is_the_boundary(self):
        # n < 5 short-circuits to 1.0; n == 5 must actually be measured.
        assert rarefaction_slope([1, 1, 1, 1, 1]) == pytest.approx(0.0)

    def test_empty_tail_returns_worst_case(self):
        # tail_fraction=0 leaves no observations in the tail, so there is no
        # gradient to measure. The guard must return the worst case rather
        # than divide by zero.
        assert rarefaction_slope(list(range(10)), tail_fraction=0.0) == 1.0

    @pytest.mark.parametrize("sequence", [
        [1, 2, 3] * 30,
        list(range(100)),
        [1] * 10,
        list(range(5)),
        [1, 1, 2, 2, 3, 3, 4, 4],
    ])
    def test_always_between_zero_and_one(self, sequence):
        assert 0.0 <= rarefaction_slope(sequence) <= 1.0


# =============================================================================
# NORMALISATION — MIN-MAX
# =============================================================================
class TestNormaliseMinMax:
    """Min-max is no longer the default, but it is still offered as a
    configuration option and the sensitivity analysis compares the two
    against each other, so it has to keep working."""

    def test_maps_min_to_zero_and_max_to_one(self):
        result = normalise(pd.Series([1, 5, 10]), method="minmax")
        assert result.iloc[0] == pytest.approx(0.0)
        assert result.iloc[-1] == pytest.approx(1.0)

    def test_midpoint_is_proportional(self):
        result = normalise(pd.Series([0, 5, 10]), method="minmax")
        assert result.iloc[1] == pytest.approx(0.5)

    def test_identical_values_return_neutral(self):
        # If every hexagon has the same value, the indicator carries no
        # information, so 0.5 (neutral) is the correct output rather than
        # a division-by-zero error.
        assert (normalise(pd.Series([7, 7, 7]), method="minmax") == 0.5).all()

    def test_single_row_returns_neutral(self):
        assert (normalise(pd.Series([3]), method="minmax") == 0.5).all()

    def test_output_always_in_range(self):
        rng = np.random.default_rng(0)
        result = normalise(pd.Series(rng.random(500) * 1000), method="minmax")
        assert result.min() >= 0.0
        assert result.max() <= 1.0


# =============================================================================
# NORMALISATION — RANK (the current default)
# =============================================================================
class TestNormaliseRank:

    def test_largest_value_maps_to_one(self):
        result = normalise(pd.Series([1, 5, 10]), method="rank")
        assert result.iloc[-1] == pytest.approx(1.0)

    def test_order_is_preserved(self):
        result = normalise(pd.Series([3, 1, 2]), method="rank")
        assert result.iloc[1] < result.iloc[2] < result.iloc[0]

    def test_outlier_does_not_flatten_the_rest(self):
        """
        Regression test for the normalisation failure in Section 3.11.

        Observer count in the Dublin data has a median of 5 and a maximum of
        1,983 (skew 23.7). Under min-max the median hexagon normalised to
        0.003, so the indicator was effectively absent from the composite and
        removing it changed the flagged set by nothing at all (Jaccard 1.000).
        Rank normalisation must leave the median near 0.5.
        """
        values = pd.Series(list(range(1, 100)) + [1983])
        assert normalise(values, method="minmax").median() < 0.10
        assert normalise(values, method="rank").median() == pytest.approx(0.5, abs=0.05)

    def test_identical_values_return_neutral(self):
        # Both methods must agree here. Percentile rank on its own returns the
        # tie-averaged rank (0.667 for three identical cells), which is an
        # arbitrary constant rather than a neutral one, and would make the two
        # normalisation methods incomparable in the sensitivity analysis.
        assert (normalise(pd.Series([7, 7, 7]), method="rank") == 0.5).all()

    def test_single_row_returns_neutral(self):
        # Rank alone would give 1.0 here — the single cell "exceeds 100% of
        # the others" — silently awarding full marks to a lone hexagon.
        assert (normalise(pd.Series([3]), method="rank") == 0.5).all()

    def test_output_always_in_range(self):
        rng = np.random.default_rng(0)
        result = normalise(pd.Series(rng.random(500) * 1000), method="rank")
        assert result.min() >= 0.0
        assert result.max() <= 1.0


# =============================================================================
# NORMALISATION — DEFAULT WIRING AND EDGE CASES
# =============================================================================
class TestNormaliseDefaults:

    def test_default_follows_config(self):
        """The failure this file was rewritten to prevent: the tests must know
        which method the pipeline is actually running."""
        values = pd.Series([1, 2, 3, 4, 100])
        expected = normalise(values, method=config.NORMALISATION)
        pd.testing.assert_series_equal(normalise(values), expected)

    def test_config_normalisation_is_a_supported_method(self):
        assert config.NORMALISATION in {"minmax", "rank"}

    def test_all_missing_returns_neutral(self):
        assert (normalise(pd.Series([np.nan, np.nan, np.nan])) == 0.5).all()

    def test_empty_series_does_not_crash(self):
        assert len(normalise(pd.Series([], dtype=float))) == 0


# =============================================================================
# COMPOSITE SCORE
# =============================================================================
class TestBuildScores:
    """
    build_scores() normally reads three tables out of PostGIS. The three
    compute_* functions are replaced with fixed frames here so the arithmetic
    that combines them can be tested without a database — the join, the two
    inversions, the fill values and the weighted sum are the parts that can
    actually be wrong.
    """

    HEXES = {"a", "b", "c"}

    @staticmethod
    def _install_fakes(monkeypatch, roads=None, rare=None):
        effort = pd.DataFrame({
            "h3_index": ["a", "b", "c"],
            "observer_count": [1, 10, 100],
            "month_count": [1, 6, 12],
        })
        if roads is None:
            roads = pd.DataFrame({
                "h3_index": ["a", "b", "c"],
                "road_proximity_ratio": [0.0, 0.5, 1.0],
            })
        if rare is None:
            rare = pd.DataFrame({
                "h3_index": ["a", "b", "c"],
                "rarefaction_slope": [1.0, 0.5, 0.0],
            })
        monkeypatch.setattr(step3, "compute_effort", lambda e: effort.copy())
        monkeypatch.setattr(step3, "compute_road_proximity", lambda e: roads.copy())
        monkeypatch.setattr(step3, "compute_rarefaction", lambda e: rare.copy())

    def test_score_is_bounded(self, monkeypatch):
        self._install_fakes(monkeypatch)
        df = build_scores(engine=None)
        assert df["confidence_score"].between(0.0, 1.0).all()

    def test_every_hexagon_gets_a_score(self, monkeypatch):
        self._install_fakes(monkeypatch)
        df = build_scores(engine=None)
        assert set(df["h3_index"]) == self.HEXES
        assert df["confidence_score"].notna().all()

    def test_road_and_rarefaction_are_inverted(self, monkeypatch):
        """Both raw quantities rise as reliability falls, so the sub-scores
        must run the other way."""
        self._install_fakes(monkeypatch)
        df = build_scores(engine=None).set_index("h3_index")
        # 'a' has no records near roads (good) but a fully unsaturated
        # curve (bad); 'c' is the reverse.
        assert df.loc["a", "score_3_roads"] == pytest.approx(1.0)
        assert df.loc["c", "score_3_roads"] == pytest.approx(0.0)
        assert df.loc["a", "score_4_rarefaction"] == pytest.approx(0.0)
        assert df.loc["c", "score_4_rarefaction"] == pytest.approx(1.0)

    def test_missing_indicators_fall_back_to_worst_case(self, monkeypatch):
        """A hexagon absent from the road or rarefaction join must not become
        NaN. Silent NaNs propagating into the composite are exactly the class
        of failure documented in Section 3.11."""
        self._install_fakes(
            monkeypatch,
            roads=pd.DataFrame({"h3_index": ["a"], "road_proximity_ratio": [0.4]}),
            rare=pd.DataFrame({"h3_index": ["a"], "rarefaction_slope": [0.4]}),
        )
        df = build_scores(engine=None).set_index("h3_index")
        assert df.loc["b", "road_proximity_ratio"] == 0.0
        assert df.loc["b", "rarefaction_slope"] == 1.0
        assert df["confidence_score"].notna().all()

    def test_weights_change_the_result(self, monkeypatch):
        """The sensitivity analysis works by passing a different weights dict.
        If the weights argument were ignored, that whole analysis would be
        measuring nothing — and it would look like a very stable result."""
        self._install_fakes(monkeypatch)
        default = build_scores(engine=None)["confidence_score"].to_numpy()
        self._install_fakes(monkeypatch)
        heavy = build_scores(
            engine=None,
            weights=config.ALTERNATIVE_WEIGHTS["spatial_heavy"],
        )["confidence_score"].to_numpy()
        assert not np.allclose(default, heavy)

    def test_default_weights_sum_to_one(self):
        assert sum(config.DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)

    @pytest.mark.parametrize("name", list(config.ALTERNATIVE_WEIGHTS))
    def test_alternative_weights_sum_to_one(self, name):
        assert sum(config.ALTERNATIVE_WEIGHTS[name].values()) == pytest.approx(1.0)

    @pytest.mark.parametrize("name", list(config.ALTERNATIVE_WEIGHTS))
    def test_alternative_weights_cover_all_four_indicators(self, name):
        assert set(config.ALTERNATIVE_WEIGHTS[name]) == set(config.DEFAULT_WEIGHTS)


# =============================================================================
# THE DATABASE-BACKED INDICATORS
# =============================================================================
class _FakeEngine:
    """
    Stands in for a SQLAlchemy engine.

    The SQL in these three functions is exercised for real every time the
    pipeline runs against PostGIS — that is an integration concern, and a
    unit test cannot verify a spatial join anyway. What a unit test *can*
    verify is the pandas code that shapes whatever the query hands back:
    the ratio arithmetic, the group-by, the fill values. That is where the
    silent errors documented in Section 3.11 lived, so that is what is
    tested here.
    """

    def begin(self):
        engine = self

        class _Ctx:
            def __enter__(self):
                return engine

            def __exit__(self, *exc):
                return False

        return _Ctx()


class TestDatabaseBackedIndicators:

    @staticmethod
    def _fake_query(monkeypatch, frame):
        """Replace pandas' SQL reader with one that returns a fixed frame and
        records the statement it was asked to run."""
        captured = {}

        def _read_sql(sql, conn, *a, **k):
            captured["sql"] = str(sql)
            return frame.copy()

        monkeypatch.setattr(step3.pd, "read_sql", _read_sql)
        return captured

    def test_road_proximity_ratio_is_near_road_over_total(self, monkeypatch):
        self._fake_query(monkeypatch, pd.DataFrame({
            "h3_index": ["a", "b", "c"],
            "total_obs": [100, 40, 10],
            "near_road": [100, 10, 0],
        }))
        out = step3.compute_road_proximity(_FakeEngine()).set_index("h3_index")
        assert out.loc["a", "road_proximity_ratio"] == pytest.approx(1.00)
        assert out.loc["b", "road_proximity_ratio"] == pytest.approx(0.25)
        assert out.loc["c", "road_proximity_ratio"] == pytest.approx(0.00)

    def test_road_proximity_returns_only_the_two_needed_columns(self, monkeypatch):
        self._fake_query(monkeypatch, pd.DataFrame({
            "h3_index": ["a"], "total_obs": [10], "near_road": [5],
        }))
        out = step3.compute_road_proximity(_FakeEngine())
        assert list(out.columns) == ["h3_index", "road_proximity_ratio"]

    def test_configured_buffer_reaches_the_query(self, monkeypatch):
        """The buffer distance is interpolated into the SQL. If config were
        not wired through, every road figure in Chapter 4 would silently
        describe a different buffer than the one the dissertation reports."""
        captured = self._fake_query(monkeypatch, pd.DataFrame({
            "h3_index": ["a"], "total_obs": [1], "near_road": [1],
        }))
        step3.compute_road_proximity(_FakeEngine())
        assert str(config.ROAD_BUFFER_METRES) in captured["sql"]
        assert "geography" in captured["sql"]   # metres, not degrees

    def test_rarefaction_is_computed_per_hexagon(self, monkeypatch):
        # 'a': ten observations, one species, saturated -> slope 0
        # 'b': ten observations, all different species  -> slope 1
        self._fake_query(monkeypatch, pd.DataFrame({
            "h3_index": ["a"] * 10 + ["b"] * 10,
            "species_id": [1] * 10 + list(range(100, 110)),
            "observed_on": list(range(10)) * 2,
        }))
        out = step3.compute_rarefaction(_FakeEngine()).set_index("h3_index")
        assert list(out.columns) == ["rarefaction_slope"]
        assert out.loc["a", "rarefaction_slope"] == pytest.approx(0.0)
        assert out.loc["b", "rarefaction_slope"] == pytest.approx(1.0)

    def test_effort_query_counts_distinct_months_not_days(self, monkeypatch):
        """Temporal spread is distinct year-months. A hexagon visited every
        January for four years has a four-year range but one month of
        seasonal coverage, and would miss everything that only appears in
        summer."""
        captured = self._fake_query(monkeypatch, pd.DataFrame({
            "h3_index": ["a"], "observer_count": [3], "month_count": [7],
        }))
        out = step3.compute_effort(_FakeEngine())
        assert "YYYY-MM" in captured["sql"]
        assert "DISTINCT observer_id" in captured["sql"]
        assert out.loc[0, "month_count"] == 7


# =============================================================================
# QUADRANT CLASSIFICATION
# =============================================================================
class TestQuadrants:

    @staticmethod
    def _frame(n=400, seed=0):
        rng = np.random.default_rng(seed)
        scores = pd.DataFrame({
            "h3_index": [f"h{i}" for i in range(n)],
            "confidence_score": rng.random(n),
        })
        richness = pd.DataFrame({
            "h3_index": scores["h3_index"],
            "species_count": rng.integers(1, 80, n),
        })
        return scores, richness

    @staticmethod
    def _four_cells():
        scores = pd.DataFrame({
            "h3_index": ["a", "b", "c", "d"],
            "confidence_score": [0.9, 0.1, 0.8, 0.2],
        })
        richness = pd.DataFrame({
            "h3_index": ["a", "b", "c", "d"],
            "species_count": [80, 90, 5, 4],
        })
        return scores, richness

    def test_every_cell_receives_a_quadrant(self):
        scores, richness = self._frame()
        out = classify_quadrants(scores, richness)
        assert out["quadrant"].notna().all()
        assert set(out["quadrant"]) <= {"Q1", "Q2", "Q3", "Q4"}

    def test_counts_sum_to_total(self):
        scores, richness = self._frame()
        out = classify_quadrants(scores, richness)
        total = sum((out["quadrant"] == q).sum() for q in ["Q1", "Q2", "Q3", "Q4"])
        assert total == len(out)

    def test_high_richness_low_confidence_is_q2(self):
        """The case the whole project exists to detect."""
        scores, richness = self._four_cells()
        out = classify_quadrants(scores, richness).set_index("h3_index")
        # 'b' has high richness but the lowest confidence -> artifact
        assert out.loc["b", "quadrant"] == "Q2"

    def test_all_four_quadrants_are_reachable(self):
        scores, richness = self._four_cells()
        out = classify_quadrants(scores, richness).set_index("h3_index")
        assert out.loc["a", "quadrant"] == "Q1"   # high richness, high confidence
        assert out.loc["b", "quadrant"] == "Q2"   # high richness, low confidence
        assert out.loc["c", "quadrant"] == "Q3"   # low richness, high confidence
        assert out.loc["d", "quadrant"] == "Q4"   # low richness, low confidence

    def test_split_is_relative_not_absolute(self):
        """Doubling every richness value must not change who is flagged — the
        median split is a statement about this study area, not a fixed species
        threshold. This is what lets the pipeline be pointed at another city."""
        scores, richness = self._frame()
        base = classify_quadrants(scores.copy(), richness.copy())["quadrant"]
        doubled = richness.copy()
        doubled["species_count"] *= 2
        after = classify_quadrants(scores.copy(), doubled)["quadrant"]
        assert (base.to_numpy() == after.to_numpy()).all()


# =============================================================================
# JACCARD (used throughout the analysis)
# =============================================================================
class TestJaccard:

    @staticmethod
    def _jaccard(a, b):
        a, b = set(a), set(b)
        return 1.0 if not a and not b else len(a & b) / len(a | b)

    def test_identical_sets(self):
        assert self._jaccard({1, 2, 3}, {1, 2, 3}) == 1.0

    def test_disjoint_sets(self):
        assert self._jaccard({1, 2}, {3, 4}) == 0.0

    def test_partial_overlap(self):
        assert self._jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)

    def test_both_empty(self):
        assert self._jaccard(set(), set()) == 1.0
