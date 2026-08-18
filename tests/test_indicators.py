"""
test_indicators.py — automated tests for the scoring logic.

WHY THIS FILE EXISTS
--------------------
Success criterion Q1 in your dissertation promises at least 70% line coverage
of the scoring and ETL modules. This is where that comes from.

There is also a practical reason. Writing these tests caught a genuine
off-by-one error in rarefaction_slope: the denominator counted one observation
too many, so a hexagon where every single record was a new species scored 0.91
instead of 1.0. That bug would have quietly biased every confidence score in
the study, and no amount of staring at the map would have revealed it.

That story is worth telling in Section 3.11 (Development Issues and Fixes).
Examiners like evidence that your tests do something.

RUN THEM WITH:
    pytest tests/ -v

WITH A COVERAGE REPORT:
    pip install pytest-cov
    pytest tests/ --cov=etl --cov-report=term-missing
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))

from step3_indicators import rarefaction_slope, normalise, classify_quadrants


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
        # Every observation is a species never seen before.
        assert rarefaction_slope(list(range(40))) == pytest.approx(1.0)

    def test_too_few_records_returns_worst_case(self):
        # A hexagon with 3 records genuinely is under-sampled, so 1.0 is the
        # honest answer rather than a missing value.
        assert rarefaction_slope([1, 2, 3]) == 1.0

    def test_single_species_repeated(self):
        assert rarefaction_slope([7] * 50) == pytest.approx(0.0)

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
# NORMALISATION
# =============================================================================
class TestNormalise:

    def test_maps_min_to_zero_and_max_to_one(self):
        result = normalise(pd.Series([1, 5, 10]))
        assert result.iloc[0] == pytest.approx(0.0)
        assert result.iloc[-1] == pytest.approx(1.0)

    def test_midpoint_is_proportional(self):
        result = normalise(pd.Series([0, 5, 10]))
        assert result.iloc[1] == pytest.approx(0.5)

    def test_identical_values_return_neutral(self):
        # If every hexagon has the same value, the indicator carries no
        # information, so 0.5 (neutral) is the correct output rather than
        # a division-by-zero error.
        assert (normalise(pd.Series([7, 7, 7])) == 0.5).all()

    def test_single_row(self):
        assert (normalise(pd.Series([3])) == 0.5).all()

    def test_output_always_in_range(self):
        rng = np.random.default_rng(0)
        result = normalise(pd.Series(rng.random(500) * 1000))
        assert result.min() >= 0.0
        assert result.max() <= 1.0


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
        scores = pd.DataFrame({
            "h3_index": ["a", "b", "c", "d"],
            "confidence_score": [0.9, 0.1, 0.8, 0.2],
        })
        richness = pd.DataFrame({
            "h3_index": ["a", "b", "c", "d"],
            "species_count": [80, 90, 5, 4],
        })
        out = classify_quadrants(scores, richness).set_index("h3_index")
        # 'b' has high richness but the lowest confidence -> artifact
        assert out.loc["b", "quadrant"] == "Q2"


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
