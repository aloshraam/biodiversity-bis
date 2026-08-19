"""
test_step1_load_gbif.py — automated tests for GBIF eventDate parsing.

WHY THIS FILE EXISTS
--------------------
parse_event_dates() replaced a single pd.to_datetime(errors="coerce") call
that inferred one format from the first non-null value and silently coerced
every other format to NaT — on this dataset that discarded 99% of rows
(commit 9d78bad, "retention 0.1% -> 98.8%"). The tests below are the
regression test for that bug: they prove the fix actually retains
mixed-format input, and that the pre-fix logic genuinely would not have.

While writing those tests, a second bug turned up in the same function. The
docstring promised that "records with a year but no month are still
rejected," but that was only true for the year/month-column fallback path.
A bare year sitting directly in eventDate (e.g. "1998") — or left over after
splitting a year-range interval like "1998/1999" — was accepted by
pd.to_datetime(..., format="mixed", ...) itself, which fabricates a January
1st that was never observed. 4,199 rows in the real dataset hit this (526
bare years + 3,673 year-range intervals). parse_event_dates() now routes
these through the same rebuild step as any other unresolved value, and
reports them back to clean() as "too coarse" (year known, month not) rather
than "no date at all" — two different data-quality signatures worth
reporting separately in Appendix B.

RUN THEM WITH:
    pytest tests/test_step1_load_gbif.py -v

WITH A COVERAGE REPORT:
    pytest tests/test_step1_load_gbif.py --cov=step1_load_gbif --cov-report=term-missing
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "etl"))

import step1_load_gbif as step1
from step1_load_gbif import parse_event_dates


def _frame(event_dates, year=None, month=None):
    """Build a minimal DataFrame with an eventDate column and optional
    year/month columns, the way clean() sees a slice of the GBIF export."""
    data = {"eventDate": event_dates}
    if year is not None:
        data["year"] = year
    if month is not None:
        data["month"] = month
    return pd.DataFrame(data)


# =============================================================================
# INDIVIDUAL FORMATS
# =============================================================================
class TestParseEventDatesFormats:
    """Each format GBIF actually ships should parse to the right calendar date."""

    def test_plain_date_parses(self):
        parsed, too_coarse = parse_event_dates(_frame(["2020-05-14"]))
        assert parsed.iloc[0] == pd.Timestamp("2020-05-14")
        assert not too_coarse.iloc[0]

    def test_timestamp_parses(self):
        parsed, _ = parse_event_dates(_frame(["2020-05-14T09:32:00"]))
        assert parsed.iloc[0] == pd.Timestamp("2020-05-14 09:32:00")

    def test_timestamp_with_offset_parses(self):
        parsed, _ = parse_event_dates(_frame(["2020-05-14T09:32:00+01:00"]))
        assert not pd.isna(parsed.iloc[0])
        assert parsed.iloc[0].date() == pd.Timestamp("2020-05-14").date()

    def test_full_date_interval_keeps_start_date(self):
        # A genuine date-range interval, not a year-range one: splitting on
        # "/" leaves a full date, so this is not a "bare year" case at all.
        parsed, too_coarse = parse_event_dates(_frame(["2020-05-14/2020-05-16"]))
        assert parsed.iloc[0] == pd.Timestamp("2020-05-14")
        assert not too_coarse.iloc[0]


# =============================================================================
# YEAR/MONTH FALLBACK — eventDate itself missing or unparseable
# =============================================================================
class TestYearMonthFallback:
    def test_recovers_row_with_missing_eventdate(self):
        parsed, too_coarse = parse_event_dates(
            _frame([None], year=[1998], month=[6])
        )
        assert parsed.iloc[0] == pd.Timestamp("1998-06-01")
        assert not too_coarse.iloc[0]

    def test_year_without_month_is_rejected_as_too_coarse(self):
        parsed, too_coarse = parse_event_dates(
            _frame([None], year=[1998], month=[None])
        )
        assert pd.isna(parsed.iloc[0])
        assert too_coarse.iloc[0]

    def test_month_out_of_range_is_rejected_as_too_coarse(self):
        parsed, too_coarse = parse_event_dates(
            _frame([None], year=[1998], month=[13])
        )
        assert pd.isna(parsed.iloc[0])
        assert too_coarse.iloc[0]

    def test_missing_year_month_columns_does_not_raise(self):
        # No year/month columns at all: unresolved rows just stay NaT, and
        # since there is no year to point to, they are "no date at all",
        # not "too coarse".
        parsed, too_coarse = parse_event_dates(_frame([None]))
        assert pd.isna(parsed.iloc[0])
        assert not too_coarse.iloc[0]


# =============================================================================
# BARE YEARS AND YEAR-RANGE INTERVALS
# =============================================================================
class TestBareYearHandling:
    """
    The bug this class guards against: pd.to_datetime(["1998"],
    format="mixed") resolves to 1998-01-01 on its own, fabricating a month
    that was never observed. That happens for a bare year written directly
    ("1998") and for a year-range interval that collapses to one after the
    "/" split ("1998/1999" -> "1998") — both must be routed through the
    year/month rebuild and rejected unless a real month is available.
    """

    @pytest.mark.parametrize("event_date", ["1998", "1998/1999"])
    def test_without_month_is_rejected_as_too_coarse(self, event_date):
        parsed, too_coarse = parse_event_dates(_frame([event_date]))
        assert pd.isna(parsed.iloc[0])
        assert too_coarse.iloc[0]

    @pytest.mark.parametrize("event_date", ["1998", "1998/1999"])
    def test_with_month_available_is_rescued(self, event_date):
        parsed, too_coarse = parse_event_dates(
            _frame([event_date], year=[1998], month=[6])
        )
        assert parsed.iloc[0] == pd.Timestamp("1998-06-01")
        assert not too_coarse.iloc[0]

    def test_valid_date_not_flagged_coarse_by_unrelated_incomplete_columns(self):
        # A fully usable date must not be misclassified as "too coarse" just
        # because the separate year/month columns happen to be incomplete —
        # too_coarse only describes rows that are actually still NaT.
        parsed, too_coarse = parse_event_dates(
            _frame(["2020-05-14"], year=[2020], month=[None])
        )
        assert parsed.iloc[0] == pd.Timestamp("2020-05-14")
        assert not too_coarse.iloc[0]


# =============================================================================
# REGRESSION TEST — mixed formats must not collapse to the first format
# =============================================================================
class TestMixedFormatRegression:
    """
    The original bug: a single pd.to_datetime(errors="coerce") call infers
    one format from the first non-null value and coerces every row that
    doesn't match to NaT. Reproduce that pre-fix call directly and show it
    fails on realistic mixed-format input, while the current function
    succeeds on the same input.
    """

    @staticmethod
    def _pre_fix_retention(event_dates):
        raw = pd.Series(event_dates, dtype="string")
        parsed = pd.to_datetime(raw, errors="coerce", utc=True)
        return parsed.notna().mean()

    def test_pre_fix_logic_fails_on_mixed_formats(self):
        # First value is a plain date, so pandas infers "%Y-%m-%d" and
        # coerces the timestamps that follow to NaT.
        event_dates = ["2020-05-14"] + [
            f"2020-05-{15 + i:02d}T09:32:00" for i in range(15)
        ]
        assert self._pre_fix_retention(event_dates) < 0.5

    def test_current_function_retains_the_same_mixed_input(self):
        event_dates = ["2020-05-14"] + [
            f"2020-05-{15 + i:02d}T09:32:00" for i in range(15)
        ]
        parsed, _ = parse_event_dates(_frame(event_dates))
        assert parsed.notna().mean() > 0.95
