"""Comprehensive unit and DuckDB integration tests for ``domain_patterns``."""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from typing import Any

import duckdb
import pytest

from datapulse.core import domain_patterns
from datapulse.core.domain_patterns import (
    CRITERIA_SYMBOLS_PATTERN,
    DATE_FORMAT_PATTERNS,
    EMBEDDED_UOM_PATTERN,
    IDENTIFIER_PATTERN,
    MDY_DATE_FORMAT,
    MDY_DATE_PATTERN,
    MISSING_UOM_SPACE_PATTERN,
    MULTI_SPACE_PATTERN,
    RE_CRITERIA_SYMBOLS,
    RE_EMBEDDED_UOM,
    RE_MISSING_UOM_SPACE,
    RE_MULTI_SPACE,
    RE_SLASH_SPACING,
    RE_SPECIAL_CHAR,
    RE_SURROUNDING_WHITESPACE,
    SLASH_SPACING_PATTERN,
    SPECIAL_CHAR_PATTERN,
    SPECIAL_CHARACTER_FLAGS,
    SURROUNDING_WHITESPACE_PATTERN,
    detect_date_format,
    inspect_special_characters,
    is_valid_mdy_date,
)
from datapulse.core.sql_utils import IDENTIFIER_PATTERN as SQL_IDENTIFIER_PATTERN

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

# =====================================================================
# Public Exports, Canonical Constants & Compiled Pattern Consistency
# =====================================================================


def test_all_public_exports_present_and_accessible() -> None:
    """Every symbol declared in ``__all__`` exists on the module and is non-None."""
    expected_exports = {
        "CRITERIA_SYMBOLS_PATTERN",
        "DATE_FORMAT_PATTERNS",
        "DECIMAL_TWO_PLACE_PATTERN",
        "EMBEDDED_UOM_PATTERN",
        "MISSING_UOM_SPACE_PATTERN",
        "IDENTIFIER_PATTERN",
        "MDY_DATE_FORMAT",
        "MDY_DATE_PATTERN",
        "MULTI_SPACE_PATTERN",
        "NUMERIC_VALUE_PATTERN",
        "RE_CRITERIA_SYMBOLS",
        "RE_DECIMAL_TWO_PLACE",
        "RE_EMBEDDED_UOM",
        "RE_MISSING_UOM_SPACE",
        "RE_MULTI_SPACE",
        "RE_NUMERIC_VALUE",
        "RE_SLASH_SPACING",
        "RE_SPECIAL_CHAR",
        "RE_SURROUNDING_WHITESPACE",
        "SLASH_SPACING_PATTERN",
        "SPECIAL_CHARACTER_FLAGS",
        "SPECIAL_CHAR_PATTERN",
        "SURROUNDING_WHITESPACE_PATTERN",
        "detect_date_format",
        "inspect_special_characters",
        "is_numeric_sql_type",
        "is_valid_mdy_date",
    }

    assert set(domain_patterns.__all__) == expected_exports
    for name in expected_exports:
        assert hasattr(domain_patterns, name), f"Missing export: {name}"
        assert getattr(domain_patterns, name) is not None, f"Export is None: {name}"


def test_identifier_pattern_matches_sql_utils_single_source() -> None:
    """``IDENTIFIER_PATTERN`` re-exported by ``domain_patterns`` matches ``sql_utils``."""
    assert IDENTIFIER_PATTERN is SQL_IDENTIFIER_PATTERN
    assert isinstance(IDENTIFIER_PATTERN, re.Pattern)


@pytest.mark.parametrize(
    ("pattern_value", "expected_str"),
    [
        (MULTI_SPACE_PATTERN, r"\s{2,}"),
        (SURROUNDING_WHITESPACE_PATTERN, r"^\s+|\s+$"),
        (SPECIAL_CHAR_PATTERN, r"[^a-zA-Z0-9\s\-_.]"),
        (EMBEDDED_UOM_PATTERN, r"(?i)\b\d+(\.\d+)?\s+(mg|ml|kg|g|mcg|l)\b"),
        (MISSING_UOM_SPACE_PATTERN, r"(?i)\b\d+(\.\d+)?\s*(mg|ml|kg|g|mcg|l)\b"),
        (CRITERIA_SYMBOLS_PATTERN, r"[≥≤–]|\d\s+%"),
        (SLASH_SPACING_PATTERN, r"\d\s*/\s*\d"),
        (MDY_DATE_FORMAT, "%d/%m/%Y"),
        (MDY_DATE_PATTERN, r"^\d{1,2}/\d{1,2}/\d{4}$"),
    ],
)
def test_canonical_constants_types_and_values(
    pattern_value: str, expected_str: str
) -> None:
    """All canonical raw regex and format constants are non-empty strings with expected values."""
    assert isinstance(pattern_value, str)
    assert len(pattern_value) > 0
    assert pattern_value == expected_str


@pytest.mark.parametrize(
    ("compiled_alias", "raw_pattern"),
    [
        (RE_MULTI_SPACE, MULTI_SPACE_PATTERN),
        (RE_SURROUNDING_WHITESPACE, SURROUNDING_WHITESPACE_PATTERN),
        (RE_SPECIAL_CHAR, SPECIAL_CHAR_PATTERN),
        (RE_EMBEDDED_UOM, EMBEDDED_UOM_PATTERN),
        (RE_MISSING_UOM_SPACE, MISSING_UOM_SPACE_PATTERN),
        (RE_CRITERIA_SYMBOLS, CRITERIA_SYMBOLS_PATTERN),
        (RE_SLASH_SPACING, SLASH_SPACING_PATTERN),
    ],
)
def test_compiled_regex_aliases_match_canonical_sources(
    compiled_alias: re.Pattern[str], raw_pattern: str
) -> None:
    """Every ``RE_*`` alias is a compiled ``re.Pattern`` derived from its canonical string."""
    assert isinstance(compiled_alias, re.Pattern)
    assert compiled_alias.pattern == raw_pattern
    assert compiled_alias.flags == re.compile(raw_pattern).flags


def test_slash_date_pattern_matches_date_format_lookup_entry() -> None:
    """``DATE_FORMAT_PATTERNS['DD/MM/YYYY']`` shares ``MDY_DATE_PATTERN``."""
    dd_mm_compiled = DATE_FORMAT_PATTERNS["DD/MM/YYYY"]
    assert isinstance(dd_mm_compiled, re.Pattern)
    assert dd_mm_compiled.pattern == MDY_DATE_PATTERN


# =====================================================================
# Positive & Negative Cases for General-Purpose & UOM Regexes
# =====================================================================


@pytest.mark.parametrize(
    ("compiled_pattern", "positive_samples", "negative_samples"),
    [
        (
            RE_MULTI_SPACE,
            ["a  b", "col   name", "start  \t  end", "two  spaces"],
            ["single space", "no_spaces", "tab\tonly", "trailing "],
        ),
        (
            RE_SURROUNDING_WHITESPACE,
            [" leading", "trailing ", " both ", "\tindented", "line\n"],
            ["clean_value", "inner space", "a-b_c.1"],
        ),
        (
            RE_SPECIAL_CHAR,
            ["100%", "a@b.com", "foo/bar", "semi;colon", "star*val", "quote'val"],
            ["valid_col-1.name", "Alpha 123", "  -_.  ", "plain"],
        ),
        (
            RE_EMBEDDED_UOM,
            [
                "10 mg",
                "2.5 ml",
                "100 MCG",
                "500 g",
                "2 kg",
                "1.25 L",
                "dose: 50 mg daily",
            ],
            ["10mg", "mg_column", "standalone mg", "10 units", "10mm", "10xyz"],
        ),
        (
            RE_CRITERIA_SYMBOLS,
            ["≥ 95%", "≤ 10", "range – here", "80 %", "5  %"],
            [">= 95%", "<= 10", "- hyphen", "80%", "plain text"],
        ),
        (
            RE_SLASH_SPACING,
            ["1 / 2", "10/ 20", "10 /20", "3   /   4", "1/2"],
            ["a / b", "no slash"],
        ),
    ],
)
def test_six_general_purpose_regex_patterns_positive_and_negative(
    compiled_pattern: re.Pattern[str],
    positive_samples: list[str],
    negative_samples: list[str],
) -> None:
    """Each of the six regexes matches positive cases and rejects negative cases."""
    for sample in positive_samples:
        assert compiled_pattern.search(sample) is not None, (
            f"Expected match for {sample!r} in {compiled_pattern.pattern!r}"
        )

    for sample in negative_samples:
        assert compiled_pattern.search(sample) is None, (
            f"Expected no match for {sample!r} in {compiled_pattern.pattern!r}"
        )


def test_missing_uom_space_pattern_matches_unspaced_values() -> None:
    """``RE_MISSING_UOM_SPACE`` matches unspaced number-unit tokens like ``10mg``."""
    for sample in [
        "10mg",
        "2.5ml",
        "100MCG",
        "500g",
        "2kg",
        "1.25L",
        "dose: 50mg daily",
    ]:
        assert RE_MISSING_UOM_SPACE.search(sample) is not None, (
            f"Expected match for {sample!r} in {RE_MISSING_UOM_SPACE.pattern!r}"
        )

    for sample in ["mg_column", "standalone mg", "10 units", "10mm", "10xyz"]:
        assert RE_MISSING_UOM_SPACE.search(sample) is None, (
            f"Expected no match for {sample!r} in {RE_MISSING_UOM_SPACE.pattern!r}"
        )


# =====================================================================
# Date Format Patterns, Precedence & Calendar Validation
# =====================================================================


def test_all_eight_date_format_patterns_defined() -> None:
    """``DATE_FORMAT_PATTERNS`` contains all eight expected format keys and compiled regexes."""
    expected_keys = [
        "DD/MM/YYYY",
        "MM/DD/YYYY",
        "YYYY-MM-DD",
        "DD-Mon-YYYY",
        "DD Mon YYYY",
        "Mon DD, YYYY",
        "YYYYMMDD",
        "DD.MM.YYYY",
    ]
    assert list(DATE_FORMAT_PATTERNS.keys()) == expected_keys
    for key, pattern in DATE_FORMAT_PATTERNS.items():
        assert isinstance(pattern, re.Pattern), f"Entry {key} is not a compiled regex"


@pytest.mark.parametrize(
    ("sample", "expected_format"),
    [
        ("4/12/2026", "DD/MM/YYYY"),
        ("04/12/2026", "DD/MM/YYYY"),
        ("25/12/2026", "DD/MM/YYYY"),
        ("2026-12-04", "YYYY-MM-DD"),
        ("04-Dec-2026", "DD-Mon-YYYY"),
        ("4 Dec 2026", "DD Mon YYYY"),
        ("04 December 2026", "DD Mon YYYY"),
        ("Dec 04, 2026", "Mon DD, YYYY"),
        ("December 4 2026", "Mon DD, YYYY"),
        ("20261204", "YYYYMMDD"),
        ("04.12.2026", "DD.MM.YYYY"),
    ],
)
def test_detect_date_format_covers_supported_formats(
    sample: str, expected_format: str
) -> None:
    """``detect_date_format`` recognizes valid structural samples across configured formats."""
    assert detect_date_format(sample) == expected_format


def test_detect_date_format_ambiguous_slash_date_precedence() -> None:
    """Ambiguous slash dates resolve to ``DD/MM/YYYY`` per dict insertion order."""
    assert detect_date_format("04/05/2026") == "DD/MM/YYYY"
    assert detect_date_format("4/12/2026") == "DD/MM/YYYY"
    assert detect_date_format("04/12/2026") == "DD/MM/YYYY"


def test_detect_date_format_structural_only_does_not_enforce_calendar() -> None:
    """``detect_date_format`` matches structural shapes even on invalid calendar dates."""
    assert detect_date_format("30/02/2026") == "DD/MM/YYYY"
    assert detect_date_format("99/99/9999") == "DD/MM/YYYY"


def test_detect_date_format_whitespace_normalization_and_unrecognized() -> None:
    """Surrounding whitespace is trimmed before matching; unrecognized strings return None."""
    assert detect_date_format("  2026-12-04\n\t") == "YYYY-MM-DD"
    assert detect_date_format("  Dec 4, 2026  ") == "Mon DD, YYYY"
    assert detect_date_format("") is None
    assert detect_date_format("   ") is None
    assert detect_date_format("not-a-date") is None
    assert detect_date_format("2026/12/04") is None


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        # Valid DD/MM/YYYY dates (1-digit and 2-digit day/month + whitespace)
        ("4/12/2026", True),
        ("04/12/2026", True),
        ("15/01/2026", True),
        ("31/12/2026", True),
        ("  4/12/2026\n", True),
        # Leap year rules (divisible by 4; century exception at 1900; 400-year rule at 2000)
        ("29/02/2024", True),
        ("29/02/2000", True),
        ("29/02/2025", False),
        ("29/02/1900", False),
        # Invalid calendar dates (day > 31, month > 12, Feb 30/31)
        ("30/02/2026", False),
        ("31/02/2024", False),
        ("31/04/2026", False),
        ("01/13/2026", False),
        ("15/00/2026", False),
        ("00/01/2026", False),
        ("32/01/2026", False),
        # Wrong format shapes
        ("2026-12-04", False),
        ("04/12/26", False),
        ("", False),
        ("   ", False),
    ],
)
def test_is_valid_mdy_date_calendar_and_leap_year_rules(
    candidate: str, expected: bool
) -> None:
    """``is_valid_mdy_date`` enforces real calendar dates, leap years, and DD/MM/YYYY format."""
    assert is_valid_mdy_date(candidate) is expected


# =====================================================================
# Unicode Character Mappings, Deduplication, Sorting & Logging/PII
# =====================================================================


def test_all_eight_unicode_character_mappings_present() -> None:
    """``SPECIAL_CHARACTER_FLAGS`` defines all eight expected Unicode code points."""
    expected_map = {
        "\u2013": "en-dash instead of hyphen",
        "\u2014": "em-dash instead of hyphen",
        "\u2018": "smart single quotes",
        "\u2019": "smart single quotes",
        "\u201c": "smart double quotes",
        "\u201d": "smart double quotes",
        "\u00ae": "registered symbol (may cause join mismatch)",
        "\u00a0": "non-breaking space",
    }
    assert SPECIAL_CHARACTER_FLAGS == expected_map
    assert len(SPECIAL_CHARACTER_FLAGS) == 8


@pytest.mark.parametrize(
    ("code_point", "expected_description"),
    list(SPECIAL_CHARACTER_FLAGS.items()),
)
def test_inspect_special_characters_each_unicode_mapping(
    code_point: str, expected_description: str
) -> None:
    """Each mapped Unicode character is detected and maps to its expected message."""
    result = inspect_special_characters(f"prefix-{code_point}-suffix")
    assert result == [expected_description]


def test_inspect_special_characters_deduplicates_and_sorts_alphabetically() -> None:
    """Repeated characters and shared descriptions are deduplicated and sorted alphabetically."""
    sample = "a\u2013b\u2013c\u2018d\u2019e\u00a0f\u00a0g"
    result = inspect_special_characters(sample)

    expected_sorted = sorted(
        {
            "en-dash instead of hyphen",
            "smart single quotes",
            "non-breaking space",
        }
    )
    assert result == expected_sorted
    assert result == sorted(set(result))


def test_inspect_special_characters_clean_and_whitespace_strings() -> None:
    """Standard ASCII text and ordinary spaces/hyphens/underscores/periods return no findings."""
    assert inspect_special_characters("Clean_Value-123.txt with normal spaces") == []
    assert inspect_special_characters("   \t\n  ") == []
    assert inspect_special_characters("") == []


def test_inspect_special_characters_non_string_logs_type_without_leaking_pii(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Non-string inputs return [] and emit a DEBUG log containing type metadata, not raw PII."""
    sensitive_payload = {"ssn": "123-45-6789", "note": "\u2014secret\u2014"}

    with caplog.at_level(logging.DEBUG, logger=domain_patterns.__name__):
        result = inspect_special_characters(sensitive_payload)  # type: ignore[arg-type]

    assert result == []
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.levelno == logging.DEBUG
    assert getattr(record, "input_type", None) == "dict"

    rendered_log = caplog.text
    assert "123-45-6789" not in rendered_log
    assert "secret" not in rendered_log


# =====================================================================
# Input Types, Whitespace Behavior, Immutability & Determinism
# =====================================================================


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        0,
        42,
        3.14,
        True,
        ["04/12/2026"],
        ("2026-12-04",),
        {"value": "04/12/2026"},
        datetime(2026, 12, 4),
        date(2026, 12, 4),
        b"04/12/2026",
    ],
)
@pytest.mark.parametrize(
    "func",
    [
        is_valid_mdy_date,
        inspect_special_characters,
        detect_date_format,
    ],
)
def test_public_functions_reject_non_string_inputs_safely(
    func: Any, invalid_input: Any
) -> None:
    """Public helpers handle non-string inputs cleanly without raising TypeError/AttributeError."""
    result = func(invalid_input)
    if func is is_valid_mdy_date:
        assert result is False
    elif func is inspect_special_characters:
        assert result == []
    elif func is detect_date_format:
        assert result is None


def test_whitespace_normalization_across_helpers() -> None:
    """Whitespace handling behaves consistently across date helpers and regexes."""
    assert is_valid_mdy_date("  4/12/2026  ") is True
    assert is_valid_mdy_date("  04/12/2026  ") is True
    assert detect_date_format("  04/12/2026  ") == "DD/MM/YYYY"
    assert RE_SURROUNDING_WHITESPACE.search("  04/12/2026  ") is not None
    assert RE_MULTI_SPACE.search("04/12/2026  extra") is not None


def test_immutability_and_deterministic_results() -> None:
    """Repeated calls are deterministic and mutating returned lists does not affect state."""
    raw_input = "  \u2014sample\u2013text\u2014  "
    first_call = inspect_special_characters(raw_input)
    second_call = inspect_special_characters(raw_input)

    assert first_call == second_call
    first_call.clear()
    assert inspect_special_characters(raw_input) == second_call

    assert detect_date_format(" 2026-12-04 ") == detect_date_format(" 2026-12-04 ")
    assert is_valid_mdy_date(" 29/02/2024 ") is is_valid_mdy_date(" 29/02/2024 ")


# =====================================================================
# Cross-Engine Regex Compatibility (DuckDB Integration)
# =====================================================================


@pytest.mark.parametrize(
    ("raw_pattern", "matching_value", "non_matching_value"),
    [
        (MULTI_SPACE_PATTERN, "two  spaces", "one space"),
        (SURROUNDING_WHITESPACE_PATTERN, " padded ", "clean"),
        (SPECIAL_CHAR_PATTERN, "bad@char", "good_col-1.0"),
        (EMBEDDED_UOM_PATTERN, "25 MG tab", "10mg"),
        (MISSING_UOM_SPACE_PATTERN, "10mg", "no uom here"),
        (CRITERIA_SYMBOLS_PATTERN, "≥ 90%", ">= 90%"),
        (SLASH_SPACING_PATTERN, "1 / 2", "no slash"),
    ],
)
def test_duckdb_regexp_matches_cross_engine_compatibility(
    con: duckdb.DuckDBPyConnection,
    raw_pattern: str,
    matching_value: str,
    non_matching_value: str,
) -> None:
    """Canonical raw regex strings execute in DuckDB RE2 ``regexp_matches`` as expected."""
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE regex_probe (id INTEGER, val VARCHAR);
        INSERT INTO regex_probe VALUES (1, ?), (2, ?);
        """,
        [matching_value, non_matching_value],
    )
    matched_ids = [
        row[0]
        for row in con.execute(
            "SELECT id FROM regex_probe WHERE regexp_matches(val, ?) ORDER BY id",
            [raw_pattern],
        ).fetchall()
    ]
    assert matched_ids == [1]
