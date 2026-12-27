"""Reusable regular expressions and validation utilities for DataPulse workflows.

Responsibilities:
- Expose dialect-portable raw regex strings as the single source of truth for
  SQL pushdown checks (DuckDB, Databricks Unity Catalog) and Python evaluators.
- Provide pre-compiled ``re.Pattern`` aliases for zero-overhead Python matching.
- Detect Unicode typography characters that break joins or string normalization.
- Classify common date string formats and validate calendar dates.

Design Considerations:
- All regex strings avoid PCRE-only constructs (lookbehinds, backreferences,
  POSIX bracket classes like ``[:alnum:]``) so patterns behave identically in
  DuckDB (RE2) and Databricks SQL (Java regex / Photon RE2).
- Validation functions are pure, stateless, and never mutate caller inputs.
- Diagnostic logs emit metadata only (never raw field values) to prevent PII leaks.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime

from datapulse.core.sql_utils import IDENTIFIER_PATTERN

__all__ = [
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
]

logger = logging.getLogger(__name__)

# =====================================================================
# Canonical Raw Regex Strings (Single Source of Truth: SQL & Python)
# =====================================================================
# Keep patterns strictly compatible with both RE2 (DuckDB/Photon) and Java regex (Databricks).
MULTI_SPACE_PATTERN: str = r"\s{2,}"
SURROUNDING_WHITESPACE_PATTERN: str = r"^\s+|\s+$"
SPECIAL_CHAR_PATTERN: str = r"[^a-zA-Z0-9\s\-_.]"
EMBEDDED_UOM_PATTERN: str = r"(?i)\b\d+(\.\d+)?\s+(mg|ml|kg|g|mcg|l)\b"
MISSING_UOM_SPACE_PATTERN: str = r"(?i)\b\d+(\.\d+)?\s*(mg|ml|kg|g|mcg|l)\b"

# Numerical domain patterns derived from expected numeric inputs (e.g., 99.92)
NUMERIC_VALUE_PATTERN: str = r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$"
DECIMAL_TWO_PLACE_PATTERN: str = r"^[+-]?\d+(?:\.\d{1,2})?$"

# Literal UTF-8 symbols (>=, <=, en-dash) are portable across Python, DuckDB RE2, and Java regex.
CRITERIA_SYMBOLS_PATTERN: str = r"[≥≤–]|\d\s+%"
SLASH_SPACING_PATTERN: str = r"\d\s*/\s*\d"

# Canonical date format metadata shared across Python validators and SQL pushdown helpers.
# Approved format is DD/MM/YYYY, supporting both 1- and 2-digit day/month tokens.
MDY_DATE_FORMAT: str = "%d/%m/%Y"
MDY_DATE_PATTERN: str = r"^\d{1,2}/\d{1,2}/\d{4}$"

# =====================================================================
# Pre-Compiled Python Patterns (Derived from Canonical Strings)
# =====================================================================
RE_MULTI_SPACE: re.Pattern[str] = re.compile(MULTI_SPACE_PATTERN)
RE_SURROUNDING_WHITESPACE: re.Pattern[str] = re.compile(SURROUNDING_WHITESPACE_PATTERN)
RE_SPECIAL_CHAR: re.Pattern[str] = re.compile(SPECIAL_CHAR_PATTERN)
RE_EMBEDDED_UOM: re.Pattern[str] = re.compile(EMBEDDED_UOM_PATTERN)
RE_MISSING_UOM_SPACE: re.Pattern[str] = re.compile(MISSING_UOM_SPACE_PATTERN)
RE_NUMERIC_VALUE: re.Pattern[str] = re.compile(NUMERIC_VALUE_PATTERN)
RE_DECIMAL_TWO_PLACE: re.Pattern[str] = re.compile(DECIMAL_TWO_PLACE_PATTERN)
RE_CRITERIA_SYMBOLS: re.Pattern[str] = re.compile(CRITERIA_SYMBOLS_PATTERN)
RE_SLASH_SPACING: re.Pattern[str] = re.compile(SLASH_SPACING_PATTERN)

# =====================================================================
# Date Format Classification & Typography Lookup Tables
# =====================================================================
# Structural format recognition only; does not guarantee valid calendar dates (e.g., Feb 30).
DATE_FORMAT_PATTERNS: dict[str, re.Pattern[str]] = {
    "DD/MM/YYYY": re.compile(MDY_DATE_PATTERN),
    "MM/DD/YYYY": re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"),
    "YYYY-MM-DD": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    "DD-Mon-YYYY": re.compile(r"^\d{1,2}-[A-Za-z]{3}-\d{4}$"),
    "DD Mon YYYY": re.compile(r"^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}$"),
    "Mon DD, YYYY": re.compile(r"^[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}$"),
    "YYYYMMDD": re.compile(r"^\d{8}$"),
    "DD.MM.YYYY": re.compile(r"^\d{2}\.\d{2}\.\d{4}$"),
}

# Maps typographic Unicode code points to human-readable diagnostic messages.
SPECIAL_CHARACTER_FLAGS: dict[str, str] = {
    "\u2013": "en-dash instead of hyphen",
    "\u2014": "em-dash instead of hyphen",
    "\u2018": "smart single quotes",
    "\u2019": "smart single quotes",
    "\u201c": "smart double quotes",
    "\u201d": "smart double quotes",
    "\u00ae": "registered symbol (may cause join mismatch)",
    "\u00a0": "non-breaking space",
}

_SQL_NUMERIC_TYPES: frozenset[str] = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "BIGINT",
        "HUGEINT",
        "REAL",
        "DOUBLE",
        "FLOAT",
        "DECIMAL",
        "NUMERIC",
    }
)

_NUMERIC_TYPE_ALIASES: dict[str, str] = {
    "INT": "INTEGER",
    "LONG": "BIGINT",
    "NUMERIC": "DECIMAL",
    "DOUBLE PRECISION": "DOUBLE",
    "FLOAT8": "DOUBLE",
}


# =====================================================================
# Pure Python Validation & Classification Helpers
# =====================================================================
def is_numeric_sql_type(dtype: str | None) -> bool:
    """Return True when a SQL or catalog column data type represents a numeric type."""
    if not isinstance(dtype, str) or not dtype.strip():
        return False
    normalized = " ".join(dtype.upper().strip().split())
    base = normalized.split("(", 1)[0].strip()
    canonical = _NUMERIC_TYPE_ALIASES.get(base, base)
    return canonical in _SQL_NUMERIC_TYPES


def is_valid_mdy_date(value: str) -> bool:
    """Validate whether a string represents a real calendar date in DD/MM/YYYY format.

    Args:
        value: Candidate date string to validate.

    Returns:
        True if ``value`` parses cleanly as a valid DD/MM/YYYY calendar date; False otherwise.
    """
    if not isinstance(value, str):
        return False
    try:
        datetime.strptime(value.strip(), MDY_DATE_FORMAT)
        return True
    except ValueError:
        return False


def inspect_special_characters(value: str) -> list[str]:
    """Detect Unicode typography characters known to cause join or normalization mismatches.

    Args:
        value: Text value to inspect.

    Returns:
        Sorted list of unique human-readable issue descriptions, or an empty list if clean.
    """
    if not isinstance(value, str):
        logger.debug(
            "Special character inspection skipped: unsupported input type",
            extra={"input_type": type(value).__name__},
        )
        return []

    findings = {
        description
        for character, description in SPECIAL_CHARACTER_FLAGS.items()
        if character in value
    }
    return sorted(findings)


def detect_date_format(value: str) -> str | None:
    """Identify the first matching structural date format pattern for a candidate string.

    Note:
        Because ``DD/MM/YYYY`` and ``MM/DD/YYYY`` share the same numeric shape
        (``^\\d{1,2}/\\d{1,2}/\\d{4}$``), ambiguous slash-separated dates will match
        ``DD/MM/YYYY`` first based on dictionary insertion order.

    Args:
        value: Candidate date string.

    Returns:
        Matching format label from ``DATE_FORMAT_PATTERNS``, or None if unrecognized.
    """
    if not isinstance(value, str):
        return None

    candidate = value.strip()
    for format_name, pattern in DATE_FORMAT_PATTERNS.items():
        if pattern.fullmatch(candidate):
            return format_name
    return None
