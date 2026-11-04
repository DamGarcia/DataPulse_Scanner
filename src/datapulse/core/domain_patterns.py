"""
Provides reusable regular expressions and validation utilities used by
data quality, normalization, and ingestion workflows.

Responsibilities:
- Detect formatting anomalies that commonly impact matching operations.
- Identify Unicode typography characters that may introduce data quality issues.
- Classify common date string formats.
- Validate strict domain-specific date requirements.

Design Considerations:
- All regular expressions are compiled once at module import time.
- Patterns are intentionally simple to avoid regex backtracking risks.
- Validation functions do not mutate input values.
- Logging is limited to sanitized diagnostic information to avoid
  accidental disclosure of business or user-provided data.

This module performs validation and detection only. Normalization and
remediation should occur in dedicated transformation components.
"""

from __future__ import annotations

import logging
import re
from datetime import date

logger = logging.getLogger(__name__)

# Formatting anomaly detection patterns

RE_MULTI_SPACE = re.compile(r" {2,}")

RE_SPECIAL_CHAR = re.compile(
    r"[\u2013\u2014\u2018\u2019\u201c\u201d\u00ae\u00a0]"
)

RE_EMBEDDED_UOM = re.compile(
    r"^[0-9.\-\s]+"
    r"(mg/[mM][lL]"
    r"|\s*%\s*$"
    r"|\s*[pP][hH]$"
    r"|\s*[kK][dD][aA]$"
    r"|\s*[cC][fF][uU]$"
    r"|\s*[mM][pP][aA]$"
    r"|\s*[cC][pP]$)"
)

RE_CRITERIA_SYMBOLS = re.compile(r"[\u2265\u2264\u2013]|\d\s+%")

RE_SLASH_SPACING = re.compile(r"\d\s*/\s*\d")


# Date format classification patterns.
#
# These patterns are intended for format recognition only and should not
# be treated as calendar validation.

DATE_FORMAT_PATTERNS: dict[str, re.Pattern[str]] = {
    "YYYY-MM-DD": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    "DD/MM/YYYY": re.compile(r"^\d{2}/\d{2}/\d{4}$"),
    "DD-Mon-YYYY": re.compile(r"^\d{1,2}-[A-Za-z]{3}-\d{4}$"),
    "DD Mon YYYY": re.compile(r"^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}$"),
    "Mon DD, YYYY": re.compile(r"^[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}$"),
    "YYYYMMDD": re.compile(r"^\d{8}$"),
    "DD.MM.YYYY": re.compile(r"^\d{2}\.\d{2}\.\d{4}$"),
}


# Centralized mapping ensures the regex definition and descriptive
# reporting remain synchronized.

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


def is_valid_mdy_date(value: str    # Candidate date string
                      ) -> bool:
    """
    Validate a date using strict M/d/yyyy formatting rules.

    Business Rules:
    - Month and day must not contain leading zeros.
    - Year must contain exactly four digits.
    - Accepted year range is 1900-2100 inclusive.
    - Input must represent a valid calendar date.

    Examples:
        1/5/2024   -> True
        01/5/2024  -> False
        2/29/2024  -> True
        2/29/2023  -> False

    Returns:
        True when the value satisfies all formatting and calendar
        validation requirements; otherwise False.
    """
    if not isinstance(value, str):
        logger.debug(
            "Date validation failed: unsupported input type",
            extra={"input_type": type(value).__name__},
        )
        return False

    parts = value.strip().split("/")

    if len(parts) != 3:
        return False

    month_s, day_s, year_s = parts

    # Business requirement: no zero-padded month/day values.
    if len(month_s) > 1 and month_s.startswith("0"):
        return False

    if len(day_s) > 1 and day_s.startswith("0"):
        return False

    if len(year_s) != 4:
        return False

    try:
        month = int(month_s)
        day = int(day_s)
        year = int(year_s)
    except ValueError:
        return False

    if not 1900 <= year <= 2100:
        return False

    try:
        date(year, month, day)
    except ValueError:
        return False

    return True


def inspect_special_characters(value: str   # Text value to inspect
                               ) -> list[str]:
    """
    Detect Unicode typography characters known to cause matching,
    normalization, or interoperability issues.

    These characters are frequently introduced by word processors,
    document exports, copy/paste operations, and external vendor
    systems that use typographic punctuation rather than plain ASCII.

    Returns:
        A list of human-readable issue descriptions. An empty list
        indicates no supported special-character issues were found.

    Notes:
        - The input value is not modified.
        - Duplicate findings are removed.
        - Returned messages are intended for validation reporting.
    """
    if not isinstance(value, str):
        logger.debug(
            "Special character inspection skipped: unsupported input type",
            extra={"input_type": type(value).__name__},
        )
        return []

    findings: set[str] = set()

    for character, description in SPECIAL_CHARACTER_FLAGS.items():
        if character in value:
            findings.add(description)

    return sorted(findings)


def detect_date_format(value: str   # Candidate date string
                       ) -> str | None:
    """
    Identify the first matching supported date format.

    This function performs format classification only and does not
    validate whether the date represents a valid calendar value.

    Returns:
        The format name from DATE_FORMAT_PATTERNS when a match is found;
        otherwise None.
    """
    if not isinstance(value, str):
        return None

    candidate = value.strip()

    for format_name, pattern in DATE_FORMAT_PATTERNS.items():
        if pattern.fullmatch(candidate):
            return format_name

    return None