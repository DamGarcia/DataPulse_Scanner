"""Compiled regular expressions and domain format validators."""

from __future__ import annotations

import re

# Regex patterns for anomalous formatting
RE_MULTI_SPACE = re.compile(r"  +")
RE_SPECIAL_CHAR = re.compile(r"[\u2013\u2014\u2018\u2019\u201c\u201d\u00ae\u00a0]")
RE_EMBEDDED_UOM = re.compile(
    r"^[0-9\.\-\s]+(mg/[mM][lL]|\s*%\s*$|\s*[pP][hH]$|\s*[kK][dD]a|\s*[cC][fF][uU]|\s*[mM][pP][aA]|\s*[cC][pP]$)"
)
RE_CRITERIA_SYMBOLS = re.compile(r"[\u2265\u2264\u2013]|\d\s+%")
RE_SLASH_SPACING = re.compile(r"\d\s*[/]\s*\d")

DATE_FORMAT_PATTERNS = {
    "YYYY-MM-DD": re.compile(r"^\d{4}-\d{2}-\d{2}"),
    "DD/MM/YYYY": re.compile(r"^\d{2}/\d{2}/\d{4}"),
    "DD-Mon-YYYY": re.compile(r"^\d{1,2}-[A-Za-z]{3}-\d{4}"),
    "DD Mon YYYY": re.compile(r"^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}"),
    "Mon DD, YYYY": re.compile(r"^[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}"),
    "YYYYMMDD": re.compile(r"^[0-9]{8}[^0-9]"),
    "DD.MM.YYYY": re.compile(r"^\d{2}\.\d{2}\.\d{4}"),
}


def is_valid_mdy_date(value: str) -> bool:
    """Validate strict adherence to M/d/yyyy format without zero-padding."""
    parts = str(value).strip().split("/")
    if len(parts) != 3:
        return False
    month_s, day_s, year_s = parts
    if len(month_s) > 1 and month_s[0] == "0":
        return False
    if len(day_s) > 1 and day_s[0] == "0":
        return False
    if len(year_s) != 4:
        return False
    try:
        m, d, y = int(month_s), int(day_s), int(year_s)
    except ValueError:
        return False
    return 1 <= m <= 12 and 1 <= d <= 31 and 1900 <= y <= 2100


def inspect_special_characters(value: str) -> list[str]:
    """Identify disallowed typography or smart characters in an input string."""
    flags = []
    special_char = str(value)
    if "\u2013" in special_char:
        flags.append("en-dash instead of hyphen")
    if "\u2014" in special_char:
        flags.append("em-dash instead of hyphen")
    if "\u2018" in special_char or "\u2019" in special_char:
        flags.append("smart single quotes")
    if "\u201c" in special_char or "\u201d" in special_char:
        flags.append("smart double quotes")
    if "\u00ae" in special_char:
        flags.append("registered symbol (may cause join mismatch)")
    if "\u00a0" in special_char:
        flags.append("non-breaking space")
    return flags
