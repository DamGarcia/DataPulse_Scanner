"""Reusable identifier validation, SQL quoting, and data-type normalization helpers."""

from __future__ import annotations

import re
from typing import Any

from datapulse.core.check_exceptions import CheckConfigurationError

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_BASE_TYPE_ALIASES: dict[str, str] = {
    "BOOL": "BOOLEAN",
    "INT": "INTEGER",
    "LONG": "BIGINT",
    "STRING": "VARCHAR",
    "TEXT": "VARCHAR",
    "NUMERIC": "DECIMAL",
    "DOUBLE PRECISION": "DOUBLE",
    "FLOAT8": "DOUBLE",
}

_PARAMETRIZED_RE = re.compile(r"^([A-Z_]+)\s*\(([^)]*)\)$")
_ALLOWED_QUOTE_CHARS: frozenset[str] = frozenset({'"', "`"})


def normalize_dtype(dtype: Any) -> str:
    """Normalize SQL/Spark data type strings into a canonical representation."""
    if not isinstance(dtype, str):
        raise ValueError(f"Data type must be a string, got {type(dtype).__name__}.")

    raw = " ".join(dtype.upper().strip().split())
    if not raw:
        raise ValueError("Data type cannot be empty.")

    match = _PARAMETRIZED_RE.fullmatch(raw)
    if match:
        base_name, params = match.group(1), match.group(2)
        canonical_base = _BASE_TYPE_ALIASES.get(base_name, base_name)
        normalized_params = ",".join(part.strip() for part in params.split(","))
        return f"{canonical_base}({normalized_params})"

    return _BASE_TYPE_ALIASES.get(raw, raw)


def validate_sql_identifier(identifier: str) -> str:
    """Validate a conventional, unquoted SQL identifier."""
    if not isinstance(identifier, str) or not identifier.strip():
        raise CheckConfigurationError(
            "SQL identifier cannot be empty or whitespace-only."
        )

    normalized = identifier.strip()

    if "\x00" in normalized:
        raise CheckConfigurationError("SQL identifier cannot contain null bytes.")

    if not IDENTIFIER_PATTERN.fullmatch(normalized):
        raise CheckConfigurationError(
            f"Invalid SQL identifier: {identifier!r}. "
            "Identifiers must start with a letter or underscore and contain "
            "only alphanumeric characters and underscores."
        )

    return normalized


def validate_column_name(column_name: str) -> str:
    """Validate a logical database column name."""
    if not isinstance(column_name, str) or not column_name.strip():
        raise CheckConfigurationError(
            "SQL column name cannot be empty or whitespace-only."
        )

    normalized = column_name.strip()

    if "\x00" in normalized:
        raise CheckConfigurationError("SQL column name cannot contain null bytes.")

    if '"' in normalized:
        raise CheckConfigurationError("SQL column name cannot contain double quotes.")

    return normalized


def validate_identifier(
    identifier: str,
    *,
    kind: str = "identifier",
    strict_naming: bool = True,
) -> str:
    """Validate an Identifier (strict naming) or ColumnName (when strict_naming=False)."""
    if not isinstance(identifier, str) or not identifier.strip():
        raise CheckConfigurationError(
            f"SQL {kind} identifier cannot be empty or whitespace-only."
        )
    if "\x00" in identifier:
        raise CheckConfigurationError(
            f"SQL {kind} identifier cannot contain null bytes."
        )
    if strict_naming and not IDENTIFIER_PATTERN.fullmatch(identifier):
        raise CheckConfigurationError(
            f"Invalid SQL {kind} identifier: {identifier!r}. "
            "Identifiers must start with a letter or underscore and contain only "
            "alphanumeric characters and underscores."
        )
    return identifier


def quote_identifier(
    identifier: str,
    *,
    kind: str = "identifier",
    strict_naming: bool = True,
    quote_char: str = '"',
) -> str:
    """Safely quote a validated SQL identifier."""
    if quote_char not in _ALLOWED_QUOTE_CHARS:
        raise CheckConfigurationError(
            f"Invalid SQL quote character: {quote_char!r}. Expected ' or `"
        )

    validated = validate_identifier(
        identifier,
        kind=kind,
        strict_naming=strict_naming,
    )
    escaped = validated.replace(quote_char, quote_char * 2)
    return f"{quote_char}{escaped}{quote_char}"


def quote_column(
    column_name: str,
    *,
    strict_naming: bool = True,
    quote_char: str = '"',
) -> str:
    """Validate and quote a single SQL column identifier."""
    return quote_identifier(
        column_name,
        kind="column",
        strict_naming=strict_naming,
        quote_char=quote_char,
    )


def mkv_number_pattern(mkv_number: str) -> str | None:
    """Return a regex matching every spelling of an MKV number in lowercased, trimmed data.

    'MK/V-2001' (the UI format) matches MK, MKV and V values. 'mk2001' matches MK
    and MKV values, and 'v2001' matches only V values.
    Returns None when the input is not a single prefix followed by digits.
    """
    match = re.fullmatch(r"(mk/v|mkv?|v)[- ]*([0-9]+)", mkv_number.strip().lower())
    if match is None:
        return None
    prefix, number = match.groups()
    prefix = {"mk/v": "(mkv?|v)", "v": "v"}.get(prefix, "mkv?")
    return f"^{prefix}[- ]*{number}$"


def quote_char_for_dialect(dialect: str) -> str:
    return "`" if dialect == "databricks" else '"'


def quote_relation(relation_name: str, *, quote_char: str = '"') -> str:
    """Validate and quote a 1-part view/table or 3-part catalog.schema.table identifier."""
    if not isinstance(relation_name, str) or not relation_name.strip():
        raise CheckConfigurationError("SQL view name cannot be empty.")

    parts = relation_name.split(".")
    if len(parts) == 1:
        return quote_identifier(parts[0], kind="view", quote_char=quote_char)
    if len(parts) == 3:
        return format_qualified_table(
            catalog_name=parts[0],
            schema_name=parts[1],
            table_name=parts[2],
            quote_char=quote_char,
        )

    raise CheckConfigurationError(
        f"Invalid view name: '{relation_name}'. Must be a single identifier "
        "or a 3-part Unity Catalog identifier ('catalog.schema.table')."
    )


def format_qualified_table(
    *,
    table_name: str,
    schema_name: str = "main",
    catalog_name: str | None = None,
    quote_char: str = '"',
) -> str:
    """Validate and quote each structural segment of a `[catalog.]schema.table` reference."""
    if table_name is None:
        raise CheckConfigurationError("Required SQL table identifier cannot be None.")
    if schema_name is None:
        raise CheckConfigurationError("Required SQL schema identifier cannot be None.")

    parts: list[str] = []
    if catalog_name is not None:
        parts.append(
            quote_identifier(catalog_name, kind="catalog", quote_char=quote_char)
        )
    parts.append(quote_identifier(schema_name, kind="schema", quote_char=quote_char))
    parts.append(quote_identifier(table_name, kind="table", quote_char=quote_char))
    return ".".join(parts)
