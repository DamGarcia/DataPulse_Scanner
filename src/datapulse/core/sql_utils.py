"""Reusable defense-in-depth SQL identifier validation and quoting primitives.

This module provides stateless, zero-dependency helpers for safely formatting SQL
identifiers (tables, schemas, views, catalogs, and columns) and normalizing data
type names across DataPulse source adapters and check evaluators. Because SQL
engines cannot parameterize structural identifiers via `?` placeholders, dynamic
identifiers must be validated and quoted before query assembly.
"""

from __future__ import annotations

import re
from typing import Any

from datapulse.core.check_exceptions import CheckConfigurationError

# Canonical DataPulse naming rule for system-controlled SQL identifiers:
# must begin with an ASCII letter or underscore and contain only letters,
# digits, or underscores—blocking structural SQL injection and ambiguous syntax.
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


def validate_identifier(
    identifier: str,
    *,
    kind: str = "identifier",
    strict_naming: bool = True,
) -> str:
    """Validate that a string is non-empty, null-byte-free, and safe as a SQL identifier.

    Args:
        identifier: Raw identifier string (e.g., column, table, schema, or view name).
        kind: Contextual label used in error messages (e.g., 'column', 'view', 'table').
        strict_naming: When True (default), enforces `IDENTIFIER_PATTERN`. Set to False
            only for user-supplied tabular column headers (e.g., CSV headers like
            "Customer ID") that may contain spaces or punctuation while still
            requiring quote escaping.

    Returns:
        The validated identifier string unchanged.

    Raises:
        CheckConfigurationError: If the identifier is empty, whitespace-only, contains
            null bytes, or violates `IDENTIFIER_PATTERN` when `strict_naming=True`.
    """
    if not isinstance(identifier, str) or not identifier or not identifier.strip():
        raise CheckConfigurationError(
            f"SQL {kind} identifier cannot be empty or whitespace-only."
        )

    # Reject null bytes to prevent C-string truncation discrepancies in underlying drivers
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
    """Validate and wrap a SQL identifier using the specified quote character.

    Embedded quote characters are doubled so an identifier can never escape its
    quoted SQL boundary, even when `strict_naming=False` is used for external
    schema column names.
    """
    if quote_char not in _ALLOWED_QUOTE_CHARS:
        raise CheckConfigurationError(f"Unsupported quote character: {quote_char!r}.")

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


def quote_relation(relation_name: str, *, quote_char: str = '"') -> str:
    """Validate and quote a 1-part view/table name or 3-part catalog.schema.table."""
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
    """Safely assemble a qualified SQL table reference (`[catalog.]schema.table`).

    Validates and quotes each structural segment independently before joining with `.`
    so no catalog, schema, or table name can introduce additional SQL syntax.
    """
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
