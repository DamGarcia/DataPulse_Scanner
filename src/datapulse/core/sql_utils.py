"""Reusable defense-in-depth SQL identifier validation and quoting primitives.

This module provides stateless, zero-dependency helpers for safely formatting SQL
identifiers (tables, schemas, views, catalogs, and columns) across all DataPulse
source adapters and check evaluators. Because SQL engines cannot parameterize
structural identifiers via `?` placeholders, every dynamic identifier must be
validated and double-quoted through these primitives before query assembly.
"""

import re

from datapulse.core.check_exceptions import CheckConfigurationError

# Canonical DataPulse naming rule for system-controlled SQL identifiers:
# must begin with an ASCII letter or underscore and contain only letters,
# digits, or underscores—blocking structural SQL injection and ambiguous syntax.
IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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
            requiring ANSI double-quote escaping.

    Returns:
        The validated identifier string unchanged.

    Raises:
        ValueError: If the identifier is empty, whitespace-only, contains null bytes,
            or violates `IDENTIFIER_PATTERN` when `strict_naming=True`.
    """
    if not isinstance(identifier, str) or not identifier or not identifier.strip():
        raise CheckConfigurationError(f"SQL {kind} identifier cannot be empty or whitespace-only.")

    # Reject null bytes to prevent C-string truncation discrepancies in underlying drivers
    if "\x00" in identifier:
        raise CheckConfigurationError(f"SQL {kind} identifier cannot contain null bytes.")

    if strict_naming and not IDENTIFIER_PATTERN.fullmatch(identifier):
        raise CheckConfigurationError(
            f"Invalid SQL {kind} identifier: {identifier!r}. "
            "Identifiers must start with a letter or underscore and contain only "
            "alphanumeric characters and underscores."
        )

    return identifier


def quote_column(column_name: str) -> str:
    """Validate and double-quote a single SQL column identifier."""
    try:
        return quote_identifier(column_name, kind="column")
    except ValueError as exc:
        raise CheckConfigurationError(str(exc)) from exc


def quote_relation(relation_name: str) -> str:
    """Validate and quote a 1-part view/table name or 3-part catalog.schema.table."""
    if not isinstance(relation_name, str) or not relation_name.strip():
        raise CheckConfigurationError("SQL view name cannot be empty.")

    parts = relation_name.split(".")
    try:
        if len(parts) == 1:
            return quote_identifier(parts[0], kind="view")
        if len(parts) == 3:
            return format_qualified_table(
                catalog_name=parts[0],
                schema_name=parts[1],
                table_name=parts[2],
            )
    except ValueError as exc:
        raise CheckConfigurationError(str(exc)) from exc

    raise CheckConfigurationError(
        f"Invalid view name: '{relation_name}'. Must be a single identifier "
        "or a 3-part Unity Catalog identifier ('catalog.schema.table')."
    )


def quote_identifier(
    identifier: str,
    *,
    kind: str = "identifier",
    strict_naming: bool = True,
) -> str:
    """Validate and wrap a SQL identifier in ANSI SQL double quotes.

    Embedded double quotes are doubled (`"` -> `""`) in accordance with the ANSI SQL
    standard so an identifier can never escape its quoted SQL boundary, even when
    `strict_naming=False` is used for external schema column names.
    """
    validated = validate_identifier(identifier, kind=kind, strict_naming=strict_naming)
    escaped = validated.replace('"', '""')
    return f'"{escaped}"'


def format_qualified_table(
    *,
    table_name: str,
    schema_name: str = "main",
    catalog_name: str | None = None,
) -> str:
    """Safely assemble a qualified SQL table reference (`[catalog.]"schema"."table"`).

    Validates and quotes each structural segment independently before joining with `.`
    so no catalog, schema, or table name can introduce additional SQL syntax.
    """
    if table_name is None:
        raise CheckConfigurationError("Required SQL table identifier cannot be None.")
    if schema_name is None:
        raise CheckConfigurationError("Required SQL schema identifier cannot be None.")

    parts: list[str] = []
    if catalog_name is not None:
        parts.append(quote_identifier(catalog_name, kind="catalog"))

    parts.append(quote_identifier(schema_name, kind="schema"))
    parts.append(quote_identifier(table_name, kind="table"))
    return ".".join(parts)
