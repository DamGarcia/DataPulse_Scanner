"""Unit tests for SQL identifier validation, quoting, and type normalization utilities.

Verifies:
    - SQL data-type alias normalization and canonical type preservation.
    - Case, whitespace, and parameterized data-type normalization.
    - Rejection of empty and non-string data-type values.
    - Column-name validation, trimming, and invalid character rejection.
    - Strict and relaxed SQL identifier naming rules.
    - Null-byte rejection and identifier error context preservation.
    - Identifier quoting, custom quote characters, and embedded quote escaping.
    - Column quoting and dialect-specific quote character selection.
    - Qualified relation formatting and segment validation.
    - Catalog, schema, and table name validation in qualified table formatting.
    - Consistent configuration error handling across SQL utilities.
"""

import pytest

from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.sql_utils import (
    format_qualified_table,
    normalize_dtype,
    quote_char_for_dialect,
    quote_column,
    quote_identifier,
    quote_relation,
    validate_column_name,
    validate_identifier,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105

class TestNormalizeDtype:
    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            ("BOOL", "BOOLEAN"),
            ("INT", "INTEGER"),
            ("LONG", "BIGINT"),
            ("STRING", "VARCHAR"),
            ("TEXT", "VARCHAR"),
            ("NUMERIC", "DECIMAL"),
            ("DOUBLE PRECISION", "DOUBLE"),
            ("FLOAT8", "DOUBLE"),
        ],
    )
    def test_normalizes_base_type_aliases(self, dtype, expected):
        assert normalize_dtype(dtype) == expected

    @pytest.mark.parametrize(
        "dtype",
        [
            "BOOLEAN",
            "INTEGER",
            "BIGINT",
            "VARCHAR",
            "DECIMAL",
            "DOUBLE",
            "DATE",
            "TIMESTAMP",
        ],
    )
    def test_preserves_canonical_types(self, dtype):
        assert normalize_dtype(dtype) == dtype

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            (" int ", "INTEGER"),
            ("double   precision", "DOUBLE"),
            (" varchar ", "VARCHAR"),
            ("BoOlEaN", "BOOLEAN"),
            ("  timestamp  ", "TIMESTAMP"),
        ],
    )
    def test_normalizes_case_and_whitespace(self, dtype, expected):
        assert normalize_dtype(dtype) == expected

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            ("VARCHAR(255)", "VARCHAR(255)"),
            ("STRING(255)", "VARCHAR(255)"),
            ("NUMERIC(10,2)", "DECIMAL(10,2)"),
            ("DECIMAL(18, 4)", "DECIMAL(18,4)"),
            ("CHAR(10)", "CHAR(10)"),
            ("INT(11)", "INTEGER(11)"),
        ],
    )
    def test_normalizes_parameterized_types(self, dtype, expected):
        assert normalize_dtype(dtype) == expected

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            ("varchar ( 255 )", "VARCHAR(255)"),
            ("decimal ( 10 , 2 )", "DECIMAL(10,2)"),
            ("char  (  10  )", "CHAR(10)"),
        ],
    )
    def test_normalizes_parameterized_type_whitespace(self, dtype, expected):
        assert normalize_dtype(dtype) == expected

    @pytest.mark.parametrize(
        "dtype",
        [
            None,
            123,
            True,
            [],
            {},
        ],
    )
    def test_rejects_non_string_values(self, dtype):
        with pytest.raises(ValueError, match="must be a string"):
            normalize_dtype(dtype)

    @pytest.mark.parametrize(
        "dtype",
        [
            "",
            " ",
            "\t",
            "\n",
        ],
    )
    def test_rejects_empty_values(self, dtype):
        with pytest.raises(ValueError, match="cannot be empty"):
            normalize_dtype(dtype)


class TestValidateColumnName:
    @pytest.mark.parametrize(
        "column_name",
        [
            "customer",
            "customer_id",
            "_internal",
            "column123",
            "A1",
            "_",
            "Column_Name_123",
        ],
    )
    def test_accepts_valid_column_names(self, column_name):
        assert validate_column_name(column_name) == column_name

    @pytest.mark.parametrize(
        ("column_name", "expected"),
        [
            (" customer ", "customer"),
            ("\tcustomer_id\n", "customer_id"),
            ("  _internal  ", "_internal"),
        ],
    )
    def test_returns_stripped_column_name(self, column_name, expected):
        assert validate_column_name(column_name) == expected

    @pytest.mark.parametrize(
        "column_name",
        [
            "",
            " ",
            "\t",
            "\n",
        ],
    )
    def test_rejects_empty_values(self, column_name):
        with pytest.raises(
            CheckConfigurationError,
            match="cannot be empty",
        ):
            validate_column_name(column_name)

    @pytest.mark.parametrize(
        "column_name",
        [
            None,
            123,
            True,
            [],
            {},
        ],
    )
    def test_rejects_non_string_values(self, column_name):
        with pytest.raises(CheckConfigurationError):
            validate_column_name(column_name)

    @pytest.mark.parametrize(
        "column_name",
        [
            "customer\x00",
            "customer_id\x00suffix",
        ],
    )
    def test_rejects_null_bytes(self, column_name):
        with pytest.raises(
            CheckConfigurationError,
            match="null bytes",
        ):
            validate_column_name(column_name)

    @pytest.mark.parametrize(
        "column_name",
        [
            "customer name",
            "customer-name",
            "customer.name",
            "1customer",
            "customer;DROP",
            "customer\nname",
            '"customer"',
            "customer' OR '1'='1",
            "café",
        ],
    )
    def test_rejects_invalid_identifiers(self, column_name):
        with pytest.raises(CheckConfigurationError):
            validate_column_name(column_name)


class TestValidateIdentifier:
    @pytest.mark.parametrize(
        "identifier",
        [
            "customer",
            "customer_id",
            "_internal",
            "column123",
            "A1",
            "_",
        ],
    )
    def test_accepts_valid_identifiers(self, identifier):
        assert validate_identifier(identifier) == identifier

    @pytest.mark.parametrize(
        "identifier",
        [
            " ",
            "customer name",
            "customer;DROP TABLE users",
            "customer--",
            "customer/*comment*/",
            '"customer"',
            "customer.name",
            "customer' OR '1'='1",
            "1customer",
            "customer-name",
            "café",
            "customer\n",
        ],
    )
    def test_rejects_invalid_identifiers(self, identifier):
        with pytest.raises(CheckConfigurationError):
            validate_identifier(identifier)

    def test_returns_original_identifier(self):
        identifier = "customer_id"
        assert validate_identifier(identifier) is identifier

    @pytest.mark.parametrize(
        "identifier",
        [
            "",
            " ",
            "\t",
            "\n",
        ],
    )
    def test_rejects_empty_values(self, identifier):
        with pytest.raises(
            CheckConfigurationError,
            match="cannot be empty",
        ):
            validate_identifier(identifier)

    @pytest.mark.parametrize(
        "identifier",
        [
            None,
            123,
            True,
            [],
            {},
        ],
    )
    def test_rejects_non_string_values(self, identifier):
        with pytest.raises(CheckConfigurationError):
            validate_identifier(identifier)

    @pytest.mark.parametrize(
        "identifier",
        [
            "customer\x00",
            "customer_id\x00suffix",
        ],
    )
    def test_rejects_null_bytes(self, identifier):
        with pytest.raises(
            CheckConfigurationError,
            match="null bytes",
        ):
            validate_identifier(identifier)

    @pytest.mark.parametrize(
        "identifier",
        [
            "customer name",
            "customer-name",
            "customer.name",
            "customer-name_123",
            "customer;DROP TABLE users",
            '"customer"',
        ],
    )
    def test_allows_relaxed_naming(self, identifier):
        assert (
            validate_identifier(
                identifier,
                strict_naming=False,
            )
            == identifier
        )

    @pytest.mark.parametrize(
        "identifier",
        [
            "",
            " ",
            "\t",
            "\n",
        ],
    )
    def test_relaxed_naming_still_rejects_empty_values(self, identifier):
        with pytest.raises(CheckConfigurationError):
            validate_identifier(
                identifier,
                strict_naming=False,
            )

    @pytest.mark.parametrize(
        "identifier",
        [
            "customer\x00",
            "customer\x00suffix",
        ],
    )
    def test_relaxed_naming_still_rejects_null_bytes(self, identifier):
        with pytest.raises(CheckConfigurationError, match="null bytes"):
            validate_identifier(
                identifier,
                strict_naming=False,
            )

    def test_strict_naming_rejects_surrounding_whitespace(self):
        with pytest.raises(CheckConfigurationError):
            validate_identifier(" customer ")

    def test_relaxed_naming_preserves_surrounding_whitespace(self):
        identifier = " customer "
        assert (
            validate_identifier(
                identifier,
                strict_naming=False,
            )
            == identifier
        )

    @pytest.mark.parametrize(
        "kind",
        [
            "table",
            "schema",
            "catalog",
            "column",
        ],
    )
    def test_includes_custom_kind_in_errors(self, kind):
        with pytest.raises(
            CheckConfigurationError,
            match=f"SQL {kind} identifier",
        ):
            validate_identifier(
                "invalid-name",
                kind=kind,
            )


class TestQuoteIdentifier:
    @pytest.mark.parametrize(
        ("identifier", "expected"),
        [
            ("customer", '"customer"'),
            ("customer_id", '"customer_id"'),
            ("_internal", '"_internal"'),
            ("column123", '"column123"'),
        ],
    )
    def test_quotes_valid_identifiers(self, identifier, expected):
        assert quote_identifier(identifier) == expected

    @pytest.mark.parametrize(
        ("identifier", "expected"),
        [
            ("customer", "`customer`"),
            ("customer_id", "`customer_id`"),
        ],
    )
    def test_supports_backtick_quoting(self, identifier, expected):
        assert (
            quote_identifier(
                identifier,
                quote_char="`",
            )
            == expected
        )

    @pytest.mark.parametrize(
        ("identifier", "quote_char", "expected"),
        [
            (
                'customer"name',
                '"',
                '"customer""name"',
            ),
            (
                "customer`name",
                "`",
                "`customer``name`",
            ),
        ],
    )
    def test_escapes_embedded_quote_characters(
        self,
        identifier,
        quote_char,
        expected,
    ):
        assert (
            quote_identifier(
                identifier,
                strict_naming=False,
                quote_char=quote_char,
            )
            == expected
        )

    @pytest.mark.parametrize(
        "quote_char",
        [
            "'",
            "[",
            "]",
            "",
            None,
        ],
    )
    def test_rejects_unsupported_quote_characters(self, quote_char):
        with pytest.raises(
            CheckConfigurationError,
            match="Unsupported quote character",
        ):
            quote_identifier(
                "customer",
                quote_char=quote_char,
            )

    def test_forwards_strict_naming(self):
        with pytest.raises(CheckConfigurationError):
            quote_identifier("customer-name")

        assert (
            quote_identifier(
                "customer-name",
                strict_naming=False,
            )
            == '"customer-name"'
        )

    def test_forwards_identifier_kind(self):
        with pytest.raises(
            CheckConfigurationError,
            match="SQL table identifier",
        ):
            quote_identifier(
                "invalid-name",
                kind="table",
            )

    def test_rejects_null_bytes_with_relaxed_naming(self):
        with pytest.raises(
            CheckConfigurationError,
            match="null bytes",
        ):
            quote_identifier(
                "customer\x00name",
                strict_naming=False,
            )


class TestQuoteColumn:
    @pytest.mark.parametrize(
        ("column_name", "expected"),
        [
            ("customer", '"customer"'),
            ("customer_id", '"customer_id"'),
            ("_internal", '"_internal"'),
        ],
    )
    def test_quotes_valid_column_names(self, column_name, expected):
        assert quote_column(column_name) == expected

    def test_supports_backtick_quoting(self):
        assert (
            quote_column(
                "customer",
                quote_char="`",
            )
            == "`customer`"
        )

    def test_supports_relaxed_naming(self):
        assert (
            quote_column(
                "customer-name",
                strict_naming=False,
            )
            == '"customer-name"'
        )

    @pytest.mark.parametrize(
        "column_name",
        [
            "customer name",
            "customer-name",
            "customer.name",
            "1customer",
        ],
    )
    def test_rejects_invalid_column_names(self, column_name):
        with pytest.raises(CheckConfigurationError):
            quote_column(column_name)

    def test_rejects_null_bytes_with_relaxed_naming(self):
        with pytest.raises(CheckConfigurationError, match="null bytes"):
            quote_column(
                "customer\x00name",
                strict_naming=False,
            )


class TestQuoteCharForDialect:
    def test_returns_backtick_for_databricks(self):
        assert quote_char_for_dialect("databricks") == "`"

    @pytest.mark.parametrize(
        "dialect",
        [
            "postgresql",
            "mysql",
            "sqlite",
            "spark",
            "unknown",
            "",
        ],
    )
    def test_returns_double_quote_for_other_dialects(self, dialect):
        assert quote_char_for_dialect(dialect) == '"'

    @pytest.mark.parametrize(
        "dialect",
        [
            "DATABRICKS",
            "Databricks",
            "databricks ",
        ],
    )
    def test_uses_case_sensitive_dialect_matching(self, dialect):
        assert quote_char_for_dialect(dialect) == '"'


class TestQuoteRelation:
    @pytest.mark.parametrize(
        ("relation_name", "expected"),
        [
            ("customers", '"customers"'),
            ("customer_data", '"customer_data"'),
            ("_internal", '"_internal"'),
        ],
    )
    def test_quotes_single_part_relation(self, relation_name, expected):
        assert quote_relation(relation_name) == expected

    @pytest.mark.parametrize(
        ("relation_name", "expected"),
        [
            (
                "main.analytics.customers",
                '"main"."analytics"."customers"',
            ),
            (
                "catalog_1.schema_1.table_1",
                '"catalog_1"."schema_1"."table_1"',
            ),
        ],
    )
    def test_quotes_three_part_relation(self, relation_name, expected):
        assert quote_relation(relation_name) == expected

    def test_supports_backtick_quoting(self):
        assert (
            quote_relation(
                "main.analytics.customers",
                quote_char="`",
            )
            == "`main`.`analytics`.`customers`"
        )

    @pytest.mark.parametrize(
        "relation_name",
        [
            "",
            " ",
            "\t",
            "\n",
        ],
    )
    def test_rejects_empty_relation_names(self, relation_name):
        with pytest.raises(
            CheckConfigurationError,
            match="cannot be empty",
        ):
            quote_relation(relation_name)

    @pytest.mark.parametrize(
        "relation_name",
        [
            None,
            123,
            True,
            [],
            {},
        ],
    )
    def test_rejects_non_string_relation_names(self, relation_name):
        with pytest.raises(CheckConfigurationError):
            quote_relation(relation_name)

    @pytest.mark.parametrize(
        "relation_name",
        [
            "catalog.schema",
            "a.b.c.d",
            "a.b.c.d.e",
            "a..b",
            ".schema.table",
            "catalog.schema.",
        ],
    )
    def test_rejects_invalid_segment_counts_or_empty_segments(
        self,
        relation_name,
    ):
        with pytest.raises(CheckConfigurationError):
            quote_relation(relation_name)

    @pytest.mark.parametrize(
        "relation_name",
        [
            "catalog.schema-name.table",
            "catalog.schema.table-name",
            "catalog.schema.table name",
            "catalog-name.schema.table",
            "1catalog.schema.table",
        ],
    )
    def test_rejects_invalid_relation_segments(self, relation_name):
        with pytest.raises(CheckConfigurationError):
            quote_relation(relation_name)

    def test_rejects_surrounding_whitespace(self):
        with pytest.raises(CheckConfigurationError):
            quote_relation(" customers ")

    def test_rejects_null_bytes_in_relation_segments(self):
        with pytest.raises(CheckConfigurationError, match="null bytes"):
            quote_relation("catalog.schema.table\x00")


class TestFormatQualifiedTable:
    def test_formats_table_with_default_schema(self):
        assert (
            format_qualified_table(
                table_name="customers",
            )
            == '"main"."customers"'
        )

    def test_formats_table_with_explicit_schema(self):
        assert (
            format_qualified_table(
                table_name="customers",
                schema_name="analytics",
            )
            == '"analytics"."customers"'
        )

    def test_formats_table_with_catalog(self):
        assert (
            format_qualified_table(
                catalog_name="main_catalog",
                schema_name="analytics",
                table_name="customers",
            )
            == '"main_catalog"."analytics"."customers"'
        )

    def test_omits_catalog_when_none(self):
        assert (
            format_qualified_table(
                catalog_name=None,
                schema_name="analytics",
                table_name="customers",
            )
            == '"analytics"."customers"'
        )

    def test_supports_backtick_quoting(self):
        assert (
            format_qualified_table(
                catalog_name="main_catalog",
                schema_name="analytics",
                table_name="customers",
                quote_char="`",
            )
            == "`main_catalog`.`analytics`.`customers`"
        )

    def test_rejects_none_table_name(self):
        with pytest.raises(
            CheckConfigurationError,
            match="table identifier cannot be None",
        ):
            format_qualified_table(
                table_name=None,
            )

    def test_rejects_none_schema_name(self):
        with pytest.raises(
            CheckConfigurationError,
            match="schema identifier cannot be None",
        ):
            format_qualified_table(
                table_name="customers",
                schema_name=None,
            )

    @pytest.mark.parametrize(
        "table_name",
        [
            "",
            " ",
            "\t",
        ],
    )
    def test_rejects_empty_table_names(self, table_name):
        with pytest.raises(CheckConfigurationError):
            format_qualified_table(
                table_name=table_name,
            )

    @pytest.mark.parametrize(
        "schema_name",
        [
            "",
            " ",
            "\t",
        ],
    )
    def test_rejects_empty_schema_names(self, schema_name):
        with pytest.raises(CheckConfigurationError):
            format_qualified_table(
                table_name="customers",
                schema_name=schema_name,
            )

    @pytest.mark.parametrize(
        "catalog_name",
        [
            "",
            " ",
            "catalog-name",
            "catalog.name",
            "1catalog",
        ],
    )
    def test_rejects_invalid_catalog_names(self, catalog_name):
        with pytest.raises(CheckConfigurationError):
            format_qualified_table(
                catalog_name=catalog_name,
                table_name="customers",
            )

    @pytest.mark.parametrize(
        "schema_name",
        [
            "schema-name",
            "schema.name",
            "1schema",
        ],
    )
    def test_rejects_invalid_schema_names(self, schema_name):
        with pytest.raises(CheckConfigurationError):
            format_qualified_table(
                schema_name=schema_name,
                table_name="customers",
            )

    @pytest.mark.parametrize(
        "table_name",
        [
            "table-name",
            "table.name",
            "1table",
            "table name",
        ],
    )
    def test_rejects_invalid_table_names(self, table_name):
        with pytest.raises(CheckConfigurationError):
            format_qualified_table(
                table_name=table_name,
            )

    @pytest.mark.parametrize(
        ("catalog_name", "schema_name", "table_name"),
        [
            ("invalid-name", "analytics", "customers"),
            ("catalog", "invalid-name", "customers"),
            ("catalog", "analytics", "invalid-name"),
        ],
    )
    def test_validates_each_structural_segment(
        self,
        catalog_name,
        schema_name,
        table_name,
    ):
        with pytest.raises(CheckConfigurationError):
            format_qualified_table(
                catalog_name=catalog_name,
                schema_name=schema_name,
                table_name=table_name,
            )

    def test_rejects_null_bytes_in_structural_segments(self):
        with pytest.raises(CheckConfigurationError, match="null bytes"):
            format_qualified_table(
                catalog_name="catalog",
                schema_name="analytics",
                table_name="customers\x00",
            )
