"""CSV dataset source adapter using DuckDB read_csv."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    import duckdb

from datapulse.context.sources.dataset_source import DatasetSource
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.sql_utils import quote_identifier, validate_identifier
from datapulse.spec.specifications import (
    DEFAULT_MAX_SAMPLE_SIZE,
    BaseDatasetSpec,
    CsvDatasetSpec,
    CsvFilter,
    validate_sample_size,
)


def _format_filter_literal(value: int | str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise CheckConfigurationError("CSV filter values must be strings or integers.")
    if isinstance(value, int):
        return str(value)
    if "\x00" in value:
        raise CheckConfigurationError("CSV filter values cannot contain NUL bytes.")
    return "'" + value.replace("'", "''") + "'"


def _render_filter(filter_spec: CsvFilter) -> str:
    column = quote_identifier(
        filter_spec.column,
        kind="column",
        strict_naming=False,
    )
    expression = (
        f"LOWER(TRIM(CAST({column} AS VARCHAR)))"
        if filter_spec.case_insensitive
        else column
    )
    if filter_spec.operator == "IS NOT NULL":
        return f"{column} IS NOT NULL"
    if filter_spec.operator == "IN":
        if not isinstance(filter_spec.value, tuple) or not filter_spec.value:
            raise CheckConfigurationError(
                f"CSV IN filter for '{filter_spec.column}' requires values."
            )
        values = ", ".join(_format_filter_literal(value) for value in filter_spec.value)
        return f"{expression} IN ({values})"

    value = filter_spec.value
    if value is None or isinstance(value, tuple):
        raise CheckConfigurationError(
            f"CSV equality filter for '{filter_spec.column}' requires one value."
        )
    if filter_spec.operator == "RLIKE":
        return (
            f"regexp_matches(LOWER(TRIM(CAST({column} AS VARCHAR))), "
            f"{_format_filter_literal(value)})"
        )
    if filter_spec.case_insensitive:
        if not isinstance(value, str):
            raise CheckConfigurationError(
                f"Case-insensitive CSV filter for '{filter_spec.column}' requires text."
            )
        value = value.strip().lower()
    return f"{expression} = {_format_filter_literal(value)}"


@dataclass(frozen=True)
class CsvDatasetSource(DatasetSource):
    """A dataset source that reads from a CSV file using DuckDB's read_csv function safely."""

    path: Path
    delimiter: str = ","
    header: bool | int | None = True
    encoding: str = "utf-8"
    sample_size: int | None = None
    columns: tuple[str, ...] | None = None
    filters: tuple[CsvFilter, ...] = ()
    columns_dtype: dict[str, str] = field(default_factory=dict)
    skip_blank_lines: bool = True
    ignore_errors: bool = False
    strict_mode: bool = True
    null_padding: bool = False
    max_sample_size: int = DEFAULT_MAX_SAMPLE_SIZE

    @classmethod
    def from_spec(cls, spec: BaseDatasetSpec, **kwargs: Any) -> Self:
        """Construct a CsvDatasetSource from a validated CsvDatasetSpec."""
        if not isinstance(spec, CsvDatasetSpec):
            raise TypeError(
                f"{cls.__name__} expects CsvDatasetSpec, got {type(spec).__name__}."
            )

        header_value: bool | int | None
        if spec.header is None:
            header_value = False
        elif isinstance(spec.header, int) and not isinstance(spec.header, bool):
            if spec.header < 0:
                raise CheckConfigurationError(
                    f"CSV header row index cannot be negative, got {spec.header}."
                )
            header_value = True
        else:
            header_value = bool(spec.header)

        merged_dtypes: dict[str, str] = {}
        if spec.datatype_map:
            merged_dtypes.update(spec.datatype_map)
        extra_dtypes = kwargs.pop("columns_dtype", None)
        if extra_dtypes:
            merged_dtypes.update(extra_dtypes)

        return cls(
            path=spec.path,
            delimiter=kwargs.pop("delimiter", spec.delimiter),
            header=kwargs.pop("header", header_value),
            encoding=kwargs.pop("encoding", spec.encoding),
            sample_size=kwargs.pop("sample_size", spec.sample_size),
            columns=kwargs.pop("columns", spec.columns),
            filters=kwargs.pop("filters", spec.filters),
            columns_dtype=merged_dtypes,
            skip_blank_lines=kwargs.pop("skip_blank_lines", spec.skip_blank_lines),
            **kwargs,
        )

    def register_view(self, con: duckdb.DuckDBPyConnection, view_name: str) -> None:
        """Register a guarded, pushdown-enabled DuckDB view for the CSV file."""
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset CSV file not found: {self.path}")

        resolved_path = self.path.resolve()
        resolved_str = str(resolved_path)
        if "\x00" in resolved_str:
            raise CheckConfigurationError(
                f"Invalid CSV path containing null byte: {resolved_path!r}."
            )

        quoted_view_name = quote_identifier(view_name, kind="view")

        for param_name, val in [
            ("delimiter", self.delimiter),
            ("encoding", self.encoding),
        ]:
            if not isinstance(val, str) or not val or "'" in val or "\x00" in val:
                raise CheckConfigurationError(
                    f"Invalid configuration parameter '{param_name}': {val!r}."
                )

        validated_sample = validate_sample_size(
            self.sample_size,
            max_sample_size=self.max_sample_size,
        )

        kwargs: list[str] = [
            f"delim='{self.delimiter}'",
            f"header={str(bool(self.header)).lower()}",
            f"encoding='{self.encoding}'",
            f"ignore_errors={str(bool(self.ignore_errors)).lower()}",
            f"strict_mode={str(bool(self.strict_mode)).lower()}",
            f"null_padding={str(bool(self.null_padding)).lower()}",
        ]
        if validated_sample is not None:
            kwargs.append(f"sample_size={validated_sample}")

        if self.columns_dtype:
            struct_pairs: list[str] = []
            for col, dtype in self.columns_dtype.items():
                validate_identifier(col, kind="column", strict_naming=False)
                if (
                    not isinstance(dtype, str)
                    or not dtype.strip()
                    or "'" in dtype
                    or "\x00" in dtype
                ):
                    raise CheckConfigurationError(
                        f"Data type definition for '{col}' contains invalid or illegal characters."
                    )
                quoted_col = quote_identifier(col, kind="column", strict_naming=False)
                struct_pairs.append(f"{quoted_col}: '{dtype.strip()}'")
            kwargs.append(f"columns={{{', '.join(struct_pairs)}}}")
        else:
            kwargs.append("auto_detect=true")

        if self.columns is not None:
            if len(self.columns) == 0:
                raise CheckConfigurationError(
                    "Specified an empty `columns` tuple; "
                    "omit `columns` (None) to select all columns."
                )
            projection = ", ".join(
                quote_identifier(col, kind="column", strict_naming=False)
                for col in self.columns
            )
        else:
            projection = "*"

        escaped_path = resolved_str.replace("'", "''")
        args_string = ", ".join(kwargs)
        where_sql = ""
        if self.filters:
            where_sql = " WHERE " + " AND ".join(
                _render_filter(filter_spec) for filter_spec in self.filters
            )
        query = (
            f"CREATE OR REPLACE TEMP VIEW {quoted_view_name} AS "
            f"SELECT {projection} FROM read_csv('{escaped_path}', {args_string})"
            f"{where_sql}"
        )
        con.execute(query)
