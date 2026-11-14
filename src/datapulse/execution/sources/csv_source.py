"""CSV dataset source adapter using DuckDB read_csv."""

import re
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from datapulse.execution.sources.dataset_source import DatasetSource


@dataclass(frozen=True)
class CsvDatasetSource(DatasetSource):
    """A dataset source that reads from a CSV file using DuckDB's read_csv function safely."""

    path: Path
    delimiter: str = ","
    header: bool = True
    encoding: str = "utf8"
    sample_size: int = -1
    columns_dtype: dict[str, str] = field(default_factory=dict)
    ignore_errors: bool = False
    strict_mode: bool = True
    null_padding: bool = False

    def register_view(self, con: duckdb.DuckDBPyConnection, view_name: str) -> None:
        """Register a DuckDB view pointing to the CSV file with out-of-core pushdown and security guards."""
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset CSV file not found: {self.path}")

        # 1. Enforce strict regex validation on the view identifier to prevent DDL injection.
        # Alphanumeric and underscores only, starting with a letter or underscore.
        if not re.fullmatch(r"^[A-Za-z_][A-Za-z0-9_]*$", view_name):
            raise ValueError(f"Invalid view name identifier: '{view_name}'")

        # 2. Sanitize configuration strings to prevent single-quote breakout attacks inside literals.
        for param_name, val in [
            ("delimiter", self.delimiter),
            ("encoding", self.encoding),
        ]:
            if "'" in val:
                raise ValueError(
                    f"Configuration parameter '{param_name}' cannot contain single quotes."
                )

        # Construct DuckDB read_csv argument list dynamically with validated scalars
        kwargs = [
            f"delim='{self.delimiter}'",
            f"header={str(self.header).lower()}",
            f"encoding='{self.encoding}'",
            f"sample_size={self.sample_size}",
            f"ignore_errors={str(self.ignore_errors).lower()}",
            f"strict_mode={str(self.strict_mode).lower()}",
            f"null_padding={str(self.null_padding).lower()}",
        ]

        # Handle explicit column type overrides with strict identifier checking
        if self.columns_dtype:
            struct_pairs = []
            for col, dtype in self.columns_dtype.items():
                # Validate column names to prevent structural injection via data types struct
                if not re.fullmatch(r"^[A-Za-z_][A-Za-z0-9_]*$", col):
                    raise ValueError(
                        f"Invalid column identifier in dtype overrides: '{col}'"
                    )
                if "'" in dtype:
                    raise ValueError(
                        f"Data type definition for '{col}' contains illegal characters."
                    )
                struct_pairs.append(f"'{col}': '{dtype}'")

            kwargs.append(f"columns={{{', '.join(struct_pairs)}}}")
        else:
            kwargs.append("auto_detect=true")

        args_string = ", ".join(kwargs)

        # 3. Wrap view_name in double quotes to protect structural DDL boundaries.
        query = f"""
            CREATE OR REPLACE VIEW "{view_name}" AS
            SELECT * FROM read_csv(?, {args_string})
        """

        # File path is safely passed via parameterized binding to prevent file path injection.
        con.execute(query, [str(self.path.absolute())])
