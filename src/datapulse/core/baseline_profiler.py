"""First-run baseline profiler: ONE table scan -> per-column dtype and drift statistics.

Statistics are chosen by column kind and stored as finite floats only (ColumnSchema.stats
is dict[str, float]); a statistic that cannot be computed is omitted, never stored as NaN.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from datapulse.core.check_exceptions import CheckExecutionError, CheckValidationError
from datapulse.core.schema_baseline import BaselineOrigin, ColumnSchema, SchemaBaseline
from datapulse.core.sql_utils import (
    normalize_dtype,
    quote_char_for_dialect,
    quote_column,
)

if TYPE_CHECKING:
    from datapulse.context.runtime_execution_context import (
        EngineDialect,
        QualityGateExecutionContext,
    )

_NUMERIC_TYPES = frozenset(
    {
        "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
        "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT",
        "FLOAT", "DOUBLE", "REAL", "DECIMAL",
    }
)  # fmt: skip


def _kind(dtype: str) -> str:
    """Classify a raw engine type name (e.g. 'DECIMAL(18,3)') into a statistics family."""
    base = normalize_dtype(dtype).split("(")[0].strip()
    if base in _NUMERIC_TYPES:
        return "numeric"
    if base == "BOOLEAN":
        return "boolean"
    if base in {"VARCHAR", "TEXT", "STRING"}:
        return "string"
    if base == "DATE" or base.startswith("TIMESTAMP"):
        return "temporal"
    return "other"  # nested/blob/etc.: null rate only


def _stat_expressions(
    kind: str, col: str, dialect: EngineDialect = "duckdb"
) -> dict[str, str]:
    """SQL aggregate per statistic. `col` must already be quoted for `dialect`."""
    exprs = {"null_count": f"COUNT(*) - COUNT({col})"}
    if kind == "other":
        return exprs
    # HyperLogLog: bounded memory on out-of-core data, unlike COUNT(DISTINCT).
    exprs["distinct_approx"] = f"approx_count_distinct({col})"
    if kind == "numeric":
        exprs |= {
            "mean": f"AVG({col})",
            "stddev": f"STDDEV_SAMP({col})",
            "min": f"MIN({col})",
            "max": f"MAX({col})",
            "p50": (
                f"percentile({col}, 0.5)"
                if dialect == "databricks"
                else f"quantile_cont({col}, 0.5)"
            ),
        }
    elif kind == "string":
        # Lengths only: string min/max would copy real values into an append-only ledger.
        exprs |= {
            "avg_length": f"AVG(length({col}))",
            "max_length": f"MAX(length({col}))",
        }
    elif kind == "boolean":
        exprs["true_rate"] = f"AVG(CAST({col} AS INTEGER))"
    elif kind == "temporal":
        epoch = "unix_timestamp" if dialect == "databricks" else "epoch"
        exprs |= {
            "min_epoch": f"MIN({epoch}({col}))",
            "max_epoch": f"MAX({epoch}({col}))",
        }
    return exprs


def _finite(value: Any) -> float | None:
    """Coerce to a finite float; None for NULL/NaN/Inf/non-numeric."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def build_first_run_baseline(
    context: QualityGateExecutionContext,
    *,
    created_by: str,
    environment: str = "DEV",
    catalog: str = "LOCAL",
    source_relation: str | None = None,
    version: int = 1,
    origin: BaselineOrigin = BaselineOrigin.AUTO_FIRST_RUN,
) -> SchemaBaseline:
    """Profile the target view and return an unreviewed AUTO_FIRST_RUN baseline (v1).

    Raises:
        CheckValidationError: the dataset is empty. An empty extract must never become
            the reference every later run is judged against.
        CheckExecutionError: the dataset has no columns or profiling fails.
    """
    column_types = context.get_column_types()

    if not column_types:
        raise CheckExecutionError(
            "Cannot create a baseline from a dataset with no columns."
        )

    quote_char = quote_char_for_dialect(context.dialect)
    plan: list[tuple[str, str, dict[str, str]]] = [
        (
            name,
            dtype,
            _stat_expressions(
                _kind(dtype), quote_column(name, quote_char=quote_char), context.dialect
            ),
        )
        for name, dtype in column_types.items()
    ]

    select_parts = ["COUNT(*) AS row_count"]
    for i, (_, _, exprs) in enumerate(plan):
        select_parts.extend(f"{expr} AS s{i}_{stat}" for stat, expr in exprs.items())

    # Single pass: N columns x M statistics in one scan, not N*M scans.
    rows = context.execute_sql_query(
        f"SELECT {', '.join(select_parts)} FROM {context.format_relation()}"
    )
    if not rows:
        raise CheckValidationError("Cannot create a baseline from an empty dataset.")
    row = rows[0]
    row_count = int(row["row_count"])
    if row_count == 0:
        raise CheckValidationError("Cannot create a baseline from an empty dataset.")

    columns: list[ColumnSchema] = []
    for i, (name, dtype, exprs) in enumerate(plan):
        raw = {stat: _finite(row[f"s{i}_{stat}"]) for stat in exprs}
        nulls = raw.pop("null_count")
        distinct = raw.pop("distinct_approx", None)
        stats = {k: v for k, v in raw.items() if v is not None}
        if nulls is not None:
            stats["null_rate"] = nulls / row_count
            non_null = row_count - nulls
            if distinct is not None and non_null > 0:
                # Ratio, not count: stays comparable when run volume changes.
                # min() caps HyperLogLog overshoot.
                stats["distinct_ratio"] = min(1.0, distinct / non_null)
        columns.append(ColumnSchema(name=name, dtype=dtype, stats=stats))

    return SchemaBaseline(
        dataset_name=context.suite_specification.dataset.name,
        environment=environment,  # type: ignore[arg-type]
        catalog=catalog,
        source_relation=source_relation,
        version=version,
        origin=origin,
        columns=tuple(columns),
        created_at=datetime.now(UTC),
        created_by=created_by,
    )
