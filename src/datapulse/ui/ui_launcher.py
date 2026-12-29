from __future__ import annotations

import csv
import ipaddress
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer
import uvicorn
from fastapi import FastAPI
from rich.console import Console

from datapulse.cli.console_output import safe_console_print
from datapulse.context.runtime_execution_context import SqlExecutionEngine
from datapulse.context.sources.databricks_source import DatabricksSqlWarehouseAdapter
from datapulse.context.sources.databricks_target_scope import (
    build_distinct_source_systems_query,
)
from datapulse.coordinator.scan_validation import ValidatedScanParameters
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.common import ExitCode, Severity, exit_code_to_int
from datapulse.core.registry import DuplicateRegistrationError
from datapulse.core.sql_utils import mkv_number_pattern
from datapulse.ledger.audit_ledger import AuditLedgerRepository
from datapulse.ledger.postgres_audit_ledger import (
    PostgresAuditLedgerRepository,
    resolve_postgres_dsn,
)
from datapulse.plugins.check_registry import CheckRegistry
from datapulse.spec.specifications import (
    ClusterDetectionCheckSpec,
    CrossTableComparisonCheckSpec,
    CsvDatasetSpec,
    CsvFilter,
    DatabricksFilter,
    DataPatternAnomalyCheckSpec,
    DomainRuleScanCheckSpec,
    DriftCheckSpec,
    LevenshteinNearMatchCheckSpec,
    NotNullCheckSpec,
    RowCountCheckSpec,
    SchemaRegressionCheckSpec,
    SuiteSpec,
    UniqueCheckSpec,
)
from datapulse.ui.fastapi_app import create_scanner_app
from datapulse.ui.scanner_profile import (
    ProfileRevisionReader,
    ScannerProfile,
    load_scanner_profile,
    require_current_profile,
)

app = typer.Typer(
    name="datapulse-ui",
    help="Run the DataPulse Scanner local HTML application.",
    add_completion=False,
)
err_console = Console(stderr=True)
DEFAULT_REQUEST_ID_COLUMN = "era_document_id"


def _mkv_filter_match(mkv_number: str) -> dict[str, Any]:
    """Return filter arguments that match the dataset's spelling of an MKV number."""
    pattern = mkv_number_pattern(mkv_number)
    if pattern is None:
        return {"operator": "=", "value": mkv_number, "case_insensitive": True}
    return {"operator": "RLIKE", "value": pattern}


def _csv_source_systems(
    csv_path: Path,
    _environment: str,
    mkv_number: str | None,
) -> tuple[str, ...]:
    values: list[str] = []
    pattern = mkv_number_pattern(mkv_number) if mkv_number is not None else None
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            row_mkv = str(row.get("mkv_number") or "").strip().lower()
            if mkv_number is not None and not (
                re.search(pattern, row_mkv) if pattern else row_mkv == mkv_number
            ):
                continue
            value = str(row.get("source_system_name") or "")
            if value:
                values.append(value)
    return tuple(values)


def _build_local_suite(
    validated: ValidatedScanParameters,
    target_csv: Path,
    request_id_column: str,
) -> SuiteSpec:
    filters = [
        CsvFilter(column="mkv_number", **_mkv_filter_match(validated.mkv_number)),
    ]
    if validated.request_ids:
        filters.append(
            CsvFilter(
                column=request_id_column, operator="IN", value=validated.request_ids
            )
        )
    else:
        filters.append(CsvFilter(column=request_id_column, operator="IS NOT NULL"))
    if validated.source_system_filter is not None:
        filters.append(
            CsvFilter(
                column="source_system_name",
                value=validated.source_system_filter,
            )
        )

    return SuiteSpec(
        name="local_scanner_suite",
        dataset=CsvDatasetSpec(
            name="stability_results",
            path=target_csv,
            header=True,
            filters=tuple(filters),
        ),
        checks=(
            RowCountCheckSpec(
                type="row_count",
                name="row_count",
                min_rows=1,
            ),
            CrossTableComparisonCheckSpec(
                type="cross_table_comparison",
                name="cross_table_comparison",
                baseline_table="stability_result",
                dedup_key_fields=(request_id_column,),
                metadata_fields=("source_system_name",),
                compare_columns=("value_numeric",),
                compare_all_columns=True,
                target_environment=validated.environment,
            ),
        ),
    )


# pylint: disable-next=too-many-arguments
def create_local_scanner_app(
    *,
    target_csv: Path,
    baseline_csv: Path,
    postgres_dsn: str | None,
    request_id_column: str = DEFAULT_REQUEST_ID_COLUMN,
    audit_ledger_repository: AuditLedgerRepository | None = None,
    ledger_policy_path: Path | None = None,
) -> FastAPI:
    """Create a FastAPI application for local CSV scanner runs."""
    from datapulse.coordinator.check_execution_engine import CheckExecutionEngine
    from datapulse.coordinator.runner_coordinator import SuiteRunCoordinator
    from datapulse.core.sql_utils import validate_sql_identifier

    try:
        validate_sql_identifier(request_id_column)
    except CheckConfigurationError as exc:
        raise ValueError(
            "request_id_column must be a valid SQL column identifier."
        ) from exc

    CheckRegistry()

    def suite_builder(validated: ValidatedScanParameters) -> SuiteSpec:
        return _build_local_suite(validated, target_csv, request_id_column)

    def coordinator_factory(
        environment: str,
        audit_ledger: AuditLedgerRepository,
    ) -> SuiteRunCoordinator:
        return SuiteRunCoordinator(
            engine=CheckExecutionEngine(
                audit_ledger=audit_ledger,
                environment=environment,
                catalog="LOCAL",
                baseline_csv_spec=CsvDatasetSpec(
                    name="stability_result",
                    path=baseline_csv,
                    header=True,
                ),
                scan_approved_relation=False,
            ),
            audit_ledger=audit_ledger,
        )

    return create_scanner_app(
        coordinator_factory=coordinator_factory,
        suite_builder=suite_builder,
        postgres_dsn=postgres_dsn,
        source_systems_provider=lambda environment, mkv_number: _csv_source_systems(
            target_csv,
            environment,
            mkv_number,
        ),
        audit_ledger_repository=audit_ledger_repository,
        ledger_policy_path=ledger_policy_path,
        request_id_column=request_id_column,
    )


def _build_databricks_suite(
    validated: ValidatedScanParameters,
    profile: ScannerProfile,
    request_id_column: str,
) -> SuiteSpec:
    environment_profile = profile.environments.get(validated.environment)
    if environment_profile is None:
        raise CheckConfigurationError(
            f"No Databricks relations are configured for {validated.environment}."
        )

    filters = [
        DatabricksFilter(
            column="mkv_number", **_mkv_filter_match(validated.mkv_number)
        ),
    ]
    if validated.request_ids:
        filters.append(
            DatabricksFilter(
                column=request_id_column, operator="IN", value=validated.request_ids
            )
        )
    else:
        filters.append(
            DatabricksFilter(column=request_id_column, operator="!=", value=None)
        )
    if validated.source_system_filter is not None:
        filters.append(
            DatabricksFilter(
                column="source_system_name",
                operator="=",
                value=validated.source_system_filter,
            )
        )

    comparison = environment_profile.comparison.dataset_spec()
    near_match_columns = (
        "test_item",
        "test_item_component",
        "test_item_component_key",
        "result_class",
        "result_subclass",
        "timepoint",
        "condition",
        "source_system_name",
        "batch_number",
        "subbatch_number",
        "mkv_number",
        "manufacturing_site_name",
        "supply_chain_stage",
        "manufacturing_stage_node",
        "manufacturing_process",
        "batch_utilization",
        "product_name",
        "item_code",
        "formulation",
        "specification_number",
        "stability_protocol",
        "uom",
        "acceptance_criteria",
        "template_name",
        "method_number",
    )
    cluster_columns = tuple(
        column
        for column in near_match_columns
        if column not in {"timepoint", "batch_number", "subbatch_number", "uom"}
    )
    return SuiteSpec(
        name="databricks_scanner_suite",
        dataset=environment_profile.target.dataset_spec(filters=tuple(filters)),
        checks=(
            RowCountCheckSpec(
                type="row_count",
                name="row_count",
                min_rows=1,
            ),
            CrossTableComparisonCheckSpec(
                type="cross_table_comparison",
                name="cross_table_comparison",
                baseline_table=comparison.name,
                dedup_key_fields=(request_id_column,),
                metadata_fields=("source_system_name",),
                compare_columns=("value_numeric",),
                compare_all_columns=True,
            ),
            NotNullCheckSpec(
                type="not_null",
                name="not_null",
                columns=("mkv_number", "batch_number"),
                max_null_ratio=0.0,
            ),
            UniqueCheckSpec(
                type="unique",
                name="unique",
                columns=(
                    "mkv_number",
                    "batch_number",
                    "batch_utilization",
                    "test_name",
                    "test_component",
                    "stability_condition",
                    "time_point",
                    "supply_chain_stage",
                ),
                max_allowed_duplicates=0,
            ),
            SchemaRegressionCheckSpec(
                type="schema_regression",
                name="schema_regression",
                allow_added_columns=True,
            ),
            DriftCheckSpec(
                type="drift",
                name="drift",
                severity=Severity.WARNING,
                columns=("value_numeric",),
                threshold=0.2,
            ),
            ClusterDetectionCheckSpec(
                type="cluster_detection",
                name="cluster_detection",
                severity=Severity.WARNING,
                columns=cluster_columns,
                include_cluster_values=False,
                min_similarity_ratio=0.7,
            ),
            LevenshteinNearMatchCheckSpec(
                type="levenshtein_match",
                name="levenshtein_match",
                severity=Severity.WARNING,
                columns=near_match_columns,
                max_distance=3,
                max_pct_difference=30.0,
                max_distinct_threshold=500,
            ),
            DataPatternAnomalyCheckSpec(
                type="data_pattern_anomaly",
                name="data_pattern_anomaly",
            ),
            DomainRuleScanCheckSpec(
                type="domain_rule_scan",
                name="domain_rule_scan",
                uom_comparison_table=comparison.name,
            ),
        ),
    )


# pylint: disable-next=too-many-arguments,too-many-locals
def create_databricks_scanner_app(
    *,
    profile_path: Path,
    postgres_dsn: str | None,
    request_id_column: str = DEFAULT_REQUEST_ID_COLUMN,
    audit_ledger_repository: AuditLedgerRepository | None = None,
    profile_revision_reader: ProfileRevisionReader | None = None,
    databricks_engine_factory: Callable[[], SqlExecutionEngine] | None = None,
    ledger_policy_path: Path | None = None,
) -> FastAPI:
    """Create a FastAPI application for Databricks-backed scanner runs."""
    from datapulse.coordinator.check_execution_engine import CheckExecutionEngine
    from datapulse.coordinator.runner_coordinator import SuiteRunCoordinator
    from datapulse.core.sql_utils import validate_sql_identifier

    try:
        validate_sql_identifier(request_id_column)
    except CheckConfigurationError as exc:
        raise ValueError(
            "request_id_column must be a valid SQL column identifier."
        ) from exc

    CheckRegistry()

    profile, profile_sha256 = load_scanner_profile(profile_path)
    ledger = audit_ledger_repository
    if ledger is None and postgres_dsn:
        ledger = PostgresAuditLedgerRepository(postgres_dsn)
    revision_reader = profile_revision_reader
    if revision_reader is None and isinstance(ledger, PostgresAuditLedgerRepository):
        revision_reader = ledger
    if revision_reader is None:
        raise ValueError(
            "A PostgreSQL profile revision reader is required for Databricks scans."
        )

    databricks_config = profile.warehouse_config()

    def open_databricks_engine() -> SqlExecutionEngine:
        if databricks_engine_factory is not None:
            return databricks_engine_factory()
        return DatabricksSqlWarehouseAdapter.from_sso(databricks_config)

    def suite_builder(validated: ValidatedScanParameters) -> SuiteSpec:
        return _build_databricks_suite(
            validated,
            profile,
            request_id_column,
        )

    def coordinator_factory(
        environment: str,
        audit_ledger: AuditLedgerRepository,
    ) -> SuiteRunCoordinator:
        environment_profile = profile.environments[environment]
        comparison_spec = environment_profile.comparison.dataset_spec()
        return SuiteRunCoordinator(
            engine=CheckExecutionEngine(
                audit_ledger=audit_ledger,
                environment=environment,
                catalog=environment_profile.target.catalog,
                baseline_databricks_spec=comparison_spec,
                databricks_config=databricks_config,
                databricks_engine_factory=databricks_engine_factory,
                profile_name=profile.profile_name,
                profile_sha256=profile_sha256,
                scan_approved_relation=False,
            ),
            audit_ledger=audit_ledger,
        )

    def source_systems_provider(
        environment: str,
        mkv_number: str | None,
    ) -> tuple[str, ...]:
        environment_profile = profile.environments.get(environment)
        if environment_profile is None:
            raise CheckConfigurationError(
                f"No Databricks relations are configured for {environment}."
            )
        target = environment_profile.target
        query = build_distinct_source_systems_query(
            catalog=target.catalog,
            schema_name=target.schema_name,
            table_name=target.table_name,
            mkv_number=mkv_number,
        )
        engine = open_databricks_engine()
        try:
            cursor = engine.execute(query)
            rows = cursor.fetchall() if hasattr(cursor, "fetchall") else []
        finally:
            if hasattr(engine, "close"):
                engine.close()
        return tuple(str(row[0]) for row in rows if row and row[0] is not None)

    def validate_profile_revision() -> None:
        _, current_profile_sha256 = load_scanner_profile(profile_path)
        if current_profile_sha256 != profile_sha256:
            raise CheckConfigurationError(
                "Scanner profile changed after startup; restart the scanner to load "
                "the approved profile revision."
            )
        require_current_profile(
            profile.profile_name,
            profile_sha256,
            revision_reader,
        )

    return create_scanner_app(
        coordinator_factory=coordinator_factory,
        suite_builder=suite_builder,
        source_systems_provider=source_systems_provider,
        profile_validator=validate_profile_revision,
        audit_ledger_repository=ledger,
        postgres_dsn=postgres_dsn,
        ledger_policy_path=ledger_policy_path,
        request_id_column=request_id_column,
    )


@app.callback(invoke_without_command=True)
def serve(
    postgres_dsn: str | None = typer.Option(
        None,
        "--postgres-dsn",
        envvar="DATAPULSE_POSTGRES_DSN",
        help="PostgreSQL DSN for the shared audit ledger.",
    ),
    env_file: Path = typer.Option(
        Path(".env"),
        "--env-file",
        help="Local env file with DATAPULSE_POSTGRES_DSN or DB_* settings.",
    ),
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help="Loopback host for the local scanner UI.",
    ),
    port: int = typer.Option(
        8765,
        "--port",
        min=1,
        max=65535,
        help="Loopback port for the local scanner UI.",
    ),
    target_csv: Path = typer.Option(
        Path("stability_data.csv"),
        "--target-csv",
        dir_okay=False,
        resolve_path=True,
    ),
    request_id_column: str = typer.Option(
        DEFAULT_REQUEST_ID_COLUMN,
        "--request-id-column",
        help=(
            "Column containing numeric request IDs in both datasets "
            "(use test_id for the supplied sample CSVs)."
        ),
    ),
    baseline_csv: Path = typer.Option(
        Path("stability_result.csv"),
        "--baseline-csv",
        dir_okay=False,
        resolve_path=True,
    ),
    profile_path: Path | None = typer.Option(
        None,
        "--profile",
        help="Version-controlled YAML profile for Databricks-backed scans.",
        resolve_path=True,
    ),
    ledger_policy: Path | None = typer.Option(
        None,
        "--ledger-policy",
        help="Reviewed YAML policy for the approved shared PostgreSQL ledger.",
        resolve_path=True,
    ),
) -> None:
    try:
        postgres_dsn = resolve_postgres_dsn(postgres_dsn, env_file=env_file)
    except CheckConfigurationError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not postgres_dsn or not postgres_dsn.strip():
        raise typer.BadParameter(
            "PostgreSQL DSN is required via --postgres-dsn or "
            "DATAPULSE_POSTGRES_DSN or the selected .env file.",
        )
    if ledger_policy is None:
        raise typer.BadParameter(
            "Ledger target policy is required via --ledger-policy.",
        )
    try:
        parsed_host = ipaddress.ip_address(host)
    except ValueError as exc:
        raise typer.BadParameter(
            "Host must be an IPv4 or IPv6 loopback address."
        ) from exc
    if not parsed_host.is_loopback:
        raise typer.BadParameter("Host must be an IPv4 or IPv6 loopback address.")

    try:
        from datapulse.core.sql_utils import validate_sql_identifier

        validate_sql_identifier(request_id_column)
    except CheckConfigurationError as exc:
        raise typer.BadParameter(str(exc)) from exc

    try:
        if profile_path is not None:
            fastapi_app = create_databricks_scanner_app(
                profile_path=profile_path,
                postgres_dsn=postgres_dsn,
                request_id_column=request_id_column,
                ledger_policy_path=ledger_policy,
            )
        else:
            if not target_csv.is_file():
                raise typer.BadParameter(
                    f"Target CSV does not exist: {target_csv}",
                    param_hint="--target-csv",
                )
            if not baseline_csv.is_file():
                raise typer.BadParameter(
                    f"Comparison CSV does not exist: {baseline_csv}",
                    param_hint="--baseline-csv",
                )
            fastapi_app = create_local_scanner_app(
                target_csv=target_csv,
                baseline_csv=baseline_csv,
                postgres_dsn=postgres_dsn,
                request_id_column=request_id_column,
                ledger_policy_path=ledger_policy,
            )
    except DuplicateRegistrationError as exc:
        raise typer.BadParameter(str(exc)) from exc
    except typer.BadParameter:
        raise
    except Exception as exc:
        safe_console_print(
            err_console,
            f"[bold red]Scanner startup failed ({type(exc).__name__}):[/bold red] {exc}",
        )
        raise typer.Exit(code=exit_code_to_int(ExitCode.RUN_ERROR)) from exc

    try:
        uvicorn.run(fastapi_app, host=str(parsed_host), port=port)
    except Exception as exc:
        safe_console_print(
            err_console,
            f"[bold red]Scanner server failed ({type(exc).__name__}):[/bold red] {exc}",
        )
        raise typer.Exit(code=exit_code_to_int(ExitCode.RUN_ERROR)) from exc


if __name__ == "__main__":
    app()
