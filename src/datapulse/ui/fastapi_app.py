from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from datapulse.context.sources.databricks_target_scope import (
    build_distinct_source_systems_query,
)
from datapulse.coordinator.runner_coordinator import SuiteRunCoordinator
from datapulse.coordinator.scan_validation import (
    VALID_ENVIRONMENTS,
    validate_scan_parameters,
)
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.ledger.audit_ledger import AuditLedgerRepository
from datapulse.ledger.ledger_target import (
    load_ledger_target_policy,
    verify_ledger_target,
)
from datapulse.ledger.postgres_audit_ledger import PostgresAuditLedgerRepository
from datapulse.spec.specifications import SuiteSpec

_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>DataPulse Scanner</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; margin: 2rem; }
    .card { max-width: 720px; margin: auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.5rem; }
    label { display: block; font-weight: 600; margin-top: 1rem; }
    select, input, button { width: 100%; padding: 0.5rem; margin-top: 0.35rem; border: 1px solid #cbd5e1; border-radius: 4px; box-sizing: border-box; }
    button { background: #1d4ed8; color: #fff; font-weight: 600; margin-top: 1.25rem; cursor: pointer; }
    .error { color: #b91c1c; background: #fef2f2; border: 1px solid #fecaca; padding: 0.75rem; border-radius: 4px; margin-top: 1rem; display: none; }
    .result { background: #f1f5f9; padding: 0.75rem; border-radius: 4px; margin-top: 1rem; white-space: pre-wrap; display: none; }
  </style>
</head>
<body>
  <div class="card">
    <h2>DataPulse Scanner</h2>
    <form id="scan-form">
      <label for="environment">Environment</label>
      <select id="environment" name="environment" required>
        <option value="">-- Select Environment --</option>
        <option value="DEV">DEV</option>
        <option value="TEST">TEST</option>
        <option value="UAT">UAT</option>
        <option value="PROD">PROD</option>
      </select>

      <label for="source_system_filter">Source System Filter</label>
      <select id="source_system_filter" name="source_system_filter">
        <option value="">-- Select Environment First --</option>
      </select>

      <label for="mkv_number">MKV Number (must include mk or v)</label>
      <input id="mkv_number" name="mkv_number" type="text" placeholder="e.g., mk1042 or v205" required />

      <label for="request_ids">Request IDs (comma-separated positive integers)</label>
      <input id="request_ids" name="request_ids" type="text" placeholder="e.g., 1001, 1002" required />

      <label for="html_report_path">Optional HTML Report Output Path</label>
      <input id="html_report_path" name="html_report_path" type="text" placeholder="optional/path/report.html" />

      <button type="submit">Run Scan</button>
    </form>
    <div id="error-box" class="error"></div>
    <div id="result-box" class="result"></div>
  </div>
  <script>
    const envSelect = document.getElementById("environment");
    const srcSelect = document.getElementById("source_system_filter");
    const errBox = document.getElementById("error-box");
    const resBox = document.getElementById("result-box");

    function showError(msg) {
      errBox.textContent = msg;
      errBox.style.display = "block";
      resBox.style.display = "none";
    }

    envSelect.addEventListener("change", async () => {
      errBox.style.display = "none";
      srcSelect.innerHTML = '<option value="">-- Loading... --</option>';
      if (!envSelect.value) {
        srcSelect.innerHTML = '<option value="">-- Select Environment First --</option>';
        return;
      }
      try {
        const mkvVal = encodeURIComponent(document.getElementById("mkv_number").value || "");
        const resp = await fetch(`/api/source-systems?environment=${encodeURIComponent(envSelect.value)}&mkv_number=${mkvVal}`);
        const data = await resp.json();
        if (!resp.ok) {
          showError(data.detail || "Failed to load source systems.");
          srcSelect.innerHTML = '<option value="">-- Unavailable --</option>';
          return;
        }
        srcSelect.replaceChildren(new Option("-- All Distinct Source Systems --", ""));
        for (const item of (data.source_systems || [])) {
          const option = new Option(String(item), String(item));
          srcSelect.add(option);
        }
      } catch (e) {
        showError("Network error loading source systems.");
      }
    });

    document.getElementById("scan-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      errBox.style.display = "none";
      resBox.style.display = "none";
      const payload = {
        environment: envSelect.value,
        source_system_filter: srcSelect.value || null,
        mkv_number: document.getElementById("mkv_number").value,
        request_ids: document.getElementById("request_ids").value,
        html_report_path: document.getElementById("html_report_path").value || null
      };
      try {
        const resp = await fetch("/api/scans", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (!resp.ok) {
          showError(data.detail || "Scan validation or execution failed.");
          return;
        }
        resBox.textContent = JSON.stringify(data, null, 2);
        resBox.style.display = "block";
      } catch (e) {
        showError("Failed to communicate with local scanner service.");
      }
    });
  </script>
</body>
</html>
"""

logger = logging.getLogger(__name__)


class ScanRequestPayload(BaseModel):
    environment: str
    mkv_number: str
    request_ids: str
    source_system_filter: str | None = None
    fail_fast: bool = False
    html_report_path: str | None = None


def canonicalize_source_systems(values: Iterable[object]) -> tuple[str, ...]:
    """Return unique, display-preserving source-system names in stable order."""
    unique: dict[str, str] = {}
    for value in values:
        if value is None:
            continue
        display = str(value).strip()
        if not display:
            continue
        key = display.casefold()
        if key not in unique:
            unique[key] = display
    return tuple(sorted(unique.values(), key=str.casefold))


def create_scanner_app(
    *,
    env_catalog_map: dict[str, str],
    coordinator_factory: Callable[[str, AuditLedgerRepository], SuiteRunCoordinator],
    suite_builder: Callable[..., SuiteSpec],
    sql_engine_factory: Callable[[str], Any] | None = None,
    source_systems_provider: Callable[[str, str | None], Sequence[str]] | None = None,
    profile_validator: Callable[[], None] | None = None,
    postgres_dsn: str | None = None,
    postgres_schema_name: str = "datapulse_audit",
    audit_ledger_repository: AuditLedgerRepository | None = None,
    ledger_policy_path: Path | None = None,
) -> FastAPI:
    """Create a local per-user FastAPI app wired to pre-suite validation and SuiteRunCoordinator."""
    app = FastAPI(title="DataPulse Scanner (Local)")
    audit_ledger = audit_ledger_repository
    if audit_ledger is None and postgres_dsn:
        audit_ledger = PostgresAuditLedgerRepository(
            postgres_dsn,
            schema_name=postgres_schema_name,
        )
    if ledger_policy_path is not None:
        if not isinstance(audit_ledger, PostgresAuditLedgerRepository) or not postgres_dsn:
            raise ValueError(
                "A PostgreSQL ledger and DSN are required for ledger target verification."
            )
        policy = load_ledger_target_policy(ledger_policy_path)
        verify_ledger_target(postgres_dsn, policy)
        ledger_id, database, port = audit_ledger.ledger_identity()
        if ledger_id != policy.ledger_id:
            raise CheckConfigurationError(
                "PostgreSQL ledger identity does not match the approved shared ledger."
            )
        if database != policy.database:
            raise CheckConfigurationError(
                "PostgreSQL current database does not match the approved shared ledger."
            )
        if port is not None and port != policy.port:
            raise CheckConfigurationError(
                "PostgreSQL server port does not match the approved shared ledger."
            )

    def _load_distinct_source_systems(
        *,
        environment: str,
        mkv_number: str | None,
    ) -> tuple[str, ...]:
        env_key = environment.strip().upper()
        if env_key not in VALID_ENVIRONMENTS or env_key not in env_catalog_map:
            raise HTTPException(
                status_code=400, detail="Unsupported environment selected."
            )
        if source_systems_provider is not None:
            try:
                values = source_systems_provider(env_key, mkv_number)
            except CheckValidationError:
                raise
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail="Unable to query distinct source systems for the selected environment.",
                ) from exc
            return canonicalize_source_systems(values)
        if sql_engine_factory is None:
            raise HTTPException(
                status_code=503,
                detail="SQL connection engine factory is not configured for source lookup.",
            )

        catalog = env_catalog_map[env_key]
        query = build_distinct_source_systems_query(
            catalog=catalog,
            mkv_number=mkv_number,
        )
        engine = sql_engine_factory(env_key)
        try:
            cursor = engine.execute(query)
            rows = cursor.fetchall() if hasattr(cursor, "fetchall") else []
        except CheckValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail="Unable to query distinct source systems for the selected environment.",
            ) from exc
        finally:
            if hasattr(engine, "close"):
                engine.close()

        return canonicalize_source_systems(
            row[0] for row in rows if row
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=_HTML_TEMPLATE)

    @app.get("/api/source-systems")
    def list_source_systems(
        environment: str = Query(...),
        mkv_number: str | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            normalized_mkv = (
                mkv_number.strip().lower()
                if isinstance(mkv_number, str) and mkv_number.strip()
                else None
            )
            values = _load_distinct_source_systems(
                environment=environment,
                mkv_number=normalized_mkv,
            )
        except CheckValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "environment": environment.strip().upper(),
            "source_systems": list(values),
        }

    @app.post("/api/scans")
    def run_scan(payload: ScanRequestPayload) -> dict[str, Any]:
        if audit_ledger is None:
            raise HTTPException(
                status_code=503,
                detail="PostgreSQL audit ledger DSN is not configured.",
            )
        if profile_validator is not None:
            try:
                profile_validator()
            except CheckConfigurationError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except CheckExecutionError as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Unable to verify the approved scanner profile in PostgreSQL.",
                ) from exc
        try:
            validated = validate_scan_parameters(
                environment=payload.environment,
                mkv_number=payload.mkv_number,
                request_ids=payload.request_ids,
                source_system_filter=payload.source_system_filter,
                automated_run=False,
            )

            allowed_source_systems: tuple[str, ...] | None = None
            if validated.source_system_filter is not None:
                allowed_source_systems = _load_distinct_source_systems(
                    environment=validated.environment,
                    mkv_number=validated.mkv_number,
                )
                validated = validate_scan_parameters(
                    environment=validated.environment,
                    mkv_number=validated.mkv_number,
                    request_ids=validated.request_ids,
                    source_system_filter=validated.source_system_filter,
                    allowed_source_systems=allowed_source_systems,
                    automated_run=False,
                )
        except CheckValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CheckConfigurationError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        try:
            suite = suite_builder(validated)
            coordinator = coordinator_factory(validated.environment, audit_ledger)
            report_path = (
                Path(payload.html_report_path) if payload.html_report_path else None
            )
            coordinated = coordinator.execute_and_persist(
                suite,
                fail_fast=payload.fail_fast,
                html_report_path=report_path,
            )
        except CheckValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CheckConfigurationError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("FastAPI scan execution or ledger persistence failed.")
            raise HTTPException(
                status_code=500,
                detail="Scan execution or PostgreSQL ledger persistence failed.",
            ) from exc

        return {
            "run_id": str(coordinated.run.run_id),
            "suite_name": coordinated.run.suite_name,
            "dataset_name": coordinated.run.dataset_name,
            "source_relation": coordinated.run.source_relation,
            "source_version": coordinated.run.source_version,
            "comparison_relation": coordinated.run.comparison_relation,
            "comparison_version": coordinated.run.comparison_version,
            "run_actor": coordinated.run.run_actor,
            "overall_status": getattr(
                coordinated.run.overall_status,
                "value",
                str(coordinated.run.overall_status),
            ),
            "exit_code": int(coordinated.run.posix_exit_code),
            "html_report_path": (
                str(coordinated.artifacts.html_path)
                if coordinated.artifacts.html_path
                else None
            ),
        }

    return app
