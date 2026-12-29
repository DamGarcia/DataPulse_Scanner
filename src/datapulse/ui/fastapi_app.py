from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict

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
from datapulse.core.check_result import ScanScope
from datapulse.ledger.audit_ledger import AuditLedgerRepository
from datapulse.ledger.ledger_target import approve_ledger_target
from datapulse.ledger.postgres_audit_ledger import PostgresAuditLedgerRepository
from datapulse.presentation.html_report_generator import HtmlReportGenerator
from datapulse.spec.specifications import SuiteSpec

_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DataPulse Scanner</title>
  <style>
    :root {
      font-family: system-ui, sans-serif;
      color: #172343;
      background: #f0f2f6;
      color-scheme: light;
    }
    * { box-sizing: border-box; }
    body { margin: 0; line-height: 1.5; }
    main { max-width: 1600px; margin: auto; padding: 20px; }
    .header {
      background: #202c80;
      color: white;
      border-radius: 10px;
      padding: 24px 30px;
    }
    h1, h2, p { margin: 0; }
    h1 { font-size: 1.6rem; line-height: 1.2; }
    h2 { font-size: 1.1rem; }
    .header p { color: #e2e8ff; margin-top: 6px; }
    .card {
      margin-top: 20px;
      background: white;
      border: 1px solid #dfe4ec;
      border-radius: 10px;
      padding: 22px;
    }
    .intro { color: #52617a; margin-top: 4px; }
    form {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px 18px;
      margin-top: 18px;
      max-width: 900px;
    }
    label { display: grid; gap: 5px; font-weight: 600; }
    select, input, button {
      font: inherit;
      min-height: 44px;
      border: 1px solid #aeb9ca;
      border-radius: 5px;
      padding: 8px 10px;
    }
    select, input { width: 100%; background: white; color: #172343; }
    .prefixed-input {
      display: flex;
      align-items: center;
      border: 1px solid #aeb9ca;
      border-radius: 5px;
      padding-left: 10px;
      background: white;
      font-weight: 400;
    }
    .prefixed-input input { flex: 1; min-width: 0; min-height: 42px; border: 0; padding-left: 0; }
    .prefixed-input input:focus-visible { outline: none; }
    .prefixed-input:focus-within { outline: 3px solid #2966ca; outline-offset: 3px; }
    button { cursor: pointer; font-weight: 700; }
    .primary { background: #202c80; color: white; border-color: #202c80; }
    .primary:hover { background: #172260; }
    button:disabled { opacity: .65; cursor: wait; }
    :focus-visible { outline: 3px solid #2966ca; outline-offset: 3px; }
    .error {
      color: #982631;
      background: #fde4e5;
      border: 1px solid #eeb7bd;
      padding: 12px;
      border-radius: 5px;
      margin-top: 16px;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .secondary { background: white; color: #202c80; border-color: #8096c8; }
    .secondary:hover { background: #eef2fa; }
    iframe {
      display: block;
      width: 100%;
      min-height: 550px;
      border: 1px solid #dfe4ec;
      border-radius: 8px;
      margin-top: 14px;
      background: white;
    }
    [hidden] { display: none !important; }
    @media (max-width: 700px) {
      main { padding: 12px; }
      .header, .card { padding: 18px; }
      form { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
<main>
  <header class="header">
    <h1>DataPulse Scanner</h1>
    <p>Run a data quality scan and review its findings.</p>
  </header>
  <section class="card" aria-labelledby="scan-heading">
    <h2 id="scan-heading">Configure scan</h2>
    <p class="intro">Select the dataset scope to review.</p>
    <form id="scan-form">
      <label for="environment">Environment
      <select id="environment" name="environment" required>
        <option value="">-- Select Environment --</option>
        <option value="DEV">DEV</option>
        <option value="TEST">TEST</option>
        <option value="UAT">UAT</option>
        <option value="PROD">PROD</option>
      </select></label>

      <label for="source_system_filter">Source system
      <select id="source_system_filter" name="source_system_filter">
        <option value="">-- Select Environment First --</option>
      </select></label>

      <label for="mkv_number">MK/V number (digits only)
      <span class="prefixed-input"><span aria-hidden="true">MK/V-</span>
      <input id="mkv_number" name="mkv_number" type="text" inputmode="numeric"
        pattern="[0-9]+" autocomplete="off" required /></span></label>

      <label for="request_ids">Request IDs (optional, comma-separated positive integers)
      <input id="request_ids" name="request_ids" type="text"
        placeholder="e.g., 1001, 1002" aria-describedby="request-ids-help" /></label>
      <p id="request-ids-help">Leave blank to scan all non-null request IDs for this MK/V.</p>

      <button type="submit" class="primary" id="run-scan">Run scan</button>
    </form>
    <p id="scan-status" role="status" aria-live="polite"></p>
    <div id="error-box" class="error" role="alert" hidden></div>
  </section>
  <section class="card" id="results" aria-labelledby="results-heading" hidden>
    <div class="toolbar">
      <div>
        <h2 id="results-heading">Scan results</h2>
        <p class="intro">Review the full report below, or download a copy.</p>
      </div>
      <button type="button" class="secondary" id="download-report">Download HTML report</button>
    </div>
    <iframe id="report" title="Interactive scan report"></iframe>
  </section>
</main>
  <script>
    const envSelect = document.getElementById("environment");
    const srcSelect = document.getElementById("source_system_filter");
    const errBox = document.getElementById("error-box");
    const results = document.getElementById("results");
    const report = document.getElementById("report");
    const status = document.getElementById("scan-status");
    const runButton = document.getElementById("run-scan");
    let reportHtml = "";
    let reportRunId = "";
    let reportObserver;

    const mkvInput = document.getElementById("mkv_number");
    // Also reduces a pasted "MK-2001" or "MK/V-2001" to its digits.
    mkvInput.addEventListener("input", () => {
      mkvInput.value = mkvInput.value.replace(/[^0-9]/g, "");
    });
    const mkvValue = () => mkvInput.value ? `MK/V-${mkvInput.value}` : "";

    report.addEventListener("load", () => {
      if (reportObserver) reportObserver.disconnect();
      const body = report.contentDocument.body;
      if (!body) return;
      const resize = () => { report.style.height = `${body.scrollHeight + 2}px`; };
      reportObserver = new ResizeObserver(resize);
      reportObserver.observe(body);
      resize();
    });

    function showError(msg) {
      errBox.textContent = msg;
      errBox.hidden = false;
    }

    envSelect.addEventListener("change", async () => {
      errBox.hidden = true;
      srcSelect.innerHTML = '<option value="">-- Loading... --</option>';
      if (!envSelect.value) {
        srcSelect.innerHTML = '<option value="">-- Select Environment First --</option>';
        return;
      }
      try {
        const query = new URLSearchParams({
          environment: envSelect.value,
          mkv_number: mkvValue(),
        });
        const resp = await fetch(`/api/source-systems?${query}`);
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
      errBox.hidden = true;
      results.hidden = true;
      reportHtml = "";
      runButton.disabled = true;
      status.textContent = "Running scan…";
      const payload = {
        environment: envSelect.value,
        source_system_filter: srcSelect.value || null,
        mkv_number: mkvValue(),
        request_ids: document.getElementById("request_ids").value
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
        reportHtml = data.report_html;
        reportRunId = data.run_id;
        report.srcdoc = reportHtml;
        results.hidden = false;
        status.textContent = "Scan complete. Review the results below.";
        results.scrollIntoView({ block: "start" });
      } catch (e) {
        showError("Failed to communicate with local scanner service.");
      } finally {
        runButton.disabled = false;
        if (results.hidden) status.textContent = "";
      }
    });
    document.getElementById("download-report").addEventListener("click", () => {
      const url = URL.createObjectURL(new Blob([reportHtml], { type: "text/html;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = `datapulse-report-${reportRunId}.html`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  </script>
</body>
</html>
"""

logger = logging.getLogger(__name__)


class ScanRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    environment: str
    mkv_number: str
    request_ids: str = ""
    source_system_filter: str | None = None
    fail_fast: bool = False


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
    coordinator_factory: Callable[[str, AuditLedgerRepository], SuiteRunCoordinator],
    suite_builder: Callable[..., SuiteSpec],
    source_systems_provider: Callable[[str, str | None], Sequence[str]],
    profile_validator: Callable[[], None] | None = None,
    postgres_dsn: str | None = None,
    postgres_schema_name: str = "datapulse_audit",
    audit_ledger_repository: AuditLedgerRepository | None = None,
    ledger_policy_path: Path | None = None,
    request_id_column: str = "era_document_id",
) -> FastAPI:
    """Create a local per-user FastAPI app wired to pre-suite validation and SuiteRunCoordinator."""
    app = FastAPI(title="DataPulse Scanner (Local)")
    audit_ledger = audit_ledger_repository
    if audit_ledger is None and postgres_dsn:
        audit_ledger = PostgresAuditLedgerRepository(
            postgres_dsn,
            schema_name=postgres_schema_name,
        )
    if ledger_policy_path is None and (
        postgres_dsn or isinstance(audit_ledger, PostgresAuditLedgerRepository)
    ):
        raise CheckConfigurationError(
            "Ledger target policy is required for PostgreSQL audit ledgers."
        )
    if ledger_policy_path is not None:
        if (
            not isinstance(audit_ledger, PostgresAuditLedgerRepository)
            or not postgres_dsn
        ):
            raise ValueError(
                "A PostgreSQL ledger and DSN are required for ledger target verification."
            )
        audit_ledger = approve_ledger_target(
            audit_ledger,
            ledger_policy_path,
            configured_dsn=postgres_dsn,
        )
        audit_ledger.require_scanner_schema()

    def _load_distinct_source_systems(
        *,
        environment: str,
        mkv_number: str | None,
    ) -> tuple[str, ...]:
        env_key = environment.strip().upper()
        if env_key not in VALID_ENVIRONMENTS:
            raise HTTPException(
                status_code=400, detail="Unsupported environment selected."
            )
        try:
            values = source_systems_provider(env_key, mkv_number)
        except CheckValidationError:
            raise
        except Exception as exc:
            logger.exception(
                "[DP-SOURCE-SYSTEM-DIAG] Source-systems lookup failed for environment %s.",
                env_key,
            )
            raise HTTPException(
                status_code=502,
                detail="Unable to query distinct source systems for the selected environment.",
            ) from exc
        return canonicalize_source_systems(values)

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
            coordinator.engine.scan_scope = ScanScope(
                mkv_number=validated.mkv_number,
                request_ids=validated.request_ids,
                request_id_column=request_id_column,
                source_system_filter=validated.source_system_filter,
            )
            coordinated = coordinator.execute_and_persist(
                suite,
                fail_fast=payload.fail_fast,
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

        run = coordinated.run
        try:
            report_html = HtmlReportGenerator(
                suite_name=run.suite_name,
                target_path=str(
                    getattr(suite.dataset, "path", None) or run.dataset_name
                ),
            ).generate(
                results=list(run.results),
                exit_code=run.posix_exit_code,
                scan_scope=run.scan_scope,
            )
        except Exception as exc:
            logger.exception("Could not render the completed scan report.")
            raise HTTPException(
                status_code=500,
                detail="The scan was saved, but its report could not be generated.",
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
            "report_html": report_html,
        }

    return app
