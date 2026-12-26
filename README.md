# DataPulse

DataPulse is a data-quality scanner for tabular datasets. It can run checks over
local CSV files, DuckDB datasets, and Databricks SQL Warehouse tables, persist
audit history to a shared PostgreSQL ledger, and serve a local FastAPI scanner UI.

The `datapulse run` command accepts `--html-report <path>` to export a standalone
health report. Its indicators summarize reported findings from compatible checks;
`Not assessed` means the necessary check or data was unavailable, and `Partial`
means the displayed count does not cover every applicable check or field. Counts
may overlap across checks. The gate outcome is shown separately from check results.
Select an indicator to filter the reported samples, or search and filter the
findings table by indicator and check status. Samples may be truncated; the full
check diagnostics remain available below the findings table.

## Windows desktop prototype

The desktop prototype opens the Databricks scanner in the user's browser from a
Windows application window. It does not use a local DuckDB dataset or require
Docker, Python, or a terminal on the user's machine. Keep the application window
open while scanning; select **Exit** to stop its local service.

The launcher reads per-user configuration from
`%USERPROFILE%\Documents\DataPulse`. Create that folder and place these files
there before launch:

- `scanner-profile.yml`: the approved Databricks profile described below.
- `ledger_target.yml`: the approved PostgreSQL ledger target policy described below.
- `.env`: that user's PostgreSQL connection settings, unless supplied through
  their process environment. Until the organization establishes its preferred
  authentication method, keep credentials in this per-user file, do not
  distribute shared passwords or embed secrets in the executable, and protect
  the file using appropriate Windows permissions.

Users should obtain the approved profile and ledger policy from the
organization's designated DataPulse deployment owner; this repository does not
identify that owner or generate a profile for each user. Users should not invent
or independently change profile values: the profile must match the revision
activated through the trusted release process. The organization must establish
who owns profile approval and publication before deploying the scanner.

The database must already be migrated, and the profile must be activated through
the trusted release process. The target policy must match both the connection
settings and the ledger identity. Databricks uses the existing browser-based SSO
flow. The default request ID column is `era_document_id`; a provisioned process
environment may set `DATAPULSE_REQUEST_ID_COLUMN` if needed. Deployments using
the previous default must set it to `request_id` to preserve their behavior.

To build the prototype on Windows, from a development environment:

```powershell
python -m pip install -e ".[windows-build]"
python -m PyInstaller --onedir --windowed --name DataPulseScanner `
  --exclude-module duckdb --collect-all datapulse --collect-all databricks `
  --distpath .\dist --workpath .\build\windows-prototype\work `
  --specpath .\build\windows-prototype .\src\datapulse\ui\windows_launcher.py
```

Distribute the complete `dist\DataPulseScanner` folder, not only the executable.
Users can create a desktop shortcut to `DataPulseScanner.exe`. This prototype
is not an installer and has not been validated against your organization's
Databricks and PostgreSQL authentication or distribution policies.

## Local FastAPI UI with CSV files

The UI requires a PostgreSQL audit-ledger database. From the repository root,
install the development dependencies, apply the schema once, and start the UI:

```powershell
python -m pip install -e ".[dev]"
datapulse ledger migrate --ledger-policy .\ledger_target.yml --env-file .env
datapulse-ui --ledger-policy .\ledger_target.yml --env-file .env --target-csv stability_data.csv --baseline-csv stability_result.csv --request-id-column test_id
```

The default env file is `.env`. It may contain either `DATAPULSE_POSTGRES_DSN`
or all five connection settings: `DB_HOST`, `DB_NAME`, `DB_USER`,
`DB_PASSWORD`, and `DB_PORT`. An explicit `--postgres-dsn` or the
`DATAPULSE_POSTGRES_DSN` process variable takes precedence. Keep credentials
out of source control.

Open `http://127.0.0.1:8765`. For the supplied sample files, try MKV
`MKV-810001`, request ID `110001`, and source system `LIMS`. The sample CSVs use
`test_id` for numeric IDs; the default UI column is `era_document_id`. Use
`--request-id-column` to select the numeric ID column shared by the target and
comparison datasets. To preserve the previous default, pass
`--request-id-column request_id`. Keep real
database credentials in the ignored `.env` file or environment; do not commit them.

After a scan, the UI shows the health report with all executed checks and reported
samples. Select an indicator or use the available filters to narrow the results.
Indicators and diagnostics identify incomplete or unavailable data; sample limits
still apply. Use **Download HTML report** to save a standalone copy through your
browser. The scan API no longer accepts `html_report_path`; CLI report export via
`--html-report` remains available.

## Check suite preflight and execution

Use `datapulse run config.yaml --dry-run` to validate a YAML or JSON suite and
resolve its check types. Preflight reports all type-resolution errors and exits
with code 2 if any are found. It does not open the dataset, construct or evaluate
checks, or persist a Validation Run. Plugin discovery imports installed plugin
modules, so their module-level code may run even during preflight. Preflight does
not validate plugin constructor parameters or dataset-dependent prerequisites.

A normal run requires an approved ledger target. It resolves every check type
before opening the dataset, then prepares the dataset and baseline and constructs
all evaluators before evaluating any check. Type-resolution or evaluator
construction errors prevent all evaluations and are recorded as error results;
a newly profiled baseline candidate is not saved. `--fail-fast` applies only
during evaluation. Dataset-dependent `pre_check` validation remains part of each
check's evaluation. If some checks have no result, the CLI reports their count
without assuming whether setup or fail-fast stopped the run.

### CLI exit-code contract

The process exit code is the gate outcome: `0` means no blocking failures,
`1` means one or more CRITICAL checks failed, and `2` means a specification,
configuration, dataset, engine, ledger, or other run-level error occurred. A
run-level error takes precedence over a CRITICAL check failure. Warnings and
non-critical check failures do not block the gate.

The `datapulse-ui` command is a long-lived server rather than a suite-gate
process. Startup or server errors exit with `2`; individual scan outcomes are
returned through the UI/API and do not change the server process exit code.
Reporting and console-output failures are diagnostic only and do not replace
the exit code already determined for the command.

Not-null, cluster detection, Levenshtein, and pattern anomaly checks can omit
`columns` to evaluate available columns. Cluster detection and Levenshtein also
apply their built-in field exclusion policies. Use `exclude_columns` to omit
specific columns, or set `columns` to an explicit list. Explicitly selected
columns that are not excluded must exist; missing columns produce a
`FAILED / COLUMN_MISSING` result with missing and available names in
`metrics.error_details`. Dataset setup and schema inspection can execute SQL
before checks run, but a check with missing required columns does not execute
its data query.

Levenshtein's `max_distinct_threshold` applies to each evaluated column. If a
column exceeds the limit, the check returns `ERROR` rather than passing with
incomplete coverage. The column, limit, and observed lower bound are available
in `metrics.error_details`, along with any earlier near-match findings.
Numeric drift also returns `ERROR` when a required column lacks an observable
baseline or runtime mean; partial metrics identify unevaluated columns and retain
any drift findings from columns already evaluated.

Plugin authors register a `BaseCheck` subclass in the `datapulse.checks` entry
point group under the configured check type. Implement `pre_check` and
`run_check`, and optionally `post_check`; do not override or replace `evaluate`.
The shared lifecycle runs these hooks in order and skips execution and post-check
when `pre_check` fails. Existing plugins that override `evaluate` must move that
logic into the hooks. A custom `from_spec` must return an instance of its check
class. Each type must be unique: a conflict
between built-in and plugin checks or between plugins stops check registry
initialization and identifies both sources. Rename or remove the conflicting
entry point before running DataPulse. Unknown types report `UNKNOWN_CHECK_TYPE`;
referenced plugin loading, discovery,
or registration failures report `PLUGIN_LOAD_FAILED`. Raise
`CheckConfigurationError` from `from_spec` for invalid plugin configuration to
report `CONFIGURATION_INVALID`; other plugin construction failures report
`PLUGIN_LOAD_FAILED`. Constructor validation runs during a normal run, not
preflight.

Plugin specs can use top-level `columns` and `exclude_columns` for the same
selection behavior. Plugins can read `context.selected_columns`; column names
hidden in plugin-specific `params` are not validated automatically.

## Shared ledger target policy

The UI, ledger commands, and non-dry-run CLI scans require `--ledger-policy`
with a reviewed, credential-free YAML file:

```yaml
ledger_id: shared-production
host: your-postgres-host
port: 5432
database: datapulse
```

The migration command writes this identity marker to the shared ledger:

```powershell
datapulse ledger migrate --ledger-policy .\ledger_target.yml --env-file .env
```

The policy file must contain exactly the four shown keys, with non-empty string
values and an integer port. Migration can claim an unassigned ledger identity or
confirm the same identity; it will not silently reassign an existing ledger.

The UI, `datapulse run`, and profile activation commands verify the resolved DSN
and ledger identity marker before use:

```powershell
datapulse-ui --ledger-policy .\ledger_target.yml --env-file .env --profile .\scanner-profile.yml
datapulse run config.yaml --ledger-policy .\ledger_target.yml --env-file .env
datapulse ledger activate-profile .\scanner-profile.yml --revision <approved-commit> --ledger-policy .\ledger_target.yml --env-file .env
```

## Local FastAPI UI with Databricks

The Databricks UI mode reads only direct Delta tables named by a version-controlled
profile. The profile contains relation names and warehouse connection coordinates,
not credentials:

```yaml
profile_name: stability
server_hostname: your-workspace-host
http_path: /sql/1.0/warehouses/your-warehouse-id
environments:
  DEV:
    target:
      dataset_name: stability_results
      catalog: analytics_dev
      schema_name: quality
      table_name: stability_results
    comparison:
      dataset_name: stability_result
      catalog: analytics_dev
      schema_name: quality
      table_name: stability_result
```

Install the Databricks connector and migrate the shared ledger. Each person must
connect as their own PostgreSQL identity; the exact Merck authentication method
must be supplied by the organization's database/authentication owners:

```powershell
python -m pip install -e ".[databricks]"
datapulse ledger migrate --ledger-policy .\ledger_target.yml --env-file .env
datapulse ledger activate-profile .\scanner-profile.yml --revision <approved-commit> --ledger-policy .\ledger_target.yml --env-file .env
datapulse-ui --profile .\scanner-profile.yml --ledger-policy .\ledger_target.yml --env-file .env --request-id-column request_id
```

The activation command is intended for a trusted release job using the
`datapulse_profile_publisher` PostgreSQL role. It records the approved profile
hash and source-control revision in the shared ledger. Scanner users only read
that registry; a stale or unregistered local profile blocks scans. The user must
update their checkout after a profile change.

Use a migration/owner role distinct from every scanner login; scanner roles must
not own the schema/tables or inherit owner/superuser privileges. A database
administrator must provision the scanner, Steward, and profile-publisher roles,
then grant the scanner role only the operations it needs. For example:

```sql
GRANT USAGE ON SCHEMA datapulse_audit TO datapulse_scanner;
GRANT SELECT, INSERT ON datapulse_audit.validation_run TO datapulse_scanner;
GRANT SELECT, INSERT ON datapulse_audit.check_result TO datapulse_scanner;
GRANT SELECT, INSERT ON datapulse_audit.drift_event TO datapulse_scanner;
GRANT SELECT ON datapulse_audit.schema_baseline TO datapulse_scanner;
GRANT SELECT ON datapulse_audit.active_scanner_profile TO datapulse_scanner;
GRANT EXECUTE ON FUNCTION datapulse_audit.append_schema_baseline(
  TEXT, TEXT, TEXT, TEXT, INTEGER, UUID, TEXT, TEXT, TIMESTAMPTZ, JSONB
) TO datapulse_scanner;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA datapulse_audit TO datapulse_scanner;
GRANT USAGE ON SCHEMA datapulse_audit TO datapulse_profile_publisher;
GRANT EXECUTE ON FUNCTION datapulse_audit.activate_scanner_profile(
  TEXT, TEXT, TEXT
) TO datapulse_profile_publisher;
```

Do not grant scanner identities direct writes to `schema_baseline` or the profile
registry. Grant later baseline-update authority through membership in
`datapulse_baseline_steward`; grant profile activation only to the release
publisher. The deployment migration revokes direct baseline-table modification
grants. Databricks group-to-PostgreSQL role provisioning remains an organizational
setup task; the local scanner does not grant itself Steward access.

For each scan, DataPulse checks the configured relations are Delta tables, resolves
their latest versions, and queries those exact versions. The ledger records the
target/comparison relation and version, Databricks `session_user()`, profile hash,
and PostgreSQL writer identity. First-run baseline profiling uses the full
unfiltered target relation; subsequent UI checks may use the requested filters.

## Tests

Install the project and development dependencies, then run:

```powershell
python -m pip install -e ".[dev]"
python -m pytest
ruff check src/ tests/
mypy --strict src/
```
