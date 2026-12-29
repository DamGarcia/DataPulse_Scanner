# DataPulse Scanner

DataPulse Scanner evaluates tabular data quality and displays the findings in a
browser-based report. It can scan CSV files, local DuckDB datasets, or
Databricks tables and records validation runs in a shared PostgreSQL audit
ledger.

Use DataPulse to:

- compare a target dataset with a comparison baseline;
- identify missing data, duplicates, drift, schema changes, pattern anomalies,
  and near-matching values;
- review check results and supporting findings;
- download a standalone HTML report;
- preserve validation-run history in an approved audit ledger.

## Choose how to run DataPulse

| Method | Best for | Requires |
|---|---|---|
| Browser UI with CSV files | Trying the supplied sample or scanning local CSVs | Python 3.11+, PostgreSQL |
| Browser UI with Databricks | Scanning approved Databricks tables | Python 3.11+, PostgreSQL, Databricks access |
| Command line | Automated or reproducible suite runs | Python 3.11+, suite configuration, PostgreSQL |
<!-- | Windows desktop application | Organizations that distribute an approved Databricks scanner | DataPulse Windows bundle and per-user configuration | -->

## Install

Run these commands from the repository root on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Python 3.12 or 3.13 can also be used. Install the Databricks connector instead
of the development extras when a Databricks-only environment is being prepared:

```powershell
python -m pip install -e ".[databricks]"
```

Confirm the commands are available:

```powershell
datapulse --help
datapulse-ui --help
```

## Prepare the audit ledger

The browser UI and normal command-line runs require an accessible PostgreSQL
audit ledger. Obtain a ledger policy and database credentials from the
designated deployment owner.

The policy is credential-free and identifies one approved ledger:

```yaml
ledger_id: shared-production
host: your-postgres-host
port: 5432
database: datapulse
```

Save this policy as `ledger_target.yml` locally. Keep credentials in an ignored
`.env` file or process environment, never in the policy or source files.

An `.env` file can contain either a DSN or separate connection settings:

```dotenv
DATAPULSE_POSTGRES_DSN=postgresql://user:password@host:5432/datapulse
```

Or:

```dotenv
DB_HOST=your-postgres-host
DB_NAME=datapulse
DB_USER=your-user
DB_PASSWORD=your-password
DB_PORT=5432
```

Apply the database migration once:

```powershell
datapulse ledger migrate --ledger-policy .\ledger_target.yml --env-file .env
```

Migration requires an appropriate database role. Ask the database owner before
running it. The scanner role also needs `SELECT` on
`datapulse_audit.schema_migration` to verify the installed schema version.

## Run the browser UI with CSV files

The supplied sample data is already in the repository root:

- `stability_data.csv`: target dataset
- `stability_result.csv`: comparison baseline

Start the UI:

```powershell
datapulse-ui `
  --ledger-policy .\ledger_target.yml `
  --env-file .env `
  --target-csv .\stability_data.csv `
  --baseline-csv .\stability_result.csv `
  --request-id-column test_id
```

Open <http://127.0.0.1:8765>.

### Run a sample scan

1. Select an environment: **DEV**, **TEST**, **UAT**, or **PROD**.
2. Enter the digits of the MK/V number after the fixed `MK/V-` prefix, for
   example `810001`. This matches `MK-`, `MKV-`, and `V-` values in the data.
3. Optionally enter one or more positive request IDs separated by commas, for
   example `110001`. Leave the field blank to scan all rows for the MK/V with
   a non-null request ID.
4. Optionally select a source system. The sample CSV uses `LIMS`.
5. Select **Run scan**.

The request-ID field uses positive integers. The `--request-id-column` option
must name the matching numeric column in both CSV files. The supplied sample
uses `test_id`; deployments based on an earlier convention may use
`era_document_id` or `request_id`.

To keep the server running on another loopback address or port:

```powershell
datapulse-ui --host 127.0.0.1 --port 9000 --ledger-policy .\ledger_target.yml --env-file .env
```

The host must be a loopback address. Stop the server with `Ctrl+C`.

### Review and download results

After a scan:

- select a health indicator to filter findings;
- use the finding filters to narrow results;
- expand diagnostics for check-level detail;
- select **Download HTML report** to save a standalone report.

Health indicators summarize compatible check findings:

- **Assessed**: the necessary check and source data were available.
- **Not assessed**: the necessary check or data was unavailable.
- **Partial**: the report shows incomplete coverage or truncated samples.
- **Clean**: an assessed indicator has zero reported findings.

Finding counts can overlap across checks and indicators. Use the gate outcome,
check statuses, and diagnostics rather than finding counts alone.

## Run the browser UI with Databricks

Databricks mode requires an approved, version-controlled profile and an active
PostgreSQL ledger entry for that profile.

Install the connector and migrate the ledger:

```powershell
python -m pip install -e ".[databricks]"
datapulse ledger migrate --ledger-policy .\ledger_target.yml --env-file .env
```

A trusted release job activates an approved profile:

```powershell
datapulse ledger activate-profile .\scanner-profile.yml `
  --revision <approved-commit> `
  --ledger-policy .\ledger_target.yml `
  --env-file .env
```

Start the scanner with that profile:

```powershell
datapulse-ui `
  --profile .\scanner-profile.yml `
  --ledger-policy .\ledger_target.yml `
  --env-file .env `
  --request-id-column request_id
```

Open <http://127.0.0.1:8765>, then select the environment and enter the MK/V
number digits. Request IDs are optional; leave them blank to scan all matching
rows with a non-null request ID.

The profile contains approved catalog, schema, table, and warehouse coordinates;
it should not contain credentials. Databricks authentication uses the configured
workspace browser or organizational SSO flow. Obtain the profile and ledger
policy from the deployment owner; do not independently replace profile values.

The Databricks UI runs all built-in check types on the selected target scope
using settings compiled into the application. Comparison checks use the full
approved dataset as their reference. Additional checks use the columns and thresholds in the supplied
`config.yaml` example, except that the unique check uses the combination of
`mkv_number`, `batch_number`, `batch_utilization`, `test_name`, `test_component`,
`stability_condition`, `time_point`, and `supply_chain_stage`. Pattern anomalies
use the built-in defaults. These settings are not read from `config.yaml` at
runtime. Review the configured
columns and rules against both tables before deployment; missing columns or
unsuitable rules can cause errors or failed checks. Schema regression and drift
use the ledger's schema baseline, which is separate from the comparison table.

The comparison check examines distinct non-null values in all columns shared by
the target and approved datasets. Columns present on only one side are reported
as not compared. The configured request-ID column must exist in both datasets.
The report and audit ledger record the selected scope. If no rows match, the
row-count check fails and checks that cannot be assessed are marked skipped.

The scanner requires the current audit-ledger schema. If startup reports that
migration is required, ask the ledger operator to run `datapulse ledger migrate`
against the approved target, then restart the scanner.

## Run a suite from the command line

A suite is a YAML or JSON file that defines a target dataset and the checks to
run. This repository includes a DuckDB example at `config.yaml`.

Validate a suite before opening the dataset:

```powershell
datapulse run config.yaml --dry-run
```

Dry-run preflight validates the suite and resolves check types. It does not
execute checks or record a validation run.

Run the suite and save reports:

```powershell
datapulse run config.yaml `
  --ledger-policy .\ledger_target.yml `
  --env-file .env `
  --html-report .\reports\scan-report.html `
  --json-dir .\JSON\reports
```

Useful run options:

| Option | Purpose |
|---|---|
| `--environment DEV` | Select DEV, TEST, UAT, or PROD metadata |
| `--catalog LOCAL` | Identify a Unity Catalog or `LOCAL` source |
| `--fail-fast` | Stop after the first infrastructure or engine `ERROR` |
| `--baseline-update` | Create the next schema baseline atomically with the run |
| `--html-report <path>` | Write a standalone HTML report |
| `--json-dir <path>` | Write per-check JSON status artifacts |

For an external DuckDB database, the CLI requires provenance settings:

```powershell
datapulse run config.yaml `
  --ledger-policy .\ledger_target.yml `
  --env-file .env `
  --dataset-sha256 <database-file-sha256>
```

To use a separate local comparison database:

```powershell
datapulse run config.yaml `
  --ledger-policy .\ledger_target.yml `
  --env-file .env `
  --baseline-db .\baseline.db `
  --baseline-table stability_results `
  --baseline-sha256 <baseline-file-sha256>
```

### Suite exit codes

| Code | Meaning |
|---|---|
| `0` | No check blocked the quality gate |
| `1` | One or more `CRITICAL` checks failed |
| `2` | Configuration, dataset, engine, ledger, or other run-level error |

Warnings and non-critical check failures do not block the gate. A run-level
error takes precedence over a critical check failure.

<!--
## Use the Windows desktop application

The Windows desktop bundle opens the Databricks scanner in the default browser
from a small application window.

The organization should provide a complete `DataPulseScanner` folder and the
approved configuration files. Create this per-user folder:

```text
%USERPROFILE%\Documents\DataPulse\
```

Place the approved files in that folder:

- `scanner-profile.yml`
- `ledger_target.yml`
- `.env`

The `.env` file contains the user's PostgreSQL connection settings. It may use
`DATAPULSE_POSTGRES_DSN` or the `DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`,
and `DB_PORT` settings shown above.

Start `DataPulseScanner.exe`, wait for **Scanner is running**, and use
**Open Scanner** if the browser does not open automatically. Keep the
application window open while scanning. Select **Exit** to stop the local
service.

The desktop application does not require Python or Docker on the user's
machine. The default request-ID column is `era_document_id`; set
`DATAPULSE_REQUEST_ID_COLUMN=request_id` in the process environment when a
deployment uses that earlier convention.
-->

## Command-line reference

Run built-in help:

```powershell
datapulse --help
datapulse run --help
datapulse ledger --help
datapulse-ui --help
```

Ledger commands:

```powershell
datapulse ledger migrate --ledger-policy .\ledger_target.yml --env-file .env
datapulse ledger activate-profile .\scanner-profile.yml --revision <approved-commit> --ledger-policy .\ledger_target.yml --env-file .env
```

## Troubleshooting

### The UI or CLI says a PostgreSQL DSN is missing

Set `DATAPULSE_POSTGRES_DSN` in `.env`, provide `--postgres-dsn`, or supply all
five `DB_*` connection settings.

### The ledger policy is rejected

The policy must contain exactly `ledger_id`, `host`, `port`, and `database`,
with non-empty string values and an integer port.

### A CSV or report is not found

Confirm the path from the repository root or use an absolute Windows path.
The target and comparison CSV files must exist before the UI starts.

### Request IDs are rejected

Enter comma-separated positive integers. Confirm that `--request-id-column`
names a column present in both datasets.

### The Databricks profile is stale or unregistered

Update the checkout and obtain a newly activated approved profile. The scanner
blocks stale or unregistered profiles instead of substituting local defaults.

### Credentials appear in a command or file

Remove the credential and use `.env` or a process environment. `.env` should
remain excluded from source control and should be protected with appropriate
Windows permissions.

## Reporting and privacy

Reports can contain data values and request identifiers. Store downloaded HTML
reports and JSON diagnostics according to the organization's data-handling
policy. Audit-ledger credentials, Databricks credentials, and other secrets
must not be committed to this repository.
