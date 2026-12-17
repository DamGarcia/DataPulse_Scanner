# DataPulse

DataPulse is a data-quality scanner for tabular datasets. It can run checks over
local CSV files, DuckDB datasets, and Databricks SQL Warehouse tables, persist
audit history to a shared PostgreSQL ledger, and serve a local FastAPI scanner UI.

## Local FastAPI UI with CSV files

The UI requires a PostgreSQL audit-ledger database. From the repository root,
install the development dependencies, apply the schema once, and start the UI:

```powershell
python -m pip install -e ".[dev]"
datapulse ledger migrate --env-file .env
datapulse-ui --env-file .env --target-csv stability_data.csv --baseline-csv stability_result.csv --request-id-column test_id
```

The default env file is `.env`. It may contain either `DATAPULSE_POSTGRES_DSN`
or all five connection settings: `DB_HOST`, `DB_NAME`, `DB_USER`,
`DB_PASSWORD`, and `DB_PORT`. An explicit `--postgres-dsn` or the
`DATAPULSE_POSTGRES_DSN` process variable takes precedence. Keep credentials
out of source control.

Open `http://127.0.0.1:8765`. For the supplied sample files, try MKV
`MKV-810001`, request ID `110001`, and source system `LIMS`. The sample CSVs use
`test_id` for numeric IDs; the default UI column is `request_id`. Use
`--request-id-column` to select the numeric ID column in another CSV. Keep real
database credentials in the ignored `.env` file or environment; do not commit them.

## Shared ledger target policy

Normal UI and CLI entrypoints may be given `--ledger-policy` with a reviewed,
credential-free YAML file:

```yaml
ledger_id: shared-production
host: your-postgres-host
port: 5432
database: datapulse
```

The migration command writes this identity marker to the shared ledger:

```powershell
datapulse ledger migrate --ledger-policy .\ledger-target.yml --env-file .env
```

The policy file must contain exactly the four shown keys, with non-empty string
values and an integer port. Migration can claim an unassigned ledger identity or
confirm the same identity; it will not silently reassign an existing ledger.

The UI, `datapulse run`, and profile activation commands verify the resolved DSN
and ledger identity marker before use:

```powershell
datapulse-ui --ledger-policy .\ledger-target.yml --env-file .env --profile .\scanner-profile.yml
datapulse run config.yaml --ledger-policy .\ledger-target.yml --env-file .env
datapulse ledger activate-profile .\scanner-profile.yml --revision <approved-commit> --ledger-policy .\ledger-target.yml --env-file .env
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
datapulse ledger migrate --env-file .env
datapulse ledger activate-profile .\scanner-profile.yml --revision <approved-commit> --env-file .env
datapulse-ui --profile .\scanner-profile.yml --env-file .env --request-id-column request_id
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
