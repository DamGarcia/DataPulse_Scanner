-- DataPulse audit ledger schema, version 1 baseline (PostgreSQL 12+).
--
-- ATOMIC: schema, tables, indexes, triggers and the migration stamp sit inside one
-- BEGIN ... COMMIT. PostgreSQL DDL is fully transactional, so a failure mid-script
-- leaves nothing behind. (Unlike SQLite's CLI, PostgreSQL turns COMMIT into ROLLBACK
-- when the transaction has already errored, so a half-built schema cannot persist.)
--
-- HOW TO APPLY
--   CLI:        psql -v ON_ERROR_STOP=1 -f ledger_schema_postgres.sql "$DATABASE_URL"
--               ON_ERROR_STOP stops at the first error with a clear message instead
--               of echoing a cascade of "transaction is aborted" errors.
--   Repository: if your driver already opens a transaction per connection, delete the
--               BEGIN/COMMIT below and let the driver own commit/rollback.
--   GUI:        run as a single script, not statement by statement.
--
-- PER-CONNECTION SETTINGS: none required. SQLite needed PRAGMA foreign_keys and
-- PRAGMA recursive_triggers on every connection; in PostgreSQL, foreign keys are
-- always enforced and there is no REPLACE statement to bypass the append-only triggers.
--
-- VOCABULARY: status, severity and exit_code mirror datapulse.core.common
-- (CheckStatus, Severity, ExitCode.to_int()). test_audit_ledger.py fails if they drift.
--
-- Timestamps: TIMESTAMPTZ (stored as UTC, microsecond precision). Pass timezone-AWARE
--             values from the repository; a naive value is silently interpreted in the
--             session TimeZone and would shift the audit trail.
-- UUIDs:      UUID type. Input is canonicalized (lowercase, hyphenated) on read-back.
-- JSON:       JSONB. Validity is guaranteed by the type, so json_valid() checks are gone.
--             Column names keep the *_json suffix so repository SQL stays unchanged.

BEGIN;

-- Fail fast instead of hanging if another session holds a conflicting lock.
SET LOCAL lock_timeout = '10s';

-- Serializes concurrent migrators (the equivalent of SQLite's BEGIN IMMEDIATE).
-- The lock auto-releases at COMMIT/ROLLBACK. A second runner waits, then fails on
-- CREATE SCHEMA below, which is the desired "already applied" outcome.
SELECT pg_advisory_xact_lock(hashtext('datapulse.ledger.migration'));

-- Dedicated schema: the instance is shared, so keep ledger objects off `public`.
CREATE SCHEMA IF NOT EXISTS datapulse_audit;
SET LOCAL search_path = datapulse_audit;

-- ============================================================
-- RUN
-- ============================================================

CREATE TABLE IF NOT EXISTS validation_run (
    run_id         UUID PRIMARY KEY,
    suite_name     TEXT NOT NULL CHECK (length(suite_name) > 0),
    dataset_name   TEXT NOT NULL CHECK (length(dataset_name) > 0),
    environment    TEXT NOT NULL CHECK (environment IN ('DEV','TEST','UAT','PROD')),
    catalog        TEXT NOT NULL CHECK (length(catalog) > 0),
    spec_sha256    TEXT NOT NULL CHECK (spec_sha256 ~ '^[0-9a-fA-F]{64}$'),
    started_at     TIMESTAMPTZ NOT NULL,
    finished_at    TIMESTAMPTZ NOT NULL CHECK (finished_at >= started_at),
    overall_status TEXT NOT NULL CHECK (overall_status IN ('PASSED', 'FAILED', 'ERROR')),
    -- ExitCode.to_int(): OK=0, CHECKS_FAILED=1, RUN_ERROR=2
    exit_code      SMALLINT NOT NULL CHECK (exit_code IN (0, 1, 2)),

    -- Only valid status/exit-code combinations are accepted.
    CHECK (
        (exit_code = 0 AND overall_status = 'PASSED')
        OR (exit_code = 1 AND overall_status = 'FAILED')
        OR (exit_code = 2 AND overall_status = 'ERROR')
    ),
    -- Supports composite foreign keys that enforce dataset identity.
    UNIQUE (run_id, environment, catalog, dataset_name)
);

-- Trend queries: last N runs of a suite / of a dataset.
CREATE INDEX IF NOT EXISTS idx_validation_run_suite_started
    ON validation_run (suite_name, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_validation_run_dataset_started
    ON validation_run (dataset_name, started_at DESC);

-- ============================================================
-- CHECK RESULTS
-- ============================================================

CREATE TABLE IF NOT EXISTS check_result (
    run_id       UUID NOT NULL REFERENCES validation_run (run_id),
    dataset_name TEXT NOT NULL CHECK (length(dataset_name) > 0),
    environment  TEXT NOT NULL,
    catalog      TEXT NOT NULL,
    check_name   TEXT NOT NULL CHECK (length(check_name) > 0),
    check_type   TEXT NOT NULL CHECK (length(check_type) > 0),
    -- INFO is persisted on purpose: it is the observability tier. It never blocks
    -- a pipeline (see CheckResult.is_blocking) but must remain queryable history.
    severity     TEXT NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'CRITICAL')),
    status       TEXT NOT NULL CHECK (status IN ('PASSED', 'FAILED', 'ERROR')),
    reason_code  TEXT CHECK (reason_code IS NULL OR length(reason_code) > 0),
    message      TEXT NOT NULL,
    metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    duration_ms  INTEGER NOT NULL CHECK (duration_ms >= 0),

    -- One result per check name per run.
    PRIMARY KEY (run_id, check_name),
    FOREIGN KEY (run_id, environment, catalog, dataset_name)
        REFERENCES validation_run (run_id, environment, catalog, dataset_name),
    -- Failed and errored checks must explain their outcome.
    CHECK (status = 'PASSED' OR reason_code IS NOT NULL)
);

-- History of a check across runs.
CREATE INDEX IF NOT EXISTS idx_check_result_name ON check_result (check_name, run_id);

-- ============================================================
-- SCHEMA BASELINES
-- ============================================================

CREATE TABLE IF NOT EXISTS schema_baseline (
    dataset_name  TEXT NOT NULL CHECK (length(dataset_name) > 0),
    environment   TEXT NOT NULL CHECK (environment IN ('DEV','TEST','UAT','PROD')),
    catalog       TEXT NOT NULL CHECK (length(catalog) > 0),
    version       INTEGER NOT NULL CHECK (version >= 1),
    origin        TEXT NOT NULL CHECK (origin IN ('AUTO_FIRST_RUN', 'EXPLICIT_UPDATE')),
    created_at    TIMESTAMPTZ NOT NULL,
    created_by    TEXT NOT NULL CHECK (length(created_by) > 0),
    source_run_id UUID,
    payload_json  JSONB NOT NULL,

    PRIMARY KEY (environment, catalog, dataset_name, version),
    -- A baseline's originating run must belong to the same dataset.
    -- Default MATCH SIMPLE: the check is skipped when source_run_id is NULL.
    FOREIGN KEY (source_run_id, environment, catalog, dataset_name)
        REFERENCES validation_run (run_id, environment, catalog, dataset_name)
);

-- Current baseline:
--   SELECT * FROM datapulse_audit.schema_baseline WHERE dataset_name = $1 ORDER BY version DESC LIMIT 1;

-- ============================================================
-- DRIFT EVENTS
-- ============================================================

CREATE TABLE IF NOT EXISTS drift_event (
    -- IDENTITY sequences never reuse values, matching SQLite AUTOINCREMENT semantics.
    event_id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id           UUID NOT NULL,
    dataset_name     TEXT NOT NULL CHECK (length(dataset_name) > 0),
    environment      TEXT NOT NULL,
    catalog          TEXT NOT NULL,
    check_name       TEXT NOT NULL,
    column_name      TEXT NOT NULL CHECK (length(column_name) > 0),
    metric           TEXT NOT NULL CHECK (length(metric) > 0),
    -- DOUBLE PRECISION, not REAL: PostgreSQL REAL is 4-byte, SQLite REAL is 8-byte.
    -- Using REAL would silently round observed values and could flip threshold comparisons.
    -- NaN is rejected explicitly: SQLite stored NaN as NULL (so NOT NULL caught it),
    -- but PostgreSQL accepts NaN as a normal value.
    observed         DOUBLE PRECISION NOT NULL CHECK (observed  <> 'NaN'::float8),
    threshold        DOUBLE PRECISION NOT NULL CHECK (threshold <> 'NaN'::float8),
    baseline_version INTEGER NOT NULL CHECK (baseline_version >= 1),

    -- The drift event must reference an existing check result.
    FOREIGN KEY (run_id, check_name) REFERENCES check_result (run_id, check_name),
    -- The run must belong to the declared dataset.
    FOREIGN KEY (run_id, environment, catalog, dataset_name)
        REFERENCES validation_run (run_id, environment, catalog, dataset_name),
    -- The referenced baseline must exist for that dataset.
    FOREIGN KEY (environment, catalog, dataset_name, baseline_version)
        REFERENCES schema_baseline (environment, catalog, dataset_name, version)
);

CREATE INDEX IF NOT EXISTS idx_drift_event_run ON drift_event (run_id, check_name);

-- Note: FK child columns are deliberately not indexed beyond the above. PostgreSQL
-- only scans child tables on parent UPDATE/DELETE, and the triggers below make
-- those impossible, so the usual "index every FK" advice does not apply here.

-- ============================================================
-- MIGRATION MARKER
-- ============================================================
-- Replaces PRAGMA user_version. Current version:
--   SELECT max(version) FROM datapulse_audit.schema_migration;
-- Becomes visible only if everything above also committed.

CREATE TABLE IF NOT EXISTS schema_migration (
    version     INTEGER PRIMARY KEY CHECK (version >= 1),
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    description TEXT NOT NULL CHECK (length(description) > 0)
);

INSERT INTO schema_migration (version, description)
VALUES (1, 'initial audit ledger schema')
ON CONFLICT (version) DO NOTHING;

-- ============================================================
-- APPEND-ONLY ENFORCEMENT
-- ============================================================

CREATE OR REPLACE FUNCTION ledger_reject_mutation() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    -- restrict_violation (SQLSTATE 23001) lets the repository catch this specific
    -- failure instead of string-matching the message.
    RAISE EXCEPTION 'ledger is append-only' USING ERRCODE = 'restrict_violation';
END;
$$;

-- Row-level for UPDATE/DELETE: INSERT ... ON CONFLICT DO UPDATE is rejected only when
-- it would actually modify an existing row, matching the original SQLite behavior.
-- Statement-level for TRUNCATE: it is a separate command that skips row triggers, and
-- would otherwise wipe a table without firing anything.
DROP TRIGGER IF EXISTS validation_run_no_change ON validation_run;
CREATE TRIGGER validation_run_no_change BEFORE UPDATE OR DELETE ON validation_run
    FOR EACH ROW EXECUTE FUNCTION ledger_reject_mutation();
DROP TRIGGER IF EXISTS validation_run_no_truncate ON validation_run;
CREATE TRIGGER validation_run_no_truncate BEFORE TRUNCATE ON validation_run
    FOR EACH STATEMENT EXECUTE FUNCTION ledger_reject_mutation();

DROP TRIGGER IF EXISTS check_result_no_change ON check_result;
CREATE TRIGGER check_result_no_change BEFORE UPDATE OR DELETE ON check_result
    FOR EACH ROW EXECUTE FUNCTION ledger_reject_mutation();
DROP TRIGGER IF EXISTS check_result_no_truncate ON check_result;
CREATE TRIGGER check_result_no_truncate BEFORE TRUNCATE ON check_result
    FOR EACH STATEMENT EXECUTE FUNCTION ledger_reject_mutation();

DROP TRIGGER IF EXISTS schema_baseline_no_change ON schema_baseline;
CREATE TRIGGER schema_baseline_no_change BEFORE UPDATE OR DELETE ON schema_baseline
    FOR EACH ROW EXECUTE FUNCTION ledger_reject_mutation();
DROP TRIGGER IF EXISTS schema_baseline_no_truncate ON schema_baseline;
CREATE TRIGGER schema_baseline_no_truncate BEFORE TRUNCATE ON schema_baseline
    FOR EACH STATEMENT EXECUTE FUNCTION ledger_reject_mutation();

DROP TRIGGER IF EXISTS drift_event_no_change ON drift_event;
CREATE TRIGGER drift_event_no_change BEFORE UPDATE OR DELETE ON drift_event
    FOR EACH ROW EXECUTE FUNCTION ledger_reject_mutation();
DROP TRIGGER IF EXISTS drift_event_no_truncate ON drift_event;
CREATE TRIGGER drift_event_no_truncate BEFORE TRUNCATE ON drift_event
    FOR EACH STATEMENT EXECUTE FUNCTION ledger_reject_mutation();

DROP TRIGGER IF EXISTS schema_migration_no_change ON schema_migration;
CREATE TRIGGER schema_migration_no_change BEFORE UPDATE OR DELETE ON schema_migration
    FOR EACH ROW EXECUTE FUNCTION ledger_reject_mutation();
DROP TRIGGER IF EXISTS schema_migration_no_truncate ON schema_migration;
CREATE TRIGGER schema_migration_no_truncate BEFORE TRUNCATE ON schema_migration
    FOR EACH STATEMENT EXECUTE FUNCTION ledger_reject_mutation();

-- ============================================================
-- PRIVILEGES (template: adjust role names, then uncomment)
-- ============================================================
-- Triggers are a guardrail, not a wall: a table owner or superuser can run
-- ALTER TABLE ... DISABLE TRIGGER, or SET session_replication_role = replica, and
-- skip them. The real enforcement is that the application role cannot do either.
-- Run the app as a role that owns nothing and holds only INSERT + SELECT.
--
-- GRANT USAGE ON SCHEMA datapulse_audit TO datapulse_app;
-- GRANT SELECT, INSERT ON datapulse_audit.validation_run TO datapulse_app;
-- GRANT SELECT, INSERT ON datapulse_audit.check_result TO datapulse_app;
-- GRANT SELECT, INSERT ON datapulse_audit.drift_event TO datapulse_app;
-- GRANT SELECT ON datapulse_audit.schema_baseline TO datapulse_app;
-- GRANT SELECT ON datapulse_audit.active_scanner_profile TO datapulse_app;
-- GRANT EXECUTE ON FUNCTION datapulse_audit.append_schema_baseline(
--     TEXT, TEXT, TEXT, TEXT, INTEGER, UUID, TEXT, TEXT, TIMESTAMPTZ, JSONB
-- ) TO datapulse_app;
-- GRANT USAGE ON ALL SEQUENCES IN SCHEMA datapulse_audit TO datapulse_app;
-- GRANT SELECT ON ALL TABLES IN SCHEMA datapulse_audit TO datapulse_analyst;
-- Grant EXECUTE on activate_scanner_profile to the dedicated, centrally managed
-- datapulse_profile_publisher role only. Never grant scanner roles direct INSERT
-- on schema_baseline or profile-registry tables.

COMMIT;