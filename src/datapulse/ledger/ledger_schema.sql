-- DataPulse audit ledger schema, version 1 (SQLite 3.37+, STRICT tables).
--
-- ATOMIC: every table, index, trigger and the user_version stamp sit inside one
-- BEGIN IMMEDIATE ... COMMIT. DDL and `PRAGMA user_version` are transactional in
-- SQLite, so a failure mid-script leaves an empty database, never a half-built one.
--
-- HOW TO APPLY
--   Repository: QualityGateAuditLedgerRepository applies this file via executescript()
--               and calls ROLLBACK on any error.
--   Manual:     sqlite3 -bail datapulse.db < schema.sql
--               -bail is REQUIRED. Without it the CLI continues past an error and the
--               final COMMIT persists a half-built schema.
--   GUI:        use "Execute Script" (triggers contain inner semicolons).
--
-- PER-CONNECTION SETTINGS (not stored in the file; the repository sets them on EVERY
-- connection):
--   PRAGMA foreign_keys = ON;        FK clauses are ignored without it.
--   PRAGMA recursive_triggers = ON;  makes INSERT OR REPLACE fire the delete triggers
--                                    below. Without it, REPLACE silently overwrites
--                                    ledger rows and bypasses append-only.
--
-- VOCABULARY: status, severity and exit_code mirror datapulse.core.common
-- (CheckStatus, Severity, ExitCode.to_int()). test_audit_ledger.py fails if they drift.
--
-- Timestamps: TEXT, fixed-width UTC ISO-8601 with microseconds (exactly 32 chars),
--             so lexicographic order equals chronological order.
-- UUIDs: TEXT (36 chars).   JSON: TEXT validated with json_valid().

-- These two must sit OUTSIDE the transaction: SQLite ignores PRAGMA foreign_keys
-- inside an open transaction.
PRAGMA foreign_keys = ON;
PRAGMA recursive_triggers = ON;

-- IMMEDIATE takes the write lock up front, so a second process cannot start a
-- competing migration midway through this one.
BEGIN IMMEDIATE;

-- ============================================================
-- RUN
-- ============================================================

CREATE TABLE run (
    run_id         TEXT PRIMARY KEY CHECK (length(run_id) = 36),
    suite_name     TEXT NOT NULL CHECK (length(suite_name) > 0),
    dataset_name   TEXT NOT NULL CHECK (length(dataset_name) > 0),
    spec_sha256    TEXT NOT NULL
                   CHECK (length(spec_sha256) = 64
                          AND spec_sha256 NOT GLOB '*[^0-9a-fA-F]*'),
    started_at     TEXT NOT NULL CHECK (length(started_at) = 32),
    finished_at    TEXT NOT NULL
                   CHECK (length(finished_at) = 32 AND finished_at >= started_at),
    overall_status TEXT NOT NULL CHECK (overall_status IN ('PASSED', 'FAILED', 'ERROR')),
    -- ExitCode.to_int(): OK=0, CHECKS_FAILED=1, RUN_ERROR=2
    exit_code      INTEGER NOT NULL CHECK (exit_code IN (0, 1, 2)),

    -- Only valid status/exit-code combinations are accepted.
    CHECK (
        (exit_code = 0 AND overall_status = 'PASSED')
        OR (exit_code = 1 AND overall_status = 'FAILED')
        OR (exit_code = 2 AND overall_status = 'ERROR')
    ),
    -- Supports composite foreign keys that enforce dataset identity.
    UNIQUE (run_id, dataset_name)
) STRICT;

-- Trend queries: last N runs of a suite / of a dataset.
CREATE INDEX idx_run_suite_started   ON run (suite_name,   started_at DESC);
CREATE INDEX idx_run_dataset_started ON run (dataset_name, started_at DESC);

-- ============================================================
-- CHECK RESULTS
-- ============================================================

CREATE TABLE check_result (
    run_id       TEXT NOT NULL REFERENCES run (run_id),
    check_name   TEXT NOT NULL CHECK (length(check_name) > 0),
    check_type   TEXT NOT NULL CHECK (length(check_type) > 0),
    -- INFO is persisted on purpose: it is the observability tier. It never blocks
    -- a pipeline (see CheckResult.is_blocking) but must remain queryable history.
    severity     TEXT NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'CRITICAL')),
    status       TEXT NOT NULL CHECK (status IN ('PASSED', 'FAILED', 'ERROR')),
    reason_code  TEXT CHECK (reason_code IS NULL OR length(reason_code) > 0),
    message      TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metrics_json)),
    duration_ms  INTEGER NOT NULL CHECK (duration_ms >= 0),

    -- One result per check name per run.
    PRIMARY KEY (run_id, check_name),
    -- Failed and errored checks must explain their outcome.
    CHECK (status = 'PASSED' OR reason_code IS NOT NULL)
) STRICT, WITHOUT ROWID;

-- History of a check across runs.
CREATE INDEX idx_check_result_name ON check_result (check_name, run_id);

-- ============================================================
-- SCHEMA BASELINES
-- ============================================================

CREATE TABLE schema_baseline (
    dataset_name  TEXT NOT NULL CHECK (length(dataset_name) > 0),
    version       INTEGER NOT NULL CHECK (version >= 1),
    origin        TEXT NOT NULL CHECK (origin IN ('AUTO_FIRST_RUN', 'EXPLICIT_UPDATE')),
    -- JSON array of {name, dtype, stats{...}} objects (see ColumnSchema).
    columns_json  TEXT NOT NULL CHECK (json_valid(columns_json)),
    created_at    TEXT NOT NULL CHECK (length(created_at) = 32),
    created_by    TEXT NOT NULL CHECK (length(created_by) > 0),
    source_run_id TEXT,

    -- A baseline's originating run must belong to the same dataset.
    FOREIGN KEY (source_run_id, dataset_name) REFERENCES run (run_id, dataset_name),
    PRIMARY KEY (dataset_name, version)
) STRICT, WITHOUT ROWID;

-- Current baseline:
--   SELECT * FROM schema_baseline WHERE dataset_name = ? ORDER BY version DESC LIMIT 1;

-- ============================================================
-- DRIFT EVENTS
-- ============================================================

CREATE TABLE drift_event (
    event_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           TEXT NOT NULL,
    dataset_name     TEXT NOT NULL CHECK (length(dataset_name) > 0),
    check_name       TEXT NOT NULL,
    column_name      TEXT NOT NULL CHECK (length(column_name) > 0),
    metric           TEXT NOT NULL CHECK (length(metric) > 0),
    observed         REAL NOT NULL,
    threshold        REAL NOT NULL,
    baseline_version INTEGER NOT NULL CHECK (baseline_version >= 1),

    -- The drift event must reference an existing check result.
    FOREIGN KEY (run_id, check_name) REFERENCES check_result (run_id, check_name),
    -- The run must belong to the declared dataset.
    FOREIGN KEY (run_id, dataset_name) REFERENCES run (run_id, dataset_name),
    -- The referenced baseline must exist for that dataset.
    FOREIGN KEY (dataset_name, baseline_version)
        REFERENCES schema_baseline (dataset_name, version)
) STRICT;

CREATE INDEX idx_drift_event_run ON drift_event (run_id, check_name);

-- ============================================================
-- APPEND-ONLY ENFORCEMENT
-- ============================================================

CREATE TRIGGER run_no_update BEFORE UPDATE ON run
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER run_no_delete BEFORE DELETE ON run
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;

CREATE TRIGGER check_result_no_update BEFORE UPDATE ON check_result
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER check_result_no_delete BEFORE DELETE ON check_result
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;

CREATE TRIGGER schema_baseline_no_update BEFORE UPDATE ON schema_baseline
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER schema_baseline_no_delete BEFORE DELETE ON schema_baseline
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;

CREATE TRIGGER drift_event_no_update BEFORE UPDATE ON drift_event
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER drift_event_no_delete BEFORE DELETE ON drift_event
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;

-- ============================================================
-- MIGRATION MARKER
-- ============================================================
-- user_version lives in the database header and IS transactional: the stamp only
-- becomes visible if everything above also committed.
PRAGMA user_version = 1;

COMMIT;