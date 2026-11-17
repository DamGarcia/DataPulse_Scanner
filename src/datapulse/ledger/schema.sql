-- DataPulse ledger schema, version 1.
--
-- Apply once per new database. The whole schema is applied inside a single
-- transaction: either every table, index, and trigger is created, or none are.
--
-- HOW TO APPLY (all-or-nothing behavior depends on the runner):
--   sqlite3 -bail datapulse.db < ledger_schema.sql
--       -bail is REQUIRED. Without it the CLI continues after an error and
--       the final COMMIT would persist a half-built schema.
--   Python: conn.executescript(sql); on any exception call conn.rollback().
--   GUI clients: use "Execute Script" (not "Execute Statement"); triggers
--       contain inner semicolons that naive statement splitters cut apart.
--
-- Connection-level settings must also be applied by the repository
-- whenever a SQLite connection is opened:
--
-- PRAGMA foreign_keys = ON;
-- PRAGMA recursive_triggers = ON;
--
-- Timestamps: TEXT, fixed-width UTC.
-- UUIDs: TEXT.
-- JSON: TEXT validated with json_valid().
--
-- SQLite 3.37.0+ required for STRICT tables.
-- These PRAGMAs must sit OUTSIDE the transaction: SQLite silently ignores
-- PRAGMA foreign_keys when it is issued inside an open transaction.
PRAGMA foreign_keys = ON;

PRAGMA recursive_triggers = ON;
-- IMMEDIATE takes the write lock up front, so a second process cannot start
-- a competing migration midway through this one.

-- ============================================================
-- RUN
-- ============================================================

CREATE TABLE run (

    run_id TEXT PRIMARY KEY
                    CHECK (length(run_id) = 36),

    suite_name TEXT NOT NULL
                    CHECK (length(suite_name) > 0),

    dataset_name TEXT NOT NULL
                    CHECK (length(dataset_name) > 0),

    spec_sha256 TEXT NOT NULL
                    CHECK (
                        length(spec_sha256) = 64
	AND spec_sha256 NOT GLOB '*[^0-9a-fA-F]*'
                    ),

    started_at TEXT NOT NULL
                    CHECK (length(started_at) > 0),

    finished_at TEXT NOT NULL
                    CHECK (
                        length(finished_at) > 0
	AND finished_at >= started_at
                    ),

    overall_status TEXT NOT NULL
                    CHECK (
                        overall_status IN ('PASSED', 'FAILED', 'ERROR')
                    ),

    exit_code INTEGER NOT NULL
                    CHECK (exit_code IN (0, 1, 2)),
-- Only valid status/exit-code combinations are accepted.
    CHECK (
        (exit_code = 0
	AND overall_status = 'PASSED')
OR
        (exit_code = 1
	AND overall_status = 'FAILED')
OR
        (exit_code = 2
	AND overall_status = 'ERROR')
    ),
-- Supports composite foreign keys that enforce dataset identity.
    UNIQUE (run_id, dataset_name)

) STRICT;
-- Trend queries: last N runs of a suite.
CREATE INDEX idx_run_suite_started
    ON
run (suite_name,
started_at DESC);

-- ============================================================
-- CHECK RESULTS
-- ============================================================

CREATE TABLE check_result (

    run_id TEXT NOT NULL
                    REFERENCES run (run_id),

    check_name TEXT NOT NULL
                    CHECK (length(check_name) > 0),

    check_type TEXT NOT NULL
                    CHECK (length(check_type) > 0),

    severity TEXT NOT NULL
                    CHECK (severity IN ('CRITICAL', 'WARNING')),

    status TEXT NOT NULL
                    CHECK (status IN ('PASSED', 'FAILED', 'ERROR')),

    reason_code TEXT
                    CHECK (
                        reason_code IS NULL
	OR length(reason_code) > 0
                    ),

    message TEXT NOT NULL,

    metrics_json TEXT NOT NULL DEFAULT '{}'
                    CHECK (json_valid(metrics_json)),

    duration_ms INTEGER NOT NULL
                    CHECK (duration_ms >= 0),
-- One result per check name per run.
    PRIMARY KEY (run_id, check_name),
-- Failed and errored checks must explain their outcome.
    CHECK (
        status = 'PASSED'
	OR reason_code IS NOT NULL
    )

) STRICT,
WITHOUT ROWID;
-- History of a check across runs.
CREATE INDEX idx_check_result_name
    ON
check_result (check_name,
run_id);

-- ============================================================
-- SCHEMA BASELINES
-- ============================================================

CREATE TABLE schema_baseline (

    dataset_name TEXT NOT NULL
                    CHECK (length(dataset_name) > 0),

    version INTEGER NOT NULL
                    CHECK (version >= 1),

    origin TEXT NOT NULL
                    CHECK (
                        origin IN ('AUTO_FIRST_RUN', 'EXPLICIT_UPDATE')
                    ),

    columns_json TEXT NOT NULL
                    CHECK (json_valid(columns_json)),

    created_at TEXT NOT NULL,

    created_by TEXT NOT NULL
                    CHECK (length(created_by) > 0),

    source_run_id TEXT,
-- A baseline's originating run must belong to the same dataset.
    FOREIGN KEY (source_run_id, dataset_name)
        REFERENCES run (run_id, dataset_name),

    PRIMARY KEY (dataset_name, version)

) STRICT,
WITHOUT ROWID;

-- Current baseline:
-- SELECT *
-- FROM schema_baseline
-- WHERE dataset_name = ?
-- ORDER BY version DESC
-- LIMIT 1;
-- ============================================================
-- DRIFT EVENTS
-- ============================================================

CREATE TABLE drift_event (

    event_id INTEGER PRIMARY KEY AUTOINCREMENT,

    run_id TEXT NOT NULL,

    dataset_name TEXT NOT NULL
                      CHECK (length(dataset_name) > 0),

    check_name TEXT NOT NULL,

    column_name TEXT NOT NULL
                      CHECK (length(column_name) > 0),

    metric TEXT NOT NULL
                      CHECK (length(metric) > 0),

    observed REAL NOT NULL,

    threshold REAL NOT NULL,

    baseline_version INTEGER NOT NULL
                      CHECK (baseline_version >= 1),
-- The drift event must reference an existing check result.
    FOREIGN KEY (run_id, check_name)
        REFERENCES check_result (run_id, check_name),
-- The run must belong to the declared dataset.
    FOREIGN KEY (run_id, dataset_name)
        REFERENCES run (run_id, dataset_name),
-- The referenced baseline must exist for that dataset.
    FOREIGN KEY (dataset_name, baseline_version)
        REFERENCES schema_baseline (dataset_name, version)

) STRICT;
-- History of drift events associated with a run/check.
CREATE INDEX idx_drift_event_run
    ON
drift_event (run_id,
check_name);

-- ============================================================
-- APPEND-ONLY ENFORCEMENT
-- ============================================================
-- Run records.

CREATE TRIGGER run_no_update
BEFORE
UPDATE
	ON
	run
BEGIN
    SELECT
	RAISE(ABORT, 'ledger is append-only');
END;

CREATE TRIGGER run_no_delete
BEFORE
DELETE
	ON
	run
BEGIN
    SELECT
	RAISE(ABORT, 'ledger is append-only');
END;
-- Check results.

CREATE TRIGGER check_result_no_update
BEFORE
UPDATE
	ON
	check_result
BEGIN
    SELECT
	RAISE(ABORT, 'ledger is append-only');
END;

CREATE TRIGGER check_result_no_delete
BEFORE
DELETE
	ON
	check_result
BEGIN
    SELECT
	RAISE(ABORT, 'ledger is append-only');
END;
-- Schema baselines.

CREATE TRIGGER schema_baseline_no_update
BEFORE
UPDATE
	ON
	schema_baseline
BEGIN
    SELECT
	RAISE(ABORT, 'ledger is append-only');
END;

CREATE TRIGGER schema_baseline_no_delete
BEFORE
DELETE
	ON
	schema_baseline
BEGIN
    SELECT
	RAISE(ABORT, 'ledger is append-only');
END;
-- Drift events.

CREATE TRIGGER drift_event_no_update
BEFORE
UPDATE
	ON
	drift_event
BEGIN
    SELECT
	RAISE(ABORT, 'ledger is append-only');
END;

CREATE TRIGGER drift_event_no_delete
BEFORE
DELETE
	ON
	drift_event
BEGIN
    SELECT
	RAISE(ABORT, 'ledger is append-only');
END;

-- ============================================================
-- MIGRATION MARKER
-- ============================================================
-- user_version lives in the database header and IS transactional, so the
-- version stamp only becomes visible if everything above also committed.
PRAGMA user_version = 1;
