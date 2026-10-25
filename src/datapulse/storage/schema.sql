-- DataPulse ledger schema, version 1.
-- Apply once per new database. Foreign keys are a per-connection setting in SQLite,
-- so the repository must also execute `PRAGMA foreign_keys = ON;` on every connection.
--
-- Timestamps: TEXT, fixed-width UTC (see models.common.to_db_timestamp).
-- UUIDs: TEXT. JSON: TEXT validated with json_valid().

PRAGMA foreign_keys = ON;

CREATE TABLE run (
    run_id         TEXT PRIMARY KEY,
    suite_name     TEXT NOT NULL,
    dataset_name   TEXT NOT NULL,
    spec_sha256    TEXT NOT NULL CHECK (length(spec_sha256) = 64),
    started_at     TEXT NOT NULL,
    finished_at    TEXT NOT NULL,
    overall_status TEXT NOT NULL CHECK (overall_status IN ('PASSED', 'FAILED', 'ERROR')),
    exit_code      INTEGER NOT NULL CHECK (exit_code IN (0, 1, 2)),
    -- The only allowed status/exit pairings (mirrors the decision table).
    CHECK (
        (exit_code = 0 AND overall_status = 'PASSED') OR
        (exit_code = 1 AND overall_status = 'FAILED') OR
        (exit_code = 2 AND overall_status = 'ERROR')
    )
) STRICT;

-- Trend queries: "last N runs of this suite".
CREATE INDEX idx_run_suite_started ON run (suite_name, started_at DESC);

CREATE TABLE check_result (
    run_id       TEXT NOT NULL REFERENCES run (run_id),
    check_name   TEXT NOT NULL,
    check_type   TEXT NOT NULL,
    severity     TEXT NOT NULL CHECK (severity IN ('CRITICAL', 'WARNING')),
    status       TEXT NOT NULL CHECK (status IN ('PASSED', 'FAILED', 'ERROR')),
    reason_code  TEXT,
    message      TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metrics_json)),
    duration_ms  INTEGER NOT NULL CHECK (duration_ms >= 0),
    -- Same uniqueness rule as the spec (DP-SPEC-05), enforced again at the storage layer.
    PRIMARY KEY (run_id, check_name),
    -- FAILED and ERROR must always say why.
    CHECK (status = 'PASSED' OR reason_code IS NOT NULL)
) STRICT, WITHOUT ROWID;

-- Trend queries: "history of this check across runs".
CREATE INDEX idx_check_result_name ON check_result (check_name, run_id);

CREATE TABLE schema_baseline (
    dataset_name  TEXT NOT NULL,
    version       INTEGER NOT NULL CHECK (version >= 1),
    origin        TEXT NOT NULL CHECK (origin IN ('AUTO_FIRST_RUN', 'EXPLICIT_UPDATE')),
    columns_json  TEXT NOT NULL CHECK (json_valid(columns_json)),
    created_at    TEXT NOT NULL,
    created_by    TEXT NOT NULL CHECK (length(created_by) > 0),
    source_run_id TEXT REFERENCES run (run_id),
    -- Current baseline = highest version:
    --   SELECT * FROM schema_baseline WHERE dataset_name = ? ORDER BY version DESC LIMIT 1;
    PRIMARY KEY (dataset_name, version)
) STRICT, WITHOUT ROWID;

CREATE TABLE drift_event (
    event_id         INTEGER PRIMARY KEY AUTOINCREMENT,  -- AUTOINCREMENT: ids are never reused
    run_id           TEXT NOT NULL,
    check_name       TEXT NOT NULL,
    column_name      TEXT NOT NULL,
    metric           TEXT NOT NULL,
    observed         REAL NOT NULL,
    threshold        REAL NOT NULL,
    baseline_version INTEGER NOT NULL CHECK (baseline_version >= 1),
    FOREIGN KEY (run_id, check_name) REFERENCES check_result (run_id, check_name)
) STRICT;

CREATE INDEX idx_drift_event_run ON drift_event (run_id, check_name);

-- Append-only ledger: history is evidence, so it is never edited or deleted.
-- Retention/pruning would need an explicit migration that drops these triggers.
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

-- Migration marker, read with `PRAGMA user_version;`.
PRAGMA user_version = 1;
