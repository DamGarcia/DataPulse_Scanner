-- DataPulse audit ledger schema version 4.
-- Record UI scan scope and support explicitly unassessed checks.
BEGIN;
SET LOCAL lock_timeout = '10s';
SELECT pg_advisory_xact_lock(hashtext('datapulse.ledger.migration.v4'));

ALTER TABLE datapulse_audit.validation_run
    ADD COLUMN IF NOT EXISTS scan_scope_json JSONB;

ALTER TABLE datapulse_audit.check_result
    DROP CONSTRAINT IF EXISTS check_result_status_check;
ALTER TABLE datapulse_audit.check_result
    ADD CONSTRAINT check_result_status_check
    CHECK (status IN ('PASSED', 'FAILED', 'ERROR', 'SKIPPED'));

INSERT INTO datapulse_audit.schema_migration (version, description)
VALUES (4, 'Record scanner scope and skipped checks')
ON CONFLICT (version) DO NOTHING;
COMMIT;
