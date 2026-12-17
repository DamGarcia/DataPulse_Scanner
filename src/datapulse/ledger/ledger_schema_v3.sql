-- DataPulse audit ledger schema version 3.
-- Adds a stable, database-owned shared-ledger identity marker.

BEGIN;

SET LOCAL lock_timeout = '10s';
SELECT pg_advisory_xact_lock(hashtext('datapulse.ledger.migration.v3'));

CREATE TABLE IF NOT EXISTS datapulse_audit.ledger_identity (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE
        CHECK (singleton),
    ledger_id TEXT NOT NULL CHECK (length(ledger_id) > 0),
    declared_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO datapulse_audit.ledger_identity (singleton, ledger_id)
VALUES (TRUE, 'unassigned')
ON CONFLICT (singleton) DO NOTHING;

INSERT INTO datapulse_audit.schema_migration (version, description)
VALUES (3, 'stable shared-ledger identity marker')
ON CONFLICT (version) DO NOTHING;

REVOKE ALL ON TABLE datapulse_audit.ledger_identity FROM PUBLIC;

COMMIT;
