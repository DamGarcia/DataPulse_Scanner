-- DataPulse audit ledger schema version 2.
-- Adds source lineage, authenticated identities, and centrally approved profile hashes.

BEGIN;

SET LOCAL lock_timeout = '10s';
SELECT pg_advisory_xact_lock(hashtext('datapulse.ledger.migration.v2'));

ALTER TABLE datapulse_audit.validation_run
    ADD COLUMN IF NOT EXISTS source_relation TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS source_version BIGINT,
    ADD COLUMN IF NOT EXISTS comparison_relation TEXT,
    ADD COLUMN IF NOT EXISTS comparison_version BIGINT,
    ADD COLUMN IF NOT EXISTS run_actor TEXT,
    ADD COLUMN IF NOT EXISTS profile_name TEXT,
    ADD COLUMN IF NOT EXISTS profile_sha256 TEXT,
    ADD COLUMN IF NOT EXISTS writer_identity TEXT NOT NULL DEFAULT 'unknown';

ALTER TABLE datapulse_audit.validation_run
    ALTER COLUMN writer_identity DROP DEFAULT;

ALTER TABLE datapulse_audit.schema_baseline
    ADD COLUMN IF NOT EXISTS source_relation TEXT NOT NULL DEFAULT '';

ALTER TABLE datapulse_audit.drift_event
    ADD COLUMN IF NOT EXISTS source_relation TEXT NOT NULL DEFAULT '';

DO $$
DECLARE
    constraint_name TEXT;
BEGIN
    FOR constraint_name IN
        SELECT conname
        FROM pg_constraint
        WHERE conrelid = 'datapulse_audit.drift_event'::regclass
          AND contype = 'f'
          AND pg_get_constraintdef(oid) LIKE '%schema_baseline%'
    LOOP
        EXECUTE format(
            'ALTER TABLE datapulse_audit.drift_event DROP CONSTRAINT %I',
            constraint_name
        );
    END LOOP;
END;
$$;

ALTER TABLE datapulse_audit.schema_baseline
    DROP CONSTRAINT IF EXISTS schema_baseline_pkey;
ALTER TABLE datapulse_audit.schema_baseline
    ADD CONSTRAINT schema_baseline_pkey
    PRIMARY KEY (environment, catalog, dataset_name, source_relation, version);

ALTER TABLE datapulse_audit.drift_event
    ADD CONSTRAINT drift_event_baseline_lineage_fk
    FOREIGN KEY (environment, catalog, dataset_name, source_relation, baseline_version)
    REFERENCES datapulse_audit.schema_baseline
        (environment, catalog, dataset_name, source_relation, version);

ALTER TABLE datapulse_audit.validation_run
    DROP CONSTRAINT IF EXISTS validation_run_source_version_nonnegative;
ALTER TABLE datapulse_audit.validation_run
    ADD CONSTRAINT validation_run_source_version_nonnegative
    CHECK (source_version IS NULL OR source_version >= 0);
ALTER TABLE datapulse_audit.validation_run
    DROP CONSTRAINT IF EXISTS validation_run_comparison_version_nonnegative;
ALTER TABLE datapulse_audit.validation_run
    ADD CONSTRAINT validation_run_comparison_version_nonnegative
    CHECK (comparison_version IS NULL OR comparison_version >= 0);
ALTER TABLE datapulse_audit.validation_run
    DROP CONSTRAINT IF EXISTS validation_run_profile_sha256_valid;
ALTER TABLE datapulse_audit.validation_run
    ADD CONSTRAINT validation_run_profile_sha256_valid
    CHECK (profile_sha256 IS NULL OR profile_sha256 ~ '^[0-9a-f]{64}$');
ALTER TABLE datapulse_audit.validation_run
    DROP CONSTRAINT IF EXISTS validation_run_databricks_provenance_complete;
ALTER TABLE datapulse_audit.validation_run
    ADD CONSTRAINT validation_run_databricks_provenance_complete
    CHECK (
        (source_relation = '' AND source_version IS NULL)
        OR (
            source_relation <> ''
            AND source_version IS NOT NULL
            AND run_actor IS NOT NULL
            AND profile_name IS NOT NULL
            AND profile_sha256 IS NOT NULL
        )
    );
ALTER TABLE datapulse_audit.validation_run
    DROP CONSTRAINT IF EXISTS validation_run_comparison_version_pair;
ALTER TABLE datapulse_audit.validation_run
    ADD CONSTRAINT validation_run_comparison_version_pair
    CHECK (
        (comparison_relation IS NULL AND comparison_version IS NULL)
        OR (comparison_relation IS NOT NULL AND comparison_version IS NOT NULL)
    );

CREATE TABLE IF NOT EXISTS datapulse_audit.active_scanner_profile (
    profile_name   TEXT PRIMARY KEY CHECK (length(profile_name) > 0),
    content_sha256 TEXT NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    revision       TEXT NOT NULL CHECK (length(revision) > 0),
    activated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    activated_by   TEXT NOT NULL CHECK (length(activated_by) > 0)
);

CREATE TABLE IF NOT EXISTS datapulse_audit.scanner_profile_history (
    profile_name   TEXT NOT NULL CHECK (length(profile_name) > 0),
    content_sha256 TEXT NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    revision       TEXT NOT NULL CHECK (length(revision) > 0),
    activated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    activated_by   TEXT NOT NULL CHECK (length(activated_by) > 0),
    PRIMARY KEY (profile_name, revision)
);

CREATE OR REPLACE FUNCTION datapulse_audit.append_schema_baseline(
    p_dataset_name TEXT,
    p_environment TEXT,
    p_catalog TEXT,
    p_source_relation TEXT,
    p_version INTEGER,
    p_source_run_id UUID,
    p_created_by TEXT,
    p_origin TEXT,
    p_created_at TIMESTAMPTZ,
    p_payload JSONB
) RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, datapulse_audit
AS $$
DECLARE
    current_version INTEGER;
    run_relation TEXT;
    run_source_version BIGINT;
    run_profile_name TEXT;
    run_profile_sha256 TEXT;
    v_run_actor TEXT;
    active_profile_sha256 TEXT;
BEGIN
    PERFORM pg_advisory_xact_lock(
        hashtext(
            p_environment || '|' || p_catalog || '|' ||
            p_dataset_name || '|' || p_source_relation
        )
    );

    SELECT COALESCE(MAX(version), 0)
      INTO current_version
      FROM datapulse_audit.schema_baseline
     WHERE dataset_name = p_dataset_name
       AND environment = p_environment
       AND catalog = p_catalog
       AND source_relation = p_source_relation;

    SELECT source_relation, source_version, profile_name, profile_sha256, run_actor
      INTO run_relation, run_source_version, run_profile_name, run_profile_sha256, v_run_actor
      FROM datapulse_audit.validation_run
     WHERE run_id = p_source_run_id
       AND dataset_name = p_dataset_name
       AND environment = p_environment
       AND catalog = p_catalog;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Baseline source run does not exist for this dataset'
            USING ERRCODE = '23503';
    END IF;
    IF p_source_relation <> '' THEN
        SELECT content_sha256
          INTO active_profile_sha256
          FROM datapulse_audit.active_scanner_profile
         WHERE profile_name = run_profile_name;
        IF run_relation IS DISTINCT FROM p_source_relation
           OR run_source_version IS NULL
           OR run_profile_sha256 IS DISTINCT FROM active_profile_sha256
           OR v_run_actor IS DISTINCT FROM p_created_by THEN
            RAISE EXCEPTION 'Baseline source run does not match the active profile and pinned relation'
                USING ERRCODE = '42501';
        END IF;
    END IF;

    IF p_origin = 'AUTO_FIRST_RUN' THEN
        IF current_version <> 0 OR p_version <> 1 THEN
            RAISE EXCEPTION 'Initial baseline already exists or has invalid version'
                USING ERRCODE = '23505';
        END IF;
    ELSIF p_origin = 'EXPLICIT_UPDATE' THEN
        IF NOT EXISTS (
            SELECT 1 FROM pg_roles WHERE rolname = 'datapulse_baseline_steward'
        ) THEN
            RAISE EXCEPTION 'Baseline Steward role is not provisioned'
                USING ERRCODE = '42501';
        END IF;
        IF NOT pg_has_role(
            session_user, 'datapulse_baseline_steward', 'member'
        ) THEN
            RAISE EXCEPTION 'Baseline Steward role membership is required'
                USING ERRCODE = '42501';
        END IF;
        IF p_version <> current_version + 1 THEN
            RAISE EXCEPTION 'Baseline version conflict'
                USING ERRCODE = '23505';
        END IF;
    ELSE
        RAISE EXCEPTION 'Unsupported baseline origin'
            USING ERRCODE = '22023';
    END IF;

    INSERT INTO datapulse_audit.schema_baseline (
        dataset_name, environment, catalog, source_relation, version,
        source_run_id, created_by, origin, created_at, payload_json
    ) VALUES (
        p_dataset_name, p_environment, p_catalog, p_source_relation, p_version,
        p_source_run_id, p_created_by, p_origin, p_created_at, p_payload
    );
END;
$$;

CREATE OR REPLACE FUNCTION datapulse_audit.activate_scanner_profile(
    p_profile_name TEXT,
    p_content_sha256 TEXT,
    p_revision TEXT
) RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, datapulse_audit
AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_roles WHERE rolname = 'datapulse_profile_publisher'
    ) THEN
        RAISE EXCEPTION 'Scanner profile publisher role is not provisioned'
            USING ERRCODE = '42501';
    END IF;
    IF NOT pg_has_role(
        session_user, 'datapulse_profile_publisher', 'member'
    ) THEN
        RAISE EXCEPTION 'Scanner profile publisher role membership is required'
            USING ERRCODE = '42501';
    END IF;
    IF p_content_sha256 !~ '^[0-9a-f]{64}$' OR length(p_revision) = 0 THEN
        RAISE EXCEPTION 'Invalid scanner profile revision'
            USING ERRCODE = '22023';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM datapulse_audit.scanner_profile_history
        WHERE profile_name = p_profile_name
          AND revision = p_revision
          AND content_sha256 <> p_content_sha256
    ) THEN
        RAISE EXCEPTION 'Profile revision already exists with different content'
            USING ERRCODE = '23505';
    END IF;

    INSERT INTO datapulse_audit.scanner_profile_history (
        profile_name, content_sha256, revision, activated_by
    ) VALUES (
        p_profile_name, p_content_sha256, p_revision, session_user
    )
    ON CONFLICT (profile_name, revision) DO NOTHING;

    INSERT INTO datapulse_audit.active_scanner_profile (
        profile_name, content_sha256, revision, activated_by
    ) VALUES (
        p_profile_name, p_content_sha256, p_revision, session_user
    )
    ON CONFLICT (profile_name) DO UPDATE SET
        content_sha256 = EXCLUDED.content_sha256,
        revision = EXCLUDED.revision,
        activated_at = now(),
        activated_by = EXCLUDED.activated_by;
END;
$$;

REVOKE INSERT, UPDATE, DELETE, TRUNCATE
    ON datapulse_audit.schema_baseline FROM PUBLIC;
DO $$
DECLARE
    grantee_name TEXT;
    privilege_name TEXT;
BEGIN
    FOR grantee_name IN
        SELECT DISTINCT grantee
        FROM information_schema.role_table_grants
        WHERE table_schema = 'datapulse_audit'
          AND table_name = 'schema_baseline'
          AND privilege_type IN ('INSERT', 'UPDATE', 'DELETE', 'TRUNCATE')
          AND grantee NOT IN ('PUBLIC', current_user)
    LOOP
        FOR privilege_name IN
            SELECT privilege_type
            FROM information_schema.role_table_grants
            WHERE table_schema = 'datapulse_audit'
              AND table_name = 'schema_baseline'
              AND grantee = grantee_name
              AND privilege_type IN ('INSERT', 'UPDATE', 'DELETE', 'TRUNCATE')
        LOOP
            EXECUTE format(
                'REVOKE %s ON datapulse_audit.schema_baseline FROM %I',
                privilege_name,
                grantee_name
            );
        END LOOP;
    END LOOP;
END;
$$;
REVOKE INSERT, UPDATE, DELETE, TRUNCATE
    ON datapulse_audit.active_scanner_profile FROM PUBLIC;
REVOKE INSERT, UPDATE, DELETE, TRUNCATE
    ON datapulse_audit.scanner_profile_history FROM PUBLIC;
REVOKE ALL ON FUNCTION datapulse_audit.append_schema_baseline(
    TEXT, TEXT, TEXT, TEXT, INTEGER, UUID, TEXT, TEXT, TIMESTAMPTZ, JSONB
) FROM PUBLIC;
REVOKE ALL ON FUNCTION datapulse_audit.activate_scanner_profile(
    TEXT, TEXT, TEXT
) FROM PUBLIC;

DROP TRIGGER IF EXISTS scanner_profile_history_no_change
    ON datapulse_audit.scanner_profile_history;
CREATE TRIGGER scanner_profile_history_no_change
    BEFORE UPDATE OR DELETE ON datapulse_audit.scanner_profile_history
    FOR EACH ROW EXECUTE FUNCTION datapulse_audit.ledger_reject_mutation();
DROP TRIGGER IF EXISTS scanner_profile_history_no_truncate
    ON datapulse_audit.scanner_profile_history;
CREATE TRIGGER scanner_profile_history_no_truncate
    BEFORE TRUNCATE ON datapulse_audit.scanner_profile_history
    FOR EACH STATEMENT EXECUTE FUNCTION datapulse_audit.ledger_reject_mutation();

INSERT INTO datapulse_audit.schema_migration (version, description)
VALUES (2, 'relation lineage, authenticated identities, and profile registry')
ON CONFLICT (version) DO NOTHING;

COMMIT;
