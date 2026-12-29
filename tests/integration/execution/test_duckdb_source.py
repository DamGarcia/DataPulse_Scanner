"""Integration tests for `datapulse.execution.sources.duckdb_source` with real DuckDB."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from unittest.mock import patch

import duckdb
import pytest

from datapulse.context.sources import duckdb_source as ds_mod
from datapulse.context.sources.duckdb_source import (
    DatabaseAuditRecord,
    DatabasePathPolicy,
    DatabaseProvenancePolicy,
    DuckDBDatasetSource,
    SqlAuthorTrustLevel,
    SqlExecutionPolicy,
    _attach_duckdb_database,
    _build_database_alias,
    execute_with_timeout,
)
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.spec.specifications import DEFAULT_MAX_SAMPLE_SIZE, DuckDBDatasetSpec

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


def _create_duckdb_file(
    db_path: Path,
    sql: str = (
        "CREATE TABLE items (id INT, name VARCHAR); "
        "INSERT INTO items VALUES (1, 'alpha'), (2, 'beta');"
    ),
) -> str:
    con = duckdb.connect(str(db_path))
    try:
        con.execute(sql)
    finally:
        con.close()
    return hashlib.sha256(db_path.read_bytes()).hexdigest()


def _make_approved_db(
    tmp_path: Path,
    *,
    filename: str = "warehouse.duckdb",
    producer: str = "etl_pipeline",
) -> tuple[Path, Path, str, DatabasePathPolicy, DatabaseProvenancePolicy]:
    approved_dir = tmp_path / "approved"
    approved_dir.mkdir(parents=True, exist_ok=True)
    db_file = approved_dir / filename
    sha256 = _create_duckdb_file(db_file)
    os.chmod(db_file, 0o400)

    path_policy = DatabasePathPolicy(approved_directories=(approved_dir,))
    provenance_policy = DatabaseProvenancePolicy(
        allow_external_databases=True,
        approved_producers=frozenset({producer}),
        require_approved_producer=True,
        require_sha256_verification=True,
    )
    return approved_dir, db_file, sha256, path_policy, provenance_policy


# ---------------------------------------------------------------------------
# Timeout execution and interruption (real DuckDB)
# ---------------------------------------------------------------------------


class TestExecuteWithTimeout:
    def test_execute_with_timeout_completes_fast_query(self) -> None:
        con = duckdb.connect(":memory:")
        try:

            def fast_query(c: duckdb.DuckDBPyConnection) -> object:
                return c.execute("SELECT 1").fetchone()

            result = execute_with_timeout(con, fast_query, max_execution_seconds=1.0)
            assert result == (1,)
        finally:
            con.close()

    def test_execute_with_timeout_interrupts_slow_duckdb_query(self) -> None:
        con = duckdb.connect(":memory:")
        try:

            def slow_query(c: duckdb.DuckDBPyConnection) -> object:
                return c.execute(
                    "SELECT count(*) FROM range(500000) a, range(50000) b"
                ).fetchone()

            with pytest.raises(duckdb.InterruptException):
                execute_with_timeout(con, slow_query, max_execution_seconds=0.005)
        finally:
            con.close()


# ---------------------------------------------------------------------------
# Database attachment, alias collisions, and TOCTOU protection (real DuckDB)
# ---------------------------------------------------------------------------


class TestAttachDuckDBDatabase:
    def test_attach_duckdb_database_idempotent_and_alias_collision(
        self, tmp_path: Path
    ) -> None:
        _, db_file, _, _, _ = _make_approved_db(tmp_path)
        resolved_db = db_file.resolve()
        con = duckdb.connect(":memory:")
        try:
            alias1 = _attach_duckdb_database(
                con,
                dataset_name="items_ds",
                resolved_db_path=resolved_db,
                pinned_fd=os.open(resolved_db, os.O_RDONLY),
                read_only=True,
            )
            alias2 = _attach_duckdb_database(
                con,
                dataset_name="items_ds",
                resolved_db_path=resolved_db,
                pinned_fd=os.open(resolved_db, os.O_RDONLY),
                read_only=True,
            )
            assert alias1 == alias2

            with pytest.raises(
                RuntimeError, match="incompatible with requested read_only"
            ):
                _attach_duckdb_database(
                    con,
                    dataset_name="items_ds",
                    resolved_db_path=resolved_db,
                    pinned_fd=os.open(resolved_db, os.O_RDONLY),
                    read_only=False,
                )
        finally:
            con.close()

    def test_attach_duckdb_database_idempotent_and_toctou_detaches_real_catalog(
        self,
        tmp_path: Path,
    ) -> None:
        _, db_file, _, _, _ = _make_approved_db(tmp_path)
        resolved_db = db_file.resolve()
        target_str = os.fspath(resolved_db)
        con = duckdb.connect(":memory:")
        fd = os.open(resolved_db, os.O_RDONLY)
        real_stat = os.stat
        calls = 0

        def race_stat(
            path: str | os.PathLike[str], *args: object, **kwargs: object
        ) -> os.stat_result:
            nonlocal calls
            st = real_stat(path, *args, **kwargs)
            if os.fspath(path) == target_str:
                calls += 1
                if calls >= 1:
                    return os.stat_result(
                        (
                            st.st_mode,
                            st.st_ino + 1,
                            st.st_dev,
                            st.st_nlink,
                            st.st_uid,
                            st.st_gid,
                            st.st_size,
                            st.st_atime_ns,
                            st.st_mtime_ns,
                            st.st_ctime_ns,
                        )
                    )
            return st

        try:
            alias1 = _attach_duckdb_database(
                con,
                dataset_name="items_ds",
                resolved_db_path=resolved_db,
                pinned_fd=fd,
                read_only=True,
            )
            alias2 = _attach_duckdb_database(
                con,
                dataset_name="items_ds",
                resolved_db_path=resolved_db,
                pinned_fd=fd,
                read_only=True,
            )
            assert alias1 == alias2

            with pytest.raises(
                RuntimeError, match="incompatible with requested read_only"
            ):
                _attach_duckdb_database(
                    con,
                    dataset_name="items_ds",
                    resolved_db_path=resolved_db,
                    pinned_fd=fd,
                    read_only=False,
                )

            with patch("os.stat", side_effect=race_stat):
                with pytest.raises(RuntimeError, match="TOCTOU race detected"):
                    _attach_duckdb_database(
                        con,
                        dataset_name="race_ds",
                        resolved_db_path=resolved_db,
                        pinned_fd=fd,
                        read_only=True,
                    )

            race_alias = _build_database_alias("race_ds", resolved_db)
            remaining = con.execute(
                "SELECT database_name FROM duckdb_databases() WHERE database_name = ?",
                [race_alias],
            ).fetchall()
            assert remaining == []
        finally:
            os.close(fd)
            con.close()


# ---------------------------------------------------------------------------
# View registration for external and in-memory databases
# ---------------------------------------------------------------------------


class TestRegisterViewForInMemoryAndExternalDatabase:
    def test_register_view_for_in_memory_and_external_database(
        self, tmp_path: Path
    ) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "CREATE TABLE local_tbl (id INT, val VARCHAR); "
                "INSERT INTO local_tbl VALUES (1, 'a');"
            )
            local_src = DuckDBDatasetSource.from_spec(
                DuckDBDatasetSpec(name="local_ds", table_name="local_tbl")
            )
            local_src.register_view(con, "v_local")
            assert con.execute("SELECT count(*) FROM v_local").fetchone() == (1,)

            _, db_file, sha256, path_pol, prov_pol = _make_approved_db(
                tmp_path, producer="etl"
            )
            ext_src = DuckDBDatasetSource.from_spec(
                DuckDBDatasetSpec(name="ext_ds", database=db_file, table_name="items"),
                path_policy=path_pol,
                provenance_policy=prov_pol,
                source_producer="etl",
                expected_sha256=sha256,
            )
            ext_src.register_view(con, "v_ext")
            rows = con.execute("SELECT id, name FROM v_ext ORDER BY id").fetchall()
            assert rows == [(1, "alpha"), (2, "beta")]
        finally:
            con.close()


# ---------------------------------------------------------------------------
# Column projection and identifier quoting
# ---------------------------------------------------------------------------


class TestColumnProjectionAndEmptyColumnsRejection:
    def test_column_projection_and_empty_columns_rejection(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                'CREATE TABLE metrics (id INT, "Customer Name" VARCHAR, secret INT);'
            )
            con.execute("INSERT INTO metrics VALUES (1, 'Alice', 999);")

            src = DuckDBDatasetSource.from_spec(
                DuckDBDatasetSpec(
                    name="metrics_ds",
                    table_name="metrics",
                    columns=("id", "Customer Name"),
                )
            )
            src.register_view(con, "v_projected")
            cols = [d[0] for d in con.execute("SELECT * FROM v_projected").description]
            assert cols == ["id", "Customer Name"]

            empty_cols_spec = DuckDBDatasetSpec.model_construct(
                name="bad_cols",
                table_name="metrics",
                columns=(),
            )
            with pytest.raises(ValueError, match="empty `columns` list"):
                DuckDBDatasetSource.from_spec(empty_cols_spec).register_view(
                    con, "v_bad"
                )
        finally:
            con.close()


# ---------------------------------------------------------------------------
# Table registration and qualified relation construction
# ---------------------------------------------------------------------------


class TestTableRegistrationWithCustomSchemaAndMissingSchema:
    def test_table_registration_custom_schema_and_missing_schema(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "CREATE SCHEMA analytics; CREATE TABLE analytics.events (x INT); "
                "INSERT INTO analytics.events VALUES (10);"
            )
            src = DuckDBDatasetSource.from_spec(
                DuckDBDatasetSpec(name="ev_ds", schema="analytics", table_name="events")
            )
            src.register_view(con, "v_events")
            assert con.execute("SELECT x FROM v_events").fetchone() == (10,)

            missing_schema_spec = DuckDBDatasetSpec.model_construct(
                name="no_schema",
                schema_name="",
                table_name="events",
            )
            with pytest.raises(ValueError, match="non-empty `schema_name`"):
                DuckDBDatasetSource.from_spec(missing_schema_spec).register_view(
                    con, "v_no_schema"
                )
        finally:
            con.close()


# ---------------------------------------------------------------------------
# Custom SQL registration and authorization
# ---------------------------------------------------------------------------


class TestCustomSQLRegistrationAndAuthorization:
    def test_custom_sql_registration_authorized_sandboxed_and_denied(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            spec = DuckDBDatasetSpec(name="sql_ds", sql_query="SELECT 7 AS answer")

            denied = DuckDBDatasetSource.from_spec(spec)
            with pytest.raises(PermissionError):
                denied.register_view(con, "v_denied")

            allowed = DuckDBDatasetSource.from_spec(
                spec,
                sql_policy=SqlExecutionPolicy(
                    allow_custom_sql=True,
                    disable_external_access=True,
                    lock_configuration=True,
                ),
                author_trust_level=SqlAuthorTrustLevel.DEVELOPER_AUTHORED,
            )
            allowed.register_view(con, "v_allowed")
            assert con.execute("SELECT answer FROM v_allowed").fetchone() == (7,)

            with pytest.raises(duckdb.InvalidInputException):
                con.execute("SET enable_external_access = true")
        finally:
            con.close()


# ---------------------------------------------------------------------------
# Sample-size validation and LIMIT clause generation
# ---------------------------------------------------------------------------


class TestSampleSizeValidationAndLimitClause:
    def test_sample_size_limit_and_boundary_validation(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "CREATE TABLE nums (n INT); INSERT INTO nums SELECT * FROM range(10);"
            )
            src = DuckDBDatasetSource.from_spec(
                DuckDBDatasetSpec(name="nums_ds", table_name="nums", sample_size=3)
            )
            src.register_view(con, "v_sampled")
            assert con.execute("SELECT count(*) FROM v_sampled").fetchone() == (3,)

            over_limit_spec = DuckDBDatasetSpec.model_construct(
                name="nums_over",
                table_name="nums",
                sample_size=DEFAULT_MAX_SAMPLE_SIZE + 1,
            )
            with pytest.raises(
                ValueError, match="exceeds the maximum permitted operational limit"
            ):
                DuckDBDatasetSource.from_spec(over_limit_spec).register_view(
                    con, "v_over"
                )
        finally:
            con.close()


# ---------------------------------------------------------------------------
# Resource cleanup and file descriptor lifecycle
# ---------------------------------------------------------------------------


class TestPinnedFileDescriptorLifecycle:
    def test_pinned_fd_closed_on_success_and_provenance_failure(
        self, tmp_path: Path
    ) -> None:
        _, db_file, _, path_pol, prov_pol = _make_approved_db(tmp_path, producer="etl")
        expected_sha256 = hashlib.sha256(db_file.read_bytes()).hexdigest()
        con = duckdb.connect(":memory:")
        opened_fds: list[int] = []
        real_open = os.open

        def tracking_open(*args: object, **kwargs: object) -> int:
            fd = real_open(*args, **kwargs)  # type: ignore[arg-type]
            opened_fds.append(fd)
            return fd

        try:
            with patch("os.open", side_effect=tracking_open):
                bad_src = DuckDBDatasetSource.from_spec(
                    DuckDBDatasetSpec(
                        name="bad_hash", database=db_file, table_name="items"
                    ),
                    path_policy=path_pol,
                    provenance_policy=prov_pol,
                    source_producer="etl",
                    expected_sha256="f" * 64,
                )
                with pytest.raises(PermissionError, match="Integrity mismatch"):
                    bad_src.register_view(con, "v_fail")

                good_src = DuckDBDatasetSource.from_spec(
                    DuckDBDatasetSpec(
                        name="good_hash", database=db_file, table_name="items"
                    ),
                    path_policy=path_pol,
                    provenance_policy=prov_pol,
                    source_producer="etl",
                    expected_sha256=expected_sha256,
                )
                good_src.register_view(con, "v_ok")

            assert len(opened_fds) == 2
            for fd in opened_fds:
                with pytest.raises(OSError):
                    os.fstat(fd)
        finally:
            con.close()


# ---------------------------------------------------------------------------
# SQL injection and malicious input resistance
# ---------------------------------------------------------------------------


class TestSQLInjectionAndMaliciousInputResistance:
    def test_sql_injection_blocked_in_identifiers_and_spec_fields(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "CREATE TABLE safe_tbl (id INT); INSERT INTO safe_tbl VALUES (1);"
            )
            src = DuckDBDatasetSource.from_spec(
                DuckDBDatasetSpec(name="safe_ds", table_name="safe_tbl")
            )

            with pytest.raises(CheckConfigurationError):
                src.register_view(con, 'v"; DROP TABLE safe_tbl; --')

            bad_col_spec = DuckDBDatasetSpec.model_construct(
                name="bad_col_ds",
                table_name="safe_tbl",
                columns=('id" FROM safe_tbl; DROP TABLE safe_tbl; --',),
            )
            with pytest.raises(duckdb.BinderException):
                DuckDBDatasetSource.from_spec(bad_col_spec).register_view(con, "v_inj")

            assert con.execute("SELECT count(*) FROM safe_tbl").fetchone() == (1,)
        finally:
            con.close()


# ---------------------------------------------------------------------------
# Logging and security audit behavior
# ---------------------------------------------------------------------------


class TestLoggingAndSecurityAuditBehavior:
    def test_register_view_emits_audit_log_and_record(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, db_file, sha256, path_pol, prov_pol = _make_approved_db(
            tmp_path, producer="audit_producer"
        )
        captured: list[DatabaseAuditRecord] = []
        con = duckdb.connect(":memory:")

        caplog.set_level(logging.INFO, logger=ds_mod.logger.name)
        try:
            src = DuckDBDatasetSource.from_spec(
                DuckDBDatasetSpec(
                    name="audited_dataset", database=db_file, table_name="items"
                ),
                path_policy=path_pol,
                provenance_policy=prov_pol,
                source_producer="audit_producer",
                expected_sha256=sha256,
                audit_sink=captured.append,
            )
            src.register_view(con, "v_audited")

            assert len(captured) == 1
            assert captured[0].dataset_name == "audited_dataset"
            assert captured[0].sha256 == sha256
            assert any(
                "Verified external DuckDB source" in record.getMessage()
                and "audited_dataset" in record.getMessage()
                and sha256 in record.getMessage()
                for record in caplog.records
            )
        finally:
            con.close()
