"""Unit tests for `datapulse.context.sources.duckdb_source`."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from unittest.mock import MagicMock, patch

import duckdb
import pytest

from datapulse.context.sources.duckdb_source import (
    DatabaseAuditRecord,
    DatabasePathPolicy,
    DatabaseProvenancePolicy,
    DuckDBDatasetSource,
    SqlAuthorTrustLevel,
    SqlExecutionPolicy,
    _attach_duckdb_database,
    _build_database_alias,
    _compute_fd_sha256,
    _enforce_sql_policy,
    _resolve_approved_database_path,
    _verify_database_provenance,
    execute_with_timeout,
    validate_max_execution_seconds,
)
from datapulse.spec.specifications import CsvDatasetSpec, DuckDBDatasetSpec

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
# Enum definitions and defaults
# ---------------------------------------------------------------------------


class TestSqlAuthorTrustLevelEnum:
    def test_sql_author_trust_level_enum_values_and_defaults(self) -> None:
        assert SqlAuthorTrustLevel.UNTRUSTED_USER.value == "untrusted_user"
        assert SqlAuthorTrustLevel.ADMIN_CONTROLLED.value == "admin_controlled"
        assert SqlAuthorTrustLevel.DEVELOPER_AUTHORED.value == "developer_authored"
        assert (
            DuckDBDatasetSource.author_trust_level is SqlAuthorTrustLevel.UNTRUSTED_USER
        )


# ---------------------------------------------------------------------------
# Execution timeout validation
# ---------------------------------------------------------------------------


class TestValidateMaxExecutionSeconds:
    @pytest.mark.parametrize("raw_val,expected", [(1, 1.0), (2.5, 2.5), (0.001, 0.001)])
    def test_validate_max_execution_seconds_accepts_positive_finite(
        self, raw_val: int | float, expected: float
    ) -> None:
        assert validate_max_execution_seconds(raw_val) == expected

    @pytest.mark.parametrize(
        "bad_val",
        [
            0,
            0.0,
            -1,
            -0.5,
            float("inf"),
            float("-inf"),
            float("nan"),
            True,
            False,
            "10",
            None,
        ],
    )
    def test_validate_max_execution_seconds_rejects_invalid(
        self, bad_val: object
    ) -> None:
        with pytest.raises(ValueError, match="max_execution_seconds"):
            validate_max_execution_seconds(bad_val)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Watchdog timer lifecycle (unit)
# ---------------------------------------------------------------------------


class TestExecuteWithTimeout:
    def test_execute_with_timeout_configures_and_cancels_timer(self) -> None:
        con = MagicMock()
        with patch("threading.Timer") as timer_cls:
            mock_timer = MagicMock()
            timer_cls.return_value = mock_timer

            result = execute_with_timeout(
                con, lambda _: "ok", max_execution_seconds=5.0
            )

            assert result == "ok"
            timer_cls.assert_called_once_with(5.0, con.interrupt)
            assert mock_timer.daemon is True
            mock_timer.start.assert_called_once()
            mock_timer.cancel.assert_called_once()
            mock_timer.join.assert_called_once_with(timeout=0.05)


# ---------------------------------------------------------------------------
# Policy dataclass defaults and validation
# ---------------------------------------------------------------------------


class TestPolicyDataclasses:
    def test_policy_dataclasses_defaults_and_immutability(self) -> None:
        sql_pol = SqlExecutionPolicy()
        assert sql_pol.allow_custom_sql is False
        assert sql_pol.allowed_trust_levels == frozenset(
            {
                SqlAuthorTrustLevel.DEVELOPER_AUTHORED,
                SqlAuthorTrustLevel.ADMIN_CONTROLLED,
            }
        )
        assert sql_pol.disable_external_access is True
        assert sql_pol.lock_configuration is True
        assert sql_pol.memory_limit == "512MB"
        assert sql_pol.max_threads == 2
        assert sql_pol.max_execution_seconds == 10.0
        assert isinstance(sql_pol.max_execution_seconds, float)

        with pytest.raises(AttributeError):
            sql_pol.allow_custom_sql = True  # type: ignore[misc]

        path_pol = DatabasePathPolicy()
        assert path_pol.approved_directories == ()
        assert path_pol.allow_symlinks is False
        assert path_pol.allowed_extensions == frozenset({".duckdb", ".db"})

        prov_pol = DatabaseProvenancePolicy()
        assert prov_pol.allow_external_databases is False
        assert prov_pol.approved_producers == frozenset()
        assert prov_pol.require_approved_producer is True
        assert prov_pol.require_sha256_verification is True
        assert prov_pol.reject_world_writable is True
        assert prov_pol.reject_group_writable is True
        assert prov_pol.allowed_owner_uids is None
        assert prov_pol.allow_read_write_attach is False

    def test_sql_execution_policy_rejects_invalid_timeout(self) -> None:
        with pytest.raises(ValueError, match="max_execution_seconds"):
            SqlExecutionPolicy(max_execution_seconds=0)


# ---------------------------------------------------------------------------
# Custom SQL authorization and sandbox enforcement
# ---------------------------------------------------------------------------


class TestEnforceSqlPolicy:
    def test_enforce_sql_policy_rejects_disabled_or_untrusted_author(self) -> None:
        con = MagicMock()
        with pytest.raises(PermissionError, match="disabled"):
            _enforce_sql_policy(
                con,
                policy=SqlExecutionPolicy(allow_custom_sql=False),
                author_trust_level=SqlAuthorTrustLevel.DEVELOPER_AUTHORED,
                dataset_name="orders",
            )

        with pytest.raises(PermissionError, match="not authorized"):
            _enforce_sql_policy(
                con,
                policy=SqlExecutionPolicy(allow_custom_sql=True),
                author_trust_level=SqlAuthorTrustLevel.UNTRUSTED_USER,
                dataset_name="orders",
            )

    def test_enforce_sql_policy_validates_limits_and_executes_pragmas(self) -> None:
        con = MagicMock()
        _enforce_sql_policy(
            con,
            policy=SqlExecutionPolicy(
                allow_custom_sql=True,
                memory_limit="256MB",
                max_threads=1,
                disable_external_access=True,
                lock_configuration=True,
            ),
            author_trust_level=SqlAuthorTrustLevel.DEVELOPER_AUTHORED,
            dataset_name="orders",
        )

        executed = [call.args[0] for call in con.execute.call_args_list]
        assert "SET memory_limit = '256MB'" in executed
        assert "SET threads = 1" in executed
        assert "SET allow_unsigned_extensions = false" in executed
        assert "SET enable_external_access = false" in executed
        assert "SET lock_configuration = true" in executed

        with pytest.raises(ValueError, match="memory_limit"):
            _enforce_sql_policy(
                con,
                policy=SqlExecutionPolicy(allow_custom_sql=True, memory_limit="512MiB"),
                author_trust_level=SqlAuthorTrustLevel.DEVELOPER_AUTHORED,
                dataset_name="orders",
            )

        with pytest.raises(ValueError, match="max_threads"):
            _enforce_sql_policy(
                con,
                policy=SqlExecutionPolicy(allow_custom_sql=True, max_threads=0),
                author_trust_level=SqlAuthorTrustLevel.DEVELOPER_AUTHORED,
                dataset_name="orders",
            )


# ---------------------------------------------------------------------------
# File descriptor SHA-256 hashing
# ---------------------------------------------------------------------------


class TestComputeFdSha256:
    def test_compute_fd_sha256_pread_and_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payload = b"x" * (2 * 1024 * 1024 + 123)
        expected = hashlib.sha256(payload).hexdigest()
        target = tmp_path / "blob.bin"
        target.write_bytes(payload)

        fd = os.open(target, os.O_RDONLY)
        try:
            assert _compute_fd_sha256(fd) == expected

            os.lseek(fd, 50, os.SEEK_SET)
            monkeypatch.delattr(os, "pread", raising=False)
            assert _compute_fd_sha256(fd) == expected
            assert os.lseek(fd, 0, os.SEEK_CUR) == 0
        finally:
            os.close(fd)


# ---------------------------------------------------------------------------
# Database path validation and containment
# ---------------------------------------------------------------------------


class TestResolveApprovedDatabasePath:
    def test_resolve_approved_database_path_success_and_denials(
        self,
        tmp_path: Path,
    ) -> None:
        approved_dir, db_file, _, path_policy, _ = _make_approved_db(tmp_path)

        resolved, fd = _resolve_approved_database_path(
            db_file, path_policy=path_policy, read_only=True
        )
        try:
            assert resolved == db_file.resolve(strict=True)
            assert fd >= 0
        finally:
            os.close(fd)

        with pytest.raises(PermissionError, match="no approved database directories"):
            _resolve_approved_database_path(
                db_file, path_policy=DatabasePathPolicy(approved_directories=())
            )

        with pytest.raises(ValueError, match="Invalid database path"):
            _resolve_approved_database_path("   ", path_policy=path_policy)
        with pytest.raises(ValueError, match="Invalid database path"):
            _resolve_approved_database_path(
                f"{db_file}\x00.duckdb", path_policy=path_policy
            )

        outside_db = tmp_path / "outside.duckdb"
        _create_duckdb_file(outside_db)
        with pytest.raises(
            PermissionError, match="outside all approved data directories"
        ):
            _resolve_approved_database_path(outside_db, path_policy=path_policy)

        bad_ext = approved_dir / "data.sqlite"
        _create_duckdb_file(bad_ext)
        with pytest.raises(PermissionError, match="disallowed extension"):
            _resolve_approved_database_path(bad_ext, path_policy=path_policy)

    def test_resolve_approved_database_path_rejects_symlink_when_disallowed(
        self,
        tmp_path: Path,
    ) -> None:
        approved_dir = tmp_path / "approved"
        approved_dir.mkdir()
        target = approved_dir / "db.duckdb"
        target.write_bytes(b"duckdb-data")
        link = approved_dir / "link.duckdb"

        try:
            link.symlink_to(target)
        except OSError as exc:
            pytest.skip(f"Symlink creation not permitted in environment: {exc}")

        policy = DatabasePathPolicy(
            approved_directories=(approved_dir,),
            allow_symlinks=False,
        )
        with pytest.raises(PermissionError, match="Symbolic links are prohibited"):
            _resolve_approved_database_path(link, path_policy=policy)

    def test_resolve_approved_database_path_detects_inode_race_and_closes_fd(
        self,
        tmp_path: Path,
    ) -> None:
        _, db_file, _, path_policy, _ = _make_approved_db(tmp_path)
        mismatched_stat = os.stat_result((0, 0, 999999, 1, 0, 0, 0, 0, 0, 0))

        with (
            patch("os.stat", return_value=mismatched_stat),
            patch("os.close") as close_mock,
        ):
            with pytest.raises(RuntimeError, match="Filesystem race condition"):
                _resolve_approved_database_path(db_file, path_policy=path_policy)
            close_mock.assert_called_once()

    def test_resolve_approved_database_path_rejects_symlink_when_disallowed_mocked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        approved_dir = tmp_path / "approved"
        approved_dir.mkdir()
        db_file = approved_dir / "db.duckdb"
        db_file.write_bytes(b"duckdb-data")

        real_is_symlink = Path.is_symlink
        target_resolved = db_file.resolve()

        def fake_is_symlink(path_obj: Path) -> bool:
            if path_obj == db_file or path_obj.resolve() == target_resolved:
                return True
            return real_is_symlink(path_obj)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

        policy = DatabasePathPolicy(
            approved_directories=(approved_dir,),
            allow_symlinks=False,
        )
        with pytest.raises(PermissionError, match="Symbolic links are prohibited"):
            _resolve_approved_database_path(db_file, path_policy=policy)


# ---------------------------------------------------------------------------
# Database provenance, ownership, permissions, and integrity verification
# ---------------------------------------------------------------------------


class TestVerifyDatabaseProvenance:
    def test_verify_database_provenance_success_and_failures(
        self,
        tmp_path: Path,
    ) -> None:
        _, db_file, sha256, _, prov_policy = _make_approved_db(
            tmp_path, producer="curated_etl"
        )
        fd = os.open(db_file, os.O_RDONLY)
        try:
            rec = _verify_database_provenance(
                dataset_name="events",
                resolved_db_path=db_file,
                pinned_fd=fd,
                read_only=True,
                provenance_policy=prov_policy,
                source_producer="curated_etl",
                expected_sha256=sha256.upper(),
            )
            assert isinstance(rec, DatabaseAuditRecord)
            assert rec.sha256 == sha256
            assert rec.producer == "curated_etl"
            assert rec.read_only is True

            with pytest.raises(PermissionError, match="disabled"):
                _verify_database_provenance(
                    dataset_name="events",
                    resolved_db_path=db_file,
                    pinned_fd=fd,
                    read_only=True,
                    provenance_policy=DatabaseProvenancePolicy(
                        allow_external_databases=False
                    ),
                    source_producer="curated_etl",
                    expected_sha256=sha256,
                )

            with pytest.raises(PermissionError, match="read-write attachment"):
                _verify_database_provenance(
                    dataset_name="events",
                    resolved_db_path=db_file,
                    pinned_fd=fd,
                    read_only=False,
                    provenance_policy=prov_policy,
                    source_producer="curated_etl",
                    expected_sha256=sha256,
                )

            with pytest.raises(PermissionError, match="approved producers allowlist"):
                _verify_database_provenance(
                    dataset_name="events",
                    resolved_db_path=db_file,
                    pinned_fd=fd,
                    read_only=True,
                    provenance_policy=prov_policy,
                    source_producer="rogue_producer",
                    expected_sha256=sha256,
                )

            with pytest.raises(PermissionError, match="Integrity mismatch"):
                _verify_database_provenance(
                    dataset_name="events",
                    resolved_db_path=db_file,
                    pinned_fd=fd,
                    read_only=True,
                    provenance_policy=prov_policy,
                    source_producer="curated_etl",
                    expected_sha256="0" * 64,
                )

            with pytest.raises(ValueError, match="Invalid SHA-256"):
                _verify_database_provenance(
                    dataset_name="events",
                    resolved_db_path=db_file,
                    pinned_fd=fd,
                    read_only=True,
                    provenance_policy=prov_policy,
                    source_producer="curated_etl",
                    expected_sha256="not-a-sha256",
                )
        finally:
            os.close(fd)

    @pytest.mark.parametrize(
        "extra_mode,expected_msg",
        [
            (stat.S_IWOTH, "world-writable"),
            (stat.S_IWGRP, "group-writable"),
        ],
    )
    def test_verify_database_provenance_rejects_group_and_world_writable(
        self, tmp_path: Path, extra_mode: int, expected_msg: str
    ) -> None:
        approved_dir = tmp_path / "approved"
        approved_dir.mkdir()
        db_file = approved_dir / "db.duckdb"
        payload = b"test-payload"
        db_file.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()

        prov_policy = DatabaseProvenancePolicy(
            allow_external_databases=True,
            approved_producers=frozenset({"curated_etl"}),
            require_approved_producer=True,
            require_sha256_verification=True,
        )

        fd = os.open(db_file, os.O_RDONLY)
        try:
            real_stat = os.fstat(fd)
            faked_stat = os.stat_result(
                (
                    stat.S_IFREG | 0o600 | extra_mode,
                    real_stat.st_ino,
                    real_stat.st_dev,
                    real_stat.st_nlink,
                    real_stat.st_uid,
                    real_stat.st_gid,
                    real_stat.st_size,
                    real_stat.st_atime_ns,
                    real_stat.st_mtime_ns,
                    real_stat.st_ctime_ns,
                )
            )
            with patch("os.fstat", return_value=faked_stat):
                with pytest.raises(PermissionError, match=expected_msg):
                    _verify_database_provenance(
                        dataset_name="events",
                        resolved_db_path=db_file,
                        pinned_fd=fd,
                        read_only=True,
                        provenance_policy=prov_policy,
                        source_producer="curated_etl",
                        expected_sha256=digest,
                    )
        finally:
            os.close(fd)


# ---------------------------------------------------------------------------
# Database audit record generation and audit sink invocation
# ---------------------------------------------------------------------------


class TestAuditRecordFieldsAndSinkInvocation:
    def test_audit_record_fields_and_sink_invocation(self, tmp_path: Path) -> None:
        approved_dir = tmp_path / "approved"
        approved_dir.mkdir()
        db_file = (approved_dir / "sales.duckdb").resolve()
        payload = b"audit-payload"
        db_file.write_bytes(payload)
        os.chmod(db_file, 0o600)

        expected_sha256 = hashlib.sha256(payload).hexdigest()
        prov_policy = DatabaseProvenancePolicy(
            allow_external_databases=True,
            approved_producers=frozenset({"warehouse_job"}),
            require_approved_producer=True,
            require_sha256_verification=True,
        )
        records: list[DatabaseAuditRecord] = []

        fd = os.open(db_file, os.O_RDONLY)
        try:
            real_stat = os.fstat(fd)
            clean_stat = os.stat_result(
                (
                    stat.S_IFREG | 0o600,
                    real_stat.st_ino,
                    real_stat.st_dev,
                    real_stat.st_nlink,
                    real_stat.st_uid,
                    real_stat.st_gid,
                    len(payload),
                    real_stat.st_atime_ns,
                    real_stat.st_mtime_ns,
                    real_stat.st_ctime_ns,
                )
            )
            with patch("os.fstat", return_value=clean_stat):
                record = _verify_database_provenance(
                    dataset_name="sales_daily",
                    resolved_db_path=db_file,
                    pinned_fd=fd,
                    read_only=True,
                    provenance_policy=prov_policy,
                    source_producer="warehouse_job",
                    expected_sha256=expected_sha256,
                    audit_sink=records.append,
                )

            assert records == [record]
            assert record.dataset_name == "sales_daily"
            assert record.producer == "warehouse_job"
            assert record.sha256 == expected_sha256
            assert record.size_bytes == len(payload)
            assert record.read_only is True
            assert record.attached_at_utc
        finally:
            os.close(fd)


# ---------------------------------------------------------------------------
# Deterministic database alias generation
# ---------------------------------------------------------------------------


class TestBuildDatabaseAlias:
    def test_build_database_alias_is_deterministic_and_scoped(
        self, tmp_path: Path
    ) -> None:
        p1 = tmp_path / "a.duckdb"
        p2 = tmp_path / "b.duckdb"
        alias_a1 = _build_database_alias("orders", p1)
        alias_a2 = _build_database_alias("orders", p1)
        alias_b = _build_database_alias("orders", p2)

        assert alias_a1 == alias_a2
        assert alias_a1.startswith("src_orders_")
        assert alias_a1 != alias_b


# ---------------------------------------------------------------------------
# Database attachment, alias collisions, and TOCTOU protection (unit)
# ---------------------------------------------------------------------------


class TestAttachDuckDBDatabase:
    def test_attach_duckdb_database_alias_collision_unit(self, tmp_path: Path) -> None:
        db_file = (tmp_path / "primary.duckdb").resolve()
        other_file = (tmp_path / "other.duckdb").resolve()
        db_file.write_bytes(b"primary")
        other_file.write_bytes(b"other")

        dataset_name = "orders"
        alias = _build_database_alias(dataset_name, db_file)

        con = MagicMock()
        con.execute.return_value.fetchall.return_value = [
            (alias, str(other_file), True)
        ]

        fd = os.open(db_file, os.O_RDONLY)
        try:
            with pytest.raises(RuntimeError, match="alias collision"):
                _attach_duckdb_database(
                    con,
                    dataset_name=dataset_name,
                    resolved_db_path=db_file,
                    pinned_fd=fd,
                    read_only=True,
                )
        finally:
            os.close(fd)

    def test_attach_duckdb_database_toctou_swapped_file_detaches_catalog(
        self, tmp_path: Path
    ) -> None:
        approved_dir = tmp_path / "approved"
        approved_dir.mkdir()
        db_file = (approved_dir / "orders.duckdb").resolve()

        seed_con = duckdb.connect(str(db_file))
        try:
            seed_con.execute(
                "CREATE TABLE orders (id INT); INSERT INTO orders VALUES (1);"
            )
        finally:
            seed_con.close()
        os.chmod(db_file, 0o400)

        con = duckdb.connect(":memory:")
        fd = os.open(db_file, os.O_RDONLY)
        real_fstat = os.fstat

        def fstat_with_mismatched_inode(target_fd: int) -> os.stat_result:
            st = real_fstat(target_fd)
            if target_fd == fd:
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
            with patch("os.fstat", side_effect=fstat_with_mismatched_inode):
                with pytest.raises(RuntimeError, match="TOCTOU race detected"):
                    _attach_duckdb_database(
                        con,
                        dataset_name="orders",
                        resolved_db_path=db_file,
                        pinned_fd=fd,
                        read_only=True,
                    )

            alias = _build_database_alias("orders", db_file)
            attached = con.execute(
                "SELECT database_name FROM duckdb_databases() WHERE database_name = ?",
                [alias],
            ).fetchall()
            assert attached == []
        finally:
            os.close(fd)
            con.close()


# ---------------------------------------------------------------------------
# Source construction and type validation
# ---------------------------------------------------------------------------


class TestDuckDBDatasetSourceConstruction:
    def test_from_spec_accepts_duckdb_spec_and_rejects_other_specs(
        self,
        tmp_path: Path,
    ) -> None:
        spec = DuckDBDatasetSpec(name="users", table_name="users")
        src = DuckDBDatasetSource.from_spec(spec)
        assert isinstance(src, DuckDBDatasetSource)
        assert src.spec == spec

        csv_spec = CsvDatasetSpec(
            name="users_csv", path=tmp_path / "users.csv", header=True
        )
        with pytest.raises(TypeError, match="expects DuckDBDatasetSpec"):
            DuckDBDatasetSource.from_spec(csv_spec)


# ---------------------------------------------------------------------------
# Invalid or incomplete dataset specifications
# ---------------------------------------------------------------------------


class TestInvalidOrIncompleteDuckDBSpecs:
    def test_invalid_or_incomplete_duckdb_specs(self) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            DuckDBDatasetSpec(name="incomplete")

        with pytest.raises(ValueError, match="exactly one"):
            DuckDBDatasetSpec(name="ambiguous", table_name="t1", sql_query="SELECT 1")

        con = MagicMock()
        bypassed = DuckDBDatasetSpec.model_construct(
            name="bypassed", schema_name="main"
        )
        with pytest.raises(ValueError, match="must define either"):
            DuckDBDatasetSource.from_spec(bypassed).register_view(con, "v_bypassed")
