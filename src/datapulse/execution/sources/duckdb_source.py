"""DatasetSource implementation for zero-copy DuckDB table and query registration.

Security & Trust Policy (P0 Hardened):
  1. Custom SQL (`sql_query`): Treated as executable code. Rejected unless explicitly
     authorized by `SqlExecutionPolicy` and an approved `SqlAuthorTrustLevel`, and
     executed inside a locked-down DuckDB sandbox (`enable_external_access = false`,
     `lock_configuration = true`, bounded memory/threads).
  2. Column Identifiers: Validated and ANSI double-quoted via `quote_identifier()`.
  3. Schema & Table Identifiers: Validated for presence and quoted independently via
     `format_qualified_table()`.
  4. Database Catalog Aliases: Derived deterministically from validated `spec.name` +
     canonical path digest, quoted, and verified against `duckdb_databases()`.
  5. Database Path Containment: Canonicalized and restricted to approved root directories
     with symlink controls and TOCTOU file-descriptor pinning.
  6. External DuckDB Provenance & Integrity: External `.duckdb` files are NEVER trusted
     solely because they exist or are opened `READ_ONLY`—they may embed malicious SQL
     views or tampered catalogs. Attachments require an approved producer provenance,
     restrictive OS file permissions/ownership (no world-writable files), cryptographic
     SHA-256 verification over the pinned descriptor, and structured audit logging.
"""

import hashlib
import logging
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import duckdb

from datapulse.core.sql_utils import (
    format_qualified_table,
    quote_identifier,
    validate_identifier,
)
from datapulse.execution.sources.dataset_source import DatasetSource
from datapulse.spec.specifications import (
    DEFAULT_MAX_SAMPLE_SIZE,
    DuckDBDatasetSpec,
    validate_sample_size,
)

logger = logging.getLogger(__name__)

# Strict memory limit pattern (e.g., '512MB', '2GB') to prevent injection into SET statements
_MEMORY_LIMIT_PATTERN = re.compile(r"^\d+(MB|GB)$")

# Strict SHA-256 hex digest pattern for integrity pinning
_SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")



class SqlAuthorTrustLevel(StrEnum):
    """Defines the provenance/authority level of the actor supplying custom SQL."""

    UNTRUSTED_USER = "untrusted_user"
    ADMIN_CONTROLLED = "admin_controlled"
    DEVELOPER_AUTHORED = "developer_authored"


@dataclass(frozen=True)
class SqlExecutionPolicy:
    """Explicit security and resource policy governing custom `sql_query` execution.

    Treats `sql_query` as executable code rather than passive configuration data.
    A read-only DuckDB connection alone is insufficient because table functions
    (e.g., `read_csv`, `httpfs`, `getenv`) can still read host files or exhaust memory.
    """

    allow_custom_sql: bool = False
    allowed_trust_levels: frozenset[SqlAuthorTrustLevel] = field(
        default_factory=lambda: frozenset(
            {
                SqlAuthorTrustLevel.DEVELOPER_AUTHORED,
                SqlAuthorTrustLevel.ADMIN_CONTROLLED,
            }
        )
    )
    disable_external_access: bool = True
    lock_configuration: bool = True
    memory_limit: str = "512MB"
    max_threads: int = 2
    max_execution_seconds: float = 10.0


@dataclass(frozen=True)
class DatabasePathPolicy:
    """Filesystem boundary policy governing external `.duckdb` database files.

    Fail-closed by default: if `approved_directories` is empty, attaching external
    DuckDB files is denied until an operator configures explicit data roots.
    """

    approved_directories: tuple[Path, ...] = ()
    allow_symlinks: bool = False
    allowed_extensions: frozenset[str] = field(
        default_factory=lambda: frozenset({".duckdb", ".db"})
    )


@dataclass(frozen=True)
class DatabaseProvenancePolicy:
    """Trust, ownership, and cryptographic integrity policy for external DuckDB files.
    A `.duckdb` file can contain embedded SQL views or binary storage structures;
    therefore, existence on disk and `READ_ONLY` mode are insufficient guarantees.
    """

    # Default-deny: external database attachments must be explicitly permitted
    allow_external_databases: bool = False
    # Allowlist of trusted producer identifiers (e.g., 'etl_warehouse_pipeline', 'ci_fixture_builder')
    approved_producers: frozenset[str] = field(default_factory=frozenset)
    # Require a caller-supplied producer identity matching `approved_producers`
    require_approved_producer: bool = True
    # Require a pre-registered SHA-256 digest before attaching the file
    require_sha256_verification: bool = True
    # Disallow world-writable and group-writable files to ensure only authorized creators modify them
    reject_world_writable: bool = True
    reject_group_writable: bool = True
    # Optional POSIX UID allowlist restricting which OS accounts may own source `.duckdb` files
    allowed_owner_uids: frozenset[int] | None = None
    # Prevent mutable write attachments unless explicitly opted in by policy
    allow_read_write_attach: bool = False


@dataclass(frozen=True)
class DatabaseAuditRecord:
    """Immutable provenance and cryptographic integrity record captured at attach time."""

    dataset_name: str
    resolved_path: str
    producer: str
    sha256: str
    size_bytes: int
    owner_uid: int
    file_mode: str
    inode: int
    device: int
    read_only: bool
    attached_at_utc: str


def _enforce_sql_policy(
    con: duckdb.DuckDBPyConnection,
    *,
    policy: SqlExecutionPolicy,
    author_trust_level: SqlAuthorTrustLevel,
    dataset_name: str,
) -> None:
    """Verify trust provenance and lock down DuckDB capabilities before running `sql_query`."""
    if not policy.allow_custom_sql:
        raise PermissionError(
            f"Dataset '{dataset_name}' defines `sql_query`, but custom SQL execution "
            "is disabled by the active SqlExecutionPolicy."
        )

    if author_trust_level not in policy.allowed_trust_levels:
        raise PermissionError(
            f"Rejected `sql_query` for dataset '{dataset_name}': author trust level "
            f"'{author_trust_level.value}' is not authorized."
        )

    if not _MEMORY_LIMIT_PATTERN.fullmatch(policy.memory_limit):
        raise ValueError(f"Invalid memory_limit format: {policy.memory_limit!r}")
    if policy.max_threads < 1:
        raise ValueError("max_threads must be >= 1")

    con.execute(f"SET memory_limit = '{policy.memory_limit}'")
    con.execute(f"SET threads = {int(policy.max_threads)}")

    if policy.disable_external_access:
        con.execute("SET allow_unsigned_extensions = false")
        con.execute("SET enable_external_access = false")

    if policy.lock_configuration:
        con.execute("SET lock_configuration = true")


def _compute_fd_sha256(fd: int) -> str:
    """Compute the SHA-256 hex digest directly from an already-open file descriptor.

    Reading from `fd` via `os.pread` (or rewound `os.read`) guarantees we hash the exact
    inode verified by `fstat()` without reopening by pathname.
    """
    hasher = hashlib.sha256()
    offset = 0
    chunk_size = 1024 * 1024  # 1 MiB streaming buffer

    if hasattr(os, "pread"):
        while True:
            chunk = os.pread(fd, chunk_size, offset)
            if not chunk:
                break
            hasher.update(chunk)
            offset += len(chunk)
    else:
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            chunk = os.read(fd, chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
        os.lseek(fd, 0, os.SEEK_SET)

    return hasher.hexdigest()


def _resolve_approved_database_path(
    raw_database_path: str | Path,
    *,
    path_policy: DatabasePathPolicy,
    read_only: bool = True,
) -> tuple[Path, int]:
    """Validate, canonicalize, and pin an external DuckDB database file."""
    if not path_policy.approved_directories:
        raise PermissionError(
            "External DuckDB database attachment is denied: no approved database "
            "directories are configured in DatabasePathPolicy."
        )

    candidate = Path(raw_database_path)
    if not str(raw_database_path).strip() or "\x00" in str(raw_database_path):
        raise ValueError(f"Invalid database path: {raw_database_path!r}")

    if not path_policy.allow_symlinks and candidate.is_symlink():
        raise PermissionError(
            f"Symbolic links are prohibited for database paths: {candidate}"
        )

    resolved_target = candidate.resolve(strict=True)

    if (
        path_policy.allowed_extensions
        and resolved_target.suffix.lower() not in path_policy.allowed_extensions
    ):
        raise PermissionError(
            f"Database file {resolved_target.name!r} has disallowed extension "
            f"{resolved_target.suffix!r}; expected one of {sorted(path_policy.allowed_extensions)}."
        )

    approved_roots: list[Path] = []
    for root in path_policy.approved_directories:
        root_path = Path(root)
        if root_path.exists():
            approved_roots.append(root_path.resolve(strict=True))

    if not any(resolved_target.is_relative_to(root) for root in approved_roots):
        raise PermissionError(
            f"Database path {resolved_target} is outside all approved data directories."
        )

    # Open the file descriptor directly using O_NOFOLLOW when supported by the OS
    # (POSIX systems) so `fstat()` inspects the exact inode rather than racing on
    # pathname lookups. Using `getattr(..., 0)` avoids static Pylint E1101 warnings.
    open_flags = os.O_RDONLY
    if not path_policy.allow_symlinks:
        open_flags |= getattr(os, "O_NOFOLLOW", 0)

    fd = os.open(resolved_target, open_flags)
    try:
        st = os.fstat(fd)

        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(
                f"Database path must be a regular file, got mode {oct(st.st_mode)}: {resolved_target}"
            )

        if not os.access(resolved_target, os.R_OK):
            raise PermissionError(
                f"Insufficient read permissions for database: {resolved_target}"
            )
        if not read_only and not os.access(resolved_target, os.W_OK):
            raise PermissionError(
                f"Insufficient write permissions for read-write database: {resolved_target}"
            )

        path_stat = os.stat(resolved_target)
        if (st.st_dev, st.st_ino) != (path_stat.st_dev, path_stat.st_ino):
            raise RuntimeError(
                f"Filesystem race condition detected while opening database: {resolved_target}"
            )
    except Exception:
        os.close(fd)
        raise

    return resolved_target, fd


def _verify_database_provenance(
    *,
    dataset_name: str,
    resolved_db_path: Path,
    pinned_fd: int,
    read_only: bool,
    provenance_policy: DatabaseProvenancePolicy,
    source_producer: str | None,
    expected_sha256: str | None,
    audit_sink: Callable[[DatabaseAuditRecord], None] | None = None,
) -> DatabaseAuditRecord:
    """Enforce trust provenance, file ownership/permissions, and SHA-256 integrity.
    Ensures DataPulse never assumes an external `.duckdb` file is safe merely because
    it exists on disk or is attached in `READ_ONLY` mode.
    """
    if not provenance_policy.allow_external_databases:
        raise PermissionError(
            f"Dataset '{dataset_name}' references external database {resolved_db_path}, "
            "but external DuckDB attachment is disabled by DatabaseProvenancePolicy."
        )

    if not read_only and not provenance_policy.allow_read_write_attach:
        raise PermissionError(
            f"Dataset '{dataset_name}' requested read-write attachment of {resolved_db_path}, "
            "which is prohibited by DatabaseProvenancePolicy."
        )

    # 1. Verify producer trust provenance
    producer_label = (source_producer or "").strip()
    if provenance_policy.require_approved_producer:
        if not producer_label:
            raise PermissionError(
                f"Rejected external database {resolved_db_path}: missing required source producer provenance."
            )
        if producer_label not in provenance_policy.approved_producers:
            raise PermissionError(
                f"Rejected external database {resolved_db_path}: producer {producer_label!r} "
                "is not in the approved producers allowlist."
            )

    # 2. Verify controlled filesystem permissions & ownership on the pinned descriptor
    st = os.fstat(pinned_fd)
    if provenance_policy.reject_world_writable and (st.st_mode & stat.S_IWOTH):
        raise PermissionError(
            f"Rejected external database {resolved_db_path}: file is world-writable "
            f"(mode {oct(st.st_mode)})."
        )
    if provenance_policy.reject_group_writable and (st.st_mode & stat.S_IWGRP):
        raise PermissionError(
            f"Rejected external database {resolved_db_path}: file is group-writable "
            f"(mode {oct(st.st_mode)})."
        )
    if (
        provenance_policy.allowed_owner_uids is not None
        and st.st_uid not in provenance_policy.allowed_owner_uids
    ):
        raise PermissionError(
            f"Rejected external database {resolved_db_path}: owner UID {st.st_uid} "
            "is not in allowed_owner_uids."
        )

    # 3. Compute cryptographic SHA-256 digest from `pinned_fd` and enforce integrity match
    actual_sha256 = _compute_fd_sha256(pinned_fd)
    if provenance_policy.require_sha256_verification:
        if not expected_sha256:
            raise PermissionError(
                f"Rejected external database {resolved_db_path}: SHA-256 integrity verification "
                "is required, but no `expected_sha256` digest was supplied."
            )
        normalized_expected = expected_sha256.strip().lower()
        if not _SHA256_HEX_PATTERN.fullmatch(normalized_expected):
            raise ValueError(f"Invalid SHA-256 digest format: {expected_sha256!r}")
        if actual_sha256 != normalized_expected:
            raise PermissionError(
                f"Integrity mismatch for external database {resolved_db_path}: "
                f"expected SHA-256 {normalized_expected}, computed {actual_sha256}."
            )

    # 4. Record source identity & cryptographic integrity metadata for lineage/auditing
    audit_record = DatabaseAuditRecord(
        dataset_name=dataset_name,
        resolved_path=str(resolved_db_path),
        producer=producer_label or "unverified",
        sha256=actual_sha256,
        size_bytes=st.st_size,
        owner_uid=st.st_uid,
        file_mode=oct(stat.S_IMODE(st.st_mode)),
        inode=st.st_ino,
        device=st.st_dev,
        read_only=read_only,
        attached_at_utc=datetime.now(UTC).isoformat(),
    )

    logger.info(
        "Verified external DuckDB source dataset=%s producer=%s path=%s sha256=%s uid=%s mode=%s",
        audit_record.dataset_name,
        audit_record.producer,
        audit_record.resolved_path,
        audit_record.sha256,
        audit_record.owner_uid,
        audit_record.file_mode,
    )
    if audit_sink is not None:
        audit_sink(audit_record)

    return audit_record


def _build_database_alias(dataset_name: str, resolved_db_path: Path) -> str:
    """Construct a validated, connection-unique DuckDB catalog alias."""
    validated_name = validate_identifier(dataset_name, kind="dataset")
    path_digest = hashlib.sha256(str(resolved_db_path).encode("utf-8")).hexdigest()[:12]
    alias = f"src_{validated_name}_{path_digest}"
    return validate_identifier(alias, kind="catalog")


def _attach_duckdb_database(
    con: duckdb.DuckDBPyConnection,
    *,
    dataset_name: str,
    resolved_db_path: Path,
    pinned_fd: int,
    read_only: bool = True,
) -> str:
    """Safely attach an external DuckDB database under a unique, quoted alias."""
    alias = _build_database_alias(dataset_name, resolved_db_path)
    quoted_alias = quote_identifier(alias, kind="catalog")
    expected_path_str = str(resolved_db_path)

    attached_rows = con.execute(
        "SELECT database_name, path, readonly FROM duckdb_databases() WHERE database_name = ?",
        [alias],
    ).fetchall()

    if attached_rows:
        _, existing_path, existing_readonly = attached_rows[0]
        resolved_existing = str(Path(existing_path).resolve()) if existing_path else ""

        if resolved_existing != expected_path_str:
            raise RuntimeError(
                f"DuckDB catalog alias collision for {alias!r}: already attached to "
                f"{resolved_existing!r}, expected {expected_path_str!r}."
            )
        if bool(existing_readonly) != bool(read_only):
            raise RuntimeError(
                f"DuckDB catalog alias {alias!r} is already attached with "
                f"read_only={existing_readonly}, incompatible with requested read_only={read_only}."
            )
        return alias

    ro_clause = " (READ_ONLY)" if read_only else ""
    con.execute(
        f"ATTACH ? AS {quoted_alias}{ro_clause}",
        [expected_path_str],
    )

    # Post-ATTACH inode verification: confirm the path on disk still matches `pinned_fd`
    fd_stat = os.fstat(pinned_fd)
    post_stat = os.stat(resolved_db_path)
    if (fd_stat.st_dev, fd_stat.st_ino) != (post_stat.st_dev, post_stat.st_ino):
        con.execute(f"DETACH {quoted_alias}")
        raise RuntimeError(
            f"TOCTOU race detected during ATTACH of {resolved_db_path}; catalog detached."
        )

    return alias


@dataclass(frozen=True)
class DuckDBDatasetSource(DatasetSource):
    """Adapts a DuckDBDatasetSpec to the DatasetSource interface by exposing
    a native DuckDB table or SQL query as a virtual view.
    """

    spec: DuckDBDatasetSpec
    sql_policy: SqlExecutionPolicy = field(default_factory=SqlExecutionPolicy)
    author_trust_level: SqlAuthorTrustLevel = SqlAuthorTrustLevel.UNTRUSTED_USER
    path_policy: DatabasePathPolicy = field(default_factory=DatabasePathPolicy)
    provenance_policy: DatabaseProvenancePolicy = field(
        default_factory=DatabaseProvenancePolicy
    )
    source_producer: str | None = None
    expected_sha256: str | None = None
    audit_sink: Callable[[DatabaseAuditRecord], None] | None = None
    max_sample_size: int = DEFAULT_MAX_SAMPLE_SIZE

    def register_view(self, con: duckdb.DuckDBPyConnection, view_name: str) -> None:
        """Register the target table or query as a virtual view in `con`."""
        quoted_view_name = quote_identifier(view_name, kind="view")

        catalog_name: str | None = None

        # Enforce approved directory containment, symlink/file checks,
        # TOCTOU inode pinning, provenance/permission/SHA-256 verification, and safe alias attach.
        if self.spec.database is not None:
            resolved_db_path, pinned_fd = _resolve_approved_database_path(
                self.spec.database,
                path_policy=self.path_policy,
                read_only=self.spec.read_only,
            )
            try:
                _verify_database_provenance(
                    dataset_name=self.spec.name,
                    resolved_db_path=resolved_db_path,
                    pinned_fd=pinned_fd,
                    read_only=self.spec.read_only,
                    provenance_policy=self.provenance_policy,
                    source_producer=self.source_producer,
                    expected_sha256=self.expected_sha256,
                    audit_sink=self.audit_sink,
                )
                catalog_name = _attach_duckdb_database(
                    con,
                    dataset_name=self.spec.name,
                    resolved_db_path=resolved_db_path,
                    pinned_fd=pinned_fd,
                    read_only=self.spec.read_only,
                )
            finally:
                os.close(pinned_fd)

        # Validate and quote every requested column identifier
        if self.spec.columns is not None:
            if len(self.spec.columns) == 0:
                raise ValueError(
                    f"Dataset '{self.spec.name}' specified an empty `columns` list; "
                    "omit `columns` (None) to project all columns."
                )
            projection = ", ".join(
                quote_identifier(col, kind="column") for col in self.spec.columns
            )
        else:
            projection = "*"

        # Defense-in-depth validation of `sample_size` at the execution boundary.
        # Use explicit `is not None` (never Python truthiness) so `0` cannot silently fall back
        # to an unbounded full-table scan if `model_construct()` bypassed Pydantic validation.
        validated_sample_size = validate_sample_size(
            self.spec.sample_size,
            max_sample_size=self.max_sample_size,
        )
        limit_clause = (
            f" LIMIT {validated_sample_size}"
            if validated_sample_size is not None
            else ""
        )

        if self.spec.table_name is not None:
            # Validate presence and quote schema/table identifiers independently
            if not self.spec.schema_name:
                raise ValueError(
                    f"Dataset '{self.spec.name}' must specify a non-empty `schema_name`."
                )

            relation = format_qualified_table(
                catalog_name=catalog_name,
                schema_name=self.spec.schema_name,
                table_name=self.spec.table_name,
            )
            source_sql = f"SELECT {projection} FROM {relation}{limit_clause}"
        elif self.spec.sql_query is not None and self.spec.sql_query.strip():
            # Enforce explicit trust policy and sandbox DuckDB before running sql_query
            _enforce_sql_policy(
                con,
                policy=self.sql_policy,
                author_trust_level=self.author_trust_level,
                dataset_name=self.spec.name,
            )

            # Wrap user SQL in a subquery so column projection and sample_size apply uniformly
            source_sql = f"SELECT {projection} FROM ({self.spec.sql_query}) AS _sub{limit_clause}"
        else:
            raise ValueError(
                f"Dataset '{self.spec.name}' must define either `table_name` or `sql_query`."
            )

        # Use CREATE OR REPLACE TEMP VIEW so session views don't pollute persistent catalogs
        con.execute(f"CREATE OR REPLACE TEMP VIEW {quoted_view_name} AS {source_sql}")
