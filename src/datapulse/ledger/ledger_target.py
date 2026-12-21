from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import yaml
from psycopg import ProgrammingError
from psycopg.conninfo import conninfo_to_dict

from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.ledger.postgres_audit_ledger import PostgresAuditLedgerRepository

LedgerIdentity: TypeAlias = tuple[str | None, str, int | None]
LedgerIdentityReader: TypeAlias = Callable[[], LedgerIdentity]
_POLICY_KEYS = frozenset({"ledger_id", "host", "port", "database"})


@dataclass(frozen=True)
class LedgerTargetPolicy:
    ledger_id: str
    host: str
    port: int
    database: str


def load_ledger_target_policy(path: Path) -> LedgerTargetPolicy:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CheckConfigurationError(
            f"Unable to read ledger target policy: {path}"
        ) from exc
    except yaml.YAMLError as exc:
        raise CheckConfigurationError(
            f"Ledger target policy is not valid YAML: {path}"
        ) from exc
    if not isinstance(raw, dict):
        raise CheckConfigurationError("Ledger target policy must be a YAML mapping.")

    if set(raw) != _POLICY_KEYS:
        missing = sorted(_POLICY_KEYS - set(raw))
        unknown = sorted(str(key) for key in set(raw) - _POLICY_KEYS)
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if unknown:
            details.append("unknown " + ", ".join(unknown))
        raise CheckConfigurationError(
            "Ledger target policy must contain exactly ledger_id, host, port, "
            "and database (" + "; ".join(details) + ")."
        )

    ledger_id = raw["ledger_id"]
    host = raw["host"]
    database = raw["database"]
    port = raw["port"]
    if not all(isinstance(value, str) for value in (ledger_id, host, database)):
        raise CheckConfigurationError(
            "Ledger target policy ledger_id, host, and database must be strings."
        )
    if type(port) is not int:
        raise CheckConfigurationError("Ledger target policy port must be an integer.")

    ledger_id = ledger_id.strip()
    host = host.strip()
    database = database.strip()
    if not ledger_id or not host or not database:
        raise CheckConfigurationError(
            "Ledger target policy values must be non-empty."
        )
    if ledger_id == "unassigned":
        raise CheckConfigurationError(
            "Ledger target policy ledger_id cannot be 'unassigned'."
        )
    if not 1 <= port <= 65535:
        raise CheckConfigurationError("Ledger target policy port is out of range.")
    return LedgerTargetPolicy(
        ledger_id=ledger_id,
        host=host,
        port=port,
        database=database,
    )


def _verify_dsn_target(dsn: str, policy: LedgerTargetPolicy) -> None:
    try:
        conninfo = conninfo_to_dict(dsn)
    except ProgrammingError as exc:
        raise CheckConfigurationError(
            "PostgreSQL DSN does not contain a usable ledger target."
        ) from exc

    host = str(conninfo.get("host") or "").strip()
    database = str(conninfo.get("dbname") or "").strip()
    try:
        port = int(conninfo.get("port") or 5432)
    except (TypeError, ValueError) as exc:
        raise CheckConfigurationError(
            "PostgreSQL DSN contains an invalid port."
        ) from exc

    if host != policy.host or port != policy.port or database != policy.database:
        raise CheckConfigurationError(
            "PostgreSQL DSN does not match the approved shared-ledger target."
        )


def verify_ledger_target(
    dsn: str,
    policy: LedgerTargetPolicy,
    read_ledger_identity: LedgerIdentityReader,
    *,
    allow_uninitialized: bool = False,
) -> None:
    _verify_dsn_target(dsn, policy)
    ledger_id, current_database, server_port = read_ledger_identity()
    if current_database != policy.database:
        raise CheckConfigurationError(
            "PostgreSQL current database does not match the approved shared ledger."
        )
    if server_port is None:
        raise CheckConfigurationError(
            "PostgreSQL server port could not be verified against the approved shared ledger."
        )
    if server_port != policy.port:
        raise CheckConfigurationError(
            "PostgreSQL server port does not match the approved shared ledger."
        )
    if allow_uninitialized and ledger_id in (None, "unassigned"):
        return
    if ledger_id is None:
        raise CheckConfigurationError(
            "PostgreSQL ledger identity marker is missing."
        )
    if ledger_id != policy.ledger_id:
        raise CheckConfigurationError(
            "PostgreSQL ledger identity does not match the approved shared ledger."
        )


def approve_ledger_target(
    ledger: PostgresAuditLedgerRepository,
    policy_path: Path,
    *,
    configured_dsn: str | None = None,
) -> PostgresAuditLedgerRepository:
    """Approve the actual repository target before it is used."""
    policy = load_ledger_target_policy(policy_path)
    if configured_dsn is not None:
        _verify_dsn_target(configured_dsn, policy)
    verify_ledger_target(ledger.dsn, policy, ledger.ledger_identity)
    return ledger


def migrate_approved_ledger(
    ledger: PostgresAuditLedgerRepository,
    policy_path: Path,
) -> None:
    """Preflight the target before migrating and claiming its identity."""
    policy = load_ledger_target_policy(policy_path)
    verify_ledger_target(
        ledger.dsn,
        policy,
        ledger.ledger_identity_state,
        allow_uninitialized=True,
    )
    ledger.migrate_schema()
    ledger.set_ledger_identity(policy.ledger_id)
