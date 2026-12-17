from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from psycopg.conninfo import conninfo_to_dict

from datapulse.core.check_exceptions import CheckConfigurationError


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

    try:
        ledger_id = str(raw["ledger_id"]).strip()
        host = str(raw["host"]).strip()
        database = str(raw["database"]).strip()
        port = int(raw["port"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckConfigurationError(
            "Ledger target policy requires ledger_id, host, port, and database."
        ) from exc
    if not ledger_id or not host or not database:
        raise CheckConfigurationError(
            "Ledger target policy values must be non-empty."
        )
    if not 1 <= port <= 65535:
        raise CheckConfigurationError("Ledger target policy port is out of range.")
    return LedgerTargetPolicy(
        ledger_id=ledger_id,
        host=host,
        port=port,
        database=database,
    )


def verify_ledger_target(
    dsn: str,
    policy: LedgerTargetPolicy,
) -> None:
    try:
        conninfo = conninfo_to_dict(dsn)
    except Exception as exc:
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
