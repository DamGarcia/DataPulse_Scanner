from pathlib import Path
from typing import NoReturn

import pytest
from fastapi import FastAPI

from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.ledger.audit_ledger import AuditLedgerRepository
from datapulse.ledger.postgres_audit_ledger import PostgresAuditLedgerRepository
from datapulse.ui.fastapi_app import create_scanner_app


def _unused_coordinator_factory(
    _environment: str,
    _ledger: AuditLedgerRepository,
) -> NoReturn:
    raise AssertionError("coordinator should not be constructed")


def _unused_suite_builder(_validated: object) -> NoReturn:
    raise AssertionError("suite should not be built")


class _PostgresIdentityLedger(PostgresAuditLedgerRepository):
    def __init__(
        self,
        identity: tuple[str, str, int | None],
        dsn: str = "postgresql://scanner@ledger.example.com:5432/datapulse",
    ) -> None:
        super().__init__(dsn)
        self.identity = identity
        self.schema_checked = False

    def ledger_identity(self) -> tuple[str, str, int | None]:
        return self.identity

    def require_scanner_schema(self) -> None:
        self.schema_checked = True


def _write_policy(path: Path) -> None:
    path.write_text(
        "ledger_id: shared-prod\nhost: ledger.example.com\nport: 5432\ndatabase: datapulse\n",
        encoding="utf-8",
    )


def _create_app(
    *,
    postgres_dsn: str | None = None,
    audit_ledger_repository: AuditLedgerRepository | None = None,
    ledger_policy_path: Path | None = None,
) -> FastAPI:
    return create_scanner_app(
        coordinator_factory=_unused_coordinator_factory,
        suite_builder=_unused_suite_builder,
        source_systems_provider=lambda _env, _mkv: ["CRM"],
        postgres_dsn=postgres_dsn,
        audit_ledger_repository=audit_ledger_repository,
        ledger_policy_path=ledger_policy_path,
    )


def test_postgres_scanner_requires_ledger_target_policy() -> None:
    with pytest.raises(CheckConfigurationError, match="target policy is required"):
        _create_app(
            postgres_dsn="postgresql://scanner@ledger.example.com:5432/datapulse"
        )


def test_fastapi_app_accepts_approved_postgres_identity(tmp_path: Path) -> None:
    policy_path = tmp_path / "ledger-target.yml"
    _write_policy(policy_path)

    ledger = _PostgresIdentityLedger(("shared-prod", "datapulse", 5432))
    app = _create_app(
        postgres_dsn="postgresql://scanner@ledger.example.com:5432/datapulse",
        audit_ledger_repository=ledger,
        ledger_policy_path=policy_path,
    )

    assert app.title == "DataPulse Scanner (Local)"
    assert ledger.schema_checked


@pytest.mark.parametrize(
    "identity",
    [
        ("wrong-ledger", "datapulse", 5432),
        ("shared-prod", "other", 5432),
        ("shared-prod", "datapulse", None),
    ],
)
def test_fastapi_app_rejects_unapproved_postgres_identity(
    tmp_path: Path,
    identity: tuple[str, str, int | None],
) -> None:
    policy_path = tmp_path / "ledger-target.yml"
    _write_policy(policy_path)

    with pytest.raises(CheckConfigurationError):
        _create_app(
            postgres_dsn="postgresql://scanner@ledger.example.com:5432/datapulse",
            audit_ledger_repository=_PostgresIdentityLedger(identity),
            ledger_policy_path=policy_path,
        )


@pytest.mark.parametrize(
    "configured_dsn,repository_dsn",
    [
        (
            "postgresql://scanner@ledger.example.com:5432/datapulse",
            "postgresql://scanner@other.example.com:5432/datapulse",
        ),
        (
            "postgresql://scanner@other.example.com:5432/datapulse",
            "postgresql://scanner@ledger.example.com:5432/datapulse",
        ),
    ],
)
def test_fastapi_app_rejects_unapproved_dsn(
    tmp_path: Path,
    configured_dsn: str,
    repository_dsn: str,
) -> None:
    policy_path = tmp_path / "ledger-target.yml"
    _write_policy(policy_path)

    with pytest.raises(CheckConfigurationError, match="does not match"):
        _create_app(
            postgres_dsn=configured_dsn,
            audit_ledger_repository=_PostgresIdentityLedger(
                ("shared-prod", "datapulse", 5432), repository_dsn
            ),
            ledger_policy_path=policy_path,
        )
