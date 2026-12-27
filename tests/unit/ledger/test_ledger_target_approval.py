from pathlib import Path

import pytest

from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.ledger.ledger_target import (
    LedgerIdentity,
    LedgerTargetPolicy,
    load_ledger_target_policy,
    verify_ledger_target,
)

_DSN = "postgresql://scanner:secret@ledger.example.com:5432/datapulse"
_POLICY = LedgerTargetPolicy(
    ledger_id="shared-prod",
    host="ledger.example.com",
    port=5432,
    database="datapulse",
)
_IDENTITY = ("shared-prod", "datapulse", 5432)


def test_verify_ledger_target_accepts_matching_dsn_and_identity() -> None:
    verify_ledger_target(_DSN, _POLICY, lambda: _IDENTITY)


@pytest.mark.parametrize(
    "dsn,identity",
    [
        ("postgresql://scanner@localhost:5432/datapulse", _IDENTITY),
        ("postgresql://scanner@ledger.example.com:5433/datapulse", _IDENTITY),
        ("postgresql://scanner@ledger.example.com:5432/other", _IDENTITY),
        (_DSN, ("other-ledger", "datapulse", 5432)),
        (_DSN, ("shared-prod", "other", 5432)),
        (_DSN, ("shared-prod", "datapulse", None)),
        (_DSN, (None, "datapulse", 5432)),
    ],
)
def test_verify_ledger_target_rejects_mismatches_without_echoing_dsn(
    dsn: str,
    identity: LedgerIdentity,
) -> None:
    with pytest.raises(CheckConfigurationError) as exc_info:
        verify_ledger_target(dsn, _POLICY, lambda: identity)

    assert "secret" not in str(exc_info.value)


def test_uninitialized_identity_is_allowed_only_for_migration_preflight() -> None:
    verify_ledger_target(
        _DSN,
        _POLICY,
        lambda: (None, "datapulse", 5432),
        allow_uninitialized=True,
    )
    verify_ledger_target(
        _DSN,
        _POLICY,
        lambda: ("unassigned", "datapulse", 5432),
        allow_uninitialized=True,
    )

    with pytest.raises(CheckConfigurationError, match="identity"):
        verify_ledger_target(
            _DSN,
            _POLICY,
            lambda: ("unassigned", "datapulse", 5432),
        )


@pytest.mark.parametrize(
    "content",
    [
        "ledger_id: null\nhost: ledger.example.com\nport: 5432\ndatabase: datapulse\n",
        "ledger_id: shared-prod\nhost: ledger.example.com\nport: null\ndatabase: datapulse\n",
        "ledger_id: 123\nhost: ledger.example.com\nport: 5432\ndatabase: datapulse\n",
        "ledger_id: shared-prod\nhost: ledger.example.com\nport: '5432'\ndatabase: datapulse\n",
        (
            "ledger_id: shared-prod\nhost: ledger.example.com\n"
            "port: 5432\ndatabase: datapulse\nextra: true\n"
        ),
        "ledger_id: unassigned\nhost: ledger.example.com\nport: 5432\ndatabase: datapulse\n",
    ],
)
def test_load_ledger_target_policy_rejects_invalid_shapes(
    tmp_path: Path,
    content: str,
) -> None:
    path = tmp_path / "ledger-target.yml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(CheckConfigurationError):
        load_ledger_target_policy(path)
