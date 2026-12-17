from pathlib import Path

import pytest

from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.ledger.ledger_target import (
    LedgerTargetPolicy,
    load_ledger_target_policy,
    verify_ledger_target,
)


def test_verify_ledger_target_accepts_matching_dsn() -> None:
    policy = LedgerTargetPolicy(
        ledger_id="shared-prod",
        host="ledger.example.com",
        port=5432,
        database="datapulse",
    )

    verify_ledger_target(
        "postgresql://scanner:secret@ledger.example.com:5432/datapulse",
        policy,
        lambda: ("shared-prod", "datapulse", 5432),
    )


def test_verify_ledger_target_rejects_wrong_target_without_echoing_dsn() -> None:
    policy = LedgerTargetPolicy(
        ledger_id="shared-prod",
        host="ledger.example.com",
        port=5432,
        database="datapulse",
    )

    with pytest.raises(CheckConfigurationError) as exc_info:
        verify_ledger_target(
            "postgresql://scanner:secret@localhost:5432/datapulse",
            policy,
            lambda: ("shared-prod", "datapulse", 5432),
        )

    assert "approved shared-ledger target" in str(exc_info.value)
    assert "secret" not in str(exc_info.value)


def test_load_ledger_target_policy(tmp_path: Path) -> None:
    path = tmp_path / "ledger-target.yml"
    path.write_text(
        "ledger_id: shared-prod\n"
        "host: ledger.example.com\n"
        "port: 5432\n"
        "database: datapulse\n",
        encoding="utf-8",
    )

    policy = load_ledger_target_policy(path)

    assert policy.ledger_id == "shared-prod"
