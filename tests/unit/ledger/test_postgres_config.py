from __future__ import annotations

from pathlib import Path

import pytest
from psycopg.conninfo import conninfo_to_dict

from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.ledger.postgres_audit_ledger import resolve_postgres_dsn

_ENV_KEYS = (
    "DATAPULSE_POSTGRES_DSN",
    "DB_HOST",
    "DB_NAME",
    "DB_USER",
    "DB_PASSWORD",
    "DB_PORT",
)


def _clear_connection_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_resolve_dsn_uses_explicit_and_process_values_before_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_connection_environment(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATAPULSE_POSTGRES_DSN=postgresql://from-file\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATAPULSE_POSTGRES_DSN", "postgresql://from-process")

    assert (
        resolve_postgres_dsn("postgresql://explicit", env_file=env_file)
        == "postgresql://explicit"
    )
    assert (
        resolve_postgres_dsn(None, env_file=env_file)
        == "postgresql://from-process"
    )


def test_resolve_dsn_builds_escaped_conninfo_from_db_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_connection_environment(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DB_HOST=localhost\n"
        "DB_NAME=datapulse_test\n"
        "DB_USER=datapulse_user\n"
        "DB_PASSWORD='a password with spaces'\n"
        "DB_PORT=5432\n",
        encoding="utf-8",
    )

    conninfo = conninfo_to_dict(resolve_postgres_dsn(None, env_file=env_file) or "")

    assert conninfo == {
        "host": "localhost",
        "dbname": "datapulse_test",
        "user": "datapulse_user",
        "password": "a password with spaces",
        "port": "5432",
    }


def test_resolve_dsn_rejects_partial_db_settings_without_echoing_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_connection_environment(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DB_HOST=localhost\nDB_PASSWORD=do-not-show\n",
        encoding="utf-8",
    )

    with pytest.raises(CheckConfigurationError) as exc_info:
        resolve_postgres_dsn(None, env_file=env_file)

    assert "DB_NAME" in str(exc_info.value)
    assert "do-not-show" not in str(exc_info.value)


def test_resolve_dsn_returns_none_when_no_configuration_is_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_connection_environment(monkeypatch)

    assert resolve_postgres_dsn(None, env_file=tmp_path / "missing.env") is None
