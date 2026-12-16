from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

from datapulse.core.check_exceptions import CheckConfigurationError

_DB_SETTING_KEYS = ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD", "DB_PORT")


def resolve_postgres_dsn(
    postgres_dsn: str | None,
    *,
    env_file: Path = Path(".env"),
) -> str | None:
    """Resolve a DSN from an explicit value, process environment, or local env file."""
    if postgres_dsn and postgres_dsn.strip():
        return postgres_dsn.strip()

    file_values = dotenv_values(env_file) if env_file.is_file() else {}
    configured_dsn = (
        os.environ.get("DATAPULSE_POSTGRES_DSN")
        or file_values.get("DATAPULSE_POSTGRES_DSN")
    )
    if configured_dsn and configured_dsn.strip():
        return configured_dsn.strip()

    settings: dict[str, str] = {}
    for key in _DB_SETTING_KEYS:
        value = os.environ.get(key) or file_values.get(key)
        if value:
            settings[key] = value
    if not settings:
        return None

    missing = [key for key in _DB_SETTING_KEYS if key not in settings]
    if missing:
        raise CheckConfigurationError(
            "PostgreSQL connection settings are incomplete; missing "
            + ", ".join(missing)
            + "."
        )

    try:
        port = int(settings["DB_PORT"] or "")
    except ValueError as exc:
        raise CheckConfigurationError(
            "DB_PORT must be an integer from 1 to 65535."
        ) from exc
    if not 1 <= port <= 65535:
        raise CheckConfigurationError("DB_PORT must be an integer from 1 to 65535.")

    from psycopg.conninfo import make_conninfo

    return make_conninfo(
        host=settings["DB_HOST"],
        dbname=settings["DB_NAME"],
        user=settings["DB_USER"],
        password=settings["DB_PASSWORD"],
        port=port,
    )
