from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.ui.scanner_profile import load_scanner_profile, require_current_profile

_PROFILE = """\
profile_name: stability
server_hostname: workspace.example.com
http_path: /sql/1.0/warehouses/example
environments:
  DEV:
    target:
      dataset_name: stability_results
      catalog: analytics_dev
      schema_name: quality
      table_name: stability_results
    comparison:
      dataset_name: stability_result
      catalog: analytics_dev
      schema_name: quality
      table_name: stability_result
"""


class _RevisionReader:
    def __init__(self, active_hash: str | None) -> None:
        self.active_hash = active_hash

    def active_profile_sha256(self, _profile_name: str) -> str | None:
        return self.active_hash


def test_load_scanner_profile_returns_exact_file_hash(tmp_path: Path) -> None:
    path = tmp_path / "scanner-profile.yml"
    content = _PROFILE.encode("utf-8")
    path.write_bytes(content)

    profile, digest = load_scanner_profile(path)

    assert profile.profile_name == "stability"
    assert profile.environments["DEV"].target.qualified_name == (
        "analytics_dev.quality.stability_results"
    )
    assert profile.warehouse_config().server_hostname == "workspace.example.com"
    assert digest == hashlib.sha256(content).hexdigest()


def test_load_scanner_profile_rejects_missing_environment_relations(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scanner-profile.yml"
    path.write_text("profile_name: incomplete\n", encoding="utf-8")

    with pytest.raises(CheckConfigurationError, match="profile schema"):
        load_scanner_profile(path)


def test_require_current_profile_fails_when_revision_is_not_registered() -> None:
    with pytest.raises(CheckConfigurationError, match="No active PostgreSQL"):
        require_current_profile("stability", "a" * 64, _RevisionReader(None))


def test_require_current_profile_rejects_stale_profile() -> None:
    with pytest.raises(CheckConfigurationError, match="is stale"):
        require_current_profile("stability", "a" * 64, _RevisionReader("b" * 64))


def test_require_current_profile_accepts_active_revision() -> None:
    require_current_profile("stability", "a" * 64, _RevisionReader("a" * 64))
