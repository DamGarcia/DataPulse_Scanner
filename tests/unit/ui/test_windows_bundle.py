from __future__ import annotations

import pytest
from databricks.sql.thrift_api.TCLIService import ttypes

from datapulse.ui.windows_launcher import verify_bundle


def test_bundle_verification_exercises_databricks_session_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_write(_request: object, _protocol: object) -> None:
        raise RuntimeError("session serialization failed")

    monkeypatch.setattr(ttypes.TOpenSessionReq, "write", fail_write)

    with pytest.raises(RuntimeError, match="session serialization failed"):
        verify_bundle()
