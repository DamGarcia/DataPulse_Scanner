from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).parents[3]


@pytest.mark.parametrize(
    ("suite_content", "expected_exit_code"),
    [
        (
            "name: example\n"
            "dataset:\n"
            "  kind: csv\n"
            "  name: data\n"
            "  path: missing.csv\n"
            "  header: true\n"
            "checks:\n"
            "  - name: row_count\n"
            "    type: row_count\n",
            0,
        ),
        ("name: [\n", 2),
    ],
)
def test_python_module_entrypoint_returns_contract_exit_code(
    suite_content: str,
    expected_exit_code: int,
    tmp_path: Path,
) -> None:
    suite_path = tmp_path / "suite.yml"
    suite_path.write_text(suite_content, encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            [str(_REPO_ROOT / "src"), env.get("PYTHONPATH")],
        )
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "datapulse",
            "run",
            str(suite_path),
            "--dry-run",
        ],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == expected_exit_code, result.stdout + result.stderr
