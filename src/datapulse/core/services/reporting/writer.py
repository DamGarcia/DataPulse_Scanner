"""Persist check execution results to the project reporting directory."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

from datapulse.models.results import CheckResult


class ReportWriter:
    """Handles writing per-check status files to disk."""

    def __init__(self, reports_dir: Path | str) -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def write_check_status(
        self, result: CheckResult, suite_run_id: str | None = None
    ) -> Path:
        """Persist an individual check outcome to disk as JSON."""
        run_folder = self.reports_dir
        if suite_run_id:
            run_folder = self.reports_dir / suite_run_id
            run_folder.mkdir(parents=True, exist_ok=True)

        file_path = run_folder / f"{result.check_name}_status.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(mode="json"), f, indent=2)

        return file_path
