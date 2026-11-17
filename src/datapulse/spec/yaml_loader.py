"""Load and validate YAML data-quality specifications."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from datapulse.spec.specifications import SuiteSpec


def load_suite(path: Path) -> SuiteSpec:
    """Load a YAML file and validate its suite specification."""
    # Isolate filesystem I/O errors so callers receive a uniform configuration boundary.
    try:
        raw_content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to read configuration file: {path}") from exc

    # Use safe_load to prevent arbitrary YAML object deserialization exploits.
    try:
        data: Any = yaml.safe_load(raw_content)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in configuration file: {path}") from exc

    # Guard against empty YAML files (which parse to None) or top-level lists/scalars.
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be a YAML mapping in {path}.")

    # Validate the entire object graph (SuiteSpec -> DatasetSpec + CheckSpec union)
    # in one compiled Pydantic V2 pass.
    try:
        return SuiteSpec.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Invalid suite specification in {path}:\n{exc}") from exc
