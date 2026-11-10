"""Load and validate YAML data-quality specifications."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from datapulse.core.services.config.specifications import SuiteSpec


def load_suite(path: Path) -> SuiteSpec:
    """Load a YAML file and validate its suite specification."""
    try:
        with path.open("r", encoding="utf-8") as file:
            data: Any = yaml.safe_load(file)
    except OSError as exc:
        raise ValueError(f"Unable to read configuration file: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in configuration file: {path}") from exc

    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a YAML mapping.")

    try:
        return SuiteSpec.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Invalid suite specification in {path}:\n{exc}") from exc
