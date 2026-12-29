"""Scanner profile models and profile-revision validation helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from datapulse.context.sources.databricks_source import DatabricksSqlWarehouseConfig
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.common import Identifier
from datapulse.spec.specifications import DatabricksDatasetSpec, DatabricksFilter

_VALID_ENVIRONMENTS = frozenset({"DEV", "TEST", "UAT", "PROD"})


class RelationProfile(BaseModel):
    """Name and fully qualified location of a Databricks relation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_name: Identifier
    catalog: Identifier
    schema_name: Identifier
    table_name: Identifier

    @property
    def qualified_name(self) -> str:
        """Return the catalog, schema, and table as a qualified name."""
        return f"{self.catalog}.{self.schema_name}.{self.table_name}"

    def dataset_spec(
        self,
        *,
        filters: tuple[DatabricksFilter, ...] = (),
    ) -> DatabricksDatasetSpec:
        """Build a Databricks dataset specification for this relation."""
        return DatabricksDatasetSpec(
            name=self.dataset_name,
            catalog=self.catalog,
            schema=self.schema_name,
            table_name=self.table_name,
            filters=filters,
        )


class EnvironmentProfile(BaseModel):
    """Target and comparison relations configured for an environment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: RelationProfile
    comparison: RelationProfile


class ScannerProfile(BaseModel):
    """Databricks connection and environment configuration for a scanner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    profile_name: Identifier
    server_hostname: str = Field(min_length=1)
    http_path: str = Field(min_length=1)
    environments: Mapping[str, EnvironmentProfile]

    @model_validator(mode="after")
    def _validate_connection_and_environments(self) -> ScannerProfile:
        """Validate required connection fields and supported environments."""
        if not str(self.server_hostname).strip() or not str(self.http_path).strip():
            raise ValueError(
                "Databricks server_hostname and http_path must be non-empty."
            )
        if not self.environments:
            raise ValueError("Scanner profile must define at least one environment.")
        invalid_environments = set(self.environments) - _VALID_ENVIRONMENTS
        if invalid_environments:
            raise ValueError(
                f"Scanner profile has unsupported environments: {sorted(invalid_environments)}."
            )
        return self

    def warehouse_config(self) -> DatabricksSqlWarehouseConfig:
        """Build the Databricks SQL warehouse connection configuration."""
        return DatabricksSqlWarehouseConfig(
            server_hostname=self.server_hostname,
            http_path=self.http_path,
        )


def load_scanner_profile(path: Path) -> tuple[ScannerProfile, str]:
    """Load a version-controlled profile and return its exact-content SHA-256."""
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise CheckConfigurationError(
            f"Unable to read scanner profile at '{path}': {exc}"
        ) from exc

    try:
        parsed = yaml.safe_load(content)
        if not isinstance(parsed, dict):
            raise CheckConfigurationError(
                "Scanner profile must contain a YAML mapping at its root."
            )
        profile = ScannerProfile.model_validate(parsed)
    except yaml.YAMLError as exc:
        raise CheckConfigurationError(
            f"Scanner profile at '{path}' is not valid YAML: {exc}"
        ) from exc
    except ValidationError as exc:
        raise CheckConfigurationError(
            f"Scanner profile at '{path}' does not match the profile schema: {exc}"
        ) from exc

    return profile, hashlib.sha256(content).hexdigest()


class ProfileRevisionReader(Protocol):
    """Read the centrally approved revision for a scanner profile."""

    def active_profile_sha256(self, profile_name: str) -> str | None:
        """Return the centrally approved hash for a profile, if one is active."""
        ...


def require_current_profile(
    profile_name: str,
    local_sha256: str,
    revision_reader: ProfileRevisionReader,
) -> None:
    """Fail closed unless the local profile exactly matches the active ledger revision."""
    active_sha256 = revision_reader.active_profile_sha256(profile_name)
    if active_sha256 is None:
        raise CheckConfigurationError(
            f"No active PostgreSQL profile revision is registered for '{profile_name}'."
        )
    if active_sha256 != local_sha256:
        raise CheckConfigurationError(
            f"Scanner profile '{profile_name}' is stale; update the local profile "
            "to the active PostgreSQL revision before running."
        )
