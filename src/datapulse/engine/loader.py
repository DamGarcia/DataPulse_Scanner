"""
DataPulse Data Access and Ingestion Loader Layer.

Architectural Role:
Provides the ingestion abstraction used by DataPulse workflows to retrieve
tabular datasets from heterogeneous storage systems.

The module follows a Ports and Adapters (Hexagonal Architecture) approach:

- Dataset specifications define declarative ingestion contracts.
- Loader implementations encapsulate source-specific access concerns.
- A registry resolves specifications to concrete adapters.
- Callers interact exclusively through domain contracts and DataFrames.

Design Considerations:
- Storage technologies should remain interchangeable.
- Validation and projection logic should be centralized.
- Query construction must prevent SQL injection.
- Loaders should expose a consistent exception model regardless of source.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Type,
    Union,
    runtime_checkable,
)

import pandas as pd
from pydantic import BaseModel, Field

logger = logging.getLogger("datapulse.engine.loader")


# ============================================================================
# Dataset Specifications
# ============================================================================

class BaseDatasetSpec(BaseModel):
    """
    Base contract describing a tabular dataset.

    Specifications define what should be loaded without exposing
    storage-specific implementation details to consumers.
    """

    name: str = Field(
        ...,
        description="Logical dataset identifier.",
    )

    sample_size: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional maximum number of rows to ingest.",
    )

    columns: Optional[List[str]] = Field(
        default=None,
        description="Optional projection applied after ingestion.",
    )


class CsvDatasetSpec(BaseDatasetSpec):
    """
    Declarative specification for delimited text datasets.
    """

    path: Union[str, Path] = Field(
        ...,
        description="Filesystem path to the source file.",
    )

    delimiter: str = Field(
        default=",",
        description="Field delimiter.",
    )

    header: Optional[int] = Field(
        default=0,
        description="Header row index.",
    )

    encoding: str = Field(
        default="utf-8",
        description="Text encoding.",
    )

    datatype_map: Optional[Dict[str, str]] = Field(
        default=None,
        description="Optional pandas dtype mapping.",
    )

    skip_blank_lines: bool = Field(
        default=True,
        description="Whether blank rows should be ignored.",
    )


class DatabricksFilter(BaseModel):
    """
    Structured query predicate.

    Values are always supplied through parameter binding.
    Column identifiers are validated before SQL generation.
    """

    column: str

    operator: Literal[
        "=",
        "!=",
        ">",
        ">=",
        "<",
        "<=",
        "LIKE",
        "IN",
    ]

    value: Any


class DatabricksDatasetSpec(BaseDatasetSpec):
    """
    Declarative specification for Databricks Unity Catalog datasets.

    Raw SQL predicates are intentionally not supported. Structured filters
    allow safe parameterized query generation.
    """

    catalog: str = Field(
        ...,
        description="Unity Catalog name.",
    )

    schema_name: str = Field(
        ...,
        alias="schema",
        description="Schema/database name.",
    )

    table_name: str = Field(
        ...,
        description="Table or view name.",
    )

    filters: List[DatabricksFilter] = Field(
        default_factory=list,
        description="Server-side filter predicates.",
    )


# ============================================================================
# Domain Exceptions
# ============================================================================

class DataLoaderError(Exception):
    """
    Base exception for ingestion failures.
    """


class DatasetNotFoundError(DataLoaderError):
    """
    Raised when a dataset resource cannot be located.
    """


class DatasetSchemaError(DataLoaderError):
    """
    Raised when loaded data violates the declared contract.
    """


# ============================================================================
# Loader Contracts
# ============================================================================

@runtime_checkable
class DatasetLoaderProtocol(Protocol):
    """
    Contract implemented by all dataset loaders.
    """

    def load(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        """
        Load a dataset into memory.

        Returns:
            Loaded pandas DataFrame.
        """
        ...


class BaseDatasetLoader(ABC):
    """
    Template base class for ingestion adapters.

    Child implementations focus exclusively on source retrieval.
    Validation, projection, and post-processing remain centralized.
    """

    @abstractmethod
    def fetch_dataframe(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        """
        Retrieve source data.

        Returns:
            Raw DataFrame from the source system.
        """

    def load(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        """
        Execute the standard ingestion workflow.

        Responsibilities:
        - Retrieve source data.
        - Validate projections.
        - Enforce defensive sampling.
        - Emit operational telemetry.

        Returns:
            Validated DataFrame.
        """

        logger.info("Loading dataset '%s'.", spec.name)

        df = self.fetch_dataframe(spec)

        if spec.columns:
            missing_columns = [
                column
                for column in spec.columns
                if column not in df.columns
            ]

            if missing_columns:
                raise DatasetSchemaError(
                    f"Dataset '{spec.name}' is missing required columns: "
                    f"{missing_columns}"
                )

            df = df[spec.columns]

        # Sampling may already be applied by the underlying source.
        # This safeguard guarantees consistent behavior across loaders.
        if spec.sample_size is not None and len(df) > spec.sample_size:
            df = df.iloc[: spec.sample_size]

        logger.info(
            "Dataset '%s' loaded successfully (%s rows, %s columns).",
            spec.name,
            len(df),
            len(df.columns),
        )

        return df


# ============================================================================
# SQL Safety Utilities
# ============================================================================

_IDENTIFIER_PATTERN = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*$"
)


def validate_identifier(value: str, field_name: str) -> str:
    """
    Validate a SQL identifier.

    Most SQL drivers support parameter binding only for values,
    not for catalog, schema, table, or column names. Those
    identifiers must therefore be validated before interpolation.

    Args:
        value: Identifier to validate.
        field_name: Logical identifier category.

    Returns:
        Validated identifier.

    Raises:
        DataLoaderError:
            When the identifier contains unsupported characters.
    """

    if not _IDENTIFIER_PATTERN.fullmatch(value):
        raise DataLoaderError(
            f"Invalid SQL identifier supplied for '{field_name}'."
        )

    return value


# ============================================================================
# CSV Adapter
# ============================================================================


class CsvDatasetLoader(BaseDatasetLoader):
    """
    Loads datasets from delimited text files.

    This adapter intentionally limits itself to filesystem-based
    ingestion. Remote object storage integration should be implemented
    through a dedicated adapter.
    """

    def fetch_dataframe(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        if not isinstance(spec, CsvDatasetSpec):
            raise TypeError(
                f"CsvDatasetLoader expects CsvDatasetSpec, "
                f"received {type(spec)}"
            )

        path = Path(spec.path)

        if not path.is_file():
            raise DatasetNotFoundError(
                f"Dataset '{spec.name}' could not be located."
            )

        try:
            return pd.read_csv(
                filepath_or_buffer=path,
                delimiter=spec.delimiter,
                header=spec.header,
                encoding=spec.encoding,
                dtype=spec.datatype_map,
                nrows=spec.sample_size,
                skip_blank_lines=spec.skip_blank_lines,
                low_memory=False,
            )

        except UnicodeDecodeError as exc:
            raise DataLoaderError(
                f"Unable to decode dataset '{spec.name}'."
            ) from exc

        except Exception as exc:
            raise DataLoaderError(
                f"Failed to load dataset '{spec.name}'."
            ) from exc


# ============================================================================
# Databricks Adapter
# ============================================================================


class DatabricksDatasetLoader(BaseDatasetLoader):
    """
    Loads datasets from Databricks Unity Catalog tables.

    Dependencies:
        - Injected Databricks SQL connection provider.

    Security:
        - Catalog, schema, table, and column identifiers are validated.
        - Filter values are supplied via parameter binding.
        - Raw SQL predicates are not accepted.
    """

    def __init__(self, connection_provider: Optional[Any] = None) -> None:
        self.connection_provider = connection_provider

    def _build_query(
        self,
        spec: DatabricksDatasetSpec,
    ) -> Tuple[str, List[Any]]:
        """
        Build a parameterized SQL statement.

        Returns:
            Tuple containing:
            - SQL text
            - Bound parameter values
        """

        catalog = validate_identifier(
            spec.catalog,
            "catalog",
        )

        schema = validate_identifier(
            spec.schema_name,
            "schema",
        )

        table = validate_identifier(
            spec.table_name,
            "table",
        )

        query = (
            f"SELECT * "
            f"FROM {catalog}.{schema}.{table}"
        )

        parameters: List[Any] = []

        if spec.filters:
            predicates: List[str] = []

            for filter_spec in spec.filters:
                column = validate_identifier(
                    filter_spec.column,
                    "column",
                )

                if filter_spec.operator == "IN":
                    values = list(filter_spec.value)

                    if not values:
                        raise DataLoaderError(
                            "IN filter cannot contain an empty value set."
                        )

                    placeholders = ", ".join(
                        ["?"] * len(values)
                    )

                    predicates.append(
                        f"{column} IN ({placeholders})"
                    )

                    parameters.extend(values)

                else:
                    predicates.append(
                        f"{column} {filter_spec.operator} ?"
                    )

                    parameters.append(filter_spec.value)

            query += " WHERE " + " AND ".join(predicates)

        if spec.sample_size is not None:
            query += f" LIMIT {int(spec.sample_size)}"

        return query, parameters

    def fetch_dataframe(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        if not isinstance(spec, DatabricksDatasetSpec):
            raise TypeError(
                "DatabricksDatasetLoader requires "
                "DatabricksDatasetSpec."
            )

        if self.connection_provider is None:
            raise DataLoaderError(
                "Databricks connection provider is not configured."
            )

        query, parameters = self._build_query(spec)

        logger.info(
            "Executing Databricks extraction for dataset '%s'.",
            spec.name,
        )

        logger.debug(
            "Generated parameterized query with %s bound values.",
            len(parameters),
        )

        try:
            with self.connection_provider.cursor() as cursor:
                cursor.execute(query, parameters)
                return cursor.fetchall_arrow().to_pandas()

        except Exception as exc:
            raise DataLoaderError(
                f"Failed to load dataset '{spec.name}'."
            ) from exc


# ============================================================================
# Loader Registry
# ============================================================================


class LoaderRegistry:
    """
    Registry mapping dataset specifications to loader implementations.

    This indirection allows new ingestion backends to be added without
    modifying workflow code.
    """

    _registry: Dict[
        Type[BaseDatasetSpec],
        Type[BaseDatasetLoader],
    ] = {}

    @classmethod
    def register(
        cls,
        spec_type: Type[BaseDatasetSpec],
        loader_type: Type[BaseDatasetLoader],
    ) -> None:
        """
        Register a specification-to-loader mapping.
        """
        cls._registry[spec_type] = loader_type

    @classmethod
    def get_loader(
        cls,
        spec: BaseDatasetSpec,
        **loader_kwargs: Any,
    ) -> BaseDatasetLoader:
        """
        Resolve a loader implementation for a specification.

        Supports subclass matching to allow extension of existing
        specification hierarchies.
        """

        for spec_type, loader_type in cls._registry.items():
            if isinstance(spec, spec_type):
                return loader_type(**loader_kwargs)

        raise ValueError(
            f"No loader registered for specification type "
            f"{type(spec).__name__}"
        )


LoaderRegistry.register(
    CsvDatasetSpec,
    CsvDatasetLoader,
)

LoaderRegistry.register(
    DatabricksDatasetSpec,
    DatabricksDatasetLoader,
)


def load_dataset(
    spec: BaseDatasetSpec,
    **loader_kwargs: Any,
) -> pd.DataFrame:
    """
    Load a dataset using the adapter registered for the supplied
    specification type.

    Args:
        spec: Dataset contract.
        loader_kwargs: Optional adapter construction arguments.

    Returns:
        Validated pandas DataFrame.

    Raises:
        DataLoaderError:
            When ingestion fails.

        DatasetSchemaError:
            When projected columns do not exist.
    """

    loader = LoaderRegistry.get_loader(
        spec,
        **loader_kwargs,
    )

    return loader.load(spec)