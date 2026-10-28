"""
DataPulse Data Access and Ingestion Loader Layer.

Provides ports and adapters for abstracting dataset ingestion from physical storage.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Type, Union, runtime_checkable

import pandas as pd
from pydantic import BaseModel, Field

logger = logging.getLogger("datapulse.engine.loader")


# ============================================================================
# 1. Dataset Specification Schemas (Declarative Contracts)
# ============================================================================

class BaseDatasetSpec(BaseModel):
    """Base declarative contract for identifying a tabular dataset."""
    name: str = Field(..., description="Unique logical identifier for the dataset.")
    sample_size: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional limit on maximum number of records to ingest for evaluation.",
    )
    columns: Optional[List[str]] = Field(
        default=None,
        description="Explicit column subset to project. If None, all columns are loaded.",
    )


class CsvDatasetSpec(BaseDatasetSpec):
    """Declarative specification for delimited text files."""
    path: Union[str, Path] = Field(..., description="Physical path or URI to the CSV file.")
    delimiter: str = Field(default=",", description="Field delimiter character.")
    header: Optional[int] = Field(default=0, description="Row index to use as column headers.")
    encoding: str = Field(default="utf-8", description="File text encoding (e.g., utf-8, latin1).")
    dtype_map: Optional[Dict[str, str]] = Field(
        default=None,
        description="Explicit mapping of column names to target pandas/numpy dtypes.",
    )
    skip_blank_lines: bool = Field(default=True, description="Skip completely empty rows.")


class DatabricksDatasetSpec(BaseDatasetSpec):
    """Declarative specification for Databricks Unity Catalog / SQL Tables."""
    catalog: str = Field(..., description="Databricks Unity Catalog name.")
    schema_name: str = Field(..., alias="schema", description="Schema/database name.")
    table_name: str = Field(..., description="Table or view name.")
    where_clause: Optional[str] = Field(
        default=None,
        description="SQL predicate filter applied server-side before extraction.",
    )


# ============================================================================
# 2. Domain Exceptions
# ============================================================================

class DataLoaderError(Exception):
    """Base exception for all ingestion and data-loading failures."""
    pass


class DatasetNotFoundError(DataLoaderError):
    """Raised when the specified file path, table, or resource cannot be resolved."""
    pass


class DatasetSchemaError(DataLoaderError):
    """Raised when columns specified in the contract are absent in the ingested source."""
    pass


# ============================================================================
# 3. Ports & Protocol Definitions
# ============================================================================

@runtime_checkable
class DatasetLoaderProtocol(Protocol):
    """
    Structural Port for all DataPulse dataset loaders.
    
    Any compliant loader must implement `load` accepting a dataset specification
    and yielding an in-memory Pandas DataFrame.
    """

    def load(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        """Load and return an in-memory Pandas DataFrame."""
        ...


class BaseDatasetLoader(ABC):
    """
    Abstract base class providing standard validation hooks, audit logging,
    and column projections for concrete loaders.
    """

    @abstractmethod
    def fetch_dataframe(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        """Source-specific extraction logic to be overridden by child adapters."""
        raise NotImplementedError

    def load(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        """
        Template method executing extraction, column projection verification,
        and sanitization.
        """
        logger.info(f"Initiating load for dataset: {spec.name}")
        df = self.fetch_dataframe(spec)

        # Validate that requested projected columns actually exist
        if spec.columns:
            missing = [col for col in spec.columns if col not in df.columns]
            if missing:
                raise DatasetSchemaError(
                    f"Dataset '{spec.name}' is missing requested columns: {missing}. "
                    f"Available columns: {list(df.columns)}"
                )
            df = df[spec.columns]

        # Apply sample size constraint if specified and not already applied at IO layer
        if spec.sample_size is not None and len(df) > spec.sample_size:
            logger.debug(f"Truncating dataset '{spec.name}' to sample size {spec.sample_size}")
            df = df.iloc[: spec.sample_size]

        logger.info(
            f"Successfully loaded dataset '{spec.name}' with {len(df)} rows and {len(df.columns)} columns."
        )
        return df


# ============================================================================
# 4. Concrete Adapters
# ============================================================================

class CsvDatasetLoader(BaseDatasetLoader):
    """
    Adapter responsible for loading and parsing delimited local and remote files.
    Decouples evaluators from POSIX paths, encoding nuances, and chunking.
    """

    def fetch_dataframe(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        if not isinstance(spec, CsvDatasetSpec):
            raise TypeError(f"CsvDatasetLoader expects CsvDatasetSpec, received: {type(spec)}")

        path = Path(spec.path)
        if not path.is_file():
            raise DatasetNotFoundError(f"CSV file not found at path: {path.resolve()}")

        try:
            df = pd.read_csv(
                filepath_or_buffer=path,
                delimiter=spec.delimiter,
                header=spec.header,
                encoding=spec.encoding,
                dtype=spec.dtype_map,
                nrows=spec.sample_size,  # Push sampling limit down to parser level
                skip_blank_lines=spec.skip_blank_lines,
                low_memory=False,
            )
        except UnicodeDecodeError as err:
            raise DataLoaderError(
                f"Encoding failure while reading '{spec.name}' with encoding '{spec.encoding}': {err}"
            ) from err
        except Exception as err:
            raise DataLoaderError(
                f"Failed to parse CSV dataset '{spec.name}' from {path}: {err}"
            ) from err

        return df


class DatabricksDatasetLoader(BaseDatasetLoader):
    """
    Future-Proof Adapter: Prepares DataPulse for direct execution against
    Databricks SQL Warehouse / Unity Catalog endpoints.
    """

    def __init__(self, connection_provider: Optional[Any] = None) -> None:
        self.connection_provider = connection_provider

    def fetch_dataframe(self, spec: BaseDatasetSpec) -> pd.DataFrame:
        if not isinstance(spec, DatabricksDatasetSpec):
            raise TypeError(
                f"DatabricksDatasetLoader expects DatabricksDatasetSpec, received: {type(spec)}"
            )

        full_table_name = f"{spec.catalog}.{spec.schema_name}.{spec.table_name}"
        logger.info(f"Querying Databricks table: {full_table_name}")

        query = f"SELECT * FROM {full_table_name}"
        if spec.where_clause:
            query += f" WHERE {spec.where_clause}"
        if spec.sample_size is not None:
            query += f" LIMIT {spec.sample_size}"

        # Plug connection logic (e.g. databricks-sql-connector) here:
        if not self.connection_provider:
            raise NotImplementedError(
                "Databricks connection provider is not configured. "
                "Supply a valid SQL connection session to DatabricksDatasetLoader."
            )

        # Implementation skeleton:
        # with self.connection_provider.cursor() as cursor:
        #     cursor.execute(query)
        #     return cursor.fetchall_arrow().to_pandas()
        raise NotImplementedError("Direct Databricks SQL connectivity pending Phase 2 deployment.")


# ============================================================================
# 5. Loader Factory and Registry
# ============================================================================

class LoaderRegistry:
    """Registry coordinating dataset specifications with their respective adapters."""

    _registry: Dict[Type[BaseDatasetSpec], Type[BaseDatasetLoader]] = {}

    @classmethod
    def register(
        cls, spec_type: Type[BaseDatasetSpec], loader_type: Type[BaseDatasetLoader]
    ) -> None:
        cls._registry[spec_type] = loader_type

    @classmethod
    def get_loader(cls, spec: BaseDatasetSpec, **loader_kwargs: Any) -> BaseDatasetLoader:
        loader_cls = cls._registry.get(type(spec))
        if not loader_cls:
            raise ValueError(
                f"No loader registered for specification type: {type(spec).__name__}"
            )
        return loader_cls(**loader_kwargs)


# Register Phase 1 and Phase 2 adapters
LoaderRegistry.register(CsvDatasetSpec, CsvDatasetLoader)
LoaderRegistry.register(DatabricksDatasetSpec, DatabricksDatasetLoader)


def load_dataset(spec: BaseDatasetSpec, **loader_kwargs: Any) -> pd.DataFrame:
    """
    Convenience entry point for engine workflows:
    Resolves the appropriate loader and returns a validated pandas DataFrame.
    """
    loader = LoaderRegistry.get_loader(spec, **loader_kwargs)
    return loader.load(spec)
