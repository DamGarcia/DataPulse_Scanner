"""Unit tests for DuckDB dataset specification validation and sample-size constraints.

Verifies:
    - Enforcement of exactly one dataset target: table name or SQL query.
    - Rejection of dataset specifications with neither or both targets configured.
    - Default read-only behavior for valid table-based dataset specifications.
    - Rejection of zero, negative, boolean, non-integer, and excessively large sample sizes.
    - Acceptance of optional sample sizes represented by None.
    - Acceptance and preservation of valid positive sample-size values.
"""

import pytest
from pydantic import ValidationError

from datapulse.spec.specifications import DuckDBDatasetSpec, validate_sample_size


def test_spec_requires_exactly_one_target() -> None:
    """Test that DuckDBDatasetSpec requires exactly one of table_name or sql_query to be set."""
    # Neither target set
    with pytest.raises(ValidationError):
        DuckDBDatasetSpec(name="orders")
    # Both targets set
    with pytest.raises(ValidationError):
        DuckDBDatasetSpec(name="orders", table_name="t", sql_query="SELECT 1")


def test_valid_table_spec_defaults_to_read_only() -> None:
    """Test that a valid DuckDBDatasetSpec with only table_name set defaults to read_only=True."""
    spec = DuckDBDatasetSpec(name="orders", table_name="t")
    assert spec.read_only is True


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "10", 2_000_000])
def test_validate_sample_size_rejects_bad_values(bad: object) -> None:
    """Test that validate_sample_size raises ValueError for invalid sample sizes."""
    with pytest.raises(ValueError):
        validate_sample_size(bad)


def test_validate_sample_size_accepts_none_and_valid() -> None:
    """Test that validate_sample_size returns None for None and returns the value for valid sample sizes."""
    assert validate_sample_size(None) is None
    assert validate_sample_size(10) == 10
