"""Guard the SQL identifier allow-list.

Identifiers are interpolated into SQL text (they cannot be bound as
parameters), so `validate_identifier` is the only barrier against injection.
These tests pin what passes and, more importantly, what must never pass.
"""

import pytest

from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.sql_utils import validate_identifier


@pytest.mark.parametrize(
    "identifier",
    [
        "customer",
        "customer_id",
        "_internal",
        "column123",
        "A1",
    ],
)
def test_accepts_valid_names(identifier):
    """Accept valid SQL identifiers without raising."""
    validate_identifier(identifier)


@pytest.mark.parametrize(
    "identifier",
    [
        " ",
        "customer name",
        "customer;DROP TABLE users",
        "customer--",
        "customer/*comment*/",
        '"customer"',
        "customer.name",
        "customer' OR '1'='1",
        "1customer",
        "customer-name",
        "café",
        "customer\n",
    ],
)
def test_rejects_invalid_names(identifier):
    """Reject invalid SQL identifiers with CheckConfigurationError."""
    with pytest.raises(CheckConfigurationError):
        validate_identifier(identifier)


def test_rejects_empty_string():
    """Reject empty SQL identifiers."""
    with pytest.raises(CheckConfigurationError, match="cannot be empty"):
        validate_identifier("")
