"""Unit tests for non-negative integer and row-bound validation utilities.

Verifies:
    - Acceptance of valid non-negative integers and boundary values.
    - Rejection of negative integers with descriptive error messages.
    - Strict integer type enforcement, including boolean exclusion.
    - Keyword-only argument enforcement for field identification.
    - Acceptance of optional and unbounded row-limit combinations.
    - Rejection of inverted minimum and maximum row bounds.
    - Validation error messages for invalid bound types and values.
    - Deterministic validation precedence across multiple invalid inputs.
"""

from __future__ import annotations

import pytest

from datapulse.core.check_validation import (
    validate_non_negative_int,
    validate_row_bounds,
)

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring
# pylint: disable=missing-class-docstring,redefined-outer-name
# ruff: noqa: D101, D102, D103, D107, D105


# ---------------------------------------------------------------------------
# validate_non_negative_int: valid inputs & boundaries
# ---------------------------------------------------------------------------
class TestValidateNonNegativeIntValidAndBoundaries:
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(0, id="zero_boundary"),
            pytest.param(1, id="positive_one"),
            pytest.param(100, id="moderate_int"),
            pytest.param(10**18, id="large_int"),
        ],
    )
    def test_accepts_non_negative_integers(self, value: int) -> None:
        result = validate_non_negative_int(value, field_name="min_rows")
        assert result == value
        assert type(result) is int

    def test_requires_keyword_only_field_name(self) -> None:
        with pytest.raises(TypeError):
            validate_non_negative_int(1, "min_rows")  # type: ignore[misc]


# ---------------------------------------------------------------------------
# validate_non_negative_int: negative integers & error messages
# ---------------------------------------------------------------------------
class TestValidateNonNegativeIntNegative:
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(-1, id="minus_one_boundary"),
            pytest.param(-2, id="negative_two"),
            pytest.param(-(10**18), id="large_negative_int"),
        ],
    )
    def test_rejects_negative_integers_with_message(self, value: int) -> None:
        with pytest.raises(ValueError, match=r"^max_rows must be non-negative\.$"):
            validate_non_negative_int(value, field_name="max_rows")


# ---------------------------------------------------------------------------
# validate_non_negative_int: type enforcement & error messages
# ---------------------------------------------------------------------------
class TestValidateNonNegativeIntTypes:
    @pytest.mark.parametrize(
        ("value", "expected_type_name"),
        [
            pytest.param(True, "bool", id="bool_true_not_treated_as_one"),
            pytest.param(False, "bool", id="bool_false_not_treated_as_zero"),
            pytest.param(None, "NoneType", id="none"),
            pytest.param("0", "str", id="numeric_string_zero"),
            pytest.param("5", "str", id="numeric_string_five"),
            pytest.param(0.0, "float", id="float_zero"),
            pytest.param(1.5, "float", id="float_non_int"),
            pytest.param([1], "list", id="list"),
            pytest.param({"v": 1}, "dict", id="dict"),
        ],
    )
    def test_rejects_non_int_and_bool_with_exact_message(
        self, value: object, expected_type_name: str
    ) -> None:
        expected_msg = rf"^row_count must be an integer, got {expected_type_name}\.$"
        with pytest.raises(ValueError, match=expected_msg):
            validate_non_negative_int(value, field_name="row_count")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# validate_row_bounds: optional bound combinations, boundaries & ordering
# ---------------------------------------------------------------------------
class TestValidateRowBoundsCombinationsAndOrdering:
    @pytest.mark.parametrize(
        ("min_rows", "max_rows"),
        [
            pytest.param(None, None, id="both_none_unbounded"),
            pytest.param(0, None, id="min_zero_max_none"),
            pytest.param(5, None, id="min_positive_max_none"),
            pytest.param(None, 0, id="min_none_max_zero"),
            pytest.param(None, 10, id="min_none_max_positive"),
            pytest.param(0, 0, id="equal_zero_boundary"),
            pytest.param(7, 7, id="equal_positive_boundary"),
            pytest.param(0, 1, id="adjacent_min_below_max"),
            pytest.param(3, 10, id="ordered_min_below_max"),
        ],
    )
    def test_accepts_valid_bound_combinations(
        self, min_rows: int | None, max_rows: int | None
    ) -> None:
        assert validate_row_bounds(min_rows, max_rows) is None

    @pytest.mark.parametrize(
        ("min_rows", "max_rows"),
        [
            pytest.param(1, 0, id="min_one_exceeds_max_zero"),
            pytest.param(10, 9, id="min_exceeds_max_by_one"),
            pytest.param(100, 5, id="min_well_above_max"),
        ],
    )
    def test_rejects_inverted_bounds_ordering(
        self, min_rows: int, max_rows: int
    ) -> None:
        with pytest.raises(ValueError, match=r"^min_rows cannot exceed max_rows\.$"):
            validate_row_bounds(min_rows, max_rows)


# ---------------------------------------------------------------------------
# validate_row_bounds: invalid bounds, type errors & validation precedence
# ---------------------------------------------------------------------------
class TestValidateRowBoundsInvalidAndPrecedence:
    @pytest.mark.parametrize(
        ("min_rows", "max_rows", "expected_pattern"),
        [
            # Negative bounds
            pytest.param(
                -1, None, r"^min_rows must be non-negative\.$", id="neg_min_only"
            ),
            pytest.param(
                None, -1, r"^max_rows must be non-negative\.$", id="neg_max_only"
            ),
            pytest.param(
                -1, 5, r"^min_rows must be non-negative\.$", id="neg_min_valid_max"
            ),
            pytest.param(
                0, -1, r"^max_rows must be non-negative\.$", id="valid_min_neg_max"
            ),
            # Type errors on min_rows / max_rows
            pytest.param(
                True, 5, r"^min_rows must be an integer, got bool\.$", id="bool_min"
            ),
            pytest.param(
                0, False, r"^max_rows must be an integer, got bool\.$", id="bool_max"
            ),
            pytest.param(
                "1", 5, r"^min_rows must be an integer, got str\.$", id="str_min"
            ),
            pytest.param(
                0, 2.5, r"^max_rows must be an integer, got float\.$", id="float_max"
            ),
            # Precedence: min_rows checked before max_rows
            pytest.param(
                -1,
                -2,
                r"^min_rows must be non-negative\.$",
                id="precedence_neg_min_over_neg_max",
            ),
            pytest.param(
                True,
                -1,
                r"^min_rows must be an integer, got bool\.$",
                id="precedence_type_min_over_neg_max",
            ),
            pytest.param(
                -1,
                "bad",
                r"^min_rows must be non-negative\.$",
                id="precedence_neg_min_over_type_max",
            ),
            # Precedence: individual bound validation before ordering check
            pytest.param(
                -5,
                -10,
                r"^min_rows must be non-negative\.$",
                id="precedence_neg_min_over_ordering",
            ),
            pytest.param(
                5,
                -1,
                r"^max_rows must be non-negative\.$",
                id="precedence_neg_max_over_ordering",
            ),
            pytest.param(
                True,
                0,
                r"^min_rows must be an integer, got bool\.$",
                id="precedence_type_min_over_ordering",
            ),
            pytest.param(
                5,
                False,
                r"^max_rows must be an integer, got bool\.$",
                id="precedence_type_max_over_ordering",
            ),
        ],
    )
    def test_invalid_bounds_and_precedence(
        self,
        min_rows: object,
        max_rows: object,
        expected_pattern: str,
    ) -> None:
        with pytest.raises(ValueError, match=expected_pattern):
            validate_row_bounds(min_rows, max_rows)  # type: ignore[arg-type]
