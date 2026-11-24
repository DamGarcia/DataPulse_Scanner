from __future__ import annotations


def validate_non_negative_int(value: int, *, field_name: str) -> int:
    """Validate that an integer check parameter is non-negative."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{field_name} must be an integer, got {type(value).__name__}."
        )
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative.")
    return value


def validate_row_bounds(min_rows: int | None, max_rows: int | None) -> None:
    """Validate optional min_rows and max_rows bounds and their relative ordering."""
    if min_rows is not None:
        validate_non_negative_int(min_rows, field_name="min_rows")
    if max_rows is not None:
        validate_non_negative_int(max_rows, field_name="max_rows")
    if min_rows is not None and max_rows is not None and min_rows > max_rows:
        raise ValueError("min_rows cannot exceed max_rows.")
