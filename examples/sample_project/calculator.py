"""Helper math functions for the sample project."""


def average(values: list[float]) -> float:
    """Compute the arithmetic mean of a non-empty list of numbers."""
    if not values:
        raise ValueError("Cannot compute average of an empty list.")
    return sum(values) / len(values)

