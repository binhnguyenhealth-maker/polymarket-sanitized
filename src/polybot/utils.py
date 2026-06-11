"""Shared utilities for the polybot package.

Centralises helper functions that were previously duplicated across 15-19
files in the codebase (safe_float, utcnow, to_utc, clamp).
"""
from __future__ import annotations

from datetime import datetime, timezone


def safe_float(value: object, default: float = 0.0) -> float:
    """Convert *value* to float, returning *default* on failure."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def safe_int(value: object, default: int = 0) -> int:
    """Convert *value* to int, returning *default* on failure."""
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def utcnow() -> datetime:
    """Return the current UTC time as an aware datetime."""
    return datetime.now(timezone.utc)


def to_utc(value: datetime | None = None) -> datetime:
    """Normalise *value* to an aware UTC datetime.

    - ``None`` → current UTC time
    - Naive datetime → assumed UTC, made aware
    - Aware datetime → converted to UTC
    """
    if value is None:
        return utcnow()
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def clamp(value: float, low: float, high: float) -> float:
    """Clamp *value* to the inclusive range [*low*, *high*]."""
    return max(low, min(value, high))
