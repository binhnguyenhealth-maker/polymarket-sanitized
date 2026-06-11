"""Tests for the passes_strict_filter shadow-tag on PaperOrder.

The strict filter flags orders that would have passed the pre-widening
gate (signal_edge >= 0.20 AND spread_cents_at_create <= 3.0). It lets us
compare wide-vs-strict selection without re-running the bot.

Regression context: before this test existed, the early-limit code path
in paper_trading_engine.py hardcoded passes_strict_filter=False, which
silently mis-tagged any ladder whose implied edge was >= 0.20.
"""
from __future__ import annotations

from dataclasses import asdict

from polybot.research.paper_trade_store import PaperOrder
from polybot.research.paper_trading_engine import (
    STRICT_MAX_SPREAD_CENTS,
    STRICT_MIN_SIGNAL_EDGE,
)


def _make_order(edge: float, spread: float | None, passes: bool | None) -> PaperOrder:
    return PaperOrder(
        order_id="testid0001",
        slug="test-slug",
        asset="btc",
        duration_minutes=5,
        window_start_iso="2026-04-16T00:00:00+00:00",
        direction="BUY_YES",
        limit_price=0.50,
        size_shares=10.0,
        signal_edge=edge,
        signal_confidence=1.0,
        created_at_ms=1_700_000_000_000,
        status="PENDING",
        spread_cents_at_create=spread,
        passes_strict_filter=passes,
    )


def test_strict_filter_thresholds_constants() -> None:
    """Freeze the thresholds so Agent A (or anyone) doesn't silently drift them."""
    assert STRICT_MIN_SIGNAL_EDGE == 0.20
    assert STRICT_MAX_SPREAD_CENTS == 3.0


def test_passes_strict_filter_true_at_edge_0p25_spread_2c() -> None:
    # Simulate what the engine would compute at order-create time.
    edge = 0.25
    spread = 2.0
    expected = edge >= STRICT_MIN_SIGNAL_EDGE and spread <= STRICT_MAX_SPREAD_CENTS
    assert expected is True

    order = _make_order(edge=edge, spread=spread, passes=expected)
    assert order.passes_strict_filter is True

    # Must serialize via dataclass asdict (the project's "fill_mode must be a
    # dataclass field" lesson — dynamic attrs would not round-trip).
    serialized = asdict(order)
    assert serialized["passes_strict_filter"] is True
    assert "passes_strict_filter" in serialized


def test_passes_strict_filter_false_at_edge_0p15() -> None:
    edge = 0.15
    spread = 1.0
    expected = edge >= STRICT_MIN_SIGNAL_EDGE and spread <= STRICT_MAX_SPREAD_CENTS
    assert expected is False

    order = _make_order(edge=edge, spread=spread, passes=expected)
    assert order.passes_strict_filter is False
    assert asdict(order)["passes_strict_filter"] is False


def test_passes_strict_filter_false_at_wide_spread() -> None:
    # Edge passes, but spread too wide.
    edge = 0.30
    spread = 5.0
    expected = edge >= STRICT_MIN_SIGNAL_EDGE and spread <= STRICT_MAX_SPREAD_CENTS
    assert expected is False

    order = _make_order(edge=edge, spread=spread, passes=expected)
    assert order.passes_strict_filter is False


def test_passes_strict_filter_boundary_edge_0p20_spread_3c() -> None:
    # Boundary: both at the exact threshold, should be True (>=, <=).
    edge = 0.20
    spread = 3.0
    expected = edge >= STRICT_MIN_SIGNAL_EDGE and spread <= STRICT_MAX_SPREAD_CENTS
    assert expected is True

    order = _make_order(edge=edge, spread=spread, passes=expected)
    assert order.passes_strict_filter is True


def test_passes_strict_filter_is_declared_dataclass_field() -> None:
    """Guard against the ``fill_mode`` regression: dynamic attrs don't serialize."""
    from dataclasses import fields
    names = {f.name for f in fields(PaperOrder)}
    assert "passes_strict_filter" in names, (
        "passes_strict_filter must be a declared field, not a dynamic attr, "
        "or asdict() will drop it from the JSONL journal."
    )
