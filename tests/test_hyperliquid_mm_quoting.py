from __future__ import annotations

from hyperliquid_mm.config.settings import RiskLimits, StrategyConfig
from hyperliquid_mm.data.schemas import MarketFeatures
from hyperliquid_mm.strategy.quoting_engine import QuotingEngine


def _features(**overrides) -> MarketFeatures:
    data = {
        "timestamp_ms": 1_000,
        "coin": "BTC",
        "best_bid": 99_990.0,
        "best_ask": 100_010.0,
        "mid": 100_000.0,
        "spread": 20.0,
        "spread_bps": 2.0,
        "bid_depth_notional": 1_000_000.0,
        "ask_depth_notional": 1_000_000.0,
        "depth_notional": 2_000_000.0,
        "orderbook_imbalance": 0.0,
        "recent_trade_imbalance": 0.0,
        "volatility_bps": 0.0,
        "funding": 0.0,
        "open_interest": 1_000_000.0,
        "current_inventory": 0.0,
        "current_inventory_notional": 0.0,
        "book_received_at_ms": 1_000,
    }
    data.update(overrides)
    return MarketFeatures(**data)


def test_quote_generation_produces_two_sided_non_crossing_quotes() -> None:
    engine = QuotingEngine(StrategyConfig(), RiskLimits())

    quote = engine.generate(_features())

    assert quote.bid_quote < 100_000.0
    assert quote.ask_quote > 100_000.0
    assert quote.bid_quote < quote.ask_quote
    assert quote.quote_notional == 50.0


def test_positive_inventory_shifts_bid_and_ask_lower() -> None:
    engine = QuotingEngine(StrategyConfig(), RiskLimits(max_position_notional=1_000.0))

    flat = engine.generate(_features())
    long_inventory = engine.generate(
        _features(current_inventory=0.005, current_inventory_notional=500.0)
    )

    assert long_inventory.bid_quote < flat.bid_quote
    assert long_inventory.ask_quote < flat.ask_quote
    assert long_inventory.inventory_skew_bps > 0.0


def test_volatility_widens_quotes_and_reduces_size() -> None:
    engine = QuotingEngine(StrategyConfig(), RiskLimits())

    calm = engine.generate(_features(volatility_bps=0.0))
    volatile = engine.generate(_features(volatility_bps=20.0))

    assert volatile.quote_width_bps > calm.quote_width_bps
    assert volatile.quote_notional < calm.quote_notional
