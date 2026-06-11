from __future__ import annotations

import asyncio

from hyperliquid_mm.config.settings import AppConfig, ExecutionConfig, RiskLimits, StrategyConfig
from hyperliquid_mm.data.schemas import MarketFeatures
from hyperliquid_mm.execution.hyperliquid_executor import HyperliquidExecutor, LiveTradingDisabled
from hyperliquid_mm.risk.risk_engine import RiskEngine
from hyperliquid_mm.strategy.quoting_engine import QuotingEngine


def _features(**overrides) -> MarketFeatures:
    data = {
        "timestamp_ms": 1_000,
        "coin": "ETH",
        "best_bid": 4_999.0,
        "best_ask": 5_001.0,
        "mid": 5_000.0,
        "spread": 2.0,
        "spread_bps": 4.0,
        "bid_depth_notional": 100_000.0,
        "ask_depth_notional": 100_000.0,
        "depth_notional": 200_000.0,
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


def test_risk_allows_healthy_quote(tmp_path) -> None:
    limits = RiskLimits()
    features = _features()
    quote = QuotingEngine(StrategyConfig(), limits).generate(features)
    engine = RiskEngine(limits, kill_switch_file=str(tmp_path / "KILL_SWITCH"))

    check = engine.evaluate(features=features, quote=quote, daily_pnl=0.0, drawdown=0.0, at_ms=1_100)

    assert check.allowed
    assert check.reasons == []


def test_risk_blocks_stale_data_and_thin_depth(tmp_path) -> None:
    limits = RiskLimits(max_stale_data_ms=500, min_depth_notional=250_000.0)
    features = _features(depth_notional=100_000.0, book_received_at_ms=1_000)
    quote = QuotingEngine(StrategyConfig(), limits).generate(features)
    engine = RiskEngine(limits, kill_switch_file=str(tmp_path / "KILL_SWITCH"))

    check = engine.evaluate(features=features, quote=quote, daily_pnl=0.0, drawdown=0.0, at_ms=2_000)

    assert not check.allowed
    assert "stale_market_data" in check.reasons
    assert "insufficient_depth" in check.reasons


def test_risk_blocks_kill_switch_file(tmp_path) -> None:
    kill_switch = tmp_path / "KILL_SWITCH"
    kill_switch.write_text("stop\n", encoding="utf-8")
    limits = RiskLimits()
    features = _features()
    quote = QuotingEngine(StrategyConfig(), limits).generate(features)
    engine = RiskEngine(limits, kill_switch_file=str(kill_switch))

    check = engine.evaluate(features=features, quote=quote, daily_pnl=0.0, drawdown=0.0, at_ms=1_100)

    assert not check.allowed
    assert "kill_switch_active" in check.reasons


def test_live_executor_requires_env_and_config_gate() -> None:
    config = AppConfig(execution=ExecutionConfig(mode="live", enable_live_trading=True))
    executor = HyperliquidExecutor(config)
    quote = QuotingEngine(StrategyConfig(), RiskLimits()).generate(_features())

    try:
        asyncio.run(executor.place_quotes(quote))
    except LiveTradingDisabled:
        pass
    else:
        raise AssertionError("live executor should require ENABLE_LIVE_TRADING=true")
