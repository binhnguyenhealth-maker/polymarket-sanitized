"""Contract test: PaperTradingEngine must read half_spread from strategy.

Per CLAUDE.md §Config Change Verification:
*"If a value appears in 2+ files, change ALL of them in the same commit."*

The value `half_spread = 0.03` previously existed in TWO places:
- `strategy_config.py:418` (StrategyConfig.half_spread)
- `paper_trading_engine.py:145` (constructor default)

This duplicate is a drift risk: a future commit could change one
default without the other. Prevent by making StrategyConfig the
source of truth and PaperTradingEngine default to None + read from
strategy.
"""
from __future__ import annotations

from pathlib import Path

from polybot.research.paper_trade_store import PaperTradeStore
from polybot.research.paper_trading_engine import PaperTradingEngine
from polybot.research.strategy_config import StrategyConfig


def test_engine_reads_half_spread_from_strategy(tmp_path: Path) -> None:
    """Default engine construction (no half_spread passed) reads from strategy."""
    strategy = StrategyConfig(half_spread=0.042)
    store = PaperTradeStore(tmp_path / "j.jsonl", tmp_path / "s.json")
    eng = PaperTradingEngine(store, strategy)
    assert eng.half_spread == 0.042, (
        f"engine.half_spread should come from strategy.half_spread=0.042; "
        f"got {eng.half_spread}"
    )


def test_engine_strategy_default_half_spreads_match(tmp_path: Path) -> None:
    """StrategyConfig default + engine default must agree.

    Previously both hard-coded 0.03. This test asserts that whatever the
    StrategyConfig default is, the engine uses it."""
    strategy = StrategyConfig()
    store = PaperTradeStore(tmp_path / "j.jsonl", tmp_path / "s.json")
    eng = PaperTradingEngine(store, strategy)
    assert eng.half_spread == strategy.half_spread, (
        f"engine default {eng.half_spread} must match strategy default "
        f"{strategy.half_spread}"
    )


def test_engine_explicit_half_spread_overrides(tmp_path: Path) -> None:
    """Explicit construction still works (for test fixtures that set it)."""
    strategy = StrategyConfig(half_spread=0.042)
    store = PaperTradeStore(tmp_path / "j.jsonl", tmp_path / "s.json")
    eng = PaperTradingEngine(store, strategy, half_spread=0.01)
    assert eng.half_spread == 0.01, (
        f"explicit half_spread=0.01 should override; got {eng.half_spread}"
    )


def test_strategy_half_spread_exists() -> None:
    """Contract lock: StrategyConfig must expose a `half_spread` attribute.
    If this is ever renamed/removed, the engine fallback breaks."""
    s = StrategyConfig()
    assert hasattr(s, "half_spread"), "StrategyConfig must expose half_spread"
    assert isinstance(s.half_spread, (int, float)), (
        f"StrategyConfig.half_spread must be numeric; got {type(s.half_spread)}"
    )
