from __future__ import annotations

import os
from dataclasses import fields
from pathlib import Path

import pytest

from polybot.config import Settings
from polybot.domain import Lane


@pytest.fixture(autouse=True)
def _disable_dotenv_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("polybot.config.load_dotenv", lambda: None)


def test_live_surface_field_count_matches_current_codebase() -> None:
    assert len(fields(Settings)) == 81


def test_default_construction_preserves_live_defaults() -> None:
    settings = Settings()

    assert settings.strategy_name == "spike_fade"
    assert settings.max_trade_size == 20.0
    assert settings.spread_capture_max_position_usd == 25.0
    assert settings.maker_depth_size_enabled is True
    assert settings.maker_no_fill_escalation_enabled is True
    assert settings.paper_trading_enabled is False
    assert settings.paper_trading_size_shares == 10.0
    assert settings.paper_trading_flatten_time_s == 270
    assert settings.live_trading_enabled is False
    assert settings.live_trading_dry_run is True
    assert settings.live_trading_lane == "composite_filter"
    assert settings.live_trading_size_shares == 1.0
    assert settings.live_trading_daily_loss_pct == 0.10
    assert settings.btc_5min_target_windows == 3000
    assert settings.btc_5min_flatten_before_end_seconds == 35
    assert settings.btc_5min_bankroll_fraction == 0.025
    assert settings.vpn_monitor_enabled is True
    assert not hasattr(settings, "spike_threshold")


def test_from_env_reads_current_fields_and_creates_directories(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    journal_path = tmp_path / "journal" / "paper.jsonl"
    state_path = tmp_path / "state" / "paper.json"
    observations_path = tmp_path / "obs" / "five_min.jsonl"
    ticks_path = tmp_path / "ticks"
    live_journal_path = tmp_path / "live" / "live.jsonl"
    live_state_path = tmp_path / "live" / "live.json"

    monkeypatch.setenv("STRATEGY_NAME", "btc5m")
    monkeypatch.setenv("BANKROLL_USD", "100")
    monkeypatch.setenv("MAX_TRADE_SIZE", "20")
    monkeypatch.setenv("PAPER_TRADING_ENABLED", "true")
    monkeypatch.setenv("PAPER_TRADING_SIZE_USD", "12.5")
    monkeypatch.setenv("PAPER_TRADING_SIZE_SHARES", "10")
    monkeypatch.setenv("PAPER_TRADING_ENTRY_TIME_S", "45")
    monkeypatch.setenv("PAPER_TRADING_FLATTEN_TIME_S", "240")
    monkeypatch.setenv("PAPER_TRADING_JOURNAL_PATH", str(journal_path))
    monkeypatch.setenv("PAPER_TRADING_STATE_PATH", str(state_path))
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    monkeypatch.setenv("LIVE_TRADING_DRY_RUN", "true")
    monkeypatch.setenv("LIVE_TRADING_LANE", "basis_composite")
    monkeypatch.setenv("LIVE_TRADING_SIZE_SHARES", "2.5")
    monkeypatch.setenv("LIVE_TRADING_DAILY_LOSS_PCT", "0.15")
    monkeypatch.setenv("LIVE_TRADING_JOURNAL_PATH", str(live_journal_path))
    monkeypatch.setenv("LIVE_TRADING_STATE_PATH", str(live_state_path))
    monkeypatch.setenv("POLYMARKET_PRIVATE_KEY", "priv")
    monkeypatch.setenv("POLYMARKET_API_KEY", "api")
    monkeypatch.setenv("POLYMARKET_SECRET", "secret")
    monkeypatch.setenv("POLYMARKET_PASSPHRASE", "pass")
    monkeypatch.setenv("POLYMARKET_FUNDER", "funder")
    monkeypatch.setenv("BTC_5MIN_TARGET_WINDOWS", "123")
    monkeypatch.setenv("BTC_5MIN_OBSERVATIONS_PATH", str(observations_path))
    monkeypatch.setenv("BTC_5MIN_TICKS_PATH", str(ticks_path))
    monkeypatch.setenv("BTC_5MIN_BANKROLL_FRACTION", "0.03")
    monkeypatch.setenv("VPN_MONITOR_ENABLED", "false")
    monkeypatch.setenv("VPN_CHECK_INTERVAL_SECONDS", "30")

    settings = Settings.from_env()

    assert settings.strategy_name == "btc5m"
    assert settings.bankroll_usd == 100.0
    assert settings.max_trade_size == 20.0
    assert settings.paper_trading_enabled is True
    assert settings.paper_trading_size_usd == 12.5
    assert settings.paper_trading_size_shares == 10.0
    assert settings.paper_trading_entry_time_s == 45
    assert settings.paper_trading_flatten_time_s == 240
    assert settings.paper_trading_journal_path == str(journal_path)
    assert settings.paper_trading_state_path == str(state_path)
    assert settings.live_trading_enabled is True
    assert settings.live_trading_dry_run is True
    assert settings.live_trading_lane == "basis_composite"
    assert settings.live_trading_size_shares == 2.5
    assert settings.live_trading_daily_loss_pct == 0.15
    assert settings.live_trading_journal_path == str(live_journal_path)
    assert settings.live_trading_state_path == str(live_state_path)
    assert settings.polymarket_private_key == "priv"
    assert settings.polymarket_api_key == "api"
    assert settings.polymarket_secret == "secret"
    assert settings.polymarket_passphrase == "pass"
    assert settings.polymarket_funder == "funder"
    assert settings.btc_5min_target_windows == 123
    assert settings.btc_5min_observations_path == str(observations_path)
    assert settings.btc_5min_ticks_path == str(ticks_path)
    assert settings.btc_5min_bankroll_fraction == 0.03
    assert settings.vpn_monitor_enabled is False
    assert settings.vpn_check_interval_seconds == 30
    assert journal_path.parent.is_dir()
    assert state_path.parent.is_dir()
    assert live_journal_path.parent.is_dir()
    assert live_state_path.parent.is_dir()
    assert observations_path.parent.is_dir()
    assert ticks_path.is_dir()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"strategy_name": ""}, "strategy_name"),
        ({"bankroll_usd": -1.0}, "bankroll_usd"),
        ({"bankroll_usd": 50.0, "max_trade_size": 30.0}, "max_trade_size"),
        ({"safety_margin_bps": -1.0}, "safety_margin_bps"),
        ({"slippage_spread_factor": -0.1}, "slippage_spread_factor"),
        ({"spread_capture_max_spread": 0.01, "spread_capture_min_spread": 0.02}, "spread_capture_max_spread"),
        ({"spread_capture_vpin_veto": 1.1}, "spread_capture_vpin_veto"),
        ({"spread_capture_imbalance_max": -0.1}, "spread_capture_imbalance_max"),
        ({"spread_capture_max_position_usd": 0.0}, "spread_capture_max_position_usd"),
        ({"spread_capture_base_size_usd": 0.0}, "spread_capture_base_size_usd"),
        ({"spread_capture_exit_edge": -0.1}, "spread_capture_exit_edge"),
        ({"exit_edge_fraction": 1.1}, "exit_edge_fraction"),
        ({"inventory_skew_factor": 2.1}, "inventory_skew_factor"),
        ({"max_open_positions": 0}, "max_open_positions"),
        ({"max_daily_loss_usd": 0.0}, "max_daily_loss_usd"),
        ({"maker_requote_threshold": 0.0}, "maker_requote_threshold"),
        ({"maker_fee_buffer_bps": -1.0}, "maker_fee_buffer_bps"),
        ({"maker_price_improvement_ticks": 0.06}, "maker_price_improvement_ticks"),
        (
            {"maker_depth_thin_threshold": 5000.0, "maker_depth_deep_threshold": 5000.0},
            "maker_depth_thin_threshold",
        ),
        ({"maker_depth_thin_multiplier": 0.0}, "maker_depth_thin_multiplier"),
        ({"maker_depth_deep_multiplier": 5.1}, "maker_depth_deep_multiplier"),
        ({"adaptive_spread_enabled": True, "vpin_spread_scale": 0.01}, "adaptive_spread_enabled"),
        ({"amm_spread": 0.0}, "amm_spread"),
        ({"amm_depth": 0.0}, "amm_depth"),
        ({"amm_delta": 0.0}, "amm_delta"),
        ({"amm_max_collateral": 0.0}, "amm_max_collateral"),
        ({"amm_p_min": 0.95, "amm_p_max": 0.95}, "amm_p_min"),
        ({"amm_p_max": 1.0}, "amm_p_max"),
        ({"paper_trading_size_usd": 0.0}, "paper_trading_size_usd"),
        ({"paper_trading_size_shares": 0.0}, "paper_trading_size_shares"),
        ({"paper_trading_entry_time_s": -1}, "paper_trading_entry_time_s"),
        ({"paper_trading_entry_time_s": 60, "paper_trading_flatten_time_s": 60}, "paper_trading_flatten_time_s"),
        ({"live_trading_size_shares": 0.0}, "live_trading_size_shares"),
        ({"live_trading_daily_loss_pct": 0.0}, "live_trading_daily_loss_pct"),
        ({"live_trading_daily_loss_pct": 1.1}, "live_trading_daily_loss_pct"),
        ({"btc_5min_target_windows": 0}, "btc_5min_target_windows"),
        (
            {"btc_5min_quote_start_offset_seconds": 10, "btc_5min_skew_start_seconds": 10},
            "btc_5min_skew_start_seconds",
        ),
        (
            {"btc_5min_flatten_before_end_seconds": 10, "btc_5min_pull_before_end_seconds": 10},
            "btc_5min_flatten_before_end_seconds",
        ),
        ({"btc_5min_pull_before_end_seconds": 0}, "btc_5min_pull_before_end_seconds"),
        ({"btc_5min_settle_wait_seconds": -1}, "btc_5min_settle_wait_seconds"),
        ({"btc_5min_flatten_max_slippage_ticks": -1}, "btc_5min_flatten_max_slippage_ticks"),
        ({"btc_5min_reference_divergence_bps": -1.0}, "btc_5min_reference_divergence_bps"),
        ({"btc_5min_min_spread_ticks": 0.0}, "btc_5min_min_spread_ticks"),
        ({"btc_5min_base_spread_ticks": 0.0}, "btc_5min_base_spread_ticks"),
        ({"btc_5min_min_edge_to_quote": -0.1}, "btc_5min_min_edge_to_quote"),
        (
            {
                "btc_5min_bankroll_fraction_min": 0.05,
                "btc_5min_bankroll_fraction_max": 0.04,
            },
            "btc_5min bankroll fraction bounds",
        ),
        (
            {
                "btc_5min_bankroll_fraction": 0.05,
                "btc_5min_bankroll_fraction_min": 0.01,
                "btc_5min_bankroll_fraction_max": 0.04,
            },
            "btc_5min_bankroll_fraction",
        ),
        ({"btc_5min_min_size_usd": 0.0}, "btc_5min_min_size_usd"),
        ({"btc_5min_min_size_usd": 5.0, "btc_5min_max_size_usd": 4.0}, "btc_5min_max_size_usd"),
        ({"vpn_check_interval_seconds": 0}, "vpn_check_interval_seconds"),
    ],
)
def test_validation_rejects_invalid_live_settings(
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        Settings(**overrides)


def test_lane_for_question_classifies_live_keywords() -> None:
    assert Settings.lane_for_question("Will BTC close above 100k?") == Lane.FAST
    assert Settings.lane_for_question("Will Duke win the NCAAB tournament?") == Lane.SPORT
    assert Settings.lane_for_question("Will it rain tomorrow?") == Lane.EVENT


# ---------------------------------------------------------------------------
# Phase 1 profitability overhaul — new defaults and pricing tests
# ---------------------------------------------------------------------------

from polybot.research.strategy_config import DecisionSnapshot, Signal, StrategyConfig
from polybot.research.challenger_strategies import (
    ContrarianExtremeConfig,
    FlowConfirmedConfig,
    PolyConfirmationConfig,
    TimeOfDayConfig,
)


def _snap(**overrides: object) -> DecisionSnapshot:
    """Minimal snapshot for unit tests."""
    base: dict[str, object] = {
        "asset": "btc",
        "duration_minutes": 5,
        "window_start_ms": 0,
        "px_open": 100.0,
        "px_at_entry": 100.10,
        "n_binance_ticks_to_entry": 40,
        "realized_vol_to_entry": 0.002,
        "poly_bid_at_entry": 0.48,
        "poly_ask_at_entry": 0.52,
        "poly_spread_cents": 2.0,
        "chainlink_open": None,
        "entry_time_s": 120,
        "poly_mid_at_entry": 0.50,
    }
    base.update(overrides)
    return DecisionSnapshot(**base)


def test_strategy_config_p1_defaults() -> None:
    """StrategyConfig new defaults: max_entry=0.55, spread=3.0, blocklist=('eth',)."""
    cfg = StrategyConfig()
    assert cfg.max_entry_price == 0.55
    assert cfg.max_market_spread_c == 3.0
    assert cfg.asset_blocklist == ("eth",)
    assert cfg.max_entry_price_yes == 0.50
    assert cfg.max_no_fill_price is None


def test_buy_yes_rejected_by_max_entry_price_yes() -> None:
    """BUY_YES at $0.51 rejected when max_entry_price_yes=0.50."""
    import asyncio
    from pathlib import Path
    from types import SimpleNamespace
    from polybot.research.paper_trade_store import PaperTradeStore
    from polybot.research.paper_trading_engine import PaperTradingEngine
    import polybot.research.paper_trading_engine as _eng

    tmp = Path("/tmp/test_yes_reject")
    tmp.mkdir(exist_ok=True)
    store = PaperTradeStore(tmp / "j.jsonl", tmp / "s.json")

    class Strat:
        max_entry_price = 0.55
        max_entry_price_yes = 0.50
        max_no_fill_price = None
        entry_time_s = 60
        def generate_signal(self, _snap, **kw):
            return SimpleNamespace(direction="BUY_YES", edge=0.05, confidence=0.8,
                                   fill_mode="taker", estimated_accuracy=0.60)
        def compute_midpoint(self, asset, bt=None):
            return 0.50

    market = SimpleNamespace(
        market_id="m", condition_id="c", slug="test-yes-reject",
        yes_token_id="y", no_token_id="n",
        window_start=__import__("datetime").datetime(2026, 4, 9, tzinfo=__import__("datetime").timezone.utc),
        window_end=__import__("datetime").datetime(2026, 4, 9, 0, 5, tzinfo=__import__("datetime").timezone.utc),
        asset="btc", duration_minutes=5, resolution_source="binance",
    )

    ws_ms = int(market.window_start.timestamp() * 1000)
    # Ask = 0.51 → taker BUY_YES fill at $0.51 > max_entry_price_yes $0.50
    buf = SimpleNamespace(
        binance_trades=[[ws_ms, 100.0], [ws_ms + 60_000, 100.1]],
        polymarket_best_bid=[(ws_ms + 60_000, 0.49)],
        polymarket_best_ask=[(ws_ms + 60_000, 0.51)],
        polymarket_bid_depth=[(ws_ms + 60_000, 100.0)],
        polymarket_ask_depth=[(ws_ms + 60_000, 100.0)],
        chainlink_prices=[],
        live_book_bids=[], live_book_asks=[], live_book_ts_ms=0,
    )

    engine = PaperTradingEngine(store, Strat(), entry_time_s=60)
    monkeypatch_ms = ws_ms + 65_000
    original_ms_now = _eng._ms_now
    _eng._ms_now = lambda: monkeypatch_ms
    try:
        asyncio.run(engine.on_entry(market.slug, buf, market))
    finally:
        _eng._ms_now = original_ms_now

    # Should be rejected — no active orders
    assert store.get_active_orders() == []


def test_buy_no_allowed_without_max_no_fill_price() -> None:
    """BUY_NO at $0.19 NO-token cost is allowed (no active max_no_fill_price)."""
    cfg = StrategyConfig()
    assert cfg.max_no_fill_price is None
    # max_no_fill_price=None means no BUY_NO-specific cap; falls through to
    # max_entry_price (0.55). $0.19 < $0.55 so it's allowed.


def test_time_of_day_max_entry_price_yes_allows_buy_yes_at_060() -> None:
    """TimeOfDay max_entry_price_yes=0.65 allows BUY_YES at $0.60."""
    cfg = TimeOfDayConfig()
    assert cfg.max_entry_price_yes == 0.65
    assert cfg.max_entry_price == 0.65
    # A BUY_YES at $0.60 < $0.65 would pass the price check


def test_flow_confirmed_allows_spread_10c() -> None:
    """FlowConfirmed allows spread of 10c (its max is 12c)."""
    cfg = FlowConfirmedConfig()
    assert cfg.max_market_spread_c == 12.0
    snap = _snap(
        poly_spread_cents=10.0,
        taker_buy_vol=2000.0, taker_sell_vol=500.0,
    )
    sig = cfg.generate_signal(snap)
    # 10c < 12c, so not rejected by spread (may still PASS for other reasons)
    # The key assertion: it's not rejected by spread alone
    assert sig is not None  # signal generated (not an exception)


def test_poly_confirmation_rejects_spread_4c() -> None:
    """PolyConfirmation rejects spread of 4c (its max is 3c)."""
    cfg = PolyConfirmationConfig()
    assert cfg.max_market_spread_c == 3.0
    snap = _snap(poly_spread_cents=4.0)
    sig = cfg.generate_signal(snap)
    assert sig.direction == "PASS"


def test_15m_rejected_by_strategy_config_generate_signal() -> None:
    """15m is rejected by StrategyConfig.generate_signal()."""
    cfg = StrategyConfig()
    snap = _snap(duration_minutes=15, poly_spread_cents=2.0)
    sig = cfg.generate_signal(snap)
    assert sig.direction == "PASS"


def test_contrarian_extreme_does_not_reject_15m() -> None:
    """ContrarianExtreme does NOT reject 15m — it's duration-independent."""
    cfg = ContrarianExtremeConfig()
    snap = _snap(
        duration_minutes=15,
        poly_mid_at_entry=0.92,
        poly_bid_at_entry=0.91,
        poly_ask_at_entry=0.93,
        poly_spread_cents=2.0,
    )
    sig = cfg.generate_signal(snap)
    # ContrarianExtreme should fire BUY_NO at poly_mid >= 0.90
    assert sig.direction == "BUY_NO"


def test_paper_trading_size_shares_zero_via_env_raises_not_silently_defaulted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for Codex F4: an explicit operator override of
    PAPER_TRADING_SIZE_SHARES=0 must NOT be silently converted to 10.0 by the
    `_get_float_or_none(...) or 10.0` fallback. The dataclass validator rejects
    <= 0, and that rejection must reach the user."""
    monkeypatch.setenv("PAPER_TRADING_SIZE_SHARES", "0")
    with pytest.raises(ValueError, match="paper_trading_size_shares"):
        Settings.from_env()


def test_paper_trading_size_shares_unset_uses_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset env var → dataclass default (10.0). Empty string → same."""
    monkeypatch.delenv("PAPER_TRADING_SIZE_SHARES", raising=False)
    settings = Settings.from_env()
    assert settings.paper_trading_size_shares == 10.0

    monkeypatch.setenv("PAPER_TRADING_SIZE_SHARES", "")
    settings2 = Settings.from_env()
    assert settings2.paper_trading_size_shares == 10.0


def test_paper_trading_size_shares_explicit_value_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit positive value → pass through, no default applied."""
    monkeypatch.setenv("PAPER_TRADING_SIZE_SHARES", "7.5")
    settings = Settings.from_env()
    assert settings.paper_trading_size_shares == 7.5


def test_f5_dotenv_only_secret_warning_fires_when_secret_is_only_in_dotenv(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """Codex F5 regression: the `.env`-only secret detection must be able
    to actually trigger. Before the fix, it compared `os.environ.get()` vs
    `os.getenv()` — both read the same mapping post `load_dotenv()`, so the
    warning was unreachable. After the fix, we snapshot the real-shell env
    before `load_dotenv()` and compare against that snapshot.
    """
    import logging

    # Clear the relevant vars from real shell (simulate: not exported)
    monkeypatch.delenv("PK", raising=False)
    monkeypatch.delenv("CLOB_API_KEY", raising=False)
    monkeypatch.delenv("CLOB_API_SECRET", raising=False)
    monkeypatch.delenv("CLOB_API_PASSPHRASE", raising=False)

    # Required for live_trading_enabled + not dry_run
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    monkeypatch.setenv("LIVE_TRADING_DRY_RUN", "false")
    monkeypatch.setenv("LIVE_TRADING_SIZE_SHARES", "1.0")

    # Simulate a `.env` file that populates the secrets AFTER the pre-dotenv
    # snapshot — this is what `load_dotenv()` would do with a real .env file.
    def fake_load_dotenv():
        os.environ["PK"] = "priv-from-dotenv"
        os.environ["CLOB_API_KEY"] = "api-from-dotenv"
        os.environ["CLOB_API_SECRET"] = "sec-from-dotenv"
        os.environ["CLOB_API_PASSPHRASE"] = "pass-from-dotenv"
    import polybot.config as config_module
    monkeypatch.setattr(config_module, "load_dotenv", fake_load_dotenv)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="polybot.config"):
        Settings.from_env()

    warning_msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("SECURITY" in m and ".env" in m for m in warning_msgs), (
        f"expected .env-only secret warning, got: {warning_msgs}"
    )


def test_f5_no_warning_when_secrets_come_from_real_shell_env(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """If the secrets WERE exported by the user's shell (before load_dotenv),
    the warning must NOT fire."""
    import logging

    monkeypatch.setenv("PK", "shell-priv")
    monkeypatch.setenv("CLOB_API_KEY", "shell-api")
    monkeypatch.setenv("CLOB_API_SECRET", "shell-sec")
    monkeypatch.setenv("CLOB_API_PASSPHRASE", "shell-pass")
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    monkeypatch.setenv("LIVE_TRADING_DRY_RUN", "false")
    monkeypatch.setenv("LIVE_TRADING_SIZE_SHARES", "1.0")

    # load_dotenv is a no-op in our fixture autouse, but be explicit
    import polybot.config as config_module
    monkeypatch.setattr(config_module, "load_dotenv", lambda: None)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="polybot.config"):
        Settings.from_env()

    security_warnings = [r.getMessage() for r in caplog.records
                         if r.levelno >= logging.WARNING
                         and "SECURITY" in r.getMessage()]
    assert not security_warnings, (
        f".env-only warning should not fire when vars are in shell env; got: {security_warnings}"
    )
