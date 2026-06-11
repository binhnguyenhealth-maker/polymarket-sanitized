from __future__ import annotations

from datetime import datetime, timezone

import pytest

from polybot.research.challenger_strategies import (
    AdverseSelectionRegimeConfig,
    ConfluenceSolBtc5mConfig,
    DivergenceChallengerConfig,
    ConfluenceConfig,
    FlowConfirmedConfig,
    FlowConfirmed2123UtcConfig,
    FlowConfirmedBtcConfig,
    FlowConfirmedDogeConfig,
    FlowConfirmedSolConfig,
    HighConfidenceConfig,
    MomentumSol5mConfig,
    PolyConfirmationConfig,
    PolyConfirmationSolDoge5mConfig,
    Sniper15mConfig,
    SpreadCompressionConfig,
    StrongMomentumConfig,
    SweetSpot60sSolConfig,
    Voting5Sol5mConfig,
    VolRegimeMomentumConfig,
    VolSupertrendChallengerConfig,
)
from polybot.research.strategy_config import DecisionSnapshot, StrategyConfig
from polybot.research.strategy_sim import build_decision_snapshot


def _snapshot(**overrides: object) -> DecisionSnapshot:
    base: dict[str, object] = {
        "asset": "btc",
        "duration_minutes": 5,
        "window_start_ms": 0,
        "px_open": 100.0,
        "px_at_entry": 100.2,
        "n_binance_ticks_to_entry": 40,
        "realized_vol_to_entry": 0.002,
        "poly_bid_at_entry": 0.48,
        "poly_ask_at_entry": 0.52,
        "poly_spread_cents": 2.0,
        "chainlink_open": None,
        "entry_time_s": 120,
        "excess_kurtosis_to_entry": None,
        "ewma_vol_to_entry": 0.0018,
        "poly_mid_at_entry": 0.50,
        "bid_depth_at_entry": 150.0,
        "ask_depth_at_entry": 140.0,
        "depth_imbalance_at_entry": 0.034,
        "px_high_to_entry": 100.2,
        "px_low_to_entry": 99.9,
        "px_range_bps_to_entry": 30.0,
        "range_position_at_entry": 1.0,
        "rsi_at_entry": 75.0,
        "rsi_at_midpoint": 82.0,
        "taker_buy_vol": None,
        "taker_sell_vol": None,
        "spread_at_open": None,
        "spread_compression_rate": None,
    }
    base.update(overrides)
    return DecisionSnapshot(**base)


def test_control_momentum_logic_unchanged() -> None:
    snap = _snapshot(px_at_entry=100.10, px_high_to_entry=None, px_low_to_entry=None,
                     duration_minutes=5, poly_spread_cents=2.0)
    signal = StrategyConfig().generate_signal(snap)
    assert signal.direction == "BUY_YES"
    assert signal.edge == pytest.approx(0.20)  # 8-15 bps bucket
    assert signal.fill_mode == "taker"


def test_vol_regime_momentum_passes_when_vol_gate_fails() -> None:
    signal = VolRegimeMomentumConfig().generate_signal(
        _snapshot(realized_vol_to_entry=0.0010, ewma_vol_to_entry=0.0014),
    )
    assert signal.direction == "PASS"


def test_vol_regime_momentum_trades_with_expansion_and_real_move() -> None:
    signal = VolRegimeMomentumConfig().generate_signal(
        _snapshot(px_at_entry=100.081, realized_vol_to_entry=0.0021, ewma_vol_to_entry=0.0018),
    )
    assert signal.direction == "BUY_YES"
    assert signal.fill_mode == "taker"
    assert signal.edge == pytest.approx(0.20)  # 8-15 bps bucket, new calibration


def test_vol_supertrend_requires_range_edge_and_z_move() -> None:
    config = VolSupertrendChallengerConfig()
    weak = config.generate_signal(
        _snapshot(px_at_entry=100.03, range_position_at_entry=0.6, px_range_bps_to_entry=8.0),
    )
    assert weak.direction == "PASS"

    strong = config.generate_signal(
        _snapshot(
            px_at_entry=100.22,
            px_high_to_entry=100.22,
            px_low_to_entry=99.9,
            px_range_bps_to_entry=32.0,
            range_position_at_entry=1.0,
            realized_vol_to_entry=0.0012,
        ),
    )
    assert strong.direction == "BUY_YES"
    assert strong.fill_mode == "taker"
    assert strong.edge > 0.0


def test_divergence_challenger_detects_bearish_and_bullish_divergence() -> None:
    config = DivergenceChallengerConfig()

    bearish = config.generate_signal(
        _snapshot(px_at_entry=100.12, rsi_at_entry=74.0, rsi_at_midpoint=82.0),
    )
    assert bearish.direction == "BUY_NO"
    assert bearish.fill_mode == "taker"
    assert bearish.estimated_accuracy == 0.55

    bullish = config.generate_signal(
        _snapshot(
            px_at_entry=99.88,
            px_high_to_entry=100.1,
            px_low_to_entry=99.88,
            px_range_bps_to_entry=22.0,
            range_position_at_entry=0.0,
            rsi_at_entry=26.0,
            rsi_at_midpoint=18.0,
        ),
    )
    assert bullish.direction == "BUY_YES"
    assert bullish.fill_mode == "taker"
    assert bullish.estimated_accuracy == 0.55


def test_divergence_challenger_passes_without_rsi_disagreement() -> None:
    signal = DivergenceChallengerConfig().generate_signal(
        _snapshot(px_at_entry=100.12, rsi_at_entry=76.0, rsi_at_midpoint=75.0),
    )
    assert signal.direction == "PASS"


def test_build_decision_snapshot_keeps_new_fields_entry_time_safe() -> None:
    ws = datetime(2026, 4, 10, 0, 0, tzinfo=timezone.utc)
    ws_ms = int(ws.timestamp() * 1000)
    prices = [
        [ws_ms + idx * 5_000, price]
        for idx, price in enumerate(
            [
                100.0, 100.2, 100.4, 100.6, 100.8, 101.0, 100.9, 100.8, 100.7,
                100.6, 100.5, 100.4, 100.3, 100.2, 100.1, 100.0, 99.9, 99.8,
                99.7, 99.6, 99.5, 99.4, 99.3, 99.2, 99.1, 99.0, 98.9, 98.8,
                98.7, 98.6, 98.5, 98.4, 98.3, 98.2, 98.1, 98.0, 97.9, 105.0, 105.5,
            ]
        )
    ]
    obs = {
        "window_start": ws.isoformat(),
        "asset": "btc",
        "duration_minutes": 15,
        "binance_prices": prices,
        "polymarket_best_bid": [[ws_ms + 170_000, 0.48]],
        "polymarket_best_ask": [[ws_ms + 170_000, 0.52]],
        "polymarket_bid_depth": [[ws_ms + 170_000, 120.0]],
        "polymarket_ask_depth": [[ws_ms + 170_000, 100.0]],
        "chainlink_prices": [[ws_ms, 100.0]],
    }

    snap = build_decision_snapshot(obs, entry_time_s=180)

    assert snap is not None
    assert snap.px_high_to_entry == pytest.approx(101.0)
    assert snap.px_low_to_entry == pytest.approx(97.9)
    assert snap.px_at_entry == pytest.approx(97.9)
    assert snap.px_range_bps_to_entry == pytest.approx(310.0)
    assert snap.range_position_at_entry == pytest.approx(0.0)
    assert snap.rsi_at_entry is not None
    assert snap.rsi_at_midpoint is not None


def test_decision_snapshot_has_orderflow_fields() -> None:
    """DecisionSnapshot must accept taker_buy_vol and taker_sell_vol."""
    snap = _snapshot(taker_buy_vol=1500.0, taker_sell_vol=800.0)
    assert snap.taker_buy_vol == 1500.0
    assert snap.taker_sell_vol == 800.0


def test_decision_snapshot_orderflow_defaults_to_none() -> None:
    """Orderflow fields default to None for backward compatibility."""
    snap = _snapshot()
    assert snap.taker_buy_vol is None
    assert snap.taker_sell_vol is None


def test_decision_snapshot_has_spread_compression_fields() -> None:
    snap = _snapshot(spread_at_open=8.0, spread_compression_rate=0.5)
    assert snap.spread_at_open == 8.0
    assert snap.spread_compression_rate == 0.5


def test_decision_snapshot_spread_compression_defaults_to_none() -> None:
    snap = _snapshot()
    assert snap.spread_at_open is None
    assert snap.spread_compression_rate is None


def test_basis_composite_lane_registered() -> None:
    """The basis_composite lane must appear in build_lane_specs()."""
    from pathlib import Path
    from polybot.research.multi_lane_runner import build_lane_specs
    specs = build_lane_specs(
        journal_path=Path("/tmp/test_journal.jsonl"),
        state_path=Path("/tmp/test_state.json"),
    )
    lane_ids = {spec.lane_id for spec in specs}
    assert "basis_composite" in lane_ids


def test_basis_composite_end_to_end_via_build_snapshot() -> None:
    """Integration: build a snapshot from raw observation data and run through
    BasisCompositeConfig to produce a signal."""
    from polybot.research.challenger_strategies import BasisCompositeConfig

    ws = datetime(2026, 4, 10, 0, 0, tzinfo=timezone.utc)
    ws_ms = int(ws.timestamp() * 1000)

    # 25 ticks over 120 seconds, trending up (+14.4 bps)
    prices = []
    for i in range(25):
        ts = ws_ms + i * 5000
        price = 100.0 + i * 0.006  # each tick +0.006 → total +0.144 → +14.4 bps
        # Alternate buy/sell: even=buy, odd=sell
        is_buyer_maker = 1 if i % 2 == 1 else 0
        prices.append([ts, price, is_buyer_maker])

    obs = {
        "window_start": ws.isoformat(),
        "asset": "btc",
        "duration_minutes": 5,
        "binance_prices": prices,
        "polymarket_best_bid": [[ws_ms + 100_000, 0.48]],
        "polymarket_best_ask": [[ws_ms + 100_000, 0.52]],
        "polymarket_bid_depth": [[ws_ms + 100_000, 200.0]],
        "polymarket_ask_depth": [[ws_ms + 100_000, 150.0]],
        "chainlink_prices": [[ws_ms, 100.0]],
    }

    snap = build_decision_snapshot(obs, entry_time_s=120)
    assert snap is not None
    assert snap.taker_buy_vol is not None
    assert snap.taker_sell_vol is not None

    config = BasisCompositeConfig()
    signal = config.generate_signal(snap)
    # +14.4 bps move, poly_mid=0.50 (lagging), mixed orderflow
    assert signal.direction in ("BUY_YES", "PASS")
    if signal.direction == "BUY_YES":
        assert signal.edge > 0.0
        assert signal.fill_mode == "taker"


def test_vol_regime_sets_estimated_accuracy_on_signal() -> None:
    signal = VolRegimeMomentumConfig().generate_signal(
        _snapshot(px_at_entry=100.081, realized_vol_to_entry=0.0021, ewma_vol_to_entry=0.0018),
    )
    assert signal.direction == "BUY_YES"
    assert signal.estimated_accuracy is not None


def test_vol_supertrend_sets_estimated_accuracy_on_signal() -> None:
    strong = VolSupertrendChallengerConfig().generate_signal(
        _snapshot(
            px_at_entry=100.22,
            px_high_to_entry=100.22,
            px_low_to_entry=99.9,
            px_range_bps_to_entry=32.0,
            range_position_at_entry=1.0,
            realized_vol_to_entry=0.0012,
        ),
    )
    assert strong.direction == "BUY_YES"
    assert strong.estimated_accuracy is not None


def test_build_decision_snapshot_computes_spread_compression() -> None:
    ws = datetime(2026, 4, 10, 0, 0, tzinfo=timezone.utc)
    ws_ms = int(ws.timestamp() * 1000)
    prices = [[ws_ms + idx * 5_000, 100.0 + idx * 0.01] for idx in range(25)]
    obs = {
        "window_start": ws.isoformat(),
        "asset": "btc",
        "duration_minutes": 5,
        "binance_prices": prices,
        "polymarket_best_bid": [[ws_ms + 5_000, 0.45], [ws_ms + 100_000, 0.48]],
        "polymarket_best_ask": [[ws_ms + 5_000, 0.55], [ws_ms + 100_000, 0.52]],
        "polymarket_bid_depth": [[ws_ms + 5_000, 100.0]],
        "polymarket_ask_depth": [[ws_ms + 5_000, 100.0]],
        "chainlink_prices": [[ws_ms, 100.0]],
    }
    snap = build_decision_snapshot(obs, entry_time_s=120)
    assert snap is not None
    assert snap.spread_at_open == pytest.approx(10.0)
    assert snap.spread_compression_rate == pytest.approx(0.4)


def test_paper_trading_engine_fixed_share_sizing() -> None:
    from polybot.research.paper_trading_engine import PaperTradingEngine
    from polybot.research.paper_trade_store import PaperTradeStore
    from pathlib import Path

    store = PaperTradeStore(Path("/tmp/journal_shares.jsonl"), Path("/tmp/state_shares.json"))
    engine = PaperTradingEngine(
        store=store,
        strategy=StrategyConfig(),
        size_usd=5.0,
        size_shares=10.0
    )
    assert engine.size_shares == 10.0


def test_sniper_15m_passes_wrong_duration() -> None:
    signal = Sniper15mConfig().generate_signal(_snapshot(duration_minutes=5))
    assert signal.direction == "PASS"


def test_sniper_15m_passes_low_edge() -> None:
    signal = Sniper15mConfig().generate_signal(_snapshot(px_at_entry=100.03, duration_minutes=15))
    assert signal.direction == "PASS"


def test_sniper_15m_trades_high_edge() -> None:
    signal = Sniper15mConfig().generate_signal(_snapshot(px_at_entry=100.15, duration_minutes=15))
    assert signal.direction == "BUY_YES"


def test_high_confidence_passes_low_conf() -> None:
    signal = HighConfidenceConfig().generate_signal(_snapshot(px_at_entry=100.05))
    assert signal.direction == "PASS"


def test_high_confidence_trades_high_conf() -> None:
    signal = HighConfidenceConfig().generate_signal(_snapshot(px_at_entry=100.15))
    assert signal.direction == "BUY_YES"


def test_confluence_passes_when_momentum_passes() -> None:
    signal = ConfluenceConfig().generate_signal(_snapshot(px_at_entry=100.0))
    assert signal.direction == "PASS"


def test_confluence_trades_when_both_agree() -> None:
    signal = ConfluenceConfig().generate_signal(
        _snapshot(
            px_at_entry=100.22,
            px_high_to_entry=100.22,
            px_low_to_entry=99.9,
            px_range_bps_to_entry=32.0,
            range_position_at_entry=1.0,
            realized_vol_to_entry=0.0012,
        )
    )
    assert signal.direction == "BUY_YES"


def test_confluence_passes_when_zero_vol() -> None:
    signal = ConfluenceConfig().generate_signal(
        _snapshot(
            px_at_entry=100.22,
            realized_vol_to_entry=0.0,
        )
    )
    assert signal.direction == "PASS"


def test_poly_confirmation_passes_when_missing_mid() -> None:
    signal = PolyConfirmationConfig().generate_signal(_snapshot(px_at_entry=100.15, poly_mid_at_entry=None))
    assert signal.direction == "PASS"


def test_poly_confirmation_passes_when_crowd_agrees() -> None:
    # +15bps: edge=0.40, fair_value=0.90, poly_mid=0.88 >= 0.87 → crowd agrees → PASS
    signal = PolyConfirmationConfig().generate_signal(_snapshot(px_at_entry=100.15, poly_mid_at_entry=0.88))
    assert signal.direction == "PASS"


def test_poly_confirmation_trades_when_crowd_disagrees() -> None:
    # +15bps: edge=0.40, fair_value=0.90, poly_mid=0.50 < 0.87 → crowd disagrees → trades
    signal = PolyConfirmationConfig().generate_signal(_snapshot(px_at_entry=100.15, poly_mid_at_entry=0.50, duration_minutes=5))
    assert signal.direction == "BUY_YES"


def test_poly_confirmation_passes_on_non_5m_duration() -> None:
    """P0 regression: PolyConfirmation restricted to 5m only."""
    signal = PolyConfirmationConfig().generate_signal(_snapshot(px_at_entry=100.15, poly_mid_at_entry=0.50, duration_minutes=15))
    assert signal.direction == "PASS"


def test_flow_confirmed_passes_missing_flow() -> None:
    signal = FlowConfirmedConfig().generate_signal(_snapshot(px_at_entry=100.15, taker_buy_vol=None))
    assert signal.direction == "PASS"


def test_flow_confirmed_passes_when_flow_disagrees() -> None:
    signal = FlowConfirmedConfig().generate_signal(_snapshot(px_at_entry=100.15, taker_buy_vol=100.0, taker_sell_vol=200.0))
    assert signal.direction == "PASS"


def test_flow_confirmed_trades_when_flow_agrees() -> None:
    signal = FlowConfirmedConfig().generate_signal(_snapshot(px_at_entry=100.15, taker_buy_vol=500.0, taker_sell_vol=100.0, duration_minutes=5))
    assert signal.direction == "BUY_YES"


def test_flow_confirmed_passes_on_non_5m_duration() -> None:
    """P0 regression: FlowConfirmed restricted to 5m only."""
    signal = FlowConfirmedConfig().generate_signal(_snapshot(px_at_entry=100.15, taker_buy_vol=500.0, taker_sell_vol=100.0, duration_minutes=15))
    assert signal.direction == "PASS"


def test_spread_compression_passes_when_no_compression_data() -> None:
    signal = SpreadCompressionConfig().generate_signal(
        _snapshot(spread_at_open=None, spread_compression_rate=None)
    )
    assert signal.direction == "PASS"


def test_spread_compression_passes_when_spread_widening() -> None:
    signal = SpreadCompressionConfig().generate_signal(
        _snapshot(px_at_entry=100.10, spread_at_open=4.0, spread_compression_rate=1.5)
    )
    assert signal.direction == "PASS"


def test_spread_compression_passes_when_open_spread_too_narrow() -> None:
    signal = SpreadCompressionConfig().generate_signal(
        _snapshot(px_at_entry=100.10, spread_at_open=2.0, spread_compression_rate=0.5)
    )
    assert signal.direction == "PASS"


def test_spread_compression_passes_weak_momentum() -> None:
    signal = SpreadCompressionConfig().generate_signal(
        _snapshot(px_at_entry=100.01, spread_at_open=8.0, spread_compression_rate=0.5)
    )
    assert signal.direction == "PASS"


def test_spread_compression_trades_when_compressing_with_momentum() -> None:
    signal = SpreadCompressionConfig().generate_signal(
        _snapshot(px_at_entry=100.10, spread_at_open=8.0, spread_compression_rate=0.5)
    )
    assert signal.direction == "BUY_YES"
    assert signal.fill_mode == "maker"
    assert signal.edge > 0.0
    assert signal.estimated_accuracy is not None


def test_adverse_selection_regime_passes_high_vol() -> None:
    signal = AdverseSelectionRegimeConfig().generate_signal(
        _snapshot(px_at_entry=100.10, realized_vol_to_entry=0.005, ewma_vol_to_entry=0.003)
    )
    assert signal.direction == "PASS"


def test_adverse_selection_regime_trades_low_vol() -> None:
    signal = AdverseSelectionRegimeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.10,
            realized_vol_to_entry=0.0012,
            ewma_vol_to_entry=0.0013,
            excess_kurtosis_to_entry=1.5,
        )
    )
    assert signal.direction == "BUY_YES"
    assert signal.fill_mode == "maker"
    assert signal.estimated_accuracy is not None


def test_adverse_selection_regime_passes_vol_floor() -> None:
    """Vol at or below floor (0.001) means insufficient data, not low vol."""
    signal = AdverseSelectionRegimeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.10,
            realized_vol_to_entry=0.001,
            ewma_vol_to_entry=0.0010,
            excess_kurtosis_to_entry=1.5,
        )
    )
    assert signal.direction == "PASS"


def test_adverse_selection_regime_passes_fat_tails() -> None:
    signal = AdverseSelectionRegimeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.10,
            realized_vol_to_entry=0.0012,
            ewma_vol_to_entry=0.0013,
            excess_kurtosis_to_entry=6.0,
        )
    )
    assert signal.direction == "PASS"


def test_adverse_selection_regime_passes_vol_expanding() -> None:
    signal = AdverseSelectionRegimeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.10,
            realized_vol_to_entry=0.0018,
            ewma_vol_to_entry=0.0010,
            excess_kurtosis_to_entry=1.5,
        )
    )
    assert signal.direction == "PASS"


def test_adverse_selection_regime_trades_buy_no() -> None:
    signal = AdverseSelectionRegimeConfig().generate_signal(
        _snapshot(
            px_at_entry=99.90,
            realized_vol_to_entry=0.0012,
            ewma_vol_to_entry=0.0013,
            excess_kurtosis_to_entry=1.5,
        )
    )
    assert signal.direction == "BUY_NO"
    assert signal.fill_mode == "maker"


def test_adverse_selection_regime_handles_missing_ewma() -> None:
    signal = AdverseSelectionRegimeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.10,
            realized_vol_to_entry=0.0012,
            ewma_vol_to_entry=None,
            excess_kurtosis_to_entry=1.5,
        )
    )
    assert signal.direction == "BUY_YES"


def test_adverse_selection_regime_handles_missing_kurtosis() -> None:
    signal = AdverseSelectionRegimeConfig().generate_signal(
        _snapshot(
            px_at_entry=100.10,
            realized_vol_to_entry=0.0012,
            ewma_vol_to_entry=0.0013,
            excess_kurtosis_to_entry=None,
        )
    )
    assert signal.direction == "BUY_YES"


def test_strong_momentum_passes_weak_move() -> None:
    signal = StrongMomentumConfig().generate_signal(_snapshot(px_at_entry=100.05))
    assert signal.direction == "PASS"


def test_strong_momentum_trades_strong_move() -> None:
    # 10 bps move → above 8 bps threshold
    signal = StrongMomentumConfig().generate_signal(_snapshot(px_at_entry=100.10))
    assert signal.direction == "BUY_YES"
    assert signal.fill_mode == "taker"
    assert signal.edge > 0.0
    assert signal.estimated_accuracy is not None


def test_strong_momentum_trades_buy_no() -> None:
    signal = StrongMomentumConfig().generate_signal(_snapshot(px_at_entry=99.90))
    assert signal.direction == "BUY_NO"
    assert signal.fill_mode == "taker"


def test_strong_momentum_passes_wide_spread() -> None:
    signal = StrongMomentumConfig().generate_signal(
        _snapshot(px_at_entry=100.10, poly_spread_cents=21.0)
    )
    assert signal.direction == "PASS"


def test_strong_momentum_registered() -> None:
    from pathlib import Path
    from polybot.research.multi_lane_runner import build_lane_specs
    specs = build_lane_specs(
        journal_path=Path("/tmp/test_journal.jsonl"),
        state_path=Path("/tmp/test_state.json"),
    )
    lane_ids = {spec.lane_id for spec in specs}
    assert "strong_momentum" in lane_ids


def test_two_maker_lanes_registered() -> None:
    from pathlib import Path
    from polybot.research.multi_lane_runner import build_lane_specs

    specs = build_lane_specs(
        journal_path=Path("/tmp/test_journal.jsonl"),
        state_path=Path("/tmp/test_state.json"),
    )
    lane_ids = {spec.lane_id for spec in specs}
    assert "spread_compression" in lane_ids
    assert "adverse_selection_regime" in lane_ids


def test_flow_confirmed_specialists_set_expected_allowlists() -> None:
    assert FlowConfirmedSolConfig().asset_allowlist == ("sol",)
    assert FlowConfirmedBtcConfig().asset_allowlist == ("btc",)
    assert FlowConfirmedDogeConfig().asset_allowlist == ("doge",)


def test_new_specialists_expose_expected_profiles() -> None:
    assert MomentumSol5mConfig().asset_allowlist == ("sol",)
    assert ConfluenceSolBtc5mConfig().asset_allowlist == ("sol", "btc")
    assert PolyConfirmationSolDoge5mConfig().asset_allowlist == ("sol", "doge")
    assert Voting5Sol5mConfig().asset_allowlist == ("sol",)


def test_5m_specialists_pass_for_non_5m_windows() -> None:
    snap = _snapshot(duration_minutes=15, asset="sol", px_at_entry=100.08)
    assert MomentumSol5mConfig().generate_signal(snap).direction == "PASS"
    assert ConfluenceSolBtc5mConfig().generate_signal(snap).direction == "PASS"
    assert PolyConfirmationSolDoge5mConfig().generate_signal(snap).direction == "PASS"
    assert Voting5Sol5mConfig().generate_signal(snap).direction == "PASS"


def test_flow_confirmed_2123utc_only_trades_in_premium_block() -> None:
    prime_ws = int(datetime(2026, 4, 13, 21, 0, tzinfo=timezone.utc).timestamp() * 1000)
    off_ws = int(datetime(2026, 4, 13, 20, 0, tzinfo=timezone.utc).timestamp() * 1000)
    config = FlowConfirmed2123UtcConfig()

    prime = config.generate_signal(
        _snapshot(
            duration_minutes=5,
            entry_time_s=120,
            window_start_ms=prime_ws,
            px_at_entry=100.08,
            taker_buy_vol=6000.0,
            taker_sell_vol=2000.0,
        ),
    )
    assert prime.direction == "BUY_YES"

    off = config.generate_signal(
        _snapshot(
            duration_minutes=5,
            entry_time_s=120,
            window_start_ms=off_ws,
            px_at_entry=100.08,
            taker_buy_vol=6000.0,
            taker_sell_vol=2000.0,
        ),
    )
    assert off.direction == "PASS"


def test_sweet_spot_60s_sol_inherits_expected_profile() -> None:
    config = SweetSpot60sSolConfig()
    assert config.lane_model_name == "sweet_spot_60s_sol"
    assert config.asset_allowlist == ("sol",)
    assert config.get_entry_time(5) == 60


def test_new_specialist_lanes_registered() -> None:
    from pathlib import Path
    from polybot.research.multi_lane_runner import build_lane_specs

    specs = build_lane_specs(
        journal_path=Path("/tmp/test_journal.jsonl"),
        state_path=Path("/tmp/test_state.json"),
    )
    lane_ids = {spec.lane_id for spec in specs}
    assert "momentum_sol_5m" in lane_ids
    assert "confluence_sol_btc_5m" in lane_ids
    assert "poly_confirmation_sol_doge_5m" in lane_ids
    assert "flow_confirmed_sol" in lane_ids
    assert "flow_confirmed_btc" in lane_ids
    assert "flow_confirmed_doge" in lane_ids
    assert "flow_confirmed_21_23utc" in lane_ids
    assert "voting_5_sol_5m" in lane_ids
    assert "sweet_spot_60s_sol" in lane_ids
