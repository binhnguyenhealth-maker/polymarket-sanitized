from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from polybot.config import Settings

# F1 fix: v1 dashboard retired 2026-04-17 (see CLAUDE.md). Skip whole file
# cleanly if absent instead of breaking collection. TODO: port to v2 aggregator.
dashboard = pytest.importorskip(
    "polybot.dashboard.btc5m_dashboard",
    reason="v1 dashboard retired; tests pending port to v2 aggregator",
)
from polybot.research.challenger_strategies import (
    DivergenceChallengerConfig,
    VolRegimeMomentumConfig,
    VolSupertrendChallengerConfig,
)
from polybot.research.multi_lane_runner import (
    PAPER_CONTROL_LANE_ID,
    PaperLaneSpec,
    build_lane_runtimes,
    build_lane_specs,
    lane_path,
    register_lane_callbacks,
)
from polybot.research.strategy_config import DecisionSnapshot, StrategyConfig


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _resolved_order(order_id: str, *, pnl: float, asset: str = "btc") -> dict[str, object]:
    return {
        "order_id": order_id,
        "slug": f"{asset}-window-{order_id}",
        "asset": asset,
        "duration_minutes": 5,
        "window_start_iso": "2026-04-10T00:00:00+00:00",
        "direction": "BUY_YES",
        "limit_price": 0.45,
        "size_shares": 10.0,
        "signal_edge": 0.05,
        "signal_confidence": 0.8,
        "created_at_ms": 1_000,
        "status": "RESOLVED",
        "fill_price": 0.45,
        "fill_ts_ms": 2_000,
        "resolution": "UP" if pnl > 0 else "DOWN",
        "pnl": pnl,
        "resolution_ts_ms": 3_000,
        "quote_mode": "momentum",
        "pnl_per_share": pnl / 10.0,
    }


def _decision_snap(**overrides: object) -> DecisionSnapshot:
    payload: dict[str, object] = {
        "asset": "btc",
        "duration_minutes": 5,
        "window_start_ms": 1_000,
        "px_open": 100.0,
        "px_at_entry": 100.8,
        "n_binance_ticks_to_entry": 50,
        "realized_vol_to_entry": 0.001,
        "poly_bid_at_entry": 0.48,
        "poly_ask_at_entry": 0.52,
        "poly_spread_cents": 2.0,
        "chainlink_open": 100.0,
        "entry_time_s": 120,
        "poly_mid_at_entry": 0.50,
        "excess_kurtosis_to_entry": 2.0,
    }
    payload.update(overrides)
    return DecisionSnapshot(**payload)


def test_lane_registry_keeps_control_paths_and_suffixes_challengers(tmp_path: Path) -> None:
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_trade_state.json"

    specs = build_lane_specs(journal_path=journal_path, state_path=state_path)

    assert [spec.lane_id for spec in specs] == [
        PAPER_CONTROL_LANE_ID,
        "momentum_sol_5m",
        "vol_regime_momentum",
        "vol_supertrend_challenger",
        "divergence_challenger",
        "strong_momentum",
        "basis_composite",
        "sniper_15m",
        "high_confidence",
        "confluence",
        "confluence_sol_btc_5m",
        "poly_confirmation",
        "poly_confirmation_sol_doge_5m",
        "flow_confirmed",
        "flow_confirmed_sol",
        "flow_confirmed_btc",
        "flow_confirmed_doge",
        "flow_confirmed_21_23utc",
        "spread_compression",
        "adverse_selection_regime",
        "basis_sol_xrp",
        "basis_15m",
        "basis_no_bnb_eth",
        "mean_reversion",
        "time_of_day",
        "voting_5",
        "voting_5_sol_5m",
        "voting_6",
        "voting_7",
        "composite_filter",
        "composite_voting",
        "book_confirmed",
        "composite_book",
        "sweet_spot_mid",
        "sweet_spot_60s",
        "sweet_spot_60s_sol",
        "sweet_spot_15m",
        "xrp_btc_15m",
        "full_stack",
        "buy_no_15m",
        "hour_12_utc",
        "win_streak",
        "late_entry_5m",
        "candle_sniper",
        "candle_sniper_maker",
        "hourly_sniper_1h",
        "daily_sniper_1440",
        "contrarian_extreme",
        "voting_6_maker",
        "strong_momentum_maker",
        "hour_12_maker",
    ]
    assert specs[0].journal_path == journal_path
    assert specs[0].state_path == state_path
    assert specs[1].journal_path == tmp_path / "paper_trades_momentum_sol_5m.jsonl"
    assert specs[2].journal_path == tmp_path / "paper_trades_vol_regime_momentum.jsonl"
    assert specs[3].journal_path == tmp_path / "paper_trades_vol_supertrend_challenger.jsonl"
    assert specs[4].journal_path == tmp_path / "paper_trades_divergence_challenger.jsonl"
    assert specs[5].journal_path == tmp_path / "paper_trades_strong_momentum.jsonl"
    assert specs[6].journal_path == tmp_path / "paper_trades_basis_composite.jsonl"
    assert specs[0].strategy_factory is not VolRegimeMomentumConfig
    assert specs[2].strategy_factory is VolRegimeMomentumConfig
    assert specs[3].strategy_factory is VolSupertrendChallengerConfig
    assert specs[4].strategy_factory is DivergenceChallengerConfig
    assert lane_path(journal_path, "challenger_1") == tmp_path / "paper_trades_challenger_1.jsonl"
    assert lane_path(state_path, "challenger_1") == tmp_path / "paper_trade_state_challenger_1.json"


def test_register_lane_callbacks_fans_out_recorder_callbacks() -> None:
    class FakeRecorder:
        def __init__(self) -> None:
            self.discovery_callbacks: list[object] = []
            self.entry_callbacks: list[object] = []
            self.cycle_callbacks: list[object] = []
            self.resolution_callbacks: list[object] = []

        def on_discovery(self, cb) -> None:
            self.discovery_callbacks.append(cb)

        def on_entry(self, cb) -> None:
            self.entry_callbacks.append(cb)

        def on_cycle(self, cb) -> None:
            self.cycle_callbacks.append(cb)

        def on_resolution(self, cb) -> None:
            self.resolution_callbacks.append(cb)

    async def _noop(*args, **kwargs) -> None:
        return None

    recorder = FakeRecorder()
    runtimes = [
        SimpleNamespace(engine=SimpleNamespace(on_discovery=_noop, on_entry=_noop, check_fills=_noop, on_resolution=_noop)),
        SimpleNamespace(engine=SimpleNamespace(on_discovery=_noop, on_entry=_noop, check_fills=_noop, on_resolution=_noop)),
    ]

    register_lane_callbacks(recorder, runtimes)

    assert len(recorder.discovery_callbacks) == 2
    assert len(recorder.entry_callbacks) == 2
    assert len(recorder.cycle_callbacks) == 2
    assert len(recorder.resolution_callbacks) == 2


def test_load_paper_trades_reads_lane_specific_files(tmp_path: Path, monkeypatch) -> None:
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_trade_state.json"
    challenger_journal = tmp_path / "paper_trades_challenger_1.jsonl"
    challenger_state = tmp_path / "paper_trade_state_challenger_1.json"

    _write_jsonl(
        journal_path,
        [{"event": "resolve", "order": _resolved_order("control", pnl=1.25, asset="btc")}],
    )
    _write_json(state_path, {"orders": {}, "total_passes": 2})
    _write_jsonl(
        challenger_journal,
        [{"event": "resolve", "order": _resolved_order("challenger", pnl=-0.75, asset="eth")}],
    )
    _write_json(challenger_state, {"orders": {}, "total_passes": 1})

    monkeypatch.setattr(dashboard, "PAPER_TRADES_PATH", journal_path)
    monkeypatch.setattr(dashboard, "PAPER_STATE_PATH", state_path)
    monkeypatch.setattr(dashboard, "_paper_cache", {})
    monkeypatch.setattr(dashboard, "_paper_cache_mtime", {})
    monkeypatch.setattr(dashboard, "_paper_state_cache_mtime", {})

    control = dashboard._load_paper_trades()
    challenger = dashboard._load_paper_trades("challenger_1")

    assert [trade["order_id"] for trade in control["trades"]] == ["control"]
    assert [trade["order_id"] for trade in challenger["trades"]] == ["challenger"]
    assert control["state"]["total_passes"] == 2
    assert challenger["state"]["total_passes"] == 1


def test_dashboard_uses_registry_spec_for_lane_paths(tmp_path: Path, monkeypatch) -> None:
    custom_journal = tmp_path / "custom_live.jsonl"
    custom_state = tmp_path / "custom_live.json"
    monkeypatch.setattr(dashboard, "PAPER_TRADES_PATH", tmp_path / "paper_trades.jsonl")
    monkeypatch.setattr(dashboard, "PAPER_STATE_PATH", tmp_path / "paper_trade_state.json")
    monkeypatch.setattr(
        dashboard,
        "build_lane_specs",
        lambda *, journal_path, state_path: (
            PaperLaneSpec(
                lane_id="custom_lane",
                label="Custom Lane",
                enabled=True,
                journal_path=custom_journal,
                state_path=custom_state,
                strategy_factory=StrategyConfig,
            ),
        ),
    )

    assert dashboard._paper_paths_for_lane("custom_lane") == (custom_journal, custom_state)


def test_dashboard_since_filter_uses_order_creation_time(tmp_path: Path, monkeypatch) -> None:
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_trade_state.json"
    monkeypatch.setattr(dashboard, "PAPER_TRADES_PATH", journal_path)
    monkeypatch.setattr(dashboard, "PAPER_STATE_PATH", state_path)
    monkeypatch.setattr(dashboard, "_paper_cache", {})
    monkeypatch.setattr(dashboard, "_paper_cache_mtime", {})
    monkeypatch.setattr(dashboard, "_paper_state_cache_mtime", {})

    old_trade = _resolved_order("old", pnl=1.25)
    old_trade["created_at_ms"] = 1_000
    old_trade["fill_ts_ms"] = 1_500
    old_trade["resolution_ts_ms"] = 8_000

    new_trade = _resolved_order("new", pnl=-0.75)
    new_trade["created_at_ms"] = 3_000
    new_trade["fill_ts_ms"] = 3_500
    new_trade["resolution_ts_ms"] = 9_000

    _write_jsonl(
        journal_path,
        [
            {"event": "resolve", "order": old_trade},
            {"event": "resolve", "order": new_trade},
        ],
    )
    _write_json(
        state_path,
        {
            "orders": {
                "old-pending": {
                    "order_id": "old-pending",
                    "asset": "btc",
                    "duration_minutes": 5,
                    "status": "PENDING",
                    "created_at_ms": 1_100,
                },
                "new-pending": {
                    "order_id": "new-pending",
                    "asset": "btc",
                    "duration_minutes": 5,
                    "status": "PENDING",
                    "created_at_ms": 3_100,
                },
            }
        },
    )

    client = TestClient(dashboard.app)
    payload = client.get("/api/intelligence?since=2000").json()

    assert payload["heartbeat"]["total_resolves"] == 1
    assert payload["heartbeat"]["pending"] == 1
    assert [row["window_id"] for row in payload["recent"]] == ["btc-window-new"]
    control_lane = next(item for item in payload["lane_comparison"] if item["lane_id"] == PAPER_CONTROL_LANE_ID)
    assert control_lane["resolved"] == 1
    assert control_lane["pending"] == 1


def test_build_lane_runtimes_wraps_simple_lanes_for_adaptive_weights(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ADAPTIVE_WEIGHTS_ENABLED", "true")
    monkeypatch.delenv("REGIME_ROUTING_ENABLED", raising=False)
    monkeypatch.delenv("KELLY_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("LANE_CONSOLIDATION_ENABLED", raising=False)

    settings = Settings(
        paper_trading_journal_path=str(tmp_path / "paper_trades.jsonl"),
        paper_trading_state_path=str(tmp_path / "paper_trade_state.json"),
    )
    runtimes = build_lane_runtimes(settings)
    control_runtime = next(rt for rt in runtimes if rt.spec.lane_id == PAPER_CONTROL_LANE_ID)

    signal = control_runtime.engine.strategy.generate_signal(_decision_snap())

    assert signal.direction == "BUY_YES"
    assert control_runtime.engine.strategy._last_voter_scores == {
        PAPER_CONTROL_LANE_ID: (1.0, "BUY_YES"),
    }


def test_dashboard_defaults_to_control_lane_and_lists_discovered_lanes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_trade_state.json"
    challenger_journal = tmp_path / "paper_trades_challenger_1.jsonl"
    challenger_state = tmp_path / "paper_trade_state_challenger_1.json"

    _write_jsonl(
        journal_path,
        [{"event": "resolve", "order": _resolved_order("control", pnl=1.0)}],
    )
    _write_json(state_path, {"orders": {}, "total_passes": 0})
    _write_jsonl(
        challenger_journal,
        [{"event": "resolve", "order": _resolved_order("challenger", pnl=-0.5)}],
    )
    _write_json(challenger_state, {"orders": {}, "total_passes": 0})

    monkeypatch.setattr(dashboard, "PAPER_TRADES_PATH", journal_path)
    monkeypatch.setattr(dashboard, "PAPER_STATE_PATH", state_path)
    monkeypatch.setattr(dashboard, "_paper_cache", {})
    monkeypatch.setattr(dashboard, "_paper_cache_mtime", {})
    monkeypatch.setattr(dashboard, "_paper_state_cache_mtime", {})

    client = TestClient(dashboard.app)

    default_resp = client.get("/api/intelligence")
    assert default_resp.status_code == 200
    default_data = default_resp.json()
    assert default_data["filter_lane"] == PAPER_CONTROL_LANE_ID
    assert default_data["selected_lane_label"] == "Momentum Control"
    lane_ids = [lane["lane_id"] for lane in default_data["lanes"]]
    assert PAPER_CONTROL_LANE_ID in lane_ids
    assert "divergence_challenger" in lane_ids
    assert "vol_regime_momentum" in lane_ids
    assert "vol_supertrend_challenger" in lane_ids
    # Unregistered files on disk should NOT appear as lanes
    assert "challenger_1" not in lane_ids
    assert default_data["lane_comparison"][0]["lane_id"] == PAPER_CONTROL_LANE_ID
    assert default_data["pnl_actual"] == 1.0

    # Requesting an unregistered lane falls back to control
    challenger_resp = client.get("/api/intelligence?lane=challenger_1")
    assert challenger_resp.status_code == 200
    challenger_data = challenger_resp.json()
    assert challenger_data["filter_lane"] == PAPER_CONTROL_LANE_ID
