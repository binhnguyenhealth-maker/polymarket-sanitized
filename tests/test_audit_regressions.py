from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

# F1 fix: v1 dashboard retired 2026-04-17 (see CLAUDE.md). Skip whole file
# cleanly if absent instead of breaking collection. TODO: port to v2 aggregator.
dashboard = pytest.importorskip(
    "polybot.dashboard.btc5m_dashboard",
    reason="v1 dashboard retired; tests pending port to v2 aggregator",
)
import strategy_lab  # conftest.py puts scripts/ on sys.path
from polybot.research.five_min_recorder import FiveMinRecorder, MarketInfo, WindowBuffer
from polybot.research.paper_trade_store import PaperOrder, PaperTradeStore
from polybot.research.paper_trading_engine import PaperTradingEngine
from polybot.research.strategy_sim import dynamic_taker_fee
from polybot.research.strategy_config import Signal


class _FixedSignalConfig:
    def __init__(self, direction: str, *, edge: float = 0.10) -> None:
        self.entry_time_s = 60
        self.flatten_time_s = 270
        self.half_spread = 0.03
        self._signal = Signal(direction=direction, edge=edge, confidence=0.9)

    def generate_signal(self, _snap: object, **kwargs: object) -> Signal:
        return self._signal

    def compute_midpoint(self, asset: str, bias_tracker: object = None) -> float:
        return 0.50


def _window_start() -> datetime:
    return datetime(2026, 4, 8, 12, 0, 0, tzinfo=timezone.utc)


def _base_observation(*, resolution: str) -> dict[str, object]:
    ws = _window_start()
    ws_ms = int(ws.timestamp() * 1000)
    return {
        "window_id": "btc-5m-2026-04-08T12:00:00+00:00",
        "window_start": ws.isoformat(),
        "resolution": resolution,
        "asset": "btc",
        "duration_minutes": 5,
        "binance_prices": [
            [ws_ms, 100.0],
            [ws_ms + 30_000, 100.1],
            [ws_ms + 60_000, 100.3],
            [ws_ms + 120_000, 100.4],
            [ws_ms + 270_000, 100.2],
            [ws_ms + 300_000, 100.2],
        ],
        "polymarket_best_bid": [],
        "polymarket_best_ask": [],
    }


@pytest.mark.parametrize(
    ("direction", "resolution", "book_key", "exit_value"),
    [
        ("BUY_YES", "UP", "polymarket_best_bid", 0.50),
        ("BUY_NO", "DOWN", "polymarket_best_ask", 0.50),
    ],
)
def test_simulate_window_uses_dynamic_taker_fees_for_hold_and_flatten(
    direction: str,
    resolution: str,
    book_key: str,
    exit_value: float,
) -> None:
    obs = _base_observation(resolution=resolution)
    ws_ms = int(_window_start().timestamp() * 1000)
    obs[book_key] = [[ws_ms + 270_000, exit_value]]

    result = strategy_lab.simulate_window(obs, _FixedSignalConfig(direction))

    if direction == "BUY_YES":
        fair_value = 0.60
        our_bid = math.floor((fair_value - 0.03) / strategy_lab.TICK_SIZE) * strategy_lab.TICK_SIZE
    else:
        fair_value = 0.40
        our_bid = math.floor(((1.0 - fair_value) - 0.03) / strategy_lab.TICK_SIZE) * strategy_lab.TICK_SIZE
    our_bid = max(our_bid, strategy_lab.TICK_SIZE)
    # Maker entry has 0% fee — pnl_hold = payout - fill_price
    expected_hold = round(1.0 - our_bid, 4)

    if direction == "BUY_YES":
        expected_flatten = round(exit_value * (1.0 - dynamic_taker_fee(exit_value)) - our_bid, 4)
        legacy_flatten = round(exit_value * 0.98 - our_bid, 4)
    else:
        expected_flatten = round((1.0 - exit_value) * (1.0 - dynamic_taker_fee(exit_value)) - our_bid, 4)
        legacy_flatten = round((1.0 - exit_value) * 0.98 - our_bid, 4)

    assert result.pnl_hold == pytest.approx(expected_hold)
    assert result.pnl_flatten == pytest.approx(expected_flatten)
    assert result.pnl_flatten != pytest.approx(legacy_flatten)


def test_paper_trade_store_zero_pnl_does_not_count_as_win_or_loss(tmp_path: Path) -> None:
    store = PaperTradeStore(tmp_path / "paper_trades.jsonl", tmp_path / "paper_trade_state.json")
    order = PaperOrder(
        order_id="order-1",
        slug="btc-window",
        asset="btc",
        duration_minutes=5,
        window_start_iso=_window_start().isoformat(),
        direction="BUY_YES",
        limit_price=0.50,
        size_shares=10.0,
        signal_edge=0.03,
        signal_confidence=0.8,
        created_at_ms=int(_window_start().timestamp() * 1000),
        status="FILLED",
        fill_price=0.50,
        fill_ts_ms=int(_window_start().timestamp() * 1000),
    )

    store.create_order(order)
    store.mark_resolved(order.order_id, "UP", 0.0, int(_window_start().timestamp() * 1000) + 300_000)

    assert store.total_wins == 0
    assert store.total_losses == 0
    assert store.get_summary()["win_rate"] is None


def test_paper_trading_engine_records_passes_in_state(tmp_path: Path) -> None:
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_trade_state.json"
    store = PaperTradeStore(journal_path, state_path)
    strategy = SimpleNamespace(
        generate_signal=lambda _snap, **kw: Signal("PASS", 0.0, 0.0),
        compute_midpoint=lambda asset, bt=None: 0.50,
    )
    engine = PaperTradingEngine(store, strategy)

    ws = _window_start()
    ws_ms = int(ws.timestamp() * 1000)
    buf = SimpleNamespace(
        binance_trades=[
            [ws_ms, 100.0],
            [ws_ms + 30_000, 100.1],
            [ws_ms + 60_000, 100.2],
        ],
        polymarket_best_bid=[],
        polymarket_best_ask=[],
        polymarket_bid_depth=[],
        polymarket_ask_depth=[],
        chainlink_prices=[],
    )
    market = SimpleNamespace(asset="btc", duration_minutes=5, window_start=ws)

    asyncio.run(engine.on_entry("btc-window", buf, market))

    saved_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved_state["total_passes"] == 1
    assert store.get_summary()["passes"] == 1
    assert store.get_active_orders() == []


def _paper_order(
    order_id: str,
    *,
    fill_price: float,
    size_shares: float,
    pnl: float | None = None,
    resolution: str | None = None,
    fill_ts_ms: int = 1,
    resolution_ts_ms: int | None = None,
    status: str | None = None,
    **extra: object,
) -> dict[str, object]:
    order = PaperOrder(
        order_id=order_id,
        slug=f"window-{order_id}",
        asset="btc",
        duration_minutes=5,
        window_start_iso=_window_start().isoformat(),
        direction="BUY_YES",
        limit_price=fill_price,
        size_shares=size_shares,
        signal_edge=0.03,
        signal_confidence=0.8,
        created_at_ms=fill_ts_ms,
        status=status or ("FILLED" if pnl is None else "RESOLVED"),
        fill_price=fill_price,
        fill_ts_ms=fill_ts_ms,
        resolution=resolution,
        pnl=pnl,
        resolution_ts_ms=resolution_ts_ms,
        **extra,
    )
    return asdict(order)


def _recorder_status(*, binance: bool, polymarket: bool, updated_at_ms: int | None = None) -> dict[str, object]:
    return {
        "updated_at_ms": updated_at_ms or int(time.time() * 1000),
        "active_window_count": 1 if (binance or polymarket) else 0,
        "binance_connected_assets": ["BTC"] if binance else [],
        "polymarket_connected_assets": ["BTC"] if polymarket else [],
    }


@pytest.fixture
def dashboard_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    journal_path = tmp_path / "paper_trades.jsonl"
    state_path = tmp_path / "paper_trade_state.json"
    status_path = tmp_path / "recorder_status.json"
    monkeypatch.setattr(dashboard, "PAPER_TRADES_PATH", journal_path)
    monkeypatch.setattr(dashboard, "PAPER_STATE_PATH", state_path)
    monkeypatch.setattr(dashboard, "RECORDER_STATUS_PATH", status_path)
    monkeypatch.setattr(dashboard, "LOG_PATH", tmp_path / "btc5m_recorder.log")
    monkeypatch.setattr(dashboard, "OBS_PATH", tmp_path / "five_min_observations.jsonl")
    monkeypatch.setattr(dashboard, "_paper_cache", {})
    monkeypatch.setattr(dashboard, "_paper_cache_mtime", None)
    monkeypatch.setattr(dashboard, "_paper_state_cache_mtime", None)
    return TestClient(dashboard.app)


def test_dashboard_intelligence_reports_distinct_pnl_scenarios(dashboard_client: TestClient) -> None:
    journal_path = dashboard.PAPER_TRADES_PATH
    state_path = dashboard.PAPER_STATE_PATH
    dashboard.RECORDER_STATUS_PATH.write_text(
        json.dumps(_recorder_status(binance=True, polymarket=True)),
        encoding="utf-8",
    )

    journal_entries = [
        {"event": "fill", "order": _paper_order("a", fill_price=0.40, size_shares=10.0, fill_ts_ms=1_000)},
        {
            "event": "resolve",
            "order": _paper_order(
                "a",
                fill_price=0.40,
                size_shares=10.0,
                pnl=3.50,
                resolution="UP",
                fill_ts_ms=1_000,
                resolution_ts_ms=2_000,
            ),
        },
        {"event": "fill", "order": _paper_order("b", fill_price=0.70, size_shares=10.0, fill_ts_ms=3_000)},
        {
            "event": "resolve",
            "order": _paper_order(
                "b",
                fill_price=0.70,
                size_shares=10.0,
                pnl=-4.25,
                resolution="DOWN",
                fill_ts_ms=3_000,
                resolution_ts_ms=4_000,
            ),
        },
        {"event": "fill", "order": _paper_order("c", fill_price=0.55, size_shares=9.0, fill_ts_ms=5_000)},
    ]
    journal_path.write_text(
        "\n".join(json.dumps(entry) for entry in journal_entries),
        encoding="utf-8",
    )
    state_path.write_text(json.dumps({"total_passes": 2}), encoding="utf-8")

    response = dashboard_client.get("/api/intelligence")
    assert response.status_code == 200
    payload = response.json()

    assert payload["pnl_best"] > payload["pnl_actual"] > payload["pnl_worst"]
    scenarios = payload["scenarios"]
    assert "FILLED_MAKER" in scenarios
    assert "EXPIRED" in scenarios
    assert scenarios["FILLED_MAKER"] >= 2  # at least the 2 resolved fills
    assert payload["passes"] == 2
    assert payload["sources"] == {"binance": True, "polymarket": True}
    assert "pnl_curve_actual" not in payload


def test_dashboard_index_limits_model_filter_to_momentum(dashboard_client: TestClient) -> None:
    html = dashboard_client.get("/").text

    # Signal dropdown removed — model is derived from lane automatically
    assert 'model-select' not in html
    assert 'option value="depth_contrarian"' not in html
    assert 'option value="combo"' not in html
    assert '/static/dashboard.js' in html


def test_dashboard_intelligence_surfaces_sensor_metrics_and_voids(dashboard_client: TestClient) -> None:
    journal_path = dashboard.PAPER_TRADES_PATH
    state_path = dashboard.PAPER_STATE_PATH

    journal_entries = []
    sensor_rows = [
        ("a", 0.40, 10.0, 3.50, "UP", 0.55, 0.45, True, 30.0, -12.0, 0.35),
        ("b", 0.52, 10.0, -1.00, "DOWN", 0.52, 0.50, False, 20.0, 8.0, -0.10),
        ("c", 0.48, 10.0, 1.50, "UP", 0.58, 0.46, True, 40.0, -18.0, 0.15),
        ("d", 0.51, 10.0, -0.50, "DOWN", 0.51, 0.49, False, 10.0, 4.0, -0.05),
        ("e", 0.50, 10.0, None, None, 0.56, 0.44, True, 50.0, -30.0, None),
    ]
    for idx, (order_id, fill_price, size_shares, pnl, resolution, fair_value, posterior, adverse, seconds_resting, markout_30s, pnl_per_share) in enumerate(sensor_rows, start=1):
        fill_ts_ms = idx * 1_000
        journal_entries.append(
            {
                "event": "fill",
                "order": _paper_order(
                    order_id,
                    fill_price=fill_price,
                    size_shares=size_shares,
                    fill_ts_ms=fill_ts_ms,
                    fair_value=fair_value,
                    posterior_after_fill=posterior,
                    adversely_selected=adverse,
                    seconds_resting=seconds_resting,
                    post_fill_move_30s_bps=markout_30s,
                    pnl_per_share=pnl_per_share,
                    total_window_move_bps=25.0,
                ),
            }
        )
        terminal_event = "void" if order_id == "e" else "resolve"
        journal_entries.append(
            {
                "event": terminal_event,
                "order": _paper_order(
                    order_id,
                    fill_price=fill_price,
                    size_shares=size_shares,
                    pnl=pnl,
                    resolution=resolution,
                    fill_ts_ms=fill_ts_ms,
                    resolution_ts_ms=fill_ts_ms + 500,
                    status="VOIDED" if terminal_event == "void" else "RESOLVED",
                    fair_value=fair_value,
                    posterior_after_fill=posterior,
                    adversely_selected=adverse,
                    seconds_resting=seconds_resting,
                    post_fill_move_30s_bps=markout_30s,
                    pnl_per_share=pnl_per_share,
                    total_window_move_bps=25.0,
                ),
            }
        )

    journal_entries.append(
        {"event": "expire", "order": _paper_order("x", fill_price=0.60, size_shares=5.0, status="EXPIRED")}
    )
    journal_path.write_text("\n".join(json.dumps(entry) for entry in journal_entries), encoding="utf-8")
    state_path.write_text(
        json.dumps(
            {
                "total_passes": 3,
                "orders": {
                    "pending-1": {
                        "order_id": "pending-1",
                        "slug": "window-pending-1",
                        "asset": "btc",
                        "duration_minutes": 5,
                        "window_start_iso": _window_start().isoformat(),
                        "direction": "BUY_YES",
                        "limit_price": 0.49,
                        "size_shares": 10.0,
                        "signal_edge": 0.03,
                        "signal_confidence": 0.8,
                        "created_at_ms": 9_999,
                        "status": "PENDING",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    response = dashboard_client.get("/api/intelligence")
    assert response.status_code == 200
    payload = response.json()

    assert payload["avg_seconds_resting"] == pytest.approx(30.0)
    assert payload["avg_post_fill_move_30s_bps"] == pytest.approx(-9.6)
    assert payload["adverse_selection_count"] == 3
    assert payload["adverse_selection_pct"] == pytest.approx(60.0)
    assert payload["avg_posterior_shift"] == pytest.approx(0.076, abs=1e-4)
    assert payload["total_voided"] == 1
    assert payload["avg_pnl_per_share"] == pytest.approx(0.0875)
    assert payload["scenarios"]["VOIDED"] == 1
    assert payload["scenarios"]["PENDING"] == 1
    assert any("Adverse selection 60%" in risk["msg"] for risk in payload["risks"])
    # Recent windows now show taker-relevant fields instead of maker fields
    assert payload["recent"][-1]["fill_price"] is not None
    assert payload["recent"][-1]["signal"] in ("BUY_YES", "BUY_NO")
    assert payload["recent"][-1]["filled"] is True


def test_dashboard_spread_breakdown_dedupes_terminal_orders(dashboard_client: TestClient) -> None:
    journal_path = dashboard.PAPER_TRADES_PATH
    state_path = dashboard.PAPER_STATE_PATH

    journal_entries = [
        {
            "event": "fill",
            "order": _paper_order(
                "a",
                fill_price=0.40,
                size_shares=10.0,
                fill_ts_ms=1_000,
                half_spread_used=0.03,
            ),
        },
        {
            "event": "resolve",
            "order": _paper_order(
                "a",
                fill_price=0.40,
                size_shares=10.0,
                pnl=3.50,
                resolution="UP",
                fill_ts_ms=1_000,
                resolution_ts_ms=2_000,
                half_spread_used=0.03,
            ),
        },
        {
            "event": "expire",
            "order": _paper_order(
                "b",
                fill_price=0.55,
                size_shares=8.0,
                status="EXPIRED",
                half_spread_used=0.03,
            ),
        },
    ]
    journal_path.write_text("\n".join(json.dumps(entry) for entry in journal_entries), encoding="utf-8")
    state_path.write_text(json.dumps({"orders": {}, "total_passes": 0}), encoding="utf-8")

    response = dashboard_client.get("/api/intelligence")
    assert response.status_code == 200
    payload = response.json()

    bucket = next(item for item in payload["spread_breakdown"] if item["half_spread"] == "0.03")
    assert bucket["orders"] == 2
    assert bucket["fills"] == 1
    assert bucket["fill_rate"] == pytest.approx(50.0)


def test_dashboard_filters_stale_terminal_state_from_rollups(dashboard_client: TestClient) -> None:
    journal_path = dashboard.PAPER_TRADES_PATH
    state_path = dashboard.PAPER_STATE_PATH

    journal_entries = [
        {
            "event": "fill",
            "order": _paper_order(
                "a",
                fill_price=0.40,
                size_shares=10.0,
                fill_ts_ms=1_000,
                half_spread_used=0.03,
            ),
        },
        {
            "event": "resolve",
            "order": _paper_order(
                "a",
                fill_price=0.40,
                size_shares=10.0,
                pnl=3.50,
                resolution="UP",
                fill_ts_ms=1_000,
                resolution_ts_ms=2_000,
                half_spread_used=0.03,
            ),
        },
    ]
    journal_path.write_text("\n".join(json.dumps(entry) for entry in journal_entries), encoding="utf-8")
    state_path.write_text(
        json.dumps(
            {
                "total_passes": 0,
                "orders": {
                    "a": {
                        **_paper_order(
                            "a",
                            fill_price=0.40,
                            size_shares=10.0,
                            status="PENDING",
                            half_spread_used=0.03,
                        ),
                    },
                    "live-pending": {
                        **_paper_order(
                            "live-pending",
                            fill_price=0.45,
                            size_shares=8.0,
                            status="PENDING",
                            half_spread_used=0.03,
                        ),
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    response = dashboard_client.get("/api/intelligence")
    assert response.status_code == 200
    payload = response.json()

    bucket = next(item for item in payload["spread_breakdown"] if item["half_spread"] == "0.03")
    assert bucket["orders"] == 2
    assert bucket["fills"] == 1
    assert payload["scenarios"]["PENDING"] == 1


def test_dashboard_fill_time_uses_duration_override_for_daily_windows(
    dashboard_client: TestClient,
) -> None:
    journal_path = dashboard.PAPER_TRADES_PATH
    state_path = dashboard.PAPER_STATE_PATH
    ws = _window_start()
    fill_ts_ms = int(ws.timestamp() * 1000) + 7_200_000  # 2h after window start

    journal_entries = [
        {
            "event": "fill",
            "order": {
                **_paper_order(
                    "daily-a",
                    fill_price=0.40,
                    size_shares=10.0,
                    fill_ts_ms=fill_ts_ms,
                    status="FILLED",
                ),
                "duration_minutes": 1440,
                "window_start_iso": ws.isoformat(),
            },
        },
        {
            "event": "resolve",
            "order": {
                **_paper_order(
                    "daily-a",
                    fill_price=0.40,
                    size_shares=10.0,
                    pnl=3.5,
                    resolution="UP",
                    fill_ts_ms=fill_ts_ms,
                    resolution_ts_ms=fill_ts_ms + 1_000,
                ),
                "duration_minutes": 1440,
                "window_start_iso": ws.isoformat(),
            },
        },
    ]
    journal_path.write_text("\n".join(json.dumps(entry) for entry in journal_entries), encoding="utf-8")
    state_path.write_text(json.dumps({"orders": {}, "total_passes": 0}), encoding="utf-8")

    response = dashboard_client.get("/api/intelligence?duration=1440")
    assert response.status_code == 200
    payload = response.json()

    assert payload["avg_fill_time_s"] == pytest.approx(3600.0)


def test_dashboard_intelligence_zero_trades_marks_sources_not_live(dashboard_client: TestClient) -> None:
    response = dashboard_client.get("/api/intelligence")
    assert response.status_code == 200
    payload = response.json()

    assert payload["checks"]["all_sources_live"] is False
    assert payload["sources"] == {"binance": False, "polymarket": False}
    score, total = (int(part) for part in payload["go_score"].split("/"))
    assert total == 8
    assert score <= 5


def test_dashboard_normalizes_live_active_orders_and_heartbeat_sources(
    dashboard_client: TestClient,
) -> None:
    dashboard.PAPER_STATE_PATH.write_text(
        json.dumps(
            {
                "active_orders": {
                    "slug-1": {
                        "order_id": "order-1",
                        "slug": "slug-1",
                        "status": "PENDING",
                        "asset": "btc",
                        "duration_minutes": 5,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    dashboard.RECORDER_STATUS_PATH.write_text(
        json.dumps(_recorder_status(binance=True, polymarket=False)),
        encoding="utf-8",
    )

    payload = dashboard_client.get("/api/intelligence").json()

    assert payload["heartbeat"]["pending"] == 1
    assert payload["sources"] == {"binance": True, "polymarket": False}
    control_lane = next(item for item in payload["lane_comparison"] if item["lane_id"] == "momentum_control")
    assert control_lane["pending"] == 1


def test_dashboard_bias_summary_stays_neutral_before_activation(
    dashboard_client: TestClient,
) -> None:
    journal_path = dashboard.PAPER_TRADES_PATH
    state_path = dashboard.PAPER_STATE_PATH

    journal_entries = [
        {
            "event": "resolve",
            "order": _paper_order(
                "bias-a",
                fill_price=0.40,
                size_shares=10.0,
                pnl=6.0,
                resolution="UP",
                fill_ts_ms=1_000,
                resolution_ts_ms=2_000,
            ),
        },
        {
            "event": "resolve",
            "order": _paper_order(
                "bias-b",
                fill_price=0.40,
                size_shares=10.0,
                pnl=-4.0,
                resolution="DOWN",
                fill_ts_ms=3_000,
                resolution_ts_ms=4_000,
            ),
        },
        {
            "event": "resolve",
            "order": _paper_order(
                "bias-c",
                fill_price=0.40,
                size_shares=10.0,
                pnl=6.0,
                resolution="UP",
                fill_ts_ms=5_000,
                resolution_ts_ms=6_000,
            ),
        },
    ]
    journal_path.write_text("\n".join(json.dumps(entry) for entry in journal_entries), encoding="utf-8")
    state_path.write_text(json.dumps({"orders": {}, "total_passes": 0}), encoding="utf-8")

    response = dashboard_client.get("/api/intelligence")
    assert response.status_code == 200
    payload = response.json()

    assert payload["bias_correction"]["global_n"] == 3
    assert payload["bias_correction"]["active_mode"] == "none"
    assert payload["bias_correction"]["global_bias"] == pytest.approx(0.50)
    assert payload["bias_correction"]["per_asset"]["btc"]["bias"] == pytest.approx(0.50)


def test_dashboard_model_filter_scopes_heartbeat_counts(
    dashboard_client: TestClient,
) -> None:
    journal_path = dashboard.PAPER_TRADES_PATH
    state_path = dashboard.PAPER_STATE_PATH

    journal_entries = [
        {
            "event": "fill",
            "order": _paper_order(
                "codex-fill",
                fill_price=0.40,
                size_shares=10.0,
                fill_ts_ms=1_000,
                quote_mode="momentum",
            ),
        },
        {
            "event": "resolve",
            "order": _paper_order(
                "momentum-fill",
                fill_price=0.40,
                size_shares=10.0,
                pnl=6.0,
                resolution="UP",
                fill_ts_ms=1_000,
                resolution_ts_ms=2_000,
                quote_mode="momentum",
            ),
        },
        {
            "event": "fill",
            "order": _paper_order(
                "depth-fill",
                fill_price=0.45,
                size_shares=10.0,
                fill_ts_ms=3_000,
                quote_mode="depth_contrarian",
            ),
        },
        {
            "event": "resolve",
            "order": _paper_order(
                "depth-fill",
                fill_price=0.45,
                size_shares=10.0,
                pnl=5.5,
                resolution="UP",
                fill_ts_ms=3_000,
                resolution_ts_ms=4_000,
                quote_mode="depth_contrarian",
            ),
        },
        {
            "event": "expire",
            "order": _paper_order(
                "combo-expire",
                fill_price=0.55,
                size_shares=8.0,
                status="EXPIRED",
                quote_mode="combo",
            ),
        },
    ]
    journal_path.write_text("\n".join(json.dumps(entry) for entry in journal_entries), encoding="utf-8")
    state_path.write_text(json.dumps({"orders": {}, "total_passes": 0}), encoding="utf-8")

    momentum = dashboard_client.get("/api/intelligence?model=momentum").json()
    combo = dashboard_client.get("/api/intelligence?model=combo").json()

    assert momentum["heartbeat"]["total_fills"] == 1
    assert momentum["heartbeat"]["total_expired"] == 0
    assert momentum["heartbeat"]["total_resolves"] == 1

    assert combo["heartbeat"]["total_fills"] == 0
    assert combo["heartbeat"]["total_expired"] == 1
    assert combo["heartbeat"]["total_resolves"] == 0


def test_dashboard_html_uses_time_based_heartbeat_and_two_source_header() -> None:
    """Verify dashboard frontend files contain required UI elements."""
    template_dir = Path(dashboard.__file__).parent
    html = (template_dir / "templates" / "dashboard.html").read_text()
    css = (template_dir / "static" / "dashboard.css").read_text()
    js = (template_dir / "static" / "dashboard.js").read_text()

    assert ".badge.caution" in css
    assert "function parseUTCTime" in js
    assert ".heartbeat-dot.stale" in css
    assert "['binance','polymarket']" in js
    assert "Avg resting" in js
    assert "Avg PnL/share" in js
    assert "<th>Edge</th>" in html
    assert "<th>Acc</th>" in html
    assert "<th>Price</th>" in html
    assert "chainlink" not in html.lower()


def test_save_window_skips_duplicate_window_id(tmp_path: Path) -> None:
    observations_path = tmp_path / "five_min_observations.jsonl"
    ticks_path = tmp_path / "ticks"
    window_start = _window_start()
    market = MarketInfo(
        market_id="market-1",
        condition_id="condition-1",
        slug="btc-updown-5m-1775736000",
        yes_token_id="yes-token",
        no_token_id="no-token",
        window_start=window_start,
        window_end=window_start,
        asset="btc",
        duration_minutes=5,
        resolution_source="binance",
    )

    recorder = FiveMinRecorder(
        observations_path=str(observations_path),
        ticks_path=str(ticks_path),
        target_windows=1,
    )
    buf = WindowBuffer(market)
    buf.add_binance_trade(int(window_start.timestamp() * 1000), 100.0, 1.0)
    asyncio.run(recorder._save_window(buf, market))

    restarted = FiveMinRecorder(
        observations_path=str(observations_path),
        ticks_path=str(ticks_path),
        target_windows=1,
    )
    duplicate_buf = WindowBuffer(market)
    duplicate_buf.add_binance_trade(int(window_start.timestamp() * 1000), 101.0, 1.0)
    asyncio.run(restarted._save_window(duplicate_buf, market))

    lines = observations_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["window_id"] == market.slug
