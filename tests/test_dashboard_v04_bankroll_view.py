"""Tests for the v0.4 inverse per-lane $100 paper bankroll view.

Covers handoff `claude_v04_dashboard_backtest_handoff_2026-05-01.md` §2:
the `/api/wave2_inverse_v04` endpoint must expose per-lane bankroll
fields, and `/pnl` must render the bankroll columns + warning text.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from polybot.dashboard import btc5m_dashboard_v2 as dash


def _write_lane(
    base: Path,
    *,
    lane_id: str,
    asset: str,
    pred_rows: list[dict],
    res_rows: list[dict],
    status: dict | None = None,
) -> None:
    (base / f"{lane_id}_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pred_rows) + ("\n" if pred_rows else "")
    )
    (base / f"{lane_id}_resolutions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in res_rows) + ("\n" if res_rows else "")
    )
    (base / f"{lane_id}_status.json").write_text(
        json.dumps(status or {"state": "running"})
    )


def _setup_v04_dir(tmp_path: Path, *, predictions, resolutions, lane_id, asset):
    root = tmp_path / "wave2_shadow_alpha_v04_inverse_candidates"
    root.mkdir(parents=True)
    (root / "lane_registry.json").write_text(json.dumps({
        "assets": [
            {"asset": asset, "symbol": asset.upper() + "USDT",
             "universe_tag": f"{asset}_usdt_5m_binary",
             "launch_status": "LAUNCH_NOW"},
        ],
        "lanes": [{
            "lane_id": lane_id,
            "asset": asset,
            "paper_notional_usd": 10.0,
        }],
    }))
    _write_lane(root, lane_id=lane_id, asset=asset,
                pred_rows=predictions, res_rows=resolutions)
    return root


def test_api_v04_includes_per_lane_bankroll_fields(tmp_path, monkeypatch):
    # Two predictions: one win (DOWN paper, outcome=1), one loss
    # (UP paper, outcome=1, win means outcome=0). $10 notional, entry 0.50,
    # win => +$10 net, loss => -$10 net. Total ideal net = 0.
    #
    # Use v0.4 experiment marker so the executable-PnL fallback applies.
    pred_win = {
        "experiment": "v0.4_inverse_candidates",
        "market_id": "m1",
        "predicted_side": "DOWN",
        "entry_price": 0.50,
        "paper_notional_usd": 10.0,
        "prediction_time_utc": "2026-04-30T13:05:00+00:00",
    }
    pred_loss = {
        "experiment": "v0.4_inverse_candidates",
        "market_id": "m2",
        "predicted_side": "UP",
        "entry_price": 0.50,
        "paper_notional_usd": 10.0,
        "prediction_time_utc": "2026-04-30T14:05:00+00:00",
    }
    res_win = {
        "market_id": "m1",
        "resolved_outcome": 1,
        "resolution_source": "binance_candle_close",
        "resolution_ts_utc": "2026-04-30T13:10:00+00:00",
    }
    res_loss = {
        "market_id": "m2",
        "resolved_outcome": 1,  # UP loses if outcome==1 in v03 convention
        "resolution_source": "binance_candle_close",
        "resolution_ts_utc": "2026-04-30T14:10:00+00:00",
    }
    root = _setup_v04_dir(
        tmp_path,
        predictions=[pred_win, pred_loss],
        resolutions=[res_win, res_loss],
        lane_id="inv_test_down_entry_ge_050",
        asset="test",
    )
    monkeypatch.setattr(dash, "V04_INVERSE_DIR", root)
    dash._route_cache.clear()

    payload = TestClient(dash.app).get("/api/wave2_inverse_v04").json()

    assert payload["paper_only"] is True
    assert "bankroll_summary" in payload
    bk = payload["bankroll_summary"]
    assert bk["starting_equity_usd"] == 100.0
    assert bk["paper_notional_usd_default"] == 10.0
    assert "Each lane is a separate $100 paper account" in bk["lane_account_warning"]
    assert "Do not sum lane PnL" in bk["lane_account_warning"]

    rows = payload["rows"]
    assert len(rows) == 1
    r = rows[0]
    # Bankroll fields exist
    for key in (
        "starting_equity_usd",
        "paper_notional_usd",
        "ending_equity_usd",
        "roi_pct",
        "max_dd_pct",
        "elapsed_hours",
        "first_prediction_utc",
    ):
        assert key in r, f"missing field {key}"
    assert r["starting_equity_usd"] == 100.0
    assert r["paper_notional_usd"] == 10.0


def test_ending_equity_uses_executable_pnl_when_present(tmp_path, monkeypatch):
    # Single winning prediction with an explicit executable_entry_price
    # higher than ideal entry. ending_equity_usd should reflect the
    # executable (more conservative) net pnl, not the ideal one.
    pred = {
        "experiment": "v0.4_inverse_candidates",
        "market_id": "m1",
        "predicted_side": "DOWN",
        "entry_price": 0.50,                 # ideal entry => +$10 win
        "executable_entry_price": 0.60,      # executable => $10/0.60 - $10 = $6.67
        "executable_filled_notional_usd": 10.0,
        "executable_depth_source": "best_ask_size",
        "paper_notional_usd": 10.0,
        "prediction_time_utc": "2026-04-30T13:05:00+00:00",
    }
    res = {
        "market_id": "m1",
        # Resolver convention: outcome=0 means DOWN won (price down).
        # DOWN paper bet wins when DOWN wins.
        "resolved_outcome": 0,
        "resolution_source": "binance_candle_close",
    }
    root = _setup_v04_dir(
        tmp_path,
        predictions=[pred],
        resolutions=[res],
        lane_id="inv_test_down",
        asset="test",
    )
    monkeypatch.setattr(dash, "V04_INVERSE_DIR", root)
    dash._route_cache.clear()

    rows = TestClient(dash.app).get("/api/wave2_inverse_v04").json()["rows"]
    assert len(rows) == 1
    r = rows[0]
    # Executable: 10/0.60 - 10 = $6.67 gross.
    # Fee at p=0.60: 16.67 shares * 0.60 * dynamic_taker_fee_rate(0.60,'fast')
    #   = 16.67 * 0.60 * (0.072 * 0.24) = $0.173
    # Net = $6.67 - $0.17 ≈ $6.49
    from polybot.costs import dynamic_taker_fee_rate
    shares = 10.0 / 0.60
    expected_exec = shares - 10.0 - shares * 0.60 * dynamic_taker_fee_rate(0.60, lane="fast")
    assert abs(r["executable_net_pnl"] - expected_exec) < 1e-3
    assert abs(r["ending_equity_usd"] - (100.0 + expected_exec)) < 1e-3
    assert abs(r["roi_pct"] - expected_exec) < 1e-3  # because denom == $100


def test_ending_equity_falls_back_to_ideal_with_slippage_when_no_executable(tmp_path, monkeypatch):
    # No executable_entry_price => path 3 ("dashboard_plus_1c_fallback") fires
    # for ALL lanes (was experiment-gated, gate removed 2026-05-04).
    pred = {
        "market_id": "m1",
        "predicted_side": "DOWN",
        "entry_price": 0.50,
        "paper_notional_usd": 10.0,
        "prediction_time_utc": "2026-04-30T13:05:00+00:00",
    }
    # DOWN paper wins when outcome=0 (resolver convention).
    res = {"market_id": "m1", "resolved_outcome": 0,
           "resolution_source": "binance_candle_close"}
    root = _setup_v04_dir(
        tmp_path,
        predictions=[pred],
        resolutions=[res],
        lane_id="inv_test_down",
        asset="test",
    )
    monkeypatch.setattr(dash, "V04_INVERSE_DIR", root)
    dash._route_cache.clear()

    r = TestClient(dash.app).get("/api/wave2_inverse_v04").json()["rows"][0]
    # ideal net = 10/0.5 - 10 = +$10 gross, minus fees → ~$9.82
    # exec net (path 3 with +1c haircut at $0.51): 10/0.51 - 10 ≈ $9.80 gross,
    #   minus fee at p=0.51 → ~$9.62. Ending equity ≈ 109.62.
    from polybot.costs import dynamic_taker_fee_rate
    haircut = 0.51
    shares_exec = 10.0 / haircut
    expected_exec = shares_exec - 10.0 - shares_exec * haircut * dynamic_taker_fee_rate(haircut, lane="fast")
    assert r["executable_net_pnl"] is not None  # +1c fallback now fires for all lanes
    assert abs(r["executable_net_pnl"] - expected_exec) < 1e-2
    # Ending equity = 100 + executable
    assert abs(r["ending_equity_usd"] - (100.0 + expected_exec)) < 1e-2


def test_max_dd_pct_relative_to_100_dollar_starting_equity(tmp_path, monkeypatch):
    # First trade wins ~+$9.6 (after +1c slippage haircut + fee), second loses
    # ~-$10.18 (notional + fee). Max DD ≈ peak - trough magnitude.
    pred_win = {
        "experiment": "v0.4_inverse_candidates",
        "market_id": "m1", "predicted_side": "DOWN",
        "entry_price": 0.50, "paper_notional_usd": 10.0,
        "prediction_time_utc": "2026-04-30T13:05:00+00:00",
    }
    pred_loss = {
        "experiment": "v0.4_inverse_candidates",
        "market_id": "m2", "predicted_side": "UP",
        "entry_price": 0.50, "paper_notional_usd": 10.0,
        "prediction_time_utc": "2026-04-30T13:10:00+00:00",
    }
    # DOWN paper wins on outcome=0; UP paper loses on outcome=0.
    res_win = {"market_id": "m1", "resolved_outcome": 0,
               "resolution_source": "binance_candle_close"}
    res_loss = {"market_id": "m2", "resolved_outcome": 0,
                "resolution_source": "binance_candle_close"}
    root = _setup_v04_dir(
        tmp_path,
        predictions=[pred_win, pred_loss],
        resolutions=[res_win, res_loss],
        lane_id="inv_test", asset="test",
    )
    monkeypatch.setattr(dash, "V04_INVERSE_DIR", root)
    dash._route_cache.clear()
    r = TestClient(dash.app).get("/api/wave2_inverse_v04").json()["rows"][0]
    # Magnitudes: a $10 loss + fee is ~$10.2; max DD measures the swing.
    # Just assert the order of magnitude — exact value depends on fee curve.
    assert r["max_drawdown"] >= 9.0   # at minimum a one-trade-loss drawdown
    assert r["max_dd_pct"] >= 9.0     # corresponds to ~9-12% of $100


def test_elapsed_uses_prediction_time_not_file_mtime(tmp_path, monkeypatch):
    # Lane with one prediction 2 hours ago => elapsed_hours ~= 2.
    # File mtime is "now" but we must read prediction_time_utc.
    now_ms = int(time.time() * 1000)
    two_hours_ago_ms = now_ms - 2 * 3_600_000
    iso = dash._iso_utc(two_hours_ago_ms)
    pred = {
        "market_id": "m1", "predicted_side": "DOWN",
        "entry_price": 0.50, "paper_notional_usd": 10.0,
        "prediction_time_utc": iso,
    }
    root = _setup_v04_dir(
        tmp_path,
        predictions=[pred],
        resolutions=[],
        lane_id="inv_t", asset="test",
    )
    monkeypatch.setattr(dash, "V04_INVERSE_DIR", root)
    dash._route_cache.clear()
    r = TestClient(dash.app).get("/api/wave2_inverse_v04").json()["rows"][0]
    assert r["first_prediction_utc"] == iso
    assert r["elapsed_hours"] is not None
    assert 1.95 <= r["elapsed_hours"] <= 2.10  # tolerate clock jitter


def test_zero_predictions_lane_has_null_elapsed(tmp_path, monkeypatch):
    root = _setup_v04_dir(
        tmp_path,
        predictions=[],
        resolutions=[],
        lane_id="inv_empty", asset="test",
    )
    monkeypatch.setattr(dash, "V04_INVERSE_DIR", root)
    dash._route_cache.clear()
    r = TestClient(dash.app).get("/api/wave2_inverse_v04").json()["rows"][0]
    assert r["n_predictions"] == 0
    assert r["elapsed_hours"] is None
    assert r["first_prediction_utc"] is None


def test_pnl_page_html_contains_bankroll_columns_and_warning(monkeypatch):
    html = TestClient(dash.app).get("/pnl").text
    # Required column headers
    assert "Current Equity" in html
    assert "Start Equity" in html
    assert "Return %" in html
    assert "Max DD %" in html
    # Required warning text (substring; full text comes from API at runtime)
    assert "Each lane is a separate $100 paper account" in html
    assert "Do not sum lane PnL" in html


def test_bankroll_summary_picks_best_lanes(tmp_path, monkeypatch):
    # Two lanes: one winning, one losing. Best-equity & best-roi should
    # both point at the winner.
    root = tmp_path / "wave2_shadow_alpha_v04_inverse_candidates"
    root.mkdir(parents=True)
    (root / "lane_registry.json").write_text(json.dumps({
        "lanes": [
            {"lane_id": "win_lane", "asset": "test",
             "paper_notional_usd": 10.0},
            {"lane_id": "lose_lane", "asset": "test",
             "paper_notional_usd": 10.0},
        ],
    }))
    pred_w = {"experiment": "v0.4_inverse_candidates",
              "market_id": "m1", "predicted_side": "DOWN",
              "entry_price": 0.50, "paper_notional_usd": 10.0,
              "prediction_time_utc": "2026-04-30T13:00:00+00:00"}
    # DOWN paper wins on outcome=0; UP paper loses on outcome=0.
    res_w = {"market_id": "m1", "resolved_outcome": 0,
             "resolution_source": "binance_candle_close"}
    pred_l = {"experiment": "v0.4_inverse_candidates",
              "market_id": "m2", "predicted_side": "UP",
              "entry_price": 0.50, "paper_notional_usd": 10.0,
              "prediction_time_utc": "2026-04-30T13:00:00+00:00"}
    res_l = {"market_id": "m2", "resolved_outcome": 0,
             "resolution_source": "binance_candle_close"}
    _write_lane(root, lane_id="win_lane", asset="test",
                pred_rows=[pred_w], res_rows=[res_w])
    _write_lane(root, lane_id="lose_lane", asset="test",
                pred_rows=[pred_l], res_rows=[res_l])
    monkeypatch.setattr(dash, "V04_INVERSE_DIR", root)
    dash._route_cache.clear()
    payload = TestClient(dash.app).get("/api/wave2_inverse_v04").json()
    bk = payload["bankroll_summary"]
    assert bk["best_lane_current_equity"]["lane_id"] == "win_lane"
    assert bk["best_lane_roi"]["lane_id"] == "win_lane"
    assert bk["best_lane_current_equity"]["ending_equity_usd"] > 100.0
    assert bk["best_lane_roi"]["roi_pct"] > 0
