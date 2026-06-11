from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from polybot.dashboard import btc5m_dashboard_v2 as dash


def test_api_wave2_multilane_v03_returns_rows(tmp_path: Path, monkeypatch):
    root = tmp_path / "wave2_shadow_alpha_v03_multilane"
    root.mkdir(parents=True)
    reg = {
        "lanes": [{"lane_id": "btc_down_entry_ge_056", "asset": "btc"}],
    }
    (root / "lane_registry.json").write_text(json.dumps(reg))
    (root / "btc_down_entry_ge_056_predictions.jsonl").write_text(json.dumps({
        "market_id": "m1",
        "predicted_side": "DOWN",
        "entry_price": 0.5,
        "paper_notional_usd": 10.0,
        "prediction_time_utc": "2026-01-01T00:00:00Z",
    }) + "\n")
    (root / "btc_down_entry_ge_056_resolutions.jsonl").write_text(json.dumps({
        "market_id": "m1",
        # Resolver convention: resolved_outcome=0 means DOWN won.
        # DOWN paper bet wins when DOWN wins.
        "resolved_outcome": 0,
        "resolution_source": "binance_candle_close",
        "resolution_ts_utc": "2026-01-01T00:10:00Z",
    }) + "\n")
    (root / "btc_down_entry_ge_056_status.json").write_text(json.dumps({"state": "running"}))

    monkeypatch.setattr(dash, "V03_MULTILANE_DIR", root)
    client = TestClient(dash.app)
    r = client.get("/api/wave2_multilane_v03")
    assert r.status_code == 200
    payload = r.json()
    assert payload["paper_only"] is True
    assert payload["observation_only"] is True
    assert len(payload["rows"]) == 1
    assert payload["rows"][0]["lane_id"] == "btc_down_entry_ge_056"
    assert payload["rows"][0]["alpha_label"] == "OBSERVATION_ONLY_ALPHA"
    assert payload["rows"][0]["n_resolved"] == 1
    # Win at $0.50 entry, $10 notional:
    #   gross = 10/0.5 - 10 = $10
    #   fee = 20 shares * 0.5 * dynamic_taker_fee_rate(0.5,'fast')
    #       = 20 * 0.5 * (0.072 * 0.25) = $0.18
    #   net = $9.82
    assert abs(payload["rows"][0]["net_pnl"] - 9.82) < 0.01


def test_api_wave2_multilane_v03_asset_coverage_and_non_btc(tmp_path: Path, monkeypatch):
    root = tmp_path / "wave2_shadow_alpha_v03_multilane"
    root.mkdir(parents=True)
    (root / "lane_registry.json").write_text(json.dumps({
        "assets": [
            {"asset": "eth", "symbol": "ETHUSDT", "universe_tag": "eth_usdt_5m_binary", "launch_status": "LAUNCH_NOW"},
            {"asset": "xrp", "symbol": "XRPUSDT", "universe_tag": "xrp_usdt_5m_binary", "launch_status": "BLOCK_NO_MARKETS"},
        ],
        "lanes": [{"lane_id": "eth_down_entry_ge_056", "asset": "eth"}],
    }))
    (root / "asset_market_scan.json").write_text(json.dumps({
        "assets": [
            {"asset": "eth", "active_5m_markets_found": 2, "block_reason": ""},
            {"asset": "xrp", "active_5m_markets_found": 0, "block_reason": "BLOCK_NO_MARKETS"},
        ]
    }))
    (root / "eth_down_entry_ge_056_predictions.jsonl").write_text(json.dumps({
        "market_id": "m1", "predicted_side": "DOWN", "entry_price": 0.6, "paper_notional_usd": 10.0,
    }) + "\n")
    (root / "eth_down_entry_ge_056_resolutions.jsonl").write_text(json.dumps({
        "market_id": "m1", "resolved_outcome": 1, "resolution_source": "binance_candle_close",
    }) + "\n")
    (root / "eth_down_entry_ge_056_status.json").write_text(json.dumps({"state": "running"}))
    monkeypatch.setattr(dash, "V03_MULTILANE_DIR", root)
    dash._route_cache.clear()
    payload = TestClient(dash.app).get("/api/wave2_multilane_v03").json()
    assert payload["rows"][0]["asset"] == "eth"
    cov = {r["asset"]: r for r in payload["asset_coverage"]}
    assert cov["eth"]["lane_count"] == 1
    assert cov["xrp"]["active_blocker"] == "BLOCK_NO_MARKETS"


def test_api_wave2_multilane_v03_asset_coverage_prefers_fresh_scan_status(
    tmp_path: Path,
    monkeypatch,
):
    root = tmp_path / "wave2_shadow_alpha_v03_multilane"
    root.mkdir(parents=True)
    (root / "lane_registry.json").write_text(json.dumps({
        "assets": [
            {
                "asset": "eth",
                "symbol": "ETHUSDT",
                "universe_tag": "eth_usdt_5m_binary",
                "launch_status": "BLOCK_NO_MARKETS",
            },
        ],
        "lanes": [],
    }))
    (root / "asset_market_scan.json").write_text(json.dumps({
        "assets": [
            {
                "asset": "eth",
                "active_5m_markets_found": 13,
                "launch_status": "LAUNCH_NOW",
                "block_reason": "",
            },
        ]
    }))
    monkeypatch.setattr(dash, "V03_MULTILANE_DIR", root)
    dash._route_cache.clear()

    payload = TestClient(dash.app).get("/api/wave2_multilane_v03").json()

    cov = {r["asset"]: r for r in payload["asset_coverage"]}
    assert cov["eth"]["launch_status"] == "LAUNCH_NOW"
    assert cov["eth"]["active_blocker"] is None
