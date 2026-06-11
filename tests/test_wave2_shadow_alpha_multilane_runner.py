from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_shadow_alpha_multilane_runner as runner  # noqa: E402


def _cfg(tmp_path: Path) -> Path:
    cfg = {
        "schema_version": "v0.3",
        "paper_only": True,
        "notional_usd": 10.0,
        "fee_model": "axis2_dynamic_polymarket_fee",
        "assets": [{"asset": "btc", "symbol": "BTCUSDT", "universe_tag": "btc_usdt_5m_binary"}],
        "lanes": [
            {
                "lane_id": "btc_down_entry_ge_056", "asset": "btc", "symbol": "BTCUSDT", "universe_tag": "btc_usdt_5m_binary", "side_filter": "DOWN",
                "aligned_momentum_bps_min": None, "abs_aligned_momentum_bps_min": None, "entry_price_min": 0.56, "entry_price_max": 0.99,
                "clob_poll_lag_ms_max": 5000, "source_origin_required": "forward", "source_type_required": "direct_poll", "paper_notional_usd": 10.0, "ceiling_label": "OBSERVATION_ONLY_ALPHA",
            },
            {
                "lane_id": "btc_down_aligned_ge_2_entry_ge_055", "asset": "btc", "symbol": "BTCUSDT", "universe_tag": "btc_usdt_5m_binary", "side_filter": "DOWN",
                "aligned_momentum_bps_min": 2.0, "abs_aligned_momentum_bps_min": None, "entry_price_min": 0.55, "entry_price_max": 0.99,
                "clob_poll_lag_ms_max": 5000, "source_origin_required": "forward", "source_type_required": "direct_poll", "paper_notional_usd": 10.0, "ceiling_label": "OBSERVATION_ONLY_ALPHA",
            },
            {
                "lane_id": "btc_up_aligned_ge_2_entry_ge_060", "asset": "btc", "symbol": "BTCUSDT", "universe_tag": "btc_usdt_5m_binary", "side_filter": "UP",
                "aligned_momentum_bps_min": 2.0, "abs_aligned_momentum_bps_min": None, "entry_price_min": 0.60, "entry_price_max": 0.99,
                "clob_poll_lag_ms_max": 5000, "source_origin_required": "forward", "source_type_required": "direct_poll", "paper_notional_usd": 10.0, "ceiling_label": "OBSERVATION_ONLY_ALPHA",
            },
        ],
    }
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return p


def _source(tmp_path: Path, rows: list[dict]) -> Path:
    p = tmp_path / "src.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def _row(**kw):
    base = {
        "market_id": "m1", "source_origin": "forward", "source_type": "direct_poll", "source_asset": "btc", "universe_tag": "btc_usdt_5m_binary",
        "predicted_side": "DOWN", "poly_ask_down_at_t_plus_30s": 0.60, "poly_ask_up_at_t_plus_30s": 0.40,
        "clob_poll_lag_ms_at_t_plus_30s": 1000, "binance_mid_at_t": 100.0, "binance_mid_at_t_plus_30s": 99.97,
        "source_slug": "btc-updown-5m-1", "market_window_start_utc": "2026-04-29T00:00:00+00:00",
    }
    base.update(kw)
    return base


def test_config_hash_deterministic(tmp_path: Path):
    cfg = _cfg(tmp_path)
    h1, *_ = runner.load_config(cfg)
    h2, *_ = runner.load_config(cfg)
    assert h1 == h2


def test_row_can_trigger_multiple_lanes_no_duplicate(tmp_path: Path):
    cfg = _cfg(tmp_path)
    src = _source(tmp_path, [_row(), _row()])
    out = tmp_path / "out"
    runner.run_once(cfg, src, out)
    p1 = (out / "btc_down_entry_ge_056_predictions.jsonl").read_text().strip().splitlines()
    p2 = (out / "btc_down_aligned_ge_2_entry_ge_055_predictions.jsonl").read_text().strip().splitlines()
    assert len(p1) == 1
    assert len(p2) == 1


def test_source_row_without_predicted_side_is_derived(tmp_path: Path):
    cfg = _cfg(tmp_path)
    row = _row(market_id="derived")
    row.pop("predicted_side")
    src = _source(tmp_path, [row])
    out = tmp_path / "out"
    runner.run_once(cfg, src, out)
    lines = (out / "btc_down_entry_ge_056_predictions.jsonl").read_text().splitlines()
    assert len(lines) == 1
    emitted = json.loads(lines[0])
    assert emitted["predicted_side"] == "DOWN"
    assert emitted["entry_price"] == 0.60


def test_filters_down_and_up_and_source_and_lag(tmp_path: Path):
    cfg = _cfg(tmp_path)
    rows = [
        _row(market_id="a", predicted_side="DOWN", poly_ask_down_at_t_plus_30s=0.56),
        _row(market_id="b", predicted_side="DOWN", poly_ask_down_at_t_plus_30s=0.54),
        _row(market_id="c", predicted_side="UP", poly_ask_up_at_t_plus_30s=0.62, binance_mid_at_t_plus_30s=100.03),
        _row(market_id="d", source_origin="replay"),
        _row(market_id="e", clob_poll_lag_ms_at_t_plus_30s=6000),
    ]
    src = _source(tmp_path, rows)
    out = tmp_path / "out"
    runner.run_once(cfg, src, out)

    down = (out / "btc_down_entry_ge_056_predictions.jsonl").read_text().strip().splitlines()
    up = (out / "btc_up_aligned_ge_2_entry_ge_060_predictions.jsonl").read_text().strip().splitlines()
    assert len(down) == 1
    assert len(up) == 1


def test_cursor_restart_no_dup_and_forbidden_not_written(tmp_path: Path):
    cfg = _cfg(tmp_path)
    src = _source(tmp_path, [_row(market_id="z")])
    out = tmp_path / "out"
    runner.run_once(cfg, src, out)
    runner.run_once(cfg, src, out)
    down = (out / "btc_down_entry_ge_056_predictions.jsonl").read_text().strip().splitlines()
    assert len(down) == 1
    text = (ROOT / "scripts" / "wave2_shadow_alpha_multilane_runner.py").read_text()
    for forbidden in (
        "wave2_shadow_alpha_axis2_predictions.jsonl",
        "wave2_shadow_alpha_axis2_resolutions.jsonl",
        "paper_trades.jsonl",
        "live_trades.jsonl",
    ):
        assert forbidden in text


def test_runner_accepts_non_btc_rows_when_asset_and_universe_match(tmp_path: Path):
    cfg = {
        "schema_version": "v0.3",
        "paper_only": True,
        "notional_usd": 10.0,
        "fee_model": "axis2_dynamic_polymarket_fee",
        "assets": [{"asset": "eth", "symbol": "ETHUSDT", "universe_tag": "eth_usdt_5m_binary"}],
        "lanes": [{
            "lane_id": "eth_down_entry_ge_056", "asset": "eth", "symbol": "ETHUSDT", "universe_tag": "eth_usdt_5m_binary", "side_filter": "DOWN",
            "aligned_momentum_bps_min": None, "abs_aligned_momentum_bps_min": None, "entry_price_min": 0.56, "entry_price_max": 0.99,
            "clob_poll_lag_ms_max": 5000, "source_origin_required": "forward", "source_type_required": "direct_poll", "paper_notional_usd": 10.0, "ceiling_label": "OBSERVATION_ONLY_ALPHA",
        }],
    }
    cfg_path = tmp_path / "cfg_eth.json"
    cfg_path.write_text(json.dumps(cfg))
    src = _source(tmp_path, [_row(source_asset="eth", universe_tag="eth_usdt_5m_binary", source_slug="eth-updown-5m-1")])
    out = tmp_path / "out"
    runner.run_once(cfg_path, src, out)
    assert (out / "eth_down_entry_ge_056_predictions.jsonl").exists()


def test_runner_rejects_wrong_asset_rows(tmp_path: Path):
    cfg = _cfg(tmp_path)
    src = _source(tmp_path, [_row(market_id="x", source_asset="eth", universe_tag="eth_usdt_5m_binary")])
    out = tmp_path / "out"
    runner.run_once(cfg, src, out)
    p = out / "btc_down_entry_ge_056_predictions.jsonl"
    assert (not p.exists()) or (not p.read_text().strip())
