from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_shadow_alpha_inverse_multilane_runner as runner  # noqa: E402


def _cfg(tmp_path: Path) -> Path:
    cfg = {
        "schema_version": "v0.4_inverse_candidates",
        "paper_only": True,
        "notional_usd": 10.0,
        "fee_model": "axis2_dynamic_polymarket_fee",
        "assets": [{"asset": "xrp", "symbol": "XRPUSDT", "universe_tag": "xrp_usdt_5m_binary"}],
        "lanes": [
            {
                "lane_id": "inv_xrp_down_entry_ge_056",
                "asset": "xrp",
                "symbol": "XRPUSDT",
                "universe_tag": "xrp_usdt_5m_binary",
                "side_filter": "DOWN",
                "aligned_momentum_bps_min": None,
                "abs_aligned_momentum_bps_min": None,
                "entry_price_min": 0.56,
                "entry_price_max": 0.99,
                "clob_poll_lag_ms_max": 5000,
                "source_origin_required": "forward",
                "source_type_required": "direct_poll",
                "paper_notional_usd": 10.0,
                "ceiling_label": "OBSERVATION_ONLY_ALPHA",
            }
        ],
    }
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return p


def _source(tmp_path: Path, rows: list[dict]) -> Path:
    p = tmp_path / "source.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def _row(**kw):
    base = {
        "market_id": "m1",
        "source_origin": "forward",
        "source_type": "direct_poll",
        "source_asset": "xrp",
        "universe_tag": "xrp_usdt_5m_binary",
        "predicted_side": "DOWN",
        "poly_ask_down_at_t_plus_30s": 0.60,
        "poly_ask_up_at_t_plus_30s": 0.40,
        "clob_poll_lag_ms_at_t_plus_30s": 1000,
        "binance_mid_at_t": 1.0,
        "binance_mid_at_t_plus_30s": 0.999,
        "source_slug": "xrp-updown-5m-1",
        "market_window_start_utc": "2026-04-30T00:00:00+00:00",
    }
    base.update(kw)
    return base


def test_inverse_runner_emits_opposite_side_with_opposite_entry(tmp_path: Path):
    cfg = _cfg(tmp_path)
    src = _source(tmp_path, [_row()])
    out = tmp_path / "out"
    status = runner.run_once(cfg, src, out)
    assert status["total_written_this_run"] == 1
    row = json.loads((out / "inv_xrp_down_entry_ge_056_predictions.jsonl").read_text())
    assert row["predicted_side"] == "UP"
    assert row["entry_price_side"] == "UP"
    assert row["entry_price"] == 0.40
    assert row["inverse_of_side"] == "DOWN"
    assert row["experiment"] == "v0.4_inverse_candidates"


def test_inverse_runner_rejects_wrong_asset_and_dedups_restart(tmp_path: Path):
    cfg = _cfg(tmp_path)
    src = _source(tmp_path, [_row(market_id="a"), _row(market_id="b", source_asset="eth", universe_tag="eth_usdt_5m_binary")])
    out = tmp_path / "out"
    runner.run_once(cfg, src, out)
    runner.run_once(cfg, src, out)
    lines = (out / "inv_xrp_down_entry_ge_056_predictions.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1


def test_inverse_registry_uses_separate_family_and_paths(tmp_path: Path):
    cfg = _cfg(tmp_path)
    src = _source(tmp_path, [_row()])
    out = tmp_path / "out"
    runner.run_once(cfg, src, out)
    reg = json.loads((out / "lane_registry.json").read_text())
    assert reg["schema_version"] == "v0.4_inverse_candidates"
    assert reg["multiple_testing_family"] == "wave2_v04_inverse_candidates"
    assert reg["lanes"][0]["predictions_path"].endswith("inv_xrp_down_entry_ge_056_predictions.jsonl")


def test_inverse_runner_records_live_realism_fill_fields(tmp_path: Path):
    cfg = _cfg(tmp_path)
    src = _source(tmp_path, [_row(clob_bid_observed_up=0.37, clob_ask_size_observed_up=30.0)])
    out = tmp_path / "out"
    runner.run_once(cfg, src, out)
    row = json.loads((out / "inv_xrp_down_entry_ge_056_predictions.jsonl").read_text())
    assert row["executable_fill_status"] == "filled_at_best_ask"
    assert row["executable_entry_price"] == 0.40
    assert row["executable_fill_fraction"] == 1.0
    assert row["executable_depth_source"] == "best_ask_size"


def test_inverse_runner_depth_missing_uses_conservative_fallback(tmp_path: Path):
    cfg = _cfg(tmp_path)
    src = _source(tmp_path, [_row(clob_bid_observed_up=0.30)])
    out = tmp_path / "out"
    runner.run_once(cfg, src, out)
    row = json.loads((out / "inv_xrp_down_entry_ge_056_predictions.jsonl").read_text())
    assert row["executable_fill_status"] == "filled_depth_missing_fallback"
    assert row["executable_entry_price"] > row["entry_price"]
    assert row["executable_depth_source"] == "missing_size_conservative_fallback"
