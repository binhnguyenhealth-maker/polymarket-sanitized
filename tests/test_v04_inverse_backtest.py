"""Tests for the v0.4 inverse-lane historical backtest adapter."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

# Load the backtest module by file path; the dashed date in the filename
# means we can't simply `import scripts.v04_inverse_backtest_2026_05_01`
# from pytest configurations that don't put `scripts/` on sys.path. We
# register the module in `sys.modules` before exec'ing it so dataclasses
# inside the module can resolve their own `__module__` during definition.
_BACKTEST_PATH = Path(__file__).resolve().parent.parent / "scripts" / "v04_inverse_backtest_2026_05_01.py"
_MOD_NAME = "v04_inverse_backtest_2026_05_01"
if _MOD_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_MOD_NAME, _BACKTEST_PATH)
    assert _spec and _spec.loader
    bt = importlib.util.module_from_spec(_spec)
    sys.modules[_MOD_NAME] = bt
    _spec.loader.exec_module(bt)
else:
    bt = sys.modules[_MOD_NAME]


# ---------------------------------------------------------------------------
# Lane-config parsing
# ---------------------------------------------------------------------------


def test_v04_config_parses_into_18_lanes(tmp_path):
    repo_config = Path(__file__).resolve().parent.parent / "config" / "wave2_shadow_alpha_inverse_v04.json"
    lanes = bt.load_v04_lanes(repo_config)
    assert len(lanes) == 18
    by_id = {l["lane_id"]: l for l in lanes}
    # Spot-check a known lane.
    xrp = by_id["inv_xrp_down_entry_ge_056"]
    assert xrp["asset"] == "xrp"
    assert xrp["side_filter"] == "DOWN"
    assert xrp["entry_price_min"] == 0.56


# ---------------------------------------------------------------------------
# Lane filter parity with the live runner (asset / side / entry / aligned)
# ---------------------------------------------------------------------------


def _make_row(**overrides):
    base = {
        "asset": "xrp",
        "source_asset": "xrp",
        "predicted_side": "DOWN",
        "entry_price": 0.65,
        "poly_ask_down_at_t_plus_30s": 0.65,
        "poly_ask_up_at_t_plus_30s": 0.30,
        "aligned_momentum_bps": 5.0,
        "source_origin": "forward",
        "source_type": "direct_poll",
        "universe_tag": "xrp_usdt_5m_binary",
        "market_id": "m_test",
        "source_slug": "xrp-updown-5m-test",
        "prediction_time_utc": "2026-04-30T10:00:00+00:00",
    }
    base.update(overrides)
    return base


def test_lane_accepts_v04_passes_when_all_filters_match():
    lane = {
        "lane_id": "inv_xrp_down_entry_ge_056",
        "asset": "xrp",
        "side_filter": "DOWN",
        "entry_price_min": 0.56,
        "entry_price_max": 0.99,
        "aligned_momentum_bps_min": None,
        "abs_aligned_momentum_bps_min": None,
    }
    assert bt.lane_accepts_v04(_make_row(), lane) is True


def test_lane_accepts_v04_rejects_wrong_asset():
    lane = {
        "lane_id": "inv_xrp_down_entry_ge_056",
        "asset": "xrp",
        "side_filter": "DOWN",
        "entry_price_min": 0.56,
        "entry_price_max": 0.99,
    }
    assert bt.lane_accepts_v04(_make_row(asset="eth", source_asset="eth"), lane) is False


def test_lane_accepts_v04_rejects_wrong_side():
    lane = {
        "lane_id": "x", "asset": "xrp", "side_filter": "DOWN",
        "entry_price_min": 0.56, "entry_price_max": 0.99,
    }
    assert bt.lane_accepts_v04(_make_row(predicted_side="UP"), lane) is False


def test_lane_accepts_v04_rejects_entry_outside_band():
    lane = {
        "lane_id": "x", "asset": "xrp", "side_filter": "DOWN",
        "entry_price_min": 0.56, "entry_price_max": 0.99,
    }
    assert bt.lane_accepts_v04(_make_row(entry_price=0.50), lane) is False
    assert bt.lane_accepts_v04(_make_row(entry_price=0.95), lane) is True
    assert bt.lane_accepts_v04(_make_row(entry_price=1.001), lane) is False


def test_lane_accepts_v04_enforces_aligned_min():
    lane = {
        "lane_id": "x", "asset": "xrp", "side_filter": "DOWN",
        "entry_price_min": 0.56, "entry_price_max": 0.99,
        "aligned_momentum_bps_min": 2.0,
    }
    assert bt.lane_accepts_v04(_make_row(aligned_momentum_bps=1.5), lane) is False
    assert bt.lane_accepts_v04(_make_row(aligned_momentum_bps=2.5), lane) is True


def test_lane_accepts_v04_enforces_abs_aligned_min():
    lane = {
        "lane_id": "x", "asset": "xrp", "side_filter": "DOWN",
        "entry_price_min": 0.56, "entry_price_max": 0.99,
        "abs_aligned_momentum_bps_min": 5.0,
    }
    assert bt.lane_accepts_v04(_make_row(aligned_momentum_bps=-3.0), lane) is False
    assert bt.lane_accepts_v04(_make_row(aligned_momentum_bps=-5.0), lane) is True


# ---------------------------------------------------------------------------
# Inverse logic matches the live v0.4 runner
# ---------------------------------------------------------------------------


def test_inverse_side_logic_flips_predicted_side():
    assert bt._opposite("UP") == "DOWN"
    assert bt._opposite("DOWN") == "UP"


def test_inverse_entry_uses_opposite_side_ask():
    row = _make_row(
        predicted_side="DOWN",
        poly_ask_down_at_t_plus_30s=0.65,
        poly_ask_up_at_t_plus_30s=0.32,
    )
    assert bt.inverse_entry_ideal(row, "DOWN") == 0.32
    row2 = _make_row(
        predicted_side="UP",
        poly_ask_down_at_t_plus_30s=0.65,
        poly_ask_up_at_t_plus_30s=0.32,
    )
    assert bt.inverse_entry_ideal(row2, "UP") == 0.65


def test_inverse_entry_returns_none_for_invalid_ask():
    row = _make_row(poly_ask_up_at_t_plus_30s=0.0)
    assert bt.inverse_entry_ideal(row, "DOWN") is None


# ---------------------------------------------------------------------------
# PnL math + bankroll-aggregation
# ---------------------------------------------------------------------------


def test_compute_pnl_winning_long_tail_inverse():
    # Inverse side UP entry $0.20, outcome=1 -> UP wins (resolver
    # convention: resolved_outcome=1 means UP won — see
    # scripts/wave2_shadow_alpha_resolver.py:723).
    # gross = (10/0.20 - 10) = $40; fee = 10 * fee_rate(0.20)
    gross, fee, net = bt.compute_pnl(
        inverse_side="UP", entry=0.20, notional=10.0, outcome_int=1,
    )
    assert abs(gross - 40.0) < 1e-6
    assert fee > 0
    assert net == gross - fee
    assert net < gross


def test_compute_pnl_loss_returns_minus_notional_minus_fee():
    # outcome=0 with UP side -> loss (UP bet, but DOWN won).
    gross, fee, net = bt.compute_pnl(
        inverse_side="UP", entry=0.20, notional=10.0, outcome_int=0,
    )
    assert abs(gross + 10.0) < 1e-6
    assert fee > 0
    assert net == -10.0 - fee


def test_compute_pnl_rejects_invalid_entry():
    g, f, n = bt.compute_pnl(inverse_side="UP", entry=0.0, notional=10.0, outcome_int=1)
    assert (g, f, n) == (0.0, 0.0, 0.0)
    g, f, n = bt.compute_pnl(inverse_side="UP", entry=1.0, notional=10.0, outcome_int=1)
    assert (g, f, n) == (0.0, 0.0, 0.0)


def test_conservative_scenario_does_not_exceed_ideal(tmp_path):
    # Small synthetic v0.3 history where every win is on the inverse side.
    v03 = tmp_path / "wave2_shadow_alpha_v03_multilane"
    v03.mkdir()
    # 6 markets, all original-side losers => inverse-side winners.
    preds = []
    ress = []
    for i in range(6):
        preds.append({
            "asset": "xrp",
            "source_asset": "xrp",
            "predicted_side": "DOWN",
            "entry_price": 0.70,
            "poly_ask_down_at_t_plus_30s": 0.70,
            "poly_ask_up_at_t_plus_30s": 0.30,
            "aligned_momentum_bps": 5.0,
            "source_origin": "forward",
            "source_type": "direct_poll",
            "universe_tag": "xrp_usdt_5m_binary",
            "market_id": f"m{i}",
            "source_slug": f"slug-{i}",
            "prediction_time_utc": f"2026-04-29T0{i}:00:00+00:00",
        })
        ress.append({
            "market_id": f"m{i}",
            # Per resolver convention: resolved_outcome=1 means UP won
            # (price went up). Inverse side is UP, so UP wins on 1.
            "resolved_outcome": 1,
            "resolution_source": "binance_candle_close",
        })
    (v03 / "lane_a_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in preds) + "\n"
    )
    (v03 / "lane_a_resolutions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ress) + "\n"
    )
    cfg = tmp_path / "v04.json"
    cfg.write_text(json.dumps({
        "lanes": [{
            "lane_id": "inv_xrp_down_entry_ge_056",
            "asset": "xrp", "side_filter": "DOWN",
            "entry_price_min": 0.56, "entry_price_max": 0.99,
            "aligned_momentum_bps_min": None,
            "abs_aligned_momentum_bps_min": None,
            "paper_notional_usd": 10.0,
        }]
    }))
    result = bt.backtest(config_path=cfg, v03_dir=v03)
    s = result["summaries"][0]
    # Every trade wins under both scenarios; conservative entry is +1c
    # so per-trade payoff is strictly smaller.
    assert s["n_trades"] == 6
    assert s["ideal_net_pnl"] > s["conservative_net_pnl"]


# ---------------------------------------------------------------------------
# Bankroll math
# ---------------------------------------------------------------------------


def test_bankroll_math_uses_100_dollar_starting_equity(tmp_path):
    v03 = tmp_path / "wave2_shadow_alpha_v03_multilane"
    v03.mkdir()
    # One winning inverse trade @ entry 0.20 => +$40 ideal, -$fee.
    pred = {
        "asset": "xrp", "source_asset": "xrp", "predicted_side": "DOWN",
        "entry_price": 0.80, "poly_ask_down_at_t_plus_30s": 0.80,
        "poly_ask_up_at_t_plus_30s": 0.20, "aligned_momentum_bps": 5.0,
        "source_origin": "forward", "source_type": "direct_poll",
        "universe_tag": "xrp_usdt_5m_binary", "market_id": "m1",
        "source_slug": "x-1", "prediction_time_utc": "2026-04-29T01:00:00+00:00",
    }
    # Inverse paper is UP; UP wins on outcome=1 (resolver convention).
    res = {"market_id": "m1", "resolved_outcome": 1, "resolution_source": "binance_candle_close"}
    (v03 / "l_predictions.jsonl").write_text(json.dumps(pred) + "\n")
    (v03 / "l_resolutions.jsonl").write_text(json.dumps(res) + "\n")
    cfg = tmp_path / "v04.json"
    cfg.write_text(json.dumps({
        "lanes": [{
            "lane_id": "x", "asset": "xrp", "side_filter": "DOWN",
            "entry_price_min": 0.56, "entry_price_max": 0.99,
            "aligned_momentum_bps_min": None,
            "abs_aligned_momentum_bps_min": None, "paper_notional_usd": 10.0,
        }]
    }))
    s = bt.backtest(config_path=cfg, v03_dir=v03)["summaries"][0]
    assert s["starting_equity_usd"] == 100.0
    assert (
        abs(s["ending_equity_usd_ideal"] - (100.0 + s["ideal_net_pnl"]))
        < 1e-9
    )
    assert (
        abs(s["roi_pct_ideal"] - s["ideal_net_pnl"]) < 1e-9
    )  # because denom is exactly $100


# ---------------------------------------------------------------------------
# Train/test split is chronological
# ---------------------------------------------------------------------------


def test_train_test_split_is_chronological(tmp_path):
    v03 = tmp_path / "wave2_shadow_alpha_v03_multilane"
    v03.mkdir()
    # 10 trades evenly spaced. First 7 are losers (inverse loses),
    # last 3 are winners (inverse wins).
    preds = []
    ress = []
    for i in range(10):
        preds.append({
            "asset": "xrp", "source_asset": "xrp", "predicted_side": "DOWN",
            "entry_price": 0.70, "poly_ask_down_at_t_plus_30s": 0.70,
            "poly_ask_up_at_t_plus_30s": 0.30, "aligned_momentum_bps": 5.0,
            "source_origin": "forward", "source_type": "direct_poll",
            "universe_tag": "xrp_usdt_5m_binary", "market_id": f"m{i:02d}",
            "source_slug": f"sl-{i:02d}",
            "prediction_time_utc": f"2026-04-29T{i:02d}:00:00+00:00",
        })
        # Per resolver convention: outcome=1 means UP won.
        # Original side is DOWN, inverse paper is UP. UP wins on
        # outcome=1, loses on outcome=0.
        # We want train (first 7) = losers, test (last 3) = winners.
        outcome = 0 if i < 7 else 1
        ress.append({
            "market_id": f"m{i:02d}", "resolved_outcome": outcome,
            "resolution_source": "binance_candle_close",
        })
    (v03 / "l_predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in preds) + "\n"
    )
    (v03 / "l_resolutions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ress) + "\n"
    )
    cfg = tmp_path / "v04.json"
    cfg.write_text(json.dumps({
        "lanes": [{
            "lane_id": "x", "asset": "xrp", "side_filter": "DOWN",
            "entry_price_min": 0.56, "entry_price_max": 0.99,
            "aligned_momentum_bps_min": None,
            "abs_aligned_momentum_bps_min": None, "paper_notional_usd": 10.0,
        }]
    }))
    s = bt.backtest(config_path=cfg, v03_dir=v03)["summaries"][0]
    # 70% split on 10 => 7 train / 3 test. Train = all losers (negative),
    # test = all winners (positive). Verify the gate detects mixed result.
    assert s["train_n"] == 7
    assert s["test_n"] == 3
    assert s["train_net_pnl_conservative"] < 0
    assert s["test_net_pnl_conservative"] > 0
    assert s["walk_forward_pass"] is False  # train negative


# ---------------------------------------------------------------------------
# CSV / methodology writers smoke-test
# ---------------------------------------------------------------------------


def test_writers_produce_files(tmp_path):
    rows: list[bt.BacktestRow] = []
    summaries = [{
        "lane_id": "x", "asset": "xrp", "side_filter": "DOWN",
        "entry_price_min": 0.56, "entry_price_max": 0.99,
        "aligned_momentum_bps_min": None, "abs_aligned_momentum_bps_min": None,
        "n_trades": 0, "n_wins_ideal": 0, "n_wins_conservative": 0,
        "win_rate_ideal": 0.0, "win_rate_conservative": 0.0,
        "ideal_gross_pnl": 0.0, "ideal_fee_pnl": 0.0, "ideal_net_pnl": 0.0,
        "ideal_net_pnl_per_trade": 0.0, "ideal_max_drawdown": 0.0,
        "conservative_gross_pnl": 0.0, "conservative_fee_pnl": 0.0,
        "conservative_net_pnl": 0.0, "conservative_net_pnl_per_trade": 0.0,
        "conservative_max_drawdown": 0.0, "starting_equity_usd": 100.0,
        "ending_equity_usd_ideal": 100.0, "ending_equity_usd_conservative": 100.0,
        "roi_pct_ideal": 0.0, "roi_pct_conservative": 0.0,
        "train_n": 0, "test_n": 0, "train_net_pnl_ideal": 0.0,
        "test_net_pnl_ideal": 0.0, "train_net_pnl_conservative": 0.0,
        "test_net_pnl_conservative": 0.0, "walk_forward_pass": False,
        "decision": "NO_DATA", "notes": "no_resolved_inverse_candidates",
    }]
    out = tmp_path / "out"
    bt.write_rows_csv(rows, out / "rows.csv")
    bt.write_summary_csv(summaries, out / "summary.csv")
    bt.write_report(summaries, out / "report.md")
    bt.write_methodology(out / "method.md", n_pool=0, n_lanes=0)
    assert (out / "rows.csv").exists()
    assert (out / "summary.csv").exists()
    assert (out / "report.md").exists()
    assert (out / "method.md").exists()
    # The summary CSV must include the bankroll columns required by the
    # handoff §3.
    with (out / "summary.csv").open() as f:
        header = next(csv.reader(f))
    for col in (
        "starting_equity_usd", "ending_equity_usd_ideal",
        "ending_equity_usd_conservative", "roi_pct_ideal",
        "roi_pct_conservative", "walk_forward_pass", "decision", "notes",
    ):
        assert col in header
