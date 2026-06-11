"""Task M — unit tests for the 13 descriptive metrics.

All tests use in-memory DataFrames. No network, no I/O, no parquet.
Every metric gets at least one "empty family" test and one realistic-data test.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from polybot.research.task_M_metrics import (
    BOOK_DEPTH_THRESHOLD_USD,
    TOP_FRACTION_DEFAULT,
    m1_active_market_count,
    m2_median_lifetime_hours,
    m3a_total_volume,
    m3b_median_per_market_volume,
    m3c_top10_concentration,
    m4_median_spread_direct,
    m4_median_spread_fallback,
    m5_fee_at_median_fill_price,
    m6_whale_concentration,
    m7_resolution_source_mix,
    m8_resolution_timing,
    m9_historical_depth,
    m10_retail_fills_per_day,
    m11_time_of_day_heatmap,
    m12_liquidity_regime_direct,
    m12_liquidity_regime_fallback,
    m13_gamma_api_coverage,
)


# ── fixtures ──────────────────────────────────────────────────────────────

def _t(hour: int = 0, minute: int = 0, day: int = 1) -> int:
    """Build a ts_ms at 2026-04-{day} hour:minute UTC."""
    return int(
        pd.Timestamp(f"2026-04-{day:02d}T{hour:02d}:{minute:02d}:00Z").value // 1_000_000
    )


@pytest.fixture
def sample_fills() -> pd.DataFrame:
    return pd.DataFrame([
        # EL family — two markets, three takers (one whale)
        {"market_slug": "el-a", "family": "EL", "price": 0.50, "size_usd": 50.0,
         "size_tokens": 100.0, "side": "BUY",
         "taker_address": "0xWHALE", "ts_ms": _t(12, 0)},
        {"market_slug": "el-a", "family": "EL", "price": 0.51, "size_usd": 25.5,
         "size_tokens": 50.0, "side": "SELL",
         "taker_address": "0xRETAIL1", "ts_ms": _t(12, 2)},
        {"market_slug": "el-b", "family": "EL", "price": 0.30, "size_usd": 30.0,
         "size_tokens": 100.0, "side": "BUY",
         "taker_address": "0xWHALE", "ts_ms": _t(13, 0)},
        {"market_slug": "el-b", "family": "EL", "price": 0.31, "size_usd": 15.5,
         "size_tokens": 50.0, "side": "BUY",
         "taker_address": "0xRETAIL2", "ts_ms": _t(13, 5)},
        # SP family — one market, different time-of-day
        {"market_slug": "sp-a", "family": "SP", "price": 0.65, "size_usd": 65.0,
         "size_tokens": 100.0, "side": "BUY",
         "taker_address": "0xRETAIL3", "ts_ms": _t(20, 0)},
        {"market_slug": "sp-a", "family": "SP", "price": 0.66, "size_usd": 33.0,
         "size_tokens": 50.0, "side": "SELL",
         "taker_address": "0xRETAIL4", "ts_ms": _t(20, 3)},
    ])


@pytest.fixture
def sample_markets() -> pd.DataFrame:
    return pd.DataFrame([
        {"market_slug": "el-a", "family": "EL",
         "created_at": "2026-03-01T00:00:00Z",
         "resolved_at": "2026-04-10T00:00:00Z",
         "scheduled_resolved_at": "2026-04-10T00:00:00Z",
         "resolution_source": "uma", "gamma_visible": True},
        {"market_slug": "el-b", "family": "EL",
         "created_at": "2026-03-15T00:00:00Z",
         "resolved_at": "2026-04-15T06:00:00Z",
         "scheduled_resolved_at": "2026-04-15T00:00:00Z",
         "resolution_source": "uma", "gamma_visible": True},
        {"market_slug": "sp-a", "family": "SP",
         "created_at": "2026-04-01T00:00:00Z",
         "resolved_at": "2026-04-05T12:00:00Z",
         "scheduled_resolved_at": "2026-04-05T12:00:00Z",
         "resolution_source": "sportradar", "gamma_visible": False},
    ])


# ── M1 ────────────────────────────────────────────────────────────────────

def test_m1_counts_distinct_markets(sample_fills):
    assert m1_active_market_count(sample_fills, "EL") == 2
    assert m1_active_market_count(sample_fills, "SP") == 1


def test_m1_empty_family(sample_fills):
    assert m1_active_market_count(sample_fills, "WE") == 0


def test_m1_empty_input():
    assert m1_active_market_count(pd.DataFrame(), "EL") == 0


# ── M2 ────────────────────────────────────────────────────────────────────

def test_m2_computes_lifetime_hours(sample_markets):
    # EL: (40d + 31.25d) median → (40 + 31.25) / 2 = 35.625d = 855h
    hrs = m2_median_lifetime_hours(sample_markets, "EL")
    assert hrs == pytest.approx(855.0, rel=1e-6)


def test_m2_empty_family(sample_markets):
    assert math.isnan(m2_median_lifetime_hours(sample_markets, "WE"))


def test_m2_empty_markets():
    assert math.isnan(m2_median_lifetime_hours(pd.DataFrame(), "EL"))


# ── M3a, M3b, M3c ─────────────────────────────────────────────────────────

def test_m3a_sums_notional(sample_fills):
    # EL total = 50 + 25.5 + 30 + 15.5 = 121.0
    assert m3a_total_volume(sample_fills, "EL") == pytest.approx(121.0)


def test_m3a_empty_family(sample_fills):
    assert m3a_total_volume(sample_fills, "WE") == 0.0


def test_m3b_median_per_market(sample_fills):
    # EL: el-a total = 75.5, el-b total = 45.5. Median = 60.5.
    assert m3b_median_per_market_volume(sample_fills, "EL") == pytest.approx(60.5)


def test_m3c_top10_concentration(sample_fills):
    # EL has 2 markets; top 10% floors to 1. el-a = 75.5 / 121 = 0.6240...
    val = m3c_top10_concentration(sample_fills, "EL")
    assert val == pytest.approx(75.5 / 121.0, rel=1e-9)


def test_m3c_empty_family(sample_fills):
    assert m3c_top10_concentration(sample_fills, "WE") == 0.0


def test_m3c_all_zero_notional():
    df = pd.DataFrame([
        {"market_slug": "m1", "family": "EL", "price": 0.0, "size_usd": 0.0,
         "size_tokens": 0.0, "side": "BUY",
         "taker_address": "0xA", "ts_ms": _t()},
    ])
    assert m3c_top10_concentration(df, "EL") == 0.0


# ── M4 DIRECT + FALLBACK ──────────────────────────────────────────────────

def test_m4_direct_with_snapshots(sample_fills):
    snaps = {}
    # Give each EL fill a snapshot with varying spreads
    for slug, ts, spread in [
        ("el-a", _t(12, 0), 0.02),
        ("el-a", _t(12, 2), 0.04),
        ("el-b", _t(13, 0), 0.03),
        ("el-b", _t(13, 5), 0.05),
    ]:
        snaps[(slug, ts)] = {"bid": 0.5 - spread / 2, "ask": 0.5 + spread / 2}
    val = m4_median_spread_direct(sample_fills, snaps, "EL")
    # Median of [0.02, 0.04, 0.03, 0.05] = 0.035
    assert val == pytest.approx(0.035, rel=1e-9)


def test_m4_direct_no_snapshots_returns_none(sample_fills):
    assert m4_median_spread_direct(sample_fills, {}, "EL") is None


def test_m4_fallback_uses_consecutive_prices(sample_fills):
    # el-a: [0.50, 0.51] 2 min apart → 0.01
    # el-b: [0.30, 0.31] 5 min apart → 0.01 (within 60s? no! 300s > 60s)
    # So only 1 spread sample for EL: 0.01 (el-a's pair is 2 minutes, also > 60s)
    # Actually both pairs are outside the 60s window by default; widen.
    val = m4_median_spread_fallback(sample_fills, "EL", window_ms=600_000)
    assert val == pytest.approx(0.01, rel=1e-9)


def test_m4_fallback_no_consecutive_pairs_in_window(sample_fills):
    # Tight 60s window eliminates both pairs
    assert m4_median_spread_fallback(sample_fills, "EL", window_ms=60_000) is None


def test_m4_fallback_empty_family(sample_fills):
    assert m4_median_spread_fallback(sample_fills, "WE") is None


def test_m4_fallback_isolates_by_outcome_index():
    """Consecutive fills on YES vs NO tokens must NOT be counted as spread.

    Without the outcome_index filter, consecutive fills at YES=0.60 and
    NO=0.40 in the same market within 60s would produce a fake $0.20
    "spread." This test ensures same-outcome-only moves are measured.
    """
    # Market has alternating BUY YES ($0.60), BUY NO ($0.40) fills in the
    # same minute. Within each outcome the price is flat; cross-outcome
    # would show 0.20 delta.
    df = pd.DataFrame([
        {"market_slug": "m1", "family": "EL", "price": 0.60, "size_usd": 10,
         "size_tokens": 20, "side": "BUY", "outcome_index": 0,
         "taker_address": "0xA", "ts_ms": _t(12, 0)},
        {"market_slug": "m1", "family": "EL", "price": 0.40, "size_usd": 10,
         "size_tokens": 20, "side": "BUY", "outcome_index": 1,
         "taker_address": "0xB", "ts_ms": _t(12, 0) + 1_000},
        {"market_slug": "m1", "family": "EL", "price": 0.60, "size_usd": 10,
         "size_tokens": 20, "side": "BUY", "outcome_index": 0,
         "taker_address": "0xC", "ts_ms": _t(12, 0) + 2_000},
        # Intra-outcome 0 move (flat on YES) → non-zero filter drops it
        # Cross-outcome "moves" should NOT be measured at all
    ])
    # All intra-outcome pairs are flat (0) → filtered out → no non-zero
    # spreads remain → returns None
    assert m4_median_spread_fallback(df, "EL") is None


def test_m4_fallback_reports_mean_of_nonzero():
    """Mean of non-zero deltas, zero-deltas filtered out."""
    df = pd.DataFrame([
        # Two fills on same outcome, same tick — filtered out
        {"market_slug": "m1", "family": "EL", "price": 0.50, "size_usd": 10,
         "size_tokens": 20, "side": "BUY", "outcome_index": 0,
         "taker_address": "0xA", "ts_ms": _t(12, 0)},
        {"market_slug": "m1", "family": "EL", "price": 0.50, "size_usd": 10,
         "size_tokens": 20, "side": "BUY", "outcome_index": 0,
         "taker_address": "0xB", "ts_ms": _t(12, 0) + 1_000},
        # Then a 1¢ move (non-zero) — included
        {"market_slug": "m1", "family": "EL", "price": 0.51, "size_usd": 10,
         "size_tokens": 20, "side": "BUY", "outcome_index": 0,
         "taker_address": "0xC", "ts_ms": _t(12, 0) + 2_000},
        # Then another same-tick (filtered)
        {"market_slug": "m1", "family": "EL", "price": 0.51, "size_usd": 10,
         "size_tokens": 20, "side": "BUY", "outcome_index": 0,
         "taker_address": "0xD", "ts_ms": _t(12, 0) + 3_000},
        # Then a 3¢ move
        {"market_slug": "m1", "family": "EL", "price": 0.48, "size_usd": 10,
         "size_tokens": 20, "side": "BUY", "outcome_index": 0,
         "taker_address": "0xE", "ts_ms": _t(12, 0) + 4_000},
    ])
    # Non-zero deltas: 0.01 (0.50→0.51), 0.03 (0.51→0.48). Mean = 0.02.
    val = m4_median_spread_fallback(df, "EL")
    assert val == pytest.approx(0.02, rel=1e-6)


# ── M5 fee ────────────────────────────────────────────────────────────────

def test_m5_uses_event_lane_for_non_sports(sample_fills):
    # EL median price = median(0.50, 0.51, 0.30, 0.31) = 0.405
    # Lane.EVENT → feeRate 0.04 → rate = 0.04 * 0.405 * (1 - 0.405) = 0.009639
    # fee per share = 0.405 * 0.009639 = 0.003904
    val = m5_fee_at_median_fill_price(sample_fills, "EL")
    assert 0.001 < val < 0.02
    # Must be strictly positive for non-edge prices
    assert val > 0


def test_m5_uses_sport_lane_for_sports(sample_fills):
    # SP median price = median(0.65, 0.66) = 0.655
    # Lane.SPORT → feeRate 0.03
    val = m5_fee_at_median_fill_price(sample_fills, "SP")
    assert 0.001 < val < 0.02


def test_m5_sport_rate_is_smaller_than_event_rate():
    """At the same price, SPORT lane has smaller fee than EVENT lane."""
    df_ev = pd.DataFrame([{"market_slug": "x", "family": "EL", "price": 0.5,
                           "size_usd": 1, "size_tokens": 2, "side": "BUY",
                           "taker_address": "0xA", "ts_ms": _t()}])
    df_sp = df_ev.copy()
    df_sp["family"] = "SP"
    assert m5_fee_at_median_fill_price(df_sp, "SP") < m5_fee_at_median_fill_price(df_ev, "EL")


def test_m5_empty_family(sample_fills):
    assert m5_fee_at_median_fill_price(sample_fills, "WE") == 0.0


# ── M6 whale concentration ────────────────────────────────────────────────

def test_m6_whale_concentration_captures_top5(sample_fills):
    # EL: 0xWHALE contributes 50 + 30 = 80 / 121 = 0.6612
    # With only 3 unique takers, top_n=5 captures everyone → 1.0
    # But top_n=1 captures just WHALE
    val = m6_whale_concentration(sample_fills, "EL", top_n=1)
    assert val == pytest.approx(80.0 / 121.0, rel=1e-9)
    # Default top_n=5 sees 3 takers → should be 1.0
    assert m6_whale_concentration(sample_fills, "EL") == pytest.approx(1.0)


def test_m6_empty_family(sample_fills):
    assert m6_whale_concentration(sample_fills, "WE") == 0.0


# ── M7 resolution source mix ──────────────────────────────────────────────

def test_m7_histogram(sample_markets):
    mix = m7_resolution_source_mix(sample_markets, "EL")
    assert mix == {"uma": 2}
    assert m7_resolution_source_mix(sample_markets, "SP") == {"sportradar": 1}


def test_m7_missing_source_bucketed_as_unknown():
    m = pd.DataFrame([
        {"market_slug": "x", "family": "EL", "resolution_source": None},
        {"market_slug": "y", "family": "EL", "resolution_source": ""},
        {"market_slug": "z", "family": "EL", "resolution_source": "uma"},
    ])
    assert m7_resolution_source_mix(m, "EL") == {"unknown": 2, "uma": 1}


def test_m7_empty_family(sample_markets):
    assert m7_resolution_source_mix(sample_markets, "WE") == {}


# ── M8 resolution timing ──────────────────────────────────────────────────

def test_m8_median_and_p95(sample_markets):
    stats = m8_resolution_timing(sample_markets, "EL")
    # el-a resolved on time → 0s late
    # el-b resolved 6h late → 21600s
    assert stats["median_s"] == pytest.approx(10800.0)  # median of 0 and 21600
    assert stats["p95_s"] == pytest.approx(0.95 * 21600.0, rel=1e-3)


def test_m8_empty_family(sample_markets):
    stats = m8_resolution_timing(sample_markets, "WE")
    assert math.isnan(stats["median_s"])
    assert math.isnan(stats["p95_s"])


# ── M9 historical depth ───────────────────────────────────────────────────

def test_m9_earliest_iso(sample_fills):
    iso = m9_historical_depth(sample_fills, "EL")
    assert iso is not None
    assert iso.startswith("2026-04-01T12:00:00")


def test_m9_empty_family(sample_fills):
    assert m9_historical_depth(sample_fills, "WE") is None


# ── M10 retail fills/day ──────────────────────────────────────────────────

def test_m10_excludes_whales():
    # Build a dataset with one whale (3 large fills) and three retail on
    # different days
    rows: list[dict] = []
    for i in range(3):
        rows.append({"market_slug": "m1", "family": "EL", "price": 0.5,
                     "size_usd": 10000.0, "size_tokens": 20000.0, "side": "BUY",
                     "taker_address": "0xWHALE", "ts_ms": _t(12, 0, day=1 + i)})
    for day in (1, 2, 3):
        for _ in range(2):
            rows.append({"market_slug": "m1", "family": "EL", "price": 0.5,
                         "size_usd": 10.0, "size_tokens": 20.0, "side": "BUY",
                         "taker_address": f"0xR{day}", "ts_ms": _t(12, 0, day=day)})
    df = pd.DataFrame(rows)
    # With top_n_whales=1, retail = everyone except 0xWHALE.
    # 3 retail takers, 2 fills/day each, 3 days → median 2.0
    val = m10_retail_fills_per_day(df, "EL", top_n_whales=1)
    assert val == pytest.approx(2.0)


def test_m10_empty_family(sample_fills):
    assert m10_retail_fills_per_day(sample_fills, "WE") == 0.0


# ── M11 time-of-day heatmap ───────────────────────────────────────────────

def test_m11_normalized_hours(sample_fills):
    heat = m11_time_of_day_heatmap(sample_fills, "EL")
    assert len(heat) == 24
    # Hours touched: 12 (two fills), 13 (two fills) → total 4
    assert heat[12] == pytest.approx(0.5)
    assert heat[13] == pytest.approx(0.5)
    assert sum(heat) == pytest.approx(1.0)


def test_m11_empty_family(sample_fills):
    heat = m11_time_of_day_heatmap(sample_fills, "WE")
    assert heat == [0.0] * 24


# ── M12 liquidity regime DIRECT + FALLBACK ────────────────────────────────

def test_m12_direct_with_good_depth(sample_fills):
    snaps = {
        ("el-a", (_t(12, 0) // 60_000) * 60_000): {"bid_depth_usd_2c": 200.0,
                                                   "ask_depth_usd_2c": 200.0},
        ("el-a", (_t(12, 2) // 60_000) * 60_000): {"bid_depth_usd_2c": 50.0,
                                                   "ask_depth_usd_2c": 200.0},
        ("el-b", (_t(13, 0) // 60_000) * 60_000): {"bid_depth_usd_2c": 150.0,
                                                   "ask_depth_usd_2c": 150.0},
        ("el-b", (_t(13, 5) // 60_000) * 60_000): {"bid_depth_usd_2c": 50.0,
                                                   "ask_depth_usd_2c": 50.0},
    }
    val = m12_liquidity_regime_direct(sample_fills, snaps, "EL",
                                      depth_threshold_usd=BOOK_DEPTH_THRESHOLD_USD)
    # 2 of 4 minute-buckets have both bid+ask >= 100
    assert val == pytest.approx(0.5)


def test_m12_direct_no_snapshots_returns_none(sample_fills):
    assert m12_liquidity_regime_direct(sample_fills, {}, "EL") is None


def test_m12_fallback_two_sided_minutes():
    # One market with both BUY and SELL in the same minute
    df = pd.DataFrame([
        {"market_slug": "m1", "family": "EL", "price": 0.5, "size_usd": 10,
         "size_tokens": 20, "side": "BUY",
         "taker_address": "0xA", "ts_ms": _t(12, 0)},
        {"market_slug": "m1", "family": "EL", "price": 0.5, "size_usd": 10,
         "size_tokens": 20, "side": "SELL",
         "taker_address": "0xB", "ts_ms": _t(12, 0) + 30_000},
        # m1 at minute 12:01 — only BUY, should NOT count
        {"market_slug": "m1", "family": "EL", "price": 0.5, "size_usd": 10,
         "size_tokens": 20, "side": "BUY",
         "taker_address": "0xC", "ts_ms": _t(12, 1)},
    ])
    val = m12_liquidity_regime_fallback(df, "EL")
    # 2 unique market-minutes; 1 has both sides → 0.5
    assert val == pytest.approx(0.5)


def test_m12_fallback_empty_family(sample_fills):
    assert m12_liquidity_regime_fallback(sample_fills, "WE") == 0.0


# ── M13 Gamma coverage ────────────────────────────────────────────────────

def test_m13_coverage_fraction(sample_markets):
    assert m13_gamma_api_coverage(sample_markets, "EL") == pytest.approx(1.0)
    assert m13_gamma_api_coverage(sample_markets, "SP") == pytest.approx(0.0)


def test_m13_missing_column_returns_zero():
    m = pd.DataFrame([{"market_slug": "x", "family": "EL"}])
    assert m13_gamma_api_coverage(m, "EL") == 0.0


def test_m13_empty_family(sample_markets):
    assert m13_gamma_api_coverage(sample_markets, "WE") == 0.0
