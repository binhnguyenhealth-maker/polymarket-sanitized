from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from polybot.research.btc_commentary_scorecard import (
    build_current_comment_rows,
    grade_comment_record,
)
from polybot.research.btc_liquidity_model import ModelPayload


def test_grade_comment_record_rewards_confident_correct_direction() -> None:
    frame = pd.DataFrame(
        {"close": [100.0, 104.0]},
        index=pd.to_datetime(["2026-01-01", "2026-01-02"]),
    )
    record = {
        "comment_id": "correct",
        "anchor_date": "2026-01-01",
        "due_date": "2026-01-02",
        "horizon": "1D",
        "horizon_days": 1,
        "direction": "Bullish",
        "confidence": 80,
        "expected_return": 0.02,
        "anchor_price": 100.0,
        "status": "pending",
    }

    graded = grade_comment_record(record, frame, dt.date(2026, 1, 3))

    assert graded["status"] == "graded"
    assert graded["actual_return"] == pytest.approx(0.04)
    assert graded["actual_direction"] == "Bullish"
    assert graded["correctness"] == 1.0
    assert graded["grade"] in {"A", "B"}


def test_grade_comment_record_penalizes_wrong_high_confidence_direction() -> None:
    frame = pd.DataFrame(
        {"close": [100.0, 104.0]},
        index=pd.to_datetime(["2026-01-01", "2026-01-02"]),
    )
    record = {
        "comment_id": "wrong",
        "anchor_date": "2026-01-01",
        "due_date": "2026-01-02",
        "horizon": "1D",
        "horizon_days": 1,
        "direction": "Bearish",
        "confidence": 90,
        "expected_return": -0.01,
        "anchor_price": 100.0,
        "status": "pending",
    }

    graded = grade_comment_record(record, frame, dt.date(2026, 1, 3))

    assert graded["status"] == "graded"
    assert graded["actual_direction"] == "Bullish"
    assert graded["correctness"] == 0.0
    assert graded["grade"] == "F"
    assert graded["grade_score"] < 25


def test_build_current_comment_rows_emits_outlook_and_component_comments() -> None:
    payload = _minimal_payload()

    comments = build_current_comment_rows(payload)

    assert len(comments) == 5
    assert comments["comment_id"].is_unique
    assert set(comments["comment_type"]) == {"outlook", "component"}
    assert set(comments["component"]) == {
        "combined",
        "seasonality",
        "etf_flow",
        "stablecoins",
        "technicals",
    }
    assert comments["signal_strength"].between(1, 99).all()
    assert set(comments["calibrated_confidence"]) == {"unavailable"}


def test_grade_comment_record_penalizes_correct_direction_large_magnitude_error() -> None:
    frame = pd.DataFrame(
        {"close": [100.0, 101.0]},
        index=pd.to_datetime(["2026-01-01", "2026-01-02"]),
    )
    record = {
        "comment_id": "large-error",
        "anchor_date": "2026-01-01",
        "due_date": "2026-01-02",
        "horizon": "1D",
        "horizon_days": 1,
        "direction": "Bullish",
        "signal_strength": 80,
        "confidence": 80,
        "expected_return": 0.10,
        "anchor_price": 100.0,
        "status": "pending",
    }

    graded = grade_comment_record(record, frame, dt.date(2026, 1, 3))

    assert graded["correctness"] == 1.0
    assert graded["absolute_error"] == pytest.approx(0.09)
    assert graded["grade_score"] < 80


def test_grade_comment_record_treats_low_signal_neutral_forecast_fairly() -> None:
    frame = pd.DataFrame(
        {"close": [100.0, 100.05]},
        index=pd.to_datetime(["2026-01-01", "2026-01-02"]),
    )
    record = {
        "comment_id": "neutral",
        "anchor_date": "2026-01-01",
        "due_date": "2026-01-02",
        "horizon": "1D",
        "horizon_days": 1,
        "direction": "Neutral",
        "signal_strength": 50,
        "confidence": 50,
        "expected_return": 0.0,
        "anchor_price": 100.0,
        "status": "pending",
    }

    graded = grade_comment_record(record, frame, dt.date(2026, 1, 3))

    assert graded["actual_direction"] == "Neutral"
    assert graded["correctness"] == 1.0
    assert graded["grade_score"] >= 75


def _minimal_payload() -> ModelPayload:
    index = pd.to_datetime(["2026-01-01"])
    frame = pd.DataFrame(
        {
            "open": [100.0],
            "high": [102.0],
            "low": [99.0],
            "close": [101.0],
            "month_cat": ["month_01"],
            "weekday_cat": ["weekday_3"],
            "trend_bucket": ["uptrend"],
            "rsi_14": [58.0],
            "boll_z_20": [0.35],
        },
        index=index,
    )
    etf_flows = pd.DataFrame(
        {"Total": [120.0], "etf_flow_5d_m": [240.0], "etf_streak_bucket": ["inflow_streak_1_2"]},
        index=index,
    )
    stable_assets = pd.DataFrame(
        [
            {"symbol": "USDT", "delta_30d": 1_200_000_000.0},
            {"symbol": "USDC", "delta_30d": -400_000_000.0},
        ]
    )
    current_scores = pd.DataFrame(
        [
            {
                "horizon": "1D",
                "direction": "Bullish",
                "signal_strength": 62,
                "calibrated_confidence": "unavailable",
                "calibration_status": "no_matching_bucket",
                "expected_return": 0.004,
                "seasonality": 0.002,
                "etf_flow": 0.003,
                "stablecoins": 0.004,
                "technicals": 0.001,
                "validation_hit_rate": 0.54,
            }
        ]
    )
    component_rows = pd.DataFrame(
        [
            {"horizon": "1D", "component": "seasonality", "score": 0.002, "direction": "Bullish", "signal_strength": 56, "calibrated_confidence": "unavailable"},
            {"horizon": "1D", "component": "etf_flow", "score": 0.003, "direction": "Bullish", "signal_strength": 57, "calibrated_confidence": "unavailable"},
            {"horizon": "1D", "component": "stablecoins", "score": 0.004, "direction": "Bullish", "signal_strength": 58, "calibrated_confidence": "unavailable"},
            {"horizon": "1D", "component": "technicals", "score": 0.001, "direction": "Neutral", "signal_strength": 51, "calibrated_confidence": "unavailable"},
        ]
    )
    return ModelPayload(
        frame=frame,
        etf_flows=etf_flows,
        stable_assets=stable_assets,
        metrics=pd.DataFrame(),
        current_scores=current_scores,
        component_rows=component_rows,
        current_date=dt.date(2026, 1, 1),
        latest_etf_date=dt.date(2026, 1, 1),
        generated_at_utc=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
    )
