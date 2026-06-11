from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.analyze_capture import (
    RECOMMENDATION_GO,
    RECOMMENDATION_HOLD_BREADTH,
    RECOMMENDATION_HOLD_STALE,
    RECOMMENDATION_KILL,
    analyze_capture_file,
    build_recommendation,
    conservative_fill_outcome,
    is_high_toxicity,
    is_low_toxicity,
    render_markdown_report,
)


def _obs(
    capture_id: str,
    when: datetime,
    *,
    market_id: str = "m1",
    spread: float = 0.04,
    vpin_value: float = 0.2,
    vpin_stale: bool = False,
    cusum_triggered: bool = False,
    imbalance: float = 0.1,
    trade_ts: int | None = None,
) -> dict[str, object]:
    best_bid = 0.50 - spread / 2.0
    best_ask = 0.50 + spread / 2.0
    return {
        "event": "research_capture_observation",
        "capture_schema": "maker_microstructure_v1",
        "capture_id": capture_id,
        "capture_time_utc": when.isoformat(),
        "market_id": market_id,
        "condition_id": f"condition-{market_id}",
        "token_id": f"token-{market_id}",
        "question": f"Question {market_id}",
        "outcome": "Yes",
        "lane": "FAST",
        "source": "test",
        "ws_event_type": "price_change",
        "ws_timestamp_ms": int(when.timestamp() * 1000),
        "best_bid": round(best_bid, 6),
        "best_ask": round(best_ask, 6),
        "spread": round(spread, 6),
        "best_bid_size": 10.0,
        "best_ask_size": 12.0,
        "yes_price": 0.5,
        "mid_price": 0.5,
        "microprice": 0.5,
        "order_book_imbalance": imbalance,
        "realized_vol_bps": 1.0,
        "vpin_value": vpin_value,
        "vpin_stale": vpin_stale,
        "cusum_triggered": cusum_triggered,
        "cusum_direction": 0,
        "last_trade_price": 0.5,
        "last_trade_side": "BUY",
        "last_trade_aggressor": "BUY",
        "last_trade_size": 5.0,
        "last_trade_age_seconds": 1.0,
        "last_trade_timestamp_ms": trade_ts,
        "book_hash": f"book-{capture_id}",
        "price_change_level_price": None,
        "price_change_level_side": None,
        "price_change_level_size": None,
    }


def _label(
    capture_id: str,
    capture_time: datetime,
    *,
    market_id: str = "m1",
    horizon_seconds: int = 10,
    end_mid: float = 0.49,
) -> dict[str, object]:
    return {
        "event": "research_capture_label",
        "capture_schema": "maker_microstructure_v1",
        "capture_id": capture_id,
        "market_id": market_id,
        "condition_id": f"condition-{market_id}",
        "capture_time_utc": capture_time.isoformat(),
        "label_time_utc": (capture_time + timedelta(seconds=horizon_seconds)).isoformat(),
        "target_horizon_seconds": horizon_seconds,
        "observed_horizon_seconds": float(horizon_seconds),
        "mid_price_start": 0.5,
        "mid_price_end": end_mid,
        "mid_price_delta": round(end_mid - 0.5, 6),
        "mid_price_return_bps": round((end_mid - 0.5) / 0.5 * 10_000.0, 6),
        "mid_price_direction": 1 if end_mid > 0.5 else -1 if end_mid < 0.5 else 0,
    }


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_analyze_capture_report_with_small_synthetic_file(tmp_path: Path) -> None:
    start = datetime(2026, 3, 16, 0, 0, tzinfo=timezone.utc)
    rows: list[dict[str, object]] = []
    end_mids = [0.47, 0.53, 0.50, 0.46, 0.54]
    for index, end_mid in enumerate(end_mids):
        capture_id = f"cap-{index}"
        when = start + timedelta(seconds=index * 10)
        rows.append(
            _obs(
                capture_id,
                when,
                vpin_value=0.2 if index % 2 == 0 else 0.7,
                cusum_triggered=index >= 3,
                imbalance=0.1 if index < 2 else 0.6,
                trade_ts=1_000 + index,
            )
        )
        for horizon in (10, 30, 60):
            rows.append(_label(capture_id, when, horizon_seconds=horizon, end_mid=end_mid))

    path = tmp_path / "capture.jsonl"
    _write_jsonl(path, rows)

    analysis = analyze_capture_file(path, min_fill_obs=1, min_regime_obs=1, regime_horizon_seconds=10)
    report = render_markdown_report(analysis)

    assert analysis["overview"]["record_count"] == 20
    assert analysis["overview"]["observation_count"] == 5
    assert analysis["overview"]["label_count"] == 15
    assert len(analysis["fill_proxy"]) == 3
    assert "## Dataset Overview" in report
    assert "## Conservative Fill Proxy" in report
    assert "## Go/Hold/Kill Recommendation" in report


def test_fill_proxy_logic_marks_mid_cross_as_fill() -> None:
    observation = _obs("cap-1", datetime(2026, 3, 16, tzinfo=timezone.utc), spread=0.04)
    label = _label("cap-1", datetime(2026, 3, 16, tzinfo=timezone.utc), end_mid=0.46)

    outcome = conservative_fill_outcome(observation, label)

    assert outcome["filled"] is True
    assert outcome["side"] == "bid"
    assert outcome["adverse_pnl"] == pytest.approx(-0.02)


def test_regime_classification_uses_vpin_cusum_and_imbalance() -> None:
    low = _obs(
        "cap-low",
        datetime(2026, 3, 16, tzinfo=timezone.utc),
        vpin_value=0.2,
        vpin_stale=False,
        cusum_triggered=False,
        imbalance=0.1,
    )
    high = _obs(
        "cap-high",
        datetime(2026, 3, 16, tzinfo=timezone.utc),
        vpin_value=0.8,
        vpin_stale=False,
        cusum_triggered=True,
        imbalance=0.7,
    )

    assert is_low_toxicity(low) is True
    assert is_high_toxicity(low) is False
    assert is_low_toxicity(high) is False
    assert is_high_toxicity(high) is True


def test_recommendation_output_matches_thresholds() -> None:
    assert build_recommendation(20.0, 90.0, 10) == RECOMMENDATION_HOLD_STALE
    assert build_recommendation(40.0, 10.0, 10) == RECOMMENDATION_KILL
    assert build_recommendation(40.0, 45.0, 4) == RECOMMENDATION_GO
    assert build_recommendation(40.0, 45.0, 3) == RECOMMENDATION_HOLD_BREADTH
