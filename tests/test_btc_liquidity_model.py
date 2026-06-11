from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from polybot.research import btc_liquidity_model as model


def test_etf_flow_buckets_capture_outflow_regimes() -> None:
    assert model.etf_total_bucket(-650.0) == "outflow_500m_plus"
    assert model.etf_total_bucket(-250.0) == "outflow_100m_300m"
    assert model.etf_total_bucket(75.0) == "flat_abs_100m"
    assert model.etf_total_bucket(650.0) == "inflow_500m_plus"
    assert model.etf_flow5_bucket(-1_441.5) == "flow5_outflow_1b_plus"


def test_stablecoin_buckets_capture_mint_burn_regimes() -> None:
    assert model.stable_7d_bucket(-1_250_000_000.0) == "burn_1b_plus"
    assert model.stable_7d_bucket(460_000_000.0) == "mint_0_1b"
    assert model.stable_30d_bucket(-6_000_000_000.0) == "burn_5b_plus"
    assert model.stable_30d_bucket(1_420_000_000.0) == "mint_0_5b"
    assert model.stable_30d_bucket(18_000_000_000.0) == "mint_extreme_14b_plus"


def test_streak_bucket_labels_direction_and_length() -> None:
    assert model.etf_streak_bucket(-1, 5) == "outflow_streak_5_plus"
    assert model.etf_streak_bucket(-1, 3) == "outflow_streak_3_4"
    assert model.etf_streak_bucket(1, 5) == "inflow_streak_5_plus"
    assert model.etf_streak_bucket(0, 0) == "zero_flow"


def test_formatters_are_operator_readable() -> None:
    assert model.format_percent(0.01234) == "+1.23%"
    assert model.format_percent(-0.004) == "-0.40%"
    assert model.format_billions(1_420_000_000.0) == "+1.42B"
    assert model.format_billions(-1_080_000_000.0) == "-1.08B"


def test_stablecoin_fetch_cache_has_ttl_and_stale_status(monkeypatch) -> None:
    model.clear_data_caches()
    calls = {"count": 0}

    def fake_json(url: str, timeout: int = 60) -> list[dict[str, object]]:
        assert url == model.STABLECOIN_TOTAL_URL
        calls["count"] += 1
        if calls["count"] == 1:
            return [
                {
                    "date": int(dt.datetime(2026, 1, 1, tzinfo=dt.UTC).timestamp()),
                    "totalCirculatingUSD": {"peggedUSD": 100.0},
                }
            ]
        raise RuntimeError("source down")

    monkeypatch.setattr(model, "_read_json_url", fake_json)

    first = model.fetch_total_stablecoin_history(ttl_seconds=30)
    second = model.fetch_total_stablecoin_history(ttl_seconds=30)
    stale = model.fetch_total_stablecoin_history(ttl_seconds=0)

    assert calls["count"] == 2
    assert first.equals(second)
    assert first.equals(stale)
    status = model.source_status_frame()
    row = status.loc[status["source"] == "Total stablecoins"].iloc[0]
    assert row["status"] == "stale"
    assert "source down" in row["detail"]
    model.clear_data_caches()


def test_seasonality_score_ignores_sparse_day_and_event_buckets() -> None:
    index = pd.date_range("2020-01-01", periods=500, freq="D")
    train = pd.DataFrame(
        {
            "month_cat": ["month_05"] * 500,
            "weekday_cat": ["weekday_4"] * 500,
            "dom_cat": ["other"] * 500,
            "event_cat": ["none"] * 500,
            "fwd_1d": [0.01] * 500,
        },
        index=index,
    )
    train.loc[index[:8], "dom_cat"] = "dom_05_22"
    train.loc[index[:8], "event_cat"] = "pizza_day"
    train.loc[index[:8], "fwd_1d"] = -0.20
    row = pd.Series(
        {
            "month_cat": "month_05",
            "weekday_cat": "weekday_4",
            "dom_cat": "dom_05_22",
            "event_cat": "pizza_day",
        }
    )

    assert model._seasonality_score(row, train, 1) > 0


def test_validation_metrics_include_baselines_and_edge() -> None:
    index = pd.date_range("2024-07-01", periods=12, freq="D")
    actuals = [0.01, -0.005, 0.004, -0.003, 0.008, -0.004, 0.006, -0.002, 0.004, -0.006, 0.005, -0.001]
    scores = [0.004, -0.004, 0.003, -0.003, 0.005, -0.005, 0.002, -0.002, 0.004, -0.004, 0.003, -0.003]
    scored = pd.DataFrame(
        {
            "target_available_1d": [True] * 12,
            "etf_Total": [100.0] * 12,
            "fwd_1d": actuals,
            "ret_7d": [-score for score in scores],
            "score_seasonality_1d": scores,
            "score_etf_flow_1d": scores,
            "score_stablecoins_1d": scores,
            "score_technicals_1d": scores,
            "score_combined_1d": scores,
        },
        index=index,
    )

    metrics = model._validation_metrics(scored, 1)
    by_model = {row["model"]: row for row in metrics if row["coverage"] in {"all_signals", "baseline"}}

    assert {"always_bullish", "always_bearish", "prevalence_drift", "naive_momentum"} <= set(by_model)
    assert "edge_vs_best_baseline" in by_model["combined"]
    assert by_model["combined"]["edge_vs_best_baseline"] > 0


def test_category_evidence_shrinks_thin_bucket_toward_prior() -> None:
    train = pd.DataFrame(
        {
            "bucket": ["target"] * 2 + ["other"] * 18,
            "fwd_1d": [0.10, 0.08] + [0.0] * 18,
        }
    )
    row = pd.Series({"bucket": "target"})

    evidence = model._category_evidence("test", row, train, 1, [("bucket", 1.0, 10)])

    prior = float(train["fwd_1d"].mean())
    raw = 0.09
    expected = prior + (2 / 12) * (raw - prior)
    assert evidence.raw_score == pytest.approx(raw)
    assert evidence.score == pytest.approx(expected)
    assert evidence.evidence_quality < 0.35
    assert evidence.thin_features == 1
    assert evidence.feature_rows[0]["status"] == "thin"


def test_combined_score_reweights_around_available_evidence() -> None:
    def ev(component: str, score: float, quality: float) -> model.CategoryEvidence:
        return model.CategoryEvidence(
            component=component,
            score=score,
            raw_score=score,
            prior_score=0.0,
            evidence_quality=quality,
            available_weight=quality,
            reliability=quality,
            effective_sample_size=10.0,
            min_sample_size=10,
            available_features=1 if quality else 0,
            thin_features=0,
            feature_rows=(),
        )

    evidence = {
        "seasonality": ev("seasonality", 0.010, 1.0),
        "etf_flow": ev("etf_flow", 0.200, 0.0),
        "stablecoins": ev("stablecoins", 0.030, 0.5),
        "technicals": ev("technicals", -0.020, 1.0),
    }

    score, quality = model._combined_score_from_evidence(evidence, model.BASE_COMPONENT_WEIGHTS)

    denominator = 0.20 + (0.25 * 0.5) + 0.25
    expected = (0.010 * 0.20 + 0.030 * 0.25 * 0.5 - 0.020 * 0.25) / denominator
    assert score == pytest.approx(expected)
    assert quality == pytest.approx(denominator)


def test_signal_strength_caps_weak_evidence_and_source_quality() -> None:
    assert model._score_to_signal_strength(0.02, edge_vs_best_baseline=0.005, evidence_quality=0.1) <= 53
    assert model._score_to_signal_strength(0.02, edge_vs_best_baseline=-0.001, evidence_quality=1.0) <= 55
    assert model._score_to_signal_strength(0.02, edge_vs_best_baseline=0.005, evidence_quality=1.0, source_quality=0.0) <= 53


def test_forecast_ledger_excludes_incomplete_future_targets() -> None:
    scored = _small_scored_frame()
    scored.loc[scored.index[-1], "target_available_1d"] = False

    ledger = model.build_walk_forward_forecast_ledger(scored, 1)

    assert len(ledger) == len(scored) - 1
    assert pd.Timestamp(scored.index[-1]).date() not in set(ledger["forecast_date"])


def test_forecast_ledger_produces_expected_fields() -> None:
    ledger = model.build_walk_forward_forecast_ledger(_small_scored_frame(), 1)

    expected = {
        "forecast_date",
        "due_date",
        "horizon",
        "model",
        "direction",
        "expected_return",
        "actual_return",
        "actual_direction",
        "is_correct",
        "signal_strength",
        "evidence_quality",
        "source_quality",
        "edge_vs_best_baseline",
        "beats_best_baseline",
        "strategy_return",
        "absolute_error",
        "squared_error",
        "signal_bin",
        "evidence_bin",
        "edge_bin",
    }
    assert expected <= set(ledger.columns)
    assert set(ledger["model"]) == {"combined"}
    assert ledger["source_quality"].eq(1.0).all()


def test_forecast_ledger_edge_uses_shared_expected_edge_helper() -> None:
    scored = _small_scored_frame()
    ledger = model.build_walk_forward_forecast_ledger(scored, 1)

    for row in ledger.to_dict(orient="records"):
        edge, _baseline_pred, _baseline_expected, _baseline_direction, _baseline_expected_strategy = (
            model._expected_edge_vs_baseline(
                scored,
                pd.Timestamp(row["forecast_date"]),
                1,
                float(row["expected_return"]),
            )
        )
        assert row["edge_vs_best_baseline"] == pytest.approx(edge)
        assert row["edge_bin"] == model.baseline_edge_bin(edge)


def test_effective_sample_size_penalizes_overlapping_horizons() -> None:
    assert model.effective_sample_size(41, "7D") == 5
    assert model.effective_sample_size(41, "1D") == 41


def test_calibration_unavailable_when_raw_or_effective_sample_is_weak() -> None:
    small = _synthetic_forecast_ledger(10, "1D")
    weak_effective = _synthetic_forecast_ledger(41, "7D")

    small_table = model.build_calibration_table(small)
    weak_table = model.build_calibration_table(weak_effective)

    assert small_table.iloc[0]["confidence_status"] == "insufficient_sample"
    assert weak_table.iloc[0]["confidence_status"] == "weak_effective_n"
    assert small_table.iloc[0]["calibrated_confidence"] == "unavailable"
    assert weak_table.iloc[0]["calibrated_confidence"] == "unavailable"


def test_calibration_shrinks_raw_hit_rate_toward_baseline() -> None:
    ledger = _synthetic_forecast_ledger(100, "1D", hit_rate=0.60, baseline_hit_rate=0.50)

    table = model.build_calibration_table(ledger)

    assert table.iloc[0]["confidence_status"] == "ok"
    assert table.iloc[0]["hit_rate"] == pytest.approx(0.60)
    assert table.iloc[0]["baseline_hit_rate"] == pytest.approx(0.50)
    assert table.iloc[0]["calibrated_confidence"] == "57%"
    assert "signal_brier_proxy" in table.columns


def test_current_calibration_stays_unavailable_without_matching_bucket() -> None:
    current = pd.DataFrame(
        [
            {
                "horizon": "1D",
                "direction": "Bullish",
                "signal_strength": 58,
                "evidence_quality": 0.8,
                "edge_vs_best_baseline": 0.002,
                "calibrated_confidence": "unavailable",
            }
        ]
    )

    calibrated = model.apply_current_calibration(current, pd.DataFrame())

    assert calibrated.iloc[0]["calibrated_confidence"] == "unavailable"
    assert calibrated.iloc[0]["calibration_status"] == "no_matching_bucket"


def test_current_calibration_becomes_percentage_when_bucket_qualifies() -> None:
    calibration = model.build_calibration_table(
        _synthetic_forecast_ledger(100, "1D", hit_rate=0.60, baseline_hit_rate=0.50)
    )
    current = pd.DataFrame(
        [
            {
                "horizon": "1D",
                "direction": "Bullish",
                "signal_strength": 58,
                "evidence_quality": 0.8,
                "edge_vs_best_baseline": 0.002,
                "calibrated_confidence": "unavailable",
            }
        ]
    )

    calibrated = model.apply_current_calibration(current, calibration)

    assert calibrated.iloc[0]["calibration_status"] == "ok"
    assert calibrated.iloc[0]["calibrated_confidence"] == "57%"


def test_current_calibration_blocks_degraded_source_quality() -> None:
    calibration = model.build_calibration_table(
        _synthetic_forecast_ledger(100, "1D", hit_rate=0.60, baseline_hit_rate=0.50)
    )
    current = pd.DataFrame(
        [
            {
                "horizon": "1D",
                "direction": "Bullish",
                "signal_strength": 58,
                "evidence_quality": 0.8,
                "source_quality": 0.0,
                "edge_vs_best_baseline": 0.002,
                "calibrated_confidence": "unavailable",
            }
        ]
    )

    calibrated = model.apply_current_calibration(current, calibration)

    assert calibrated.iloc[0]["calibrated_confidence"] == "unavailable"
    assert calibrated.iloc[0]["calibration_status"] == "source_degraded"


def _small_scored_frame() -> pd.DataFrame:
    index = pd.date_range("2024-07-01", periods=5, freq="D")
    return pd.DataFrame(
        {
            "target_available_1d": [True] * 5,
            "etf_Total": [100.0] * 5,
            "fwd_1d": [0.01, -0.01, 0.008, -0.006, 0.004],
            "score_combined_1d": [0.006, -0.005, 0.004, -0.003, 0.002],
            "evidence_quality_combined_1d": [0.8] * 5,
        },
        index=index,
    )


def _synthetic_forecast_ledger(
    n: int,
    horizon: str,
    hit_rate: float = 0.60,
    baseline_hit_rate: float = 0.50,
) -> pd.DataFrame:
    correct_count = int(round(n * hit_rate))
    baseline_correct_count = int(round(n * baseline_hit_rate))
    rows = []
    for idx in range(n):
        is_correct = idx < correct_count
        baseline_is_correct = idx < baseline_correct_count
        actual = 0.01 if is_correct else -0.01
        rows.append(
            {
                "forecast_date": dt.date(2024, 7, 1) + dt.timedelta(days=idx),
                "due_date": dt.date(2024, 7, 1) + dt.timedelta(days=idx + model.horizon_days_from_label(horizon)),
                "horizon": horizon,
                "model": "combined",
                "direction": "Bullish",
                "expected_return": 0.004,
                "actual_return": actual,
                "actual_direction": "Bullish" if is_correct else "Bearish",
                "is_correct": is_correct,
                "signal_strength": 58,
                "evidence_quality": 0.8,
                "source_quality": 1.0,
                "edge_vs_best_baseline": 0.002,
                "beats_best_baseline": True,
                "strategy_return": 0.01 if is_correct else -0.01,
                "baseline_direction": "Bullish" if baseline_is_correct else "Bearish",
                "baseline_expected_return": 0.001,
                "baseline_strategy_return": 0.0,
                "baseline_is_correct": baseline_is_correct,
                "absolute_error": abs(actual - 0.004),
                "squared_error": (actual - 0.004) ** 2,
                "signal_bin": model.signal_strength_bin(58),
                "evidence_bin": model.evidence_quality_bin(0.8),
                "edge_bin": model.baseline_edge_bin(0.002),
            }
        )
    return pd.DataFrame(rows)
