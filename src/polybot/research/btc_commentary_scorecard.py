"""Prediction-comment ledger and grading for the BTC dashboard."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import numbers
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from polybot.research.btc_liquidity_model import ModelPayload, format_billions, format_percent


COMMENT_LEDGER_PATH = Path("data/btc_commentary_scorecard.jsonl")
SCHEMA_VERSION = "btc_comment_score_v1"
COMPONENT_LABELS = {
    "seasonality": "Seasonality",
    "etf_flow": "ETF Flows",
    "stablecoins": "Stablecoins",
    "technicals": "Technicals",
    "combined": "Combined",
}
SCORED_COMPONENTS = ("seasonality", "etf_flow", "stablecoins", "technicals")


@dataclass(frozen=True)
class ScorecardState:
    """Dashboard-ready scorecard state."""

    current_comments: pd.DataFrame
    ledger: pd.DataFrame
    summary: dict[str, Any]


def refresh_comment_ledger(
    payload: ModelPayload,
    ledger_path: Path = COMMENT_LEDGER_PATH,
) -> ScorecardState:
    """Append today's comments and grade older comments whose horizon elapsed."""

    generated_current_comments = build_current_comment_rows(payload)
    current_comment_ids = [str(row["comment_id"]) for row in generated_current_comments.to_dict(orient="records")]
    existing_records = load_comment_ledger(ledger_path)
    by_id = {str(record["comment_id"]): record for record in existing_records if record.get("comment_id")}
    for record in generated_current_comments.to_dict(orient="records"):
        by_id.setdefault(str(record["comment_id"]), record)

    graded_records = [
        grade_comment_record(record, payload.frame, payload.current_date)
        for record in by_id.values()
    ]
    graded_by_id = {str(record["comment_id"]): record for record in graded_records}
    graded_records.sort(
        key=lambda record: (
            str(record.get("anchor_date", "")),
            str(record.get("comment_type", "")),
            str(record.get("component", "")),
            str(record.get("horizon", "")),
        )
    )
    write_comment_ledger(ledger_path, graded_records)
    ledger = pd.DataFrame(graded_records)
    return ScorecardState(
        current_comments=pd.DataFrame(
            [graded_by_id[comment_id] for comment_id in current_comment_ids if comment_id in graded_by_id]
        ),
        ledger=ledger,
        summary=scorecard_summary(ledger),
    )


def build_current_comment_rows(payload: ModelPayload) -> pd.DataFrame:
    latest = payload.frame.iloc[-1]
    anchor_date = payload.current_date
    anchor_price = float(latest["close"])
    records: list[dict[str, Any]] = []
    generated_at = payload.generated_at_utc.isoformat(timespec="seconds")
    for row in payload.current_scores.to_dict(orient="records"):
        horizon = str(row["horizon"])
        days = horizon_days(horizon)
        statement = outlook_statement(row)
        records.append(
            _comment_record(
                anchor_date=anchor_date,
                anchor_price=anchor_price,
                generated_at=generated_at,
                comment_type="outlook",
                component="combined",
                horizon=horizon,
                horizon_days_value=days,
                direction=str(row["direction"]),
                signal_strength=int(row.get("signal_strength") or row.get("confidence") or 50),
                expected_return=float(row["expected_return"]),
                statement=statement,
                source="model_outlook",
            )
        )

    component_inputs = component_input_summary(payload)
    components = payload.component_rows.loc[
        payload.component_rows["component"].isin(SCORED_COMPONENTS)
    ].copy()
    for row in components.to_dict(orient="records"):
        component = str(row["component"])
        horizon = str(row["horizon"])
        days = horizon_days(horizon)
        statement = component_statement(component, row, component_inputs.get(component, ""))
        records.append(
            _comment_record(
                anchor_date=anchor_date,
                anchor_price=anchor_price,
                generated_at=generated_at,
                comment_type="component",
                component=component,
                horizon=horizon,
                horizon_days_value=days,
                direction=str(row["direction"]),
                signal_strength=int(row.get("signal_strength") or row.get("confidence") or 50),
                expected_return=float(row["score"]),
                statement=statement,
                source=f"component_{component}",
            )
        )
    return pd.DataFrame(records)


def _comment_record(
    *,
    anchor_date: dt.date,
    anchor_price: float,
    generated_at: str,
    comment_type: str,
    component: str,
    horizon: str,
    horizon_days_value: int,
    direction: str,
    signal_strength: int,
    expected_return: float,
    statement: str,
    source: str,
) -> dict[str, Any]:
    due_date = anchor_date + dt.timedelta(days=horizon_days_value)
    raw_id = f"{SCHEMA_VERSION}|{anchor_date}|{comment_type}|{component}|{horizon}"
    comment_id = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:16]
    signal_strength = max(1, min(99, int(signal_strength)))
    return {
        "schema_version": SCHEMA_VERSION,
        "comment_id": comment_id,
        "created_at_utc": generated_at,
        "anchor_date": anchor_date.isoformat(),
        "due_date": due_date.isoformat(),
        "horizon": horizon,
        "horizon_days": horizon_days_value,
        "comment_type": comment_type,
        "component": component,
        "component_label": COMPONENT_LABELS.get(component, component),
        "source": source,
        "statement": statement,
        "direction": direction,
        "signal_strength": signal_strength,
        "calibrated_confidence": "unavailable",
        "confidence": signal_strength,
        "expected_return": expected_return,
        "anchor_price": anchor_price,
        "status": "pending",
    }


def outlook_statement(row: dict[str, Any]) -> str:
    direction = str(row["direction"])
    signal_strength = int(row.get("signal_strength") or row.get("confidence") or 50)
    components = [
        float(row.get("seasonality", 0.0)),
        float(row.get("etf_flow", 0.0)),
        float(row.get("stablecoins", 0.0)),
        float(row.get("technicals", 0.0)),
    ]
    bullish = sum(score > 0.001 for score in components)
    bearish = sum(score < -0.001 for score in components)
    if direction == "Bullish":
        if signal_strength >= 64 and bullish >= 3:
            return "Long bias; use trigger confirmation and keep failure level tight."
        return "Mild long bias; require price confirmation before sizing."
    if direction == "Bearish":
        if signal_strength >= 64 and bearish >= 3:
            return "Risk-off bias; rallies need ETF/liquidity repair first."
        return "Mild risk-off; avoid chasing weakness without confirmation."
    return "No clear edge; wait for flow or technical confirmation."


def component_statement(component: str, row: dict[str, Any], current_input: str) -> str:
    label = COMPONENT_LABELS.get(component, component)
    return (
        f"{label} is {row['direction']} for {row['horizon']} "
        f"with expected contribution {format_percent(float(row['score']))}. "
        f"Input: {current_input}."
    )


def component_input_summary(payload: ModelPayload) -> dict[str, str]:
    latest = payload.frame.iloc[-1]
    etf = payload.etf_flows.iloc[-1]
    usdt = payload.stable_assets.loc[payload.stable_assets["symbol"] == "USDT"].head(1)
    usdc = payload.stable_assets.loc[payload.stable_assets["symbol"] == "USDC"].head(1)
    usdt_30d = float(usdt["delta_30d"].iloc[0]) if not usdt.empty else float("nan")
    usdc_30d = float(usdc["delta_30d"].iloc[0]) if not usdc.empty else float("nan")
    return {
        "seasonality": f"{latest['month_cat']}, {latest['weekday_cat']}",
        "etf_flow": (
            f"daily ${float(etf['Total']):+,.0f}M, "
            f"5D ${float(etf['etf_flow_5d_m']):+,.0f}M, {etf['etf_streak_bucket']}"
        ),
        "stablecoins": f"USDT 30D ${format_billions(usdt_30d)}, USDC 30D ${format_billions(usdc_30d)}",
        "technicals": (
            f"{latest['trend_bucket']}, RSI {float(latest['rsi_14']):.1f}, "
            f"Boll Z {float(latest['boll_z_20']):+.2f}"
        ),
    }


def grade_comment_record(
    record: dict[str, Any],
    frame: pd.DataFrame,
    current_date: dt.date,
) -> dict[str, Any]:
    output = dict(record)
    if output.get("status") == "graded":
        return output
    due_date = dt.date.fromisoformat(str(output["due_date"]))
    if due_date >= current_date:
        output["status"] = "pending"
        return output
    due_ts = pd.Timestamp(due_date)
    if due_ts not in frame.index:
        output["status"] = "pending"
        return output

    anchor_price = float(output["anchor_price"])
    actual_close = float(frame.loc[due_ts, "close"])
    actual_return = actual_close / anchor_price - 1.0
    days = int(output["horizon_days"])
    threshold = neutral_return_threshold(days)
    correctness = directional_correctness(str(output["direction"]), actual_return, threshold)
    expected_return = float(output.get("expected_return") or 0.0)
    signal_strength = int(output.get("signal_strength") or output.get("confidence") or 50)
    grade_score = calibrated_grade_score(
        correctness=correctness,
        confidence=signal_strength,
        expected_return=expected_return,
        actual_return=actual_return,
        threshold=threshold,
    )
    output.update(
        {
            "status": "graded",
            "actual_close": actual_close,
            "actual_return": actual_return,
            "actual_direction": direction_from_return(actual_return, threshold),
            "neutral_threshold": threshold,
            "correctness": correctness,
            "error_bps": (actual_return - expected_return) * 10_000,
            "absolute_error": abs(actual_return - expected_return),
            "signal_strength": signal_strength,
            "grade_score": grade_score,
            "grade": letter_grade(grade_score),
            "graded_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
    )
    return output


def directional_correctness(direction: str, actual_return: float, threshold: float) -> float:
    actual_direction = direction_from_return(actual_return, threshold)
    if direction == actual_direction:
        return 1.0
    if actual_direction == "Neutral" and direction in {"Bullish", "Bearish"}:
        return 0.5
    return 0.0


def direction_from_return(actual_return: float, threshold: float) -> str:
    if actual_return > threshold:
        return "Bullish"
    if actual_return < -threshold:
        return "Bearish"
    return "Neutral"


def neutral_return_threshold(horizon_days_value: int) -> float:
    return {1: 0.0015, 2: 0.0022, 3: 0.003, 7: 0.006}.get(horizon_days_value, 0.003)


def calibrated_grade_score(
    *,
    correctness: float,
    confidence: int,
    expected_return: float,
    actual_return: float,
    threshold: float,
) -> int:
    signal_probability = max(1, min(99, confidence)) / 100.0
    calibration = max(0.0, 1.0 - abs(signal_probability - correctness))
    error_scale = max(threshold * 6.0, abs(expected_return), abs(actual_return), 0.002)
    magnitude_score = max(0.0, 1.0 - min(1.0, abs(actual_return - expected_return) / error_scale))
    move_support = min(1.0, abs(actual_return) / max(abs(expected_return), threshold, 0.002))
    high_signal = max(0.0, (max(1, min(99, confidence)) - 55.0) / 44.0)
    overconfidence_penalty = high_signal * (1.0 - correctness) * 25.0
    if correctness >= 1.0 and abs(expected_return) > threshold and abs(actual_return) < abs(expected_return) * 0.35:
        overconfidence_penalty += high_signal * 8.0
    score = 100.0 * (
        correctness * 0.55
        + magnitude_score * 0.25
        + calibration * 0.15
        + move_support * 0.05
    ) - overconfidence_penalty
    return int(max(0, min(100, round(score))))


def letter_grade(score: int) -> str:
    if score >= 85:
        return "A"
    if score >= 70:
        return "B"
    if score >= 55:
        return "C"
    if score >= 40:
        return "D"
    return "F"


def scorecard_summary(ledger: pd.DataFrame) -> dict[str, Any]:
    if ledger.empty:
        return {
            "total_comments": 0,
            "pending_comments": 0,
            "graded_comments": 0,
            "hit_rate": float("nan"),
            "avg_grade_score": float("nan"),
            "confidence_weighted_hit_rate": float("nan"),
        }
    graded = ledger.loc[ledger["status"] == "graded"].copy()
    pending = ledger.loc[ledger["status"] != "graded"].copy()
    if graded.empty:
        hit_rate = float("nan")
        avg_grade = float("nan")
        weighted_hit_rate = float("nan")
    else:
        hit_rate = float((graded["correctness"] >= 1.0).mean())
        avg_grade = float(graded["grade_score"].mean())
        weights = graded["confidence"].astype(float).clip(lower=1)
        weighted_hit_rate = float((graded["correctness"].astype(float) * weights).sum() / weights.sum())
    return {
        "total_comments": int(len(ledger)),
        "pending_comments": int(len(pending)),
        "graded_comments": int(len(graded)),
        "hit_rate": hit_rate,
        "avg_grade_score": avg_grade,
        "confidence_weighted_hit_rate": weighted_hit_rate,
    }


def load_comment_ledger(path: Path = COMMENT_LEDGER_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def write_comment_ledger(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(clean_json_record(record), sort_keys=True) + "\n")
        tmp.replace(path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def clean_json_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: clean_json_value(value) for key, value in record.items()}


def clean_json_value(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if pd.isna(value):
        return None
    return value


def horizon_days(horizon: str) -> int:
    if not horizon.endswith("D"):
        raise ValueError(f"Unsupported horizon label: {horizon}")
    return int(horizon[:-1])
