"""Streamlit BTC model dashboard.

Run with:
    PYTHONPATH=src streamlit run src/polybot/dashboard/btc_model_streamlit.py
"""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from polybot.research.btc_commentary_scorecard import (
    ScorecardState,
    refresh_comment_ledger,
)
from polybot.research.btc_liquidity_model import (
    HORIZONS,
    ModelPayload,
    build_model_payload,
    format_billions,
    format_percent,
)


st.set_page_config(
    page_title="BTC Model Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)


OUTLOOKS = [
    ("1D", "1 Day"),
    ("2D", "2 Day"),
    ("3D", "3 Day"),
    ("7D", "1 Week"),
]
COMPONENT_LABELS = {
    "seasonality": "Seasonality",
    "etf_flow": "ETF Flows",
    "stablecoins": "Stablecoins",
    "technicals": "Technicals",
    "combined": "Combined",
}
COMPONENT_COLUMNS = ["seasonality", "etf_flow", "stablecoins", "technicals"]
PAGES = ["Main", "Scorecard", "Seasonality", "ETF Flows", "Stablecoins", "Technicals", "Validation"]


STYLE = """
<style>
  :root {
    --bg: #0d1117;
    --panel: #111827;
    --panel-2: #151d2b;
    --line: #263244;
    --text: #f8fafc;
    --muted: #94a3b8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
    --blue: #60a5fa;
  }
  .stApp {
    background: var(--bg);
    color: var(--text);
  }
  html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
  }
  [data-testid="stHeader"] {
    background: rgba(13, 17, 23, 0.92);
    border-bottom: 1px solid var(--line);
  }
  .block-container {
    padding-top: 1.1rem;
    padding-bottom: 2rem;
    max-width: 1500px;
  }
  h1, h2, h3 {
    letter-spacing: 0;
  }
  h1 {
    font-size: 1.35rem !important;
    margin-bottom: 0.25rem !important;
  }
  h2 {
    font-size: 0.98rem !important;
    margin-top: 0.4rem !important;
  }
  .muted {
    color: var(--muted);
    font-size: 0.82rem;
  }
  .outlook-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 12px 0 14px;
  }
  .outlook-card {
    border: 1px solid var(--line);
    background: linear-gradient(180deg, #111827 0%, #0f172a 100%);
    border-radius: 8px;
    padding: 13px 14px;
    min-height: 148px;
  }
  .outlook-label {
    color: var(--muted);
    font-size: 0.74rem;
    text-transform: uppercase;
    font-weight: 800;
  }
  .outlook-direction {
    font-size: 1.18rem;
    font-weight: 850;
    margin-top: 4px;
  }
  .outlook-meta {
    color: var(--muted);
    font-size: 0.80rem;
    line-height: 1.35;
    margin-top: 7px;
    overflow-wrap: anywhere;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 4px 9px;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text);
    background: #0f172a;
  }
  .decision-band {
    display: grid;
    grid-template-columns: minmax(220px, 0.72fr) minmax(340px, 1.28fr);
    gap: 10px;
    margin: 12px 0;
  }
  .decision-card {
    border: 1px solid var(--line);
    background: var(--panel);
    border-radius: 8px;
    padding: 13px 14px;
    min-height: 118px;
  }
  .decision-title {
    color: var(--muted);
    font-size: 0.73rem;
    font-weight: 800;
    text-transform: uppercase;
  }
  .decision-value {
    margin-top: 6px;
    font-size: 1.26rem;
    font-weight: 900;
  }
  .decision-copy {
    color: var(--muted);
    font-size: 0.81rem;
    line-height: 1.4;
    margin-top: 7px;
  }
  .compact-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-top: 9px;
  }
  .compact-stat {
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 8px 9px;
    background: #0f172a;
  }
  .compact-stat-label {
    color: var(--muted);
    font-size: 0.70rem;
    font-weight: 800;
    text-transform: uppercase;
  }
  .compact-stat-value {
    color: var(--text);
    font-size: 0.92rem;
    font-weight: 850;
    margin-top: 3px;
    overflow-wrap: anywhere;
  }
  .driver-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }
  .driver-card {
    border: 1px solid var(--line);
    background: var(--panel);
    border-radius: 8px;
    padding: 12px;
    min-height: 164px;
  }
  .driver-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    border-top: 1px solid #1e293b;
    padding-top: 8px;
    margin-top: 8px;
    font-size: 0.82rem;
  }
  .driver-name {
    color: var(--text);
    font-weight: 760;
  }
  .driver-score {
    font-weight: 850;
    white-space: nowrap;
  }
  .freshness-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin: 10px 0 12px;
  }
  .status-chip {
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 5px 9px;
    font-size: 0.76rem;
    font-weight: 750;
    background: #0f172a;
    color: var(--text);
  }
  .status-chip span {
    color: var(--muted);
    font-weight: 650;
  }
  .status-ok {
    border-color: rgba(34, 197, 94, 0.58);
  }
  .status-partial {
    border-color: rgba(245, 158, 11, 0.68);
  }
  .status-stale, .status-missing {
    border-color: rgba(239, 68, 68, 0.72);
  }
  .status-thin, .status-moderate, .status-no_history {
    border-color: rgba(245, 158, 11, 0.68);
  }
  .metric-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 12px 0 8px;
  }
  .metric-box {
    border: 1px solid var(--line);
    background: var(--panel);
    border-radius: 8px;
    padding: 11px 12px;
  }
  .metric-label {
    color: var(--muted);
    font-size: 0.73rem;
    text-transform: uppercase;
    font-weight: 700;
  }
  .metric-value {
    margin-top: 5px;
    font-size: 1.05rem;
    font-weight: 800;
    color: var(--text);
    overflow-wrap: anywhere;
  }
  .section-label {
    color: var(--muted);
    font-weight: 800;
    font-size: 0.76rem;
    text-transform: uppercase;
    margin: 0 0 8px 0;
  }
  .section-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin: 2px 0 8px 0;
  }
  .section-note {
    color: var(--muted);
    font-size: 0.75rem;
    text-align: right;
  }
  div[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--line);
    padding: 10px 12px;
    border-radius: 8px;
  }
  div[data-testid="stMetricLabel"] {
    color: var(--muted);
  }
  .stDataFrame {
    border: 1px solid var(--line);
    border-radius: 8px;
    overflow: hidden;
  }
  .dark-table-wrap {
    border: 1px solid var(--line);
    border-radius: 8px;
    overflow-x: auto;
    background: var(--panel);
    margin-bottom: 14px;
  }
  .dark-table {
    border-collapse: collapse;
    width: 100%;
    min-width: 520px;
    font-size: 0.78rem;
  }
  .dark-table th {
    background: #151d2b;
    color: var(--muted);
    font-weight: 800;
    text-align: left;
    padding: 9px 10px;
    border-bottom: 1px solid var(--line);
    text-transform: uppercase;
  }
  .dark-table td {
    background: #0f172a;
    color: var(--text);
    padding: 9px 10px;
    border-top: 1px solid #1e293b;
    vertical-align: top;
  }
  .dark-table tr:nth-child(even) td {
    background: #111827;
  }
  @media (max-width: 1050px) {
    .outlook-grid, .metric-row {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .driver-grid {
      grid-template-columns: 1fr;
    }
  }
  @media (max-width: 760px) {
    .decision-band {
      grid-template-columns: 1fr;
    }
    .compact-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
  @media (max-width: 650px) {
    .outlook-grid, .metric-row {
      grid-template-columns: 1fr;
    }
    .compact-grid {
      grid-template-columns: 1fr;
    }
  }
</style>
"""


@st.cache_data(ttl=900, show_spinner=False)
def load_payload() -> ModelPayload:
    return build_model_payload()


def color_for_direction(direction: str) -> str:
    if direction == "Bullish":
        return "#22c55e"
    if direction == "Bearish":
        return "#ef4444"
    return "#f59e0b"


def color_for_score(value: float) -> str:
    if value > 0.001:
        return "#22c55e"
    if value < -0.001:
        return "#ef4444"
    return "#f59e0b"


def friendly_status(status: object) -> str:
    labels = {
        "ok": "Calibrated",
        "no_baseline_edge": "No proven edge",
        "insufficient_sample": "Thin history",
        "weak_effective_n": "Thin overlap",
        "no_matching_bucket": "No matching history",
        "source_degraded": "Data warning",
        "pending": "Pending",
        "component_unavailable": "Component only",
        "unavailable": "Unavailable",
        "unknown": "Unknown",
    }
    key = str(status or "unknown")
    return labels.get(key, key.replace("_", " ").title())


def calibration_rank(status: object) -> int:
    key = str(status or "unknown")
    ranks = {
        "ok": 0,
        "source_degraded": 1,
        "no_baseline_edge": 2,
        "weak_effective_n": 3,
        "insufficient_sample": 4,
        "no_matching_bucket": 5,
        "pending": 6,
    }
    return ranks.get(key, 7)


def gate_tone(label: str) -> str:
    if label == "Actionable":
        return "#22c55e"
    if label == "Watch":
        return "#f59e0b"
    return "#ef4444"


def horizon_label(horizon: str) -> str:
    for code, label in OUTLOOKS:
        if code == horizon:
            return label
    return horizon


def metric_html(label: str, value: str, tone: str | None = None) -> str:
    color = tone or "#f8fafc"
    return (
        '<div class="metric-box">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{color}">{value}</div>'
        "</div>"
    )


def _html(value: object) -> str:
    return html.escape(str(value))


def _age_label(age_seconds: float | None) -> str:
    if age_seconds is None or pd.isna(age_seconds):
        return "not fetched"
    if age_seconds < 90:
        return f"{int(age_seconds)}s old"
    if age_seconds < 3600:
        return f"{age_seconds / 60:.0f}m old"
    return f"{age_seconds / 3600:.1f}h old"


def source_freshness_rows(payload: ModelPayload) -> pd.DataFrame:
    rows = payload.source_status.copy()
    if rows.empty:
        return rows
    now = pd.Timestamp.now(tz="UTC")
    display_rows: list[dict[str, object]] = []
    for row in rows.to_dict(orient="records"):
        fetched_at = row.get("fetched_at_utc")
        fetched_ts = pd.Timestamp(fetched_at) if fetched_at is not None and not pd.isna(fetched_at) else None
        if fetched_ts is not None and fetched_ts.tzinfo is None:
            fetched_ts = fetched_ts.tz_localize("UTC")
        age_seconds = (now - fetched_ts).total_seconds() if fetched_ts is not None else None
        max_age = float(row.get("max_age_seconds") or 0)
        status = str(row.get("status") or "missing")
        if age_seconds is not None and max_age and age_seconds > max_age and status not in {"missing", "stale"}:
            status = "stale"
        display_rows.append(
            {
                **row,
                "display_status": status,
                "display_age": _age_label(age_seconds),
            }
        )
    return pd.DataFrame(display_rows)


def render_source_freshness(payload: ModelPayload) -> None:
    rows = source_freshness_rows(payload)
    if rows.empty:
        st.warning("Source freshness metadata is unavailable.")
        return
    chips: list[str] = []
    for row in rows.to_dict(orient="records"):
        status = str(row["display_status"])
        source_date = row.get("source_date")
        date_label = "no source date" if source_date is None or pd.isna(source_date) else str(source_date)
        detail = str(row.get("detail") or "")
        chips.append(
            f'<div class="status-chip status-{_html(status)}" title="{_html(detail)}">'
            f'{_html(row["source"])}: {_html(status)} '
            f'<span>{_html(date_label)} | {_html(row["display_age"])}</span>'
            "</div>"
        )
    st.markdown('<div class="freshness-grid">' + "".join(chips) + "</div>", unsafe_allow_html=True)


def current_score(payload: ModelPayload, horizon: str) -> pd.Series:
    rows = payload.current_scores.loc[payload.current_scores["horizon"] == horizon]
    if rows.empty:
        return payload.current_scores.iloc[0]
    return rows.iloc[0]


def render_table(frame: pd.DataFrame) -> None:
    if frame.empty:
        st.markdown('<div class="muted">No rows available.</div>', unsafe_allow_html=True)
        return
    html = frame.to_html(index=False, escape=True, classes="dark-table", border=0)
    st.markdown(f'<div class="dark-table-wrap">{html}</div>', unsafe_allow_html=True)


def maybe_percent(value: object) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return format_percent(float(value))


def maybe_quality(value: object) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.0f}/100"


def maybe_number(value: object, digits: int = 0) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):,.{digits}f}"


def component_score(payload: ModelPayload, component: str, horizon: str) -> float:
    row = current_score(payload, horizon)
    return float(row[component])


def direction_from_score(score: float) -> str:
    if score is None or pd.isna(score):
        return "Neutral"
    if score > 0.001:
        return "Bullish"
    if score < -0.001:
        return "Bearish"
    return "Neutral"


def suggestion_for_row(row: pd.Series) -> str:
    direction = str(row["direction"])
    signal_strength = int(row.get("signal_strength") or row.get("confidence") or 50)
    component_scores = [float(row[col]) for col in COMPONENT_COLUMNS if pd.notna(row.get(col))]
    bullish = sum(score > 0.001 for score in component_scores)
    bearish = sum(score < -0.001 for score in component_scores)
    if direction == "Bullish":
        if signal_strength >= 64 and bullish >= 3:
            return "Long bias; use trigger confirmation and keep failure level tight."
        return "Mild long bias; require price confirmation before sizing."
    if direction == "Bearish":
        if signal_strength >= 64 and bearish >= 3:
            return "Risk-off bias; rallies need ETF/liquidity repair first."
        return "Mild risk-off; avoid chasing weakness without confirmation."
    return "No clear edge; wait for flow or technical confirmation."


def strongest_support_pressure(row: pd.Series) -> str:
    scores = {COMPONENT_LABELS[col]: float(row[col]) for col in COMPONENT_COLUMNS if pd.notna(row.get(col))}
    if not scores:
        return "No component evidence"
    strongest = max(scores, key=lambda key: scores[key])
    weakest = min(scores, key=lambda key: scores[key])
    return (
        f"{strongest} {format_percent(scores[strongest])} / "
        f"{weakest} {format_percent(scores[weakest])}"
    )


def component_inputs(payload: ModelPayload) -> dict[str, str]:
    latest = payload.frame.iloc[-1]
    etf = payload.etf_flows.iloc[-1]
    usdt = payload.stable_assets.loc[payload.stable_assets["symbol"] == "USDT"].head(1)
    usdc = payload.stable_assets.loc[payload.stable_assets["symbol"] == "USDC"].head(1)
    usdt_30d = float(usdt["delta_30d"].iloc[0]) if not usdt.empty else float("nan")
    usdc_30d = float(usdc["delta_30d"].iloc[0]) if not usdc.empty else float("nan")
    return {
        "seasonality": f"{latest['month_cat']}, {latest['weekday_cat']}",
        "etf_flow": f"Daily ${float(etf['Total']):+,.0f}M, 5D ${float(etf['etf_flow_5d_m']):+,.0f}M",
        "stablecoins": f"USDT 30D ${format_billions(usdt_30d)}, USDC 30D ${format_billions(usdc_30d)}",
        "technicals": f"{latest['trend_bucket']}, RSI {float(latest['rsi_14']):.1f}, Boll Z {float(latest['boll_z_20']):+.2f}",
    }


def gate_summary(payload: ModelPayload) -> tuple[str, str, pd.Series]:
    rows = payload.current_scores.copy()
    rows["_calibration_rank"] = rows["calibration_status"].map(calibration_rank)
    rows["_signal"] = rows["signal_strength"].astype(float)
    best = rows.sort_values(["_calibration_rank", "_signal"], ascending=[True, False]).iloc[0]
    statuses = {str(value) for value in rows["calibration_status"].dropna()}
    min_source = float(rows["source_quality"].dropna().min()) if "source_quality" in rows else 0.0
    max_signal = float(rows["signal_strength"].dropna().max()) if "signal_strength" in rows else 0.0
    has_ok = "ok" in statuses

    if min_source < 0.70:
        return (
            "Data Review",
            "One or more inputs are degraded, so the current outlook should not be promoted to a trade bias.",
            best,
        )
    if has_ok and str(best.get("direction")) != "Neutral" and max_signal >= 58:
        return (
            "Actionable",
            f"{horizon_label(str(best['horizon']))} has calibrated evidence and the strongest current signal.",
            best,
        )
    if has_ok or max_signal >= 55:
        return (
            "Watch",
            "The model has a directional lean, but confidence is not strong enough for a clean execution bias.",
            best,
        )
    if "no_baseline_edge" in statuses:
        return (
            "Research Only",
            "Current buckets do not show a proven edge over the baseline in validation.",
            best,
        )
    return (
        "Research Only",
        "Current evidence is too thin or too neutral to support a directional forecast.",
        best,
    )


def render_decision_gate(payload: ModelPayload, scorecard: ScorecardState) -> None:
    gate, copy, best = gate_summary(payload)
    tone = gate_tone(gate)
    summary = scorecard.summary
    graded = int(summary.get("graded_comments", 0) or 0)
    pending = int(summary.get("pending_comments", 0) or 0)
    hit_rate = summary.get("confidence_weighted_hit_rate")
    if hit_rate is None or pd.isna(hit_rate):
        hit_rate = summary.get("hit_rate")
    hit_label = maybe_percent(hit_rate) if hit_rate is not None and not pd.isna(hit_rate) else "n/a"
    best_status = friendly_status(best.get("calibration_status", "unknown"))
    best_confidence = str(best.get("calibrated_confidence", "n/a"))
    best_horizon = horizon_label(str(best["horizon"]))
    best_direction = str(best["direction"])

    st.markdown(
        '<div class="decision-band">'
        '<div class="decision-card">'
        '<div class="decision-title">Model Gate</div>'
        f'<div class="decision-value" style="color:{tone}">{_html(gate)}</div>'
        f'<div class="decision-copy">{_html(copy)}</div>'
        "</div>"
        '<div class="decision-card">'
        '<div class="decision-title">Highest Priority Read</div>'
        f'<div class="decision-value">{_html(best_horizon)}: '
        f'<span style="color:{color_for_direction(best_direction)}">{_html(best_direction)}</span></div>'
        '<div class="compact-grid">'
        f'<div class="compact-stat"><div class="compact-stat-label">Signal</div>'
        f'<div class="compact-stat-value">{int(best["signal_strength"])}/100</div></div>'
        f'<div class="compact-stat"><div class="compact-stat-label">Confidence</div>'
        f'<div class="compact-stat-value">{_html(best_confidence)}</div></div>'
        f'<div class="compact-stat"><div class="compact-stat-label">Status</div>'
        f'<div class="compact-stat-value">{_html(best_status)}</div></div>'
        f'<div class="compact-stat"><div class="compact-stat-label">Expected</div>'
        f'<div class="compact-stat-value">{format_percent(float(best["expected_return"]))}</div></div>'
        f'<div class="compact-stat"><div class="compact-stat-label">Scored</div>'
        f'<div class="compact-stat-value">{graded:,} graded</div></div>'
        f'<div class="compact-stat"><div class="compact-stat-label">Scorecard</div>'
        f'<div class="compact-stat-value">{_html(hit_label)} hit, {pending:,} pending</div></div>'
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def driver_table(payload: ModelPayload, horizon: str) -> pd.DataFrame:
    row = current_score(payload, horizon)
    inputs = component_inputs(payload)
    rows: list[dict[str, object]] = []
    for component in COMPONENT_COLUMNS:
        score = float(row[component])
        rows.append(
            {
                "component": COMPONENT_LABELS[component],
                "input": inputs[component],
                "score": score,
                "display_score": format_percent(score),
                "direction": direction_from_score(score),
            }
        )
    return pd.DataFrame(rows).sort_values("score", ascending=False)


def render_top_drivers(payload: ModelPayload) -> None:
    rows = driver_table(payload, "1D")
    supports = rows.loc[rows["score"] > 0.001].sort_values("score", ascending=False).head(3)
    pressures = rows.loc[rows["score"] < -0.001].sort_values("score", ascending=True).head(3)

    def card(title: str, frame: pd.DataFrame, empty: str) -> str:
        body = [f'<div class="decision-title">{_html(title)}</div>']
        if frame.empty:
            body.append(f'<div class="decision-copy">{_html(empty)}</div>')
        else:
            for row in frame.to_dict(orient="records"):
                score = float(row["score"])
                body.append(
                    '<div class="driver-row">'
                    '<div>'
                    f'<div class="driver-name">{_html(row["component"])}</div>'
                    f'<div class="muted">{_html(row["input"])}</div>'
                    "</div>"
                    f'<div class="driver-score" style="color:{color_for_score(score)}">{_html(row["display_score"])}</div>'
                    "</div>"
                )
        return '<div class="driver-card">' + "".join(body) + "</div>"

    st.markdown(
        '<div class="driver-grid">'
        + card("Support", supports, "No positive component is strong enough to rank.")
        + card("Pressure", pressures, "No negative component is strong enough to rank.")
        + "</div>",
        unsafe_allow_html=True,
    )


def make_price_chart(payload: ModelPayload) -> go.Figure:
    frame = payload.frame.tail(240).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=frame.index,
            open=frame["open"],
            high=frame["high"],
            low=frame["low"],
            close=frame["close"],
            name="BTC",
            increasing_line_color="#22c55e",
            decreasing_line_color="#ef4444",
            showlegend=False,
        )
    )
    for col, color, name in (
        ("sma_20", "#60a5fa", "SMA20"),
        ("sma_50", "#f59e0b", "SMA50"),
        ("sma_200", "#94a3b8", "SMA200"),
    ):
        fig.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[col],
                mode="lines",
                name=name,
                line={"color": color, "width": 1.4},
            )
        )
    recent = frame.tail(8)
    trigger = float(recent["high"].iloc[:-1].max()) if len(recent) > 2 else float(frame["close"].iloc[-1] * 1.01)
    failure = float(recent["low"].min())
    fig.add_hline(y=trigger, line_dash="dash", line_color="#a78bfa", annotation_text="trigger")
    fig.add_hline(y=failure, line_dash="dot", line_color="#f87171", annotation_text="failure")
    fig.update_layout(
        height=500,
        margin={"l": 12, "r": 12, "t": 18, "b": 10},
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font={"color": "#f8fafc"},
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "y": 1.02, "x": 0},
        yaxis={"gridcolor": "#1f2937", "title": "BTC USD"},
        xaxis={"gridcolor": "#1f2937"},
    )
    return fig


def make_liquidity_chart(payload: ModelPayload) -> go.Figure:
    frame = payload.frame.tail(180).copy()
    etf = payload.etf_flows.tail(180).copy()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    colors = ["#22c55e" if value >= 0 else "#ef4444" for value in etf["Total"].fillna(0)]
    fig.add_trace(
        go.Bar(x=etf.index, y=etf["Total"], name="ETF daily flow ($M)", marker_color=colors),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=etf.index,
            y=etf["etf_flow_5d_m"],
            name="ETF 5D flow ($M)",
            mode="lines",
            line={"color": "#f8fafc", "width": 1.5},
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["stable_total_supply_delta_30d"] / 1_000_000_000,
            name="Stablecoin 30D supply delta ($B)",
            mode="lines",
            line={"color": "#60a5fa", "width": 2},
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["usdt_supply_delta_30d"] / 1_000_000_000,
            name="USDT 30D delta ($B)",
            mode="lines",
            line={"color": "#22c55e", "width": 1.3},
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["usdc_supply_delta_30d"] / 1_000_000_000,
            name="USDC 30D delta ($B)",
            mode="lines",
            line={"color": "#93c5fd", "width": 1.3},
        ),
        secondary_y=True,
    )
    fig.add_hline(y=0, line_color="#475569", line_width=1, secondary_y=False)
    fig.update_layout(
        height=340,
        margin={"l": 12, "r": 12, "t": 18, "b": 10},
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font={"color": "#f8fafc"},
        legend={"orientation": "h", "y": 1.16, "x": 0},
    )
    fig.update_xaxes(gridcolor="#1f2937")
    fig.update_yaxes(title_text="ETF flow $M", gridcolor="#1f2937", secondary_y=False)
    fig.update_yaxes(title_text="Stablecoin delta $B", gridcolor="#1f2937", secondary_y=True)
    return fig


def make_component_chart(payload: ModelPayload, component: str) -> go.Figure:
    rows = payload.component_rows.loc[payload.component_rows["component"] == component].copy()
    rows["label"] = rows["horizon"].map(horizon_label)
    colors = [color_for_score(float(value)) for value in rows["score"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=rows["label"],
            y=rows["score"] * 100,
            marker_color=colors,
            name=COMPONENT_LABELS.get(component, component),
        )
    )
    fig.add_hline(y=0, line_color="#475569", line_width=1)
    fig.update_layout(
        height=260,
        margin={"l": 12, "r": 12, "t": 18, "b": 10},
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font={"color": "#f8fafc"},
        yaxis={"gridcolor": "#1f2937", "title": "Expected return contribution (%)"},
        xaxis={"gridcolor": "#1f2937"},
        showlegend=False,
    )
    return fig


def render_top_metrics(payload: ModelPayload) -> None:
    latest = payload.frame.iloc[-1]
    etf = payload.etf_flows.iloc[-1]
    usdt = payload.stable_assets.loc[payload.stable_assets["symbol"] == "USDT"].head(1)
    usdc = payload.stable_assets.loc[payload.stable_assets["symbol"] == "USDC"].head(1)
    usdt_30d = float(usdt["delta_30d"].iloc[0]) if not usdt.empty else float("nan")
    usdc_30d = float(usdc["delta_30d"].iloc[0]) if not usdc.empty else float("nan")
    cells = [
        metric_html("BTC Last", f"${float(latest['close']):,.0f}"),
        metric_html(
            "ETF 5D Flow",
            f"${float(etf['etf_flow_5d_m']):+,.0f}M",
            "#ef4444" if etf["etf_flow_5d_m"] < 0 else "#22c55e",
        ),
        metric_html("USDT 30D", f"${format_billions(usdt_30d)}", "#22c55e" if usdt_30d >= 0 else "#ef4444"),
        metric_html("USDC 30D", f"${format_billions(usdc_30d)}", "#22c55e" if usdc_30d >= 0 else "#ef4444"),
    ]
    st.markdown('<div class="metric-row">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def render_outlook_cards(payload: ModelPayload) -> None:
    cards: list[str] = []
    for horizon, label in OUTLOOKS:
        row = current_score(payload, horizon)
        direction = str(row["direction"])
        color = color_for_direction(direction)
        status = friendly_status(row.get("calibration_status", "unknown"))
        confidence = str(row.get("calibrated_confidence", "n/a"))
        cards.append(
            '<div class="outlook-card">'
            f'<div class="outlook-label">{label} Outlook</div>'
            f'<div class="outlook-direction" style="color:{color}">{direction}</div>'
            '<div class="outlook-meta">'
            f'<span class="pill">Signal strength {int(row["signal_strength"])}/100</span><br>'
            f'Confidence {_html(confidence)} | {_html(status)}<br>'
            f'Expected {format_percent(float(row["expected_return"]))}<br>'
            f'Evidence {maybe_quality(row.get("evidence_quality"))} | Source {maybe_quality(row.get("source_quality"))}<br>'
            f'{suggestion_for_row(row)}'
            "</div>"
            "</div>"
        )
    st.markdown('<div class="outlook-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def render_outlook_table(payload: ModelPayload) -> None:
    rows: list[dict[str, object]] = []
    for horizon, label in OUTLOOKS:
        row = current_score(payload, horizon)
        rows.append(
            {
                "Outlook": label,
                "Call": row["direction"],
                "Signal": f'{int(row["signal_strength"])}/100',
                "Confidence": row["calibrated_confidence"],
                "Validation": friendly_status(row.get("calibration_status", "unknown")),
                "Expected": format_percent(float(row["expected_return"])),
                "Edge vs Baseline": maybe_percent(row.get("edge_vs_best_baseline")),
                "Evidence": maybe_quality(row.get("evidence_quality")),
                "Source": maybe_quality(row.get("source_quality")),
                "Action": suggestion_for_row(row),
            }
        )
    render_table(pd.DataFrame(rows))


def scorecard_metric_row(scorecard: ScorecardState) -> None:
    summary = scorecard.summary
    hit_rate = summary.get("hit_rate")
    weighted = summary.get("confidence_weighted_hit_rate")
    avg_grade = summary.get("avg_grade_score")
    cells = [
        metric_html("Pending Comments", f"{summary.get('pending_comments', 0):,}"),
        metric_html("Graded Comments", f"{summary.get('graded_comments', 0):,}"),
        metric_html("Hit Rate", maybe_percent(hit_rate) if hit_rate is not None else "n/a"),
        metric_html(
            "Avg Grade",
            "n/a" if avg_grade is None or pd.isna(avg_grade) else f"{float(avg_grade):.0f}/100",
            "#22c55e" if avg_grade is not None and not pd.isna(avg_grade) and avg_grade >= 70 else None,
        ),
    ]
    if weighted is not None and not pd.isna(weighted):
        cells[2] = metric_html("Weighted Hit Rate", maybe_percent(weighted))
    st.markdown('<div class="metric-row">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def format_comment_table(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    if frame.empty:
        return frame
    output = frame.copy()
    if columns is not None:
        output = output[[col for col in columns if col in output.columns]].copy()
    for col in ("expected_return", "actual_return", "neutral_threshold"):
        if col in output:
            output[col] = output[col].map(maybe_percent)
    if "error_bps" in output:
        output["error_bps"] = output["error_bps"].map(
            lambda value: "n/a" if value is None or pd.isna(value) else f"{float(value):+.0f}"
        )
    if "confidence" in output:
        output["confidence"] = output["confidence"].map(
            lambda value: "n/a" if value is None or pd.isna(value) else f"{int(value)}/100"
        )
    if "signal_strength" in output:
        output["signal_strength"] = output["signal_strength"].map(
            lambda value: "n/a" if value is None or pd.isna(value) else f"{int(value)}/100"
        )
    if "correctness" in output:
        output["correctness"] = output["correctness"].map(
            lambda value: "n/a" if value is None or pd.isna(value) else f"{float(value):.2f}"
        )
    if "grade_score" in output:
        output["grade_score"] = output["grade_score"].map(
            lambda value: "n/a" if value is None or pd.isna(value) else f"{int(value)}/100"
        )
    return output


def component_state_rows(payload: ModelPayload) -> pd.DataFrame:
    inputs = component_inputs(payload)
    rows: list[dict[str, object]] = []
    for component in COMPONENT_COLUMNS:
        one_day = component_score(payload, component, "1D")
        one_week = component_score(payload, component, "7D")
        component_rows = payload.component_rows.loc[
            (payload.component_rows["component"] == component) & (payload.component_rows["horizon"] == "1D")
        ]
        if component_rows.empty:
            evidence = "n/a"
        else:
            evidence_row = component_rows.iloc[0]
            evidence = (
                f'{str(evidence_row.get("evidence_status", "unknown")).replace("_", " ").title()} '
                f'({maybe_quality(evidence_row.get("evidence_quality"))})'
            )
        rows.append(
            {
                "Component": COMPONENT_LABELS[component],
                "Current Read": inputs[component],
                "1D Contribution": f"{direction_from_score(one_day)} {format_percent(one_day)}",
                "1W Contribution": f"{direction_from_score(one_week)} {format_percent(one_week)}",
                "Evidence": evidence,
            }
        )
    return pd.DataFrame(rows)


def component_evidence_summary(payload: ModelPayload, component: str | None = None) -> pd.DataFrame:
    rows = payload.component_rows.copy()
    if rows.empty:
        return rows
    if component is not None:
        rows = rows.loc[rows["component"] == component].copy()
    rows["outlook"] = rows["horizon"].map(horizon_label)
    rows["component"] = rows["component"].map(lambda value: COMPONENT_LABELS.get(str(value), str(value)))
    rows["score"] = rows["score"].map(lambda value: format_percent(float(value)) if pd.notna(value) else "n/a")
    rows["signal_strength"] = rows["signal_strength"].map(lambda value: f"{int(value)}/100")
    rows["evidence_quality"] = rows["evidence_quality"].map(maybe_quality)
    rows["source_quality"] = rows["source_quality"].map(maybe_quality)
    rows["effective_sample_size"] = rows["effective_sample_size"].map(lambda value: maybe_number(value, 1))
    return rows[
        [
            "outlook",
            "component",
            "direction",
            "score",
            "signal_strength",
            "evidence_status",
            "evidence_quality",
            "source_quality",
            "effective_sample_size",
            "min_sample_size",
            "available_features",
            "thin_features",
        ]
    ]


def evidence_detail_table(payload: ModelPayload, component: str | None = None) -> pd.DataFrame:
    rows = payload.evidence_rows.copy()
    if rows.empty:
        return rows
    if component is not None:
        rows = rows.loc[rows["component"] == component].copy()
    rows["outlook"] = rows["horizon"].map(horizon_label)
    rows["component"] = rows["component"].map(lambda value: COMPONENT_LABELS.get(str(value), str(value)))
    for col in ("raw_score", "shrunk_score", "prior_score", "component_score"):
        if col in rows:
            rows[col] = rows[col].map(lambda value: format_percent(float(value)) if pd.notna(value) else "n/a")
    for col in ("reliability", "component_evidence_quality", "component_reliability", "component_available_weight"):
        if col in rows:
            rows[col] = rows[col].map(maybe_quality)
    rows["sample_size"] = rows["sample_size"].map(lambda value: maybe_number(value, 0))
    return rows[
        [
            "outlook",
            "component",
            "feature",
            "bucket",
            "status",
            "sample_size",
            "min_count",
            "reliability",
            "raw_score",
            "shrunk_score",
            "prior_score",
            "component_evidence_quality",
        ]
    ]


def render_main(payload: ModelPayload, scorecard: ScorecardState) -> None:
    render_source_freshness(payload)
    render_top_metrics(payload)
    render_decision_gate(payload, scorecard)
    st.markdown(
        '<div class="section-row"><div class="section-label">Outlook</div>'
        '<div class="section-note">1D, 2D, 3D, and 1W model read</div></div>',
        unsafe_allow_html=True,
    )
    render_outlook_cards(payload)
    left_summary, right_summary = st.columns([1.35, 1.0], gap="large")
    with left_summary:
        st.markdown('<div class="section-label">Outlook Table</div>', unsafe_allow_html=True)
        render_outlook_table(payload)
    with right_summary:
        st.markdown('<div class="section-label">Top 1D Drivers</div>', unsafe_allow_html=True)
        render_top_drivers(payload)
    st.markdown('<div class="section-label">Component Snapshot</div>', unsafe_allow_html=True)
    render_table(component_state_rows(payload))
    left, right = st.columns([1.6, 1.0], gap="large")
    with left:
        st.markdown('<div class="section-label">BTC Chart Confirmation</div>', unsafe_allow_html=True)
        st.plotly_chart(make_price_chart(payload), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown('<div class="section-label">Liquidity Overlay</div>', unsafe_allow_html=True)
        st.plotly_chart(make_liquidity_chart(payload), width="stretch", config={"displayModeBar": False})


def component_score_table(payload: ModelPayload, component: str) -> pd.DataFrame:
    rows = payload.component_rows.loc[payload.component_rows["component"] == component].copy()
    rows["outlook"] = rows["horizon"].map(horizon_label)
    rows["score"] = rows["score"].map(lambda value: format_percent(float(value)))
    if "signal_strength" in rows:
        rows["signal_strength"] = rows["signal_strength"].map(lambda value: f"{int(value)}/100")
    if "validation_hit_rate" in rows:
        rows["validation_hit_rate"] = rows["validation_hit_rate"].map(maybe_percent)
    if "evidence_quality" in rows:
        rows["evidence_quality"] = rows["evidence_quality"].map(maybe_quality)
    if "source_quality" in rows:
        rows["source_quality"] = rows["source_quality"].map(maybe_quality)
    if "effective_sample_size" in rows:
        rows["effective_sample_size"] = rows["effective_sample_size"].map(lambda value: maybe_number(value, 1))
    if "calibrated_confidence" not in rows:
        rows["calibrated_confidence"] = "unavailable"
    if "calibration_status" not in rows:
        rows["calibration_status"] = "component_unavailable"
    return rows[
        [
            "outlook",
            "direction",
            "signal_strength",
            "calibrated_confidence",
            "calibration_status",
            "score",
            "validation_hit_rate",
            "evidence_status",
            "evidence_quality",
            "source_quality",
            "effective_sample_size",
            "min_sample_size",
        ]
    ]


def validation_table(payload: ModelPayload, models: set[str] | None = None) -> pd.DataFrame:
    metrics = payload.metrics.copy()
    if models is not None:
        metrics = metrics.loc[metrics["model"].isin(models)].copy()
    metrics["horizon"] = metrics["horizon"].map(horizon_label)
    metrics["hit_rate"] = metrics["hit_rate"].map(lambda value: format_percent(float(value)) if pd.notna(value) else "n/a")
    for col in (
        "avg_strategy_return",
        "median_strategy_return",
        "avg_actual_return",
        "median_actual_return",
        "edge_vs_best_baseline",
    ):
        if col in metrics:
            metrics[col] = metrics[col].map(lambda value: format_percent(float(value)) if pd.notna(value) else "n/a")
    if "beats_best_baseline" in metrics:
        metrics["beats_best_baseline"] = metrics["beats_best_baseline"].map(lambda value: "yes" if bool(value) else "no")
    if "is_baseline" in metrics:
        metrics["is_baseline"] = metrics["is_baseline"].map(lambda value: "yes" if bool(value) else "no")
    return metrics


def calibration_table(payload: ModelPayload) -> pd.DataFrame:
    rows = payload.calibration_table.copy()
    if rows.empty:
        return rows
    if "signal_brier_proxy" in rows:
        rows = rows.rename(columns={"signal_brier_proxy": "signal_strength_brier_proxy"})
    if "brier_directional" in rows:
        rows = rows.drop(columns=["brier_directional"])
    rows["horizon"] = rows["horizon"].map(horizon_label)
    for col in (
        "hit_rate",
        "baseline_hit_rate",
        "edge_hit_rate",
        "avg_strategy_return",
        "median_strategy_return",
        "avg_actual_return",
        "mean_absolute_error",
        "rmse",
        "signal_strength_brier_proxy",
    ):
        if col in rows:
            rows[col] = rows[col].map(lambda value: format_percent(float(value)) if pd.notna(value) else "n/a")
    return rows


def forecast_ledger_summary(payload: ModelPayload) -> pd.DataFrame:
    ledger = payload.forecast_ledger.copy()
    if ledger.empty:
        return ledger
    grouped = ledger.groupby(["horizon", "model"], dropna=False)
    rows: list[dict[str, object]] = []
    for (horizon, model_name), group in grouped:
        rows.append(
            {
                "horizon": horizon_label(str(horizon)),
                "model": model_name,
                "n": len(group),
                "effective_n": int(len(group) // int(str(horizon).rstrip("D"))),
                "hit_rate": maybe_percent(float(group["is_correct"].astype(float).mean())),
                "baseline_hit_rate": maybe_percent(float(group["baseline_is_correct"].astype(float).mean())),
                "avg_strategy_return": maybe_percent(float(group["strategy_return"].mean())),
                "avg_actual_return": maybe_percent(float(group["actual_return"].mean())),
                "mean_absolute_error": maybe_percent(float(group["absolute_error"].mean())),
            }
        )
    return pd.DataFrame(rows)


def render_seasonality(payload: ModelPayload) -> None:
    latest = payload.frame.iloc[-1]
    st.plotly_chart(make_component_chart(payload, "seasonality"), width="stretch", config={"displayModeBar": False})
    left, right = st.columns([1.0, 1.2], gap="large")
    with left:
        st.markdown('<div class="section-label">Current Seasonality Inputs</div>', unsafe_allow_html=True)
        rows = pd.DataFrame(
            [
                {"input": "Month", "value": str(latest["month_cat"])},
                {"input": "Weekday", "value": str(latest["weekday_cat"])},
            ]
        )
        render_table(rows)
        st.markdown('<div class="section-label">Seasonality Score</div>', unsafe_allow_html=True)
        render_table(component_score_table(payload, "seasonality"))
    with right:
        st.markdown('<div class="section-label">Seasonality Validation</div>', unsafe_allow_html=True)
        render_table(validation_table(payload, {"seasonality"}))
    st.markdown('<div class="section-label">Current Seasonality Evidence</div>', unsafe_allow_html=True)
    render_table(evidence_detail_table(payload, "seasonality"))


def render_etf_flows(payload: ModelPayload) -> None:
    st.plotly_chart(make_liquidity_chart(payload), width="stretch", config={"displayModeBar": False})
    left, right = st.columns([1.25, 1.0], gap="large")
    with left:
        st.markdown('<div class="section-label">ETF Flow Snapshot</div>', unsafe_allow_html=True)
        etf = payload.etf_flows.tail(15).copy().reset_index()
        etf["date"] = etf["date"].dt.date.astype(str)
        show = etf[["date", "IBIT", "FBTC", "GBTC", "Total", "etf_flow_5d_m", "etf_streak_bucket"]]
        render_table(show)
    with right:
        st.markdown('<div class="section-label">ETF Flow Score</div>', unsafe_allow_html=True)
        render_table(component_score_table(payload, "etf_flow"))
        st.markdown('<div class="section-label">ETF Flow Validation</div>', unsafe_allow_html=True)
        render_table(validation_table(payload, {"etf_flow"}))
    st.markdown('<div class="section-label">Current ETF Evidence</div>', unsafe_allow_html=True)
    render_table(evidence_detail_table(payload, "etf_flow"))


def render_stablecoins(payload: ModelPayload) -> None:
    st.plotly_chart(make_liquidity_chart(payload), width="stretch", config={"displayModeBar": False})
    left, right = st.columns([1.15, 1.0], gap="large")
    with left:
        st.markdown('<div class="section-label">USDT and USDC Mint/Burn Snapshot</div>', unsafe_allow_html=True)
        assets = payload.stable_assets.loc[payload.stable_assets["symbol"].isin(["USDT", "USDC"])].copy()
        assets["current_supply"] = assets["current_supply"].map(lambda value: f"${value / 1_000_000_000:,.2f}B")
        for col in ("delta_1d", "delta_7d", "delta_30d"):
            assets[col] = assets[col].map(lambda value: f"${value / 1_000_000_000:+.2f}B")
        render_table(assets[["symbol", "current_supply", "delta_1d", "delta_7d", "delta_30d"]])
        latest = payload.frame.iloc[-1]
        buckets = pd.DataFrame(
            [
                {"bucket": "Total stablecoin 7D", "value": latest["stable_total_7d_bucket"]},
                {"bucket": "Total stablecoin 30D", "value": latest["stable_total_30d_bucket"]},
                {"bucket": "USDT 30D", "value": latest["usdt_30d_bucket"]},
                {"bucket": "USDC 30D", "value": latest["usdc_30d_bucket"]},
            ]
        )
        st.markdown('<div class="section-label">Liquidity Buckets</div>', unsafe_allow_html=True)
        render_table(buckets)
    with right:
        st.markdown('<div class="section-label">Stablecoin Score</div>', unsafe_allow_html=True)
        render_table(component_score_table(payload, "stablecoins"))
        st.markdown('<div class="section-label">Stablecoin Validation</div>', unsafe_allow_html=True)
        render_table(validation_table(payload, {"stablecoins"}))
    st.markdown('<div class="section-label">Current Stablecoin Evidence</div>', unsafe_allow_html=True)
    render_table(evidence_detail_table(payload, "stablecoins"))


def render_technicals(payload: ModelPayload) -> None:
    latest = payload.frame.iloc[-1]
    left, right = st.columns([1.55, 1.0], gap="large")
    with left:
        st.markdown('<div class="section-label">BTC Trend, Extension, and Failure Levels</div>', unsafe_allow_html=True)
        st.plotly_chart(make_price_chart(payload), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown('<div class="section-label">Lean Technical State</div>', unsafe_allow_html=True)
        recent = payload.frame.tail(8)
        trigger = float(recent["high"].iloc[:-1].max()) if len(recent) > 2 else float(latest["close"] * 1.01)
        failure = float(recent["low"].min())
        tech = pd.DataFrame(
            [
                {"metric": "Trend", "value": latest["trend_bucket"]},
                {"metric": "Close vs SMA20", "value": format_percent(float(latest["close"] / latest["sma_20"] - 1))},
                {"metric": "Close vs SMA50", "value": format_percent(float(latest["close"] / latest["sma_50"] - 1))},
                {"metric": "Close vs SMA200", "value": format_percent(float(latest["close"] / latest["sma_200"] - 1))},
                {"metric": "RSI14", "value": f"{float(latest['rsi_14']):.1f}"},
                {"metric": "Bollinger Z", "value": f"{float(latest['boll_z_20']):+.2f}"},
                {"metric": "7D Momentum", "value": format_percent(float(latest["ret_7d"]))},
                {"metric": "ATR14 Percent", "value": format_percent(float(latest["atr_14_pct"]))},
                {"metric": "Trigger", "value": f"${trigger:,.0f}"},
                {"metric": "Failure", "value": f"${failure:,.0f}"},
            ]
        )
        render_table(tech)
        st.markdown('<div class="section-label">Technical Score</div>', unsafe_allow_html=True)
        render_table(component_score_table(payload, "technicals"))
    st.markdown('<div class="section-label">Technical Validation</div>', unsafe_allow_html=True)
    render_table(validation_table(payload, {"technicals"}))
    st.markdown('<div class="section-label">Current Technical Evidence</div>', unsafe_allow_html=True)
    render_table(evidence_detail_table(payload, "technicals"))


def render_scorecard(scorecard: ScorecardState) -> None:
    scorecard_metric_row(scorecard)
    st.markdown('<div class="section-label">Current Scored Comments</div>', unsafe_allow_html=True)
    current_columns = [
        "comment_type",
        "component_label",
        "horizon",
        "direction",
        "signal_strength",
        "calibrated_confidence",
        "expected_return",
        "due_date",
        "statement",
    ]
    render_table(format_comment_table(scorecard.current_comments, current_columns))

    ledger = scorecard.ledger.copy()
    if ledger.empty:
        st.markdown('<div class="muted">No scorecard ledger rows yet.</div>', unsafe_allow_html=True)
        return

    graded = ledger.loc[ledger["status"] == "graded"].copy()
    pending = ledger.loc[ledger["status"] != "graded"].copy()
    pending = pending.sort_values(["due_date", "anchor_date", "component", "horizon"]).tail(80)
    graded = graded.sort_values(["anchor_date", "due_date", "component", "horizon"], ascending=False).head(80)

    st.markdown('<div class="section-label">Pending Comments</div>', unsafe_allow_html=True)
    pending_columns = [
        "anchor_date",
        "due_date",
        "comment_type",
        "component_label",
        "horizon",
        "direction",
        "signal_strength",
        "calibrated_confidence",
        "expected_return",
        "statement",
    ]
    render_table(format_comment_table(pending, pending_columns))

    st.markdown('<div class="section-label">Graded Comments</div>', unsafe_allow_html=True)
    graded_columns = [
        "anchor_date",
        "due_date",
        "comment_type",
        "component_label",
        "horizon",
        "direction",
        "actual_direction",
        "signal_strength",
        "calibrated_confidence",
        "expected_return",
        "actual_return",
        "correctness",
        "error_bps",
        "grade_score",
        "grade",
        "statement",
    ]
    render_table(format_comment_table(graded, graded_columns))


def render_validation(payload: ModelPayload) -> None:
    st.markdown('<div class="section-label">Out-of-Sample Validation and Baselines</div>', unsafe_allow_html=True)
    render_table(validation_table(payload))
    st.markdown('<div class="section-label">Calibration Table</div>', unsafe_allow_html=True)
    render_table(calibration_table(payload))
    st.markdown('<div class="section-label">Forecast Ledger Summary</div>', unsafe_allow_html=True)
    render_table(forecast_ledger_summary(payload))
    st.markdown('<div class="section-label">Current Evidence Buckets</div>', unsafe_allow_html=True)
    render_table(evidence_detail_table(payload))
    st.markdown('<div class="section-label">Model Inputs</div>', unsafe_allow_html=True)
    render_table(
        pd.DataFrame(
            [
                {"component": "Seasonality", "features": "month and weekday only"},
                {"component": "ETF flows", "features": "daily total, 5D flow, flow streak, flow reversal"},
                {"component": "Stablecoins", "features": "total 7D/30D supply, USDT 30D, USDC 30D mint/burn buckets"},
                {"component": "Technicals", "features": "trend, RSI14, Bollinger Z, 7D momentum, ATR14 percent"},
            ]
        )
    )


def main() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("BTC Model Dashboard")
    try:
        with st.spinner("Building BTC model payload..."):
            payload = load_payload()
    except Exception as exc:
        st.error(f"Could not build BTC model dashboard: {exc}")
        raise
    missing = {f"{horizon}D" for horizon in HORIZONS} - set(payload.current_scores["horizon"])
    if missing:
        st.warning(f"Missing model horizons: {', '.join(sorted(missing))}")
    scorecard = refresh_comment_ledger(payload)
    st.markdown(
        f'<div class="muted">Generated {payload.generated_at_utc.isoformat(timespec="seconds")} | '
        f'BTC date {payload.current_date} | Latest ETF flow {payload.latest_etf_date}</div>',
        unsafe_allow_html=True,
    )
    page = st.segmented_control("Page", PAGES, default="Main")
    if page == "Main":
        render_main(payload, scorecard)
    elif page == "Scorecard":
        render_scorecard(scorecard)
    elif page == "Seasonality":
        render_seasonality(payload)
    elif page == "ETF Flows":
        render_etf_flows(payload)
    elif page == "Stablecoins":
        render_stablecoins(payload)
    elif page == "Technicals":
        render_technicals(payload)
    else:
        render_validation(payload)


if __name__ == "__main__":
    main()
