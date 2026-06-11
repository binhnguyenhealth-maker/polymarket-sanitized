"""BTC liquidity model data and scoring helpers.

The model is intentionally research-facing. It does not place trades and it
keeps component scores visible so weak predictors cannot hide inside one
opaque number.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import statistics
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


FARSIDE_JINA_URL = "https://r.jina.ai/http://https://farside.co.uk/bitcoin-etf-flow-all-data/"
CRYPTOCOMPARE_HISTODAY_URL = (
    "https://min-api.cryptocompare.com/data/v2/histoday?"
    "fsym=BTC&tsym=USD&allData=true"
)
BINANCE_DAILY_URL = "https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1d&limit=1"
STABLECOIN_TOTAL_URL = "https://stablecoins.llama.fi/stablecoincharts/all"
STABLECOIN_ASSETS_URL = "https://stablecoins.llama.fi/stablecoins?includePrices=true"
STABLECOIN_DETAIL_URL = "https://stablecoins.llama.fi/stablecoin/{asset_id}"

ETF_HEADERS = [
    "Date",
    "IBIT",
    "FBTC",
    "BITB",
    "ARKB",
    "BTCO",
    "EZBC",
    "BRRR",
    "HODL",
    "BTCW",
    "MSBT",
    "GBTC",
    "BTC",
    "Total",
]
HORIZONS = (1, 2, 3, 7)
ROOT_TRAIN_END = dt.date(2023, 12, 31)
DEFAULT_SOURCE_TTL_SECONDS = 900
CALIBRATION_START_DATE = pd.Timestamp("2024-07-01")
CALIBRATION_MIN_SAMPLES = {
    "1D": {"raw": 80, "effective": 40},
    "2D": {"raw": 70, "effective": 35},
    "3D": {"raw": 60, "effective": 30},
    "7D": {"raw": 40, "effective": 20},
}
MIN_SOURCE_QUALITY_FOR_CALIBRATION = 0.75
BASE_COMPONENT_WEIGHTS = {
    "seasonality": 0.20,
    "etf_flow": 0.30,
    "stablecoins": 0.25,
    "technicals": 0.25,
}
COMPONENT_SCORE_COLUMNS = {
    "seasonality": "score_seasonality",
    "etf_flow": "score_etf_flow",
    "stablecoins": "score_stablecoins",
    "technicals": "score_technicals",
}
COMPONENT_SOURCE_MAP = {
    "seasonality": ("BTC", "Binance live candle"),
    "etf_flow": ("ETF",),
    "stablecoins": ("Total stablecoins", "USDT", "USDC"),
    "technicals": ("BTC", "Binance live candle"),
}
COMPONENT_FEATURES = {
    "seasonality": [
        ("month_cat", 0.55, 150),
        ("weekday_cat", 0.45, 400),
    ],
    "stablecoins": [
        ("stable_total_7d_bucket", 0.20, 30),
        ("stable_total_30d_bucket", 0.35, 45),
        ("usdt_30d_bucket", 0.25, 30),
        ("usdc_30d_bucket", 0.20, 30),
    ],
    "technicals": [
        ("trend_bucket", 0.35, 45),
        ("rsi_bucket", 0.20, 45),
        ("boll_bucket", 0.20, 45),
        ("momentum_bucket", 0.25, 45),
    ],
    "etf_flow": [
        ("etf_etf_total_bucket", 0.35, 18),
        ("etf_etf_flow5_bucket", 0.30, 18),
        ("etf_etf_streak_bucket", 0.25, 15),
        ("etf_etf_flip", 0.10, 12),
    ],
}
EXPECTED_SOURCE_ORDER = (
    "BTC",
    "Binance live candle",
    "ETF",
    "Total stablecoins",
    "USDT",
    "USDC",
    "Stablecoin assets",
)


@dataclass(frozen=True)
class SourceStatus:
    """Freshness metadata for one source fetch."""

    source: str
    status: str
    fetched_at_utc: dt.datetime | None
    source_date: dt.date | None
    detail: str
    url: str
    max_age_seconds: int = DEFAULT_SOURCE_TTL_SECONDS


@dataclass(frozen=True)
class CategoryEvidence:
    """A shrunken component score plus the bucket evidence behind it."""

    component: str
    score: float
    raw_score: float
    prior_score: float
    evidence_quality: float
    available_weight: float
    reliability: float
    effective_sample_size: float
    min_sample_size: int
    available_features: int
    thin_features: int
    feature_rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ModelPayload:
    """Complete dashboard-ready model payload."""

    frame: pd.DataFrame
    etf_flows: pd.DataFrame
    stable_assets: pd.DataFrame
    metrics: pd.DataFrame
    current_scores: pd.DataFrame
    component_rows: pd.DataFrame
    current_date: dt.date
    latest_etf_date: dt.date | None
    generated_at_utc: dt.datetime
    source_status: pd.DataFrame = field(default_factory=pd.DataFrame)
    evidence_rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    forecast_ledger: pd.DataFrame = field(default_factory=pd.DataFrame)
    calibration_table: pd.DataFrame = field(default_factory=pd.DataFrame)


_FETCH_CACHE: dict[tuple[Any, ...], tuple[dt.datetime, Any, tuple[SourceStatus, ...]]] = {}
_SOURCE_STATUS: dict[str, SourceStatus] = {}


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def clear_data_caches() -> None:
    """Clear in-process fetch caches used by tests and manual refreshes."""

    _FETCH_CACHE.clear()
    _SOURCE_STATUS.clear()


def _record_source_status(status: SourceStatus) -> None:
    _SOURCE_STATUS[status.source] = status


def _stale_status(status: SourceStatus, error: Exception) -> SourceStatus:
    return SourceStatus(
        source=status.source,
        status="stale",
        fetched_at_utc=status.fetched_at_utc,
        source_date=status.source_date,
        detail=f"Using cached data after refresh failed: {error}",
        url=status.url,
        max_age_seconds=status.max_age_seconds,
    )


def _cached_fetch(
    cache_key: tuple[Any, ...],
    fetcher: Any,
    ttl_seconds: int = DEFAULT_SOURCE_TTL_SECONDS,
) -> Any:
    now = _utc_now()
    cached = _FETCH_CACHE.get(cache_key)
    if cached is not None:
        fetched_at, value, statuses = cached
        if (now - fetched_at).total_seconds() < ttl_seconds:
            for status in statuses:
                _record_source_status(status)
            return value
    try:
        value, statuses = fetcher()
    except Exception as exc:
        if cached is None:
            raise
        _fetched_at, value, statuses = cached
        for status in statuses:
            _record_source_status(_stale_status(status, exc))
        return value
    _FETCH_CACHE[cache_key] = (now, value, tuple(statuses))
    for status in statuses:
        _record_source_status(status)
    return value


def source_status_frame(generated_at_utc: dt.datetime | None = None) -> pd.DataFrame:
    """Return status metadata for the sources touched by the current payload."""

    generated_at_utc = generated_at_utc or _utc_now()
    rows: list[dict[str, Any]] = []
    for source in EXPECTED_SOURCE_ORDER:
        status = _SOURCE_STATUS.get(source)
        if status is None:
            rows.append(
                {
                    "source": source,
                    "status": "missing",
                    "fetched_at_utc": None,
                    "source_date": None,
                    "age_seconds": None,
                    "max_age_seconds": DEFAULT_SOURCE_TTL_SECONDS,
                    "detail": "Source was not fetched for this payload.",
                    "url": "",
                }
            )
            continue
        age_seconds = (
            (generated_at_utc - status.fetched_at_utc).total_seconds()
            if status.fetched_at_utc is not None
            else None
        )
        visible_status = status.status
        if (
            age_seconds is not None
            and age_seconds > status.max_age_seconds
            and status.status not in {"missing", "stale"}
        ):
            visible_status = "stale"
        rows.append(
            {
                "source": status.source,
                "status": visible_status,
                "fetched_at_utc": status.fetched_at_utc,
                "source_date": status.source_date,
                "age_seconds": age_seconds,
                "max_age_seconds": status.max_age_seconds,
                "detail": status.detail,
                "url": status.url,
            }
        )
    return pd.DataFrame(rows)


def _read_text_url(url: str, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def _read_json_url(url: str, timeout: int = 60) -> Any:
    return json.loads(_read_text_url(url, timeout=timeout))


def _parse_flow_number(raw: str) -> float:
    raw = raw.strip().replace(",", "")
    if raw in ("", "-"):
        return 0.0
    if raw.startswith("(") and raw.endswith(")"):
        return -float(raw[1:-1])
    return float(raw)


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else float("nan")


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def _safe_pct(numerator: float, denominator: float) -> float | None:
    if denominator == 0 or math.isnan(denominator):
        return None
    return numerator / denominator - 1.0


def memorial_day(year: int) -> dt.date:
    """Return US Memorial Day, the last Monday in May."""

    day = dt.date(year, 5, 31)
    while day.weekday() != 0:
        day -= dt.timedelta(days=1)
    return day


def fetch_etf_flows(ttl_seconds: int = DEFAULT_SOURCE_TTL_SECONDS) -> pd.DataFrame:
    """Fetch the full Farside US spot BTC ETF flow table.

    Values are USD millions. Farside is protected by Cloudflare in normal HTML
    form, so the text mirror is used for a stable machine-readable table.
    """

    def _fetch() -> tuple[pd.DataFrame, list[SourceStatus]]:
        fetched_at = _utc_now()
        markdown = _read_text_url(FARSIDE_JINA_URL)
        rows: list[dict[str, Any]] = []
        for line in markdown.splitlines():
            line = line.strip()
            if not (line.startswith("|") and line.endswith("|")):
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells) != len(ETF_HEADERS):
                continue
            first = cells[0]
            if first in ("", "Date", "---", "Total", "Average", "Maximum", "Minimum"):
                continue
            if first.startswith("---"):
                continue
            try:
                row_date = dt.datetime.strptime(first, "%d %b %Y").date()
            except ValueError:
                continue
            row: dict[str, Any] = {"date": pd.Timestamp(row_date)}
            for idx, header in enumerate(ETF_HEADERS[1:], start=1):
                row[header] = _parse_flow_number(cells[idx])
            rows.append(row)
        if not rows:
            cells: list[str] = []
            for line in markdown.splitlines():
                for part in line.split("\t"):
                    token = part.strip()
                    if token:
                        cells.append(token)
            for start_idx in range(max(0, len(cells) - len(ETF_HEADERS))):
                if cells[start_idx : start_idx + len(ETF_HEADERS)] == ETF_HEADERS:
                    cursor = start_idx + len(ETF_HEADERS)
                    while cursor + len(ETF_HEADERS) <= len(cells):
                        batch = cells[cursor : cursor + len(ETF_HEADERS)]
                        try:
                            row_date = dt.datetime.strptime(batch[0], "%d %b %Y").date()
                        except ValueError:
                            break
                        row = {"date": pd.Timestamp(row_date)}
                        for idx, header in enumerate(ETF_HEADERS[1:], start=1):
                            row[header] = _parse_flow_number(batch[idx])
                        rows.append(row)
                        cursor += len(ETF_HEADERS)
                    break
        if not rows:
            raise RuntimeError("Farside ETF flow table parsed to zero rows")
        frame = _add_etf_features(pd.DataFrame(rows).sort_values("date").set_index("date"))
        latest_date = frame.index.max().date() if not frame.empty else None
        return frame, [
            SourceStatus(
                source="ETF",
                status="ok",
                fetched_at_utc=fetched_at,
                source_date=latest_date,
                detail=f"Farside flow table parsed with {len(frame):,} rows.",
                url=FARSIDE_JINA_URL,
                max_age_seconds=ttl_seconds,
            )
        ]

    return _cached_fetch(("etf_flows",), _fetch, ttl_seconds)


def _add_etf_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for window in (3, 5, 10):
        frame[f"etf_flow_{window}d_m"] = frame["Total"].rolling(window, min_periods=1).sum()
    signs: list[int] = []
    streaks: list[int] = []
    flips: list[str] = []
    totals = list(frame["Total"].astype(float))
    for idx, total in enumerate(totals):
        sign = 1 if total > 0 else -1 if total < 0 else 0
        streak = 0
        cursor = idx
        while cursor >= 0:
            cursor_total = totals[cursor]
            cursor_sign = 1 if cursor_total > 0 else -1 if cursor_total < 0 else 0
            if sign and cursor_sign == sign:
                streak += 1
                cursor -= 1
            elif sign and cursor_total == 0:
                cursor -= 1
            else:
                break
        if idx == 0:
            flip = "none"
        else:
            prev_sign = 1 if totals[idx - 1] > 0 else -1 if totals[idx - 1] < 0 else 0
            if prev_sign < 0 and sign > 0:
                flip = "neg_to_pos"
            elif prev_sign > 0 and sign < 0:
                flip = "pos_to_neg"
            else:
                flip = "none"
        signs.append(sign)
        streaks.append(streak)
        flips.append(flip)
    frame["etf_sign"] = signs
    frame["etf_streak"] = streaks
    frame["etf_flip"] = flips
    frame["etf_total_bucket"] = frame["Total"].map(etf_total_bucket)
    frame["etf_flow5_bucket"] = frame["etf_flow_5d_m"].map(etf_flow5_bucket)
    frame["etf_streak_bucket"] = [
        etf_streak_bucket(sign, streak) for sign, streak in zip(signs, streaks, strict=True)
    ]
    return frame


def fetch_btc_history(
    include_live: bool = True,
    ttl_seconds: int = DEFAULT_SOURCE_TTL_SECONDS,
) -> pd.DataFrame:
    """Fetch daily BTC OHLC and optionally replace the current partial day."""

    def _fetch_daily() -> tuple[pd.DataFrame, list[SourceStatus]]:
        fetched_at = _utc_now()
        payload = _read_json_url(CRYPTOCOMPARE_HISTODAY_URL)
        rows: list[dict[str, Any]] = []
        for item in payload["Data"]["Data"]:
            row_date = dt.datetime.fromtimestamp(item["time"], dt.UTC).date()
            rows.append(
                {
                    "date": pd.Timestamp(row_date),
                    "open": float(item["open"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "close": float(item["close"]),
                }
            )
        frame = pd.DataFrame(rows).sort_values("date").set_index("date")
        latest_date = frame.index.max().date() if not frame.empty else None
        return frame, [
            SourceStatus(
                source="BTC",
                status="ok",
                fetched_at_utc=fetched_at,
                source_date=latest_date,
                detail=f"CryptoCompare daily history parsed with {len(frame):,} rows.",
                url=CRYPTOCOMPARE_HISTODAY_URL,
                max_age_seconds=ttl_seconds,
            )
        ]

    frame = _cached_fetch(("btc_history",), _fetch_daily, ttl_seconds).copy()
    if include_live:
        live = fetch_binance_live_candle(ttl_seconds=ttl_seconds)
        if live is not None:
            live_date, live_values = live
            frame.loc[live_date, ["open", "high", "low", "close"]] = [
                live_values["open"],
                live_values["high"],
                live_values["low"],
                live_values["close"],
            ]
    return _add_technical_features(frame.sort_index())


def fetch_binance_live_candle(
    ttl_seconds: int = DEFAULT_SOURCE_TTL_SECONDS,
) -> tuple[pd.Timestamp, dict[str, float]] | None:
    def _fetch() -> tuple[tuple[pd.Timestamp, dict[str, float]], list[SourceStatus]]:
        fetched_at = _utc_now()
        live = _read_json_url(BINANCE_DAILY_URL, timeout=20)[0]
        live_date = pd.Timestamp(dt.datetime.fromtimestamp(live[0] / 1000, dt.UTC).date())
        values = {
            "open": float(live[1]),
            "high": float(live[2]),
            "low": float(live[3]),
            "close": float(live[4]),
        }
        return (live_date, values), [
            SourceStatus(
                source="Binance live candle",
                status="partial",
                fetched_at_utc=fetched_at,
                source_date=live_date.date(),
                detail="Current Binance daily candle is partial until UTC close.",
                url=BINANCE_DAILY_URL,
                max_age_seconds=ttl_seconds,
            )
        ]

    try:
        return _cached_fetch(("binance_live_candle",), _fetch, ttl_seconds)
    except Exception as exc:
        _record_source_status(
            SourceStatus(
                source="Binance live candle",
                status="missing",
                fetched_at_utc=None,
                source_date=None,
                detail=f"Fetch failed; using CryptoCompare daily candle only: {exc}",
                url=BINANCE_DAILY_URL,
                max_age_seconds=ttl_seconds,
            )
        )
        return None


def _add_technical_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["ret_1d"] = frame["close"].pct_change()
    for window in (7, 14, 30, 90):
        frame[f"ret_{window}d"] = frame["close"].pct_change(window)
    for window in (20, 50, 200):
        frame[f"sma_{window}"] = frame["close"].rolling(window).mean()
        frame[f"sma_{window}_slope_10d"] = frame[f"sma_{window}"].pct_change(10)
    frame["realized_vol_30d"] = frame["ret_1d"].rolling(30).std() * math.sqrt(365)
    rolling_std_20 = frame["close"].rolling(20).std()
    frame["boll_z_20"] = (frame["close"] - frame["sma_20"]) / rolling_std_20
    tr_1 = frame["high"] - frame["low"]
    tr_2 = (frame["high"] - frame["close"].shift(1)).abs()
    tr_3 = (frame["low"] - frame["close"].shift(1)).abs()
    frame["atr_14"] = pd.concat([tr_1, tr_2, tr_3], axis=1).max(axis=1).rolling(14).mean()
    frame["atr_14_pct"] = frame["atr_14"] / frame["close"]
    delta = frame["close"].diff()
    gains = delta.clip(lower=0).rolling(14).mean()
    losses = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gains / losses.replace(0, np.nan)
    frame["rsi_14"] = 100 - (100 / (1 + rs))
    frame["trend_bucket"] = frame.apply(_trend_bucket_from_row, axis=1)
    frame["rsi_bucket"] = frame["rsi_14"].map(rsi_bucket)
    frame["boll_bucket"] = frame["boll_z_20"].map(bollinger_bucket)
    frame["momentum_bucket"] = frame["ret_7d"].map(momentum_bucket)
    return frame


def fetch_total_stablecoin_history(
    ttl_seconds: int = DEFAULT_SOURCE_TTL_SECONDS,
) -> pd.DataFrame:
    def _fetch() -> tuple[pd.DataFrame, list[SourceStatus]]:
        fetched_at = _utc_now()
        payload = _read_json_url(STABLECOIN_TOTAL_URL)
        rows: list[dict[str, Any]] = []
        for item in payload:
            row_date = dt.datetime.fromtimestamp(int(item["date"]), dt.UTC).date()
            supply = (
                item.get("totalCirculatingUSD", {}).get("peggedUSD")
                or item.get("totalCirculating", {}).get("peggedUSD")
            )
            if supply:
                rows.append({"date": pd.Timestamp(row_date), "stable_total_supply": float(supply)})
        frame = pd.DataFrame(rows).sort_values("date").set_index("date")
        if frame.empty:
            raise RuntimeError("stablecoin total history parsed to zero rows")
        return frame, [
            SourceStatus(
                source="Total stablecoins",
                status="ok",
                fetched_at_utc=fetched_at,
                source_date=frame.index.max().date(),
                detail=f"DeFiLlama total stablecoin history parsed with {len(frame):,} rows.",
                url=STABLECOIN_TOTAL_URL,
                max_age_seconds=ttl_seconds,
            )
        ]

    return _cached_fetch(("stablecoin_total",), _fetch, ttl_seconds)


def fetch_stablecoin_asset_history(
    asset_id: str,
    symbol: str,
    ttl_seconds: int = DEFAULT_SOURCE_TTL_SECONDS,
) -> pd.DataFrame:
    """Fetch and sum per-chain circulating supply for one stablecoin asset."""

    url = STABLECOIN_DETAIL_URL.format(asset_id=asset_id)

    def _fetch() -> tuple[pd.DataFrame, list[SourceStatus]]:
        fetched_at = _utc_now()
        payload = _read_json_url(url)
        chain_frames: list[pd.Series] = []
        for chain_name, chain_payload in payload.get("chainBalances", {}).items():
            points: list[tuple[pd.Timestamp, float]] = []
            for token in chain_payload.get("tokens", []):
                if "date" not in token:
                    continue
                row_date = pd.Timestamp(dt.datetime.fromtimestamp(int(token["date"]), dt.UTC).date())
                circulating = token.get("circulating", {}).get("peggedUSD")
                if circulating is None:
                    continue
                points.append((row_date, float(circulating)))
            if not points:
                continue
            series = pd.Series(
                {date: value for date, value in points},
                name=f"{symbol.lower()}_{chain_name}",
                dtype=float,
            ).sort_index()
            chain_frames.append(series)
        if not chain_frames:
            raise RuntimeError(f"{symbol} stablecoin detail parsed to zero chain histories")
        combined = pd.concat(chain_frames, axis=1).sort_index().ffill().fillna(0.0)
        supply_col = f"{symbol.lower()}_supply"
        frame = pd.DataFrame({supply_col: combined.sum(axis=1)})
        return frame, [
            SourceStatus(
                source=symbol.upper(),
                status="ok",
                fetched_at_utc=fetched_at,
                source_date=frame.index.max().date(),
                detail=f"DeFiLlama {symbol.upper()} per-chain history parsed with {len(frame):,} rows.",
                url=url,
                max_age_seconds=ttl_seconds,
            )
        ]

    return _cached_fetch(("stablecoin_asset", asset_id, symbol.upper()), _fetch, ttl_seconds)


def fetch_current_stablecoin_assets(
    ttl_seconds: int = DEFAULT_SOURCE_TTL_SECONDS,
) -> pd.DataFrame:
    def _fetch() -> tuple[pd.DataFrame, list[SourceStatus]]:
        fetched_at = _utc_now()
        payload = _read_json_url(STABLECOIN_ASSETS_URL)
        rows: list[dict[str, Any]] = []
        for asset in payload["peggedAssets"]:
            current = float(asset.get("circulating", {}).get("peggedUSD") or 0.0)
            prev_day = float(asset.get("circulatingPrevDay", {}).get("peggedUSD") or current)
            prev_week = float(asset.get("circulatingPrevWeek", {}).get("peggedUSD") or current)
            prev_month = float(asset.get("circulatingPrevMonth", {}).get("peggedUSD") or current)
            rows.append(
                {
                    "symbol": asset.get("symbol"),
                    "name": asset.get("name"),
                    "current_supply": current,
                    "delta_1d": current - prev_day,
                    "delta_7d": current - prev_week,
                    "delta_30d": current - prev_month,
                }
            )
        frame = pd.DataFrame(rows).sort_values("current_supply", ascending=False)
        return frame, [
            SourceStatus(
                source="Stablecoin assets",
                status="ok",
                fetched_at_utc=fetched_at,
                source_date=None,
                detail=f"DeFiLlama current stablecoin asset snapshot parsed with {len(frame):,} assets.",
                url=STABLECOIN_ASSETS_URL,
                max_age_seconds=ttl_seconds,
            )
        ]

    return _cached_fetch(("stablecoin_assets",), _fetch, ttl_seconds)


def build_feature_frame(include_live: bool = True) -> pd.DataFrame:
    btc = fetch_btc_history(include_live=include_live)
    stable_total = fetch_total_stablecoin_history()
    usdt = fetch_stablecoin_asset_history("1", "USDT")
    usdc = fetch_stablecoin_asset_history("2", "USDC")
    etf = fetch_etf_flows()
    frame = btc.join(stable_total, how="left").join(usdt, how="left").join(usdc, how="left")
    frame = frame.join(etf.add_prefix("etf_"), how="left")
    for col in ("stable_total_supply", "usdt_supply", "usdc_supply"):
        frame[col] = frame[col].ffill()
        for window in (1, 7, 30, 90):
            frame[f"{col}_delta_{window}d"] = frame[col] - frame[col].shift(window)
            frame[f"{col}_pct_delta_{window}d"] = frame[col].pct_change(window)
    frame["stable_total_7d_bucket"] = frame["stable_total_supply_delta_7d"].map(
        stable_7d_bucket
    )
    frame["stable_total_30d_bucket"] = frame["stable_total_supply_delta_30d"].map(
        stable_30d_bucket
    )
    frame["usdt_30d_bucket"] = frame["usdt_supply_delta_30d"].map(stable_asset_30d_bucket)
    frame["usdc_30d_bucket"] = frame["usdc_supply_delta_30d"].map(stable_asset_30d_bucket)
    for horizon in HORIZONS:
        frame[f"fwd_{horizon}d"] = frame["close"].shift(-horizon) / frame["close"] - 1
    return _add_seasonality_features(frame)


def _add_seasonality_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    dates = [idx.date() for idx in frame.index]
    frame["month_cat"] = [f"month_{date.month:02d}" for date in dates]
    frame["weekday_cat"] = [f"weekday_{date.weekday()}" for date in dates]
    frame["dom_cat"] = [f"dom_{date.month:02d}_{date.day:02d}" for date in dates]
    frame["event_cat"] = [event_category(date) for date in dates]
    return frame


def event_category(date_value: dt.date) -> str:
    memorial = memorial_day(date_value.year)
    mapping = {
        memorial - dt.timedelta(days=3): "memorial_friday",
        memorial - dt.timedelta(days=2): "memorial_saturday",
        memorial - dt.timedelta(days=1): "memorial_sunday",
        memorial: "memorial_monday",
        memorial + dt.timedelta(days=1): "post_memorial_tuesday",
    }
    if date_value.month == 5 and date_value.day == 22:
        if mapping.get(date_value) == "memorial_friday":
            return "pizza_memorial_friday"
        return "pizza_day"
    return mapping.get(date_value, "none")


def etf_total_bucket(value: float) -> str:
    if pd.isna(value):
        return "missing"
    if value >= 500:
        return "inflow_500m_plus"
    if value >= 200:
        return "inflow_200m_500m"
    if value > 100:
        return "inflow_100m_200m"
    if value >= -100:
        return "flat_abs_100m"
    if value >= -300:
        return "outflow_100m_300m"
    if value >= -500:
        return "outflow_300m_500m"
    return "outflow_500m_plus"


def etf_flow5_bucket(value: float) -> str:
    if pd.isna(value):
        return "missing"
    if value >= 1000:
        return "flow5_inflow_1b_plus"
    if value >= 0:
        return "flow5_inflow_0_1b"
    if value >= -1000:
        return "flow5_outflow_0_1b"
    return "flow5_outflow_1b_plus"


def etf_streak_bucket(sign: int, length: int) -> str:
    if sign > 0 and length >= 5:
        return "inflow_streak_5_plus"
    if sign > 0 and length >= 3:
        return "inflow_streak_3_4"
    if sign > 0:
        return "inflow_streak_1_2"
    if sign < 0 and length >= 5:
        return "outflow_streak_5_plus"
    if sign < 0 and length >= 3:
        return "outflow_streak_3_4"
    if sign < 0:
        return "outflow_streak_1_2"
    return "zero_flow"


def stable_7d_bucket(value: float) -> str:
    if pd.isna(value):
        return "missing"
    if value <= -1_000_000_000:
        return "burn_1b_plus"
    if value < 0:
        return "burn_0_1b"
    if value <= 1_000_000_000:
        return "mint_0_1b"
    return "mint_1b_plus"


def stable_30d_bucket(value: float) -> str:
    if pd.isna(value):
        return "missing"
    if value <= -5_000_000_000:
        return "burn_5b_plus"
    if value < 0:
        return "burn_0_5b"
    if value <= 5_000_000_000:
        return "mint_0_5b"
    if value <= 14_000_000_000:
        return "mint_5b_14b"
    return "mint_extreme_14b_plus"


def stable_asset_30d_bucket(value: float) -> str:
    if pd.isna(value):
        return "missing"
    if value <= -1_000_000_000:
        return "asset_burn_1b_plus"
    if value < 0:
        return "asset_burn_0_1b"
    if value <= 1_000_000_000:
        return "asset_mint_0_1b"
    return "asset_mint_1b_plus"


def _trend_bucket_from_row(row: pd.Series) -> str:
    close = row.get("close")
    sma20 = row.get("sma_20")
    sma50 = row.get("sma_50")
    sma200 = row.get("sma_200")
    if pd.isna(close) or pd.isna(sma20) or pd.isna(sma50) or pd.isna(sma200):
        return "missing"
    if close > sma20 > sma50 and close > sma200:
        return "strong_uptrend"
    if close > sma50 and close > sma200:
        return "uptrend"
    if close < sma20 < sma50 and close < sma200:
        return "strong_downtrend"
    if close < sma50:
        return "downtrend"
    return "mixed"


def rsi_bucket(value: float) -> str:
    if pd.isna(value):
        return "missing"
    if value < 35:
        return "oversold"
    if value < 50:
        return "soft"
    if value <= 65:
        return "neutral"
    if value <= 75:
        return "warm"
    return "overbought"


def bollinger_bucket(value: float) -> str:
    if pd.isna(value):
        return "missing"
    if value <= -2:
        return "lower_extreme"
    if value < -0.75:
        return "lower_band"
    if value <= 0.75:
        return "middle"
    if value <= 2:
        return "upper_band"
    return "upper_extreme"


def momentum_bucket(value: float) -> str:
    if pd.isna(value):
        return "missing"
    if value <= -0.08:
        return "selloff"
    if value < -0.02:
        return "pullback"
    if value <= 0.02:
        return "flat"
    if value <= 0.08:
        return "up"
    return "surge"


def _category_score(
    row: pd.Series,
    train: pd.DataFrame,
    horizon: int,
    features: list[tuple[str, float, int]],
) -> float:
    return _category_evidence("category", row, train, horizon, features).score


def _evidence_status(quality: float, thin_features: int = 0) -> str:
    if quality <= 0:
        return "missing"
    if quality < 0.35 or thin_features:
        return "thin"
    if quality < 0.65:
        return "moderate"
    return "ok"


def _weighted_average(pieces: list[tuple[float, float]]) -> float:
    valid = [(float(score), float(weight)) for score, weight in pieces if not pd.isna(score)]
    if not valid:
        return float("nan")
    total_weight = sum(weight for _score, weight in valid)
    return sum(score * weight for score, weight in valid) / total_weight


def _category_evidence(
    component: str,
    row: pd.Series,
    train: pd.DataFrame,
    horizon: int,
    features: list[tuple[str, float, int]],
) -> CategoryEvidence:
    pieces: list[tuple[float, float]] = []
    raw_pieces: list[tuple[float, float]] = []
    reliability_pieces: list[tuple[float, float]] = []
    sample_pieces: list[tuple[float, float]] = []
    feature_rows: list[dict[str, Any]] = []
    target = f"fwd_{horizon}d"
    target_values = train[target].dropna() if target in train else pd.Series(dtype=float)
    prior_score = float(target_values.mean()) if not target_values.empty else 0.0
    total_feature_weight = sum(weight for _feature, weight, _min_count in features)
    for feature, weight, min_count in features:
        value = row.get(feature)
        base = {
            "component": component,
            "feature": feature,
            "bucket": value,
            "feature_weight": weight,
            "min_count": min_count,
            "prior_score": prior_score,
        }
        if value in (None, "missing") or pd.isna(value):
            feature_rows.append(
                {
                    **base,
                    "sample_size": 0,
                    "raw_score": float("nan"),
                    "shrunk_score": float("nan"),
                    "reliability": 0.0,
                    "status": "missing",
                }
            )
            continue
        subset = train.loc[train[feature] == value, target].dropna()
        sample_size = int(len(subset))
        if sample_size <= 0:
            feature_rows.append(
                {
                    **base,
                    "sample_size": 0,
                    "raw_score": float("nan"),
                    "shrunk_score": float("nan"),
                    "reliability": 0.0,
                    "status": "no_history",
                }
            )
            continue
        raw_score = float(subset.mean())
        reliability = sample_size / (sample_size + min_count)
        shrunk_score = prior_score + reliability * (raw_score - prior_score)
        status = "ok" if sample_size >= min_count else "thin"
        pieces.append((shrunk_score, weight))
        raw_pieces.append((raw_score, weight))
        reliability_pieces.append((reliability, weight))
        sample_pieces.append((float(sample_size), weight))
        feature_rows.append(
            {
                **base,
                "sample_size": sample_size,
                "raw_score": raw_score,
                "shrunk_score": shrunk_score,
                "reliability": reliability,
                "status": status,
            }
        )
    if not pieces:
        return CategoryEvidence(
            component=component,
            score=0.0,
            raw_score=float("nan"),
            prior_score=prior_score,
            evidence_quality=0.0,
            available_weight=0.0,
            reliability=0.0,
            effective_sample_size=0.0,
            min_sample_size=0,
            available_features=0,
            thin_features=0,
            feature_rows=tuple(feature_rows),
        )

    used_weight = sum(weight for _score, weight in pieces)
    available_weight = used_weight / total_feature_weight if total_feature_weight else 0.0
    reliability = _weighted_average(reliability_pieces)
    reliability = 0.0 if pd.isna(reliability) else float(reliability)
    evidence_quality = max(0.0, min(1.0, available_weight * reliability))
    sample_sizes = [int(row_data["sample_size"]) for row_data in feature_rows if row_data["sample_size"]]
    return CategoryEvidence(
        component=component,
        score=float(_weighted_average(pieces)),
        raw_score=float(_weighted_average(raw_pieces)),
        prior_score=prior_score,
        evidence_quality=evidence_quality,
        available_weight=available_weight,
        reliability=reliability,
        effective_sample_size=float(_weighted_average(sample_pieces)),
        min_sample_size=min(sample_sizes) if sample_sizes else 0,
        available_features=len(sample_sizes),
        thin_features=sum(1 for row_data in feature_rows if row_data["status"] == "thin"),
        feature_rows=tuple(feature_rows),
    )


def _seasonality_score(row: pd.Series, train: pd.DataFrame, horizon: int) -> float:
    return _seasonality_evidence(row, train, horizon).score


def _seasonality_evidence(row: pd.Series, train: pd.DataFrame, horizon: int) -> CategoryEvidence:
    return _category_evidence("seasonality", row, train, horizon, COMPONENT_FEATURES["seasonality"])


def _stablecoin_score(row: pd.Series, train: pd.DataFrame, horizon: int) -> float:
    return _stablecoin_evidence(row, train, horizon).score


def _stablecoin_evidence(row: pd.Series, train: pd.DataFrame, horizon: int) -> CategoryEvidence:
    return _category_evidence("stablecoins", row, train, horizon, COMPONENT_FEATURES["stablecoins"])


def _technical_score(row: pd.Series, train: pd.DataFrame, horizon: int) -> float:
    return _technical_evidence(row, train, horizon).score


def _technical_evidence(row: pd.Series, train: pd.DataFrame, horizon: int) -> CategoryEvidence:
    return _category_evidence("technicals", row, train, horizon, COMPONENT_FEATURES["technicals"])


def _etf_score(row: pd.Series, train: pd.DataFrame, horizon: int) -> float:
    return _etf_evidence(row, train, horizon).score


def _etf_evidence(row: pd.Series, train: pd.DataFrame, horizon: int) -> CategoryEvidence:
    return _category_evidence("etf_flow", row, train, horizon, COMPONENT_FEATURES["etf_flow"])


def _score_to_direction(score: float) -> str:
    if score > 0.001:
        return "Bullish"
    if score < -0.001:
        return "Bearish"
    return "Neutral"


def direction_from_return(actual_return: float, threshold: float) -> str:
    if actual_return > threshold:
        return "Bullish"
    if actual_return < -threshold:
        return "Bearish"
    return "Neutral"


def _score_to_signal_strength(
    score: float,
    validation_hit_rate: float | None = None,
    edge_vs_best_baseline: float | None = None,
    evidence_quality: float | None = None,
    source_quality: float | None = None,
) -> int:
    if score is None or pd.isna(score):
        return 50
    magnitude = min(18.0, abs(score) * 900.0)
    validation_edge = 0.0
    if edge_vs_best_baseline is not None and not pd.isna(edge_vs_best_baseline):
        validation_edge = max(-8.0, min(8.0, float(edge_vs_best_baseline) * 5_000.0))
    elif validation_hit_rate is not None and not pd.isna(validation_hit_rate):
        validation_edge = max(-4.0, min(4.0, (float(validation_hit_rate) - 0.5) * 50.0))

    quality = 1.0
    if evidence_quality is not None and not pd.isna(evidence_quality):
        quality = min(1.0, max(0.0, float(evidence_quality)))
    if source_quality is not None and not pd.isna(source_quality):
        quality *= min(1.0, max(0.0, float(source_quality)))

    signal_strength = 50 + (magnitude + validation_edge) * (0.35 + 0.65 * quality)
    if edge_vs_best_baseline is not None and not pd.isna(edge_vs_best_baseline):
        if edge_vs_best_baseline <= 0:
            signal_strength = min(signal_strength, 55.0)
    if quality < 0.25:
        signal_strength = min(signal_strength, 53.0)
    elif quality < 0.45:
        signal_strength = min(signal_strength, 57.0)
    elif quality < 0.65:
        signal_strength = min(signal_strength, 62.0)
    return int(max(1, min(99, round(signal_strength))))


def horizon_days_from_label(horizon: str | int) -> int:
    if isinstance(horizon, int):
        return horizon
    if not horizon.endswith("D"):
        raise ValueError(f"Unsupported horizon label: {horizon}")
    return int(horizon[:-1])


def signal_strength_bin(signal_strength: float | int | None) -> str:
    if signal_strength is None or pd.isna(signal_strength):
        return "missing"
    value = int(signal_strength)
    if value <= 55:
        return "signal_00_55"
    if value <= 62:
        return "signal_56_62"
    return "signal_63_plus"


def evidence_quality_bin(evidence_quality: float | None) -> str:
    if evidence_quality is None or pd.isna(evidence_quality):
        return "missing"
    value = float(evidence_quality)
    if value < 0.35:
        return "weak"
    if value < 0.65:
        return "moderate"
    return "strong"


def baseline_edge_bin(edge_vs_best_baseline: float | None) -> str:
    if edge_vs_best_baseline is None or pd.isna(edge_vs_best_baseline):
        return "missing"
    value = float(edge_vs_best_baseline)
    if value <= 0:
        return "no_edge"
    if value < 0.001:
        return "small_edge"
    return "positive_edge"


def effective_sample_size(n: int, horizon: str | int) -> int:
    return int(math.floor(int(n) / max(1, horizon_days_from_label(horizon))))


def shrink_hit_rate_toward_baseline(
    hit_rate: float,
    baseline_hit_rate: float,
    effective_n: int,
    prior_strength: int,
) -> float:
    if pd.isna(hit_rate):
        return float("nan")
    if pd.isna(baseline_hit_rate):
        baseline_hit_rate = 0.5
    denominator = max(0, int(effective_n)) + max(0, int(prior_strength))
    if denominator <= 0:
        return float(baseline_hit_rate)
    return (
        float(hit_rate) * max(0, int(effective_n))
        + float(baseline_hit_rate) * max(0, int(prior_strength))
    ) / denominator


def _direction_sign(direction: str) -> int:
    if direction == "Bullish":
        return 1
    if direction == "Bearish":
        return -1
    return 0


def _baseline_forecast_for_row(
    scored: pd.DataFrame,
    idx: pd.Timestamp,
    horizon: int,
) -> tuple[int, float]:
    target = f"fwd_{horizon}d"
    train = scored.loc[
        (scored.index < idx)
        & scored[f"target_available_{horizon}d"]
        & (scored.index + pd.to_timedelta(horizon, unit="D") < idx),
        target,
    ].dropna()
    if train.empty:
        return 0, 0.0
    expected_return = float(train.mean())
    return (1 if expected_return > 0 else -1 if expected_return < 0 else 0), expected_return


def _expected_edge_vs_baseline(
    scored: pd.DataFrame,
    idx: pd.Timestamp,
    horizon: int,
    expected_return: float,
) -> tuple[float, int, float, str, float]:
    baseline_pred, baseline_expected = _baseline_forecast_for_row(scored, idx, horizon)
    baseline_direction = _score_to_direction(float(baseline_expected))
    baseline_expected_strategy_return = baseline_pred * float(baseline_expected)
    pred = _direction_sign(_score_to_direction(float(expected_return)))
    edge_vs_baseline = pred * float(expected_return) - baseline_expected_strategy_return
    return (
        edge_vs_baseline,
        baseline_pred,
        float(baseline_expected),
        baseline_direction,
        baseline_expected_strategy_return,
    )


def _source_quality_for_component(component: str, generated_at_utc: dt.datetime | None = None) -> float:
    generated_at_utc = generated_at_utc or _utc_now()
    scores: list[float] = []
    for source in COMPONENT_SOURCE_MAP.get(component, ()):
        status = _SOURCE_STATUS.get(source)
        if status is None:
            scores.append(0.0)
            continue
        age_seconds = (
            (generated_at_utc - status.fetched_at_utc).total_seconds()
            if status.fetched_at_utc is not None
            else None
        )
        if status.status in {"missing", "stale"}:
            scores.append(0.0)
        elif age_seconds is not None and age_seconds > status.max_age_seconds:
            scores.append(0.0)
        elif status.status == "partial":
            scores.append(0.9)
        else:
            scores.append(1.0)
    return min(scores) if scores else 1.0


def _combined_source_quality(
    current_evidence: dict[str, CategoryEvidence],
    generated_at_utc: dt.datetime | None = None,
) -> float:
    qualities = [
        _source_quality_for_component(component, generated_at_utc)
        for component, evidence in current_evidence.items()
        if evidence.evidence_quality > 0
    ]
    return min(qualities) if qualities else 0.0


def _component_evidence_rows(horizon: int, evidence: CategoryEvidence) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    component_status = _evidence_status(evidence.evidence_quality, evidence.thin_features)
    for feature_row in evidence.feature_rows:
        rows.append(
            {
                "horizon": f"{horizon}D",
                "component": evidence.component,
                "component_score": evidence.score,
                "raw_component_score": evidence.raw_score,
                "component_evidence_quality": evidence.evidence_quality,
                "component_available_weight": evidence.available_weight,
                "component_reliability": evidence.reliability,
                "component_effective_sample_size": evidence.effective_sample_size,
                "component_min_sample_size": evidence.min_sample_size,
                "component_status": component_status,
                **feature_row,
            }
        )
    return rows


def build_model_payload() -> ModelPayload:
    _SOURCE_STATUS.clear()
    frame = build_feature_frame(include_live=True)
    today = dt.datetime.now(dt.UTC).date()
    complete_target = frame.index.date < today
    for horizon in HORIZONS:
        frame[f"target_available_{horizon}d"] = (
            frame[f"fwd_{horizon}d"].notna()
            & pd.Series(complete_target, index=frame.index)
            & (frame.index + pd.to_timedelta(horizon, unit="D") < pd.Timestamp(today))
        )

    season_train = frame.loc[frame.index.date <= ROOT_TRAIN_END].copy()
    stable_train = frame.loc[
        (frame.index.date >= dt.date(2020, 1, 1)) & (frame.index.date <= ROOT_TRAIN_END)
    ].copy()
    technical_train = frame.loc[
        (frame.index.date >= dt.date(2018, 1, 1)) & (frame.index.date <= ROOT_TRAIN_END)
    ].copy()

    etf_flows = fetch_etf_flows()
    latest_etf_date = etf_flows.index.max().date() if not etf_flows.empty else None
    current_date = frame.index.max().date()
    current_row = frame.iloc[-1].copy()
    if latest_etf_date is not None:
        latest_etf_row = frame.loc[pd.Timestamp(latest_etf_date)]
        for col in frame.columns:
            if col.startswith("etf_"):
                current_row[col] = latest_etf_row[col]

    validation_rows: list[dict[str, Any]] = []
    current_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    forecast_rows: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        scored = _score_frame_for_horizon(
            frame,
            horizon,
            season_train,
            stable_train,
            technical_train,
        )
        ledger = build_walk_forward_forecast_ledger(scored, horizon)
        forecast_rows.extend(ledger.to_dict(orient="records"))
        metrics = _validation_metrics(scored, horizon)
        validation_rows.extend(metrics)
        validation_hit_rates = {
            row["model"]: row.get("hit_rate")
            for row in metrics
            if row.get("coverage") == "all_signals"
        }

        current_scores, current_evidence = _score_current_row_with_evidence(
            current_row,
            frame,
            horizon,
            season_train,
            stable_train,
            technical_train,
        )
        for evidence in current_evidence.values():
            evidence_rows.extend(_component_evidence_rows(horizon, evidence))
        combined_validation = next(
            (
                row
                for row in metrics
                if row["model"] == "combined" and row["coverage"] == "all_signals"
            ),
            None,
        )
        hit_rate = combined_validation.get("hit_rate") if combined_validation else None
        combined_evidence_quality = current_scores["combined_evidence_quality"]
        combined_source_quality = _combined_source_quality(current_evidence)
        edge_vs_best_baseline, baseline_pred, baseline_expected, baseline_direction, _baseline_expected_strategy_return = (
            _expected_edge_vs_baseline(
                scored,
                pd.Timestamp(current_row.name),
                horizon,
                current_scores["combined"],
            )
        )
        signal_strength = _score_to_signal_strength(
            current_scores["combined"],
            hit_rate,
            edge_vs_best_baseline,
            combined_evidence_quality,
            combined_source_quality,
        )
        current_rows.append(
            {
                "horizon": f"{horizon}D",
                "direction": _score_to_direction(current_scores["combined"]),
                "signal_strength": signal_strength,
                "calibrated_confidence": "unavailable",
                "calibration_status": "pending",
                "expected_return": current_scores["combined"],
                "seasonality": current_scores["seasonality"],
                "etf_flow": current_scores["etf_flow"],
                "stablecoins": current_scores["stablecoins"],
                "technicals": current_scores["technicals"],
                "validation_hit_rate": hit_rate,
                "edge_vs_best_baseline": edge_vs_best_baseline,
                "baseline_direction": baseline_direction,
                "baseline_expected_return": baseline_expected,
                "baseline_pred": baseline_pred,
                "evidence_quality": combined_evidence_quality,
                "source_quality": combined_source_quality,
            }
        )
        for component, evidence in current_evidence.items():
            score = current_scores[component]
            component_hit_rate = validation_hit_rates.get(component)
            source_quality = _source_quality_for_component(component)
            component_rows.append(
                {
                    "horizon": f"{horizon}D",
                    "component": component,
                    "score": score,
                    "direction": _score_to_direction(score),
                    "signal_strength": _score_to_signal_strength(
                        score,
                        component_hit_rate,
                        evidence_quality=evidence.evidence_quality,
                        source_quality=source_quality,
                    ),
                    "calibrated_confidence": "unavailable",
                    "calibration_status": "component_unavailable",
                    "validation_hit_rate": component_hit_rate,
                    "evidence_quality": evidence.evidence_quality,
                    "evidence_status": _evidence_status(evidence.evidence_quality, evidence.thin_features),
                    "source_quality": source_quality,
                    "effective_sample_size": evidence.effective_sample_size,
                    "min_sample_size": evidence.min_sample_size,
                    "available_features": evidence.available_features,
                    "thin_features": evidence.thin_features,
                }
            )

    stable_assets = fetch_current_stablecoin_assets()
    generated_at_utc = _utc_now()
    status = source_status_frame(generated_at_utc)
    forecast_ledger = pd.DataFrame(forecast_rows)
    calibration_table = build_calibration_table(forecast_ledger)
    current_scores = apply_current_calibration(pd.DataFrame(current_rows), calibration_table)
    return ModelPayload(
        frame=frame,
        etf_flows=etf_flows,
        stable_assets=stable_assets,
        metrics=pd.DataFrame(validation_rows),
        current_scores=current_scores,
        component_rows=pd.DataFrame(component_rows),
        current_date=current_date,
        latest_etf_date=latest_etf_date,
        generated_at_utc=generated_at_utc,
        source_status=status,
        evidence_rows=pd.DataFrame(evidence_rows),
        forecast_ledger=forecast_ledger,
        calibration_table=calibration_table,
    )


def _score_frame_for_horizon(
    frame: pd.DataFrame,
    horizon: int,
    season_train: pd.DataFrame,
    stable_train: pd.DataFrame,
    technical_train: pd.DataFrame,
) -> pd.DataFrame:
    scored = frame.copy()
    component_results: dict[str, list[CategoryEvidence]] = {
        "seasonality": [
            _seasonality_evidence(row, season_train, horizon) for _idx, row in scored.iterrows()
        ],
        "stablecoins": [
            _stablecoin_evidence(row, stable_train, horizon) for _idx, row in scored.iterrows()
        ],
        "technicals": [
            _technical_evidence(row, technical_train, horizon) for _idx, row in scored.iterrows()
        ],
    }

    etf_results: list[CategoryEvidence] = []
    etf_rows = scored.loc[scored["etf_Total"].notna()].copy()
    for idx, row in scored.iterrows():
        if pd.isna(row.get("etf_Total")):
            etf_results.append(_etf_evidence(row, etf_rows.iloc[0:0], horizon))
            continue
        train = etf_rows.loc[
            (etf_rows.index < idx)
            & etf_rows[f"target_available_{horizon}d"]
            & (etf_rows.index + pd.to_timedelta(horizon, unit="D") < idx)
        ]
        etf_results.append(_etf_evidence(row, train, horizon))
    component_results["etf_flow"] = etf_results

    for component, results in component_results.items():
        score_prefix = COMPONENT_SCORE_COLUMNS[component]
        scored[f"{score_prefix}_{horizon}d"] = [result.score for result in results]
        scored[f"raw_{score_prefix}_{horizon}d"] = [result.raw_score for result in results]
        scored[f"evidence_quality_{component}_{horizon}d"] = [
            result.evidence_quality for result in results
        ]
        scored[f"evidence_min_sample_size_{component}_{horizon}d"] = [
            result.min_sample_size for result in results
        ]
    scored[f"evidence_quality_combined_{horizon}d"] = [
        sum(
            BASE_COMPONENT_WEIGHTS[component]
            * max(0.0, min(1.0, float(row.get(f"evidence_quality_{component}_{horizon}d", 0.0))))
            for component in BASE_COMPONENT_WEIGHTS
        )
        / sum(BASE_COMPONENT_WEIGHTS.values())
        for _idx, row in scored.iterrows()
    ]
    scored[f"score_combined_{horizon}d"] = _weighted_combined(
        scored,
        horizon,
        weights=BASE_COMPONENT_WEIGHTS,
    )
    return scored


def _weighted_combined(
    scored: pd.DataFrame,
    horizon: int,
    weights: dict[str, float],
) -> pd.Series:
    output: list[float] = []
    for _idx, row in scored.iterrows():
        output.append(_combined_score_from_row(row, horizon, weights))
    return pd.Series(output, index=scored.index)


def _combined_score_from_row(row: pd.Series, horizon: int, weights: dict[str, float]) -> float:
    numerator = 0.0
    denominator = 0.0
    for component, weight in weights.items():
        score_prefix = COMPONENT_SCORE_COLUMNS[component]
        value = row.get(f"{score_prefix}_{horizon}d")
        quality = row.get(f"evidence_quality_{component}_{horizon}d", 1.0)
        if value is None or pd.isna(value) or quality is None or pd.isna(quality):
            continue
        adjusted_weight = weight * max(0.0, min(1.0, float(quality)))
        if adjusted_weight <= 0:
            continue
        numerator += float(value) * adjusted_weight
        denominator += adjusted_weight
    return numerator / denominator if denominator else 0.0


def build_walk_forward_forecast_ledger(
    scored: pd.DataFrame,
    horizon: int,
    models: tuple[str, ...] = ("combined",),
) -> pd.DataFrame:
    """Build historical forecast rows without including incomplete targets."""

    rows = scored.loc[
        scored[f"target_available_{horizon}d"]
        & (scored.index >= CALIBRATION_START_DATE)
        & scored["etf_Total"].notna()
    ].copy()
    output: list[dict[str, Any]] = []
    target_col = f"fwd_{horizon}d"
    due_offset = pd.to_timedelta(horizon, unit="D")
    for idx, row in rows.iterrows():
        actual_return = row.get(target_col)
        if pd.isna(actual_return):
            continue
        actual = float(actual_return)
        actual_direction = direction_from_return(actual, _threshold(horizon))
        for model_name in models:
            if model_name != "combined":
                continue
            score_col = f"score_combined_{horizon}d"
            score = row.get(score_col)
            if pd.isna(score):
                continue
            expected_return = float(score)
            direction = _score_to_direction(expected_return)
            pred = _direction_sign(direction)
            evidence_quality = float(row.get(f"evidence_quality_combined_{horizon}d", 0.0) or 0.0)
            source_quality = 1.0
            signal_strength = _score_to_signal_strength(
                expected_return,
                evidence_quality=evidence_quality,
                source_quality=source_quality,
            )
            strategy_return = pred * actual
            (
                edge_vs_best_baseline,
                baseline_pred,
                baseline_expected,
                baseline_direction,
                _baseline_expected_strategy_return,
            ) = _expected_edge_vs_baseline(scored, idx, horizon, expected_return)
            baseline_strategy_return = baseline_pred * actual
            baseline_is_correct = baseline_direction == actual_direction
            output.append(
                {
                    "forecast_date": pd.Timestamp(idx).date(),
                    "due_date": (pd.Timestamp(idx) + due_offset).date(),
                    "horizon": f"{horizon}D",
                    "model": model_name,
                    "direction": direction,
                    "expected_return": expected_return,
                    "actual_return": actual,
                    "actual_direction": actual_direction,
                    "is_correct": direction == actual_direction,
                    "signal_strength": signal_strength,
                    "evidence_quality": evidence_quality,
                    "source_quality": source_quality,
                    "edge_vs_best_baseline": edge_vs_best_baseline,
                    "beats_best_baseline": edge_vs_best_baseline > 0,
                    "strategy_return": strategy_return,
                    "baseline_direction": baseline_direction,
                    "baseline_expected_return": float(baseline_expected),
                    "baseline_strategy_return": baseline_strategy_return,
                    "baseline_is_correct": baseline_is_correct,
                    "absolute_error": abs(actual - expected_return),
                    "squared_error": (actual - expected_return) ** 2,
                    "signal_bin": signal_strength_bin(signal_strength),
                    "evidence_bin": evidence_quality_bin(evidence_quality),
                    "edge_bin": baseline_edge_bin(edge_vs_best_baseline),
                }
            )
    return pd.DataFrame(output)


def build_calibration_table(forecast_ledger: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["horizon", "model", "direction", "signal_bin", "evidence_bin", "edge_bin"]
    output_columns = group_cols + [
        "n",
        "effective_n",
        "hit_rate",
        "baseline_hit_rate",
        "edge_hit_rate",
        "avg_strategy_return",
        "median_strategy_return",
        "avg_actual_return",
        "mean_absolute_error",
        "rmse",
        "brier_directional",
        "signal_brier_proxy",
        "calibrated_confidence",
        "confidence_status",
    ]
    if forecast_ledger.empty:
        return pd.DataFrame(columns=output_columns)
    rows: list[dict[str, Any]] = []
    grouped = forecast_ledger.groupby(group_cols, dropna=False)
    for key, group in grouped:
        base = dict(zip(group_cols, key, strict=True))
        horizon = str(base["horizon"])
        thresholds = CALIBRATION_MIN_SAMPLES[horizon]
        n = int(len(group))
        eff_n = effective_sample_size(n, horizon)
        hit_rate = float(group["is_correct"].astype(float).mean())
        baseline_hit_rate = float(group["baseline_is_correct"].astype(float).mean())
        edge_hit_rate = hit_rate - baseline_hit_rate
        avg_strategy_return = float(group["strategy_return"].mean())
        avg_baseline_return = float(group["baseline_strategy_return"].mean())
        mean_abs_error = float(group["absolute_error"].mean())
        rmse = math.sqrt(float(group["squared_error"].mean()))
        brier = float(
            (((group["signal_strength"].astype(float) / 100.0) - group["is_correct"].astype(float)) ** 2).mean()
        )
        if n < thresholds["raw"]:
            calibrated = "unavailable"
            status = "insufficient_sample"
        elif eff_n < thresholds["effective"]:
            calibrated = "unavailable"
            status = "weak_effective_n"
        elif edge_hit_rate <= 0 or avg_strategy_return <= avg_baseline_return:
            calibrated = "unavailable"
            status = "no_baseline_edge"
        else:
            shrunk = shrink_hit_rate_toward_baseline(
                hit_rate,
                baseline_hit_rate,
                eff_n,
                thresholds["effective"],
            )
            calibrated = f"{round(shrunk * 100):.0f}%"
            status = "ok"
        rows.append(
            {
                **base,
                "n": n,
                "effective_n": eff_n,
                "hit_rate": hit_rate,
                "baseline_hit_rate": baseline_hit_rate,
                "edge_hit_rate": edge_hit_rate,
                "avg_strategy_return": avg_strategy_return,
                "median_strategy_return": float(group["strategy_return"].median()),
                "avg_actual_return": float(group["actual_return"].mean()),
                "mean_absolute_error": mean_abs_error,
                "rmse": rmse,
                "brier_directional": brier,
                "signal_brier_proxy": brier,
                "calibrated_confidence": calibrated,
                "confidence_status": status,
            }
        )
    return pd.DataFrame(rows, columns=output_columns).sort_values(group_cols).reset_index(drop=True)


def apply_current_calibration(
    current_scores: pd.DataFrame,
    calibration_table: pd.DataFrame,
) -> pd.DataFrame:
    if current_scores.empty:
        return current_scores
    output = current_scores.copy()
    for idx, row in output.iterrows():
        signal_bin = signal_strength_bin(row.get("signal_strength"))
        evidence_bin = evidence_quality_bin(row.get("evidence_quality"))
        edge_bin = baseline_edge_bin(row.get("edge_vs_best_baseline"))
        output.at[idx, "signal_bin"] = signal_bin
        output.at[idx, "evidence_bin"] = evidence_bin
        output.at[idx, "edge_bin"] = edge_bin
        source_quality = row.get("source_quality", 1.0)
        if source_quality is not None and not pd.isna(source_quality):
            if float(source_quality) < MIN_SOURCE_QUALITY_FOR_CALIBRATION:
                output.at[idx, "calibrated_confidence"] = "unavailable"
                output.at[idx, "calibration_status"] = "source_degraded"
                continue
        matches = calibration_table.loc[
            (calibration_table["horizon"] == row["horizon"])
            & (calibration_table["model"] == "combined")
            & (calibration_table["direction"] == row["direction"])
            & (calibration_table["signal_bin"] == signal_bin)
            & (calibration_table["evidence_bin"] == evidence_bin)
            & (calibration_table["edge_bin"] == edge_bin)
        ] if not calibration_table.empty else pd.DataFrame()
        if matches.empty:
            output.at[idx, "calibrated_confidence"] = "unavailable"
            output.at[idx, "calibration_status"] = "no_matching_bucket"
            continue
        match = matches.sort_values("n", ascending=False).iloc[0]
        if str(match["confidence_status"]) == "ok":
            output.at[idx, "calibrated_confidence"] = str(match["calibrated_confidence"])
            output.at[idx, "calibration_status"] = "ok"
        else:
            output.at[idx, "calibrated_confidence"] = "unavailable"
            output.at[idx, "calibration_status"] = str(match["confidence_status"])
    return output


def _validation_metrics(scored: pd.DataFrame, horizon: int) -> list[dict[str, Any]]:
    rows = scored.loc[
        scored[f"target_available_{horizon}d"]
        & (scored.index >= pd.Timestamp("2024-07-01"))
        & scored["etf_Total"].notna()
    ].copy()
    specs = [
        ("seasonality", f"score_seasonality_{horizon}d"),
        ("etf_flow", f"score_etf_flow_{horizon}d"),
        ("stablecoins", f"score_stablecoins_{horizon}d"),
        ("technicals", f"score_technicals_{horizon}d"),
        ("combined", f"score_combined_{horizon}d"),
    ]
    output: list[dict[str, Any]] = []
    for model, score_col in specs:
        for coverage, threshold in (("all_signals", 0.0), ("strong_signal", _threshold(horizon))):
            predictions: list[tuple[int, float]] = []
            for _idx, row in rows.iterrows():
                actual = row[f"fwd_{horizon}d"]
                if pd.isna(actual):
                    continue
                score = float(row[score_col])
                if coverage == "strong_signal" and abs(score) < threshold:
                    continue
                pred = 1 if score > 0 else -1 if score < 0 else 0
                if pred:
                    predictions.append((pred, float(actual)))
            output.append(_metric_row(model, coverage, horizon, predictions))
    baseline_specs = [
        ("always_bullish", _always_direction_predictions(rows, horizon, 1)),
        ("always_bearish", _always_direction_predictions(rows, horizon, -1)),
        ("prevalence_drift", _prevalence_drift_predictions(scored, rows, horizon)),
        ("naive_momentum", _naive_momentum_predictions(rows, horizon)),
    ]
    for model, predictions in baseline_specs:
        row = _metric_row(model, "baseline", horizon, predictions)
        row["is_baseline"] = True
        output.append(row)
    baseline_returns = [
        float(row["avg_strategy_return"])
        for row in output
        if row.get("is_baseline") and not pd.isna(row.get("avg_strategy_return"))
    ]
    best_baseline = max(baseline_returns) if baseline_returns else float("nan")
    for row in output:
        row.setdefault("is_baseline", False)
        avg_return = row.get("avg_strategy_return")
        if pd.isna(best_baseline) or avg_return is None or pd.isna(avg_return):
            row["edge_vs_best_baseline"] = float("nan")
            row["beats_best_baseline"] = False
        else:
            edge = float(avg_return) - best_baseline
            row["edge_vs_best_baseline"] = edge
            row["beats_best_baseline"] = edge > 0
    return output


def _always_direction_predictions(
    rows: pd.DataFrame,
    horizon: int,
    direction: int,
) -> list[tuple[int, float]]:
    return [
        (direction, float(row[f"fwd_{horizon}d"]))
        for _idx, row in rows.iterrows()
        if not pd.isna(row[f"fwd_{horizon}d"])
    ]


def _prevalence_drift_predictions(
    scored: pd.DataFrame,
    rows: pd.DataFrame,
    horizon: int,
) -> list[tuple[int, float]]:
    predictions: list[tuple[int, float]] = []
    target = f"fwd_{horizon}d"
    for idx, row in rows.iterrows():
        actual = row[target]
        if pd.isna(actual):
            continue
        train = scored.loc[
            (scored.index < idx)
            & scored[f"target_available_{horizon}d"]
            & (scored.index + pd.to_timedelta(horizon, unit="D") < idx),
            target,
        ].dropna()
        if train.empty:
            continue
        drift = float(train.mean())
        pred = 1 if drift > 0 else -1 if drift < 0 else 0
        if pred:
            predictions.append((pred, float(actual)))
    return predictions


def _naive_momentum_predictions(rows: pd.DataFrame, horizon: int) -> list[tuple[int, float]]:
    predictions: list[tuple[int, float]] = []
    for _idx, row in rows.iterrows():
        actual = row[f"fwd_{horizon}d"]
        momentum = row.get("ret_7d")
        if pd.isna(actual) or pd.isna(momentum):
            continue
        pred = 1 if float(momentum) > 0 else -1 if float(momentum) < 0 else 0
        if pred:
            predictions.append((pred, float(actual)))
    return predictions


def _threshold(horizon: int) -> float:
    return {1: 0.0015, 2: 0.0022, 3: 0.003, 7: 0.006}[horizon]


def _metric_row(
    model: str,
    coverage: str,
    horizon: int,
    predictions: list[tuple[int, float]],
) -> dict[str, Any]:
    if not predictions:
        return {
            "model": model,
            "coverage": coverage,
            "horizon": f"{horizon}D",
            "n": 0,
            "hit_rate": float("nan"),
            "avg_strategy_return": float("nan"),
            "avg_actual_return": float("nan"),
        }
    correct = sum((pred > 0 and actual > 0) or (pred < 0 and actual < 0) for pred, actual in predictions)
    strategy_returns = [pred * actual for pred, actual in predictions]
    actual_returns = [actual for _pred, actual in predictions]
    return {
        "model": model,
        "coverage": coverage,
        "horizon": f"{horizon}D",
        "n": len(predictions),
        "hit_rate": correct / len(predictions),
        "avg_strategy_return": _mean(strategy_returns),
        "median_strategy_return": _median(strategy_returns),
        "avg_actual_return": _mean(actual_returns),
        "median_actual_return": _median(actual_returns),
    }


def _score_current_row(
    current_row: pd.Series,
    frame: pd.DataFrame,
    horizon: int,
    season_train: pd.DataFrame,
    stable_train: pd.DataFrame,
    technical_train: pd.DataFrame,
) -> dict[str, float]:
    scores, _evidence = _score_current_row_with_evidence(
        current_row,
        frame,
        horizon,
        season_train,
        stable_train,
        technical_train,
    )
    return scores


def _score_current_row_with_evidence(
    current_row: pd.Series,
    frame: pd.DataFrame,
    horizon: int,
    season_train: pd.DataFrame,
    stable_train: pd.DataFrame,
    technical_train: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, CategoryEvidence]]:
    etf_train = frame.loc[
        frame["etf_Total"].notna() & frame[f"target_available_{horizon}d"]
    ].copy()
    evidence = {
        "seasonality": _seasonality_evidence(current_row, season_train, horizon),
        "etf_flow": _etf_evidence(current_row, etf_train, horizon),
        "stablecoins": _stablecoin_evidence(current_row, stable_train, horizon),
        "technicals": _technical_evidence(current_row, technical_train, horizon),
    }
    scores = {
        component: component_evidence.score for component, component_evidence in evidence.items()
    }
    combined, combined_quality = _combined_score_from_evidence(evidence, BASE_COMPONENT_WEIGHTS)
    scores["combined"] = combined
    scores["combined_evidence_quality"] = combined_quality
    return scores, evidence


def _combined_score_from_evidence(
    evidence: dict[str, CategoryEvidence],
    weights: dict[str, float],
) -> tuple[float, float]:
    numerator = 0.0
    denominator = 0.0
    total_base_weight = sum(weights.values())
    for component, weight in weights.items():
        component_evidence = evidence[component]
        adjusted_weight = weight * max(0.0, min(1.0, component_evidence.evidence_quality))
        if adjusted_weight <= 0:
            continue
        numerator += component_evidence.score * adjusted_weight
        denominator += adjusted_weight
    combined_score = numerator / denominator if denominator else 0.0
    combined_quality = denominator / total_base_weight if total_base_weight else 0.0
    return combined_score, max(0.0, min(1.0, combined_quality))


def format_percent(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value * 100:+.2f}%"


def format_billions(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value / 1_000_000_000:+.2f}B"
