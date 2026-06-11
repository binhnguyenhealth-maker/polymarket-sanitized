"""Shared research primitives for strategy simulation and evaluation."""
from __future__ import annotations

import math
import statistics
import time
from datetime import datetime
from typing import Any

from polybot.research.strategy_config import DecisionSnapshot, _t_cdf as _strategy_config_t_cdf

from polybot.costs import dynamic_taker_fee_rate

MAKER_FEE = 0.0
# Legacy fallback — use dynamic_taker_fee() for accurate costs
_LEGACY_TAKER_FEE = 0.018  # crypto at p=0.50: 0.072 * 0.25 = 1.8%
TICK_SIZE = 0.01


def dynamic_taker_fee(price: float) -> float:
    """Return the effective taker fee rate at *price* using the production model.

    Defaults to crypto lane (``Lane.FAST``).  The returned value is the
    multiplicative rate — the dollar fee per share is ``price * rate``.
    """
    return dynamic_taker_fee_rate(price, lane="fast")


# Keep backward-compatible name for external importers
TAKER_FEE = _LEGACY_TAKER_FEE


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def t_cdf(z: float, df: float) -> float:
    return _strategy_config_t_cdf(z, df)


def ewma_vol(returns: list[float], lambda_: float = 0.94) -> float:
    if not returns:
        return 0.001
    ewma_var = returns[0] ** 2
    for value in returns[1:]:
        ewma_var = lambda_ * ewma_var + (1.0 - lambda_) * value ** 2
    return max(math.sqrt(ewma_var), 1e-6)


def estimate_hurst(returns: list[float], min_n: int = 4) -> float:
    """Estimate Hurst exponent using the rescaled-range method."""
    n = len(returns)
    if n < min_n * 2:
        return 0.50

    log_rs: list[float] = []
    log_n: list[float] = []
    for size in range(min_n, n // 2 + 1):
        rs_values: list[float] = []
        for start in range(0, n - size + 1, size):
            chunk = returns[start:start + size]
            mean = sum(chunk) / len(chunk)
            cumdev: list[float] = []
            running = 0.0
            for value in chunk:
                running += value - mean
                cumdev.append(running)
            rescaled_range = max(cumdev) - min(cumdev)
            stdev = (sum((value - mean) ** 2 for value in chunk) / len(chunk)) ** 0.5
            if stdev > 0.0:
                rs_values.append(rescaled_range / stdev)
        if rs_values:
            avg_rs = sum(rs_values) / len(rs_values)
            if avg_rs > 0.0:
                log_rs.append(math.log(avg_rs))
                log_n.append(math.log(size))

    if len(log_rs) < 2:
        return 0.50

    n_pts = len(log_rs)
    mean_x = sum(log_n) / n_pts
    mean_y = sum(log_rs) / n_pts
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(log_n, log_rs))
    den = sum((x - mean_x) ** 2 for x in log_n)
    return num / den if den > 0.0 else 0.50


def _excess_kurtosis(returns: list[float]) -> float | None:
    if len(returns) < 4:
        return None
    mean_r = sum(returns) / len(returns)
    var_r = sum((value - mean_r) ** 2 for value in returns) / len(returns)
    if var_r <= 0.0:
        return None
    m4 = sum((value - mean_r) ** 4 for value in returns) / len(returns)
    return m4 / (var_r ** 2) - 3.0


def _five_second_closes(prices: list[list[float]], cutoff_ms: int) -> list[float]:
    truncated = [(p[0], p[1]) for p in prices if p[0] <= cutoff_ms]
    if not truncated:
        return []

    closes: list[float] = []
    bucket_start = truncated[0][0]
    bucket_price = truncated[0][1]
    for ts, price in truncated:
        if ts - bucket_start >= 5000:
            closes.append(bucket_price)
            bucket_start = ts
        bucket_price = price
    closes.append(bucket_price)
    return closes


def _rsi_from_prices(prices: list[list[float]], cutoff_ms: int, period: int = 14) -> float | None:
    closes = _five_second_closes(prices, cutoff_ms)
    if len(closes) < period + 1:
        return None

    changes = [closes[idx] - closes[idx - 1] for idx in range(1, len(closes))]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    for idx in range(period, len(changes)):
        avg_gain = ((avg_gain * (period - 1)) + gains[idx]) / period
        avg_loss = ((avg_loss * (period - 1)) + losses[idx]) / period

    if avg_loss <= 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _spread_compression_metrics(
    bids: list[list[float]],
    asks: list[list[float]],
    entry_ms: int,
    entry_spread: float | None,
) -> tuple[float | None, float | None]:
    """Return earliest paired spread and the compression ratio at entry."""
    if entry_spread is None or entry_spread <= 0:
        return None, None

    bid_by_ts = {int(b[0]): float(b[1]) for b in bids if b[0] <= entry_ms and b[1] > 0}
    ask_by_ts = {int(a[0]): float(a[1]) for a in asks if a[0] <= entry_ms and a[1] > 0}
    paired_ts = sorted(set(bid_by_ts) & set(ask_by_ts))
    if len(paired_ts) < 2:
        return None, None

    first_ts = paired_ts[0]
    first_spread = round((ask_by_ts[first_ts] - bid_by_ts[first_ts]) * 100, 1)
    if first_spread <= 0:
        return None, None
    return first_spread, round(entry_spread / first_spread, 4)


def compute_price_stats(
    prices: list[list[float]],
    duration_s: int = 300,
) -> dict[str, Any]:
    """Extract price statistics from tick data for a window.

    WARNING: Returns full-window statistics including post-entry data
    (px_close, px_high, px_low, px_range_bps, px_move_bps, window_end_ms).
    Do NOT pass these fields to strategy signal functions — use
    build_decision_snapshot() for decision-time-safe data only.
    """
    px_open = prices[0][1]
    px_close = prices[-1][1]
    px_high = max(p[1] for p in prices)
    px_low = min(p[1] for p in prices)
    px_range_bps = (px_high - px_low) / px_open * 10000 if px_open > 0 else 0
    px_move_bps = (px_close - px_open) / px_open * 10000 if px_open > 0 else 0

    five_sec_prices = []
    bucket_start = prices[0][0]
    bucket_price = prices[0][1]
    for tick in prices:
        ts_ms, price = tick[0], tick[1]
        if ts_ms - bucket_start >= 5000:
            five_sec_prices.append(bucket_price)
            bucket_start = ts_ms
            bucket_price = price
        else:
            bucket_price = price
    five_sec_prices.append(prices[-1][1])

    returns_5s = []
    for i in range(1, len(five_sec_prices)):
        if five_sec_prices[i - 1] > 0:
            returns_5s.append(
                (five_sec_prices[i] - five_sec_prices[i - 1]) / five_sec_prices[i - 1]
            )
    realized_vol = statistics.stdev(returns_5s) if len(returns_5s) >= 3 else 0.001

    window_start_ms = prices[0][0]
    price_at: dict[int, float] = {}
    for frac in (0.20, 0.40, 0.60, 0.80):
        mark_s = int(duration_s * frac)
        target_ms = window_start_ms + mark_s * 1000
        p = px_open
        for tick in prices:
            if tick[0] <= target_ms:
                p = tick[1]
            else:
                break
        price_at[mark_s] = p

    return {
        "px_open": px_open,
        "px_close": px_close,
        "px_high": px_high,
        "px_low": px_low,
        "px_range_bps": round(px_range_bps, 1),
        "px_move_bps": round(px_move_bps, 1),
        "realized_vol_5s": round(realized_vol, 6),
        "price_at": price_at,
        "window_start_ms": window_start_ms,
        "window_end_ms": prices[-1][0],
    }


def compute_fair_value(
    open_price: float,
    ref_price: float,
    sigma: float,
    seconds_remaining: float,
) -> float:
    """Analytical fair value: Phi((ref - open) / (sigma * sqrt(t)))."""
    horizon_scale = math.sqrt(max(seconds_remaining / 5.0, 1e-6))
    price_std = max(open_price * max(sigma, 1e-6) * horizon_scale, 1e-9)
    return normal_cdf((ref_price - open_price) / price_std)


def compute_fair_value_t(
    open_price: float,
    ref_price: float,
    sigma: float,
    seconds_remaining: float,
    df: float,
) -> float:
    """Analytical fair value using the Student-t CDF."""
    horizon_scale = math.sqrt(max(seconds_remaining / 5.0, 1e-6))
    price_std = max(open_price * max(sigma, 1e-6) * horizon_scale, 1e-9)
    return t_cdf((ref_price - open_price) / price_std, df)


def _aggregate_poly_trade_flow(
    trades: list[list[float]] | None,
    entry_ms: int,
    window_start_ms: int,
) -> dict[str, float | None]:
    """Aggregate Polymarket trade flow metrics from last_trade_price events.

    Each trade is [ts_ms, price, size_usdc, side_int] where side_int is
    1 (buy), -1 (sell), or 0 (unknown).

    Returns dict with keys matching DecisionSnapshot field names.

    Phase 1.1 defensive fix: some observations have ``polymarket_trades``
    set to ``None`` (recorder did not capture the trade stream for that
    window). Treat None the same as an empty list — return all-None
    results rather than raising.
    """
    result: dict[str, float | None] = {
        "poly_trades_per_min": None,
        "poly_avg_trade_size": None,
        "poly_buy_sell_imbalance": None,
        "poly_whale_buy_vol": None,
        "poly_whale_sell_vol": None,
        "poly_last_trade_price": None,
    }

    if trades is None:
        return result

    # Only use trades up to entry time
    filtered = [t for t in trades if t[0] <= entry_ms]
    if not filtered:
        return result

    n_trades = len(filtered)
    elapsed_ms = entry_ms - window_start_ms
    elapsed_min = max(elapsed_ms / 60_000.0, 0.0167)  # floor at 1 second

    sizes = [t[2] for t in filtered if t[2] > 0]
    buy_vol = sum(t[2] for t in filtered if t[3] > 0)
    sell_vol = sum(t[2] for t in filtered if t[3] < 0)
    total_vol = buy_vol + sell_vol

    result["poly_trades_per_min"] = round(n_trades / elapsed_min, 2)
    result["poly_avg_trade_size"] = round(sum(sizes) / len(sizes), 2) if sizes else None
    result["poly_buy_sell_imbalance"] = (
        round((buy_vol - sell_vol) / total_vol, 4) if total_vol > 0 else None
    )
    result["poly_last_trade_price"] = round(filtered[-1][1], 4) if filtered else None

    # Whale detection: trades > 5x median size
    if len(sizes) >= 5:
        sorted_sizes = sorted(sizes)
        median_size = sorted_sizes[len(sorted_sizes) // 2]
        whale_threshold = median_size * 5.0
        whale_buy = sum(t[2] for t in filtered if t[3] > 0 and t[2] > whale_threshold)
        whale_sell = sum(t[2] for t in filtered if t[3] < 0 and t[2] > whale_threshold)
        result["poly_whale_buy_vol"] = round(whale_buy, 2) if whale_buy > 0 else None
        result["poly_whale_sell_vol"] = round(whale_sell, 2) if whale_sell > 0 else None

    return result


def _compute_vpin(
    trades: list,
    entry_ms: int,
    bucket_count: int = 20,
    n_buckets: int = 10,
) -> float | None:
    """Volume-Synchronized Probability of Informed Trading.

    Groups trades into equal-count buckets, classifies buy/sell via
    is_buyer_maker flag, computes |buy - sell| / total per bucket.
    Returns rolling average over last n_buckets.
    """
    valid = []
    for t in trades:
        if len(t) >= 3 and t[0] <= entry_ms:
            valid.append(t)

    if len(valid) < bucket_count * n_buckets:
        return None

    bucket_size = max(len(valid) // n_buckets, 1)
    toxicity_scores = []

    for i in range(0, len(valid), bucket_size):
        bucket = valid[i:i + bucket_size]
        if not bucket:
            continue
        buy_count = sum(1 for t in bucket if not t[2])  # is_buyer_maker=False means buyer is taker (buy)
        sell_count = len(bucket) - buy_count
        total = len(bucket)
        toxicity = abs(buy_count - sell_count) / total
        toxicity_scores.append(toxicity)

    if len(toxicity_scores) < 3:
        return None

    recent = toxicity_scores[-n_buckets:] if len(toxicity_scores) >= n_buckets else toxicity_scores
    return round(sum(recent) / len(recent), 4)


def _compute_vwap_deviation(
    trades: list,
    entry_ms: int,
    px_at_entry: float | None = None,
) -> float | None:
    """Compute VWAP from Binance trades and return deviation of entry price.

    Returns (px_at_entry - vwap) / vwap * 10000 in bps.
    """
    if px_at_entry is None or px_at_entry <= 0:
        return None

    prices = [t[1] for t in trades if t[0] <= entry_ms and len(t) >= 2]
    if len(prices) < 10:
        return None

    vwap = sum(prices) / len(prices)  # Equal-weight (no qty available)
    if vwap <= 0:
        return None

    return round((px_at_entry - vwap) / vwap * 10000, 2)


def _compute_spread_velocity(
    bids: list,
    asks: list,
    entry_ms: int,
) -> float | None:
    """Compute rate of change of Polymarket spread via linear regression.

    Returns slope in cents/second. Negative = spread tightening.
    """
    bid_dict = {int(t[0]): t[1] for t in bids if t[0] <= entry_ms and t[1] > 0}
    ask_dict = {int(t[0]): t[1] for t in asks if t[0] <= entry_ms and t[1] > 0}

    spreads = []
    for ts in sorted(bid_dict.keys()):
        if ts in ask_dict:
            spread_c = (ask_dict[ts] - bid_dict[ts]) * 100  # in cents
            spreads.append((ts, spread_c))

    if len(spreads) < 5:
        return None

    ts_vals = [s[0] for s in spreads]
    if ts_vals[-1] == ts_vals[0]:
        return None

    t0 = spreads[0][0]
    xs = [(s[0] - t0) / 1000.0 for s in spreads]  # seconds from start
    ys = [s[1] for s in spreads]
    n = len(xs)

    x_mean = sum(xs) / n
    y_mean = sum(ys) / n

    cov_xy = sum((xs[i] - x_mean) * (ys[i] - y_mean) for i in range(n))
    var_x = sum((xs[i] - x_mean) ** 2 for i in range(n))

    if var_x < 1e-10:
        return None

    slope = cov_xy / var_x  # cents per second
    return round(slope, 6)


def _fallback_flow(obs: dict[str, Any], key: str) -> float | None:
    """Use pre-aggregated flow from summary parquet when tick-level flow is unavailable."""
    val = obs.get(key)
    if val is not None and not (isinstance(val, float) and math.isnan(val)):
        return round(float(val), 2)
    return None


def _book_fields_from_top_of_book(
    poly_bid: float | None,
    poly_ask: float | None,
    bid_depth: float | None,
    ask_depth: float | None,
    poly_mid: float | None,
) -> dict[str, float | None]:
    """Shared fallback: synthesize coarse `book_*` fields from top-of-book state.

    Used by both backtest (`build_decision_snapshot`) and live (`build_snapshot_from_buffer`)
    paths when the full orderbook ladder is unavailable. Prevents silent `None`
    values in live snapshots that differ from backtest snapshots for the same
    observation (Codex T5 finding).
    """
    out: dict[str, float | None] = {
        "book_bid_value": None,
        "book_ask_value": None,
        "book_imbalance_ratio": None,
        "book_weighted_mid": poly_mid,
        "book_n_bid_levels": None,
        "book_n_ask_levels": None,
        "book_whale_bid": None,
        "book_whale_ask": None,
    }
    if (
        poly_bid is None
        or poly_ask is None
        or bid_depth is None
        or ask_depth is None
    ):
        return out
    book_bid_value = round(poly_bid * bid_depth, 2)
    book_ask_value = round(poly_ask * ask_depth, 2)
    total_book_value = book_bid_value + book_ask_value
    out["book_bid_value"] = book_bid_value
    out["book_ask_value"] = book_ask_value
    if total_book_value > 0:
        out["book_imbalance_ratio"] = round(
            (book_bid_value - book_ask_value) / total_book_value,
            4,
        )
    out["book_n_bid_levels"] = 1
    out["book_n_ask_levels"] = 1
    out["book_whale_bid"] = round(bid_depth, 1)
    out["book_whale_ask"] = round(ask_depth, 1)
    return out


def build_decision_snapshot(
    obs: dict[str, Any],
    entry_time_s: int,
) -> DecisionSnapshot | None:
    """Build a sanitized, decision-time-safe snapshot from a raw observation."""
    prices = obs.get("binance_prices", [])
    if not prices:
        return None

    try:
        ws_dt = datetime.fromisoformat(obs["window_start"])
        ws_ms = int(ws_dt.timestamp() * 1000)
    except (ValueError, KeyError, AttributeError):
        return None

    entry_ms = ws_ms + entry_time_s * 1000

    # Parse ticks — handle both legacy [ts, price] and new [ts, price, is_buyer_maker]
    #
    # T1 fix (mirror of build_snapshot_from_buffer at ~line 650): px_open must
    # be the first tick AT-OR-AFTER window_start. Reject ts < ws_ms against
    # pre-window leakage in replay/offline inputs.
    prices_to_entry: list[tuple[float, float]] = []
    has_orderflow = False
    taker_buy_vol = 0.0
    taker_sell_vol = 0.0
    for tick in prices:
        ts = tick[0]
        px = tick[1]
        if ts < ws_ms:
            continue
        if ts > entry_ms:
            break
        prices_to_entry.append((ts, px))
        if len(tick) >= 3:
            has_orderflow = True
            is_buyer_maker = bool(tick[2])
            # Binance: is_buyer_maker=True means the buyer was the maker,
            # so the SELLER was the aggressor (sell-initiated trade).
            if is_buyer_maker:
                taker_sell_vol += px
            else:
                taker_buy_vol += px

    if len(prices_to_entry) < 3:
        return None

    px_open = prices_to_entry[0][1]
    px_at_entry = prices_to_entry[-1][1]
    px_high_to_entry = max(price for _, price in prices_to_entry)
    px_low_to_entry = min(price for _, price in prices_to_entry)
    px_range_bps_to_entry = (
        (px_high_to_entry - px_low_to_entry) / px_open * 10000.0 if px_open > 0 else 0.0
    )
    range_position_at_entry = None
    if px_high_to_entry > px_low_to_entry:
        range_position_at_entry = (px_at_entry - px_low_to_entry) / (px_high_to_entry - px_low_to_entry)

    five_sec_prices = []
    bucket_start = prices_to_entry[0][0]
    bucket_price = prices_to_entry[0][1]
    for ts, price in prices_to_entry:
        if ts - bucket_start >= 5000:
            five_sec_prices.append(bucket_price)
            bucket_start = ts
            bucket_price = price
        else:
            bucket_price = price
    five_sec_prices.append(prices_to_entry[-1][1])

    returns_5s = []
    for i in range(1, len(five_sec_prices)):
        if five_sec_prices[i - 1] > 0:
            returns_5s.append(
                (five_sec_prices[i] - five_sec_prices[i - 1]) / five_sec_prices[i - 1]
            )
    vol = statistics.stdev(returns_5s) if len(returns_5s) >= 3 else 0.001
    ewma = ewma_vol(returns_5s, 0.94)
    kurtosis = _excess_kurtosis(returns_5s)

    poly_bids = obs.get("polymarket_best_bid", [])
    poly_asks = obs.get("polymarket_best_ask", [])
    entry_bids = [b[1] for b in poly_bids if b[0] <= entry_ms and b[1] > 0]
    entry_asks = [a[1] for a in poly_asks if a[0] <= entry_ms and a[1] > 0]

    poly_bid = entry_bids[-1] if entry_bids else None
    poly_ask = entry_asks[-1] if entry_asks else None
    poly_spread = None
    poly_mid = None
    if poly_bid is not None and poly_ask is not None:
        poly_spread = round((poly_ask - poly_bid) * 100, 1)
        poly_mid = round((poly_bid + poly_ask) / 2.0, 4)
    spread_at_open_val, spread_compression = _spread_compression_metrics(
        poly_bids,
        poly_asks,
        entry_ms,
        poly_spread,
    )

    poly_bid_depths = obs.get("polymarket_bid_depth", [])
    poly_ask_depths = obs.get("polymarket_ask_depth", [])
    entry_bid_depths = [d[1] for d in poly_bid_depths if d[0] <= entry_ms and d[1] > 0]
    entry_ask_depths = [d[1] for d in poly_ask_depths if d[0] <= entry_ms and d[1] > 0]
    bid_depth = entry_bid_depths[-1] if entry_bid_depths else None
    ask_depth = entry_ask_depths[-1] if entry_ask_depths else None
    depth_imbalance = None
    if bid_depth is not None and ask_depth is not None and (bid_depth + ask_depth) > 0:
        depth_imbalance = round((bid_depth - ask_depth) / (bid_depth + ask_depth), 4)

    # Historical/live JSONL observations only retain top-of-book depth, not the full
    # live orderbook ladder. Populate coarse book fields from that top-of-book state so
    # orderbook-confirmed lanes can still be replayed on archived observations.
    _book = _book_fields_from_top_of_book(poly_bid, poly_ask, bid_depth, ask_depth, poly_mid)
    book_bid_value = _book["book_bid_value"]
    book_ask_value = _book["book_ask_value"]
    book_imbalance_ratio = _book["book_imbalance_ratio"]
    book_weighted_mid = _book["book_weighted_mid"]
    book_n_bid_levels = _book["book_n_bid_levels"]
    book_n_ask_levels = _book["book_n_ask_levels"]
    book_whale_bid = _book["book_whale_bid"]
    book_whale_ask = _book["book_whale_ask"]

    chainlink_prices = obs.get("chainlink_prices", [])
    chainlink_open = chainlink_prices[0][1] if chainlink_prices else None
    midpoint_ms = ws_ms + int(entry_time_s * 500)
    rsi_at_entry = _rsi_from_prices(prices, entry_ms)
    rsi_at_midpoint = _rsi_from_prices(prices, midpoint_ms)

    # Polymarket native trade flow (from last_trade_price WS events)
    poly_trades = obs.get("polymarket_trades", [])
    ptf = _aggregate_poly_trade_flow(poly_trades, entry_ms, ws_ms)

    # Advanced signal computations (backtest path)
    vpin_val = _compute_vpin(prices, entry_ms)
    vwap_dev = _compute_vwap_deviation(prices, entry_ms, px_at_entry=px_at_entry)
    spread_vel = _compute_spread_velocity(poly_bids, poly_asks, entry_ms)

    return DecisionSnapshot(
        asset=obs.get("asset", "btc"),
        duration_minutes=obs.get("duration_minutes", 5),
        window_start_ms=ws_ms,
        px_open=px_open,
        px_at_entry=px_at_entry,
        n_binance_ticks_to_entry=len(prices_to_entry),
        realized_vol_to_entry=vol,
        poly_bid_at_entry=poly_bid,
        poly_ask_at_entry=poly_ask,
        poly_spread_cents=poly_spread,
        chainlink_open=chainlink_open,
        entry_time_s=entry_time_s,
        excess_kurtosis_to_entry=kurtosis,
        ewma_vol_to_entry=ewma,
        poly_mid_at_entry=poly_mid,
        bid_depth_at_entry=bid_depth,
        ask_depth_at_entry=ask_depth,
        depth_imbalance_at_entry=depth_imbalance,
        px_high_to_entry=px_high_to_entry,
        px_low_to_entry=px_low_to_entry,
        px_range_bps_to_entry=round(px_range_bps_to_entry, 1),
        range_position_at_entry=(
            round(range_position_at_entry, 4) if range_position_at_entry is not None else None
        ),
        rsi_at_entry=round(rsi_at_entry, 2) if rsi_at_entry is not None else None,
        rsi_at_midpoint=round(rsi_at_midpoint, 2) if rsi_at_midpoint is not None else None,
        taker_buy_vol=round(taker_buy_vol, 2) if has_orderflow else _fallback_flow(obs, "taker_buy_vol"),
        taker_sell_vol=round(taker_sell_vol, 2) if has_orderflow else _fallback_flow(obs, "taker_sell_vol"),
        spread_at_open=spread_at_open_val,
        spread_compression_rate=spread_compression,
        book_bid_value=book_bid_value,
        book_ask_value=book_ask_value,
        book_imbalance_ratio=book_imbalance_ratio,
        book_weighted_mid=book_weighted_mid,
        book_n_bid_levels=book_n_bid_levels,
        book_n_ask_levels=book_n_ask_levels,
        book_whale_bid=book_whale_bid,
        book_whale_ask=book_whale_ask,
        poly_trades_per_min=ptf["poly_trades_per_min"],
        poly_avg_trade_size=ptf["poly_avg_trade_size"],
        poly_buy_sell_imbalance=ptf["poly_buy_sell_imbalance"],
        poly_whale_buy_vol=ptf["poly_whale_buy_vol"],
        poly_whale_sell_vol=ptf["poly_whale_sell_vol"],
        poly_last_trade_price=ptf["poly_last_trade_price"],
        vpin=vpin_val,
        spread_velocity_cps=spread_vel,
        vwap_deviation_bps=vwap_dev,
    )


def build_snapshot_from_buffer(
    buf: Any,
    market: Any,
    entry_time_s: int,
    *,
    derivatives: dict | None = None,
) -> DecisionSnapshot | None:
    """Build a DecisionSnapshot directly from a live WindowBuffer + MarketInfo.

    Same truncation logic as build_decision_snapshot but reads from buffer
    lists instead of observation dict. Avoids serialization and avoids
    computing resolution (future information).
    """
    prices = buf.binance_trades
    if not prices:
        return None

    ws_ms = int(market.window_start.timestamp() * 1000)
    entry_ms = ws_ms + entry_time_s * 1000

    # Parse ticks — handle both legacy [ts, price] and new [ts, price, is_buyer_maker]
    #
    # T1 fix (coordination/claude_t1_journal_fix_plan_2026-04-19.md site C):
    # px_open must be the first tick AT-OR-AFTER window_start, not the first
    # tick the buffer happened to see. Reject ticks with ts < ws_ms to defend
    # against pre-window leakage (a late-reconnect can leave stale ticks in
    # the buffer whose timestamps precede window_start).
    prices_to_entry: list[tuple[float, float]] = []
    has_orderflow = False
    taker_buy_vol = 0.0
    taker_sell_vol = 0.0
    for tick in prices:
        ts = tick[0]
        px = tick[1]
        if ts < ws_ms:
            continue
        if ts > entry_ms:
            break
        prices_to_entry.append((ts, px))
        if len(tick) >= 3:
            has_orderflow = True
            is_buyer_maker = bool(tick[2])
            # Binance: is_buyer_maker=True means the buyer was the maker,
            # so the SELLER was the aggressor (sell-initiated trade).
            if is_buyer_maker:
                taker_sell_vol += px
            else:
                taker_buy_vol += px

    if len(prices_to_entry) < 3:
        return None

    px_open = prices_to_entry[0][1]
    px_at_entry = prices_to_entry[-1][1]
    px_high_to_entry = max(price for _, price in prices_to_entry)
    px_low_to_entry = min(price for _, price in prices_to_entry)
    px_range_bps_to_entry = (
        (px_high_to_entry - px_low_to_entry) / px_open * 10000.0 if px_open > 0 else 0.0
    )
    range_position_at_entry = None
    if px_high_to_entry > px_low_to_entry:
        range_position_at_entry = (px_at_entry - px_low_to_entry) / (px_high_to_entry - px_low_to_entry)

    # 5-second realized vol (only to entry)
    five_sec_prices = []
    bucket_start = prices_to_entry[0][0]
    bucket_price = prices_to_entry[0][1]
    for ts, price in prices_to_entry:
        if ts - bucket_start >= 5000:
            five_sec_prices.append(bucket_price)
            bucket_start = ts
            bucket_price = price
        else:
            bucket_price = price
    five_sec_prices.append(prices_to_entry[-1][1])

    returns_5s = []
    for i in range(1, len(five_sec_prices)):
        if five_sec_prices[i - 1] > 0:
            returns_5s.append(
                (five_sec_prices[i] - five_sec_prices[i - 1]) / five_sec_prices[i - 1]
            )
    vol = statistics.stdev(returns_5s) if len(returns_5s) >= 3 else 0.001
    ewma = ewma_vol(returns_5s, 0.94)
    kurtosis = _excess_kurtosis(returns_5s)

    # Polymarket at entry
    entry_bids = [b[1] for b in buf.polymarket_best_bid if b[0] <= entry_ms and b[1] > 0]
    entry_asks = [a[1] for a in buf.polymarket_best_ask if a[0] <= entry_ms and a[1] > 0]

    poly_bid = entry_bids[-1] if entry_bids else None
    poly_ask = entry_asks[-1] if entry_asks else None
    poly_spread = None
    poly_mid = None
    if poly_bid is not None and poly_ask is not None:
        poly_spread = round((poly_ask - poly_bid) * 100, 1)
        poly_mid = round((poly_bid + poly_ask) / 2.0, 4)
    spread_at_open_val, spread_compression = _spread_compression_metrics(
        buf.polymarket_best_bid,
        buf.polymarket_best_ask,
        entry_ms,
        poly_spread,
    )

    entry_bid_depths = [d[1] for d in buf.polymarket_bid_depth if d[0] <= entry_ms and d[1] > 0]
    entry_ask_depths = [d[1] for d in buf.polymarket_ask_depth if d[0] <= entry_ms and d[1] > 0]
    bid_depth = entry_bid_depths[-1] if entry_bid_depths else None
    ask_depth = entry_ask_depths[-1] if entry_ask_depths else None
    depth_imbalance = None
    if bid_depth is not None and ask_depth is not None and (bid_depth + ask_depth) > 0:
        depth_imbalance = round((bid_depth - ask_depth) / (bid_depth + ask_depth), 4)

    chainlink_open = buf.chainlink_prices[0][1] if buf.chainlink_prices else None
    midpoint_ms = ws_ms + int(entry_time_s * 500)
    rsi_at_entry = _rsi_from_prices(prices, entry_ms)
    rsi_at_midpoint = _rsi_from_prices(prices, midpoint_ms)

    # Full orderbook features (live only when fresh ladder available;
    # otherwise fall back to top-of-book synthesis to stay equivalent with
    # `build_decision_snapshot` — Codex T5 fix).
    book_bid_value = None
    book_ask_value = None
    book_imbalance_ratio = None
    book_weighted_mid = None
    book_n_bid_levels = None
    book_n_ask_levels = None
    book_whale_bid = None
    book_whale_ask = None

    live_bids = getattr(buf, "live_book_bids", [])
    live_asks = getattr(buf, "live_book_asks", [])
    book_age_ms = int(time.time() * 1000) - getattr(buf, "live_book_ts_ms", 0)

    if live_bids and live_asks and book_age_ms < 10_000:
        # Total value on each side (price * size)
        book_bid_value = round(sum(p * s for p, s in live_bids), 2)
        book_ask_value = round(sum(p * s for p, s in live_asks), 2)
        total_val = book_bid_value + book_ask_value
        if total_val > 0:
            book_imbalance_ratio = round((book_bid_value - book_ask_value) / total_val, 4)

        # Size-weighted midpoint
        total_size = sum(s for _, s in live_bids) + sum(s for _, s in live_asks)
        if total_size > 0:
            weighted_sum = sum(p * s for p, s in live_bids) + sum(p * s for p, s in live_asks)
            book_weighted_mid = round(weighted_sum / total_size, 4)

        book_n_bid_levels = len(live_bids)
        book_n_ask_levels = len(live_asks)

        # Whale detection (largest single level)
        book_whale_bid = round(max(s for _, s in live_bids), 1) if live_bids else None
        book_whale_ask = round(max(s for _, s in live_asks), 1) if live_asks else None
    else:
        # Full ladder missing or stale — synthesize from top-of-book so live
        # snapshots match backtest snapshots for the same observation. Without
        # this fallback, `book_imbalance_ratio` is silently None in ~68% of
        # live decisions (Codex T5), causing `CandleSniperConfig` voter to
        # emit a silent 0.0 and diverge from backtest.
        _book = _book_fields_from_top_of_book(
            poly_bid, poly_ask, bid_depth, ask_depth, poly_mid,
        )
        book_bid_value = _book["book_bid_value"]
        book_ask_value = _book["book_ask_value"]
        book_imbalance_ratio = _book["book_imbalance_ratio"]
        book_weighted_mid = _book["book_weighted_mid"]
        book_n_bid_levels = _book["book_n_bid_levels"]
        book_n_ask_levels = _book["book_n_ask_levels"]
        book_whale_bid = _book["book_whale_bid"]
        book_whale_ask = _book["book_whale_ask"]

    # Polymarket native trade flow (from live last_trade_price events)
    poly_trades_raw = getattr(buf, "polymarket_trades", [])
    ptf = _aggregate_poly_trade_flow(poly_trades_raw, entry_ms, ws_ms)

    # Advanced signal computations
    vpin_val = _compute_vpin(buf.binance_trades, entry_ms)
    vwap_dev = _compute_vwap_deviation(buf.binance_trades, entry_ms, px_at_entry=px_at_entry)
    spread_vel = _compute_spread_velocity(
        buf.polymarket_best_bid if hasattr(buf, 'polymarket_best_bid') else [],
        buf.polymarket_best_ask if hasattr(buf, 'polymarket_best_ask') else [],
        entry_ms,
    )

    # Derivatives data (live pipeline only — from DerivativesDataFetcher)
    d = derivatives or {}
    return DecisionSnapshot(
        asset=market.asset,
        duration_minutes=market.duration_minutes,
        window_start_ms=ws_ms,
        px_open=px_open,
        px_at_entry=px_at_entry,
        n_binance_ticks_to_entry=len(prices_to_entry),
        realized_vol_to_entry=vol,
        poly_bid_at_entry=poly_bid,
        poly_ask_at_entry=poly_ask,
        poly_spread_cents=poly_spread,
        chainlink_open=chainlink_open,
        entry_time_s=entry_time_s,
        excess_kurtosis_to_entry=kurtosis,
        ewma_vol_to_entry=ewma,
        poly_mid_at_entry=poly_mid,
        bid_depth_at_entry=bid_depth,
        ask_depth_at_entry=ask_depth,
        depth_imbalance_at_entry=depth_imbalance,
        px_high_to_entry=px_high_to_entry,
        px_low_to_entry=px_low_to_entry,
        px_range_bps_to_entry=round(px_range_bps_to_entry, 1),
        range_position_at_entry=(
            round(range_position_at_entry, 4) if range_position_at_entry is not None else None
        ),
        rsi_at_entry=round(rsi_at_entry, 2) if rsi_at_entry is not None else None,
        rsi_at_midpoint=round(rsi_at_midpoint, 2) if rsi_at_midpoint is not None else None,
        taker_buy_vol=round(taker_buy_vol, 2) if has_orderflow else None,
        taker_sell_vol=round(taker_sell_vol, 2) if has_orderflow else None,
        spread_at_open=spread_at_open_val,
        spread_compression_rate=spread_compression,
        book_bid_value=book_bid_value,
        book_ask_value=book_ask_value,
        book_imbalance_ratio=book_imbalance_ratio,
        book_weighted_mid=book_weighted_mid,
        book_n_bid_levels=book_n_bid_levels,
        book_n_ask_levels=book_n_ask_levels,
        book_whale_bid=book_whale_bid,
        book_whale_ask=book_whale_ask,
        poly_trades_per_min=ptf["poly_trades_per_min"],
        poly_avg_trade_size=ptf["poly_avg_trade_size"],
        poly_buy_sell_imbalance=ptf["poly_buy_sell_imbalance"],
        poly_whale_buy_vol=ptf["poly_whale_buy_vol"],
        poly_whale_sell_vol=ptf["poly_whale_sell_vol"],
        poly_last_trade_price=ptf["poly_last_trade_price"],
        funding_rate=d.get("funding_rate"),
        open_interest_usd=d.get("open_interest_usd"),
        oi_delta_5m_pct=d.get("oi_delta_5m_pct"),
        taker_buy_sell_ratio=d.get("taker_buy_sell_ratio"),
        global_long_ratio=d.get("global_long_ratio"),
        top_trader_position_long_ratio=d.get("top_trader_position_long_ratio"),
        coinbase_premium_bps=d.get("coinbase_premium_bps"),
        kraken_premium_bps=d.get("kraken_premium_bps"),
        liq_long_volume_5m=d.get("liq_long_volume_5m"),
        liq_short_volume_5m=d.get("liq_short_volume_5m"),
        fear_greed_index=d.get("fear_greed_index"),
        vpin=vpin_val,
        spread_velocity_cps=spread_vel,
        vwap_deviation_bps=vwap_dev,
        futures_basis_bps=d.get("futures_basis_bps"),
        cross_asset_breadth=d.get("cross_asset_breadth"),
        deribit_dvol=d.get("deribit_dvol"),
        deribit_put_call_skew=d.get("deribit_put_call_skew"),
        ibit_gex=d.get("ibit_gex"),
        liq_proximity_pct=d.get("liq_proximity_pct"),
        mempool_tx_count=d.get("mempool_tx_count"),
        mempool_fee_rate=d.get("mempool_fee_rate"),
        oi_acceleration=d.get("oi_acceleration"),
        deribit_term_slope=d.get("deribit_term_slope") if d else None,
        deribit_max_pain_strike=d.get("deribit_max_pain_strike") if d else None,
        deribit_max_pain_dist_pct=d.get("deribit_max_pain_dist_pct") if d else None,
        deribit_skew_accel=d.get("deribit_skew_accel") if d else None,
        deribit_call_wall_dist_pct=d.get("deribit_call_wall_dist_pct") if d else None,
        deribit_put_wall_dist_pct=d.get("deribit_put_wall_dist_pct") if d else None,
        deribit_wall_asymmetry=d.get("deribit_wall_asymmetry") if d else None,
        deribit_dvol_zscore=d.get("deribit_dvol_zscore") if d else None,
        deribit_term_slope_zscore=d.get("deribit_term_slope_zscore") if d else None,
        deribit_skew_zscore=d.get("deribit_skew_zscore") if d else None,
        deribit_last_update_ts=d.get("deribit_last_update_ts") if d else None,
    )


__all__ = [
    "MAKER_FEE",
    "TAKER_FEE",
    "_LEGACY_TAKER_FEE",
    "TICK_SIZE",
    "dynamic_taker_fee",
    "normal_cdf",
    "t_cdf",
    "ewma_vol",
    "estimate_hurst",
    "compute_price_stats",
    "compute_fair_value",
    "compute_fair_value_t",
    "build_decision_snapshot",
    "build_snapshot_from_buffer",
    "_rsi_from_prices",
]
