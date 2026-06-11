"""Phase 0 data recorder for 5-minute BTC Up/Down markets.

Passively observes Binance, Polymarket, and (optionally) Chainlink price feeds
and records tick-level data for every 5-minute window. No orders are placed.

Usage:
    PYTHONPATH=src python3 -m polybot research-capture --profile btc5m
"""
from __future__ import annotations

import asyncio
import gzip
import json
import logging
import re
import time
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from polybot.adapters.ws import (
    BestBidAskEvent,
    BookEvent,
    BookLevel,
    LastTradePriceEvent,
    MarketStreamEvent,
    PolymarketMarketWebSocket,
    PriceChangeEvent,
)
from polybot.utils import utcnow as _utcnow

logger = logging.getLogger(__name__)

GAMMA_API_BASE = "https://gamma-api.polymarket.com"
BINANCE_TRADE_WS = "wss://stream.binance.com:9443/ws/btcusdt@trade"
BINANCE_DEPTH_WS = "wss://stream.binance.com:9443/ws/btcusdt@depth@100ms"
MARKET_DISCOVERY_INTERVAL = 300  # 5 minutes
GAP_THRESHOLD_SECONDS = 5.0
RECORDER_STATUS_PATH = Path("data/recorder_status.json")


def _ms_now() -> int:
    return int(time.time() * 1000)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Tick:
    source: str  # "binance_trade", "binance_depth", "polymarket", "chainlink"
    ts_ms: int
    data: dict[str, Any]


@dataclass(slots=True)
class WindowObservation:
    window_id: str
    window_start: str  # ISO format
    window_end: str

    binance_prices: list[list[float]]  # [[ts_ms, price], ...]
    chainlink_prices: list[list[float]]
    polymarket_mid: list[list[float]]
    polymarket_best_bid: list[list[float]]
    polymarket_best_ask: list[list[float]]
    polymarket_bid_depth: list[list[float]]
    polymarket_ask_depth: list[list[float]]

    resolution: str  # "UP" or "DOWN"
    chainlink_open: float | None
    chainlink_close: float | None

    # Defaults below — all fields with defaults must come after non-defaults
    asset: str = "btc"
    duration_minutes: int = 5

    binance_lead_ms: float | None = None
    chainlink_binance_basis_bps: float | None = None
    avg_spread_cents: float | None = None
    avg_bid_depth_shares: float | None = None
    avg_ask_depth_shares: float | None = None
    fill_simulation_pnl: float | None = None

    n_binance_ticks: int = 0
    n_polymarket_ticks: int = 0
    n_chainlink_ticks: int = 0
    late_discovery: bool = False  # True if first tick arrived >30s after window start

    # Polymarket native trade flow — from last_trade_price WS events
    # [[ts_ms, price, size_usdc, side_int], ...] where side_int: 1=buy, -1=sell, 0=unknown
    polymarket_trades: list[list[float]] | None = None


@dataclass(slots=True)
class MarketInfo:
    """Discovered crypto Up/Down market."""
    market_id: str
    condition_id: str
    slug: str
    yes_token_id: str
    no_token_id: str
    window_start: datetime
    window_end: datetime
    asset: str = "btc"           # btc, eth, sol, bnb, ...
    duration_minutes: int = 5    # 5 or 15
    resolution_source: str = ""


# ---------------------------------------------------------------------------
# Window tick buffer
# ---------------------------------------------------------------------------

class WindowBuffer:
    """Collects ticks for a single 5-minute window."""

    def __init__(self, market: MarketInfo) -> None:
        self.market = market
        self.binance_trades: list[list[float]] = []
        self.binance_depth: list[dict[str, Any]] = []
        self.polymarket_mid: list[list[float]] = []
        self.polymarket_best_bid: list[list[float]] = []
        self.polymarket_best_ask: list[list[float]] = []
        self.polymarket_bid_depth: list[list[float]] = []
        self.polymarket_ask_depth: list[list[float]] = []
        self.chainlink_prices: list[list[float]] = []
        self.raw_ticks: list[Tick] = []
        self._binance_open: float | None = None
        # Skip raw tick recording for long windows to prevent OOM
        # (daily windows accumulate ~1GB of raw ticks per asset)
        self._record_raw_ticks = market.duration_minutes <= 15
        # Live full orderbook state — updated on every WS book/price_change event.
        # Used by the paper engine for walk-the-book fill simulation.
        # Format: sorted list of (price, size) tuples.
        self.live_book_bids: list[tuple[float, float]] = []
        self.live_book_asks: list[tuple[float, float]] = []
        self.live_book_ts_ms: int = 0
        # Polymarket native trade flow — from last_trade_price WS events.
        # Each entry: [ts_ms, price, size_usdc, side_int]
        # side_int: 1 = buy, -1 = sell, 0 = unknown
        self.polymarket_trades: list[list[float]] = []

    def add_binance_trade(self, ts_ms: int, price: float, qty: float,
                          *, is_buyer_maker: bool | None = None) -> None:
        if self._binance_open is None:
            self._binance_open = price
        if is_buyer_maker is not None:
            self.binance_trades.append([ts_ms, price, int(is_buyer_maker)])
        else:
            self.binance_trades.append([ts_ms, price])
        if self._record_raw_ticks:
            self.raw_ticks.append(Tick("binance_trade", ts_ms, {"price": price, "qty": qty}))

    def add_binance_depth(self, ts_ms: int, best_bid: float, best_ask: float,
                          bid_depth: float, ask_depth: float) -> None:
        self.binance_depth.append({
            "ts_ms": ts_ms, "best_bid": best_bid, "best_ask": best_ask,
            "bid_depth": bid_depth, "ask_depth": ask_depth,
        })
        if self._record_raw_ticks:
            self.raw_ticks.append(Tick("binance_depth", ts_ms, {
                "best_bid": best_bid, "best_ask": best_ask,
                "bid_depth": bid_depth, "ask_depth": ask_depth,
            }))

    def add_polymarket_update(self, ts_ms: int, best_bid: float, best_ask: float,
                              bid_depth: float, ask_depth: float) -> None:
        mid = (best_bid + best_ask) / 2 if best_bid > 0 and best_ask > 0 else 0.0
        self.polymarket_mid.append([ts_ms, mid])
        self.polymarket_best_bid.append([ts_ms, best_bid])
        self.polymarket_best_ask.append([ts_ms, best_ask])
        self.polymarket_bid_depth.append([ts_ms, bid_depth])
        self.polymarket_ask_depth.append([ts_ms, ask_depth])
        if self._record_raw_ticks:
            self.raw_ticks.append(Tick("polymarket", ts_ms, {
                "best_bid": best_bid, "best_ask": best_ask,
                "bid_depth": bid_depth, "ask_depth": ask_depth,
            }))

    def add_polymarket_trade(self, ts_ms: int, price: float, size: float, side: str) -> None:
        """Record a Polymarket last_trade_price event."""
        side_int = 1 if side.upper() == "BUY" else (-1 if side.upper() == "SELL" else 0)
        # size from Polymarket is in shares; approximate USDC value = price * size
        size_usdc = price * size if price > 0 and size > 0 else size
        self.polymarket_trades.append([ts_ms, price, size_usdc, side_int])

    def set_live_book(self, ts_ms: int, bids: dict[float, float], asks: dict[float, float]) -> None:
        """Store the full orderbook state for walk-the-book fill simulation."""
        self.live_book_bids = sorted(
            [(p, s) for p, s in bids.items() if p > 0 and s > 0],
            key=lambda x: x[0], reverse=True,  # highest bid first
        )
        self.live_book_asks = sorted(
            [(p, s) for p, s in asks.items() if p > 0 and s > 0],
            key=lambda x: x[0],  # lowest ask first
        )
        self.live_book_ts_ms = ts_ms

    def add_chainlink_price(self, ts_ms: int, price: float) -> None:
        self.chainlink_prices.append([ts_ms, price])
        if self._record_raw_ticks:
            self.raw_ticks.append(Tick("chainlink", ts_ms, {"price": price}))

    def has_required_resolution_data(self) -> bool:
        """Binance is the primary resolution source for all window types.

        On-chain Chainlink Data Feeds are too stale for 5m/15m windows
        (updates ~hourly, 78% of windows get stale data). Polymarket
        actually settles via Chainlink Data Streams (off-chain, low-latency)
        which we don't have access to. Binance matches Polymarket resolution
        in 100% of examined cases.

        Chainlink data is kept for reference/comparison but NOT used for resolution.
        """
        return bool(self.binance_trades)

    def finalize(self) -> WindowObservation:
        """Assemble into a WindowObservation.

        Resolution follows the v2 canonical semantics documented in
        ``scripts/fetch_binance_klines.py::build_binance_window_parquet``
        (and in ``coordination/claude_t1_journal_fix_plan_2026-04-19.md``):

          - ``binance_open``  = first Binance tick AT-OR-AFTER ``window_start``
          - ``binance_close`` = last Binance tick AT-OR-BEFORE ``window_end``
          - ``resolution``    = "UP" iff ``binance_close > binance_open`` (strict);
                                flat windows resolve DOWN. "UNKNOWN" if either
                                endpoint cannot be established in-window, or if
                                the first in-window tick arrived > 30 s after
                                ``window_start`` (late_discovery safety).

        Divergence from the v2 kline endpoint: v2 anchors to exchange-reported
        1 m kline open/close timestamps; we only have aggTrade ticks, so the
        first in-window tick can land 0-500 ms after the true minute boundary.
        That residual is well inside Polymarket's UP/DOWN resolution tolerance.
        """
        window_start_ms = int(self.market.window_start.timestamp() * 1000)
        window_end_ms = int(self.market.window_end.timestamp() * 1000)

        # --- binance_open: first tick AT-OR-AFTER window_start ---
        binance_open: float | None = None
        first_in_window_ts_ms: int | None = None
        for t in self.binance_trades:
            if t[0] >= window_start_ms:
                binance_open = t[1]
                first_in_window_ts_ms = t[0]
                break

        # Late-discovery safety: > 30 s after window_start still emits UNKNOWN
        # (unchanged from prior behavior; the prior implementation only caught
        # this when the first-EVER tick was late; we now catch it on the first
        # in-window tick, which is stricter when there's pre-window leakage).
        late_discovery = (
            binance_open is None
            or (first_in_window_ts_ms is not None
                and first_in_window_ts_ms - window_start_ms > 30_000)
        )

        # --- binance_close: last tick AT-OR-BEFORE window_end ---
        binance_close: float | None = None
        for t in reversed(self.binance_trades):
            if t[0] <= window_end_ms:
                binance_close = t[1]
                break

        # --- resolution: v2 strict `>` convention ---
        if binance_open is None or binance_close is None:
            resolution = "UNKNOWN"
        elif late_discovery:
            resolution = "UNKNOWN"
        else:
            resolution = "UP" if binance_close > binance_open else "DOWN"

        if late_discovery and binance_open is not None:
            logger.warning(
                "Window %s: late discovery — first in-window tick >30s after "
                "window start, Binance resolution unreliable",
                self.market.slug,
            )

        spreads = []
        for bid_entry, ask_entry in zip(self.polymarket_best_bid, self.polymarket_best_ask):
            bid_val, ask_val = bid_entry[1], ask_entry[1]
            if bid_val > 0 and ask_val > 0:
                spreads.append((ask_val - bid_val) * 100)  # cents

        bid_depths = [d[1] for d in self.polymarket_bid_depth if d[1] > 0]
        ask_depths = [d[1] for d in self.polymarket_ask_depth if d[1] > 0]

        chainlink_open = self.chainlink_prices[0][1] if self.chainlink_prices else None
        chainlink_close = self.chainlink_prices[-1][1] if self.chainlink_prices else None

        return WindowObservation(
            window_id=self.market.slug,
            window_start=self.market.window_start.isoformat(),
            window_end=self.market.window_end.isoformat(),
            binance_prices=self.binance_trades,
            chainlink_prices=self.chainlink_prices,
            polymarket_mid=self.polymarket_mid,
            polymarket_best_bid=self.polymarket_best_bid,
            polymarket_best_ask=self.polymarket_best_ask,
            polymarket_bid_depth=self.polymarket_bid_depth,
            polymarket_ask_depth=self.polymarket_ask_depth,
            resolution=resolution,
            chainlink_open=chainlink_open,
            chainlink_close=chainlink_close,
            asset=self.market.asset,
            duration_minutes=self.market.duration_minutes,
            avg_spread_cents=sum(spreads) / len(spreads) if spreads else None,
            avg_bid_depth_shares=sum(bid_depths) / len(bid_depths) if bid_depths else None,
            avg_ask_depth_shares=sum(ask_depths) / len(ask_depths) if ask_depths else None,
            n_binance_ticks=len(self.binance_trades),
            n_polymarket_ticks=len(self.polymarket_mid),
            n_chainlink_ticks=len(self.chainlink_prices),
            late_discovery=late_discovery,
            polymarket_trades=self.polymarket_trades if self.polymarket_trades else None,
        )


def _book_state_from_levels(levels: list[BookLevel] | tuple[BookLevel, ...]) -> dict[float, float]:
    return {
        level.price: level.size
        for level in levels
        if level.price > 0 and level.size > 0
    }


def _book_metrics_from_state(
    bids: dict[float, float],
    asks: dict[float, float],
) -> tuple[float, float, float, float]:
    sorted_bids = sorted(
        ((price, size) for price, size in bids.items() if price > 0 and size > 0),
        key=lambda item: item[0],
        reverse=True,
    )
    sorted_asks = sorted(
        ((price, size) for price, size in asks.items() if price > 0 and size > 0),
        key=lambda item: item[0],
    )
    best_bid = sorted_bids[0][0] if sorted_bids else 0.0
    best_ask = sorted_asks[0][0] if sorted_asks else 0.0
    bid_depth = sum(size for _, size in sorted_bids[:5])
    ask_depth = sum(size for _, size in sorted_asks[:5])
    return best_bid, best_ask, bid_depth, ask_depth


def _apply_price_changes_to_book(
    bids: dict[float, float],
    asks: dict[float, float],
    event: PriceChangeEvent,
    *,
    asset_id: str,
) -> tuple[float, float, float, float] | None:
    hinted_best_bid: float | None = None
    hinted_best_ask: float | None = None
    touched = False

    for change in event.changes:
        if change.asset_id != asset_id or change.price <= 0:
            continue
        side = change.side.upper()
        book = bids if side == "BUY" else asks if side == "SELL" else None
        if book is None:
            continue
        touched = True
        hinted_best_bid = change.best_bid
        hinted_best_ask = change.best_ask
        if change.size <= 0:
            book.pop(change.price, None)
        else:
            book[change.price] = change.size

    if not touched:
        return None

    best_bid, best_ask, bid_depth, ask_depth = _book_metrics_from_state(bids, asks)
    if hinted_best_bid is not None:
        best_bid = hinted_best_bid
    if hinted_best_ask is not None:
        best_ask = hinted_best_ask
    return best_bid, best_ask, bid_depth, ask_depth


# ---------------------------------------------------------------------------
# Market discovery
# ---------------------------------------------------------------------------

# All 6 Polymarket crypto assets with Up/Down markets
ALL_ASSETS = ["btc", "eth", "sol", "bnb", "doge", "xrp"]

# Market profiles: (asset, slug_prefix, duration_minutes, alignment_seconds)
MARKET_PROFILES: list[tuple[str, str, int, int]] = [
    (asset, f"{asset}-updown-{dur}m", dur, dur * 60)
    for asset in ALL_ASSETS
    for dur in (5, 15)
] + [
    # 1H crypto Up/Down — same mechanism as 5m/15m, stronger momentum signal
    (asset, f"{asset}-updown-1h", 60, 3600)
    for asset in ALL_ASSETS
]

# Daily markets use date-based slugs with full asset names
# Polymarket uses full names for btc/eth/sol/doge, abbreviated for xrp/bnb
DAILY_ASSET_NAMES: dict[str, str] = {
    "btc": "bitcoin",
    "eth": "ethereum",
    "sol": "solana",
    "bnb": "bnb",
    "doge": "dogecoin",
    "xrp": "xrp",
}
DAILY_MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]

# Binance WebSocket URLs per asset
BINANCE_TRADE_WS_MAP: dict[str, str] = {
    "btc": "wss://stream.binance.com:9443/ws/btcusdt@trade",
    "eth": "wss://stream.binance.com:9443/ws/ethusdt@trade",
    "sol": "wss://stream.binance.com:9443/ws/solusdt@trade",
    "bnb": "wss://stream.binance.com:9443/ws/bnbusdt@trade",
    "doge": "wss://stream.binance.com:9443/ws/dogeusdt@trade",
    "xrp": "wss://stream.binance.com:9443/ws/xrpusdt@trade",
}

# Chainlink aggregator addresses per asset (Ethereum mainnet)
CHAINLINK_AGGREGATOR_MAP: dict[str, str] = {
    "btc": "0xF4030086522a5bEEa4988F8cA5B36dbC97BeE88c",
    "eth": "0x5f4eC3Df9cbd43714FE2740f5E3616155c5b8419",
    "sol": "0x4ffC43a60e009B551865A93d232E33Fce9f01507",
    "bnb": "0x14e613AC691a42F21B17B217c35A3f0fE55d89F8",
    "doge": "0x2465CefD3b488BE410b941b1d4b2767088e2A028",
    "xrp": "0xCed2660c6Dd1Ffd856A5A82C67f3482d88C50b12",
}


def _candidate_window_timestamps(now: datetime, alignment: int, look_ahead: int = 4) -> list[int]:
    """Return unix timestamps for the current and next few windows.

    Windows are aligned to `alignment`-second boundaries (300 for 5m, 900 for 15m).
    """
    epoch = int(now.timestamp())
    base = (epoch // alignment) * alignment
    return [base + i * alignment for i in range(-1, look_ahead)]


def _active_prescheduled_slugs(now: datetime) -> list[tuple[str, str, int, int]]:
    """Return deterministic slugs for windows currently active at ``now``.

    Windows with duration < 1 day have deterministic slugs of the form
    ``{slug_prefix}-{window_start_ts}`` — the Polymarket API is the same.
    This means we can pre-create a WindowBuffer (with empty CLOB token IDs)
    before the API scan returns, letting Binance feeds begin at t=0 instead
    of waiting ~120-140s for the batch discovery cycle.

    Daily markets are excluded because they use date-based slugs with
    offset start times (e.g. 3pm ET) that aren't derivable from UTC
    arithmetic alone; they still flow through the normal API scan path.

    Returns a list of (slug, asset, duration_minutes, window_start_unix)
    tuples for every (asset, duration) combination in MARKET_PROFILES whose
    current window is still in progress at ``now``.
    """
    epoch = int(now.timestamp())
    out: list[tuple[str, str, int, int]] = []
    for asset, slug_prefix, duration_minutes, alignment in MARKET_PROFILES:
        window_start_ts = (epoch // alignment) * alignment
        window_end_ts = window_start_ts + alignment
        if epoch >= window_end_ts:  # should never happen given floor division; defensive
            continue
        slug = f"{slug_prefix}-{window_start_ts}"
        out.append((slug, asset, duration_minutes, window_start_ts))
    return out


def _parse_events_to_market_info(
    events: list[dict[str, Any]],
    *,
    asset: str,
    slug: str,
    duration_minutes: int,
    window_start_ts: int,
    now: datetime,
) -> MarketInfo | None:
    """Parse a single Gamma ``/events?slug=…`` response into a MarketInfo.

    Returns the first matching open market, or ``None`` if none are found.
    Extracted from ``_discover_markets_for_profile`` so pre-schedule per-slug
    enrichment can reuse the same parse logic without duplicating the
    ``clobTokenIds`` handling and endDate arithmetic.
    """
    for event in events:
        if event.get("closed"):
            continue
        event_markets = event.get("markets", [])
        for mkt in event_markets:
            mkt_id = mkt.get("id", "")
            condition_id = mkt.get("conditionId", mkt.get("condition_id", ""))
            end_date = mkt.get("endDate", mkt.get("end_date_iso", ""))

            raw_tokens = mkt.get("clobTokenIds", [])
            if isinstance(raw_tokens, str):
                try:
                    tokens = json.loads(raw_tokens)
                except json.JSONDecodeError:
                    tokens = []
            else:
                tokens = raw_tokens

            if not isinstance(tokens, list) or len(tokens) < 2:
                continue

            try:
                w_end = datetime.fromisoformat(end_date.replace("Z", "+00:00"))
                w_start = datetime.fromtimestamp(window_start_ts, tz=timezone.utc)
            except (ValueError, AttributeError, OSError):
                continue

            if w_end <= now:
                continue

            return MarketInfo(
                market_id=mkt_id,
                condition_id=condition_id,
                slug=slug,
                yes_token_id=tokens[0],
                no_token_id=tokens[1],
                window_start=w_start,
                window_end=w_end,
                asset=asset,
                duration_minutes=duration_minutes,
                resolution_source=str(
                    mkt.get("resolutionSource", event.get("resolutionSource", "")) or ""
                ),
            )
    return None


async def _discover_markets_for_profile(
    client: httpx.AsyncClient,
    asset: str,
    slug_prefix: str,
    duration_minutes: int,
    alignment: int,
    now: datetime,
) -> list[MarketInfo]:
    """Discover markets for a single (asset, duration) profile."""
    candidates = _candidate_window_timestamps(now, alignment)
    markets: list[MarketInfo] = []

    for ts in candidates:
        slug = f"{slug_prefix}-{ts}"
        try:
            resp = await client.get(
                f"{GAMMA_API_BASE}/events",
                params={"slug": slug},
                timeout=10.0,
            )
            resp.raise_for_status()
            events = resp.json()
        except Exception as exc:
            logger.debug("Slug lookup %s failed: %s", slug, exc)
            continue

        for event in events:
            if event.get("closed"):
                continue
            event_markets = event.get("markets", [])
            for mkt in event_markets:
                mkt_id = mkt.get("id", "")
                condition_id = mkt.get("conditionId", mkt.get("condition_id", ""))
                end_date = mkt.get("endDate", mkt.get("end_date_iso", ""))

                raw_tokens = mkt.get("clobTokenIds", [])
                if isinstance(raw_tokens, str):
                    try:
                        tokens = json.loads(raw_tokens)
                    except json.JSONDecodeError:
                        tokens = []
                else:
                    tokens = raw_tokens

                if not isinstance(tokens, list) or len(tokens) < 2:
                    continue

                try:
                    w_end = datetime.fromisoformat(end_date.replace("Z", "+00:00"))
                    w_start = datetime.fromtimestamp(ts, tz=timezone.utc)
                except (ValueError, AttributeError, OSError):
                    continue

                if w_end <= now:
                    continue

                markets.append(MarketInfo(
                    market_id=mkt_id,
                    condition_id=condition_id,
                    slug=slug,
                    yes_token_id=tokens[0],
                    no_token_id=tokens[1],
                    window_start=w_start,
                    window_end=w_end,
                    asset=asset,
                    duration_minutes=duration_minutes,
                    resolution_source=str(
                        mkt.get("resolutionSource", event.get("resolutionSource", "")) or ""
                    ),
                ))

    return markets


async def _discover_daily_markets(client: httpx.AsyncClient, now: datetime) -> list[MarketInfo]:
    """Find active daily Up/Down markets for all 6 crypto assets.

    Daily markets use date-based slugs like ``bitcoin-up-or-down-april-8-2026-3pm-et``.
    We check today and the next few days for each asset.
    """
    markets: list[MarketInfo] = []
    for asset, full_name in DAILY_ASSET_NAMES.items():
        for day_offset in range(0, 3):
            dt = now + timedelta(days=day_offset)
            month_name = DAILY_MONTHS[dt.month - 1]
            # Polymarket uses several slug formats for daily markets;
            # try the known patterns for each day.
            candidate_slugs = [
                f"{full_name}-up-or-down-on-{month_name}-{dt.day}",
                f"{full_name}-up-or-down-{month_name}-{dt.day}-{dt.year}-3pm-et",
            ]
            events: list[dict[str, Any]] = []
            slug = candidate_slugs[0]  # default for MarketInfo
            for candidate_slug in candidate_slugs:
                try:
                    resp = await client.get(
                        f"{GAMMA_API_BASE}/events",
                        params={"slug": candidate_slug},
                        timeout=10.0,
                    )
                    resp.raise_for_status()
                    found = resp.json()
                    if found:
                        events = found
                        slug = candidate_slug
                        break
                except Exception as exc:
                    logger.debug("Daily slug lookup %s failed: %s", candidate_slug, exc)
                    continue
            if not events:
                continue

            for event in events:
                if event.get("closed"):
                    continue
                event_markets = event.get("markets", [])
                for mkt in event_markets:
                    mkt_id = mkt.get("id", "")
                    condition_id = mkt.get("conditionId", mkt.get("condition_id", ""))
                    end_date = mkt.get("endDate", mkt.get("end_date_iso", ""))

                    raw_tokens = mkt.get("clobTokenIds", [])
                    if isinstance(raw_tokens, str):
                        try:
                            tokens = json.loads(raw_tokens)
                        except json.JSONDecodeError:
                            tokens = []
                    else:
                        tokens = raw_tokens

                    if not isinstance(tokens, list) or len(tokens) < 2:
                        continue

                    try:
                        w_end = datetime.fromisoformat(end_date.replace("Z", "+00:00"))
                        # Daily markets have specific start times (e.g. "3pm ET"),
                        # NOT midnight UTC.  The API gives us endDate precisely;
                        # the window is exactly 24 h long, so start = end - 24 h.
                        w_start = w_end - timedelta(hours=24)
                    except (ValueError, AttributeError, OSError):
                        continue

                    if w_end <= now:
                        continue

                    markets.append(MarketInfo(
                        market_id=mkt_id,
                        condition_id=condition_id,
                        slug=slug,
                        yes_token_id=tokens[0],
                        no_token_id=tokens[1],
                        window_start=w_start,
                        window_end=w_end,
                        asset=asset,
                        duration_minutes=1440,
                        resolution_source=str(
                            mkt.get("resolutionSource", event.get("resolutionSource", "")) or ""
                        ),
                    ))

    return markets


async def discover_all_markets(client: httpx.AsyncClient) -> list[MarketInfo]:
    """Discover all active crypto Up/Down markets across all profiles."""
    now = _utcnow()
    all_markets: list[MarketInfo] = []

    for asset, slug_prefix, duration_minutes, alignment in MARKET_PROFILES:
        markets = await _discover_markets_for_profile(
            client, asset, slug_prefix, duration_minutes, alignment, now,
        )
        all_markets.extend(markets)

    # Add daily markets for all assets
    daily = await _discover_daily_markets(client, now)
    all_markets.extend(daily)

    all_markets.sort(key=lambda m: (m.window_start, m.asset, m.duration_minutes))
    return all_markets


async def discover_5min_btc_markets(client: httpx.AsyncClient) -> list[MarketInfo]:
    """Find active 5-minute BTC Up/Down markets (backward compat)."""
    now = _utcnow()
    return await _discover_markets_for_profile(
        client, "btc", "btc-updown-5m", 5, 300, now,
    )


# ---------------------------------------------------------------------------
# FiveMinRecorder
# ---------------------------------------------------------------------------

class FiveMinRecorder:
    """Phase 0 multi-market data recorder for crypto Up/Down markets.

    Records tick-level data from Binance, Polymarket, and Chainlink for
    all active crypto Up/Down markets (5m, 15m, daily) concurrently.
    Feeds are shared per-asset — a BTC 5m and BTC 15m window share the
    same Binance and Chainlink feeds.

    No orders are placed. No capital is risked.
    """

    def __init__(
        self,
        *,
        observations_path: str = "data/five_min_observations.jsonl",
        ticks_path: str = "data/five_min_ticks",
        target_windows: int = 3000,
        chainlink_rtds_key: str = "",
        entry_time_s: int = 120,
        derivatives_fetcher: Any | None = None,
    ) -> None:
        self._derivatives_fetcher = derivatives_fetcher
        self._observations_path = Path(observations_path)
        self._ticks_path = Path(ticks_path)
        self._target_windows = target_windows
        self._chainlink_key = chainlink_rtds_key
        self._entry_time_s = entry_time_s
        # Duration-specific entry times — must match strategy_config.py duration_overrides
        self._entry_time_by_duration: dict[int, int] = {
            5: entry_time_s,     # 5m: 120s (configured)
            15: 360,             # 15m: 360s (matches strategy_config duration_overrides)
            60: 720,             # 1h: 12min (20% of window, same ratio as 5m)
            1440: 3600,          # daily: 1h
        }

        # State — multiple concurrent buffers keyed by slug
        self._windows_recorded = 0
        self._started_at = _utcnow()
        self._active_buffers: dict[str, WindowBuffer] = {}
        self._active_markets: dict[str, MarketInfo] = {}
        self._completed_slugs: set[str] = set()
        self._completed_slug_history: list[str] = []
        self._saved_window_ids: set[str] = set()

        # Phase 1 callbacks
        self._discovery_callbacks: list = []  # (slug, WindowBuffer, MarketInfo) -> None
        self._entry_callbacks: list = []   # (slug, WindowBuffer, MarketInfo) -> None
        self._cycle_callbacks: list = []   # (slug, WindowBuffer, MarketInfo) -> None
        self._resolution_callbacks: list = []  # (slug, WindowBuffer, MarketInfo, WindowObservation) -> None
        self._entry_fired: set[str] = set()
        self._discovery_fired: set[str] = set()

        # Per-slug parallel enrichment tasks (fired by _prescheduled_sweep;
        # each hits /events?slug={slug} and fills in yes_token_id/no_token_id
        # on the pre-scheduled placeholder MarketInfo, then starts the
        # Polymarket WS for that slug. This compresses discovery latency from
        # the ~120–140 s batch-scan time to the single-slug RTT of ~100–300 ms).
        self._enrichment_tasks: dict[str, asyncio.Task[None]] = {}
        # Background task that polls the on_discovery gate every 2s so
        # callbacks fire the moment a pre-scheduled+enriched buffer has both
        # Binance ticks and Polymarket book data — decoupled from the slow
        # _run_cycle loop which blocks on the batch discover_all_markets scan.
        self._discovery_gate_task: asyncio.Task[None] | None = None

        # Per-asset feed state
        self._asset_feed_tasks: dict[str, dict[str, asyncio.Task[None]]] = {}  # asset -> {"binance_trade": task, ...}
        self._binance_connected: dict[str, bool] = {}  # per asset
        self._chainlink_connected: dict[str, bool] = {}  # per asset
        self._polymarket_connected: dict[str, bool] = {}  # per slug

        self._stop_event = asyncio.Event()

        # Running stats
        self._total_spreads: list[float] = []
        self._total_depths: list[float] = []
        self._total_binance_ticks = 0
        self._total_poly_ticks = 0

        # Last tick timestamps for gap detection (per asset)
        self._last_binance_ts: dict[str, float] = {}
        self._last_poly_ts: dict[str, float] = {}

        # Ensure directories exist
        self._observations_path.parent.mkdir(parents=True, exist_ok=True)
        self._ticks_path.mkdir(parents=True, exist_ok=True)
        RECORDER_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)

        # Seed dedupe set from existing observations.
        # Use regex to extract window_id without parsing full JSON (each row
        # can be ~1MB due to binance_prices arrays — json.loads OOMs on large files).
        _wid_re = re.compile(r'"window_id"\s*:\s*"([^"]+)"')
        if self._observations_path.exists():
            try:
                with open(self._observations_path, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        self._windows_recorded += 1
                        m = _wid_re.search(line)
                        if m:
                            self._saved_window_ids.add(m.group(1))
            except Exception:
                logger.warning("Failed to seed dedupe set from %s", self._observations_path)

    def stop(self) -> None:
        self._stop_event.set()

    def get_derivatives_snapshot(self, asset: str) -> dict | None:
        """Return latest derivatives data for *asset*, or None if fetcher not configured."""
        if self._derivatives_fetcher is None:
            return None
        return self._derivatives_fetcher.get_snapshot(asset)

    def on_discovery(self, cb) -> None:
        """Register callback fired when a new window is first discovered."""
        self._discovery_callbacks.append(cb)

    def on_entry(self, cb) -> None:
        """Register callback fired once per window at entry_time_s."""
        self._entry_callbacks.append(cb)

    def on_cycle(self, cb) -> None:
        """Register callback fired every cycle for windows past entry time."""
        self._cycle_callbacks.append(cb)

    def on_resolution(self, cb) -> None:
        """Register callback fired when a window finalizes."""
        self._resolution_callbacks.append(cb)

    async def run(self) -> None:
        """Run forever, recording all active crypto Up/Down windows concurrently."""
        logger.info(
            "Multi-market recorder starting — target %d windows, saving to %s",
            self._target_windows, self._observations_path,
        )

        async with httpx.AsyncClient() as http_client:
            self._discovery_gate_task = asyncio.create_task(self._discovery_gate_loop(http_client))
            try:
                while not self._stop_event.is_set():
                    try:
                        await self._run_cycle(http_client)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.exception("Recorder cycle error: %s", exc)
                        await self._sleep(30.0)
            finally:
                if self._discovery_gate_task is not None:
                    self._discovery_gate_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await self._discovery_gate_task

    async def _discovery_gate_loop(self, http_client: httpx.AsyncClient) -> None:
        """Poll every 2s to do three things independent of the slow
        ``_run_cycle`` batch-scan loop:

        1. ``_prescheduled_sweep`` — pre-create buffers at UTC boundaries.
           Running this here (instead of only at the start of ``_run_cycle``)
           caps the boundary → buffer-creation delay at ≤2s even when a
           batch scan is blocking the main cycle.
        2. ``_fire_ready_discovery_callbacks`` — fire on_discovery as soon
           as a pre-scheduled buffer has both Binance ticks and Poly book
           data.
        3. ``_fire_cycle_callbacks_for_pending_slugs`` — fire on_cycle for
           already-discovered slugs so the paper engine's
           ``_attempt_early_limit`` retry runs on a 2s cadence. Without
           this the first real placement attempt waits a whole
           ``_run_cycle`` (~120s), eating most of the 90s OCA timeout.
        """
        while not self._stop_event.is_set():
            try:
                self._prescheduled_sweep(_utcnow(), http_client)
                await self._fire_ready_discovery_callbacks()
                await self._fire_cycle_callbacks_for_pending_slugs()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Discovery gate loop error")
            await asyncio.sleep(2.0)

    async def _fire_cycle_callbacks_for_pending_slugs(self) -> None:
        """Fire on_cycle for slugs already in ``_discovery_fired`` so the
        paper engine's early-limit retry runs on a fast cadence.

        Idempotent — the paper engine guards placement via ``_entry_slugs``
        and pending-map membership, so firing on_cycle redundantly is safe.
        """
        if not self._cycle_callbacks:
            return
        for slug in list(self._discovery_fired):
            if slug not in self._active_buffers:
                continue
            buf = self._active_buffers[slug]
            market = self._active_markets.get(slug)
            if market is None:
                continue
            for cb in self._cycle_callbacks:
                try:
                    await cb(slug, buf, market)
                except Exception:
                    logger.exception("Fast cycle callback error for %s", slug)

    async def _fire_ready_discovery_callbacks(self) -> None:
        """Fire on_discovery for any slug whose buffer has tokens + data.

        Shared between ``_discovery_gate_loop`` and the end of ``_run_cycle``.
        Thread-safe w.r.t. a single event loop (both run in the same loop).
        """
        for slug in list(self._active_buffers.keys()):
            if slug in self._discovery_fired:
                continue
            market = self._active_markets.get(slug)
            buf = self._active_buffers.get(slug)
            if market is None or buf is None:
                continue
            if not market.yes_token_id:
                continue  # still waiting for API enrichment
            binance_ready = len(buf.binance_trades) > 0
            poly_ready = bool(buf.live_book_bids or buf.live_book_asks) or bool(buf.polymarket_mid)
            if not (binance_ready and poly_ready):
                continue  # retry next poll
            self._discovery_fired.add(slug)
            for cb in self._discovery_callbacks:
                try:
                    await cb(slug, buf, market)
                except Exception:
                    logger.exception("Discovery callback error for %s", slug)

    def _prescheduled_sweep(self, now: datetime, http_client: httpx.AsyncClient) -> int:
        """Create placeholder buffers for deterministic window slugs at UTC boundaries.

        This decouples WindowBuffer creation from the slow (~120-140s) API scan:
        - Binance feeds start at t=0 of each window instead of t=140s.
        - ``late_discovery`` (Binance first tick >30s after window start) drops.
        - The paper engine's ``on_discovery`` / ``_attempt_early_limit`` path
          sees a buffer with fresh Binance momentum history the moment tokens
          land from the API.
        - For every newly pre-scheduled slug, an asyncio background task is
          fired that hits ``/events?slug={slug}`` in parallel. As each task
          returns, the placeholder buffer is enriched with CLOB token IDs and
          Polymarket WS is started. This compresses per-slug token-ID latency
          from ~120–140 s (batch scan) to ~100–300 ms (single-slug RTT).

        Returns count of newly pre-scheduled buffers.
        """
        new_count = 0
        for slug, asset, duration_minutes, window_start_ts in _active_prescheduled_slugs(now):
            if slug in self._active_buffers or slug in self._completed_slugs:
                continue  # already pre-scheduled, discovered, or completed
            w_start = datetime.fromtimestamp(window_start_ts, tz=timezone.utc)
            w_end = w_start + timedelta(minutes=duration_minutes)
            # Placeholder MarketInfo — empty CLOB token IDs signal "pending enrichment".
            # The existing code path at the top of the active-market loop detects
            # these and swaps in the real MarketInfo when the API scan returns.
            placeholder = MarketInfo(
                market_id="",
                condition_id="",
                slug=slug,
                yes_token_id="",
                no_token_id="",
                window_start=w_start,
                window_end=w_end,
                asset=asset,
                duration_minutes=duration_minutes,
            )
            self._active_buffers[slug] = WindowBuffer(placeholder)
            self._active_markets[slug] = placeholder
            logger.info(
                "Pre-scheduled %s [%s %dm] window_start=%s (binance feeds start at t=0)",
                slug, asset.upper(), duration_minutes, w_start.isoformat(),
            )
            new_count += 1

            # Kick off parallel per-slug API lookup. Non-blocking.
            # Guarded so pure-sync unit tests (no event loop) still work —
            # in production this always runs inside the recorder's asyncio loop.
            if slug not in self._enrichment_tasks:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is not None:
                    task = loop.create_task(
                        self._enrich_slug_async(slug, asset, duration_minutes,
                                                window_start_ts, http_client)
                    )
                    self._enrichment_tasks[slug] = task

        # Start per-asset Binance + Chainlink feeds immediately for every asset
        # that has an active buffer. Idempotent via _start_asset_feeds' own guard.
        prescheduled_assets = {self._active_markets[s].asset for s in self._active_buffers}
        for asset in prescheduled_assets:
            if asset not in self._asset_feed_tasks or not self._asset_feed_tasks[asset]:
                self._start_asset_feeds(asset, http_client)
        return new_count

    async def _enrich_slug_async(
        self,
        slug: str,
        asset: str,
        duration_minutes: int,
        window_start_ts: int,
        http_client: httpx.AsyncClient,
    ) -> None:
        """Fetch /events?slug={slug} in parallel and enrich the placeholder buffer.

        On success: swap the real MarketInfo into ``buf.market`` and
        ``_active_markets[slug]``, then start Polymarket WS. If the placeholder
        has already been enriched (by the batch scan or an earlier call), this
        is a no-op. Errors are logged and swallowed — the batch scan remains
        the fallback.
        """
        try:
            try:
                resp = await http_client.get(
                    f"{GAMMA_API_BASE}/events",
                    params={"slug": slug},
                    timeout=10.0,
                )
                resp.raise_for_status()
                events = resp.json()
            except Exception as exc:
                logger.debug("Pre-schedule slug lookup %s failed: %s", slug, exc)
                return

            now = _utcnow()
            market = _parse_events_to_market_info(
                events,
                asset=asset,
                slug=slug,
                duration_minutes=duration_minutes,
                window_start_ts=window_start_ts,
                now=now,
            )
            if market is None:
                # Slug not listed yet on Polymarket or market already closed.
                # Placeholder buffer stays; batch scan will retry periodically.
                return

            buf = self._active_buffers.get(slug)
            existing_mk = self._active_markets.get(slug)
            if buf is None or existing_mk is None:
                return  # buffer was finalized or dropped before enrichment returned
            if existing_mk.yes_token_id:
                return  # already enriched by another path

            buf.market = market
            self._active_markets[slug] = market
            end_ts = market.window_end.timestamp()
            poly_task_key = f"poly_{slug}"
            if poly_task_key not in self._asset_feed_tasks:
                poly_task = asyncio.create_task(
                    self._polymarket_loop_for_buffer(market, end_ts)
                )
                self._asset_feed_tasks.setdefault(poly_task_key, {})["poly"] = poly_task
            logger.info(
                "Pre-schedule enriched %s [%s %dm] via per-slug parallel lookup",
                slug, asset.upper(), duration_minutes,
            )
        finally:
            # Self-clean from the tasks dict so it doesn't grow unboundedly.
            self._enrichment_tasks.pop(slug, None)

    async def _run_cycle(self, http_client: httpx.AsyncClient) -> None:
        """Discover all markets, start/stop buffers and feeds as windows open/close."""
        # Pre-schedule buffers at deterministic UTC boundaries BEFORE the API scan.
        # This is the critical fix for OCA early-limit latency: the API scan adds
        # ~120-140s of delay that previously meant on_discovery fired at t+140s
        # with no Binance momentum history. With pre-scheduling, Binance feeds
        # start at t=0 and the buffer is ready the moment tokens land.
        sweep_now = _utcnow()
        self._prescheduled_sweep(sweep_now, http_client)

        # Discover all active/upcoming markets
        try:
            markets = await asyncio.wait_for(
                discover_all_markets(http_client), timeout=60.0
            )
        except asyncio.TimeoutError:
            logger.warning("Market discovery timed out after 60s, skipping cycle")
            return
        now = _utcnow()

        if not markets:
            logger.info("No active crypto Up/Down markets found, retrying in 30s")
            self._write_status()
            await self._sleep(30.0)
            return

        # Separate active vs upcoming
        active = [m for m in markets if m.window_start <= now < m.window_end]
        upcoming = [m for m in markets if m.window_start > now]

        # Start buffers for newly active windows we're not already recording.
        # For pre-scheduled slugs (empty yes_token_id) we ENRICH the existing buffer
        # by swapping in the real MarketInfo and kicking off Polymarket WS.
        newly_started = 0
        newly_enriched = 0
        for market in active:
            existing_buf = self._active_buffers.get(market.slug)
            existing_mk = self._active_markets.get(market.slug)

            if existing_buf is not None and existing_mk is not None and not existing_mk.yes_token_id:
                # Pre-scheduled placeholder — enrich in place
                existing_buf.market = market
                self._active_markets[market.slug] = market
                newly_enriched += 1
                logger.info(
                    "Enriched pre-scheduled %s with CLOB tokens after API scan",
                    market.slug,
                )
                # Start Polymarket WS now that token IDs are known
                end_ts = market.window_end.timestamp()
                poly_task = asyncio.create_task(
                    self._polymarket_loop_for_buffer(market, end_ts)
                )
                self._asset_feed_tasks.setdefault(f"poly_{market.slug}", {})["poly"] = poly_task
                continue

            if market.slug in self._active_buffers or market.slug in self._completed_slugs:
                continue

            # Fresh buffer creation path — still reached for daily markets
            # (excluded from pre-schedule) and any window that slipped past
            # the pre-schedule sweep for any reason.
            self._active_buffers[market.slug] = WindowBuffer(market)
            self._active_markets[market.slug] = market
            remaining = (market.window_end - now).total_seconds()
            logger.info(
                "Started recording %s [%s %dm] (%.0fs remaining)",
                market.slug, market.asset.upper(), market.duration_minutes, remaining,
            )
            newly_started += 1

            # Start Polymarket WS for this specific market
            end_ts = market.window_end.timestamp()
            poly_task = asyncio.create_task(
                self._polymarket_loop_for_buffer(market, end_ts)
            )
            # Don't set _polymarket_connected here — let the WS task set it on connect
            # Store poly task for cleanup
            self._asset_feed_tasks.setdefault(f"poly_{market.slug}", {})["poly"] = poly_task

        # Also fire on_discovery here as a second chance; the main driver is
        # ``_discovery_gate_loop`` (runs every 2s, decoupled from the slow
        # batch scan). Harmless if already fired there.
        await self._fire_ready_discovery_callbacks()

        # Ensure per-asset Binance + Chainlink feeds are running for each active asset.
        # Most assets are already feeding from _prescheduled_sweep above, but this is
        # the safety net for daily markets and anything we missed.
        active_assets = {m.asset for m in active if m.slug in self._active_buffers}
        for asset in active_assets:
            if asset not in self._asset_feed_tasks or not self._asset_feed_tasks[asset]:
                self._start_asset_feeds(asset, http_client)

        # Fire entry callbacks for windows that reached their duration-specific entry time
        if self._entry_callbacks:
            for slug, buf in self._active_buffers.items():
                if slug in self._entry_fired:
                    continue
                market = self._active_markets[slug]
                elapsed = (now - market.window_start).total_seconds()
                entry_threshold = self._entry_time_by_duration.get(
                    market.duration_minutes, self._entry_time_s
                )
                if elapsed >= entry_threshold:
                    self._entry_fired.add(slug)
                    for cb in self._entry_callbacks:
                        try:
                            await cb(slug, buf, market)
                        except Exception:
                            logger.exception("Entry callback error for %s", slug)

        # Fire cycle callbacks for windows past entry time (fill monitoring)
        # Also include windows with pending discovery (early limit waiting for book data)
        cycle_eligible = set(self._entry_fired)
        if self._discovery_fired:
            cycle_eligible |= self._discovery_fired
        if self._cycle_callbacks:
            for slug in list(cycle_eligible):
                if slug in self._active_buffers:
                    buf = self._active_buffers[slug]
                    market = self._active_markets[slug]
                    for cb in self._cycle_callbacks:
                        try:
                            await cb(slug, buf, market)
                        except Exception:
                            logger.exception("Cycle callback error for %s", slug)

        # Finalize windows that have ended
        slugs_to_remove: list[str] = []
        for slug, buf in self._active_buffers.items():
            market = self._active_markets[slug]
            if now >= market.window_end:
                slugs_to_remove.append(slug)

        for slug in slugs_to_remove:
            buf = self._active_buffers.pop(slug)
            market = self._active_markets.pop(slug)
            self._remember_completed_slug(slug)
            self._entry_fired.discard(slug)
            await self._save_window(buf, market)
            # Cancel any pending enrichment task for this slug
            enrich_task = self._enrichment_tasks.pop(slug, None)
            if enrich_task is not None and not enrich_task.done():
                enrich_task.cancel()
                with suppress(asyncio.CancelledError):
                    await enrich_task
            # Cancel poly task for this market
            poly_key = f"poly_{slug}"
            if poly_key in self._asset_feed_tasks:
                for task in self._asset_feed_tasks[poly_key].values():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                del self._asset_feed_tasks[poly_key]
            self._polymarket_connected.pop(slug, None)

        # Stop per-asset feeds if no active buffers use that asset
        active_assets_now = {self._active_markets[s].asset for s in self._active_buffers}
        for asset in list(self._asset_feed_tasks):
            if asset.startswith("poly_"):
                continue
            if asset not in active_assets_now:
                logger.info("Stopping %s feeds — no active windows", asset.upper())
                for task in self._asset_feed_tasks[asset].values():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                del self._asset_feed_tasks[asset]
                self._binance_connected.pop(asset, None)
                self._chainlink_connected.pop(asset, None)

        # Log summary if we started new windows or enriched any pre-scheduled buffers
        if newly_started or newly_enriched:
            logger.info(
                "Active windows: %d (new=%d enriched=%d) | Assets: %s | Total recorded: %d",
                len(self._active_buffers),
                newly_started,
                newly_enriched,
                ", ".join(sorted(active_assets_now)),
                self._windows_recorded,
            )

        self._write_status()

        # Determine sleep: until next window starts or an active one ends
        sleep_until = now + timedelta(seconds=15)  # default 15s poll

        if self._active_buffers:
            # Sleep until the soonest window ends
            soonest_end = min(
                self._active_markets[s].window_end for s in self._active_buffers
            )
            sleep_until = min(sleep_until, soonest_end + timedelta(seconds=2))

        if upcoming:
            # Or until the next window starts
            next_start = upcoming[0].window_start
            sleep_until = min(sleep_until, next_start + timedelta(seconds=1))

        sleep_seconds = max(0, (sleep_until - _utcnow()).total_seconds())
        await self._sleep(min(sleep_seconds, 30.0))

    def _start_asset_feeds(self, asset: str, http_client: httpx.AsyncClient) -> None:
        """Start Binance trade/depth + Chainlink feeds for an asset."""
        # These feeds run indefinitely and broadcast to all active buffers for this asset
        trade_ws = BINANCE_TRADE_WS_MAP.get(asset, BINANCE_TRADE_WS)
        depth_ws = trade_ws.replace("@trade", "@depth@100ms")
        aggregator = CHAINLINK_AGGREGATOR_MAP.get(asset, CHAINLINK_AGGREGATOR_MAP["btc"])

        self._asset_feed_tasks[asset] = {
            "binance_trade": asyncio.create_task(
                self._binance_trade_loop_multi(asset, trade_ws)
            ),
            "binance_depth": asyncio.create_task(
                self._binance_depth_loop_multi(asset, depth_ws)
            ),
            "chainlink": asyncio.create_task(
                self._chainlink_poll_multi(asset, aggregator, http_client)
            ),
        }
        logger.info("Started %s feeds: Binance trade+depth, Chainlink", asset.upper())

    def _buffers_for_asset(self, asset: str) -> list[WindowBuffer]:
        """Return all active buffers recording this asset."""
        return [
            buf for slug, buf in self._active_buffers.items()
            if slug in self._active_markets and self._active_markets[slug].asset == asset
        ]

    def _remember_completed_slug(self, slug: str) -> None:
        if slug in self._completed_slugs:
            return
        self._completed_slugs.add(slug)
        self._completed_slug_history.append(slug)
        if len(self._completed_slug_history) > 200:
            self._completed_slug_history = self._completed_slug_history[-200:]
            self._completed_slugs = set(self._completed_slug_history)

    async def _binance_trade_loop_multi(self, asset: str, ws_url: str) -> None:
        """Connect to Binance trade WS and broadcast to all active buffers for this asset."""
        backoff = 1.0
        while not self._stop_event.is_set():
            # Stop if no active buffers for this asset
            if not self._buffers_for_asset(asset):
                await self._sleep(5.0)
                if not self._buffers_for_asset(asset):
                    break
            try:
                async with websockets.connect(
                    ws_url, ping_interval=20, ping_timeout=10, close_timeout=5,
                ) as ws:
                    self._binance_connected[asset] = True
                    backoff = 1.0
                    async for msg in ws:
                        if self._stop_event.is_set():
                            break
                        try:
                            data = json.loads(msg)
                            ts_ms = int(data.get("T", _ms_now()))
                            price = float(data.get("p", 0))
                            qty = float(data.get("q", 0))
                            is_buyer_maker = data.get("m")
                            if price > 0:
                                for buf in self._buffers_for_asset(asset):
                                    buf.add_binance_trade(
                                        ts_ms, price, qty,
                                        is_buyer_maker=is_buyer_maker,
                                    )
                                self._check_gap(f"binance_{asset}", ts_ms / 1000)
                        except (json.JSONDecodeError, ValueError, TypeError):
                            continue
            except (ConnectionClosed, OSError, WebSocketException) as exc:
                logger.warning("Binance %s trade WS disconnected: %s", asset.upper(), exc)
                self._binance_connected[asset] = False
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Binance %s trade WS error: %s", asset.upper(), exc)
                self._binance_connected[asset] = False

            if not self._stop_event.is_set():
                await self._sleep(min(backoff, 10.0))
                backoff = min(backoff * 2, 30.0)

        self._binance_connected[asset] = False

    async def _binance_depth_loop_multi(self, asset: str, ws_url: str) -> None:
        """Connect to Binance depth WS and broadcast to all active buffers for this asset."""
        backoff = 1.0
        while not self._stop_event.is_set():
            if not self._buffers_for_asset(asset):
                await self._sleep(5.0)
                if not self._buffers_for_asset(asset):
                    break
            try:
                async with websockets.connect(
                    ws_url, ping_interval=20, ping_timeout=10, close_timeout=5,
                ) as ws:
                    backoff = 1.0
                    async for msg in ws:
                        if self._stop_event.is_set():
                            break
                        try:
                            data = json.loads(msg)
                            ts_ms = int(data.get("E", _ms_now()))
                            bids = data.get("b", [])
                            asks = data.get("a", [])
                            best_bid = float(bids[0][0]) if bids else 0.0
                            best_ask = float(asks[0][0]) if asks else 0.0
                            bid_depth = sum(float(b[1]) for b in bids[:5]) if bids else 0.0
                            ask_depth = sum(float(a[1]) for a in asks[:5]) if asks else 0.0
                            if best_bid > 0 or best_ask > 0:
                                for buf in self._buffers_for_asset(asset):
                                    buf.add_binance_depth(
                                        ts_ms, best_bid, best_ask, bid_depth, ask_depth,
                                    )
                        except (json.JSONDecodeError, ValueError, TypeError, IndexError):
                            continue
            except (ConnectionClosed, OSError, WebSocketException) as exc:
                logger.warning("Binance %s depth WS disconnected: %s", asset.upper(), exc)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Binance %s depth WS error: %s", asset.upper(), exc)

            if not self._stop_event.is_set():
                await self._sleep(min(backoff, 10.0))
                backoff = min(backoff * 2, 30.0)

    async def _polymarket_loop_for_buffer(self, market: MarketInfo, end_ts: float) -> None:
        """Record Polymarket book updates for a specific market via WS + REST fallback.

        Each market has its own Polymarket subscription (different token IDs).
        """
        ws_task = asyncio.create_task(self._polymarket_ws_for_buffer(market, end_ts))
        rest_task = asyncio.create_task(self._polymarket_rest_poll_for_buffer(market, end_ts))
        try:
            await asyncio.gather(ws_task, rest_task, return_exceptions=True)
        except asyncio.CancelledError:
            ws_task.cancel()
            rest_task.cancel()
            with suppress(asyncio.CancelledError):
                await ws_task
            with suppress(asyncio.CancelledError):
                await rest_task
            raise

    async def _polymarket_ws_for_buffer(self, market: MarketInfo, end_ts: float) -> None:
        """Connect to Polymarket WS for a specific market's tokens."""
        asset_ids = [market.yes_token_id, market.no_token_id]
        logger.info("Polymarket WS [%s] subscribing YES=%s NO=%s",
                     market.slug, market.yes_token_id[:12], market.no_token_id[:12])
        ws_client = PolymarketMarketWebSocket(asset_ids=asset_ids)
        self._polymarket_connected[market.slug] = True
        event_count = 0
        yes_bids: dict[float, float] = {}
        yes_asks: dict[float, float] = {}

        try:
            async for event in ws_client.events():
                if time.time() >= end_ts or self._stop_event.is_set():
                    break
                ts_ms = event.timestamp_ms or _ms_now()
                buf = self._active_buffers.get(market.slug)
                if buf is None:
                    break  # Buffer was finalized

                if isinstance(event, BestBidAskEvent):
                    if event.asset_id == market.yes_token_id:
                        _, _, bid_depth, ask_depth = _book_metrics_from_state(yes_bids, yes_asks)
                        buf.add_polymarket_update(
                            ts_ms,
                            event.best_bid,
                            event.best_ask,
                            bid_depth,
                            ask_depth,
                        )
                        self._check_gap(f"poly_{market.slug}", ts_ms / 1000)
                        event_count += 1
                elif isinstance(event, BookEvent):
                    if event.asset_id == market.yes_token_id:
                        yes_bids = _book_state_from_levels(event.bids)
                        yes_asks = _book_state_from_levels(event.asks)
                        best_bid, best_ask, bid_depth, ask_depth = _book_metrics_from_state(
                            yes_bids,
                            yes_asks,
                        )
                        buf.add_polymarket_update(ts_ms, best_bid, best_ask, bid_depth, ask_depth)
                        buf.set_live_book(ts_ms, yes_bids, yes_asks)
                        self._check_gap(f"poly_{market.slug}", ts_ms / 1000)
                        event_count += 1
                elif isinstance(event, PriceChangeEvent):
                    update = _apply_price_changes_to_book(
                        yes_bids,
                        yes_asks,
                        event,
                        asset_id=market.yes_token_id,
                    )
                    if update is not None:
                        best_bid, best_ask, bid_depth, ask_depth = update
                        buf.add_polymarket_update(ts_ms, best_bid, best_ask, bid_depth, ask_depth)
                        buf.set_live_book(ts_ms, yes_bids, yes_asks)
                        self._check_gap(f"poly_{market.slug}", ts_ms / 1000)
                        event_count += 1
                elif isinstance(event, LastTradePriceEvent):
                    if event.asset_id == market.yes_token_id:
                        buf.add_polymarket_trade(
                            ts_ms, event.price, event.size, event.side,
                        )
                if event_count == 1:
                    logger.info("Polymarket WS [%s]: first event", market.slug)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Polymarket WS [%s] error: %s", market.slug, exc)
        finally:
            ws_client.stop()
            self._polymarket_connected[market.slug] = False
            logger.info("Polymarket WS [%s]: %d events total", market.slug, event_count)

    async def _polymarket_rest_poll_for_buffer(self, market: MarketInfo, end_ts: float) -> None:
        """REST fallback: poll CLOB book API every 2s if WS yields nothing for this market."""
        await asyncio.sleep(10)  # Give WS 10s head start
        clob_url = "https://clob.polymarket.com/book"
        async with httpx.AsyncClient() as client:
            while time.time() < end_ts and not self._stop_event.is_set():
                buf = self._active_buffers.get(market.slug)
                if buf is None:
                    break
                # Skip if WS is currently connected and producing data
                if self._polymarket_connected.get(market.slug, False):
                    await asyncio.sleep(5)
                    continue
                try:
                    resp = await client.get(
                        clob_url,
                        params={"token_id": market.yes_token_id},
                        timeout=5.0,
                    )
                    resp.raise_for_status()
                    book = resp.json()
                    bids = book.get("bids", [])
                    asks = book.get("asks", [])
                    # Sort-order-agnostic: max bid, min ask
                    best_bid = max(float(b["price"]) for b in bids) if bids else 0.0
                    best_ask = min(float(a["price"]) for a in asks) if asks else 0.0
                    sorted_bids = sorted(bids, key=lambda b: float(b["price"]), reverse=True)
                    sorted_asks = sorted(asks, key=lambda a: float(a["price"]))
                    bid_depth = sum(float(b.get("size", 0)) for b in sorted_bids[:5])
                    ask_depth = sum(float(a.get("size", 0)) for a in sorted_asks[:5])
                    if best_bid > 0 or best_ask > 0:
                        buf.add_polymarket_update(_ms_now(), best_bid, best_ask, bid_depth, ask_depth)
                except Exception as exc:
                    logger.debug("Polymarket REST [%s] error: %s", market.slug, exc)
                await asyncio.sleep(2.0)

    async def _chainlink_poll_multi(self, asset: str, aggregator_addr: str,
                                    http_client: httpx.AsyncClient) -> None:
        """Poll Chainlink aggregator on Ethereum via public RPC, broadcast to all buffers for this asset.

        Reads ``latestRoundData()`` from the on-chain aggregator proxy.
        Chainlink uses 8 decimals for BTC/USD, ETH/USD, SOL/USD.
        """
        call_data = "0xfeaf968c"  # latestRoundData() selector
        rpc_urls = [
            "https://ethereum-rpc.publicnode.com",
            "https://1rpc.io/eth",
            "https://eth.drpc.org",
        ]
        # Per-asset sanity minimums — reject obviously wrong prices
        sanity_min_map = {
            "btc": 10000.0, "eth": 500.0, "sol": 1.0,
            "bnb": 100.0, "doge": 0.01, "xrp": 0.1,
        }
        sanity_min = sanity_min_map.get(asset, 1.0)

        self._chainlink_connected[asset] = True
        tick_count = 0
        rpc_idx = 0
        try:
            while not self._stop_event.is_set():
                if not self._buffers_for_asset(asset):
                    await self._sleep(5.0)
                    if not self._buffers_for_asset(asset):
                        break
                rpc_url = rpc_urls[rpc_idx % len(rpc_urls)]
                try:
                    resp = await http_client.post(
                        rpc_url,
                        json={
                            "jsonrpc": "2.0",
                            "method": "eth_call",
                            "params": [
                                {"to": aggregator_addr, "data": call_data},
                                "latest",
                            ],
                            "id": 1,
                        },
                        timeout=5.0,
                    )
                    if resp.status_code == 200:
                        result = resp.json().get("result", "")
                        # latestRoundData returns (roundId, answer, startedAt, updatedAt, answeredInRound)
                        # Each field is 32 bytes (64 hex chars), prefixed by 0x (2 chars)
                        # answer = bytes 66:130, updatedAt = bytes 194:258
                        if result and len(result) >= 258:
                            answer_hex = result[66:130]
                            updated_hex = result[194:258]
                            answer = int(answer_hex, 16)
                            updated_at = int(updated_hex, 16)
                            staleness = time.time() - updated_at
                            price = answer / 1e8
                            if staleness > 120:
                                logger.debug(
                                    "Chainlink %s: stale data (%.0fs old) via %s, skipping",
                                    asset.upper(), staleness, rpc_url,
                                )
                                rpc_idx += 1
                            elif price > sanity_min:
                                for buf in self._buffers_for_asset(asset):
                                    buf.add_chainlink_price(_ms_now(), price)
                                tick_count += 1
                                if tick_count == 1:
                                    logger.info("Chainlink %s: first price $%.2f (%.0fs fresh) via %s",
                                                asset.upper(), price, staleness, rpc_url)
                                self._chainlink_connected[asset] = True
                except Exception as exc:
                    logger.debug("Chainlink %s poll error (%s): %s", asset.upper(), rpc_url, exc)
                    rpc_idx += 1
                await asyncio.sleep(3.0)
        finally:
            self._chainlink_connected[asset] = False
            logger.info("Chainlink %s: %d ticks total", asset.upper(), tick_count)

    def _check_gap(self, source: str, ts_seconds: float) -> None:
        """Log if there's a gap > threshold since the last tick.

        Source keys are like ``binance_btc``, ``poly_btc-updown-5m-123``.
        """
        if source.startswith("binance"):
            last = self._last_binance_ts.get(source, 0.0)
            if last > 0:
                gap = ts_seconds - last
                if gap > GAP_THRESHOLD_SECONDS:
                    logger.warning("Gap detected in %s stream: %.1fs", source, gap)
            self._last_binance_ts[source] = ts_seconds
        elif source.startswith("poly"):
            last = self._last_poly_ts.get(source, 0.0)
            if last > 0:
                gap = ts_seconds - last
                if gap > GAP_THRESHOLD_SECONDS:
                    logger.warning("Gap detected in %s stream: %.1fs", source, gap)
            self._last_poly_ts[source] = ts_seconds

    async def _save_window(self, buffer: WindowBuffer, market: MarketInfo | None = None) -> None:
        """Save a completed window observation and raw ticks."""
        if not buffer.has_required_resolution_data():
            logger.warning(
                "Skipping %s: missing required Binance ticks for resolution",
                buffer.market.slug,
            )
            return

        obs = buffer.finalize()
        if obs.window_id in self._saved_window_ids:
            logger.warning("Duplicate window %s, skipping", obs.window_id)
            return

        self._saved_window_ids.add(obs.window_id)
        self._windows_recorded += 1

        # Update running stats
        if obs.avg_spread_cents is not None:
            self._total_spreads.append(obs.avg_spread_cents)
        depths = [d for d in [obs.avg_bid_depth_shares, obs.avg_ask_depth_shares] if d]
        self._total_depths.extend(depths)
        self._total_binance_ticks += obs.n_binance_ticks
        self._total_poly_ticks += obs.n_polymarket_ticks

        # Save observation
        try:
            with open(self._observations_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(obs), default=str) + "\n")
        except Exception as exc:
            logger.error("Failed to save observation: %s", exc)

        # Save raw ticks (compressed)
        date_str = _utcnow().strftime("%Y-%m-%d")
        tick_file = self._ticks_path / f"{date_str}.jsonl.gz"
        try:
            with gzip.open(tick_file, "at") as f:
                for tick in buffer.raw_ticks:
                    f.write(json.dumps({
                        "source": tick.source,
                        "ts_ms": tick.ts_ms,
                        "data": tick.data,
                        "window_id": obs.window_id,
                    }) + "\n")
        except Exception as exc:
            logger.error("Failed to save ticks: %s", exc)

        # Fire resolution callbacks
        if market is None:
            market = buffer.market
        for cb in self._resolution_callbacks:
            try:
                await cb(buffer.market.slug, buffer, market, obs)
            except Exception:
                logger.exception("Resolution callback error for %s", buffer.market.slug)

        logger.info(
            "Window %s: %d binance, %d poly, %d chainlink ticks | resolution=%s | spread=%.1f¢",
            obs.window_id,
            obs.n_binance_ticks,
            obs.n_polymarket_ticks,
            obs.n_chainlink_ticks,
            obs.resolution,
            obs.avg_spread_cents or 0.0,
        )

    async def _sleep(self, seconds: float) -> None:
        """Sleep but wake on stop."""
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
        except TimeoutError:
            pass

    def _write_status(self) -> None:
        """Persist a small heartbeat file that the dashboard can poll."""
        binance_assets = sorted(
            asset.upper()
            for asset, connected in self._binance_connected.items()
            if connected
        )
        polymarket_assets = sorted(
            {
                market.asset.upper()
                for slug, connected in self._polymarket_connected.items()
                if connected and (market := self._active_markets.get(slug)) is not None
            }
        )
        payload = {
            "updated_at_ms": _ms_now(),
            "active_window_count": len(self._active_buffers),
            "binance_connected_assets": binance_assets,
            "polymarket_connected_assets": polymarket_assets,
        }
        try:
            tmp_path = RECORDER_STATUS_PATH.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload), encoding="utf-8")
            tmp_path.replace(RECORDER_STATUS_PATH)
        except OSError as exc:
            logger.debug("Failed to write recorder status heartbeat: %s", exc)

    def get_status(self) -> dict[str, Any]:
        """Return current recording status for Telegram /phase0 command."""
        elapsed = (_utcnow() - self._started_at).total_seconds()
        days_running = elapsed / 86400
        days_needed = (self._target_windows / 288) if self._target_windows > 0 else 10.4
        windows_per_day = self._windows_recorded / days_running if days_running > 0.01 else 0

        # Estimate time to next milestone
        next_milestone = 1000
        for m in [500, 1000, 2000, 3000]:
            if self._windows_recorded < m:
                next_milestone = m
                break
        remaining_to_milestone = next_milestone - self._windows_recorded
        hours_to_milestone = (remaining_to_milestone / windows_per_day * 24) if windows_per_day > 0 else float("inf")

        # Active windows summary
        active_windows: list[dict[str, Any]] = []
        now = _utcnow()
        for slug, buf in self._active_buffers.items():
            market = self._active_markets.get(slug)
            if market:
                remaining = (market.window_end - now).total_seconds()
                active_windows.append({
                    "id": slug,
                    "asset": market.asset.upper(),
                    "duration": f"{market.duration_minutes}m",
                    "time_remaining_s": max(0, remaining),
                    "ticks": {
                        "binance": len(buf.binance_trades),
                        "polymarket": len(buf.polymarket_mid),
                        "chainlink": len(buf.chainlink_prices),
                    },
                })

        # Active feeds
        active_feeds: dict[str, dict[str, bool]] = {}
        for asset in set(self._binance_connected) | set(self._chainlink_connected):
            active_feeds[asset.upper()] = {
                "binance": self._binance_connected.get(asset, False),
                "chainlink": self._chainlink_connected.get(asset, False),
            }

        avg_spread = (
            sum(self._total_spreads) / len(self._total_spreads)
            if self._total_spreads else None
        )
        avg_depth = (
            sum(self._total_depths) / len(self._total_depths)
            if self._total_depths else None
        )
        avg_bticks = (
            self._total_binance_ticks / self._windows_recorded
            if self._windows_recorded > 0 else None
        )
        avg_pticks = (
            self._total_poly_ticks / self._windows_recorded
            if self._windows_recorded > 0 else None
        )

        return {
            "windows_recorded": self._windows_recorded,
            "target_windows": self._target_windows,
            "days_running": round(days_running, 1),
            "days_needed": round(days_needed, 1),
            "windows_per_day": round(windows_per_day, 1),
            "active_windows": active_windows,
            "active_feeds": active_feeds,
            "preliminary": {
                "avg_spread_cents": round(avg_spread, 1) if avg_spread else None,
                "avg_depth_shares": round(avg_depth, 0) if avg_depth else None,
                "avg_binance_ticks_per_window": round(avg_bticks, 0) if avg_bticks else None,
                "avg_poly_ticks_per_window": round(avg_pticks, 0) if avg_pticks else None,
            },
            "next_milestone": next_milestone,
            "hours_to_milestone": round(hours_to_milestone, 1) if hours_to_milestone < 999 else None,
        }


__all__ = [
    "FiveMinRecorder",
    "MarketInfo",
    "WindowBuffer",
    "WindowObservation",
    "discover_5min_btc_markets",
    "discover_all_markets",
]
