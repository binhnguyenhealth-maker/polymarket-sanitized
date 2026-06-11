"""Phase 1 paper trading engine for maker-order paper simulation."""
from __future__ import annotations

import hashlib
import json as _json
import logging
import math
import random
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from polybot.research.paper_trade_store import PaperOrder, PaperTradeStore
from polybot.research.post_fill_policy import FillContext, PolicyParams, decide
from polybot.research.strategy_config import BiasTracker, Signal
from polybot.costs import dynamic_taker_fee_rate
from polybot.research.strategy_sim import TICK_SIZE, build_snapshot_from_buffer

if TYPE_CHECKING:
    from polybot.research.five_min_recorder import MarketInfo, WindowBuffer, WindowObservation

logger = logging.getLogger(__name__)

# Strict filter thresholds for shadow-tagging (passes_strict_filter).
# Trades that pass BOTH are tagged True; used to compare wide vs strict filtering.
STRICT_MIN_SIGNAL_EDGE = 0.20
STRICT_MAX_SPREAD_CENTS = 3.0


def _oca_ab_assignment(slug: str, ab_pct: float) -> bool:
    """Return True if this slug is in the OCA-treatment arm, else False.

    Deterministic per slug so every lane sees the same assignment and
    re-running the audit reproduces the same split. Defaults to always-on
    (True) when ``ab_pct >= 100.0`` — no randomization, current behavior.

    When ``ab_pct < 100.0`` (randomized A/B enabled), uses the first 8 hex
    chars of md5(slug) to select a bucket in [0.00, 100.00). Windows with
    bucket < ab_pct are in treatment (OCA), the rest are control (taker-
    only). Independent of lane count — the paper engine's slug dedup
    ensures taker fires once per slug regardless of OCA outcome.
    """
    if ab_pct >= 100.0:
        return True
    if ab_pct <= 0.0:
        return False
    h = int(hashlib.md5(slug.encode()).hexdigest()[:8], 16)
    bucket = (h % 10_000) / 100.0  # [0.00, 100.00)
    return bucket < ab_pct


class AssetRegimeTracker:
    """Rolling per-asset win-rate tracker for regime-change detection.

    Maintains a deque of last *window* resolved outcomes per asset.
    After each resolution, checks if the rolling WR crosses warning
    thresholds, indicating a regime shift (like SOL going from 44%
    to 79% WR mid-session).

    Pure observer -- never modifies trade logic.
    """

    def __init__(
        self,
        window: int = 30,
        warn_low: float = 0.45,
        warn_high: float = 0.75,
        log_every: int = 10,
    ) -> None:
        self._window = window
        self._warn_low = warn_low
        self._warn_high = warn_high
        self._log_every = log_every
        self._outcomes: dict[str, deque[bool]] = {}  # asset -> deque of wins
        self._total_resolutions = 0

    def record(self, asset: str, won: bool) -> None:
        """Record a resolution outcome and check for regime warnings."""
        if asset not in self._outcomes:
            self._outcomes[asset] = deque(maxlen=self._window)
        self._outcomes[asset].append(won)
        self._total_resolutions += 1

        dq = self._outcomes[asset]
        n = len(dq)
        if n >= 10:  # need minimum sample before alerting
            wr = sum(dq) / n
            if wr < self._warn_low:
                logger.warning(
                    "REGIME ALERT [%s]: rolling WR %.1f%% (%d/%d last %d) -- below %.0f%% threshold",
                    asset.upper(), wr * 100, sum(dq), n, n, self._warn_low * 100,
                )
            elif wr > self._warn_high:
                logger.warning(
                    "REGIME ALERT [%s]: rolling WR %.1f%% (%d/%d last %d) -- above %.0f%% threshold",
                    asset.upper(), wr * 100, sum(dq), n, n, self._warn_high * 100,
                )

        if self._total_resolutions % self._log_every == 0:
            self._log_all_assets()

    def _log_all_assets(self) -> None:
        parts = []
        for asset in sorted(self._outcomes):
            dq = self._outcomes[asset]
            n = len(dq)
            if n == 0:
                continue
            wr = sum(dq) / n
            parts.append(f"{asset.upper()}={wr:.0%}({n})")
        if parts:
            logger.info("REGIME STATS [%d total]: %s", self._total_resolutions, " | ".join(parts))

    def get_asset_wr(self, asset: str) -> float | None:
        """Return current rolling WR for an asset, or None if no data."""
        dq = self._outcomes.get(asset)
        if not dq:
            return None
        return sum(dq) / len(dq)


def _ms_now() -> int:
    return int(time.time() * 1000)


class PaperTradingEngine:
    """Subscribes to recorder callbacks and manages maker paper orders.

    Lifecycle per window:
      1. on_entry: build snapshot -> generate signal -> post maker bid
      2. check_fills: monitor poly book -> detect maker fills
      3. on_resolution: compute PnL from resolution
    """

    def __init__(
        self,
        store: PaperTradeStore,
        strategy: Any,  # StrategyConfig
        *,
        notifier: Any | None = None,
        entry_time_s: int = 120,
        flatten_time_s: int = 270,
        size_usd: float = 5.0,
        size_shares: float | None = None,
        # half_spread: if None (default), read from strategy.half_spread (source
        # of truth). Explicit numeric passes for tests that construct the engine
        # directly. CLAUDE.md §Config Change Verification: a value appearing in
        # 2+ files is a drift risk; this constructor now defers to
        # strategy_config.StrategyConfig.half_spread unless overridden.
        half_spread: float | None = None,
        informed_alpha: float = 0.15,
        max_entry_price: float = 0.95,
        latency_ms: int = 300,
        derivatives_fetcher: Any | None = None,
        shared_entry_slugs: set[str] | None = None,
        position_sizer: Any | None = None,
        consolidator: Any | None = None,
    ) -> None:
        self.store = store
        self.strategy = strategy
        self.notifier = notifier
        self._derivatives_fetcher = derivatives_fetcher
        self._shared_entry_slugs = shared_entry_slugs
        self.position_sizer = position_sizer
        self.consolidator = consolidator
        self.entry_time_s = entry_time_s
        self.flatten_time_s = flatten_time_s
        self.size_usd = size_usd
        self.size_shares = size_shares
        # Source of truth for half_spread: strategy_config. Engine fallback only
        # if strategy lacks the attr (shouldn't happen with StrategyConfig).
        if half_spread is None:
            half_spread = getattr(strategy, "half_spread", 0.03)
        self.half_spread = half_spread
        self.informed_alpha = informed_alpha
        self.max_entry_price = max_entry_price
        self.latency_ms = latency_ms  # simulated order submission latency
        self.post_fill_policy_params = PolicyParams()
        # Rebuild from ALL journal "create" slugs (not just active orders) to prevent
        # duplicate orders after restart when an order was already resolved/expired/voided.
        self._entry_slugs: set[str] = self.store.get_all_created_slugs()
        # Also include active orders (in case journal is missing/corrupt)
        for order in self.store.get_active_orders():
            if getattr(order, "slug", ""):
                self._entry_slugs.add(order.slug)
        # Deferred entries: slugs where on_entry fired before strategy's entry time
        self._deferred_entries: set[str] = set()
        # Bias tracker: rebuild from journal resolutions for bias correction
        self.bias_tracker = self._rebuild_bias_tracker()
        # Per-asset regime tracker: detect WR regime shifts in real time
        self.regime_tracker = self._rebuild_regime_tracker()
        # Sweep stale PENDING/FILLED orders left from previous runs
        self._sweep_stale_orders()

    def _sweep_stale_orders(self) -> None:
        """Sweep stale PENDING/FILLED orders on startup.

        Staleness rule: window_start + (duration_minutes * 60s) + 5 min buffer < now.
        - Stale PENDING -> EXPIRED  (via store.mark_expired)
        - Stale FILLED  -> VOIDED   (via store.mark_voided, pnl=0.0)
        """
        from datetime import datetime as _dt, timezone as _tz

        now_ms = _ms_now()
        BUFFER_MS = 300_000  # 5 minutes grace

        swept = {"expired": 0, "voided": 0}
        for order in list(self.store.get_active_orders()):
            # Parse window_start_iso -> ms
            ws_iso = order.window_start_iso
            if not ws_iso:
                continue
            try:
                ws_dt = _dt.fromisoformat(ws_iso)
                if ws_dt.tzinfo is None:
                    ws_dt = ws_dt.replace(tzinfo=_tz.utc)
                ws_ms = int(ws_dt.timestamp() * 1000)
            except (ValueError, TypeError):
                continue

            dur = order.duration_minutes or 5
            window_end_ms = ws_ms + (dur * 60 * 1000) + BUFFER_MS
            if now_ms <= window_end_ms:
                continue  # Still within active window + buffer

            if order.status == "PENDING":
                order.resolution = "expired_startup_sweep"
                self.store.mark_expired(order.order_id)
                swept["expired"] += 1
            elif order.status == "FILLED":
                order.resolution = "voided_startup_sweep"
                order.pnl = 0.0
                self.store.mark_voided(order.order_id)
                swept["voided"] += 1

        if swept["expired"] or swept["voided"]:
            self.store.save_state()
            logger.info(
                "Startup orphan sweep: expired=%d pending, voided=%d filled",
                swept["expired"], swept["voided"],
            )

    def _rebuild_bias_tracker(self) -> BiasTracker:
        """Rebuild bias tracker from journal resolve events."""
        import json
        tracker = BiasTracker()
        journal_path = self.store._journal_path
        if journal_path.exists():
            for line in journal_path.open(encoding="utf-8"):
                try:
                    entry = json.loads(line.strip())
                    if entry.get("event") == "resolve":
                        order = entry.get("order", {})
                        asset = order.get("asset", "")
                        resolution = order.get("resolution", "")
                        if asset and resolution in ("UP", "DOWN"):
                            tracker.add(asset, resolution)
                except (json.JSONDecodeError, KeyError):
                    continue
        logger.info("Bias tracker rebuilt: %d resolutions, rolling bias=%.3f",
                    tracker.total_count(), tracker.rolling_bias())
        return tracker

    def _rebuild_regime_tracker(self) -> AssetRegimeTracker:
        """Rebuild per-asset regime tracker from journal resolve events."""
        import json
        tracker = AssetRegimeTracker()
        journal_path = self.store._journal_path
        if journal_path.exists():
            for line in journal_path.open(encoding="utf-8"):
                try:
                    entry = json.loads(line.strip())
                    if entry.get("event") == "resolve":
                        order = entry.get("order", {})
                        asset = order.get("asset", "")
                        pnl = float(order.get("pnl", 0) or 0)
                        if asset:
                            tracker.record(asset, pnl > 0)
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue
        logger.info("Regime tracker rebuilt: %d resolutions across %d assets",
                    tracker._total_resolutions, len(tracker._outcomes))
        return tracker

    def _get_entry_time(self, market: "MarketInfo") -> int:
        """Duration-aware entry time."""
        getter = getattr(self.strategy, "get_entry_time", None)
        if getter:
            return getter(market.duration_minutes)
        return self.entry_time_s

    def _get_flatten_time(self, market: "MarketInfo") -> int:
        """Duration-aware flatten time."""
        getter = getattr(self.strategy, "get_flatten_time", None)
        if getter:
            return getter(market.duration_minutes)
        return self.flatten_time_s

    def _bayesian_post_fill_update(
        self,
        prior: float,
        direction: str,
        alpha: float | None = None,
    ) -> float:
        """Update fair value belief after observing a maker fill."""
        if alpha is None:
            alpha = self.informed_alpha
        if alpha <= 0.0 or alpha >= 1.0:
            return prior

        prior = max(0.001, min(prior, 0.999))
        likelihood_ratio = (1.0 - alpha) / (1.0 + alpha)

        if direction == "BUY_YES":
            prior_odds = prior / (1.0 - prior)
            posterior_odds = prior_odds * likelihood_ratio
            return round(posterior_odds / (1.0 + posterior_odds), 4)

        prior_no = 1.0 - prior
        prior_odds_no = prior_no / prior
        posterior_odds_no = prior_odds_no * likelihood_ratio
        posterior_no = posterior_odds_no / (1.0 + posterior_odds_no)
        return round(1.0 - posterior_no, 4)

    def _compute_size_shares(self, price: float) -> float:
        """Use fixed shares when configured, otherwise derive shares from notional."""
        if self.size_shares is not None:
            return round(self.size_shares, 2)
        return round(self.size_usd / price, 2) if price > 0 else 0.0

    @staticmethod
    def _book_state_at(buf: "WindowBuffer", ts_ms: int) -> dict[str, float | None]:
        """Extract the latest Polymarket book state at or before a timestamp."""
        bids = [b for t, b in getattr(buf, "polymarket_best_bid", []) if t <= ts_ms and b > 0]
        asks = [a for t, a in getattr(buf, "polymarket_best_ask", []) if t <= ts_ms and a > 0]
        bid_depths = [d for t, d in getattr(buf, "polymarket_bid_depth", []) if t <= ts_ms and d > 0]
        ask_depths = [d for t, d in getattr(buf, "polymarket_ask_depth", []) if t <= ts_ms and d > 0]

        best_bid = bids[-1] if bids else None
        best_ask = asks[-1] if asks else None
        bid_depth = bid_depths[-1] if bid_depths else None
        ask_depth = ask_depths[-1] if ask_depths else None

        mid = None
        spread_cents = None
        if best_bid is not None and best_ask is not None:
            mid = round((best_bid + best_ask) / 2.0, 4)
            spread_cents = round((best_ask - best_bid) * 100.0, 1)

        imbalance = None
        if bid_depth is not None and ask_depth is not None and (bid_depth + ask_depth) > 0:
            imbalance = round((bid_depth - ask_depth) / (bid_depth + ask_depth), 4)

        return {
            "bid": best_bid,
            "ask": best_ask,
            "mid": mid,
            "spread_cents": spread_cents,
            "bid_depth": bid_depth,
            "ask_depth": ask_depth,
            "imbalance": imbalance,
        }

    @staticmethod
    def _walk_the_book_fill(
        book_levels: list[tuple[float, float]],
        order_shares: float,
    ) -> float | None:
        """Walk the orderbook to compute a realistic VWAP fill price.

        Args:
            book_levels: sorted price levels [(price, size), ...].
                         For BUY_YES: asks sorted lowest-first.
                         For BUY_NO: bids sorted highest-first (we invert later).
            order_shares: number of shares to fill.

        Returns:
            VWAP fill price, or None if insufficient liquidity.
        """
        if not book_levels or order_shares <= 0:
            return None
        remaining = order_shares
        total_cost = 0.0
        for price, size in book_levels:
            fill_at_level = min(remaining, size)
            total_cost += fill_at_level * price
            remaining -= fill_at_level
            if remaining <= 0:
                break
        if remaining > 0:
            return None  # insufficient liquidity
        return round(total_cost / order_shares, 4)

    @staticmethod
    def _binance_price_at(buf: "WindowBuffer", ts_ms: int) -> float | None:
        """Get the latest Binance trade price at or before a timestamp."""
        prices = [tick[1] for tick in getattr(buf, "binance_trades", []) if tick[0] <= ts_ms and tick[1] > 0]
        return prices[-1] if prices else None

    @staticmethod
    def _fill_context_from_order(order: PaperOrder) -> FillContext | None:
        if (
            order.fair_value is None
            or order.posterior_after_fill is None
            or order.post_fill_edge is None
        ):
            return None

        fill_price = order.fill_price if order.fill_price is not None else order.limit_price
        return FillContext(
            direction=order.direction,
            fill_price=fill_price,
            fair_value=order.fair_value,
            posterior_after_fill=order.posterior_after_fill,
            post_fill_edge=order.post_fill_edge,
            adversely_selected=bool(order.adversely_selected),
            seconds_resting=order.seconds_resting or 0.0,
            poly_mid_at_fill=order.poly_mid_at_fill,
            spread_cents_at_fill=order.spread_cents_at_fill,
            depth_imbalance_at_fill=order.depth_imbalance_at_fill,
            binance_move_since_entry_bps=order.binance_move_since_entry_bps,
            post_fill_move_5s_bps=order.post_fill_move_5s_bps,
            post_fill_move_15s_bps=order.post_fill_move_15s_bps,
            post_fill_move_30s_bps=order.post_fill_move_30s_bps,
        )

    def _record_post_fill_action(self, slug: str, order: PaperOrder) -> bool:
        ctx = self._fill_context_from_order(order)
        if ctx is None:
            return False

        prior_action = order.post_fill_action
        action = decide(ctx, self.post_fill_policy_params)
        order.post_fill_action = action.action

        if prior_action != action.action:
            logger.info(
                "PAPER ACTION: %s %s -> %s (%s)",
                slug,
                order.direction,
                action.action,
                action.reason,
            )
            return True
        return False

    # on_discovery is defined below (after _place_paper_order) with OCA limit ladder logic

    async def on_entry(self, slug: str, buf: "WindowBuffer", market: "MarketInfo") -> None:
        """Called once per window at entry_time_s. Post maker limit bid at fair value minus spread.

        If the recorder fires this callback before the strategy's entry time
        (e.g. recorder threshold=180s, strategy wants 360s), the slug is deferred
        and will be processed in check_fills when enough time has passed.
        """
        # Hard dedup: one order per slug per session
        if slug in self._entry_slugs or self.store.get_orders_for_slug(slug):
            self._entry_slugs.add(slug)
            return
        self._entry_slugs.add(slug)

        # Asset allowlist filter
        allowlist = getattr(self.strategy, "asset_allowlist", ())
        if allowlist and market.asset not in allowlist:
            logger.debug("Paper [%s]: asset %s not in allowlist, skipping", slug, market.asset)
            return

        # Asset blocklist filter
        blocklist = getattr(self.strategy, "asset_blocklist", ())
        if blocklist and market.asset in blocklist:
            logger.debug("Paper [%s]: asset %s in blocklist, skipping", slug, market.asset)
            return

        # Asset+duration blocklist filter
        ad_blocklist = getattr(self.strategy, "asset_duration_blocklist", ())
        if ad_blocklist and (market.asset, market.duration_minutes) in ad_blocklist:
            logger.debug("Paper [%s]: %s-%dm in blocklist, skipping", slug, market.asset, market.duration_minutes)
            return

        # Defer if recorder fired before strategy's entry time
        entry_time = self._get_entry_time(market)
        ws_ms = int(market.window_start.timestamp() * 1000)
        elapsed = (_ms_now() - ws_ms) / 1000.0
        if elapsed < entry_time:
            self._deferred_entries.add(slug)
            logger.debug("Paper [%s]: deferring entry (elapsed=%.0fs < entry_time=%ds)",
                         slug, elapsed, entry_time)
            return

        derivatives = None
        if self._derivatives_fetcher is not None:
            derivatives = self._derivatives_fetcher.get_snapshot(market.asset)
        snap = build_snapshot_from_buffer(buf, market, entry_time, derivatives=derivatives)
        if snap is None:
            logger.debug("Paper [%s]: insufficient data for snapshot", slug)
            return

        await self._execute_entry(slug, buf, market, snap)

    async def _execute_entry(self, slug: str, buf: "WindowBuffer", market: "MarketInfo", snap: Any) -> None:
        """Generate signals and place paper orders. Shared by on_entry and deferred entry."""
        entry_time = self._get_entry_time(market)

        # Phase 5: signal consolidation — pick the single best signal across lanes
        if self.consolidator is not None:
            midpoint_getter = getattr(self.strategy, "compute_midpoint", None)
            midpoint = midpoint_getter(market.asset, self.bias_tracker) if midpoint_getter else 0.50
            result = self.consolidator.select_best(snap, bias_tracker=self.bias_tracker)
            if result is None:
                self.store.record_pass()
                self.store.save_state()
                return
            signal = result.selected_signal
            model_name = result.selected_lane
            # Apply direction_blocklist + buy_yes_asset_allowlist
            # (same gates as the multi-lane path below).
            direction_blocklist = getattr(self.strategy, "direction_blocklist", frozenset())
            buy_yes_allowlist = getattr(self.strategy, "buy_yes_asset_allowlist", None)
            if signal.direction in direction_blocklist:
                logger.info(
                    "Paper [%s/%s]: direction-blocklisted %s edge=%.4f (consolidator)",
                    slug, model_name, signal.direction, signal.edge,
                )
                self.store.record_pass()
                self.store.save_state()
                return
            if (signal.direction == "BUY_YES" and buy_yes_allowlist is not None
                    and market.asset not in buy_yes_allowlist):
                logger.info(
                    "Paper [%s/%s]: BUY_YES blocked — asset '%s' not in allowlist %s (consolidator)",
                    slug, model_name, market.asset, sorted(buy_yes_allowlist),
                )
                self.store.record_pass()
                self.store.save_state()
                return
            if signal.direction == "BUY_YES":
                fair_value = midpoint + signal.edge
            else:
                fair_value = midpoint - signal.edge
            await self._place_paper_order(
                slug, buf, market, snap, signal, fair_value, midpoint,
                entry_time, model_name,
            )
            return

        # Run all 3 signal models — each gets its own paper order
        all_signals_getter = getattr(self.strategy, "generate_all_signals", None)
        if all_signals_getter:
            all_signals = all_signals_getter(snap, bias_tracker=self.bias_tracker)
        else:
            sig = self.strategy.generate_signal(snap, bias_tracker=self.bias_tracker)
            all_signals = {"momentum": sig}

        midpoint_getter = getattr(self.strategy, "compute_midpoint", None)
        midpoint = midpoint_getter(market.asset, self.bias_tracker) if midpoint_getter else 0.50

        # Check if ANY model wants to trade
        any_active = any(s.direction != "PASS" for s in all_signals.values())
        if not any_active:
            self.store.record_pass()
            self.store.save_state()
            return

        # Only create orders for models with real signals (skip PASS).
        # Apply direction_blocklist (legacy universal) + buy_yes_asset_
        # allowlist (per-asset BUY_YES gate, evidence-based 2026-04-22).
        direction_blocklist = getattr(self.strategy, "direction_blocklist", frozenset())
        buy_yes_allowlist = getattr(self.strategy, "buy_yes_asset_allowlist", None)
        orders_before = len(self.store.get_active_orders())
        for model_name, signal in all_signals.items():
            if signal.direction == "PASS":
                continue
            if signal.direction in direction_blocklist:
                logger.info(
                    "Paper [%s/%s]: direction-blocklisted %s edge=%.4f",
                    slug, model_name, signal.direction, signal.edge,
                )
                continue
            # Per-asset BUY_YES gate. If allowlist is set (non-None) and
            # market.asset is NOT in it, BUY_YES is blocked.
            if signal.direction == "BUY_YES" and buy_yes_allowlist is not None:
                if market.asset not in buy_yes_allowlist:
                    logger.info(
                        "Paper [%s/%s]: BUY_YES blocked — asset '%s' not in "
                        "allowlist %s (edge=%.4f)",
                        slug, model_name, market.asset,
                        sorted(buy_yes_allowlist), signal.edge,
                    )
                    continue
            if signal.direction == "BUY_YES":
                fair_value = midpoint + signal.edge
            else:
                fair_value = midpoint - signal.edge
            await self._place_paper_order(
                slug, buf, market, snap, signal, fair_value, midpoint,
                entry_time, model_name,
            )

        # If all orders were rejected (e.g. crossed book), record as pass
        if len(self.store.get_active_orders()) == orders_before:
            self.store.record_pass()
            self.store.save_state()

    async def _place_paper_order(
        self, slug: str, buf: "WindowBuffer", market: "MarketInfo",
        snap: Any, signal: Any, fair_value: float, midpoint: float,
        entry_time: int, model_name: str,
    ) -> None:
        """Place a paper order. Fill mode is per-signal:

        - taker: fill immediately at current best ask/bid (momentum)
        - maker: post limit order below ask, wait for fill (reversion)
        """
        create_ms = _ms_now()
        ws_ms = int(market.window_start.timestamp() * 1000)
        book = self._book_state_at(buf, create_ms)
        active_half_spread = self.half_spread
        fill_mode = getattr(signal, "fill_mode", "taker")
        crossed = False

        if fill_mode == "taker":
            # Taker: simulate realistic fill by walking the live orderbook.
            # Falls back to best bid/ask if full book not available.
            live_bids = getattr(buf, "live_book_bids", [])
            live_asks = getattr(buf, "live_book_asks", [])
            book_age_ms = create_ms - getattr(buf, "live_book_ts_ms", 0)

            # Preliminary price for size computation
            if signal.direction == "BUY_YES":
                prelim_price = book["ask"]
                if prelim_price is None or prelim_price <= 0 or prelim_price >= 1.0:
                    logger.debug("Paper [%s/%s]: no valid ask for taker BUY_YES", slug, model_name)
                    return
            else:
                current_bid = book["bid"]
                if current_bid is None or current_bid <= 0:
                    logger.debug("Paper [%s/%s]: no valid bid for taker BUY_NO", slug, model_name)
                    return
                prelim_price = round(1.0 - current_bid, 4)
                if prelim_price <= 0 or prelim_price >= 1.0:
                    return

            order_shares = self._compute_size_shares(prelim_price)

            # Walk-the-book fill: use full orderbook if fresh (< 5s old)
            if live_asks and live_bids and book_age_ms < 5000:
                if signal.direction == "BUY_YES":
                    # Walk the ask side — buy YES shares
                    vwap = self._walk_the_book_fill(live_asks, order_shares)
                else:
                    # Walk the bid side — for BUY_NO, we need the NO ask = 1 - YES bid
                    # Convert YES bids to NO asks: NO price = 1 - YES_bid, sorted lowest first
                    no_asks = sorted(
                        [(round(1.0 - p, 4), s) for p, s in live_bids if p > 0],
                        key=lambda x: x[0],
                    )
                    vwap = self._walk_the_book_fill(no_asks, order_shares)

                if vwap is None:
                    logger.info(
                        "Paper [%s/%s]: insufficient liquidity for %.1f shares %s",
                        slug, model_name, order_shares, signal.direction,
                    )
                    return
                fill_price = vwap
            else:
                # Fallback: best price + crude slippage (for when full book isn't available)
                fill_price = round(prelim_price, 4)
                relevant_depth = book.get("ask_depth") if signal.direction == "BUY_YES" else book.get("bid_depth")
                if relevant_depth and relevant_depth > 0:
                    depth_pct = order_shares / relevant_depth
                    if depth_pct > 0.10:
                        slippage_ticks = max(1, round(depth_pct * 10))
                        fill_price = round(fill_price + slippage_ticks * TICK_SIZE, 4)

            # Latency penalty: add 1 tick to simulate order submission delay
            if self.latency_ms > 0:
                fill_price = round(fill_price + TICK_SIZE, 4)

            limit_price = fill_price
        else:
            # Maker: post limit below ask, wait for fill in check_fills
            fill_price = None
            spread_options = getattr(self.strategy, "spread_exploration", ())
            if spread_options:
                active_half_spread = random.choice(spread_options)

            if signal.direction == "BUY_YES":
                limit_price = math.floor((fair_value - active_half_spread) / TICK_SIZE) * TICK_SIZE
            else:
                no_fv = 1.0 - fair_value
                limit_price = math.floor((no_fv - active_half_spread) / TICK_SIZE) * TICK_SIZE
            limit_price = round(max(TICK_SIZE, min(limit_price, 1.0 - TICK_SIZE)), 4)

            # Crossing check
            if signal.direction == "BUY_YES":
                current_ask = book["ask"]
                if current_ask is not None and current_ask > 0 and limit_price >= current_ask:
                    crossed = True
                    limit_price = round(current_ask - TICK_SIZE, 4)
                    if limit_price < TICK_SIZE:
                        logger.debug("Paper [%s/%s]: maker bid would cross book, skipping", slug, model_name)
                        return
            else:
                current_bid = book["bid"]
                if current_bid is not None and current_bid > 0:
                    no_ask = 1.0 - current_bid
                    if limit_price >= no_ask:
                        crossed = True
                        limit_price = round(no_ask - TICK_SIZE, 4)
                        if limit_price < TICK_SIZE:
                            logger.debug("Paper [%s/%s]: maker NO bid would cross book, skipping", slug, model_name)
                            return

        # EV filter: skip trades where limit_price > calibrated accuracy.
        # This enforces positive expected value given the calibrated
        # direction-split accuracy table and the fill price.
        #
        # Per-asset base-rate correction still applies: if asset resolves DOWN
        # 62% of the time, BUY_NO accuracy is boosted and BUY_YES accuracy is
        # penalized. Requires 30+ resolutions for that asset.
        est_acc = getattr(signal, "estimated_accuracy", None)
        if est_acc is not None:
            if self.bias_tracker is not None:
                asset_count = sum(1 for a, _ in self.bias_tracker.resolutions if a == market.asset)
                if asset_count >= 30:
                    base_rate = self.bias_tracker.asset_bias(market.asset)
                    if signal.direction == "BUY_YES":
                        est_acc = est_acc * (base_rate / 0.50)
                    else:
                        est_acc = est_acc * ((1.0 - base_rate) / 0.50)
                    est_acc = max(0.01, min(est_acc, 0.99))  # clamp to [1%, 99%]
            # EV filter RE-ENABLED 2026-04-22 per shadow backtest (commit pending).
            # Script: scripts/ev_filter_shadow_backtest.py on n=402 resolved
            # bucketed trades showed T=0.0 filter keeps 109 (27%) trades with
            # net PnL +$138 vs rejects 293 (73%) with net PnL -$97. BUY_NO
            # isolated effect: +$70 improvement.
            #
            # Previous disabling (2026-04-13) was based on old contaminated
            # calibration (pre-wave1-1, pre-E6). With current direction-split
            # tables + T1-clean data, the filter correctly separates positive-
            # EV from negative-EV trades. See pre-reg E6 for the calibration
            # methodology and coordination/claude_ev_filter_reenable_
            # 2026-04-22.md for the shadow-backtest evidence.
            ev = est_acc - limit_price
            if ev < 0:
                logger.info(
                    "Paper [%s/%s]: EV-filtered %s edge=%.4f est_acc=%.4f "
                    "limit=%.4f ev=%+.4f",
                    slug, model_name, signal.direction, signal.edge,
                    est_acc, limit_price, ev,
                )
                return
        # Direction-aware entry price cap (P1).
        # Precedence: side-specific cap > generic lane cap > engine backstop.
        lane_max = getattr(self.strategy, "max_entry_price", None)
        effective_max = self.max_entry_price  # engine backstop (0.95)
        if lane_max is not None:
            effective_max = min(float(lane_max), effective_max)

        if signal.direction == "BUY_YES":
            lane_yes = getattr(self.strategy, "max_entry_price_yes", None)
            if lane_yes is not None:
                effective_max = min(float(lane_yes), self.max_entry_price)
        elif signal.direction == "BUY_NO":
            lane_no = getattr(self.strategy, "max_no_fill_price", None)
            if lane_no is not None:
                effective_max = min(float(lane_no), self.max_entry_price)

        if limit_price > effective_max:
            logger.info(
                "Paper [%s/%s]: price-filtered %s @ $%.2f > max $%.2f",
                slug, model_name, signal.direction, limit_price, effective_max,
            )
            return
        min_price = getattr(self.strategy, "min_entry_price", None)
        if min_price is not None and limit_price < min_price:
            logger.debug(
                "Paper [%s/%s]: price too cheap %s @ $%.2f < min $%.2f",
                slug, model_name, signal.direction, limit_price, min_price,
            )
            return
        spread_c = book.get("spread_cents")
        max_spread = getattr(self.strategy, "max_spread_at_create_c", None)
        if max_spread is not None and spread_c is not None and spread_c >= max_spread:
            logger.info(
                "Paper [%s/%s]: wide spread %.1fc >= %.1fc, skipping",
                slug, model_name, spread_c, max_spread,
            )
            return
        sig_conf = getattr(signal, "confidence", 1.0)
        min_conf = getattr(self.strategy, "min_confidence_5m", None)
        if min_conf is not None and market.duration_minutes == 5 and sig_conf < min_conf:
            logger.info(
                "Paper [%s/%s]: low confidence %.2f < %.2f for 5m, skipping",
                slug, model_name, sig_conf, min_conf,
            )
            return
        min_conf_any = getattr(self.strategy, "min_signal_confidence", None)
        if min_conf_any is not None and sig_conf < min_conf_any:
            logger.debug(
                "Paper [%s/%s]: confidence %.2f < min %.2f, skipping",
                slug, model_name, sig_conf, min_conf_any,
            )
            return
        # Signal edge filter: skip trades with insufficient estimated edge
        min_sig_edge = getattr(self.strategy, "min_signal_edge", None)
        if min_sig_edge is not None and getattr(signal, "edge", 0.0) < min_sig_edge:
            logger.info(
                "Paper [%s/%s]: edge %.4f < min_signal_edge %.4f, skipping",
                slug, model_name, signal.edge, min_sig_edge,
            )
            return

        # Phase 4: Kelly position sizing (gated by KELLY_SIZING_ENABLED)
        if self.position_sizer is not None:
            utc_hour = None
            if hasattr(market, "window_start") and market.window_start:
                utc_hour = market.window_start.hour
            size_result = self.position_sizer.compute_size(
                estimated_accuracy=getattr(signal, "estimated_accuracy", None),
                market_price=limit_price,
                regime_sizing_mult=getattr(signal, "regime_sizing_mult", 1.0),
                asset=market.asset,
                utc_hour=utc_hour,
                confidence=getattr(signal, "confidence", 1.0),
            )
            size_shares = size_result.size_shares
        else:
            size_shares = self._compute_size_shares(limit_price)

        t_df_used = None
        if getattr(self.strategy, "use_t_distribution", False):
            t_df_used = getattr(self.strategy, "t_df_default", None)
            if getattr(self.strategy, "t_df_from_kurtosis", False):
                excess = getattr(snap, "excess_kurtosis_to_entry", None)
                if excess is not None and t_df_used is not None:
                    if not math.isfinite(excess):
                        t_df_used = getattr(self.strategy, "t_df_default", None)
                    elif excess <= 0.0:
                        t_df_used = 100.0
                    else:
                        t_df_used = max(4.01, 6.0 / excess + 4.0)
        if isinstance(t_df_used, (int, float)):
            t_df_used = round(float(t_df_used), 4)

        order = PaperOrder(
            order_id=PaperOrder.new_id(),
            slug=slug,
            asset=market.asset,
            duration_minutes=market.duration_minutes,
            window_start_iso=market.window_start.isoformat(),
            direction=signal.direction,
            limit_price=round(limit_price, 4),
            size_shares=size_shares,
            signal_edge=round(signal.edge, 4),
            signal_confidence=round(signal.confidence, 4),
            created_at_ms=create_ms,
            status="PENDING",
            fair_value=round(fair_value, 4),
            px_open=round(snap.px_open, 6) if getattr(snap, "px_open", None) is not None else None,
            px_at_entry=(
                round(snap.px_at_entry, 6)
                if getattr(snap, "px_at_entry", None) is not None
                else None
            ),
            realized_vol=(
                round(snap.realized_vol_to_entry, 6)
                if getattr(snap, "realized_vol_to_entry", None) is not None
                else None
            ),
            ewma_vol=(
                round(snap.ewma_vol_to_entry, 6)
                if getattr(snap, "ewma_vol_to_entry", None) is not None
                else None
            ),
            excess_kurtosis=(
                round(snap.excess_kurtosis_to_entry, 4)
                if getattr(snap, "excess_kurtosis_to_entry", None) is not None
                else None
            ),
            t_df_used=t_df_used,
            poly_bid_at_create=round(book["bid"], 4) if book["bid"] is not None else None,
            poly_ask_at_create=round(book["ask"], 4) if book["ask"] is not None else None,
            poly_mid_at_create=book["mid"],
            spread_cents_at_create=book["spread_cents"],
            bid_depth_at_create=(
                round(book["bid_depth"], 1) if book["bid_depth"] is not None else None
            ),
            ask_depth_at_create=(
                round(book["ask_depth"], 1) if book["ask_depth"] is not None else None
            ),
            depth_imbalance_at_create=book["imbalance"],
            half_spread_used=round(active_half_spread, 4),
            quote_mode=model_name,
            crossed_book=False,
            secs_into_window=round((create_ms - ws_ms) / 1000.0, 1),
            fill_mode=fill_mode,
            estimated_accuracy=getattr(signal, "estimated_accuracy", None),
            passes_strict_filter=(
                signal.edge >= STRICT_MIN_SIGNAL_EDGE
                and (book["spread_cents"] is not None and book["spread_cents"] <= STRICT_MAX_SPREAD_CENTS)
            ),
        )
        self.store.create_order(order)

        # Bug 2 fix: register voter scores with the weight manager now that we
        # have the real slug.  generate_signal() stores scores on the strategy
        # instance because DecisionSnapshot doesn't carry slug.
        wm = getattr(self.strategy, "weight_manager", None)
        last_scores = getattr(self.strategy, "_last_voter_scores", None)
        if wm is not None and last_scores:
            wm.register_votes_for_slug(slug, last_scores)
            self.strategy._last_voter_scores = None  # consume once

        if fill_mode == "taker" and fill_price is not None:
            self.store.mark_filled(order.order_id, fill_price, create_ms)

            # --- Post-fill context wiring (taker path) ---
            # Populate the same fill-context fields that the maker path
            # computes inside check_fills(), so FillContext is never null.
            order.seconds_resting = 0.0  # taker fills are instant
            order.secs_from_entry_to_fill = 0.0
            order.fill_pct_of_window = round((create_ms - ws_ms) / (market.duration_minutes * 60 * 1000.0), 3)

            # Book state at fill (reuse the book dict we already fetched)
            order.poly_bid_at_fill = round(book["bid"], 4) if book["bid"] is not None else None
            order.poly_ask_at_fill = round(book["ask"], 4) if book["ask"] is not None else None
            order.poly_mid_at_fill = book["mid"]
            order.spread_cents_at_fill = book["spread_cents"]
            order.bid_depth_at_fill = (
                round(book["bid_depth"], 1) if book["bid_depth"] is not None else None
            )
            order.ask_depth_at_fill = (
                round(book["ask_depth"], 1) if book["ask_depth"] is not None else None
            )
            order.depth_imbalance_at_fill = book["imbalance"]

            # Binance reference price at fill time
            order.binance_price_at_fill = self._binance_price_at(buf, create_ms)
            if order.binance_price_at_fill is not None and order.px_at_entry:
                move_entry = (
                    (order.binance_price_at_fill - order.px_at_entry)
                    / order.px_at_entry
                    * 10000.0
                )
                if order.direction == "BUY_NO":
                    move_entry = -move_entry
                order.binance_move_since_entry_bps = round(move_entry, 1)
            if order.binance_price_at_fill is not None and order.px_open:
                move_open = (
                    (order.binance_price_at_fill - order.px_open)
                    / order.px_open
                    * 10000.0
                )
                if order.direction == "BUY_NO":
                    move_open = -move_open
                order.binance_move_since_open_bps = round(move_open, 1)

            # Bayesian posterior update + post-fill edge
            if order.fair_value is not None:
                posterior = self._bayesian_post_fill_update(order.fair_value, order.direction)
                if order.direction == "BUY_YES":
                    post_edge = posterior - fill_price
                else:
                    post_edge = (1.0 - posterior) - fill_price
                order.posterior_after_fill = round(posterior, 4)
                order.post_fill_edge = round(post_edge, 4)
                order.adversely_selected = post_edge < 0
                logger.info(
                    "PAPER BAYES: %s prior=%.3f -> post=%.3f edge=%.3f%s",
                    slug,
                    order.fair_value,
                    posterior,
                    post_edge,
                    " ADVERSE" if post_edge < 0 else "",
                )
                # Run post-fill policy (log only, no scratch execution)
                self._record_post_fill_action(slug, order)

            # Post-fill markout moves are populated later by check_fills()
            # when the FILLED-status branch measures 5s/15s/30s/60s horizons.

            self.store.save_state()
            logger.info(
                "PAPER TAKER FILL: %s %s @ $%.2f (edge=%.4f, size=%.1f shares) [%s, %s]",
                signal.direction, slug, fill_price, signal.edge, size_shares,
                model_name, market.asset.upper(),
            )
        else:
            self.store.save_state()
            logger.info(
                "PAPER MAKER ORDER: %s %s @ $%.2f (edge=%.4f, size=%.1f shares) [%s, %s]",
                signal.direction, slug, limit_price, signal.edge, size_shares,
                model_name, market.asset.upper(),
            )

    # ------------------------------------------------------------------
    # Early-limit OCA ladder (placed at window discovery, ~5s into window)
    # ------------------------------------------------------------------

    async def on_discovery(self, slug: str, buf: "WindowBuffer", market: "MarketInfo") -> None:
        """Called once when a new window is first discovered (~5s).

        Book data usually isn't available yet at discovery time (Poly WS
        hasn't connected). We defer to _attempt_early_limit() which is
        retried on each check_fills cycle until book data arrives or timeout.
        """
        if not getattr(self.strategy, "early_limit_enabled", False):
            return
        if slug in self._entry_slugs or self.store.get_orders_for_slug(slug):
            return
        # Randomized A/B gate: when early_limit_ab_pct < 100.0, each slug is
        # deterministically assigned to either the OCA-treatment arm or the
        # taker-control arm. At default 100.0 this is a no-op. See
        # strategy_config.py for the field docstring.
        ab_pct = float(getattr(self.strategy, "early_limit_ab_pct", 100.0))
        if not _oca_ab_assignment(slug, ab_pct):
            logger.info("Paper [%s]: A/B control arm (ab_pct=%.1f) — skipping OCA", slug, ab_pct)
            return
        # Mark for retry in check_fills
        if not hasattr(self, "_pending_early_limit"):
            self._pending_early_limit: dict[str, int] = {}
        self._pending_early_limit[slug] = _ms_now()
        logger.info("Paper [%s]: queued for early limit (waiting for book data)", slug)

    async def _attempt_early_limit(self, slug: str, buf: "WindowBuffer", market: "MarketInfo") -> bool:
        """Try to place OCA limit ladder. Returns True if placed or should stop retrying."""
        # Timeout: stop trying after early_limit_timeout_s
        queue_ms = self._pending_early_limit.get(slug, 0)
        timeout_ms = getattr(self.strategy, "early_limit_timeout_s", 90) * 1000
        now_ms = _ms_now()
        if now_ms - queue_ms > timeout_ms:
            logger.info("Paper [%s]: early limit timeout (no book data within %ds)", slug, timeout_ms // 1000)
            return True  # stop retrying

        # Already traded this slug
        if slug in self._entry_slugs or self.store.get_orders_for_slug(slug):
            return True

        # Asset allowlist / blocklist
        allowlist = getattr(self.strategy, "asset_allowlist", ())
        if allowlist and market.asset not in allowlist:
            return True
        blocklist = getattr(self.strategy, "asset_blocklist", ())
        if blocklist and market.asset in blocklist:
            return True
        ad_blocklist = getattr(self.strategy, "asset_duration_blocklist", ())
        if ad_blocklist and (market.asset, market.duration_minutes) in ad_blocklist:
            return True

        # Need live book data
        book = self._book_state_at(buf, now_ms)
        if book["mid"] is None:
            elapsed_s = (now_ms - queue_ms) / 1000
            if int(elapsed_s) % 30 == 0:  # log every ~30s
                logger.info("Paper [%s]: early limit retry — still no book data (%.0fs elapsed)", slug, elapsed_s)
            return False  # retry next cycle

        opening_mid = book["mid"]
        spread_c = book["spread_cents"]

        # Gate 5: spread sanity
        max_spread = getattr(self.strategy, "max_market_spread_c", 5.0)
        if spread_c is not None and spread_c > max_spread:
            logger.debug(
                "Paper [%s]: on_discovery — spread %.1fc > max %.1fc, skipping",
                slug, spread_c, max_spread,
            )
            return

        # Gate 6: determine direction from Binance momentum
        binance_ticks = getattr(buf, "binance_trades", [])
        min_momentum = getattr(self.strategy, "early_limit_min_momentum_bps", 2.0)

        # Use ticks from the prior 120 seconds
        # binance_trades format: [ts_ms, price] or [ts_ms, price, is_buyer_maker]
        cutoff_ms = now_ms - 120_000
        recent_ticks = [(t[0], t[1]) for t in binance_ticks if t[0] >= cutoff_ms and t[1] > 0]
        if len(recent_ticks) < 2:
            logger.debug("Paper [%s]: on_discovery — insufficient Binance ticks for momentum", slug)
            return

        first_price = recent_ticks[0][1]
        last_price = recent_ticks[-1][1]
        momentum_bps = (last_price - first_price) / first_price * 10000.0

        if abs(momentum_bps) < min_momentum:
            logger.debug(
                "Paper [%s]: on_discovery — momentum %.1f bps < min %.1f, skipping",
                slug, momentum_bps, min_momentum,
            )
            return

        direction = "BUY_YES" if momentum_bps > 0 else "BUY_NO"

        # Place OCA ladder
        discounts = getattr(self.strategy, "early_limit_discounts_c", (3, 6, 10))
        oca_group_id = f"{slug}__early"

        # Effective max entry price
        lane_max = getattr(self.strategy, "max_entry_price", None)
        effective_max = self.max_entry_price
        if lane_max is not None:
            effective_max = min(float(lane_max), effective_max)

        orders_placed = 0
        for discount_c in discounts:
            discount = discount_c / 100.0
            if direction == "BUY_YES":
                limit_price = opening_mid - discount
            else:
                limit_price = (1.0 - opening_mid) - discount

            # Clamp to valid range
            limit_price = round(limit_price, 4)
            if limit_price <= 0.01 or limit_price > effective_max:
                continue

            # Snap to tick grid
            limit_price = round(
                math.floor(limit_price / TICK_SIZE) * TICK_SIZE, 4
            )
            if limit_price < TICK_SIZE:
                continue

            self._place_early_limit(
                slug=slug,
                market=market,
                direction=direction,
                limit_price=limit_price,
                discount_c=discount_c,
                oca_group_id=oca_group_id,
                book=book,
                create_ms=now_ms,
            )
            orders_placed += 1

        if orders_placed > 0:
            # Mark slug so normal on_entry won't double-trade
            self._entry_slugs.add(slug)
            self.store.save_state()
            logger.info(
                "PAPER EARLY LIMIT: %s %s — %d OCA orders (mid=%.2f, momentum=%.1f bps) [%s]",
                direction, slug, orders_placed, opening_mid, momentum_bps, market.asset.upper(),
            )

    def _place_early_limit(
        self,
        *,
        slug: str,
        market: "MarketInfo",
        direction: str,
        limit_price: float,
        discount_c: int,
        oca_group_id: str,
        book: dict,
        create_ms: int,
    ) -> None:
        """Create a single early-limit PENDING order (no snapshot needed)."""
        ws_ms = int(market.window_start.timestamp() * 1000)
        size_shares = self._compute_size_shares(limit_price)
        model_name = f"early_limit_{discount_c}c"

        order = PaperOrder(
            order_id=PaperOrder.new_id(),
            slug=slug,
            asset=market.asset,
            duration_minutes=market.duration_minutes,
            window_start_iso=market.window_start.isoformat(),
            direction=direction,
            limit_price=limit_price,
            size_shares=size_shares,
            signal_edge=round(discount_c / 100.0, 4),
            signal_confidence=0.5,  # crude direction signal, moderate confidence
            created_at_ms=create_ms,
            status="PENDING",
            # Book context at creation (available at t=5s)
            poly_bid_at_create=round(book["bid"], 4) if book["bid"] is not None else None,
            poly_ask_at_create=round(book["ask"], 4) if book["ask"] is not None else None,
            poly_mid_at_create=book["mid"],
            spread_cents_at_create=book["spread_cents"],
            bid_depth_at_create=(
                round(book["bid_depth"], 1) if book["bid_depth"] is not None else None
            ),
            ask_depth_at_create=(
                round(book["ask_depth"], 1) if book["ask_depth"] is not None else None
            ),
            depth_imbalance_at_create=book["imbalance"],
            secs_into_window=round((create_ms - ws_ms) / 1000.0, 1),
            fill_mode="maker",
            quote_mode=model_name,
            oca_group_id=oca_group_id,
            # Snapshot-dependent fields — not available at t=5s
            fair_value=None,
            px_open=None,
            px_at_entry=None,
            realized_vol=None,
            ewma_vol=None,
            excess_kurtosis=None,
            t_df_used=None,
            half_spread_used=None,
            estimated_accuracy=None,
            crossed_book=False,
            # Evaluate the strict filter from the actual order context (edge + spread),
            # same criteria as the main momentum path at line ~810. Previously hardcoded
            # to False here, which silently mis-tagged any early-limit ladder whose
            # discount implied edge>=0.20 (not currently the case for 3c/6c/10c, but
            # would be wrong the moment a wider ladder is introduced).
            # TODO: consider moving filter eval to strategy_config.py when Agent A is done.
            passes_strict_filter=(
                (discount_c / 100.0) >= STRICT_MIN_SIGNAL_EDGE
                and (book["spread_cents"] is not None and book["spread_cents"] <= STRICT_MAX_SPREAD_CENTS)
            ),
        )
        self.store.create_order(order)

    async def _process_deferred_entry(self, slug: str, buf: "WindowBuffer", market: "MarketInfo") -> None:
        """Process a deferred entry when enough time has passed."""
        entry_time = self._get_entry_time(market)
        derivatives = None
        if self._derivatives_fetcher is not None:
            derivatives = self._derivatives_fetcher.get_snapshot(market.asset)
        snap = build_snapshot_from_buffer(buf, market, entry_time, derivatives=derivatives)
        if snap is None:
            logger.debug("Paper [%s]: deferred entry — still insufficient data", slug)
            return
        self._deferred_entries.discard(slug)
        await self._execute_entry(slug, buf, market, snap)

    async def check_fills(self, slug: str, buf: "WindowBuffer", market: "MarketInfo") -> None:
        """Check for maker fills and compute post-fill analytics."""
        # Retry pending early limits (waiting for book data from Poly WS)
        if hasattr(self, "_pending_early_limit") and slug in self._pending_early_limit:
            done = await self._attempt_early_limit(slug, buf, market)
            if done:
                del self._pending_early_limit[slug]

        # Process deferred entries: slugs where on_entry fired before strategy's entry time
        if slug in self._deferred_entries:
            entry_time = self._get_entry_time(market)
            ws_ms_deferred = int(market.window_start.timestamp() * 1000)
            elapsed = (_ms_now() - ws_ms_deferred) / 1000.0
            if elapsed >= entry_time:
                await self._process_deferred_entry(slug, buf, market)
            return  # no orders yet for this slug, skip fill checking

        now_ms = _ms_now()
        ws_ms = int(market.window_start.timestamp() * 1000)
        entry_time = self._get_entry_time(market)
        flatten_time = self._get_flatten_time(market)
        entry_ms = ws_ms + entry_time * 1000
        flatten_ms = ws_ms + flatten_time * 1000
        end_ms = min(now_ms, flatten_ms)
        duration_s = market.duration_minutes * 60

        for order in self.store.get_orders_for_slug(slug):
            if order.status not in ("PENDING", "FILLED"):
                continue

            if order.status == "PENDING":
                # OCA timeout: void unfilled early-limit orders after timeout
                if order.oca_group_id:
                    timeout_ms = getattr(self.strategy, "early_limit_timeout_s", 90) * 1000
                    if now_ms - order.created_at_ms > timeout_ms:
                        self.store.mark_voided(order.order_id)
                        logger.info(
                            "OCA timeout: voided %s after %ds",
                            order.order_id,
                            (now_ms - order.created_at_ms) / 1000,
                        )
                        continue

                # Always scan from order creation time — never before.
                # Using entry_ms could accept fills from before the order existed.
                scan_from = order.created_at_ms
                filled_ts = None
                fill_trigger_price = None

                if order.direction == "BUY_YES":
                    for ts, ask_price in buf.polymarket_best_ask:
                        if scan_from < ts <= end_ms and ask_price > 0 and ask_price <= order.limit_price:
                            filled_ts = ts
                            fill_trigger_price = ask_price
                            break
                else:
                    threshold = 1.0 - order.limit_price
                    for ts, bid_price in buf.polymarket_best_bid:
                        if scan_from < ts <= end_ms and bid_price > 0 and bid_price >= threshold:
                            filled_ts = ts
                            fill_trigger_price = bid_price
                            break

                if filled_ts is not None:
                    # Journal the fill IMMEDIATELY before enrichment — crash safety
                    self.store.mark_filled(order.order_id, order.limit_price, filled_ts)
                    self.store.save_state()

                    # OCA cancel: void sibling orders in the same group
                    if order.oca_group_id:
                        for sibling in self.store.get_orders_for_slug(slug):
                            if (
                                sibling.order_id != order.order_id
                                and sibling.oca_group_id == order.oca_group_id
                                and sibling.status == "PENDING"
                            ):
                                self.store.mark_voided(sibling.order_id)
                                logger.info(
                                    "OCA cancel: voided %s (sibling of filled %s)",
                                    sibling.order_id,
                                    order.order_id,
                                )
                        self.store.save_state()

                    order.seconds_resting = round((filled_ts - order.created_at_ms) / 1000.0, 1)
                    order.secs_from_entry_to_fill = round((filled_ts - entry_ms) / 1000.0, 1)
                    order.fill_pct_of_window = round((filled_ts - ws_ms) / (duration_s * 1000.0), 3)

                    fill_book = self._book_state_at(buf, filled_ts)
                    order.poly_bid_at_fill = (
                        round(fill_book["bid"], 4) if fill_book["bid"] is not None else None
                    )
                    order.poly_ask_at_fill = (
                        round(fill_book["ask"], 4) if fill_book["ask"] is not None else None
                    )
                    order.poly_mid_at_fill = fill_book["mid"]
                    order.spread_cents_at_fill = fill_book["spread_cents"]
                    order.bid_depth_at_fill = (
                        round(fill_book["bid_depth"], 1)
                        if fill_book["bid_depth"] is not None
                        else None
                    )
                    order.ask_depth_at_fill = (
                        round(fill_book["ask_depth"], 1)
                        if fill_book["ask_depth"] is not None
                        else None
                    )
                    order.depth_imbalance_at_fill = fill_book["imbalance"]

                    order.binance_price_at_fill = self._binance_price_at(buf, filled_ts)
                    if order.binance_price_at_fill is not None and order.px_at_entry:
                        move_entry = (
                            (order.binance_price_at_fill - order.px_at_entry)
                            / order.px_at_entry
                            * 10000.0
                        )
                        # For BUY_NO, negate: rising price is adverse
                        if order.direction == "BUY_NO":
                            move_entry = -move_entry
                        order.binance_move_since_entry_bps = round(move_entry, 1)
                    if order.binance_price_at_fill is not None and order.px_open:
                        move_open = (
                            (order.binance_price_at_fill - order.px_open)
                            / order.px_open
                            * 10000.0
                        )
                        # For BUY_NO, negate: rising price is adverse
                        if order.direction == "BUY_NO":
                            move_open = -move_open
                        order.binance_move_since_open_bps = round(move_open, 1)

                    if order.fair_value is not None:
                        posterior = self._bayesian_post_fill_update(order.fair_value, order.direction)
                        if order.direction == "BUY_YES":
                            post_edge = posterior - order.limit_price
                        else:
                            post_edge = (1.0 - posterior) - order.limit_price
                        order.posterior_after_fill = round(posterior, 4)
                        order.post_fill_edge = round(post_edge, 4)
                        order.adversely_selected = post_edge < 0
                        logger.info(
                            "PAPER BAYES: %s prior=%.3f -> post=%.3f edge=%.3f%s",
                            slug,
                            order.fair_value,
                            posterior,
                            post_edge,
                            " ADVERSE" if post_edge < 0 else "",
                        )
                        self._record_post_fill_action(slug, order)

                    # Save enriched fields (fill was already journaled above)
                    self.store.save_state()
                    logger.info(
                        "PAPER FILL: %s @ $%.2f [maker, rested %.0fs, trigger=%.2f]",
                        slug,
                        order.limit_price,
                        order.seconds_resting or 0.0,
                        fill_trigger_price,
                    )

                if order.status == "PENDING" and now_ms >= flatten_ms:
                    order.seconds_resting = round((now_ms - order.created_at_ms) / 1000.0, 1)
                    self.store.mark_expired(order.order_id)
                    self.store.save_state()
                    logger.info(
                        "PAPER EXPIRED: %s (bid $%.2f, rested %.0fs)",
                        slug,
                        order.limit_price,
                        order.seconds_resting or 0.0,
                    )
            elif order.status == "FILLED":
                if order.fill_ts_ms is None or order.poly_mid_at_fill is None:
                    continue

                dirty = False
                markout_updated = False
                for horizon_s, field_name in (
                    (5, "post_fill_move_5s_bps"),
                    (15, "post_fill_move_15s_bps"),
                    (30, "post_fill_move_30s_bps"),
                    (60, "post_fill_move_60s_bps"),
                ):
                    if getattr(order, field_name) is not None:
                        continue
                    target_ms = order.fill_ts_ms + horizon_s * 1000
                    if now_ms < target_ms:
                        continue
                    post_bids = [b for t, b in buf.polymarket_best_bid if t >= target_ms and b > 0]
                    post_asks = [a for t, a in buf.polymarket_best_ask if t >= target_ms and a > 0]
                    if post_bids and post_asks:
                        markout_mid = (post_bids[0] + post_asks[0]) / 2.0
                        move_bps = (markout_mid - order.poly_mid_at_fill) * 10000.0
                        # For BUY_NO, negate: rising mid is adverse (bad for NO holder)
                        if order.direction == "BUY_NO":
                            move_bps = -move_bps
                        setattr(order, field_name, round(move_bps, 1))
                        dirty = True
                        markout_updated = True

                if order.binance_price_at_fill is not None:
                    for horizon_s, field_name in (
                        (5, "binance_move_5s_post_fill_bps"),
                        (30, "binance_move_30s_post_fill_bps"),
                    ):
                        if getattr(order, field_name) is not None:
                            continue
                        target_ms = order.fill_ts_ms + horizon_s * 1000
                        if now_ms < target_ms:
                            continue
                        future_price = self._binance_price_at(buf, target_ms)
                        if future_price is not None:
                            move = (
                                (future_price - order.binance_price_at_fill)
                                / order.binance_price_at_fill
                                * 10000.0
                            )
                            # For BUY_NO, negate: rising Binance price is adverse
                            if order.direction == "BUY_NO":
                                move = -move
                            setattr(order, field_name, round(move, 1))
                            dirty = True

                if markout_updated and self._record_post_fill_action(slug, order):
                    dirty = True

                if dirty:
                    self.store.save_state()

    @staticmethod
    async def _resolve_from_gamma(slug: str) -> str | None:
        """Query Polymarket GAMMA API for the authoritative market outcome.

        Returns "UP", "DOWN", or None if the market isn't settled yet or
        the API is unreachable.
        """
        try:
            import httpx
        except ImportError:
            return None

        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    "https://gamma-api.polymarket.com/events",
                    params={"slug": slug},
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            logger.debug("GAMMA API lookup failed for %s: %s", slug, exc)
            return None

        if not data or not data[0].get("markets"):
            return None

        mkt = data[0]["markets"][0]
        raw_prices = mkt.get("outcomePrices")
        if not raw_prices:
            return None

        prices = _json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
        try:
            if float(prices[0]) == 1.0:
                return "UP"
            if float(prices[1]) == 1.0:
                return "DOWN"
        except (IndexError, ValueError, TypeError):
            pass
        return None

    @staticmethod
    def _resolve_from_polymarket_mid(obs: "WindowObservation") -> str | None:
        """Last-resort heuristic: Polymarket midpoint near window close.

        Near expiry the YES mid converges to ~1.0 (UP) or ~0.0 (DOWN).
        Returns "UP", "DOWN", or None if inconclusive.
        """
        poly_mid = getattr(obs, "polymarket_mid", None)
        if not poly_mid or len(poly_mid) < 3:
            return None

        tail_start = max(0, len(poly_mid) - len(poly_mid) // 4 - 1)
        tail = [p for _, p in poly_mid[tail_start:] if p > 0]
        if not tail:
            return None

        avg_mid = sum(tail) / len(tail)
        if avg_mid >= 0.85:
            return "UP"
        if avg_mid <= 0.15:
            return "DOWN"
        return None

    async def on_resolution(self, slug: str, buf: "WindowBuffer", market: "MarketInfo",
                            obs: "WindowObservation") -> None:
        """Called when window finalizes. Compute PnL with 0%% maker fee."""
        ts_ms = _ms_now()

        for order in self.store.get_orders_for_slug(slug):
            if order.status not in ("FILLED", "PENDING"):
                continue

            # Expire any still-pending orders
            if order.status == "PENDING":
                self.store.mark_expired(order.order_id)
                self.store.save_state()
                continue

            # Primary: use the order's own px_open + Binance close for resolution.
            # The recorder's obs.resolution uses buf._binance_open which can differ
            # from the snapshot's px_open (first price truncated to entry time).
            #
            # T1 fix (coordination/claude_t1_journal_fix_plan_2026-04-19.md site B):
            # - Clip binance_trades to window_end_ms before taking the close, so a
            #   post-window tick that arrived between finalize() and on_resolution
            #   does not become the close.
            # - Use strict `>` (not `>=`) so flat windows resolve DOWN, matching
            #   v2 canonical semantics in scripts/fetch_binance_klines.py.
            binance_trades = getattr(buf, "binance_trades", [])
            window_end_ms: int | None
            try:
                window_end_ms = int(market.window_end.timestamp() * 1000)
            except Exception:
                window_end_ms = None

            binance_close: float | None = None
            if binance_trades:
                if window_end_ms is not None:
                    for t in reversed(binance_trades):
                        if t[0] <= window_end_ms:
                            binance_close = t[1]
                            break
                else:
                    binance_close = binance_trades[-1][1]

            resolution: str | None = None

            if binance_close is not None and order.px_open is not None:
                resolution = "UP" if binance_close > order.px_open else "DOWN"
            elif obs.resolution in ("UP", "DOWN") and obs.n_binance_ticks > 0:
                # Binance data partial but recorder resolved from real ticks — trust it
                resolution = obs.resolution
                logger.info(
                    "PAPER FALLBACK (recorder): %s %s - using obs.resolution=%s",
                    order.direction, slug, resolution,
                )

            # Fallback: query Polymarket GAMMA API for authoritative settlement
            if resolution is None:
                resolution = await self._resolve_from_gamma(slug)
                if resolution is not None:
                    logger.info(
                        "PAPER FALLBACK (gamma): %s %s - Polymarket settled %s",
                        order.direction, slug, resolution,
                    )

            # Last resort: Polymarket midpoint near window close
            if resolution is None:
                resolution = self._resolve_from_polymarket_mid(obs)
                if resolution is not None:
                    logger.info(
                        "PAPER FALLBACK (poly-mid): %s %s - mid says %s",
                        order.direction, slug, resolution,
                    )

            if resolution is None:
                self.store.mark_voided(order.order_id)
                self.store.save_state()
                logger.warning("PAPER VOIDED: %s %s - no Binance or Polymarket data", order.direction, slug)
                continue

            # Compute PnL: binary payout
            fill_price = order.fill_price or order.limit_price
            if order.direction == "BUY_YES":
                won = resolution == "UP"
                payout = 1.0 if won else 0.0
            else:
                won = resolution == "DOWN"
                payout = 1.0 if won else 0.0

            # Apply taker fee if order was taker-filled.
            fill_mode = getattr(order, "fill_mode", None) or "taker"
            if fill_mode == "taker":
                fee_per_share = fill_price * dynamic_taker_fee_rate(fill_price, lane="fast")
            else:
                fee_per_share = 0.0  # maker entry is free
            cost = fill_price + fee_per_share
            pnl_per_share = payout - cost
            pnl = round(pnl_per_share * order.size_shares, 4)

            order.pnl_per_share = round(pnl_per_share, 4)
            if binance_close is not None:
                order.binance_close = binance_close
                if order.px_open:
                    order.total_window_move_bps = round(
                        (binance_close - order.px_open) / order.px_open * 10000.0,
                        1,
                    )
            resolution_book = self._book_state_at(buf, ts_ms)
            order.poly_mid_at_resolution = resolution_book["mid"]

            self.store.mark_resolved(order.order_id, resolution, pnl, ts_ms)
            self.store.save_state()
            self.bias_tracker.add(order.asset, resolution)
            self.regime_tracker.record(order.asset, won)

            # Phase 1: feed outcome to adaptive weight manager
            wm = getattr(self.strategy, "weight_manager", None)
            if wm is not None:
                from pathlib import Path
                wm.register_outcome(slug, resolution)
                wm_path = Path(self.store._state_path).parent / "voter_weights.json"
                wm.save_state(wm_path)

            result_emoji = "✅" if won else "❌"
            logger.info(
                "PAPER %s: %s %s | resolution=%s | pnl=$%.4f [%s]",
                "WIN" if won else "LOSS", order.direction, slug,
                resolution, pnl, market.asset.upper(),
            )

    def get_status(self) -> dict[str, Any]:
        """Return status dict for Telegram /paper command."""
        return self.store.get_summary()
