from __future__ import annotations

import argparse
import asyncio
import statistics
from collections import defaultdict, deque
from pathlib import Path

from hyperliquid_mm.config.settings import AppConfig, load_config
from hyperliquid_mm.data.hyperliquid_ws import (
    HyperliquidWsClient,
    parse_active_asset_context,
    parse_all_mids_message,
    parse_book_message,
    parse_trade_message,
)
from hyperliquid_mm.data.schemas import ActiveAssetContext, BookState, MarketFeatures, now_ms
from hyperliquid_mm.execution.hyperliquid_executor import HyperliquidExecutor
from hyperliquid_mm.execution.paper_executor import PaperExecutor
from hyperliquid_mm.features.orderbook_features import compute_orderbook_features
from hyperliquid_mm.features.tradeflow_features import TradeFlowWindow
from hyperliquid_mm.monitoring.metrics import RuntimeMetrics
from hyperliquid_mm.risk.risk_engine import RiskEngine
from hyperliquid_mm.storage.db import DecisionLogger
from hyperliquid_mm.strategy.quoting_engine import QuotingEngine


class RuntimeState:
    def __init__(self, config: AppConfig) -> None:
        self.books: dict[str, BookState] = {}
        self.asset_contexts: dict[str, ActiveAssetContext] = {}
        self.mids: dict[str, float] = {}
        self.mid_windows: dict[str, deque[float]] = {
            symbol: deque(maxlen=config.strategy.volatility_window_observations)
            for symbol in config.symbols
        }
        self.trade_flow: dict[str, TradeFlowWindow] = {
            symbol: TradeFlowWindow(config.strategy.trade_flow_window_seconds)
            for symbol in config.symbols
        }

    def remember_mid(self, coin: str, mid: float | None) -> None:
        if mid is None or coin not in self.mid_windows:
            return
        self.mids[coin] = mid
        self.mid_windows[coin].append(mid)

    def volatility_bps(self, coin: str) -> float:
        values = list(self.mid_windows[coin])
        if len(values) < 3:
            return 0.0
        returns = [
            (values[index] - values[index - 1]) / values[index - 1]
            for index in range(1, len(values))
            if values[index - 1] > 0
        ]
        if len(returns) < 2:
            return 0.0
        return statistics.pstdev(returns) * 10_000.0


async def run_bot(
    *,
    config_path: str | Path = "config.yaml",
    mode: str | None = None,
    symbols: list[str] | None = None,
    max_events: int | None = None,
) -> RuntimeMetrics:
    config = load_config(config_path, mode=mode, symbols=symbols)
    if config.execution.mode == "live" and not config.execution.live_trading_allowed:
        raise RuntimeError(
            "Live mode is blocked: set execution.enable_live_trading=true and "
            "ENABLE_LIVE_TRADING=true to enable the live adapter."
        )

    ws = HyperliquidWsClient(
        config.endpoints.ws_url,
        config.symbols,
        reconnect_backoff_seconds=config.endpoints.reconnect_backoff_seconds,
    )
    state = RuntimeState(config)
    paper = PaperExecutor(maker_fee_bps=config.execution.maker_fee_bps)
    live = HyperliquidExecutor(config)
    risk = RiskEngine(config.risk, kill_switch_file=config.execution.kill_switch_file)
    quoting = QuotingEngine(
        config.strategy,
        config.risk,
        cancel_after_ms=config.execution.max_order_age_ms,
    )
    logger = DecisionLogger(config.storage.sqlite_path)
    metrics = RuntimeMetrics()

    try:
        async for message in ws.messages():
            metrics.events_seen += 1
            touched = _apply_market_message(message, state, paper, logger)
            for coin in touched:
                if coin not in config.symbols or coin not in state.books:
                    continue
                features = _build_features(coin, config, state, paper)
                quote = quoting.generate(features)
                equity = paper.equity(state.mids)
                check = risk.evaluate(
                    features=features,
                    quote=quote,
                    daily_pnl=equity,
                    drawdown=paper.drawdown(state.mids),
                )
                logger.log_decision(features=features, quote=quote, risk=check)
                metrics.decisions_logged += 1

                if check.allowed and config.execution.mode in {"paper", "shadow"}:
                    paper.update_quote(quote)
                    risk.record_order(quote.timestamp_ms)
                elif check.allowed and config.execution.mode == "live":
                    await live.place_quotes(quote)
                    risk.record_order(quote.timestamp_ms)
                elif config.execution.mode in {"paper", "shadow"}:
                    if paper.cancel_quote(coin) is not None:
                        risk.record_cancel(quote.timestamp_ms)

                _print_decision(features, quote, check.allowed, check.reasons, equity)

            if max_events is not None and metrics.events_seen >= max_events:
                break
    finally:
        logger.close()

    return metrics


def _apply_market_message(
    message: dict[str, object],
    state: RuntimeState,
    paper: PaperExecutor,
    logger: DecisionLogger,
) -> set[str]:
    touched: set[str] = set()

    mids = parse_all_mids_message(message)
    for coin, mid in mids.items():
        state.remember_mid(coin, mid)
        touched.add(coin)

    book = parse_book_message(message)
    if book is not None:
        state.books[book.coin] = book
        state.remember_mid(book.coin, book.mid)
        for fill in paper.process_book(book):
            logger.log_fill(fill)
        touched.add(book.coin)

    trades = parse_trade_message(message)
    if trades:
        by_coin: defaultdict[str, list] = defaultdict(list)
        for trade in trades:
            by_coin[trade.coin].append(trade)
            state.remember_mid(trade.coin, trade.price)
        for coin, coin_trades in by_coin.items():
            state.trade_flow[coin].add_many(coin_trades)
            for fill in paper.process_trades(coin_trades):
                logger.log_fill(fill)
            touched.add(coin)

    context = parse_active_asset_context(message)
    if context is not None:
        state.asset_contexts[context.coin] = context
        state.remember_mid(context.coin, context.mid_price or context.mark_price)
        touched.add(context.coin)

    return touched


def _build_features(
    coin: str,
    config: AppConfig,
    state: RuntimeState,
    paper: PaperExecutor,
) -> MarketFeatures:
    book = state.books[coin]
    orderbook = compute_orderbook_features(book, depth_levels=config.strategy.depth_levels)
    mid = orderbook["mid"]
    context = state.asset_contexts.get(coin)
    inventory = paper.inventory(coin)
    inventory_notional = paper.inventory_notional(coin, mid)
    return MarketFeatures(
        timestamp_ms=now_ms(),
        coin=coin,
        best_bid=orderbook["best_bid"],
        best_ask=orderbook["best_ask"],
        mid=mid,
        spread=orderbook["spread"],
        spread_bps=orderbook["spread_bps"],
        bid_depth_notional=orderbook["bid_depth_notional"],
        ask_depth_notional=orderbook["ask_depth_notional"],
        depth_notional=orderbook["depth_notional"],
        orderbook_imbalance=orderbook["orderbook_imbalance"],
        recent_trade_imbalance=state.trade_flow[coin].imbalance(),
        volatility_bps=state.volatility_bps(coin),
        funding=context.funding if context else None,
        open_interest=context.open_interest if context else None,
        current_inventory=inventory,
        current_inventory_notional=inventory_notional,
        book_received_at_ms=book.received_at_ms,
    )


def _print_decision(
    features: MarketFeatures,
    quote,
    allowed: bool,
    reasons: list[str],
    equity: float,
) -> None:
    status = "QUOTE" if allowed else "BLOCK"
    reason_text = "" if allowed else f" reasons={','.join(reasons)}"
    print(
        f"{status} {features.coin} bid={quote.bid_quote:.1f} ask={quote.ask_quote:.1f} "
        f"size={quote.quote_size:.5f} mid={features.mid:.1f} "
        f"spread_bps={features.spread_bps:.2f} inv={features.current_inventory:.5f} "
        f"equity={equity:.2f}{reason_text}",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hyperliquid paper market-making prototype")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["paper", "shadow", "live"], default=None)
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument("--max-events", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    try:
        asyncio.run(
            run_bot(
                config_path=args.config,
                mode=args.mode,
                symbols=args.symbols,
                max_events=args.max_events,
            )
        )
    except KeyboardInterrupt:
        print("Stopped")


if __name__ == "__main__":
    main()
