from __future__ import annotations

from collections import deque

from hyperliquid_mm.data.schemas import TradeTick, now_ms


class TradeFlowWindow:
    def __init__(self, window_seconds: float) -> None:
        self.window_ms = int(window_seconds * 1000)
        self._trades: deque[TradeTick] = deque()

    def add(self, trade: TradeTick) -> None:
        self._trades.append(trade)
        self.prune(trade.received_at_ms)

    def add_many(self, trades: list[TradeTick]) -> None:
        for trade in trades:
            self.add(trade)

    def prune(self, at_ms: int | None = None) -> None:
        cutoff = (at_ms or now_ms()) - self.window_ms
        while self._trades and self._trades[0].received_at_ms < cutoff:
            self._trades.popleft()

    def imbalance(self, at_ms: int | None = None) -> float:
        self.prune(at_ms)
        buy_notional = 0.0
        sell_notional = 0.0
        for trade in self._trades:
            if trade.aggressor_sign > 0:
                buy_notional += trade.notional
            elif trade.aggressor_sign < 0:
                sell_notional += trade.notional
        total = buy_notional + sell_notional
        if total <= 0:
            return 0.0
        return (buy_notional - sell_notional) / total

    def trades(self, at_ms: int | None = None) -> list[TradeTick]:
        self.prune(at_ms)
        return list(self._trades)
