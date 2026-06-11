from __future__ import annotations

from collections import defaultdict

from hyperliquid_mm.data.schemas import BookState, PaperFill, Position, QuoteDecision, TradeTick, now_ms


class PaperExecutor:
    def __init__(self, *, maker_fee_bps: float = -0.1) -> None:
        self.maker_fee_bps = maker_fee_bps
        self.positions: dict[str, Position] = {}
        self.active_quotes: dict[str, QuoteDecision] = {}
        self.peak_equity: float = 0.0
        self.last_mid: defaultdict[str, float] = defaultdict(float)

    def update_quote(self, quote: QuoteDecision) -> None:
        self.active_quotes[quote.coin] = quote

    def cancel_quote(self, coin: str) -> QuoteDecision | None:
        return self.active_quotes.pop(coin, None)

    def process_trades(self, trades: list[TradeTick]) -> list[PaperFill]:
        fills: list[PaperFill] = []
        for trade in trades:
            fill = self._match_trade(trade)
            if fill is not None:
                fills.append(fill)
        return fills

    def process_book(self, book: BookState) -> list[PaperFill]:
        self._remember_mid(book.coin, book.mid)
        quote = self.active_quotes.get(book.coin)
        if quote is None or book.best_bid is None or book.best_ask is None:
            return []
        fills: list[PaperFill] = []
        if book.best_ask <= quote.bid_quote:
            fills.append(self._apply_fill(quote, side="buy", price=quote.bid_quote, reason="book_cross"))
        elif book.best_bid >= quote.ask_quote:
            fills.append(self._apply_fill(quote, side="sell", price=quote.ask_quote, reason="book_cross"))
        if fills:
            self.active_quotes.pop(book.coin, None)
        return fills

    def inventory(self, coin: str) -> float:
        return self.positions.get(coin, Position(coin=coin)).size

    def inventory_notional(self, coin: str, mid: float) -> float:
        position = self.positions.get(coin)
        if position is None:
            return 0.0
        return position.inventory_notional(mid)

    def equity(self, mids: dict[str, float] | None = None) -> float:
        mids = mids or self.last_mid
        total = 0.0
        for coin, position in self.positions.items():
            total += position.equity(mids.get(coin, 0.0))
        self.peak_equity = max(self.peak_equity, total)
        return total

    def drawdown(self, mids: dict[str, float] | None = None) -> float:
        equity = self.equity(mids)
        return max(0.0, self.peak_equity - equity)

    def _match_trade(self, trade: TradeTick) -> PaperFill | None:
        self.last_mid[trade.coin] = trade.price
        quote = self.active_quotes.get(trade.coin)
        if quote is None:
            return None
        fill: PaperFill | None = None
        if trade.aggressor_sign < 0 and trade.price <= quote.bid_quote:
            fill = self._apply_fill(quote, side="buy", price=quote.bid_quote, reason="trade_through")
        elif trade.aggressor_sign > 0 and trade.price >= quote.ask_quote:
            fill = self._apply_fill(quote, side="sell", price=quote.ask_quote, reason="trade_through")
        if fill is not None:
            self.active_quotes.pop(trade.coin, None)
        return fill

    def _apply_fill(self, quote: QuoteDecision, *, side: str, price: float, reason: str) -> PaperFill:
        size = quote.quote_size
        notional = price * size
        fee = notional * self.maker_fee_bps / 10_000.0
        position = self.positions.setdefault(quote.coin, Position(coin=quote.coin))

        if side == "buy":
            position.size += size
            position.cash -= notional + fee
        elif side == "sell":
            position.size -= size
            position.cash += notional - fee
        else:
            raise ValueError(f"unsupported fill side: {side}")

        position.fees += fee
        return PaperFill(
            quote_id=quote.quote_id,
            timestamp_ms=now_ms(),
            coin=quote.coin,
            side=side,
            price=price,
            size=size,
            notional=notional,
            fee=fee,
            reason=reason,
        )

    def _remember_mid(self, coin: str, mid: float | None) -> None:
        if mid is not None:
            self.last_mid[coin] = mid
