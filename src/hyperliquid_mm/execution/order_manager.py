from __future__ import annotations

from hyperliquid_mm.data.schemas import QuoteDecision, now_ms


class OrderManager:
    def __init__(self) -> None:
        self.active_quotes: dict[str, QuoteDecision] = {}

    def upsert(self, quote: QuoteDecision) -> None:
        self.active_quotes[quote.coin] = quote

    def stale_quotes(self, *, at_ms: int | None = None) -> list[QuoteDecision]:
        timestamp_ms = at_ms or now_ms()
        return [
            quote
            for quote in self.active_quotes.values()
            if timestamp_ms - quote.timestamp_ms >= quote.cancel_after_ms
        ]

    def remove(self, coin: str) -> QuoteDecision | None:
        return self.active_quotes.pop(coin, None)
