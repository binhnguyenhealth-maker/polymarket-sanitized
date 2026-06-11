from __future__ import annotations

from hyperliquid_mm.config.settings import AppConfig
from hyperliquid_mm.data.schemas import QuoteDecision


class LiveTradingDisabled(RuntimeError):
    pass


class HyperliquidExecutor:
    """Live adapter placeholder with a hard safety gate.

    Signing and key handling are intentionally not implemented in the MVP. This
    object exists so live execution cannot accidentally be mixed into strategy
    or paper simulation code.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    async def place_quotes(self, quote: QuoteDecision) -> None:
        self._assert_enabled()
        _ = self.build_alo_order_payloads(quote)
        raise NotImplementedError("live Hyperliquid signing/order submission is not implemented")

    def build_alo_order_payloads(self, quote: QuoteDecision) -> list[dict[str, object]]:
        return [
            {
                "coin": quote.coin,
                "is_buy": True,
                "price": quote.bid_quote,
                "size": quote.quote_size,
                "reduce_only": False,
                "time_in_force": "Alo",
            },
            {
                "coin": quote.coin,
                "is_buy": False,
                "price": quote.ask_quote,
                "size": quote.quote_size,
                "reduce_only": False,
                "time_in_force": "Alo",
            },
        ]

    def build_schedule_cancel_payload(self, cancel_at_ms: int | None) -> dict[str, object]:
        action: dict[str, object] = {"type": "scheduleCancel"}
        if cancel_at_ms is not None:
            action["time"] = cancel_at_ms
        return {"action": action}

    def _assert_enabled(self) -> None:
        if not self.config.execution.live_trading_allowed:
            raise LiveTradingDisabled(
                "live trading requires mode=live, config execution.enable_live_trading=true, "
                "and ENABLE_LIVE_TRADING=true"
            )
