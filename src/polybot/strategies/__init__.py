"""Trading strategies for crypto up/down markets."""

from polybot.config import Settings
from polybot.strategies.base import Strategy
from polybot.strategies.five_min_btc import FiveMinBtcStrategy

STRATEGY_REGISTRY: dict[str, type[Strategy]] = {
    FiveMinBtcStrategy.name: FiveMinBtcStrategy,
}


def available_strategies() -> tuple[str, ...]:
    return tuple(sorted(STRATEGY_REGISTRY))


def build_strategy(settings: Settings, strategy_name: str | None = None) -> Strategy:
    selected_name = settings.strategy_name if strategy_name is None else strategy_name
    try:
        strategy_class = STRATEGY_REGISTRY[selected_name]
    except KeyError as exc:
        supported = ", ".join(available_strategies())
        raise ValueError(f"Unknown strategy_name {selected_name!r}; supported: {supported}") from exc
    return strategy_class(settings)


__all__ = [
    "FiveMinBtcStrategy",
    "STRATEGY_REGISTRY",
    "available_strategies",
    "build_strategy",
]
