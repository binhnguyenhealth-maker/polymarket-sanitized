from __future__ import annotations

from abc import ABC, abstractmethod

from polybot.domain import MarketSnapshot, StrategyDecision


class Strategy(ABC):
    name: str

    @abstractmethod
    def evaluate(self, market: MarketSnapshot, context: object) -> StrategyDecision:
        raise NotImplementedError
