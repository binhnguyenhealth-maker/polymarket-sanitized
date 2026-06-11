"""Tests for domain model dataclasses."""
from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import asdict

from polybot.domain import (
    Action,
    CostEstimate,
    ExecutionIntent,
    ExecutionOverrides,
    Lane,
    MarketSnapshot,
    PositionState,
    Side,
    StrategyDecision,
)


class TestEnums:
    """Verify enum values match expected strings."""

    def test_side_values(self) -> None:
        assert Side.BUY.value == "buy"
        assert Side.SELL.value == "sell"

    def test_action_values(self) -> None:
        assert Action.BUY_YES.value == "buy_yes"
        assert Action.BUY_NO.value == "buy_no"
        assert Action.HOLD.value == "hold"
        assert Action.CLOSE.value == "close"

    def test_lane_values(self) -> None:
        assert Lane.FAST.value == "fast"
        assert Lane.EVENT.value == "event"

    def test_enums_are_str_subclass(self) -> None:
        """All enums should be str subclasses for JSON serialization."""
        assert isinstance(Action.BUY_YES, str)
        assert isinstance(Lane.FAST, str)
        assert isinstance(Side.BUY, str)


class TestMarketSnapshot:
    """Tests for MarketSnapshot dataclass."""

    def test_construction(self) -> None:
        snap = MarketSnapshot(
            market_id="123",
            condition_id="cond",
            token_id="tok",
            question="Will it?",
            slug="will-it",
            outcome="Yes",
            lane=Lane.FAST,
            yes_price=0.60,
            no_price=0.40,
            best_bid=0.59,
            best_ask=0.61,
            spread=0.02,
            volume_24h=5000.0,
            liquidity=1000.0,
            hours_to_resolution=48.0,
        )
        assert snap.market_id == "123"
        assert snap.yes_price == 0.60

    def test_asdict_serializable(self) -> None:
        """asdict() should produce a JSON-serializable dict."""
        snap = MarketSnapshot(
            market_id="123",
            condition_id="cond",
            token_id="tok",
            question="Test?",
            slug="test",
            outcome="Yes",
            lane=Lane.FAST,
            yes_price=0.50,
            no_price=0.50,
            best_bid=0.49,
            best_ask=0.51,
            spread=0.02,
            volume_24h=5000.0,
            liquidity=1000.0,
            hours_to_resolution=24.0,
        )
        d = asdict(snap)
        assert isinstance(d, dict)
        assert d["market_id"] == "123"
        assert d["lane"] == "fast"

    def test_default_fields(self) -> None:
        snap = MarketSnapshot(
            market_id="x",
            condition_id="c",
            token_id="t",
            question="Q?",
            slug="q",
            outcome="Yes",
            lane=Lane.EVENT,
            yes_price=0.5,
            no_price=0.5,
            best_bid=0.49,
            best_ask=0.51,
            spread=0.02,
            volume_24h=1000.0,
            liquidity=100.0,
            hours_to_resolution=12.0,
        )
        assert snap.category == ""
        assert snap.source == "polymarket"
        assert snap.reference_price is None
        assert snap.no_token_id == ""
        assert snap.best_bid_size == 0.0
        assert snap.best_ask_size == 0.0
        assert snap.microprice == 0.0
        assert snap.order_book_imbalance == 0.0
        assert snap.raw == {}


class TestStrategyDecision:
    """Tests for StrategyDecision."""

    def test_hold_decision(self) -> None:
        d = StrategyDecision(
            strategy_name="test",
            action=Action.HOLD,
            size_usd=0.0,
            confidence=0.0,
            expected_edge=0.0,
            rationale="No signal",
        )
        assert d.action == Action.HOLD
        assert d.metadata == {}

    def test_with_metadata(self) -> None:
        d = StrategyDecision(
            strategy_name="spike_fade",
            action=Action.BUY_YES,
            size_usd=10.0,
            confidence=0.75,
            expected_edge=0.05,
            rationale="Spike detected",
            metadata={"move": 0.08, "anchor_price": 0.50},
        )
        assert d.metadata["move"] == 0.08


class TestPositionState:
    """Tests for PositionState."""

    def test_construction_with_defaults(self) -> None:
        now = datetime.now(timezone.utc)
        pos = PositionState(
            market_id="123",
            token_id="tok",
            action=Action.BUY_YES,
            size_usd=15.0,
            entry_price=0.50,
            opened_at=now,
        )
        assert pos.status == "open"
        assert pos.realized_pnl == 0.0
        assert pos.entry_fee == 0.0
        assert pos.entry_edge == 0.0
        assert pos.peak_unrealized_pnl == 0.0
        assert pos.last_reconciled_at is None

    def test_entry_fee_stored(self) -> None:
        now = datetime.now(timezone.utc)
        pos = PositionState(
            market_id="123",
            token_id="tok",
            action=Action.BUY_YES,
            size_usd=15.0,
            entry_price=0.50,
            opened_at=now,
            entry_fee=0.015,
        )
        assert pos.entry_fee == 0.015


class TestExecutionIntent:
    def test_overrides_default_to_none(self) -> None:
        intent = ExecutionIntent(
            market_id="123",
            condition_id="cond",
            token_id="tok",
            action=Action.BUY_YES,
            size_usd=10.0,
            confidence=0.7,
            expected_edge=0.05,
            rationale="test",
            cost=CostEstimate(
                expected_fee=0.01,
                slippage=0.01,
                safety_margin=0.01,
                total_cost=0.03,
                gross_edge=0.08,
                net_edge=0.05,
            ),
        )
        assert intent.overrides is None

    def test_execution_overrides_store_typed_values(self) -> None:
        overrides = ExecutionOverrides(
            entry_aggressiveness=0.45,
            requote_after_seconds=30.0,
            cancel_if_gate_invalidated=True,
            gate_score=0.9,
            flow_toxicity_score=0.2,
        )
        assert overrides.entry_aggressiveness == 0.45
        assert overrides.requote_after_seconds == 30.0
        assert overrides.cancel_if_gate_invalidated is True


class TestCostEstimate:
    """Tests for CostEstimate."""

    def test_net_edge_relationship(self) -> None:
        cost = CostEstimate(
            expected_fee=0.01,
            slippage=0.005,
            safety_margin=0.001,
            total_cost=0.016,
            gross_edge=0.10,
            net_edge=0.084,
        )
        assert abs(cost.net_edge - (cost.gross_edge - cost.total_cost)) < 1e-10

    def test_total_cost_components(self) -> None:
        cost = CostEstimate(
            expected_fee=0.02,
            slippage=0.01,
            safety_margin=0.005,
            total_cost=0.035,
            gross_edge=0.10,
            net_edge=0.065,
        )
        assert abs(cost.total_cost - (cost.expected_fee + cost.slippage + cost.safety_margin)) < 1e-10
