"""Tests for 0DTE post-trade outcome logging."""
from __future__ import annotations

import json
from datetime import date, datetime

import pytest

from polybot.hybrid.zero_dte_gate import (
    NEW_YORK,
    TradeTicket,
    ZeroDteGateConfig,
    append_journal,
    evaluate_trade,
)
from polybot.hybrid.zero_dte_outcome import (
    DecisionNotFoundError,
    DuplicateOutcomeError,
    OutcomeInput,
    OutcomeInputError,
    append_outcome,
    compute_outcome,
    load_decision,
)


AS_OF = datetime(2026, 5, 18, 10, 0, tzinfo=NEW_YORK)


def _allowed_decision(**overrides) -> dict:
    data = {
        "underlying": "SPY",
        "option_type": "call",
        "expiration": date(2026, 5, 18),
        "strike": 740.0,
        "bid": 1.20,
        "ask": 1.26,
        "contracts": 1,
        "underlying_price": 739.50,
        "invalidation": 737.80,
        "thesis": "VWAP reclaim with higher low",
        "setup": "trend_pullback",
        "as_of": AS_OF,
        "quote_timestamp": AS_OF,
    }
    data.update(overrides)
    return evaluate_trade(TradeTicket(**data)).to_dict()


def _blocked_decision() -> dict:
    return evaluate_trade(TradeTicket(
        underlying="QQQ",
        option_type="put",
        expiration=date(2026, 5, 18),
        strike=600.0,
        bid=1.00,
        ask=1.35,
        contracts=1,
        underlying_price=601.25,
        invalidation=604.10,
        thesis="Failed breakout below opening range",
        setup="failed_breakout",
        as_of=AS_OF,
        quote_timestamp=AS_OF,
    )).to_dict()


def test_computes_allowed_winner_outcome() -> None:
    decision = _allowed_decision()
    record = compute_outcome(
        decision,
        OutcomeInput(
            decision_id=decision["decision_id"],
            contracts=1,
            entry_price=1.23,
            exit_price=1.63,
            exit_reason="target",
            fees_usd=0.0,
            exited_at=AS_OF,
        ),
        recorded_at=AS_OF,
    )
    assert record.gate_followed is True
    assert record.gate_quality == "allowed_winner"
    assert record.realized_pnl_usd == 40.0
    assert record.max_loss_usd == 123.0
    assert record.realized_r == pytest.approx(0.3252)


def test_computes_allowed_loser_expired_worthless() -> None:
    decision = _allowed_decision()
    record = compute_outcome(
        decision,
        OutcomeInput(
            decision_id=decision["decision_id"],
            contracts=1,
            entry_price=1.23,
            exit_price=0.0,
            exit_reason="expired_worthless",
        ),
        recorded_at=AS_OF,
    )
    assert record.gate_quality == "allowed_loser"
    assert record.realized_pnl_usd == -123.0
    assert record.realized_r == -1.0


def test_records_blocked_respected_without_trade_prices() -> None:
    decision = _blocked_decision()
    record = compute_outcome(
        decision,
        OutcomeInput(decision_id=decision["decision_id"], contracts=0),
        recorded_at=AS_OF,
    )
    assert record.gate_followed is True
    assert record.gate_quality == "blocked_respected"
    assert record.realized_pnl_usd == 0.0
    assert record.realized_r is None


def test_labels_overridden_block_that_lost_money_as_good_block() -> None:
    decision = _blocked_decision()
    record = compute_outcome(
        decision,
        OutcomeInput(
            decision_id=decision["decision_id"],
            contracts=1,
            entry_price=1.18,
            exit_price=0.50,
            exit_reason="manual_stop",
        ),
        recorded_at=AS_OF,
    )
    assert record.gate_followed is False
    assert record.gate_quality == "good_block_overridden"
    assert record.realized_pnl_usd == -68.0


def test_labels_reduced_size_override() -> None:
    decision = _allowed_decision(contracts=3)
    assert decision["decision"] == "REDUCED"
    assert decision["recommended_contracts"] == 1
    record = compute_outcome(
        decision,
        OutcomeInput(
            decision_id=decision["decision_id"],
            contracts=3,
            entry_price=1.23,
            exit_price=0.80,
            exit_reason="manual_stop",
        ),
        recorded_at=AS_OF,
    )
    assert record.gate_followed is False
    assert record.gate_quality == "good_reduction_overridden"
    assert record.realized_pnl_usd == -129.0


def test_load_decision_and_append_outcome_jsonl(tmp_path) -> None:
    decision = _allowed_decision()
    decisions_path = append_journal(
        evaluate_trade(TradeTicket(
            underlying="SPY",
            option_type="call",
            expiration=date(2026, 5, 18),
            strike=740.0,
            bid=1.20,
            ask=1.26,
            contracts=1,
            underlying_price=739.50,
            invalidation=737.80,
            thesis="VWAP reclaim with higher low",
            setup="trend_pullback",
            as_of=AS_OF,
            quote_timestamp=AS_OF,
        )),
        tmp_path / "decisions.jsonl",
    )
    loaded = load_decision(decisions_path, json.loads(decisions_path.read_text())["decision_id"])
    record = compute_outcome(
        loaded,
        OutcomeInput(
            decision_id=loaded["decision_id"],
            contracts=1,
            entry_price=1.23,
            exit_price=1.30,
        ),
        recorded_at=AS_OF,
    )
    outcomes_path = append_outcome(record, tmp_path / "outcomes.jsonl")
    rows = [json.loads(line) for line in outcomes_path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["decision_id"] == loaded["decision_id"]
    assert rows[0]["schema_version"] == "zero_dte_outcome_v1"
    assert rows[0]["gate_quality"] == "allowed_winner"
    assert decision["underlying"] == "SPY"


def test_missing_decision_raises(tmp_path) -> None:
    path = tmp_path / "decisions.jsonl"
    path.write_text("")
    with pytest.raises(DecisionNotFoundError):
        load_decision(path, "missing")


def test_contracts_require_entry_and_exit() -> None:
    decision = _allowed_decision()
    with pytest.raises(OutcomeInputError):
        compute_outcome(
            decision,
            OutcomeInput(decision_id=decision["decision_id"], contracts=1),
        )


def test_append_outcome_blocks_duplicate_decision_id(tmp_path) -> None:
    decision = _allowed_decision()
    record = compute_outcome(
        decision,
        OutcomeInput(
            decision_id=decision["decision_id"],
            contracts=1,
            entry_price=1.23,
            exit_price=1.30,
        ),
        recorded_at=AS_OF,
    )
    path = tmp_path / "outcomes.jsonl"
    append_outcome(record, path)
    with pytest.raises(DuplicateOutcomeError):
        append_outcome(record, path)
