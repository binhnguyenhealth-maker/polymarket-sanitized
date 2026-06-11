"""Tests for 0DTE daily review and automatic state derivation."""
from __future__ import annotations

import json
from datetime import date, datetime

from polybot.hybrid.zero_dte_gate import NEW_YORK, TradeTicket, append_journal, evaluate_trade
from polybot.hybrid.zero_dte_outcome import OutcomeInput, append_outcome, compute_outcome
from polybot.hybrid.zero_dte_review import build_review, compute_daily_state, format_review


AS_OF = datetime(2026, 5, 18, 10, 0, tzinfo=NEW_YORK)


def _decision(**overrides):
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
    return evaluate_trade(TradeTicket(**data))


def test_compute_daily_state_from_outcomes(tmp_path) -> None:
    outcomes = tmp_path / "outcomes.jsonl"
    winner = _decision()
    loser = _decision(option_type="put", underlying_price=739.5, invalidation=741.0)
    append_outcome(
        compute_outcome(
            winner.to_dict(),
            OutcomeInput(
                decision_id=winner.decision_id,
                contracts=1,
                entry_price=1.23,
                exit_price=1.43,
                exited_at=AS_OF,
            ),
            recorded_at=AS_OF,
        ),
        outcomes,
    )
    append_outcome(
        compute_outcome(
            loser.to_dict(),
            OutcomeInput(
                decision_id=loser.decision_id,
                contracts=1,
                entry_price=1.23,
                exit_price=0.90,
                exited_at=AS_OF,
            ),
            recorded_at=AS_OF,
        ),
        outcomes,
    )

    state = compute_daily_state(outcomes, as_of=AS_OF)
    assert state.net_pnl_usd == -13.0
    assert state.daily_loss_usd == 13.0
    assert state.consecutive_losses == 1
    assert state.outcome_count == 2


def test_build_review_lists_open_decisions_and_summary(tmp_path) -> None:
    decisions_path = tmp_path / "decisions.jsonl"
    outcomes_path = tmp_path / "outcomes.jsonl"
    closed = _decision()
    open_decision = _decision(strike=741.0, bid=0.80, ask=0.86)
    append_journal(closed, decisions_path)
    append_journal(open_decision, decisions_path)
    append_outcome(
        compute_outcome(
            closed.to_dict(),
            OutcomeInput(
                decision_id=closed.decision_id,
                contracts=1,
                entry_price=1.23,
                exit_price=1.63,
                exited_at=AS_OF,
            ),
            recorded_at=AS_OF,
        ),
        outcomes_path,
    )

    review = build_review(
        decisions_path,
        outcomes_path,
        trading_date=date(2026, 5, 18),
        as_of=AS_OF,
    )
    assert review["summary"]["decisions"] == 2
    assert review["summary"]["closed_trades"] == 1
    assert review["summary"]["open_decisions"] == 1
    assert review["summary"]["net_pnl_usd"] == 40.0
    assert review["open_decisions"][0]["decision_id"] == open_decision.decision_id
    assert "Open decisions needing outcome" in format_review(review)


def test_review_json_payload_is_serializable(tmp_path) -> None:
    review = build_review(
        tmp_path / "missing_decisions.jsonl",
        tmp_path / "missing_outcomes.jsonl",
        trading_date=date(2026, 5, 18),
        as_of=AS_OF,
    )
    assert json.loads(json.dumps(review))["summary"]["decisions"] == 0
