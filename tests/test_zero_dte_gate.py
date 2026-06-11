"""Tests for the SPY/QQQ 0DTE long-options trade gate."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta

from polybot.hybrid.zero_dte_gate import (
    DuplicateDecisionError,
    NEW_YORK,
    TradeTicket,
    ZeroDteGateConfig,
    append_journal,
    evaluate_trade,
)


AS_OF = datetime(2026, 5, 18, 10, 0, tzinfo=NEW_YORK)
EXPIRY = date(2026, 5, 18)


def _ticket(**overrides) -> TradeTicket:
    data = {
        "underlying": "SPY",
        "option_type": "call",
        "expiration": EXPIRY,
        "strike": 740.0,
        "bid": 1.20,
        "ask": 1.26,
        "contracts": 1,
        "underlying_price": 739.50,
        "invalidation": 737.80,
        "thesis": "VWAP reclaim with higher low",
        "setup": "trend_pullback",
        "as_of": AS_OF,
        "quote_timestamp": AS_OF - timedelta(seconds=10),
    }
    data.update(overrides)
    return TradeTicket(**data)


def test_allows_spy_0dte_long_call() -> None:
    result = evaluate_trade(_ticket())
    assert result.decision == "ALLOWED"
    assert result.strategy == "long_call"
    assert result.direction == "bullish"
    assert result.recommended_contracts == 1
    assert result.order_instruction is not None
    assert "BUY_TO_OPEN 1 SPY 2026-05-18 740.00 CALL" in result.order_instruction


def test_allows_qqq_0dte_long_put() -> None:
    result = evaluate_trade(_ticket(
        underlying="QQQ",
        option_type="put",
        strike=600.0,
        underlying_price=601.25,
        invalidation=604.10,
        thesis="Failed breakout below opening range",
        setup="failed_breakout",
    ))
    assert result.decision == "ALLOWED"
    assert result.strategy == "long_put"
    assert result.direction == "bearish"
    assert result.order_instruction is not None
    assert "QQQ 2026-05-18 600.00 PUT" in result.order_instruction


def test_blocks_wide_spread() -> None:
    result = evaluate_trade(_ticket(bid=1.00, ask=1.35))
    assert result.decision == "BLOCKED"
    codes = {issue.code for issue in result.hard_blocks}
    assert "spread_abs_too_wide" in codes
    assert "spread_pct_too_wide" in codes


def test_blocks_invalid_quote() -> None:
    result = evaluate_trade(_ticket(bid=1.30, ask=1.20))
    assert result.decision == "BLOCKED"
    assert "invalid_quote" in {issue.code for issue in result.hard_blocks}


def test_blocks_missing_invalidation() -> None:
    result = evaluate_trade(_ticket(invalidation=None))
    assert result.decision == "BLOCKED"
    assert "missing_invalidation" in {issue.code for issue in result.hard_blocks}


def test_blocks_invalidation_on_wrong_side() -> None:
    call = evaluate_trade(_ticket(invalidation=741.0))
    put = evaluate_trade(_ticket(
        option_type="put",
        underlying_price=739.50,
        invalidation=738.0,
    ))
    assert "bullish_invalidation_not_below_price" in {
        issue.code for issue in call.hard_blocks
    }
    assert "bearish_invalidation_not_above_price" in {
        issue.code for issue in put.hard_blocks
    }


def test_blocks_bullish_trend_setup_below_vwap() -> None:
    result = evaluate_trade(_ticket(vwap_state="below", trend_state="up"))
    assert result.decision == "BLOCKED"
    assert "bullish_context_below_vwap" in {
        issue.code for issue in result.hard_blocks
    }


def test_blocks_bearish_trend_setup_above_vwap() -> None:
    result = evaluate_trade(_ticket(
        option_type="put",
        underlying_price=739.50,
        invalidation=741.0,
        vwap_state="above",
        trend_state="down",
    ))
    assert result.decision == "BLOCKED"
    assert "bearish_context_above_vwap" in {
        issue.code for issue in result.hard_blocks
    }


def test_blocks_one_contract_above_trade_cap() -> None:
    result = evaluate_trade(_ticket(bid=2.40, ask=2.46), ZeroDteGateConfig(
        max_trade_risk_usd=50.0,
        max_spread_abs=0.20,
        max_spread_pct=0.12,
    ))
    assert result.decision == "BLOCKED"
    assert "one_contract_exceeds_trade_cap" in {
        issue.code for issue in result.hard_blocks
    }


def test_blocks_non_zero_dte_expiration() -> None:
    result = evaluate_trade(_ticket(expiration=date(2026, 5, 19)))
    assert result.decision == "BLOCKED"
    assert "not_zero_dte" in {issue.code for issue in result.hard_blocks}


def test_reduces_contracts_under_trade_risk_cap() -> None:
    result = evaluate_trade(_ticket(contracts=3), ZeroDteGateConfig(
        max_trade_risk_usd=250.0,
        daily_loss_limit_usd=500.0,
    ))
    assert result.decision == "REDUCED"
    assert result.recommended_contracts == 2
    assert "contract_count_reduced" in {issue.code for issue in result.reductions}


def test_reduces_after_two_losses() -> None:
    result = evaluate_trade(_ticket(
        bid=0.40,
        ask=0.44,
        contracts=4,
        consecutive_losses=2,
    ), ZeroDteGateConfig(max_trade_risk_usd=200.0))
    assert result.decision == "REDUCED"
    assert result.recommended_contracts == 2
    codes = {issue.code for issue in result.reductions}
    assert "two_loss_reduction" in codes
    assert "contract_count_reduced" in codes


def test_blocks_after_three_losses() -> None:
    result = evaluate_trade(_ticket(consecutive_losses=3))
    assert result.decision == "BLOCKED"
    assert "loss_streak_block" in {issue.code for issue in result.hard_blocks}


def test_blocks_after_cutoff() -> None:
    result = evaluate_trade(_ticket(as_of=datetime(2026, 5, 18, 15, 31, tzinfo=NEW_YORK)))
    assert result.decision == "BLOCKED"
    assert "after_cutoff" in {issue.code for issue in result.hard_blocks}


def test_blocks_stale_quote() -> None:
    result = evaluate_trade(_ticket(quote_timestamp=AS_OF - timedelta(seconds=61)))
    assert result.decision == "BLOCKED"
    assert "stale_quote" in {issue.code for issue in result.hard_blocks}


def test_journal_appends_jsonl(tmp_path) -> None:
    result = evaluate_trade(_ticket())
    journal = append_journal(result, tmp_path / "decisions.jsonl")
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["schema_version"] == "zero_dte_decision_v1"
    assert rows[0]["decision_key"]
    assert rows[0]["vwap_state"] == "unknown"
    assert rows[0]["decision"] == "ALLOWED"
    assert rows[0]["execution_mode"] == "manual_only"


def test_journal_blocks_duplicate_decision_key(tmp_path) -> None:
    result = evaluate_trade(_ticket())
    journal = tmp_path / "decisions.jsonl"
    append_journal(result, journal)
    try:
        append_journal(result, journal)
    except DuplicateDecisionError:
        pass
    else:
        raise AssertionError("expected duplicate decision to be blocked")
