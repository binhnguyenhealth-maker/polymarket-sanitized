"""Tests for 0DTE option-chain candidate highlighting."""
from __future__ import annotations

from datetime import date, datetime

from polybot.hybrid.zero_dte_chain import (
    ChainSelectionContext,
    OptionChainRow,
    format_chain_table,
    load_chain_csv,
    rank_chain,
)
from polybot.hybrid.zero_dte_gate import NEW_YORK


AS_OF = datetime(2026, 5, 18, 10, 0, tzinfo=NEW_YORK)
EXPIRY = date(2026, 5, 18)


def _context(**overrides) -> ChainSelectionContext:
    data = {
        "underlying": "SPY",
        "direction": "bullish",
        "expiration": EXPIRY,
        "underlying_price": 739.50,
        "invalidation": 737.80,
        "thesis": "VWAP reclaim with higher low",
        "setup": "trend_pullback",
        "as_of": AS_OF,
        "quote_timestamp": AS_OF,
        "vwap_state": "above",
        "trend_state": "up",
        "opening_range_state": "above",
    }
    data.update(overrides)
    return ChainSelectionContext(**data)


def test_rank_chain_highlights_best_allowed_candidate() -> None:
    rows = [
        OptionChainRow("SPY", "call", EXPIRY, 738.0, 2.60, 2.68, delta=0.70, volume=900, open_interest=2000),
        OptionChainRow("SPY", "call", EXPIRY, 740.0, 1.20, 1.26, delta=0.46, volume=800, open_interest=1800),
        OptionChainRow("SPY", "call", EXPIRY, 745.0, 0.22, 0.36, delta=0.18, volume=100, open_interest=300),
    ]
    ranked = rank_chain(rows, _context())
    highlighted = [candidate for candidate in ranked if candidate.highlighted]
    assert len(highlighted) == 1
    assert highlighted[0].row.strike == 740.0
    assert highlighted[0].decision.decision == "ALLOWED"
    assert highlighted[0].decision.order_instruction is not None


def test_rank_chain_excludes_wrong_direction_and_blocks_bad_context() -> None:
    rows = [
        OptionChainRow("SPY", "put", EXPIRY, 739.0, 1.0, 1.06, delta=-0.48, volume=800, open_interest=1800),
        OptionChainRow("SPY", "call", EXPIRY, 740.0, 1.2, 1.26, delta=0.46, volume=800, open_interest=1800),
    ]
    ranked = rank_chain(rows, _context(vwap_state="below"))
    assert len(ranked) == 1
    assert ranked[0].row.option_type == "call"
    assert ranked[0].decision.decision == "BLOCKED"
    assert not any(candidate.highlighted for candidate in ranked)


def test_format_chain_table_marks_buy() -> None:
    rows = [
        OptionChainRow("QQQ", "put", EXPIRY, 600.0, 1.00, 1.06, delta=-0.45, volume=700, open_interest=1400),
    ]
    ranked = rank_chain(rows, _context(
        underlying="QQQ",
        direction="bearish",
        underlying_price=601.25,
        invalidation=604.10,
        setup="failed_breakout",
        vwap_state="below",
        trend_state="down",
        opening_range_state="below",
    ))
    table = format_chain_table(ranked)
    assert "BUY" in table
    assert "PUT" in table
    assert "spread 5.8%" in table


def test_load_chain_csv_accepts_common_headers(tmp_path) -> None:
    path = tmp_path / "chain.csv"
    path.write_text(
        "symbol,type,expiration,strike,bid,ask,delta,volume,oi,as_of\n"
        "SPY,C,2026-05-18,740,1.20,1.26,0.46,800,1800,2026-05-18T10:00:00-04:00\n"
    )
    rows = load_chain_csv(path)
    assert len(rows) == 1
    assert rows[0].underlying == "SPY"
    assert rows[0].option_type == "call"
    assert rows[0].open_interest == 1800
