"""Tests for the local 0DTE dashboard API."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from polybot.hybrid import zero_dte_dashboard as dash
from polybot.hybrid.zero_dte_alpaca import AlpacaChainResult
from polybot.hybrid.zero_dte_chain import OptionChainRow
from polybot.hybrid.zero_dte_gate import NEW_YORK


CHAIN = """symbol,type,expiration,strike,bid,ask,delta,volume,oi,as_of
SPY,C,2026-05-18,738,2.60,2.68,0.70,900,2000,2026-05-18T10:00:00-04:00
SPY,C,2026-05-18,740,1.20,1.26,0.46,800,1800,2026-05-18T10:00:00-04:00
SPY,C,2026-05-18,745,0.22,0.36,0.18,100,300,2026-05-18T10:00:00-04:00
"""


def _body() -> dict:
    return {
        "chain_csv": CHAIN,
        "underlying": "SPY",
        "direction": "bullish",
        "expiry": "2026-05-18",
        "underlying_price": 739.50,
        "invalidation": 737.80,
        "thesis": "VWAP reclaim with higher low",
        "setup": "trend_pullback",
        "contracts": 1,
        "vwap_state": "above",
        "trend_state": "up",
        "opening_range_state": "above",
        "as_of": "2026-05-18T10:00:00-04:00",
    }


def test_dashboard_table_endpoint_highlights_candidate(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dash, "DECISIONS_PATH", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(dash, "OUTCOMES_PATH", tmp_path / "outcomes.jsonl")
    monkeypatch.setattr(dash, "CONFIG_PATH", Path("config/hybrid_zero_dte.json"))
    client = TestClient(dash.app)
    response = client.post("/api/table", json=_body())
    assert response.status_code == 200
    payload = response.json()
    assert payload["highlighted"]["strike"] == 740.0
    assert payload["highlighted"]["decision"] == "ALLOWED"


def test_dashboard_live_endpoint_highlights_without_pasted_chain(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dash, "DECISIONS_PATH", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(dash, "OUTCOMES_PATH", tmp_path / "outcomes.jsonl")
    monkeypatch.setattr(dash, "CONFIG_PATH", Path("config/hybrid_zero_dte.json"))

    def fake_fetch_alpaca_zero_dte_chain(**kwargs) -> AlpacaChainResult:
        assert kwargs["underlying"] == "SPY"
        assert kwargs["option_type"] == "call"
        return AlpacaChainResult(
            underlying="SPY",
            expiration=date(2026, 5, 18),
            option_type="call",
            underlying_price=739.50,
            quote_timestamp=datetime(2026, 5, 18, 10, 0, tzinfo=NEW_YORK),
            rows=[
                OptionChainRow("SPY", "call", date(2026, 5, 18), 738.0, 2.60, 2.68, delta=0.70, volume=900, open_interest=2000),
                OptionChainRow("SPY", "call", date(2026, 5, 18), 740.0, 1.20, 1.26, delta=0.46, volume=800, open_interest=1800),
                OptionChainRow("SPY", "call", date(2026, 5, 18), 745.0, 0.22, 0.36, delta=0.18, volume=100, open_interest=300),
            ],
        )

    monkeypatch.setattr(dash, "fetch_alpaca_zero_dte_chain", fake_fetch_alpaca_zero_dte_chain)
    client = TestClient(dash.app)
    body = _body()
    body.pop("chain_csv")
    body.pop("underlying_price")
    response = client.post("/api/live-table", json=body)
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"]["type"] == "alpaca"
    assert payload["source"]["underlying_price"] == 739.50
    assert payload["highlighted"]["strike"] == 740.0

    saved = client.post("/api/save-highlight", json={**body, "source_mode": "live"})
    assert saved.status_code == 200
    assert saved.json()["strike"] == 740.0


def test_dashboard_save_and_outcome_flow(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dash, "DECISIONS_PATH", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(dash, "OUTCOMES_PATH", tmp_path / "outcomes.jsonl")
    monkeypatch.setattr(dash, "CONFIG_PATH", Path("config/hybrid_zero_dte.json"))
    client = TestClient(dash.app)
    saved = client.post("/api/save-highlight", json=_body())
    assert saved.status_code == 200
    decision_id = saved.json()["decision_id"]

    outcome = client.post("/api/outcome", json={
        "decision_id": decision_id,
        "exit_price": 1.63,
        "exit_reason": "target",
        "underlying_exit_price": 741.20,
    })
    assert outcome.status_code == 200
    assert outcome.json()["gate_quality"] == "allowed_winner"

    review = client.get("/api/review")
    assert review.status_code == 200
    assert review.json()["summary"]["closed_trades"] == 1
