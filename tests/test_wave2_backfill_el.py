"""Unit tests for `scripts/wave2_backfill_el.py` — Tier 1 default gate.

Uses mocked Gamma responses to verify the Day-5 backfill:
- Correctly filters to CLOSED EL markets with `closedTime != null`
- Writes `observation_type="backfill"` rows
- Reports the §7 Day-5 stop condition (< 20 resolved markets)
- Handles HTTP errors / malformed pages without crashing
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

# scripts is on sys.path via tests/conftest.py
from wave2_backfill_el import run_backfill, STOP_CONDITION_MIN_RESOLVED


class _FakeResp:
    def __init__(self, status_code: int, payload: Any):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


def _make_event(market_slug: str, closed_time: str | None, end_date: str):
    return {
        "slug": market_slug + "-event",
        "tags": [{"slug": "politics"}],
        "category": "politics",
        "markets": [
            {
                "slug": market_slug,
                "question": f"Is {market_slug} resolved?",
                "endDate": end_date,
                "closedTime": closed_time,
            },
        ],
    }


def _http_get_from_pages(pages):
    """Return an http_get callable that serves pages[offset/limit]."""
    def _fn(url: str, params: dict[str, Any]) -> _FakeResp:
        limit = int(params.get("limit") or 200)
        offset = int(params.get("offset") or 0)
        idx = offset // limit
        if idx < len(pages):
            return _FakeResp(200, pages[idx])
        return _FakeResp(200, [])
    return _fn


class TestBackfillFiltering:

    def test_skips_non_el_markets(self, tmp_path: Path) -> None:
        # Market with sports tag won't classify as EL
        sports_event = {
            "slug": "nba-finals",
            "tags": [{"slug": "nba"}],  # classify_market → SP
            "category": "sports",
            "markets": [{
                "slug": "nba-finals-2026",
                "question": "Who wins?",
                "endDate": "2026-04-20T00:00:00Z",
                "closedTime": "2026-04-21T00:00:00Z",
            }],
        }
        el_event = _make_event("some-el", "2026-04-21T00:00:00Z", "2026-04-20T00:00:00Z")
        http = _http_get_from_pages([[sports_event, el_event]])

        stats = run_backfill(
            journal_path=tmp_path / "obs.jsonl",
            lookback_days=30,
            http_get=http,
            sleep=lambda _s: None,
            now=datetime(2026, 4, 22, tzinfo=timezone.utc),
        )
        # Only the EL market should have been recorded
        assert stats["rows_written"] == 1
        assert stats["el_markets_seen"] == 1
        assert stats["closed_el_seen"] == 1

    def test_skips_markets_without_closed_time(self, tmp_path: Path) -> None:
        # Two EL markets: one closed, one still pending
        closed = _make_event("el-closed", "2026-04-21T00:00:00Z", "2026-04-20T00:00:00Z")
        pending = _make_event("el-pending", None, "2026-04-20T00:00:00Z")
        http = _http_get_from_pages([[closed, pending]])

        stats = run_backfill(
            journal_path=tmp_path / "obs.jsonl",
            lookback_days=30,
            http_get=http,
            sleep=lambda _s: None,
            now=datetime(2026, 4, 22, tzinfo=timezone.utc),
        )
        assert stats["el_markets_seen"] == 2
        assert stats["closed_el_seen"] == 1
        assert stats["rows_written"] == 1

    def test_all_rows_tagged_observation_type_backfill(self, tmp_path: Path) -> None:
        closed = _make_event("el-1", "2026-04-21T00:00:00Z", "2026-04-20T00:00:00Z")
        http = _http_get_from_pages([[closed]])

        journal = tmp_path / "obs.jsonl"
        run_backfill(
            journal_path=journal,
            lookback_days=30,
            http_get=http,
            sleep=lambda _s: None,
            now=datetime(2026, 4, 22, tzinfo=timezone.utc),
        )
        lines = journal.read_text().splitlines()
        for line in lines:
            row = json.loads(line)
            assert row["observation_type"] == "backfill"

    def test_stop_condition_reported_when_below_threshold(
        self, tmp_path: Path
    ) -> None:
        closed = _make_event("el-1", "2026-04-21T00:00:00Z", "2026-04-20T00:00:00Z")
        http = _http_get_from_pages([[closed]])

        stats = run_backfill(
            journal_path=tmp_path / "obs.jsonl",
            lookback_days=30,
            http_get=http,
            sleep=lambda _s: None,
            now=datetime(2026, 4, 22, tzinfo=timezone.utc),
        )
        assert stats["resolved_count"] < STOP_CONDITION_MIN_RESOLVED
        assert stats["below_stop_condition"] is True

    def test_stop_condition_clear_when_above_threshold(
        self, tmp_path: Path
    ) -> None:
        # Generate 25 resolved EL events
        events = [
            _make_event(
                f"el-{i}",
                "2026-04-21T00:00:00Z",
                "2026-04-20T00:00:00Z",
            )
            for i in range(25)
        ]
        http = _http_get_from_pages([events])

        stats = run_backfill(
            journal_path=tmp_path / "obs.jsonl",
            lookback_days=30,
            http_get=http,
            sleep=lambda _s: None,
            now=datetime(2026, 4, 22, tzinfo=timezone.utc),
        )
        assert stats["resolved_count"] >= STOP_CONDITION_MIN_RESOLVED
        assert stats["below_stop_condition"] is False


class TestBackfillPagination:

    def test_stops_on_http_error(self, tmp_path: Path) -> None:
        def _fail(url, params):
            return _FakeResp(500, {})
        stats = run_backfill(
            journal_path=tmp_path / "obs.jsonl",
            lookback_days=30,
            http_get=_fail,
            sleep=lambda _s: None,
            now=datetime(2026, 4, 22, tzinfo=timezone.utc),
        )
        assert stats["rows_written"] == 0
        assert stats["below_stop_condition"] is True

    def test_stops_when_page_returns_empty(self, tmp_path: Path) -> None:
        closed = _make_event("el-1", "2026-04-21T00:00:00Z", "2026-04-20T00:00:00Z")
        # One full page then empty
        http = _http_get_from_pages([[closed]])
        stats = run_backfill(
            journal_path=tmp_path / "obs.jsonl",
            lookback_days=30,
            http_get=http,
            sleep=lambda _s: None,
            now=datetime(2026, 4, 22, tzinfo=timezone.utc),
        )
        assert stats["pages_scanned"] == 1
        assert stats["rows_written"] == 1

    def test_respects_max_pages(self, tmp_path: Path) -> None:
        # Events with empty `markets` arrays — forces pagination to continue
        # (full page) but no per-market UMA resolve calls fire (keeps the
        # http_get counter = pagination count).
        full_empty_page = [
            {"slug": f"event-{i}", "tags": [], "markets": []}
            for i in range(200)
        ]

        calls = {"n": 0}

        def _count(url, params):
            calls["n"] += 1
            return _FakeResp(200, full_empty_page)

        run_backfill(
            journal_path=tmp_path / "obs.jsonl",
            lookback_days=30,
            http_get=_count,
            sleep=lambda _s: None,
            now=datetime(2026, 4, 22, tzinfo=timezone.utc),
            max_pages=3,
        )
        # Pagination hit the max: 3 /events calls, 0 market-resolve calls
        assert calls["n"] == 3
