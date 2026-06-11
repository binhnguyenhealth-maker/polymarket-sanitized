"""Unit tests for `polybot.research.uma_adapter` — Tier 1 (default-gate, no network).

Per Wave 2 spec §8 (tiered testing): these tests use fixtures captured from
Day-1 Gamma verification. They do NOT touch the network. Integration tests
that hit the live Gamma API live at `tests/integration/test_uma_adapter_live.py`
and are opt-in via `pytest -m integration`.

Coverage:
- `_parse_iso_to_ms`: all three ISO formats observed in Gamma responses
- `classify_resolution`: each UmaStatus path (RESOLVED, PENDING, TIMEOUT,
   NOT_YET_ENDED, UNKNOWN)
- `UmaAdapter.resolve_via_uma`: full flow with injected `http_get` mock
- `UmaResolution.to_dict`: flat serialization shape for JSONL persistence
- `UmaAdapter.resolve_via_polygon_rpc`: raises NotImplementedError
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from polybot.research.uma_adapter import (
    UmaAdapter,
    UmaResolution,
    UmaStatus,
    _parse_iso_to_ms,
    classify_resolution,
)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "gamma_responses"


def _load_fixture(name: str) -> dict[str, Any]:
    """Load a Gamma-shape JSON fixture by filename stem."""
    path = FIXTURES_DIR / f"{name}.json"
    return json.loads(path.read_text())


class _FakeResp:
    """Minimal stub imitating `httpx.Response` for dependency injection."""

    def __init__(self, status_code: int, payload: Any):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


def _make_http_get(status_code: int, payload: Any):
    """Return an http_get callable (url, params) -> _FakeResp.

    This matches the signature expected by `UmaAdapter.__init__(http_get=...)`.
    """
    def _fn(url: str, params: dict[str, Any]) -> _FakeResp:
        return _FakeResp(status_code, payload)
    return _fn


def _wrap_event(
    market_payload: dict[str, Any] | list[dict[str, Any]],
    *,
    event_slug: str | None = None,
) -> list[dict[str, Any]]:
    """Wrap one or more market payloads in the Gamma `/events` response envelope
    (a list of events, each with a `markets` array).

    Gamma's real shape: `/events?slug=<event_slug>` returns [event] where
    event.markets is a list of markets with their own slugs. The event_slug
    and market_slug are DIFFERENT identifiers.
    """
    markets = (
        market_payload if isinstance(market_payload, list) else [market_payload]
    )
    ev_slug = (
        event_slug
        or (markets[0].get("event_slug") if markets else None)
        or (markets[0].get("slug") if markets else None)
    )
    return [{"slug": ev_slug, "markets": markets}]


# Derive the reference wall-clock from a known fixture so tests are
# deterministic even as the real clock marches forward.
# Resolved fixture: endDate 2025-12-31T12:00:00Z, closedTime 2026-01-01 09:08:43+00
# Pick a wall clock well after these so RESOLVED/TIMEOUT conditions apply.
REFERENCE_NOW_MS = 1_800_000_000_000  # 2027-01-15T08:00:00Z (stable anchor)


# ---------------------------------------------------------------------------
# _parse_iso_to_ms
# ---------------------------------------------------------------------------

class TestParseIsoToMs:
    """Gamma returns timestamps in three observed shapes; all must parse."""

    def test_z_suffix(self) -> None:
        # "2025-12-31T12:00:00Z"
        ms = _parse_iso_to_ms("2025-12-31T12:00:00Z")
        assert ms == 1_767_182_400_000

    def test_plus_0000_suffix(self) -> None:
        # "2025-12-31T12:00:00+00:00"
        ms = _parse_iso_to_ms("2025-12-31T12:00:00+00:00")
        assert ms == 1_767_182_400_000

    def test_space_separator_plus_00(self) -> None:
        # "2026-01-01 09:08:43+00" — observed on some historical markets
        ms = _parse_iso_to_ms("2026-01-01 09:08:43+00")
        # 2026-01-01T09:08:43Z = 1767258523 seconds = 1_767_258_523_000 ms
        assert ms == 1_767_258_523_000

    def test_none_input(self) -> None:
        assert _parse_iso_to_ms(None) is None

    def test_empty_string(self) -> None:
        assert _parse_iso_to_ms("") is None

    def test_non_string(self) -> None:
        # Gamma has been observed to return numbers for some fields — we
        # must not crash on unexpected types.
        assert _parse_iso_to_ms(12345) is None  # type: ignore[arg-type]

    def test_malformed_string(self) -> None:
        assert _parse_iso_to_ms("not-a-date") is None

    def test_naive_iso_gets_utc(self) -> None:
        # If Gamma ever returns a naive ISO (no timezone), treat as UTC
        ms = _parse_iso_to_ms("2025-12-31T12:00:00")
        assert ms == 1_767_182_400_000


# ---------------------------------------------------------------------------
# classify_resolution (pure function)
# ---------------------------------------------------------------------------

class TestClassifyResolution:
    """Each UmaStatus branch must be reachable via a realistic Gamma payload."""

    def test_resolved_fixture(self) -> None:
        payload = _load_fixture("el_market_resolved")
        status = classify_resolution(payload, now_ms=REFERENCE_NOW_MS)
        assert status == UmaStatus.RESOLVED

    def test_pending_within_timeout(self) -> None:
        # endDate 2 hours ago, closedTime null → PENDING (within 48h default)
        now_ms = 1_800_000_000_000
        end_ms = now_ms - 2 * 3_600_000  # 2h ago
        payload = {
            "endDate": _ms_to_iso_z(end_ms),
            "closedTime": None,
        }
        status = classify_resolution(payload, now_ms=now_ms)
        assert status == UmaStatus.PENDING

    def test_timeout_past_threshold(self) -> None:
        # endDate 72h ago, closedTime null, timeout 48h → TIMEOUT
        now_ms = 1_800_000_000_000
        end_ms = now_ms - 72 * 3_600_000
        payload = {
            "endDate": _ms_to_iso_z(end_ms),
            "closedTime": None,
        }
        status = classify_resolution(payload, now_ms=now_ms, timeout_hours=48.0)
        assert status == UmaStatus.TIMEOUT

    def test_timeout_configurable(self) -> None:
        # Same 72h gap, but timeout raised to 120h → still PENDING
        now_ms = 1_800_000_000_000
        end_ms = now_ms - 72 * 3_600_000
        payload = {
            "endDate": _ms_to_iso_z(end_ms),
            "closedTime": None,
        }
        status = classify_resolution(payload, now_ms=now_ms, timeout_hours=120.0)
        assert status == UmaStatus.PENDING

    def test_not_yet_ended(self) -> None:
        payload = _load_fixture("el_market_future")
        # Pick a wall-clock BEFORE the fixture's 2026-05-10 endDate.
        now_before = 1_704_067_200_000  # 2024-01-01T00:00:00Z
        status = classify_resolution(payload, now_ms=now_before)
        assert status == UmaStatus.NOT_YET_ENDED

    def test_unknown_shape_not_dict(self) -> None:
        # classify_resolution must not crash on an unexpected response.
        assert classify_resolution("oops") == UmaStatus.UNKNOWN  # type: ignore[arg-type]
        assert classify_resolution([]) == UmaStatus.UNKNOWN  # type: ignore[arg-type]

    def test_unknown_when_end_date_missing(self) -> None:
        payload = {"closedTime": None}  # no endDate
        assert classify_resolution(payload, now_ms=REFERENCE_NOW_MS) == UmaStatus.UNKNOWN

    def test_snake_case_keys_also_accepted(self) -> None:
        # Some Gamma endpoints return snake_case; the adapter handles both.
        now_ms = 1_800_000_000_000
        payload = {
            "end_date": _ms_to_iso_z(now_ms - 3_600_000),
            "closed_time": None,
        }
        assert classify_resolution(payload, now_ms=now_ms) == UmaStatus.PENDING


def _ms_to_iso_z(ms: int) -> str:
    """Helper: convert epoch ms to `YYYY-MM-DDTHH:MM:SSZ` (matching Gamma)."""
    from datetime import datetime, timezone as _tz
    return (
        datetime.fromtimestamp(ms / 1000.0, tz=_tz.utc)
        .strftime("%Y-%m-%dT%H:%M:%SZ")
    )


# ---------------------------------------------------------------------------
# UmaAdapter.resolve_via_uma (full flow, mocked HTTP)
# ---------------------------------------------------------------------------

class TestResolveViaUma:
    """End-to-end adapter behavior using a mocked http_get callable."""

    def test_resolved_market_returns_resolution_with_latency(self) -> None:
        fixture = _load_fixture("el_market_resolved")
        http = _make_http_get(200, _wrap_event(fixture))
        adapter = UmaAdapter(http_get=http)

        result = adapter.resolve_via_uma(
            fixture["slug"],
            event_slug=fixture["event_slug"],
            now_ms=REFERENCE_NOW_MS,
        )

        assert isinstance(result, UmaResolution)
        assert result.market_slug == fixture["slug"]
        assert result.status == UmaStatus.RESOLVED
        assert result.closed_time == fixture["closedTime"]
        assert result.end_date == fixture["endDate"]
        assert result.resolution_source == fixture["resolvedBy"]
        # latency: closedTime - endDate = 2026-01-01 09:08:43Z - 2025-12-31 12:00:00Z
        # = 21h 08m 43s = 76_123 seconds
        assert result.latency_s == pytest.approx(76_123.0, abs=1.0)

    def test_pending_market_has_null_latency(self) -> None:
        fixture = _load_fixture("el_market_pending")
        http = _make_http_get(200, _wrap_event(fixture))
        adapter = UmaAdapter(http_get=http)

        # Use a wall-clock that makes the endDate appear ~10h in the past.
        # endDate: 2026-06-30T12:00:00Z → ms = 1_782_216_000_000 ish
        # pick now = endDate + 10h.
        end_ms = _parse_iso_to_ms(fixture["endDate"])
        assert end_ms is not None
        now_ms = end_ms + 10 * 3_600_000

        result = adapter.resolve_via_uma(
            fixture["slug"], event_slug=fixture["event_slug"], now_ms=now_ms
        )

        assert result.status == UmaStatus.PENDING
        assert result.closed_time is None
        assert result.latency_s is None

    def test_future_market_not_yet_ended(self) -> None:
        fixture = _load_fixture("el_market_future")
        http = _make_http_get(200, _wrap_event(fixture))
        adapter = UmaAdapter(http_get=http)

        # wall-clock WAY before 2026-05-10
        now_ms = 1_704_067_200_000  # 2024-01-01T00:00:00Z
        result = adapter.resolve_via_uma(
            fixture["slug"], event_slug=fixture["event_slug"], now_ms=now_ms
        )

        assert result.status == UmaStatus.NOT_YET_ENDED
        assert result.closed_time is None
        assert result.latency_s is None

    def test_http_error_returns_unknown(self) -> None:
        # 500 response → adapter returns UNKNOWN, no crash
        http = _make_http_get(500, {})
        adapter = UmaAdapter(http_get=http)

        result = adapter.resolve_via_uma("some-slug", now_ms=REFERENCE_NOW_MS)
        assert result.status == UmaStatus.UNKNOWN
        assert result.closed_time is None
        assert result.end_date is None
        assert result.resolution_source is None
        assert result.latency_s is None

    def test_empty_events_list_returns_unknown(self) -> None:
        http = _make_http_get(200, [])
        adapter = UmaAdapter(http_get=http)
        result = adapter.resolve_via_uma("nonexistent-slug", now_ms=REFERENCE_NOW_MS)
        assert result.status == UmaStatus.UNKNOWN

    def test_event_with_no_markets_uses_event_level_fields(self) -> None:
        # Some events lack a `markets` array — the adapter falls back to
        # event-level closedTime/endDate/resolvedBy.
        event_only = [
            {
                "slug": "event-shaped",
                "endDate": "2025-12-31T12:00:00Z",
                "closedTime": "2026-01-01T00:00:00Z",
                "resolvedBy": "0xabc",
                "markets": [],
            }
        ]
        http = _make_http_get(200, event_only)
        adapter = UmaAdapter(http_get=http)

        result = adapter.resolve_via_uma("event-shaped", now_ms=REFERENCE_NOW_MS)
        assert result.status == UmaStatus.RESOLVED
        assert result.resolution_source == "0xabc"
        assert result.latency_s is not None

    def test_http_exception_returns_unknown(self) -> None:
        def _raise(url: str, params: dict[str, Any]) -> Any:
            raise RuntimeError("simulated network failure")
        adapter = UmaAdapter(http_get=_raise)
        result = adapter.resolve_via_uma("x", now_ms=REFERENCE_NOW_MS)
        assert result.status == UmaStatus.UNKNOWN

    def test_custom_timeout_hours_propagates(self) -> None:
        # Build a payload 60h past endDate; default=48h → TIMEOUT,
        # override=72h → PENDING. Prove the ctor arg actually reaches
        # classify_resolution.
        now_ms = 1_800_000_000_000
        end_ms = now_ms - 60 * 3_600_000
        payload = {
            "slug": "custom-timeout",
            "endDate": _ms_to_iso_z(end_ms),
            "closedTime": None,
        }
        http = _make_http_get(200, _wrap_event(payload))

        # Default 48h → TIMEOUT
        adapter_default = UmaAdapter(http_get=http)
        assert (
            adapter_default.resolve_via_uma("custom-timeout", now_ms=now_ms).status
            == UmaStatus.TIMEOUT
        )

        # Override 72h → PENDING
        adapter_long = UmaAdapter(http_get=http, resolution_timeout_hours=72.0)
        assert (
            adapter_long.resolve_via_uma("custom-timeout", now_ms=now_ms).status
            == UmaStatus.PENDING
        )

    def test_passes_event_slug_as_query_param(self) -> None:
        # Make sure the adapter hits `/events?slug=<event_slug>` — Gamma's
        # /events filter matches event slugs, NOT market slugs.
        captured: dict[str, Any] = {}

        def _capture(url: str, params: dict[str, Any]) -> _FakeResp:
            captured["url"] = url
            captured["params"] = dict(params)
            return _FakeResp(200, _wrap_event(_load_fixture("el_market_resolved")))

        adapter = UmaAdapter(http_get=_capture, gamma_base_url="https://example.com/")
        adapter.resolve_via_uma(
            "my-market-slug",
            event_slug="my-event-slug",
            now_ms=REFERENCE_NOW_MS,
        )

        # rstrip("/") in ctor means no trailing slash
        assert captured["url"] == "https://example.com/events"
        # Event slug (not market slug) is sent to Gamma
        assert captured["params"].get("slug") == "my-event-slug"

    def test_omitted_event_slug_falls_back_to_market_slug(self) -> None:
        # Legacy / single-market events where event_slug == market_slug.
        captured: dict[str, Any] = {}

        def _capture(url: str, params: dict[str, Any]) -> _FakeResp:
            captured["url"] = url
            captured["params"] = dict(params)
            return _FakeResp(200, _wrap_event(_load_fixture("el_market_resolved")))

        adapter = UmaAdapter(http_get=_capture)
        adapter.resolve_via_uma("single-slug", now_ms=REFERENCE_NOW_MS)
        assert captured["params"].get("slug") == "single-slug"

    def test_event_payload_cache_avoids_duplicate_fetches(self) -> None:
        """Regression: 2026-04-22 live-recorder thrashing bug.

        EL events contain N candidate markets (e.g. 20 candidates for a
        legislative-assembly election). Without event-level caching, calling
        `resolve_via_uma(market_slug, event_slug)` per market triggered N
        identical /events?slug=<event_slug> fetches per cycle.

        With `event_payload_cache` passed in, the adapter fetches once per
        unique event_slug per cycle.
        """
        m1 = _load_fixture("el_market_resolved")  # macron-out-in-2025-834
        m2 = _load_fixture("el_market_pending")   # macron-out-by-june-30-2026-273
        assert m1["event_slug"] == m2["event_slug"]

        call_count = {"n": 0}

        def _count_fetches(url: str, params: dict[str, Any]) -> _FakeResp:
            call_count["n"] += 1
            return _FakeResp(200, _wrap_event(
                [m1, m2], event_slug=m1["event_slug"],
            ))

        adapter = UmaAdapter(http_get=_count_fetches)
        cache: dict[str, Any] = {}

        r1 = adapter.resolve_via_uma(
            m1["slug"],
            event_slug=m1["event_slug"],
            now_ms=REFERENCE_NOW_MS,
            event_payload_cache=cache,
        )
        r2 = adapter.resolve_via_uma(
            m2["slug"],
            event_slug=m2["event_slug"],
            now_ms=REFERENCE_NOW_MS,
            event_payload_cache=cache,
        )

        assert r1.status == UmaStatus.RESOLVED
        assert r2.status == UmaStatus.PENDING or r2.status in (
            UmaStatus.TIMEOUT, UmaStatus.NOT_YET_ENDED,
        )
        # ONE Gamma call for both markets
        assert call_count["n"] == 1
        assert m1["event_slug"] in cache

    def test_no_cache_still_makes_per_call_fetches(self) -> None:
        """Backward compat: callers that don't pass a cache still fetch
        per resolve_via_uma invocation — unit tests / one-offs rely on this.
        """
        m1 = _load_fixture("el_market_resolved")
        call_count = {"n": 0}

        def _count(url, params):
            call_count["n"] += 1
            return _FakeResp(200, _wrap_event([m1]))

        adapter = UmaAdapter(http_get=_count)
        adapter.resolve_via_uma(m1["slug"], event_slug=m1["event_slug"],
                                 now_ms=REFERENCE_NOW_MS)
        adapter.resolve_via_uma(m1["slug"], event_slug=m1["event_slug"],
                                 now_ms=REFERENCE_NOW_MS)
        assert call_count["n"] == 2  # cache not provided — each call fetches

    def test_picks_correct_market_from_multi_market_event(self) -> None:
        # Real Gamma shape: one event with multiple markets. Adapter must
        # pick the one whose slug matches `market_slug`, not just markets[0].
        m_resolved = _load_fixture("el_market_resolved")  # macron-out-in-2025-834
        m_pending = _load_fixture("el_market_pending")  # macron-out-by-june-30-2026-273
        assert m_resolved["event_slug"] == m_pending["event_slug"]

        # Both markets share the same event; event.markets has BOTH in order.
        envelope = _wrap_event(
            [m_pending, m_resolved],  # pending first to prove we don't take [0]
            event_slug=m_resolved["event_slug"],
        )
        http = _make_http_get(200, envelope)
        adapter = UmaAdapter(http_get=http)

        # Ask for the resolved one — we must get RESOLVED, not PENDING.
        result = adapter.resolve_via_uma(
            m_resolved["slug"],
            event_slug=m_resolved["event_slug"],
            now_ms=REFERENCE_NOW_MS,
        )
        assert result.status == UmaStatus.RESOLVED
        assert result.closed_time == m_resolved["closedTime"]

        # Ask for the pending one from the SAME event.
        end_ms = _parse_iso_to_ms(m_pending["endDate"])
        assert end_ms is not None
        result_pending = adapter.resolve_via_uma(
            m_pending["slug"],
            event_slug=m_pending["event_slug"],
            now_ms=end_ms + 10 * 3_600_000,
        )
        assert result_pending.status == UmaStatus.PENDING
        assert result_pending.closed_time is None


# ---------------------------------------------------------------------------
# UmaResolution.to_dict
# ---------------------------------------------------------------------------

class TestToDict:
    """Flat-dict serialization shape for noncrypto_observation_store."""

    def test_keys_and_values(self) -> None:
        resolution = UmaResolution(
            market_slug="slug-x",
            status=UmaStatus.RESOLVED,
            closed_time="2026-01-01T00:00:00Z",
            end_date="2025-12-31T12:00:00Z",
            resolution_source="0xabc",
            outcome_token="token-id-123",
            poll_timestamp_ms=1_800_000_000_000,
            latency_s=43_200.0,
        )
        out = resolution.to_dict()
        assert out == {
            "market_slug": "slug-x",
            "status": "resolved",
            "closed_time": "2026-01-01T00:00:00Z",
            "end_date": "2025-12-31T12:00:00Z",
            "resolution_source": "0xabc",
            "outcome_token": "token-id-123",
            "poll_timestamp_ms": 1_800_000_000_000,
            "latency_s": 43_200.0,
        }
        # raw payload is explicitly NOT serialized (too large, noisy)
        assert "raw" not in out


# ---------------------------------------------------------------------------
# resolve_via_polygon_rpc — stub
# ---------------------------------------------------------------------------

class TestResolveViaPolygonRpc:
    """Day-2 ships the Polygon path as a NotImplementedError stub."""

    def test_raises_not_implemented(self) -> None:
        adapter = UmaAdapter(http_get=_make_http_get(200, []))
        with pytest.raises(NotImplementedError):
            adapter.resolve_via_polygon_rpc("any-slug")
