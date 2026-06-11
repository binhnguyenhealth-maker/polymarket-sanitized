"""UMA (Optimistic Oracle) resolution adapter for Polymarket non-crypto markets.

Wave 2 Day-2 deliverable per `Upload/wave2_pivot_implementation_spec_2026-04-22.md` §7 Day 2.

Responsibilities:
- Poll Polymarket Gamma API `/events?slug=<slug>` for `closedTime`
- Map Gamma response → UmaStatus enum (resolved / pending / disputed / timeout / not_yet_ended)
- Compute resolution latency (`endDate` → `closedTime`) when resolved
- Return a `UmaResolution` dataclass with the observed state

Resolution signal (§5a v3): `closedTime != null` is authoritative. `resolvedBy`
is resolution-mechanism metadata (e.g., "UMA", "admin") populated at market
CREATION — it is NOT a resolution-has-happened signal. Day-1 verification
confirmed this across 60 markets.

This module is read-only: it reads Gamma, it does not write to state, journals,
or any external system. Callers are responsible for persistence.

Secondary path (Polygon direct RPC): deferred — Gamma is the primary source;
Polygon direct only needed if Gamma lag > 4h post-endDate. Implemented as a
stub with NotImplementedError for now.

See `tests/test_uma_adapter.py` for the default-gate unit tests (fixture-driven)
and `tests/integration/test_uma_adapter_live.py` for Tier-2 opt-in network tests.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable

import httpx


GAMMA_BASE_URL_DEFAULT = "https://gamma-api.polymarket.com"
HTTP_TIMEOUT_S_DEFAULT = 20.0
RESOLUTION_TIMEOUT_HOURS_DEFAULT = 48.0


class UmaStatus(str, Enum):
    """Resolution state observed at a single polling instant."""
    RESOLVED = "resolved"         # closedTime populated — resolution complete
    PENDING = "pending"           # endDate passed, closedTime null, within timeout
    DISPUTED = "disputed"         # DVM vote active (rare, not easily observable via Gamma)
    TIMEOUT = "timeout"           # endDate > threshold hours ago, still unresolved
    NOT_YET_ENDED = "not_yet_ended"  # endDate in future
    UNKNOWN = "unknown"           # Gamma returned an unexpected shape


@dataclass(frozen=True)
class UmaResolution:
    """Immutable record of an adapter polling instant."""
    market_slug: str
    status: UmaStatus
    closed_time: str | None            # ISO timestamp from Gamma; null if unresolved
    end_date: str | None               # ISO timestamp from Gamma; null if malformed
    resolution_source: str | None      # from Gamma resolvedBy metadata
    outcome_token: str | None          # winning token_id (if resolved + Gamma returns it)
    poll_timestamp_ms: int             # wall-clock when this determination was made
    latency_s: float | None            # endDate → closedTime, null if unresolved or malformed
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Flat dict for JSONL serialization in noncrypto_observation_store."""
        return {
            "market_slug": self.market_slug,
            "status": self.status.value,
            "closed_time": self.closed_time,
            "end_date": self.end_date,
            "resolution_source": self.resolution_source,
            "outcome_token": self.outcome_token,
            "poll_timestamp_ms": self.poll_timestamp_ms,
            "latency_s": self.latency_s,
        }


def _parse_iso_to_ms(iso: str | None) -> int | None:
    """Gamma returns timestamps in several formats:
      - "2026-04-22T12:34:56Z"
      - "2026-04-22T12:34:56+00:00"
      - "2026-04-22 12:34:56+00"  (observed on some historical markets)
    Return epoch ms or None on any parse failure.
    """
    if not iso or not isinstance(iso, str):
        return None
    try:
        # Accept space or 'T' separator
        s = iso.replace(" ", "T")
        # Python fromisoformat accepts +00 but older strings end with just "Z"
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        # Also handle the "+00" (no trailing minutes) variant
        if s.endswith("+00"):
            s = s[:-3] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except (ValueError, TypeError):
        return None


def classify_resolution(
    gamma_payload: dict[str, Any],
    *,
    now_ms: int | None = None,
    timeout_hours: float = RESOLUTION_TIMEOUT_HOURS_DEFAULT,
) -> UmaStatus:
    """Pure function — given a Gamma market/event payload, return UmaStatus.

    v3 signal (per spec §5a correction): `closedTime` is authoritative.
    `resolvedBy` is metadata, NOT used for status determination.
    """
    if not isinstance(gamma_payload, dict):
        return UmaStatus.UNKNOWN

    closed_time = gamma_payload.get("closedTime") or gamma_payload.get("closed_time")
    end_date = gamma_payload.get("endDate") or gamma_payload.get("end_date")

    now_ms_eff = now_ms if now_ms is not None else int(time.time() * 1000)
    end_ms = _parse_iso_to_ms(end_date)
    closed_ms = _parse_iso_to_ms(closed_time)

    # closedTime populated → resolved
    if closed_ms is not None:
        return UmaStatus.RESOLVED

    # No endDate means we can't classify pending vs not-yet-ended
    if end_ms is None:
        return UmaStatus.UNKNOWN

    # endDate in future → not yet ended
    if end_ms > now_ms_eff:
        return UmaStatus.NOT_YET_ENDED

    # endDate passed, closedTime null → pending until timeout_hours, then timeout
    hours_since_end = (now_ms_eff - end_ms) / 3_600_000.0
    if hours_since_end <= timeout_hours:
        return UmaStatus.PENDING
    return UmaStatus.TIMEOUT


def _outcome_from_payload(payload: dict[str, Any]) -> str | None:
    """Best-effort extraction of winning outcome token_id from Gamma payload.
    Gamma's shape varies; return None when ambiguous (caller does not depend
    on this for Wave 2's observation-only pass)."""
    # Gamma sometimes stores `outcomeResolutions` or `resolvedOutcome`;
    # other times the winner is inferred from `resolvedTokens` array.
    # We return None in ambiguous cases — this is non-blocking for Wave 2.
    winning = payload.get("winningOutcome") or payload.get("resolvedOutcome")
    if isinstance(winning, str):
        return winning
    return None


class UmaAdapter:
    """Thin wrapper around Gamma API polling for resolution detection.

    Usage:
        adapter = UmaAdapter()
        result = adapter.resolve_via_uma("my-market-slug")
        if result.status == UmaStatus.RESOLVED:
            ...

    The adapter is stateless between calls. Rate limiting + batching are the
    caller's responsibility. Day-2 implementation ships single-request polling
    only; batching logic can be added when the observation store's polling
    loop is built.
    """

    def __init__(
        self,
        *,
        gamma_base_url: str = GAMMA_BASE_URL_DEFAULT,
        timeout_s: float = HTTP_TIMEOUT_S_DEFAULT,
        resolution_timeout_hours: float = RESOLUTION_TIMEOUT_HOURS_DEFAULT,
        http_get: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        """Dependency-injected HTTP client allows fixture-driven unit tests.

        When `http_get` is None, uses `httpx.Client` under the hood. Tests pass
        a callable that returns a stub response with `.status_code` + `.json()`.
        """
        self._base_url = gamma_base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._resolution_timeout_hours = resolution_timeout_hours
        self._http_get = http_get

    def _fetch_event(self, event_slug: str) -> list[dict[str, Any]] | None:
        """Low-level Gamma fetch: `/events?slug=<event_slug>`.

        Returns the raw list response (usually one event) or None on error.
        Does not raise. Callers pick a market from the list themselves —
        splitting this out enables event-level caching so N-market events
        don't produce N Gamma calls per resolution cycle.
        """
        url = f"{self._base_url}/events"
        params = {"slug": event_slug}
        try:
            if self._http_get is not None:
                resp = self._http_get(url, params)
            else:
                with httpx.Client(timeout=self._timeout_s) as client:
                    resp = client.get(url, params=params)
            if getattr(resp, "status_code", 500) != 200:
                return None
            data = resp.json() or []
            if not isinstance(data, list):
                return None
            return data
        except Exception:
            return None

    def _pick_market_from_event_data(
        self,
        event_data: list[dict[str, Any]] | None,
        market_slug: str | None,
    ) -> dict[str, Any] | None:
        """Pull the matching market (or event-level fallback) from Gamma data."""
        if not event_data:
            return None
        event = event_data[0]
        if not isinstance(event, dict):
            return None
        markets = event.get("markets") or []
        if not markets:
            # Event-level fallback (events with no `markets` array — rare,
            # but observed on some historical/archived events).
            return {
                "slug": event.get("slug"),
                "endDate": event.get("endDate"),
                "closedTime": event.get("closedTime"),
                "resolvedBy": event.get("resolvedBy"),
            }
        # Pick the matching market by slug when possible; fall back to
        # the first market if no match (single-market event, or caller
        # provided event_slug as market_slug).
        if market_slug is not None:
            for m in markets:
                if isinstance(m, dict) and m.get("slug") == market_slug:
                    return m
        return markets[0] if isinstance(markets[0], dict) else None

    def _fetch_market(
        self, event_slug: str, market_slug: str | None
    ) -> dict[str, Any] | None:
        """Fetch a market by (event_slug, market_slug) — one Gamma call.

        Thin shim over `_fetch_event` + `_pick_market_from_event_data` for
        callers that don't need event-level caching.
        """
        return self._pick_market_from_event_data(
            self._fetch_event(event_slug), market_slug,
        )

    def resolve_via_uma(
        self,
        market_slug: str,
        *,
        event_slug: str | None = None,
        now_ms: int | None = None,
        event_payload_cache: dict[str, list[dict[str, Any]] | None] | None = None,
    ) -> UmaResolution:
        """Poll Gamma for a market and classify its resolution state.

        Gamma's `/events?slug=` filter matches EVENT slugs, not market slugs.
        Callers should provide both: `event_slug` is used to fetch the event,
        and `market_slug` is used to pick the right market from the event's
        `markets` array. When `event_slug` is omitted, `market_slug` is used
        for the event lookup as well (backward-compatible with single-market
        events where the two slugs coincide).

        `event_payload_cache`: optional dict keyed by event_slug. When
        provided, the adapter will populate it on the first fetch of a given
        event and reuse the cached payload for subsequent markets sharing the
        same event. Callers should pass a FRESH dict per polling cycle
        (cache entries go stale across cycles). This is how non-crypto
        observation cycles avoid N-market-per-event thrashing.
        """
        poll_ms = int(time.time() * 1000) if now_ms is None else now_ms
        ev_slug = event_slug if event_slug is not None else market_slug

        # Cache lookup: skip Gamma call when a sibling market already fetched
        # this event in the current cycle.
        if event_payload_cache is not None and ev_slug in event_payload_cache:
            event_data = event_payload_cache[ev_slug]
        else:
            event_data = self._fetch_event(ev_slug)
            if event_payload_cache is not None:
                event_payload_cache[ev_slug] = event_data

        payload = self._pick_market_from_event_data(event_data, market_slug)

        if payload is None:
            return UmaResolution(
                market_slug=market_slug,
                status=UmaStatus.UNKNOWN,
                closed_time=None,
                end_date=None,
                resolution_source=None,
                outcome_token=None,
                poll_timestamp_ms=poll_ms,
                latency_s=None,
                raw={},
            )

        status = classify_resolution(
            payload,
            now_ms=poll_ms,
            timeout_hours=self._resolution_timeout_hours,
        )

        closed_time = payload.get("closedTime") or payload.get("closed_time")
        end_date = payload.get("endDate") or payload.get("end_date")
        resolution_source = payload.get("resolvedBy") or payload.get("resolved_by")

        latency_s: float | None = None
        if status == UmaStatus.RESOLVED:
            end_ms = _parse_iso_to_ms(end_date)
            closed_ms = _parse_iso_to_ms(closed_time)
            if end_ms is not None and closed_ms is not None:
                latency_s = (closed_ms - end_ms) / 1000.0

        return UmaResolution(
            market_slug=market_slug,
            status=status,
            closed_time=closed_time,
            end_date=end_date,
            resolution_source=resolution_source,
            outcome_token=_outcome_from_payload(payload),
            poll_timestamp_ms=poll_ms,
            latency_s=latency_s,
            raw=payload,
        )

    def resolve_via_polygon_rpc(self, market_slug: str) -> UmaResolution:
        """Secondary path via direct Polygon RPC query of UMA OO contract.

        NOT IMPLEMENTED in Day 2 — Gamma polling is the primary path. This
        method exists as a stub for future implementation if Gamma proves
        unreliable. Raises NotImplementedError to keep the interface explicit.

        Rationale (from spec §5a): Polygon direct query is only needed if
        Gamma lag exceeds 4h post-endDate. Day-1 data showed Gamma populates
        closedTime within minutes-to-hours, so this secondary path is
        unnecessary for Wave 2.
        """
        raise NotImplementedError(
            "resolve_via_polygon_rpc is a stub; primary path is Gamma polling "
            "via resolve_via_uma(). Implement only if Gamma latency proves "
            "insufficient during Day-5/7 live observation."
        )
