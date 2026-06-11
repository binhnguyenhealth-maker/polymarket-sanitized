"""Unit tests for `polybot.research.noncrypto_discovery` — Tier 1 default gate.

Per Wave 2 spec §8b: exercises `discover_noncrypto_markets()` with mocked
Gamma responses built from the fixture JSONs in `tests/fixtures/gamma_responses/`.

No network. No disk writes outside tmp_path.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from polybot.research.noncrypto_discovery import (
    GAMMA_BASE_URL_DEFAULT,
    GAMMA_PAGE_SIZE_DEFAULT,
    NONCRYPTO_PROFILES,
    NONCRYPTO_PROFILES_FALLBACK,
    NoncryptoProfile,
    _extract_tokens,
    _flatten_event,
    build_market_meta,
    discover_noncrypto_markets,
)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "gamma_responses"


def _load_market_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text())


class _FakeResp:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


def _event_envelope(
    markets: list[dict[str, Any]],
    *,
    event_slug: str | None = None,
    ev_tags: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Wrap flattened-style market dicts back into the Gamma /events shape."""
    slug = event_slug or (markets[0].get("event_slug") if markets else None)
    return [
        {
            "slug": slug,
            "tags": [{"slug": t} for t in (ev_tags or ["politics"])],
            "category": "politics",
            "markets": [
                {k: v for k, v in m.items() if not k.startswith("_")}
                for m in markets
            ],
        }
    ]


def _make_paginated_http_get(pages: list[list[dict[str, Any]]]):
    """Return an http_get callable that responds with pages[0] on offset=0,
    pages[1] on offset=limit, etc. Returns [] (end-of-results) afterwards.

    Matches `discover_noncrypto_markets()`'s pagination contract:
    stops when a page is shorter than `page_size`.
    """
    calls = {"count": 0}

    def _fn(url: str, params: dict[str, Any]) -> _FakeResp:
        limit = int(params.get("limit") or GAMMA_PAGE_SIZE_DEFAULT)
        offset = int(params.get("offset") or 0)
        page_idx = offset // limit
        calls["count"] += 1
        if page_idx < len(pages):
            return _FakeResp(200, pages[page_idx])
        return _FakeResp(200, [])

    _fn.calls = calls  # type: ignore[attr-defined]
    return _fn


# ---------------------------------------------------------------------------
# NONCRYPTO_PROFILES — config correctness
# ---------------------------------------------------------------------------

class TestProfiles:

    def test_default_profiles_contain_el_only(self) -> None:
        # Wave 2 Day 1-7 ships EL; NE is fallback, not default.
        families = [p.family for p in NONCRYPTO_PROFILES]
        assert "EL" in families
        assert "NE" not in families

    def test_fallback_profiles_contain_ne(self) -> None:
        families = [p.family for p in NONCRYPTO_PROFILES_FALLBACK]
        assert "NE" in families

    def test_profile_filter_params_follow_day1_findings(self) -> None:
        # Day-1 verification found Gamma defaults to historical 2021-2022
        # without filters; closed=false + order=endDate is mandatory.
        for profile in NONCRYPTO_PROFILES + NONCRYPTO_PROFILES_FALLBACK:
            assert profile.gamma_filter_params.get("closed") == "false"
            assert profile.gamma_filter_params.get("order") == "endDate"


# ---------------------------------------------------------------------------
# _flatten_event — event → markets merge
# ---------------------------------------------------------------------------

class TestFlattenEvent:

    def test_merges_event_metadata_onto_markets(self) -> None:
        event = {
            "slug": "parent-event",
            "tags": [{"slug": "politics"}, {"slug": "france"}],
            "category": "Politics",
            "markets": [
                {"slug": "m1", "question": "q1"},
                {"slug": "m2", "question": "q2"},
            ],
        }
        out = _flatten_event(event)
        assert len(out) == 2
        assert out[0]["slug"] == "m1"
        assert out[0]["_event_slug"] == "parent-event"
        assert out[0]["tags"] == ["politics", "france"]
        assert out[0]["category"] == "Politics"

    def test_handles_missing_tags_gracefully(self) -> None:
        event = {"slug": "e", "markets": [{"slug": "m1"}]}
        out = _flatten_event(event)
        assert out[0]["tags"] == []

    def test_market_with_own_tags_preserved(self) -> None:
        event = {
            "slug": "e", "tags": [{"slug": "politics"}],
            "markets": [{"slug": "m1", "tags": ["custom"]}],
        }
        out = _flatten_event(event)
        # market's own tags take precedence (not overwritten)
        assert out[0]["tags"] == ["custom"]


# ---------------------------------------------------------------------------
# _extract_tokens — yes/no token ID extraction
# ---------------------------------------------------------------------------

class TestExtractTokens:

    def test_clob_token_ids_json_string(self) -> None:
        yes, no = _extract_tokens({"clobTokenIds": '["yes-123","no-456"]'})
        assert yes == "yes-123"
        assert no == "no-456"

    def test_clob_token_ids_list(self) -> None:
        yes, no = _extract_tokens({"clobTokenIds": ["yes-123", "no-456"]})
        assert yes == "yes-123"
        assert no == "no-456"

    def test_tokens_array_with_outcome_labels(self) -> None:
        yes, no = _extract_tokens({
            "tokens": [
                {"token_id": "yes-1", "outcome": "Yes"},
                {"token_id": "no-1", "outcome": "No"},
            ],
        })
        assert yes == "yes-1"
        assert no == "no-1"

    def test_missing_returns_none_pair(self) -> None:
        assert _extract_tokens({}) == (None, None)

    def test_malformed_clob_string_does_not_crash(self) -> None:
        assert _extract_tokens({"clobTokenIds": "not-a-json-list"}) == (None, None)


# ---------------------------------------------------------------------------
# discover_noncrypto_markets — end-to-end with injected http_get
# ---------------------------------------------------------------------------

class TestDiscoverNoncryptoMarkets:

    def test_returns_classified_el_markets_from_one_page(self) -> None:
        # Compose a single-page Gamma response from our fixtures.
        resolved = _load_market_fixture("el_market_resolved")
        pending = _load_market_fixture("el_market_pending")
        page = _event_envelope([resolved, pending])
        http = _make_paginated_http_get([page])

        markets = discover_noncrypto_markets(
            http_get=http, now_ms=1_800_000_000_000, sleep=lambda _s: None,
        )

        slugs = {m.market_slug for m in markets}
        assert "macron-out-in-2025-834" in slugs
        assert "macron-out-by-june-30-2026-273" in slugs
        for m in markets:
            assert m.family == "EL"
            assert m.event_slug == "macron-out-in-2025"
            assert m.discovered_at_ms == 1_800_000_000_000

    def test_paginates_until_short_page(self) -> None:
        resolved = _load_market_fixture("el_market_resolved")
        pending = _load_market_fixture("el_market_pending")
        # Page 1 full, page 2 short → pagination halts after page 2
        page_size = 1  # force multi-page with a tiny limit
        http = _make_paginated_http_get([
            _event_envelope([resolved]),
            _event_envelope([pending]),
        ])

        markets = discover_noncrypto_markets(
            http_get=http, page_size=page_size, now_ms=1_000,
            sleep=lambda _s: None,
        )

        assert {m.market_slug for m in markets} == {
            "macron-out-in-2025-834", "macron-out-by-june-30-2026-273",
        }
        # 2 real pages + 1 empty page = 3 calls total (profile may stop
        # earlier once len(batch) < page_size is detected).
        assert http.calls["count"] >= 2

    def test_skips_duplicate_slugs_within_family(self) -> None:
        resolved = _load_market_fixture("el_market_resolved")
        # Two events returning the same market slug (simulate Gamma echo)
        http = _make_paginated_http_get([[
            {"slug": "e1", "tags": [{"slug": "politics"}], "markets": [resolved]},
            {"slug": "e2", "tags": [{"slug": "politics"}], "markets": [resolved]},
        ]])

        markets = discover_noncrypto_markets(
            http_get=http, now_ms=1_000, sleep=lambda _s: None,
        )
        assert len(markets) == 1

    def test_skips_markets_failing_classifier(self) -> None:
        # A crypto-looking slug (btc-updown-5m-*) would raise ValueError
        # from classify_market; discovery must skip silently.
        el = _load_market_fixture("el_market_resolved")
        crypto = {
            "slug": "btc-updown-5m-1745000000",
            "question": "BTC Up?",
            "endDate": "2026-04-22T00:00:00Z",
        }
        page = [
            {"slug": "e", "tags": [{"slug": "politics"}], "markets": [el]},
            {"slug": "e2", "tags": [{"slug": "crypto"}], "markets": [crypto]},
        ]
        http = _make_paginated_http_get([page])

        markets = discover_noncrypto_markets(
            http_get=http, now_ms=1_000, sleep=lambda _s: None,
        )
        assert {m.market_slug for m in markets} == {"macron-out-in-2025-834"}

    def test_http_error_halts_without_crash(self) -> None:
        def _fail(_u, _p):
            return _FakeResp(500, {})
        markets = discover_noncrypto_markets(
            http_get=_fail, now_ms=1_000, sleep=lambda _s: None,
        )
        assert markets == []

    def test_http_exception_halts_without_crash(self) -> None:
        def _raise(_u, _p):
            raise RuntimeError("simulated network fail")
        markets = discover_noncrypto_markets(
            http_get=_raise, now_ms=1_000, sleep=lambda _s: None,
        )
        assert markets == []

    def test_respects_profile_family_filter(self) -> None:
        # If we query under NE profile, EL markets must NOT be returned.
        el = _load_market_fixture("el_market_resolved")
        page = _event_envelope([el])
        http = _make_paginated_http_get([page])

        markets = discover_noncrypto_markets(
            profiles=NONCRYPTO_PROFILES_FALLBACK,  # NE profile
            http_get=http, now_ms=1_000, sleep=lambda _s: None,
        )
        # Macron market is classified as EL via tags — shouldn't match NE
        assert markets == []

    def test_passes_profile_filter_params_through(self) -> None:
        captured: dict[str, Any] = {}

        def _capture(url: str, params: dict[str, Any]):
            captured.setdefault("params_first_call", dict(params))
            return _FakeResp(200, [])

        discover_noncrypto_markets(
            http_get=_capture, now_ms=1_000, sleep=lambda _s: None,
        )
        # Day-1 findings baked into NONCRYPTO_PROFILES must reach Gamma
        assert captured["params_first_call"]["closed"] == "false"
        assert captured["params_first_call"]["order"] == "endDate"
        assert captured["params_first_call"]["ascending"] == "true"

    def test_respects_max_pages_bound(self) -> None:
        # A profile with max_pages=2 must call http at most 2 times even
        # if Gamma keeps returning full pages.
        # Use page_size=1 so a 1-market response IS a "full page" (equals
        # limit) and pagination doesn't short-circuit on `len(batch) < limit`.
        el = _load_market_fixture("el_market_resolved")
        full_page = _event_envelope([el])

        wrapper = type("W", (), {})()
        wrapper.calls = 0

        def _count(url: str, params: dict[str, Any]):
            wrapper.calls += 1
            return _FakeResp(200, full_page)

        profile = NoncryptoProfile(
            family="EL",
            gamma_filter_params={
                "closed": "false", "order": "endDate", "ascending": "true",
            },
            max_pages=2,
        )
        discover_noncrypto_markets(
            profiles=[profile],
            http_get=_count,
            page_size=1,  # so each 1-market page is "full"
            now_ms=1_000,
            sleep=lambda _s: None,
        )
        assert wrapper.calls == 2
