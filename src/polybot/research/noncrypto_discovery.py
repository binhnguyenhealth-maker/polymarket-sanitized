"""Wave 2 Day-3 deliverable — non-crypto market discovery via Gamma API.

Per `Upload/wave2_pivot_implementation_spec_2026-04-22.md` §3b + §6d + §7 Day 3.

This module is the non-crypto parallel to `five_min_recorder.discover_all_markets()`
(crypto Up/Down discovery). It queries Gamma `/events` with filters tuned for
active Election / News / Geopolitics markets (per Day-1 verification):

  - `closed=false`          — exclude already-resolved markets
  - `order=endDate`          — sort by nearest upcoming end date
  - `ascending=true`         — soonest-to-resolve first

For each returned event, flatten its `markets` array, run each through
`classify_market()`, and keep those matching the active family set.

Fee capture path (§6d):
  1. If Gamma populates `feeRate`: use it (`fee_source="gamma"`)
  2. Else: fall back to family→lane mapping (`fee_source="family_lane_fallback"`)
  3. Else: `fee_source="unknown"` (Day-7 kill test §4b.3 counts this as failure)

Day-1 verification observed 0/60 EL markets with explicit Gamma `feeRate` —
expect ~100% fallback for Wave 2's initial run. This is NOT a bug; the
family→lane mapping lands on `event` → 0.04 via `EVENT_FEE_RATE`, which is
the correct default. The `fee_source` label preserves the provenance.

This module is READ-ONLY: it does not touch state, journals, or any crypto
code paths. The crypto recorder (`five_min_recorder.py`) is unchanged —
per spec §8f (no-regression guarantee).

See `tests/test_noncrypto_recorder.py` for the default-gate unit tests
(fixture-driven) and `tests/integration/test_noncrypto_recorder_live.py`
for Tier-2 opt-in network tests.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from polybot.costs import get_market_fee_params
from polybot.research.market_family import classify_market
from polybot.research.noncrypto_observation_store import NoncryptoMarketMeta


logger = logging.getLogger(__name__)


GAMMA_BASE_URL_DEFAULT = "https://gamma-api.polymarket.com"
HTTP_TIMEOUT_S_DEFAULT = 20.0
GAMMA_PAGE_SIZE_DEFAULT = 200
GAMMA_PAGE_SLEEP_S = 0.3
GAMMA_MAX_PAGES_DEFAULT = 20


@dataclass(frozen=True)
class NoncryptoProfile:
    """Gamma discovery configuration for one non-crypto family.

    Unlike `MARKET_PROFILES` (crypto) which is keyed by `(asset, slug_prefix,
    duration)`, non-crypto markets have arbitrary slugs and no recurring
    window structure. Discovery is filter-based instead.
    """
    family: str                           # "EL", "NE", ...
    gamma_filter_params: dict[str, str]   # `closed=false`, `order=endDate`, etc.
    max_pages: int = GAMMA_MAX_PAGES_DEFAULT


# Wave 2 active profiles. Day 1-7 runs EL only; NE is reserved for the
# fallback trigger per §2c / §9 — NOT discovered by default.
NONCRYPTO_PROFILES: list[NoncryptoProfile] = [
    NoncryptoProfile(
        family="EL",
        gamma_filter_params={
            "closed": "false",
            "order": "endDate",
            "ascending": "true",
        },
    ),
]

# Available profiles for opt-in fallback (NE). Consumers invoke these by
# passing `profiles=NONCRYPTO_PROFILES_FALLBACK` explicitly.
NONCRYPTO_PROFILES_FALLBACK: list[NoncryptoProfile] = [
    NoncryptoProfile(
        family="NE",
        gamma_filter_params={
            "closed": "false",
            "order": "endDate",
            "ascending": "true",
        },
    ),
]


def _build_fee_raw(gamma_market: dict[str, Any], family: str) -> dict[str, Any]:
    """Construct the `raw` dict that `get_market_fee_params()` expects.

    Per spec §6d.i: populate `feeRate`/`feeExponent` from Gamma when
    available, otherwise derive a lane from the market family. Pure
    field-copier — does not compute provenance; `fee_source` is emitted
    by `get_market_fee_params()` itself (patched 2026-04-22 per
    `coordination/wave2_fee_semantics_patch_spec_2026-04-22.md`).
    """
    raw: dict[str, Any] = {}

    # Primary: Gamma explicit fields (observed on SOME markets per Day-1)
    if gamma_market.get("feeRate") is not None:
        raw["feeRate"] = gamma_market["feeRate"]
    if gamma_market.get("feeExponent") is not None:
        raw["feeExponent"] = gamma_market["feeExponent"]

    # Secondary: family → lane mapping (used when Gamma omits feeRate;
    # Day-1 showed this is the common path for EL).
    family_to_lane = {
        "EL": "event",   # politics/elections → EVENT_FEE_RATE (0.04)
        "NE": "event",   # news/geopolitics → EVENT_FEE_RATE (0.04)
        # SP, WE, CU deferred — not in Wave 2 scope
    }
    raw["lane"] = family_to_lane.get(family, "event")

    return raw


def _extract_tokens(gamma_market: dict[str, Any]) -> tuple[str | None, str | None]:
    """Best-effort extraction of YES / NO token IDs from a Gamma market payload.

    Gamma's shape varies. Observed patterns:
      - `clobTokenIds`: str (JSON-encoded list) — most common on /events
      - `outcomes`: JSON-encoded `["Yes","No"]` paired with `clobTokenIds`
      - `tokens`: list of dicts with `token_id` keys
    Returns (yes_token, no_token) or (None, None) when ambiguous.

    Non-critical: for Wave 2 observation-only, missing tokens do NOT block
    a row being recorded — they surface later if we ever need to replay
    orderbooks. The Day-7 kill test does NOT gate on token presence.
    """
    # clobTokenIds is the canonical pair per /events responses
    clob = gamma_market.get("clobTokenIds")
    if isinstance(clob, str) and clob.startswith("["):
        try:
            import json as _json
            pair = _json.loads(clob)
            if isinstance(pair, list) and len(pair) == 2:
                return str(pair[0]), str(pair[1])
        except Exception:  # noqa: BLE001
            pass
    elif isinstance(clob, list) and len(clob) == 2:
        return str(clob[0]), str(clob[1])

    # Fallback: tokens array with explicit outcome labels
    tokens = gamma_market.get("tokens")
    if isinstance(tokens, list) and len(tokens) == 2:
        yes_id, no_id = None, None
        for t in tokens:
            if not isinstance(t, dict):
                continue
            outcome = str(t.get("outcome") or "").strip().lower()
            tid = str(t.get("token_id") or "").strip()
            if not tid:
                continue
            if outcome in ("yes", "up", "true"):
                yes_id = tid
            elif outcome in ("no", "down", "false"):
                no_id = tid
        if yes_id or no_id:
            return yes_id, no_id

    return None, None


def _coerce_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _flatten_event(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge event-level metadata (tags, category, event slug) onto each
    market in `event.markets`. Mirrors `day1_verify_el_v2.py::flatten_markets`.
    """
    ev_slug = event.get("slug")
    ev_tags_raw = event.get("tags") or []
    ev_tags: list[str] = []
    for t in ev_tags_raw:
        if isinstance(t, dict):
            s = t.get("slug")
            if s:
                ev_tags.append(str(s).lower())
        elif t is not None:
            ev_tags.append(str(t).lower())
    ev_category = event.get("category")

    out: list[dict[str, Any]] = []
    for m in event.get("markets") or []:
        if not isinstance(m, dict):
            continue
        merged = dict(m)
        if not merged.get("slug"):
            merged["slug"] = ev_slug
        if not merged.get("tags"):
            merged["tags"] = list(ev_tags)
        if not merged.get("category"):
            merged["category"] = ev_category
        merged["_event_slug"] = ev_slug
        out.append(merged)
    return out


def build_market_meta(
    gamma_market: dict[str, Any],
    family: str,
    *,
    discovered_at_ms: int,
) -> NoncryptoMarketMeta:
    """Produce a `NoncryptoMarketMeta` from a flattened Gamma market row.

    This is the single integration point between Gamma's response shape and
    the observation store's canonical dataclass. Kept as a pure function so
    unit tests can exercise all fee-capture branches without network.
    """
    raw = _build_fee_raw(gamma_market, family)
    fee_rate, fee_exponent, fee_source = get_market_fee_params(raw)

    gamma_fee_rate = _coerce_float(gamma_market.get("feeRate"))
    gamma_fee_exp: int | None
    raw_exp = gamma_market.get("feeExponent")
    if raw_exp is None:
        gamma_fee_exp = None
    else:
        try:
            gamma_fee_exp = int(raw_exp)
        except (TypeError, ValueError):
            gamma_fee_exp = None

    yes_id, no_id = _extract_tokens(gamma_market)

    # Tags may arrive as list[str] (already flattened) or list[dict]
    tags_raw = gamma_market.get("tags") or []
    tags: list[str] = []
    for t in tags_raw:
        if isinstance(t, dict):
            s = t.get("slug")
            if s:
                tags.append(str(s).lower())
        elif t is not None:
            tags.append(str(t).lower())

    return NoncryptoMarketMeta(
        market_slug=str(gamma_market.get("slug") or ""),
        event_slug=(
            str(gamma_market.get("_event_slug"))
            if gamma_market.get("_event_slug")
            else None
        ),
        family=family,
        question=str(gamma_market.get("question") or ""),
        end_date=(
            str(gamma_market.get("endDate"))
            if gamma_market.get("endDate")
            else None
        ),
        tags=tuple(tags),
        condition_id=(
            str(gamma_market.get("conditionId"))
            if gamma_market.get("conditionId")
            else None
        ),
        yes_token_id=yes_id,
        no_token_id=no_id,
        volume_24h=_coerce_float(gamma_market.get("volume24hr") or gamma_market.get("volume_24h")),
        liquidity=_coerce_float(gamma_market.get("liquidity")),
        fee_rate=fee_rate,
        fee_exponent=fee_exponent,
        fee_source=fee_source,
        gamma_fee_rate=gamma_fee_rate,
        gamma_fee_exponent=gamma_fee_exp,
        discovered_at_ms=discovered_at_ms,
    )


def discover_noncrypto_markets(
    *,
    profiles: list[NoncryptoProfile] | None = None,
    http_get: Callable[[str, dict[str, Any]], Any] | None = None,
    gamma_base_url: str = GAMMA_BASE_URL_DEFAULT,
    timeout_s: float = HTTP_TIMEOUT_S_DEFAULT,
    page_size: int = GAMMA_PAGE_SIZE_DEFAULT,
    now_ms: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[NoncryptoMarketMeta]:
    """Crawl Gamma `/events` per-profile and return classified meta rows.

    Mirrors `discover_all_markets()` in `five_min_recorder.py` (crypto path)
    but operates on non-crypto families. Returns a flat list of
    `NoncryptoMarketMeta` — one per market that (a) matched the family,
    (b) has a non-empty slug, (c) survived `classify_market()`.

    `http_get` is an optional `(url, params) -> Response` callable for
    unit-test injection. When None, uses a per-call `httpx.Client`.
    `now_ms` stamps `discovered_at_ms` (None → wall clock at call time).
    `sleep` is injected so tests can skip pagination delays.
    """
    active_profiles = profiles if profiles is not None else NONCRYPTO_PROFILES
    discovered_at = int(time.time() * 1000) if now_ms is None else now_ms
    base = gamma_base_url.rstrip("/")
    out: list[NoncryptoMarketMeta] = []

    client: httpx.Client | None = None
    try:
        for profile in active_profiles:
            fam = profile.family
            per_family_seen: set[str] = set()
            for page in range(profile.max_pages):
                params: dict[str, Any] = {
                    "limit": page_size,
                    "offset": page * page_size,
                    **profile.gamma_filter_params,
                }
                try:
                    if http_get is not None:
                        resp = http_get(f"{base}/events", params)
                    else:
                        if client is None:
                            client = httpx.Client(timeout=timeout_s)
                        resp = client.get(f"{base}/events", params=params)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Gamma fetch failed for profile=%s page=%d: %s",
                        fam, page, exc,
                    )
                    break

                status = getattr(resp, "status_code", 500)
                if status != 200:
                    logger.warning(
                        "Gamma returned HTTP %s for profile=%s page=%d; halting",
                        status, fam, page,
                    )
                    break

                try:
                    batch = resp.json() or []
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Gamma JSON decode failed page=%d: %s", page, exc)
                    break
                if not isinstance(batch, list) or not batch:
                    break

                for event in batch:
                    if not isinstance(event, dict):
                        continue
                    for mkt in _flatten_event(event):
                        slug = mkt.get("slug")
                        if not slug or slug in per_family_seen:
                            continue
                        try:
                            got_family = classify_market(mkt)
                        except ValueError:
                            # crypto UpDown — silently skipped (classify raises)
                            continue
                        if got_family != fam:
                            continue
                        per_family_seen.add(slug)
                        out.append(build_market_meta(
                            mkt, fam, discovered_at_ms=discovered_at,
                        ))

                if len(batch) < page_size:
                    break
                sleep(GAMMA_PAGE_SLEEP_S)
    finally:
        if client is not None:
            client.close()

    return out
