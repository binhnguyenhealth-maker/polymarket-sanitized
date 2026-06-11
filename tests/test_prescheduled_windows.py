"""Tests for deterministic pre-scheduled window creation in FiveMinRecorder.

These cover the UTC-boundary pre-schedule sweep that creates WindowBuffers
ahead of the ~120-140s API-scan latency, so Binance feeds start at t=0 of
each window and the paper engine's early-limit ladder sees fresh momentum
history the moment CLOB token IDs land.
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from polybot.research.five_min_recorder import (
    ALL_ASSETS,
    FiveMinRecorder,
    MARKET_PROFILES,
    MarketInfo,
    _active_prescheduled_slugs,
    _parse_events_to_market_info,
)


def _fixed_now() -> datetime:
    # 2026-04-16 12:03:30 UTC — mid-window for all 5m/15m/1h alignments
    return datetime(2026, 4, 16, 12, 3, 30, tzinfo=timezone.utc)


def test_active_prescheduled_slugs_produces_expected_count() -> None:
    """One tuple per (asset, duration) in MARKET_PROFILES."""
    tuples = _active_prescheduled_slugs(_fixed_now())
    # MARKET_PROFILES has 6 assets * (5m + 15m) + 6 assets * 1h = 18 entries
    assert len(tuples) == len(MARKET_PROFILES)
    # Every asset is represented
    assets_seen = {asset for _, asset, _, _ in tuples}
    assert assets_seen == set(ALL_ASSETS)
    # Every duration is represented
    durs_seen = {dm for _, _, dm, _ in tuples}
    assert durs_seen == {5, 15, 60}


def test_active_prescheduled_slugs_boundary_math() -> None:
    """At 12:03:30, 5m window is 12:00:00, 15m is 12:00:00, 1h is 12:00:00."""
    tuples = _active_prescheduled_slugs(_fixed_now())
    by_dur = {(asset, dm): ws_ts for _, asset, dm, ws_ts in tuples}
    expected_ts = int(datetime(2026, 4, 16, 12, 0, 0, tzinfo=timezone.utc).timestamp())
    assert by_dur[("btc", 5)] == expected_ts
    assert by_dur[("btc", 15)] == expected_ts
    assert by_dur[("btc", 60)] == expected_ts


def test_active_prescheduled_slugs_slug_format_matches_api_convention() -> None:
    """Slug must be f'{prefix}-{window_start_ts}' to match Gamma API lookups."""
    tuples = _active_prescheduled_slugs(_fixed_now())
    expected_ts = int(datetime(2026, 4, 16, 12, 0, 0, tzinfo=timezone.utc).timestamp())
    by_slug = {slug: (asset, dm, ws_ts) for slug, asset, dm, ws_ts in tuples}
    assert f"btc-updown-5m-{expected_ts}" in by_slug
    assert f"eth-updown-15m-{expected_ts}" in by_slug
    assert f"sol-updown-1h-{expected_ts}" in by_slug


def test_active_prescheduled_slugs_at_exact_boundary() -> None:
    """At exactly :00:00 the just-started window must be returned (epoch // align inclusive)."""
    t_boundary = datetime(2026, 4, 16, 12, 0, 0, tzinfo=timezone.utc)
    tuples = _active_prescheduled_slugs(t_boundary)
    ws_ts = int(t_boundary.timestamp())
    # Every tuple's window_start must be <= now
    for _, _, _, start in tuples:
        assert start <= ws_ts
        # And must still be active (window_end > now)
    by_dur = {(asset, dm): start for _, asset, dm, start in tuples}
    assert by_dur[("btc", 5)] == ws_ts  # window starting now


def test_prescheduled_sweep_creates_placeholders(tmp_path) -> None:
    """Calling _prescheduled_sweep creates a WindowBuffer per active window."""
    rec = FiveMinRecorder(
        observations_path=str(tmp_path / "obs.jsonl"),
        ticks_path=str(tmp_path / "ticks"),
    )
    # Stub _start_asset_feeds so we don't actually open WS connections
    rec._start_asset_feeds = MagicMock()
    http_client = MagicMock()
    created = rec._prescheduled_sweep(_fixed_now(), http_client)
    assert created == len(MARKET_PROFILES)
    # Every slug appears in _active_buffers with an empty token-ID placeholder
    for slug in list(rec._active_buffers.keys()):
        market = rec._active_markets[slug]
        assert market.yes_token_id == ""
        assert market.no_token_id == ""
        assert market.slug == slug
    # Binance feeds kicked off for every active asset
    called_assets = {call.args[0] for call in rec._start_asset_feeds.call_args_list}
    assert called_assets == set(ALL_ASSETS)


def test_prescheduled_sweep_is_idempotent(tmp_path) -> None:
    """Calling _prescheduled_sweep twice at the same now creates buffers only once."""
    rec = FiveMinRecorder(
        observations_path=str(tmp_path / "obs.jsonl"),
        ticks_path=str(tmp_path / "ticks"),
    )
    rec._start_asset_feeds = MagicMock()
    http_client = MagicMock()
    n1 = rec._prescheduled_sweep(_fixed_now(), http_client)
    n2 = rec._prescheduled_sweep(_fixed_now(), http_client)
    assert n1 == len(MARKET_PROFILES)
    assert n2 == 0
    assert len(rec._active_buffers) == n1


def test_prescheduled_sweep_respects_completed_slugs(tmp_path) -> None:
    """A slug already in _completed_slugs is not re-created."""
    rec = FiveMinRecorder(
        observations_path=str(tmp_path / "obs.jsonl"),
        ticks_path=str(tmp_path / "ticks"),
    )
    rec._start_asset_feeds = MagicMock()
    http_client = MagicMock()
    # Pretend the current btc 5m window was already recorded earlier
    tuples = _active_prescheduled_slugs(_fixed_now())
    btc_5m_slug = next(slug for slug, asset, dm, _ in tuples if asset == "btc" and dm == 5)
    rec._completed_slugs.add(btc_5m_slug)
    created = rec._prescheduled_sweep(_fixed_now(), http_client)
    assert btc_5m_slug not in rec._active_buffers
    # Every OTHER slug was still created
    assert created == len(MARKET_PROFILES) - 1


def test_parse_events_returns_market_info_for_open_slug() -> None:
    """Parse helper extracts MarketInfo from a typical Gamma /events payload."""
    ts = int(datetime(2026, 4, 17, 12, 0, 0, tzinfo=timezone.utc).timestamp())
    slug = f"btc-updown-5m-{ts}"
    events = [
        {
            "closed": False,
            "markets": [
                {
                    "id": "mkt-abc",
                    "conditionId": "cond-def",
                    "endDate": "2026-04-17T12:05:00+00:00",
                    "clobTokenIds": ["yes-tok-1", "no-tok-2"],
                    "resolutionSource": "binance",
                }
            ],
        }
    ]
    now = datetime(2026, 4, 17, 12, 0, 30, tzinfo=timezone.utc)
    mk = _parse_events_to_market_info(
        events, asset="btc", slug=slug, duration_minutes=5, window_start_ts=ts, now=now,
    )
    assert mk is not None
    assert mk.slug == slug
    assert mk.yes_token_id == "yes-tok-1"
    assert mk.no_token_id == "no-tok-2"
    assert mk.asset == "btc"
    assert mk.duration_minutes == 5
    assert mk.market_id == "mkt-abc"


def test_parse_events_returns_none_when_closed() -> None:
    """Parse helper skips closed events."""
    ts = int(datetime(2026, 4, 17, 12, 0, 0, tzinfo=timezone.utc).timestamp())
    events = [{"closed": True, "markets": []}]
    now = datetime(2026, 4, 17, 12, 0, 30, tzinfo=timezone.utc)
    mk = _parse_events_to_market_info(
        events, asset="btc", slug=f"btc-updown-5m-{ts}",
        duration_minutes=5, window_start_ts=ts, now=now,
    )
    assert mk is None


def test_parse_events_returns_none_when_no_tokens() -> None:
    """Parse helper rejects markets lacking clobTokenIds."""
    ts = int(datetime(2026, 4, 17, 12, 0, 0, tzinfo=timezone.utc).timestamp())
    events = [
        {
            "closed": False,
            "markets": [
                {"id": "m", "conditionId": "c", "endDate": "2026-04-17T12:05:00+00:00",
                 "clobTokenIds": []}
            ],
        }
    ]
    now = datetime(2026, 4, 17, 12, 0, 30, tzinfo=timezone.utc)
    mk = _parse_events_to_market_info(
        events, asset="btc", slug=f"btc-updown-5m-{ts}",
        duration_minutes=5, window_start_ts=ts, now=now,
    )
    assert mk is None


def test_placeholder_buffer_survives_enrichment_swap(tmp_path) -> None:
    """Simulate enrichment: Binance ticks accumulated during pending phase must persist."""
    rec = FiveMinRecorder(
        observations_path=str(tmp_path / "obs.jsonl"),
        ticks_path=str(tmp_path / "ticks"),
    )
    rec._start_asset_feeds = MagicMock()
    http_client = MagicMock()
    rec._prescheduled_sweep(_fixed_now(), http_client)

    tuples = _active_prescheduled_slugs(_fixed_now())
    btc_5m_slug = next(slug for slug, asset, dm, _ in tuples if asset == "btc" and dm == 5)
    buf = rec._active_buffers[btc_5m_slug]
    # Pretend Binance feed accumulated some trades during the pending phase
    buf.add_binance_trade(ts_ms=1_775_000_000_000, price=73_000.0, qty=0.1)
    buf.add_binance_trade(ts_ms=1_775_000_005_000, price=73_050.0, qty=0.2)
    assert len(buf.binance_trades) == 2

    # Enrichment happens in _run_cycle; simulate it by swapping in real MarketInfo
    placeholder = rec._active_markets[btc_5m_slug]
    enriched = MarketInfo(
        market_id="m1",
        condition_id="c1",
        slug=placeholder.slug,
        yes_token_id="yes_tok_abc",
        no_token_id="no_tok_abc",
        window_start=placeholder.window_start,
        window_end=placeholder.window_end,
        asset=placeholder.asset,
        duration_minutes=placeholder.duration_minutes,
    )
    buf.market = enriched
    rec._active_markets[btc_5m_slug] = enriched

    # Trades survive the swap; identity of buffer is preserved
    assert rec._active_buffers[btc_5m_slug] is buf
    assert len(buf.binance_trades) == 2
    assert rec._active_markets[btc_5m_slug].yes_token_id == "yes_tok_abc"
