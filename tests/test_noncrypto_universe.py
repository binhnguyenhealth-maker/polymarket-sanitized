"""Task M — unit tests for the non-crypto market universe builder.

Pure-Python tests. No network, no filesystem beyond pandas in-memory.
"""
from __future__ import annotations

import pandas as pd
import pytest

from polybot.research.noncrypto_universe import (
    MarketMeta,
    build_noncrypto_universe,
    cap_top_n_per_family,
    chunk,
    map_event_to_row,
    rebuild_token_map,
    split_tokens_by_family,
)


@pytest.fixture
def sample_markets() -> pd.DataFrame:
    return pd.DataFrame([
        # Sports / NHL — classifier hits via tag "sports"
        {
            "market_slug": "will-the-edmonton-oilers-win-the-2026-nhl-stanley-cup",
            "condition_id": "0xNHL1",
            "question": "Will Edmonton win?",
            "answer1": "Yes", "answer2": "No",
            "token1": "T_NHL_EDM_YES", "token2": "T_NHL_EDM_NO",
            "ticker": "2026-nhl-stanley-cup-champion",
        },
        # Elections — classifier hits via tag "elections"
        {
            "market_slug": "will-trump-win-the-2028-election",
            "condition_id": "0xEL1",
            "question": "Will Trump win?",
            "answer1": "Yes", "answer2": "No",
            "token1": "T_EL_TRUMP_YES", "token2": "T_EL_TRUMP_NO",
            "ticker": "2028-us-presidential-election",
        },
        # Crypto UpDown — must be excluded by _is_crypto
        {
            "market_slug": "btc-updown-5m-1775690100",
            "condition_id": "0xBTC1",
            "question": "Will BTC be up?",
            "answer1": "Up", "answer2": "Down",
            "token1": "T_BTC_UP", "token2": "T_BTC_DOWN",
            "ticker": "btc-updown-5m",
        },
        # A market whose ticker has the "crypto" tag — also excluded
        {
            "market_slug": "microstrategy-sell-any-bitcoin-in-2025",
            "condition_id": "0xMSTR1",
            "question": "Will MSTR sell BTC?",
            "answer1": "Yes", "answer2": "No",
            "token1": "T_MSTR_YES", "token2": "T_MSTR_NO",
            "ticker": "microstrategy-bitcoin-2025",
        },
        # No ticker known by Gamma — no tags → slug-regex fallback
        # "ceasefire" → NE
        {
            "market_slug": "russia-ukraine-ceasefire-before-gta-vi-554",
            "condition_id": "0xNE1",
            "question": "Ceasefire?",
            "answer1": "Yes", "answer2": "No",
            "token1": "T_NE_CEASE_YES", "token2": "T_NE_CEASE_NO",
            "ticker": "",
        },
        # Truly uncategorizable → unclassified
        {
            "market_slug": "random-thing-slug",
            "condition_id": "0xUN1",
            "question": "???",
            "answer1": "Yes", "answer2": "No",
            "token1": "T_UN_YES", "token2": "T_UN_NO",
            "ticker": "some-unknown-event",
        },
    ])


@pytest.fixture
def sample_event_tags() -> dict[str, list[str]]:
    return {
        "2026-nhl-stanley-cup-champion": ["sports", "hockey", "nhl"],
        "2028-us-presidential-election": ["politics", "elections"],
        "btc-updown-5m": ["crypto"],
        "microstrategy-bitcoin-2025": ["finance", "economy", "crypto"],
        "some-unknown-event": ["random-topic"],
        # russia-ukraine ticker is "" — absent from event_tags; regex fallback applies
    }


def test_build_universe_classifies_sports(sample_markets, sample_event_tags):
    by_slug, _ = build_noncrypto_universe(sample_markets, sample_event_tags)
    assert "will-the-edmonton-oilers-win-the-2026-nhl-stanley-cup" in by_slug
    meta = by_slug["will-the-edmonton-oilers-win-the-2026-nhl-stanley-cup"]
    assert meta.family == "SP"
    assert meta.token1 == "T_NHL_EDM_YES"
    assert meta.ticker == "2026-nhl-stanley-cup-champion"


def test_build_universe_classifies_elections(sample_markets, sample_event_tags):
    by_slug, _ = build_noncrypto_universe(sample_markets, sample_event_tags)
    meta = by_slug["will-trump-win-the-2028-election"]
    assert meta.family == "EL"


def test_build_universe_excludes_crypto_updown_slug(sample_markets, sample_event_tags):
    by_slug, _ = build_noncrypto_universe(sample_markets, sample_event_tags)
    assert "btc-updown-5m-1775690100" not in by_slug


def test_build_universe_excludes_crypto_tagged(sample_markets, sample_event_tags):
    """Event tagged 'crypto' is excluded even if the slug doesn't match UpDown."""
    by_slug, _ = build_noncrypto_universe(sample_markets, sample_event_tags)
    assert "microstrategy-sell-any-bitcoin-in-2025" not in by_slug


def test_build_universe_slug_regex_fallback(sample_markets, sample_event_tags):
    """Market with no Gamma tags (empty ticker) still classifies via slug regex."""
    by_slug, _ = build_noncrypto_universe(sample_markets, sample_event_tags)
    meta = by_slug["russia-ukraine-ceasefire-before-gta-vi-554"]
    assert meta.family == "NE"


def test_build_universe_drops_unclassified_by_default(sample_markets, sample_event_tags):
    by_slug, _ = build_noncrypto_universe(sample_markets, sample_event_tags)
    assert "random-thing-slug" not in by_slug


def test_build_universe_keeps_unclassified_when_requested(sample_markets, sample_event_tags):
    by_slug, _ = build_noncrypto_universe(
        sample_markets, sample_event_tags, include_unclassified=True
    )
    assert "random-thing-slug" in by_slug
    assert by_slug["random-thing-slug"].family == "unclassified"


def test_by_token_maps_both_sides(sample_markets, sample_event_tags):
    _, by_token = build_noncrypto_universe(sample_markets, sample_event_tags)
    assert by_token["T_NHL_EDM_YES"] == (
        "will-the-edmonton-oilers-win-the-2026-nhl-stanley-cup", 0,
    )
    assert by_token["T_NHL_EDM_NO"] == (
        "will-the-edmonton-oilers-win-the-2026-nhl-stanley-cup", 1,
    )
    # Crypto token must NOT be in the map
    assert "T_BTC_UP" not in by_token


def test_map_event_buy_side(sample_markets, sample_event_tags):
    """makerAssetId is one of our tokens → side=BUY."""
    by_slug, by_token = build_noncrypto_universe(sample_markets, sample_event_tags)
    event = {
        "id": "evt-1",
        "timestamp": "1700000000",
        "maker": "0xMAKER",
        "taker": "0xTAKER",
        "makerAssetId": "T_NHL_EDM_YES",
        "takerAssetId": "",  # irrelevant for BUY path
        "makerAmountFilled": "100000000",  # 100 tokens (6-decimal)
        "takerAmountFilled": "45000000",   # 45 USDC
        "transactionHash": "0xabc",
    }
    row = map_event_to_row(event, by_token, by_slug)
    assert row is not None
    assert row["side"] == "BUY"
    assert row["price"] == pytest.approx(0.45, rel=1e-9)
    assert row["size_usd"] == pytest.approx(45.0, rel=1e-9)
    assert row["size_tokens"] == pytest.approx(100.0, rel=1e-9)
    assert row["family"] == "SP"
    assert row["outcome"] == "Yes"
    assert row["outcome_index"] == 0
    assert row["ts_unix"] == 1700000000
    assert row["ts_ms"] == 1700000000000
    assert row["taker_address"] == "0xTAKER"


def test_map_event_sell_side(sample_markets, sample_event_tags):
    """takerAssetId is one of our tokens → side=SELL (roles reversed)."""
    by_slug, by_token = build_noncrypto_universe(sample_markets, sample_event_tags)
    event = {
        "id": "evt-2",
        "timestamp": "1700000001",
        "maker": "0xMAKER",
        "taker": "0xTAKER",
        "makerAssetId": "",
        "takerAssetId": "T_EL_TRUMP_NO",
        "makerAmountFilled": "30000000",
        "takerAmountFilled": "50000000",
        "transactionHash": "0xdef",
    }
    row = map_event_to_row(event, by_token, by_slug)
    assert row is not None
    assert row["side"] == "SELL"
    assert row["price"] == pytest.approx(0.60, rel=1e-9)  # 30 / 50
    assert row["outcome"] == "No"
    assert row["outcome_index"] == 1
    assert row["family"] == "EL"


def test_map_event_no_match_returns_none(sample_markets, sample_event_tags):
    by_slug, by_token = build_noncrypto_universe(sample_markets, sample_event_tags)
    event = {
        "timestamp": "1", "makerAssetId": "T_BTC_UP", "takerAssetId": "T_BTC_DOWN",
        "makerAmountFilled": "1", "takerAmountFilled": "1",
    }
    assert map_event_to_row(event, by_token, by_slug) is None


def test_map_event_zero_amount_returns_none(sample_markets, sample_event_tags):
    by_slug, by_token = build_noncrypto_universe(sample_markets, sample_event_tags)
    event = {
        "timestamp": "1",
        "makerAssetId": "T_NHL_EDM_YES", "takerAssetId": "",
        "makerAmountFilled": "0", "takerAmountFilled": "0",
    }
    assert map_event_to_row(event, by_token, by_slug) is None


def test_split_tokens_by_family(sample_markets, sample_event_tags):
    by_slug, _ = build_noncrypto_universe(sample_markets, sample_event_tags)
    split = split_tokens_by_family(by_slug)
    assert set(split.keys()) == {"SP", "EL", "NE"}
    # Each market contributes 2 tokens
    assert sorted(split["SP"]) == ["T_NHL_EDM_NO", "T_NHL_EDM_YES"]
    assert sorted(split["EL"]) == ["T_EL_TRUMP_NO", "T_EL_TRUMP_YES"]


def test_chunk_splits_into_sized_batches():
    assert list(chunk(range(5), 2)) == [[0, 1], [2, 3], [4]]
    assert list(chunk([], 10)) == []
    assert list(chunk(range(3), 10)) == [[0, 1, 2]]


def test_cap_top_n_per_family(sample_markets, sample_event_tags):
    by_slug, _ = build_noncrypto_universe(sample_markets, sample_event_tags)
    # Give one SP market higher volume than the other (there's only one SP, so top_n=1 keeps it)
    volumes = {
        "will-the-edmonton-oilers-win-the-2026-nhl-stanley-cup": 10_000_000.0,
        "will-trump-win-the-2028-election": 5_000_000.0,
        "russia-ukraine-ceasefire-before-gta-vi-554": 1_000_000.0,
    }
    capped = cap_top_n_per_family(by_slug, volumes, top_n=1)
    fam_counts = {}
    for meta in capped.values():
        fam_counts[meta.family] = fam_counts.get(meta.family, 0) + 1
    # Exactly one market per family (top-N=1)
    assert all(v == 1 for v in fam_counts.values())
    # Highest-volume SP preserved
    assert "will-the-edmonton-oilers-win-the-2026-nhl-stanley-cup" in capped


def test_cap_top_n_zero_means_no_cap(sample_markets, sample_event_tags):
    by_slug, _ = build_noncrypto_universe(sample_markets, sample_event_tags)
    capped = cap_top_n_per_family(by_slug, {}, top_n=0)
    assert capped is by_slug  # identity preservation


def test_cap_top_n_respects_per_family_ranking():
    """Two markets in same family — top-N=1 keeps the higher-volume one."""
    by_slug = {
        "big": MarketMeta(
            slug="big", condition_id="c1", question="q", ticker="ev1",
            family="EL", token1="TB1", token2="TB2",
            answer1="Yes", answer2="No",
        ),
        "small": MarketMeta(
            slug="small", condition_id="c2", question="q", ticker="ev1",
            family="EL", token1="TS1", token2="TS2",
            answer1="Yes", answer2="No",
        ),
    }
    volumes = {"big": 1_000_000.0, "small": 10.0}
    capped = cap_top_n_per_family(by_slug, volumes, top_n=1)
    assert set(capped.keys()) == {"big"}


def test_rebuild_token_map_after_cap():
    by_slug = {
        "m1": MarketMeta(
            slug="m1", condition_id="c1", question="q", ticker="ev1",
            family="EL", token1="TA", token2="TB",
            answer1="Yes", answer2="No",
        ),
    }
    by_token = rebuild_token_map(by_slug)
    assert by_token == {"TA": ("m1", 0), "TB": ("m1", 1)}
