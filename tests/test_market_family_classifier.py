"""Task M — tests for the Polymarket non-crypto market family classifier.

Per impl plan §Task 3 and design doc §3.3. The classifier maps a market dict
(from Gamma API or markets.csv + Gamma enrichment) to one of the five
Task M families, 'unclassified', or raises on crypto input.
"""
from __future__ import annotations

import pytest

from polybot.research.market_family import FAMILIES, classify_market


def test_elections_by_tag():
    mkt = {
        "slug": "will-trump-win-2028",
        "category": "politics",
        "tags": ["elections", "us-politics"],
        "question": "Will Trump win?",
    }
    assert classify_market(mkt) == "EL"


def test_elections_by_slug_keyword():
    mkt = {
        "slug": "presidential-election-france-2027",
        "category": None,
        "tags": [],
        "question": "Will X win the French presidency?",
    }
    assert classify_market(mkt) == "EL"


def test_sports_nfl():
    mkt = {
        "slug": "chiefs-vs-niners-superbowl-2026",
        "category": "sports",
        "tags": ["nfl"],
        "question": "Will Chiefs win?",
    }
    assert classify_market(mkt) == "SP"


def test_news_geopolitics():
    mkt = {
        "slug": "will-ceasefire-by-dec-2026",
        "category": "news",
        "tags": ["middle-east"],
        "question": "Ceasefire by Dec 2026?",
    }
    assert classify_market(mkt) == "NE"


def test_weather():
    mkt = {
        "slug": "will-nyc-hit-100f-by-aug-2026",
        "category": "weather",
        "tags": ["weather", "temperature"],
        "question": "NYC 100F?",
    }
    assert classify_market(mkt) == "WE"


def test_culture_oscars():
    mkt = {
        "slug": "oscar-best-picture-2026",
        "category": "entertainment",
        "tags": ["awards", "oscars"],
        "question": "Best Picture winner?",
    }
    assert classify_market(mkt) == "CU"


def test_crypto_excluded():
    mkt = {
        "slug": "btc-up-or-down-5m-20260419",
        "category": "crypto",
        "tags": ["crypto", "btc"],
        "question": "BTC up in 5m?",
    }
    with pytest.raises(ValueError, match="crypto"):
        classify_market(mkt)


def test_crypto_updown_slug():
    """Real repo pattern: btc-updown-5m-1775690100 style slugs must raise."""
    mkt = {
        "slug": "eth-updown-5m-1775690100",
        "category": None,
        "tags": [],
        "question": "Will ETH be up in 5m?",
    }
    with pytest.raises(ValueError, match="crypto"):
        classify_market(mkt)


def test_unclassified():
    mkt = {
        "slug": "random-thing-nobody-categorized",
        "category": None,
        "tags": [],
        "question": "???",
    }
    assert classify_market(mkt) == "unclassified"


def test_families_constant():
    assert FAMILIES == {"EL", "SP", "NE", "WE", "CU"}


def test_tag_case_insensitive():
    """Gamma API has been seen emitting tags in mixed case; classifier must be robust."""
    mkt = {
        "slug": "some-slug",
        "category": None,
        "tags": ["Elections"],
        "question": "?",
    }
    assert classify_market(mkt) == "EL"


def test_missing_fields_default_to_unclassified():
    """A skeletal dict with no slug/tags/category/question is unclassified, not a crash."""
    assert classify_market({}) == "unclassified"


def test_sports_nhl_by_slug():
    """Real repo pattern: 'will-the-edmonton-oilers-win-the-2026-nhl-stanley-cup'."""
    mkt = {
        "slug": "will-the-edmonton-oilers-win-the-2026-nhl-stanley-cup",
        "category": None,
        "tags": [],
        "question": "Will Edmonton win?",
    }
    assert classify_market(mkt) == "SP"
