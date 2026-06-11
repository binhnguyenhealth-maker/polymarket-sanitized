"""Task M — Polymarket non-crypto market family classifier.

Maps a market dict to one of {EL, SP, NE, WE, CU}, 'unclassified', or raises
ValueError on crypto UpDown markets (outside Task M scope).

Input dict shape (union of markets.csv columns + Gamma API fields):
    slug: str           -- market_slug
    category: str|None  -- Gamma API `category` if available
    tags: list[str]     -- Gamma API `tags`
    question: str       -- market question text

Classification priority (per design §3.3):
    1. tag match (case-insensitive)
    2. category match (case-insensitive)
    3. slug keyword regex
    4. 'unclassified' fallback

Crypto detection (by slug only, to avoid false positives from English words):
    - slug contains "-updown-" → crypto
    - slug starts with a known crypto asset prefix followed by "-updown" → crypto
"""
from __future__ import annotations

import re

FAMILIES = {"EL", "SP", "NE", "WE", "CU"}

# Matches the real Polymarket crypto UpDown slug format exactly — same
# regex that scripts/fetch_goldsky_fills.py:178 uses for the full-universe
# expansion. Keeping the two in sync means the classifier tracks the
# canonical crypto definition, not a looser "contains 'btc' anywhere" heuristic.
_CRYPTO_SLUG_RE = re.compile(r"\b(btc|eth|sol|xrp|bnb|doge|ada|avax|sui|ltc)-updown-", re.IGNORECASE)

_TAG_TO_FAMILY = {
    "elections": "EL", "us-politics": "EL", "politics": "EL", "election": "EL",
    "nfl": "SP", "nba": "SP", "mlb": "SP", "mls": "SP", "nhl": "SP",
    "soccer": "SP", "tennis": "SP", "sports": "SP", "golf": "SP",
    "middle-east": "NE", "geopolitics": "NE", "news": "NE",
    "weather": "WE", "temperature": "WE", "hurricane": "WE", "climate": "WE",
    "awards": "CU", "oscars": "CU", "emmys": "CU", "grammys": "CU",
    "entertainment": "CU", "culture": "CU", "pop-culture": "CU",
}

_CATEGORY_TO_FAMILY = {
    "politics": "EL", "elections": "EL",
    "sports": "SP",
    "news": "NE", "geopolitics": "NE",
    "weather": "WE",
    "entertainment": "CU", "culture": "CU", "awards": "CU",
}

_SLUG_KEYWORDS = {
    "EL": [r"election", r"president", r"senat", r"governor", r"vote"],
    "SP": [
        r"chiefs", r"niners", r"superbowl", r"super-bowl",
        r"nba-finals", r"world-cup", r"stanley-cup", r"world-series",
        r"\bnhl\b", r"\bnfl\b", r"\bnba\b", r"\bmlb\b",
    ],
    "NE": [r"ceasefire", r"\bwar\b", r"sanction", r"treaty", r"summit"],
    "WE": [r"temperature", r"hurricane", r"\bsnow\b", r"rainfall", r"degrees"],
    "CU": [r"oscar", r"emmy", r"grammy", r"box-office", r"album-of-the-year"],
}


def _is_crypto(market: dict) -> bool:
    """Crypto detection.

    Two independent signals (either suffices):
      1. slug matches the canonical UpDown pattern
         (mirrors scripts/fetch_goldsky_fills.py:178)
      2. explicit `category == "crypto"` or `"crypto"` in tags

    Substring scans over tags/question are deliberately avoided — they
    false-positive on English words containing "eth" or "sol".
    """
    slug = (market.get("slug") or "").lower()
    if slug and _CRYPTO_SLUG_RE.search(slug):
        return True
    category = (market.get("category") or "").lower()
    if category == "crypto":
        return True
    tags = market.get("tags") or []
    for tag in tags:
        if tag is not None and str(tag).strip().lower() == "crypto":
            return True
    return False


def classify_market(market: dict) -> str:
    """Return one of {EL, SP, NE, WE, CU} or 'unclassified'.

    Raises ValueError if the market is crypto UpDown (outside Task M scope).
    """
    if _is_crypto(market):
        raise ValueError(f"market {market.get('slug')} is crypto; out of Task M scope")

    tags = market.get("tags") or []
    for tag in tags:
        if tag is None:
            continue
        fam = _TAG_TO_FAMILY.get(str(tag).lower())
        if fam:
            return fam

    cat = (market.get("category") or "").lower()
    fam = _CATEGORY_TO_FAMILY.get(cat)
    if fam:
        return fam

    slug = (market.get("slug") or "").lower()
    for fam_key, patterns in _SLUG_KEYWORDS.items():
        for pat in patterns:
            if re.search(pat, slug):
                return fam_key

    return "unclassified"
