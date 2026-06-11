"""Task M — non-crypto market universe builder.

Pure-Python logic, no network I/O. Given:
  1. a pandas DataFrame of Polymarket markets (markets.csv shape), and
  2. a lookup from event slug (a.k.a. `ticker` column) to Gamma event tags,
builds a classified universe of non-crypto markets keyed by token_id for
Goldsky queries.

Network-free so the logic is unit-testable. The network I/O lives in
`scripts/fetch_goldsky_noncrypto.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from polybot.research.market_family import classify_market


@dataclass(frozen=True)
class MarketMeta:
    slug: str
    condition_id: str
    question: str
    ticker: str
    family: str
    token1: str
    token2: str
    answer1: str
    answer2: str


def build_noncrypto_universe(
    markets: pd.DataFrame,
    event_tags: dict[str, list[str]],
    *,
    include_unclassified: bool = False,
) -> tuple[dict[str, MarketMeta], dict[str, tuple[str, int]]]:
    """Classify non-crypto markets into families and build two lookups.

    Args:
        markets: DataFrame with columns including market_slug, condition_id,
            token1, token2, answer1, answer2, question, ticker.
        event_tags: Gamma `/events` cache — {event_slug: [tag_slug, ...]}.
        include_unclassified: if True, keep markets with family == 'unclassified'
            in the output (useful for the classifier-diagnostic bucket).
            If False, they are dropped.

    Returns:
        (by_slug, by_token)
          by_slug: {market_slug: MarketMeta}
          by_token: {token_id: (market_slug, outcome_index)} — used when
                    mapping orderFilledEvents back to (market, outcome).
                    outcome_index is 0 for token1/answer1, 1 for token2/answer2.

    Crypto rows (slug matches the UpDown pattern, category "crypto", or "crypto"
    in tags) are excluded silently per Task M scope.
    """
    by_slug: dict[str, MarketMeta] = {}
    by_token: dict[str, tuple[str, int]] = {}

    for row in markets.itertuples(index=False):
        slug = str(getattr(row, "market_slug", "") or "").strip()
        if not slug:
            continue
        ticker = str(getattr(row, "ticker", "") or "").strip()
        tags = event_tags.get(ticker, [])

        market_dict = {
            "slug": slug,
            "category": None,
            "tags": tags,
            "question": str(getattr(row, "question", "") or ""),
        }
        try:
            family = classify_market(market_dict)
        except ValueError:
            continue  # crypto UpDown — skip

        if family == "unclassified" and not include_unclassified:
            continue

        t1 = str(getattr(row, "token1", "") or "").strip()
        t2 = str(getattr(row, "token2", "") or "").strip()
        if not (t1 and t2):
            continue

        meta = MarketMeta(
            slug=slug,
            condition_id=str(getattr(row, "condition_id", "") or ""),
            question=str(getattr(row, "question", "") or ""),
            ticker=ticker,
            family=family,
            token1=t1,
            token2=t2,
            answer1=str(getattr(row, "answer1", "") or ""),
            answer2=str(getattr(row, "answer2", "") or ""),
        )
        by_slug[slug] = meta
        by_token[t1] = (slug, 0)
        by_token[t2] = (slug, 1)

    return by_slug, by_token


def map_event_to_row(
    event: dict,
    by_token: dict[str, tuple[str, int]],
    by_slug: dict[str, MarketMeta],
) -> dict | None:
    """Transform a Goldsky orderFilledEvent into a Task M output row.

    Returns None if neither side's asset_id is in our token universe
    (meaning this event is for a market we didn't classify — likely
    crypto or outside the families we care about).

    Follows the same maker/taker side-inference convention used by
    scripts/fetch_goldsky_fills.py:348-370:
      - If makerAssetId is one of our tokens → side="BUY"
        (the taker paid USDC, received our token)
        token_amount = makerAmountFilled, usdc_amount = takerAmountFilled
      - Else if takerAssetId is one of our tokens → side="SELL"
        token_amount = takerAmountFilled, usdc_amount = makerAmountFilled
    """
    maker_asset = str(event.get("makerAssetId") or "").strip()
    taker_asset = str(event.get("takerAssetId") or "").strip()

    hit = by_token.get(maker_asset)
    if hit is not None:
        side = "BUY"
        token_amount = int(event.get("makerAmountFilled", 0) or 0)
        usdc_amount = int(event.get("takerAmountFilled", 0) or 0)
    else:
        hit = by_token.get(taker_asset)
        if hit is None:
            return None
        side = "SELL"
        token_amount = int(event.get("takerAmountFilled", 0) or 0)
        usdc_amount = int(event.get("makerAmountFilled", 0) or 0)

    if token_amount <= 0:
        return None

    slug, outcome_index = hit
    meta = by_slug.get(slug)
    if meta is None:
        return None

    # Polymarket amounts are 6-decimal USDC and 6-decimal shares.
    price = (usdc_amount / 1e6) / (token_amount / 1e6)
    size_usd = usdc_amount / 1e6
    size_tokens = token_amount / 1e6
    ts = int(event.get("timestamp", 0) or 0)
    outcome_label = meta.answer1 if outcome_index == 0 else meta.answer2

    return {
        "market_slug": meta.slug,
        "condition_id": meta.condition_id,
        "ticker": meta.ticker,
        "family": meta.family,
        "question": meta.question,
        "ts_unix": ts,
        "ts_ms": ts * 1000,
        "price": float(price),
        "size_usd": float(size_usd),
        "size_tokens": float(size_tokens),
        "side": side,
        "outcome": outcome_label,
        "outcome_index": int(outcome_index),
        "maker_address": str(event.get("maker") or "").strip(),
        "taker_address": str(event.get("taker") or "").strip(),
        "transactionHash": str(event.get("transactionHash") or "").strip(),
    }


def split_tokens_by_family(by_slug: dict[str, MarketMeta]) -> dict[str, list[str]]:
    """For querying Goldsky one family at a time (avoids mixing)."""
    out: dict[str, list[str]] = {}
    for meta in by_slug.values():
        out.setdefault(meta.family, []).extend([meta.token1, meta.token2])
    return out


def chunk(seq: Iterable, size: int) -> Iterable[list]:
    """Yield successive `size`-length chunks of `seq`."""
    buf: list = []
    for x in seq:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def cap_top_n_per_family(
    by_slug: dict[str, MarketMeta],
    volume_by_slug: dict[str, float],
    top_n: int,
) -> dict[str, MarketMeta]:
    """Return a subset of `by_slug` keeping only the top-N markets per family by volume.

    Args:
        by_slug: universe output from `build_noncrypto_universe`.
        volume_by_slug: {market_slug: lifetime_volume_usd}. Missing slugs → 0.
        top_n: max markets per family. <= 0 means no cap (returns `by_slug` as-is).

    Ties are broken arbitrarily by dict iteration order. Empty families are
    simply absent from the output.
    """
    if top_n <= 0:
        return by_slug
    by_family: dict[str, list[tuple[str, float]]] = {}
    for slug, meta in by_slug.items():
        v = float(volume_by_slug.get(slug, 0.0) or 0.0)
        by_family.setdefault(meta.family, []).append((slug, v))
    kept: dict[str, MarketMeta] = {}
    for entries in by_family.values():
        entries.sort(key=lambda x: x[1], reverse=True)
        for slug, _ in entries[:top_n]:
            kept[slug] = by_slug[slug]
    return kept


def rebuild_token_map(by_slug: dict[str, MarketMeta]) -> dict[str, tuple[str, int]]:
    """Rebuild a token_id → (market_slug, outcome_index) map after a slug cap.

    Mirrors the second return value of `build_noncrypto_universe`. Useful
    after `cap_top_n_per_family` to regenerate the token lookup for the
    reduced universe.
    """
    by_token: dict[str, tuple[str, int]] = {}
    for slug, meta in by_slug.items():
        by_token[meta.token1] = (slug, 0)
        by_token[meta.token2] = (slug, 1)
    return by_token
