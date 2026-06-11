from __future__ import annotations

from hyperliquid_mm.data.schemas import BookState


def compute_orderbook_features(book: BookState, *, depth_levels: int = 5) -> dict[str, float]:
    bids = book.bids[:depth_levels]
    asks = book.asks[:depth_levels]
    bid_depth = sum(level.notional for level in bids)
    ask_depth = sum(level.notional for level in asks)
    total_depth = bid_depth + ask_depth
    imbalance = 0.0 if total_depth <= 0 else (bid_depth - ask_depth) / total_depth

    if book.best_bid is None or book.best_ask is None or book.mid is None or book.spread is None:
        raise ValueError(f"{book.coin} book does not have a usable best bid/ask")

    spread_bps = book.spread_bps
    if spread_bps is None:
        raise ValueError(f"{book.coin} book does not have a usable spread")

    return {
        "best_bid": book.best_bid,
        "best_ask": book.best_ask,
        "mid": book.mid,
        "spread": book.spread,
        "spread_bps": spread_bps,
        "bid_depth_notional": bid_depth,
        "ask_depth_notional": ask_depth,
        "depth_notional": total_depth,
        "orderbook_imbalance": imbalance,
    }
