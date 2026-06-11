from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone

import pytest

import polybot.research.five_min_recorder as recorder_module
from polybot.adapters.ws import (
    PONG_MESSAGE,
    BestBidAskEvent,
    BookEvent,
    BookLevel,
    NewMarketEvent,
    PolymarketMarketWebSocket,
    PriceChangeEvent,
    PriceLevelChange,
    TickSizeChangeEvent,
    parse_market_message,
)
from polybot.research.five_min_recorder import FiveMinRecorder, MarketInfo, WindowBuffer


def _make_market() -> MarketInfo:
    window_start = datetime(2026, 4, 9, 12, 0, tzinfo=timezone.utc)
    return MarketInfo(
        market_id="market-1",
        condition_id="condition-1",
        slug="btc-updown-5m-apr-9-1200",
        yes_token_id="yes-token",
        no_token_id="no-token",
        window_start=window_start,
        window_end=window_start + timedelta(minutes=5),
        asset="btc",
        duration_minutes=5,
        resolution_source="binance",
    )


def test_parse_market_message_parses_tick_size_change() -> None:
    event = parse_market_message(
        {
            "event_type": "tick_size_change",
            "asset_id": "asset-1",
            "market": "market-1",
            "old_tick_size": "0.01",
            "new_tick_size": "0.001",
            "timestamp": "100000000",
        }
    )

    assert isinstance(event, TickSizeChangeEvent)
    assert event.asset_id == "asset-1"
    assert event.market_id == "market-1"
    assert event.old_tick_size == pytest.approx(0.01)
    assert event.new_tick_size == pytest.approx(0.001)
    assert event.timestamp_ms == 100000000


def test_parse_market_message_parses_new_market() -> None:
    event = parse_market_message(
        {
            "event_type": "new_market",
            "market": "market-1",
            "question": "Will BTC close above $100k?",
            "slug": "btc-above-100k",
            "description": "Resolves yes if BTC closes above $100k.",
            "assets_ids": ["yes-token", "no-token"],
            "outcomes": ["Yes", "No"],
            "event_message": {"id": "evt-1", "ticker": "btc-above-100k"},
            "timestamp": "1766790415550",
        }
    )

    assert isinstance(event, NewMarketEvent)
    assert event.market_id == "market-1"
    assert event.asset_ids == ("yes-token", "no-token")
    assert event.outcomes == ("Yes", "No")
    assert event.winning_asset_id is None
    assert event.winning_outcome is None
    assert event.timestamp_ms == 1766790415550


def test_parse_market_message_handles_empty_book_levels() -> None:
    event = parse_market_message(
        {
            "event_type": "book",
            "asset_id": "asset-1",
            "market": "market-1",
            "bids": [],
            "asks": [],
            "timestamp": "123456789000",
            "hash": "0xabc",
        }
    )

    assert isinstance(event, BookEvent)
    assert event.bids == ()
    assert event.asks == ()
    assert event.book_hash == "0xabc"


class _InfiniteControlWebSocket:
    def __init__(self, message: str, *, delay_seconds: float = 0.01) -> None:
        self._message = message
        self._delay_seconds = delay_seconds
        self.closed = False
        self.sent_messages: list[str] = []

    async def send(self, message: str) -> None:
        self.sent_messages.append(message)

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> _InfiniteControlWebSocket:
        return self

    async def __anext__(self) -> str:
        while not self.closed:
            await asyncio.sleep(self._delay_seconds)
            if self.closed:
                break
            return self._message
        raise StopAsyncIteration


def _connect_factory(websocket: _InfiniteControlWebSocket):
    class _Connection:
        async def __aenter__(self) -> _InfiniteControlWebSocket:
            return websocket

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            return False

    def _connect(*args, **kwargs):
        return _Connection()

    return _connect


def test_control_messages_do_not_keep_market_socket_alive() -> None:
    websocket = _InfiniteControlWebSocket(PONG_MESSAGE, delay_seconds=0.01)
    client = PolymarketMarketWebSocket(
        asset_ids=["yes-token"],
        connect=_connect_factory(websocket),
        heartbeat_timeout_seconds=0.05,
        ping_interval_seconds=1.0,
        reconnect_initial_backoff_seconds=0.01,
        reconnect_max_backoff_seconds=0.01,
    )

    async def _stop_after_retry(seconds: float) -> None:
        client.stop()

    async def _fast_heartbeat_monitor(batch_key: tuple[str, ...], websocket_obj) -> None:
        while not client._stop_event.is_set():
            await asyncio.sleep(0.01)
            last = client._last_message_at.get(batch_key, time.monotonic())
            if (time.monotonic() - last) <= client.heartbeat_timeout_seconds:
                continue
            await websocket_obj.close()
            return

    client._sleep_with_backoff = _stop_after_retry  # type: ignore[method-assign]
    client._heartbeat_monitor = _fast_heartbeat_monitor  # type: ignore[method-assign]

    async def _run() -> None:
        await asyncio.wait_for(client._run_batch(client.asset_ids, lambda _event: None), timeout=0.30)

    asyncio.run(_run())

    assert websocket.closed is True


def test_polymarket_ws_updates_depth_from_price_changes_and_best_bid_ask(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = FiveMinRecorder(
        observations_path=str(tmp_path / "obs.jsonl"),
        ticks_path=str(tmp_path / "ticks"),
        target_windows=1,
    )
    market = _make_market()
    buffer = WindowBuffer(market)
    recorder._active_buffers[market.slug] = buffer
    recorder._active_markets[market.slug] = market

    book_event = BookEvent(
        event_type="book",
        market_id=market.market_id,
        asset_id=market.yes_token_id,
        timestamp_ms=1_000,
        raw={},
        bids=(BookLevel(price=0.49, size=20.0), BookLevel(price=0.48, size=30.0)),
        asks=(BookLevel(price=0.51, size=25.0), BookLevel(price=0.52, size=35.0)),
        book_hash="hash-1",
    )
    price_change_event = PriceChangeEvent(
        event_type="price_change",
        market_id=market.market_id,
        asset_id=None,
        timestamp_ms=1_100,
        raw={},
        changes=(
            PriceLevelChange(
                asset_id=market.yes_token_id,
                price=0.49,
                size=0.0,
                side="BUY",
                price_change_hash="chg-1",
                best_bid=0.50,
                best_ask=0.51,
            ),
            PriceLevelChange(
                asset_id=market.yes_token_id,
                price=0.50,
                size=12.0,
                side="BUY",
                price_change_hash="chg-2",
                best_bid=0.50,
                best_ask=0.51,
            ),
            PriceLevelChange(
                asset_id=market.yes_token_id,
                price=0.51,
                size=0.0,
                side="SELL",
                price_change_hash="chg-3",
                best_bid=0.50,
                best_ask=0.52,
            ),
            PriceLevelChange(
                asset_id=market.no_token_id,
                price=0.55,
                size=99.0,
                side="BUY",
                price_change_hash="ignored-no-side",
                best_bid=0.55,
                best_ask=0.56,
            ),
        ),
    )
    best_bid_ask_event = BestBidAskEvent(
        event_type="best_bid_ask",
        market_id=market.market_id,
        asset_id=market.yes_token_id,
        timestamp_ms=1_200,
        raw={},
        best_bid=0.50,
        best_ask=0.52,
        spread=0.02,
    )

    events = [book_event, price_change_event, best_bid_ask_event]

    class _FakeWSClient:
        def __init__(self, asset_ids: list[str]) -> None:
            self.asset_ids = asset_ids

        async def events(self):
            for event in events:
                yield event

        def stop(self) -> None:
            return None

    monkeypatch.setattr(recorder_module, "PolymarketMarketWebSocket", _FakeWSClient)

    asyncio.run(recorder._polymarket_ws_for_buffer(market, time.time() + 1.0))

    assert buffer.polymarket_best_bid == [[1_000, 0.49], [1_100, 0.50], [1_200, 0.50]]
    assert buffer.polymarket_best_ask == [[1_000, 0.51], [1_100, 0.52], [1_200, 0.52]]
    assert buffer.polymarket_bid_depth == [[1_000, 50.0], [1_100, 42.0], [1_200, 42.0]]
    assert buffer.polymarket_ask_depth == [[1_000, 60.0], [1_100, 35.0], [1_200, 35.0]]
