from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence, TypeAlias

import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from polybot.utils import safe_float as _safe_float

MARKET_WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
PING_MESSAGE = "PING"
PONG_MESSAGE = "PONG"
PING_INTERVAL_SECONDS = 10.0
MAX_ASSET_IDS_PER_CONNECTION = 500
DEFAULT_STABLE_CONNECTION_RESET_SECONDS = 15.0
SUPPORTED_EVENT_TYPES = frozenset(
    {
        "book",
        "price_change",
        "tick_size_change",
        "last_trade_price",
        "best_bid_ask",
        "new_market",
        "market_resolved",
    }
)

logger = logging.getLogger(__name__)
_STREAM_STOP = object()


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_asset_ids(asset_ids: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    normalized: list[str] = []
    for asset_id in asset_ids:
        token_id = str(asset_id).strip()
        if not token_id or token_id in seen:
            continue
        seen.add(token_id)
        normalized.append(token_id)
    return tuple(normalized)


def _chunked(items: Sequence[str], size: int) -> tuple[tuple[str, ...], ...]:
    if size <= 0:
        raise ValueError("size must be positive")
    return tuple(tuple(items[index : index + size]) for index in range(0, len(items), size))


@dataclass(slots=True, frozen=True)
class BookLevel:
    price: float
    size: float


@dataclass(slots=True, frozen=True)
class MarketEvent:
    event_type: str
    market_id: str
    asset_id: str | None
    timestamp_ms: int | None
    raw: dict[str, Any] = field(repr=False)


@dataclass(slots=True, frozen=True)
class BookEvent(MarketEvent):
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]
    book_hash: str | None = None


@dataclass(slots=True, frozen=True)
class PriceLevelChange:
    asset_id: str
    price: float
    size: float
    side: str
    price_change_hash: str | None
    best_bid: float
    best_ask: float


@dataclass(slots=True, frozen=True)
class PriceChangeEvent(MarketEvent):
    changes: tuple[PriceLevelChange, ...]


@dataclass(slots=True, frozen=True)
class LastTradePriceEvent(MarketEvent):
    price: float
    size: float
    side: str
    fee_rate_bps: float


@dataclass(slots=True, frozen=True)
class TickSizeChangeEvent(MarketEvent):
    old_tick_size: float
    new_tick_size: float


@dataclass(slots=True, frozen=True)
class BestBidAskEvent(MarketEvent):
    best_bid: float
    best_ask: float
    spread: float


@dataclass(slots=True, frozen=True)
class MarketLifecycleEvent(MarketEvent):
    question: str
    slug: str
    description: str
    asset_ids: tuple[str, ...]
    outcomes: tuple[str, ...]
    event_message: dict[str, Any]


@dataclass(slots=True, frozen=True)
class NewMarketEvent(MarketLifecycleEvent):
    winning_asset_id: None = None
    winning_outcome: None = None


@dataclass(slots=True, frozen=True)
class MarketResolvedEvent(MarketLifecycleEvent):
    winning_asset_id: str | None
    winning_outcome: str | None


MarketStreamEvent: TypeAlias = (
    BookEvent
    | PriceChangeEvent
    | TickSizeChangeEvent
    | LastTradePriceEvent
    | BestBidAskEvent
    | NewMarketEvent
    | MarketResolvedEvent
)
MarketEventHandler: TypeAlias = Callable[[MarketStreamEvent], Awaitable[None] | None]
ReconnectHandler: TypeAlias = Callable[[tuple[str, ...]], Awaitable[None] | None]


def _parse_book_levels(levels: Any) -> tuple[BookLevel, ...]:
    parsed: list[BookLevel] = []
    if not isinstance(levels, list):
        return ()
    for level in levels:
        if isinstance(level, Mapping):
            parsed.append(BookLevel(price=_safe_float(level.get("price")), size=_safe_float(level.get("size"))))
            continue
        if isinstance(level, (list, tuple)) and len(level) >= 2:
            parsed.append(BookLevel(price=_safe_float(level[0]), size=_safe_float(level[1])))
    return tuple(parsed)


def _coerce_payload(message: str | bytes | Mapping[str, Any]) -> dict[str, Any] | None:
    if isinstance(message, bytes):
        try:
            message = message.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(message, str):
        text = message.strip()
        if not text or text == PONG_MESSAGE:
            return None
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None
    return dict(message) if isinstance(message, Mapping) else None


def parse_market_message(message: str | bytes | Mapping[str, Any]) -> MarketStreamEvent | None:
    payload = _coerce_payload(message)
    if payload is None:
        return None

    event_type = str(payload.get("event_type", "")).strip()
    if event_type not in SUPPORTED_EVENT_TYPES:
        return None

    market_id = str(payload.get("market", "")).strip()
    asset_id = str(payload.get("asset_id", "")).strip() or None
    timestamp_ms = _safe_int(payload.get("timestamp"))

    if event_type == "book":
        return BookEvent(
            event_type=event_type,
            market_id=market_id,
            asset_id=asset_id,
            timestamp_ms=timestamp_ms,
            raw=payload,
            bids=_parse_book_levels(payload.get("bids")),
            asks=_parse_book_levels(payload.get("asks")),
            book_hash=str(payload.get("hash", "")).strip() or None,
        )

    if event_type == "price_change":
        changes: list[PriceLevelChange] = []
        for change in payload.get("price_changes", []):
            if not isinstance(change, Mapping):
                continue
            change_asset_id = str(change.get("asset_id", "")).strip()
            if not change_asset_id:
                continue
            changes.append(
                PriceLevelChange(
                    asset_id=change_asset_id,
                    price=_safe_float(change.get("price")),
                    size=_safe_float(change.get("size")),
                    side=str(change.get("side", "")).strip(),
                    price_change_hash=str(change.get("hash", "")).strip() or None,
                    best_bid=_safe_float(change.get("best_bid")),
                    best_ask=_safe_float(change.get("best_ask")),
                )
            )
        return PriceChangeEvent(
            event_type=event_type,
            market_id=market_id,
            asset_id=asset_id,
            timestamp_ms=timestamp_ms,
            raw=payload,
            changes=tuple(changes),
        )

    if event_type == "tick_size_change":
        return TickSizeChangeEvent(
            event_type=event_type,
            market_id=market_id,
            asset_id=asset_id,
            timestamp_ms=timestamp_ms,
            raw=payload,
            old_tick_size=_safe_float(payload.get("old_tick_size")),
            new_tick_size=_safe_float(payload.get("new_tick_size")),
        )

    if event_type == "last_trade_price":
        return LastTradePriceEvent(
            event_type=event_type,
            market_id=market_id,
            asset_id=asset_id,
            timestamp_ms=timestamp_ms,
            raw=payload,
            price=_safe_float(payload.get("price")),
            size=_safe_float(payload.get("size")),
            side=str(payload.get("side", "")).strip(),
            fee_rate_bps=_safe_float(payload.get("fee_rate_bps")),
        )

    if event_type == "best_bid_ask":
        return BestBidAskEvent(
            event_type=event_type,
            market_id=market_id,
            asset_id=asset_id,
            timestamp_ms=timestamp_ms,
            raw=payload,
            best_bid=_safe_float(payload.get("best_bid")),
            best_ask=_safe_float(payload.get("best_ask")),
            spread=_safe_float(payload.get("spread")),
        )

    lifecycle_kwargs = dict(
        event_type=event_type,
        market_id=market_id,
        asset_id=asset_id,
        timestamp_ms=timestamp_ms,
        raw=payload,
        question=str(payload.get("question", "")).strip(),
        slug=str(payload.get("slug", "")).strip(),
        description=str(payload.get("description", "")).strip(),
        asset_ids=tuple(str(item).strip() for item in payload.get("assets_ids", []) if str(item).strip()),
        outcomes=tuple(str(item).strip() for item in payload.get("outcomes", []) if str(item).strip()),
        event_message=dict(payload.get("event_message", {}))
        if isinstance(payload.get("event_message"), Mapping)
        else {},
    )
    if event_type == "new_market":
        return NewMarketEvent(
            **lifecycle_kwargs,
        )
    return MarketResolvedEvent(
        **lifecycle_kwargs,
        winning_asset_id=str(payload.get("winning_asset_id", "")).strip() or None,
        winning_outcome=str(payload.get("winning_outcome", "")).strip() or None,
    )


class PolymarketMarketWebSocket:
    """Async market-feed adapter for the Polymarket market channel."""

    def __init__(
        self,
        asset_ids: Sequence[str],
        *,
        url: str = MARKET_WS_URL,
        ping_interval_seconds: float = PING_INTERVAL_SECONDS,
        heartbeat_timeout_seconds: float = 30.0,
        max_asset_ids_per_connection: int = MAX_ASSET_IDS_PER_CONNECTION,
        reconnect_initial_backoff_seconds: float = 1.0,
        reconnect_max_backoff_seconds: float = 30.0,
        stable_connection_reset_seconds: float = DEFAULT_STABLE_CONNECTION_RESET_SECONDS,
        connect: Callable[..., Any] | None = None,
        reconnect_callback: ReconnectHandler | None = None,
    ) -> None:
        normalized_asset_ids = _normalize_asset_ids(asset_ids)
        if not normalized_asset_ids:
            raise ValueError("asset_ids must contain at least one token ID")
        if ping_interval_seconds <= 0:
            raise ValueError("ping_interval_seconds must be positive")
        if heartbeat_timeout_seconds <= 0:
            raise ValueError("heartbeat_timeout_seconds must be positive")
        if max_asset_ids_per_connection <= 0:
            raise ValueError("max_asset_ids_per_connection must be positive")
        if reconnect_initial_backoff_seconds <= 0 or reconnect_max_backoff_seconds <= 0:
            raise ValueError("reconnect backoff values must be positive")
        if stable_connection_reset_seconds <= 0:
            raise ValueError("stable_connection_reset_seconds must be positive")

        self.url = url
        self.asset_ids = normalized_asset_ids
        self.ping_interval_seconds = ping_interval_seconds
        self.heartbeat_timeout_seconds = heartbeat_timeout_seconds
        self.max_asset_ids_per_connection = max_asset_ids_per_connection
        self.reconnect_initial_backoff_seconds = reconnect_initial_backoff_seconds
        self.reconnect_max_backoff_seconds = reconnect_max_backoff_seconds
        self.stable_connection_reset_seconds = stable_connection_reset_seconds
        self._connect = connect or websockets.connect
        self._reconnect_callback = reconnect_callback
        self._stop_event = asyncio.Event()
        self._last_message_at: dict[tuple[str, ...], float] = {}

    @property
    def connection_batches(self) -> tuple[tuple[str, ...], ...]:
        return _chunked(self.asset_ids, self.max_asset_ids_per_connection)

    def stop(self) -> None:
        self._stop_event.set()

    @staticmethod
    def build_subscription_message(asset_ids: Sequence[str]) -> dict[str, Any]:
        return {
            "assets_ids": [str(asset_id) for asset_id in asset_ids],
            "type": "market",
            "custom_feature_enabled": True,
        }

    async def events(self) -> AsyncIterator[MarketStreamEvent]:
        queue: asyncio.Queue[MarketStreamEvent | BaseException | object] = asyncio.Queue()

        async def enqueue(event: MarketStreamEvent) -> None:
            await queue.put(event)

        async def run_listener() -> None:
            try:
                await self.listen(enqueue)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await queue.put(exc)
            finally:
                await queue.put(_STREAM_STOP)

        runner = asyncio.create_task(run_listener())
        try:
            while True:
                item = await queue.get()
                if item is _STREAM_STOP:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.stop()
            runner.cancel()
            with suppress(asyncio.CancelledError):
                await runner

    async def listen(self, handler: MarketEventHandler) -> None:
        self._stop_event.clear()
        tasks = [
            asyncio.create_task(self._run_batch(batch, handler), name=f"market-ws-{index}")
            for index, batch in enumerate(self.connection_batches, start=1)
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            self._stop_event.set()
            for task in tasks:
                task.cancel()
            for task in tasks:
                with suppress(asyncio.CancelledError):
                    await task

    async def _run_batch(self, asset_ids: Sequence[str], handler: MarketEventHandler) -> None:
        backoff_seconds = self.reconnect_initial_backoff_seconds
        batch_key = _normalize_asset_ids(asset_ids)
        subscription = json.dumps(
            self.build_subscription_message(asset_ids),
            separators=(",", ":"),
        )

        while not self._stop_event.is_set():
            should_retry = False
            should_reset_backoff = False
            try:
                async with self._connect(
                    self.url,
                    ping_interval=None,
                    ping_timeout=None,
                    close_timeout=5,
                ) as websocket:
                    connected_at = time.monotonic()
                    await websocket.send(subscription)
                    self._last_message_at[batch_key] = time.monotonic()
                    ping_task = asyncio.create_task(self._ping_loop(websocket))
                    heartbeat_task = asyncio.create_task(self._heartbeat_monitor(batch_key, websocket))
                    try:
                        async for message in websocket:
                            payload = _coerce_payload(message)
                            if payload is None:
                                if self._stop_event.is_set():
                                    break
                                continue
                            self._last_message_at[batch_key] = time.monotonic()
                            event = parse_market_message(payload)
                            if event is None:
                                continue
                            await self._dispatch(handler, event)
                            if self._stop_event.is_set():
                                break
                        should_retry = not self._stop_event.is_set()
                    finally:
                        if (time.monotonic() - connected_at) >= self.stable_connection_reset_seconds:
                            should_reset_backoff = True
                        ping_task.cancel()
                        heartbeat_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await ping_task
                        with suppress(asyncio.CancelledError):
                            await heartbeat_task
            except asyncio.CancelledError:
                raise
            except (ConnectionClosed, OSError, WebSocketException) as exc:
                logger.warning("market websocket disconnected for %s assets: %s", len(asset_ids), exc)
                should_retry = True
            except Exception as exc:  # pragma: no cover - defensive logging path
                logger.exception("market websocket loop failed for %s assets: %s", len(asset_ids), exc)
                should_retry = True

            if self._stop_event.is_set():
                return

            if should_reset_backoff:
                backoff_seconds = self.reconnect_initial_backoff_seconds
            if should_retry:
                await self._notify_reconnect(_normalize_asset_ids(asset_ids))
            await self._sleep_with_backoff(backoff_seconds)
            backoff_seconds = min(backoff_seconds * 2, self.reconnect_max_backoff_seconds)

    async def _ping_loop(self, websocket: Any) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(self.ping_interval_seconds)
            try:
                await websocket.send(PING_MESSAGE)
            except Exception as exc:
                logger.warning(
                    "ping_send_failed",
                    extra={"error": str(exc)},
                )
                try:
                    await websocket.close()
                except Exception:
                    pass
                return

    async def _heartbeat_monitor(self, batch_key: tuple[str, ...], websocket: Any) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(5.0)
            last = self._last_message_at.get(batch_key, time.monotonic())
            elapsed = time.monotonic() - last
            if elapsed <= self.heartbeat_timeout_seconds:
                continue
            logger.warning(
                "heartbeat timeout - no message for %.1f seconds, forcing reconnect",
                elapsed,
            )
            try:
                await websocket.close()
            except Exception:
                pass
            return

    async def _sleep_with_backoff(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
        except TimeoutError:
            return

    async def _notify_reconnect(self, asset_ids: tuple[str, ...]) -> None:
        if self._reconnect_callback is None:
            return
        result = self._reconnect_callback(asset_ids)
        if inspect.isawaitable(result):
            await result

    @staticmethod
    async def _dispatch(handler: MarketEventHandler, event: MarketStreamEvent) -> None:
        result = handler(event)
        if inspect.isawaitable(result):
            await result


__all__ = [
    "BestBidAskEvent",
    "BookEvent",
    "BookLevel",
    "LastTradePriceEvent",
    "MARKET_WS_URL",
    "MAX_ASSET_IDS_PER_CONNECTION",
    "MarketResolvedEvent",
    "NewMarketEvent",
    "MarketStreamEvent",
    "PING_INTERVAL_SECONDS",
    "PING_MESSAGE",
    "PONG_MESSAGE",
    "PolymarketMarketWebSocket",
    "PriceChangeEvent",
    "PriceLevelChange",
    "SUPPORTED_EVENT_TYPES",
    "TickSizeChangeEvent",
    "parse_market_message",
]
