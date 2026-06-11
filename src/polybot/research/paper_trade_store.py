"""Paper trade persistence — append-only JSONL journal + JSON state checkpoint."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, fields as dataclass_fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class PaperOrder:
    """A single paper trade."""
    order_id: str
    slug: str
    asset: str
    duration_minutes: int
    window_start_iso: str
    direction: str          # "BUY_YES" or "BUY_NO"
    limit_price: float
    size_shares: float
    signal_edge: float
    signal_confidence: float
    created_at_ms: int
    status: str             # "PENDING" | "FILLED" | "EXPIRED" | "RESOLVED" | "VOIDED"
    fill_price: float | None = None
    fill_ts_ms: int | None = None
    resolution: str | None = None
    pnl: float | None = None
    resolution_ts_ms: int | None = None

    # Phase 1: Order creation context
    fair_value: float | None = None
    px_open: float | None = None
    px_at_entry: float | None = None
    realized_vol: float | None = None
    ewma_vol: float | None = None
    excess_kurtosis: float | None = None
    t_df_used: float | None = None
    poly_bid_at_create: float | None = None
    poly_ask_at_create: float | None = None
    poly_mid_at_create: float | None = None
    spread_cents_at_create: float | None = None
    bid_depth_at_create: float | None = None
    ask_depth_at_create: float | None = None
    depth_imbalance_at_create: float | None = None
    half_spread_used: float | None = None
    quote_mode: str | None = None
    crossed_book: bool | None = None
    secs_into_window: float | None = None
    fill_mode: str | None = None  # "taker" or "maker" — determines fee treatment
    estimated_accuracy: float | None = None  # calibrated win rate for EV filter audit trail
    # Phase 2: Fill detection
    seconds_resting: float | None = None
    secs_from_entry_to_fill: float | None = None
    fill_pct_of_window: float | None = None
    poly_bid_at_fill: float | None = None
    poly_ask_at_fill: float | None = None
    poly_mid_at_fill: float | None = None
    spread_cents_at_fill: float | None = None
    bid_depth_at_fill: float | None = None
    ask_depth_at_fill: float | None = None
    depth_imbalance_at_fill: float | None = None
    binance_price_at_fill: float | None = None
    binance_move_since_entry_bps: float | None = None
    binance_move_since_open_bps: float | None = None
    posterior_after_fill: float | None = None
    post_fill_edge: float | None = None
    adversely_selected: bool | None = None

    # Phase 3: Post-fill monitoring
    post_fill_move_5s_bps: float | None = None
    post_fill_move_15s_bps: float | None = None
    post_fill_move_30s_bps: float | None = None
    post_fill_move_60s_bps: float | None = None
    binance_move_5s_post_fill_bps: float | None = None
    binance_move_30s_post_fill_bps: float | None = None
    post_fill_action: str | None = None

    # Phase 4: Resolution context
    binance_close: float | None = None
    total_window_move_bps: float | None = None
    poly_mid_at_resolution: float | None = None
    pnl_per_share: float | None = None

    # Shadow filter tag: would this trade have passed the stricter 0.20 edge + 3c spread gate?
    passes_strict_filter: bool | None = None

    # OCA (One-Cancels-All) group: early limit ladder orders share a group_id.
    # When one fills, siblings with the same group_id are voided.
    oca_group_id: str | None = None

    # Shadow signals for A/B comparison (logged but not traded)
    shadow_codex_direction: str | None = None
    shadow_codex_edge: float | None = None
    shadow_claude_direction: str | None = None
    shadow_claude_edge: float | None = None
    shadow_legacy_direction: str | None = None
    shadow_legacy_edge: float | None = None

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:12]


class PaperTradeStore:
    """Append-only journal + in-memory state for paper trades."""

    def __init__(self, journal_path: Path, state_path: Path) -> None:
        self._journal_path = journal_path
        self._state_path = state_path
        self._orders: dict[str, PaperOrder] = {}
        self._all_created_slugs: set[str] = set()

        # Cumulative stats
        self.total_signals = 0
        self.total_fills = 0
        self.total_expired = 0
        self.total_wins = 0
        self.total_losses = 0
        self.total_passes = 0
        self.total_voided = 0
        self.cumulative_pnl = 0.0

        journal_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.parent.mkdir(parents=True, exist_ok=True)

    def create_order(self, order: PaperOrder) -> None:
        self._orders[order.order_id] = order
        self.total_signals += 1
        if order.slug:
            self._all_created_slugs.add(order.slug)
        self._journal("create", order)

    def mark_filled(self, order_id: str, fill_price: float, fill_ts_ms: int) -> None:
        order = self._orders.get(order_id)
        if not order:
            return
        order.status = "FILLED"
        order.fill_price = fill_price
        order.fill_ts_ms = fill_ts_ms
        self.total_fills += 1
        self._journal("fill", order)

    def mark_expired(self, order_id: str) -> None:
        order = self._orders.get(order_id)
        if not order:
            return
        order.status = "EXPIRED"
        self.total_expired += 1
        self._journal("expire", order)
        del self._orders[order_id]

    def mark_voided(self, order_id: str) -> None:
        """Void a filled order due to unresolvable window."""
        order = self._orders.get(order_id)
        if not order:
            return
        order.status = "VOIDED"
        self.total_voided += 1
        self._journal("void", order)
        del self._orders[order_id]

    def mark_resolved(self, order_id: str, resolution: str, pnl: float, ts_ms: int) -> None:
        order = self._orders.get(order_id)
        if not order:
            return
        order.status = "RESOLVED"
        order.resolution = resolution
        order.pnl = pnl
        order.resolution_ts_ms = ts_ms
        self.cumulative_pnl += pnl
        if pnl > 0:
            self.total_wins += 1
        elif pnl < 0:
            self.total_losses += 1
        self._journal("resolve", order)
        del self._orders[order_id]

    def record_pass(self) -> None:
        self.total_passes += 1

    def get_active_orders(self) -> list[PaperOrder]:
        return list(self._orders.values())

    def get_orders_for_slug(self, slug: str) -> list[PaperOrder]:
        return [o for o in self._orders.values() if o.slug == slug]

    def get_all_created_slugs(self) -> set[str]:
        """Return all slugs that have ever had a 'create' event in the journal."""
        return set(self._all_created_slugs)

    def get_summary(self) -> dict[str, Any]:
        total_resolved = self.total_wins + self.total_losses
        total_fill_attempts = self.total_fills + self.total_expired
        return {
            "total_signals": self.total_signals,
            "total_fills": self.total_fills,
            "total_expired": self.total_expired,
            "total_voided": self.total_voided,
            "total_resolved": total_resolved,
            "wins": self.total_wins,
            "losses": self.total_losses,
            "passes": self.total_passes,
            "win_rate": self.total_wins / total_resolved if total_resolved > 0 else None,
            "fill_rate": round(self.total_fills / max(total_fill_attempts, 1) * 100, 1),
            "cumulative_pnl": round(self.cumulative_pnl, 4),
            "active_orders": len(self._orders),
            "active": [
                {"order_id": o.order_id, "slug": o.slug, "direction": o.direction,
                 "status": o.status, "limit_price": o.limit_price}
                for o in self._orders.values()
            ],
        }

    def save_state(self) -> None:
        state = {
            "orders": {oid: asdict(o) for oid, o in self._orders.items()},
            "total_signals": self.total_signals,
            "total_fills": self.total_fills,
            "total_expired": self.total_expired,
            "total_wins": self.total_wins,
            "total_losses": self.total_losses,
            "total_passes": self.total_passes,
            "total_voided": self.total_voided,
            "cumulative_pnl": self.cumulative_pnl,
        }
        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                dir=self._state_path.parent,
                delete=False,
                encoding="utf-8",
                prefix=f"{self._state_path.name}.",
                suffix=".tmp",
            ) as f:
                tmp_name = f.name
                f.write(json.dumps(state, indent=2))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, self._state_path)
        except Exception as exc:
            logger.error("Failed to save paper trade state: %s", exc)
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def load_state(self) -> None:
        state: dict[str, Any] = {}
        if self._state_path.exists():
            try:
                state = json.loads(self._state_path.read_text())
            except Exception as exc:
                logger.error("Failed to read paper trade state: %s", exc)

        total_passes = int(state.get("total_passes", 0) or 0)
        if self._rebuild_from_journal(total_passes=total_passes):
            logger.info(
                "Loaded paper trade state from journal: %d active orders, $%.2f cumulative PnL",
                len(self._orders),
                self.cumulative_pnl,
            )
            return

        if not state:
            return

        try:
            self._orders = {}
            self.total_signals = state.get("total_signals", 0)
            self.total_fills = state.get("total_fills", 0)
            self.total_expired = state.get("total_expired", 0)
            self.total_wins = state.get("total_wins", 0)
            self.total_losses = state.get("total_losses", 0)
            self.total_passes = state.get("total_passes", 0)
            self.total_voided = state.get("total_voided", 0)
            self.cumulative_pnl = state.get("cumulative_pnl", 0.0)
            known = {f.name for f in dataclass_fields(PaperOrder)}
            for oid, odata in state.get("orders", {}).items():
                filtered = {k: v for k, v in odata.items() if k in known}
                self._orders[oid] = PaperOrder(**filtered)
            logger.info("Loaded paper trade state: %d active orders, $%.2f cumulative PnL",
                        len(self._orders), self.cumulative_pnl)
        except Exception as exc:
            logger.error("Failed to load paper trade state: %s", exc)

    def _journal(self, event: str, order: PaperOrder) -> None:
        try:
            with open(self._journal_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": event, "order": asdict(order)}) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception as exc:
            logger.error("Failed to write journal: %s", exc)

    def _rebuild_from_journal(self, *, total_passes: int) -> bool:
        """Reconstruct active orders and counters from the append-only journal."""
        if not self._journal_path.exists():
            return False

        orders: dict[str, PaperOrder] = {}
        all_created_slugs: set[str] = set()
        total_signals = 0
        total_fills = 0
        total_expired = 0
        total_wins = 0
        total_losses = 0
        total_voided = 0
        cumulative_pnl = 0.0
        parsed_any = False

        known_fields = {f.name for f in dataclass_fields(PaperOrder)}
        try:
            with open(self._journal_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    payload = line.strip()
                    if not payload:
                        continue
                    try:
                        entry = json.loads(payload)
                    except json.JSONDecodeError as exc:
                        logger.warning("Skipping corrupt journal line: %s", exc)
                        continue
                    if not isinstance(entry, dict):
                        continue
                    event = str(entry.get("event") or "").lower()
                    order_data = entry.get("order")
                    if not isinstance(order_data, dict):
                        continue
                    try:
                        filtered = {k: v for k, v in order_data.items() if k in known_fields}
                        order = PaperOrder(**filtered)
                    except (TypeError, ValueError) as exc:
                        logger.warning("Skipping unloadable journal entry: %s", exc)
                        continue
                    parsed_any = True

                    if event == "create":
                        total_signals += 1
                        orders[order.order_id] = order
                        if order.slug:
                            all_created_slugs.add(order.slug)
                    elif event == "fill":
                        total_fills += 1
                        orders[order.order_id] = order
                    elif event == "expire":
                        total_expired += 1
                        orders.pop(order.order_id, None)
                    elif event == "void":
                        total_voided += 1
                        orders.pop(order.order_id, None)
                    elif event == "resolve":
                        pnl = float(order.pnl or 0.0)
                        cumulative_pnl += pnl
                        if pnl > 0:
                            total_wins += 1
                        elif pnl < 0:
                            total_losses += 1
                        orders.pop(order.order_id, None)
        except Exception as exc:
            logger.error("Failed to rebuild paper trade state from journal: %s", exc)
            return False

        if not parsed_any:
            return False

        self._orders = orders
        self._all_created_slugs = all_created_slugs
        self.total_signals = total_signals
        self.total_fills = total_fills
        self.total_expired = total_expired
        self.total_wins = total_wins
        self.total_losses = total_losses
        self.total_passes = total_passes
        self.total_voided = total_voided
        self.cumulative_pnl = cumulative_pnl
        return True
