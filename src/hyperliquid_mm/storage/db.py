from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from hyperliquid_mm.data.schemas import MarketFeatures, PaperFill, QuoteDecision, RiskCheck
from hyperliquid_mm.storage.models import QUOTE_DECISION_COLUMNS


class DecisionLogger:
    def __init__(self, sqlite_path: str) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.sqlite_path)
        self.connection.row_factory = sqlite3.Row
        self.init_schema()

    def init_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS quote_decisions (
                quote_id TEXT PRIMARY KEY,
                timestamp_ms INTEGER NOT NULL,
                coin TEXT NOT NULL,
                bid_quote REAL NOT NULL,
                ask_quote REAL NOT NULL,
                quote_size REAL NOT NULL,
                quote_notional REAL NOT NULL,
                mid REAL NOT NULL,
                spread REAL NOT NULL,
                spread_bps REAL NOT NULL,
                orderbook_imbalance REAL NOT NULL,
                depth_notional REAL NOT NULL,
                recent_trade_imbalance REAL NOT NULL,
                volatility_bps REAL NOT NULL,
                funding REAL,
                open_interest REAL,
                current_inventory REAL NOT NULL,
                current_inventory_notional REAL NOT NULL,
                fair_value REAL NOT NULL,
                quote_width_bps REAL NOT NULL,
                inventory_skew REAL NOT NULL,
                inventory_skew_bps REAL NOT NULL,
                risk_allowed INTEGER NOT NULL,
                risk_reasons_json TEXT NOT NULL,
                filled INTEGER NOT NULL DEFAULT 0,
                fill_price REAL,
                fees_rebates_estimate REAL,
                pnl_after_10s REAL,
                pnl_after_30s REAL,
                pnl_after_1m REAL,
                pnl_after_5m REAL,
                max_adverse_excursion REAL,
                max_favorable_excursion REAL,
                cancel_latency_ms REAL,
                order_age_ms REAL
            );

            CREATE TABLE IF NOT EXISTS paper_fills (
                fill_id TEXT PRIMARY KEY,
                quote_id TEXT NOT NULL,
                timestamp_ms INTEGER NOT NULL,
                coin TEXT NOT NULL,
                side TEXT NOT NULL,
                price REAL NOT NULL,
                size REAL NOT NULL,
                notional REAL NOT NULL,
                fee REAL NOT NULL,
                reason TEXT NOT NULL
            );
            """
        )
        self.connection.commit()

    def log_decision(
        self,
        *,
        features: MarketFeatures,
        quote: QuoteDecision,
        risk: RiskCheck,
    ) -> None:
        values = {
            "quote_id": quote.quote_id,
            "timestamp_ms": quote.timestamp_ms,
            "coin": quote.coin,
            "bid_quote": quote.bid_quote,
            "ask_quote": quote.ask_quote,
            "quote_size": quote.quote_size,
            "quote_notional": quote.quote_notional,
            "mid": features.mid,
            "spread": features.spread,
            "spread_bps": features.spread_bps,
            "orderbook_imbalance": features.orderbook_imbalance,
            "depth_notional": features.depth_notional,
            "recent_trade_imbalance": features.recent_trade_imbalance,
            "volatility_bps": features.volatility_bps,
            "funding": features.funding,
            "open_interest": features.open_interest,
            "current_inventory": features.current_inventory,
            "current_inventory_notional": features.current_inventory_notional,
            "fair_value": quote.fair_value,
            "quote_width_bps": quote.quote_width_bps,
            "inventory_skew": quote.inventory_skew,
            "inventory_skew_bps": quote.inventory_skew_bps,
            "risk_allowed": int(risk.allowed),
            "risk_reasons_json": json.dumps(risk.reasons, separators=(",", ":")),
            "filled": 0,
            "fill_price": None,
            "fees_rebates_estimate": None,
            "pnl_after_10s": None,
            "pnl_after_30s": None,
            "pnl_after_1m": None,
            "pnl_after_5m": None,
            "max_adverse_excursion": None,
            "max_favorable_excursion": None,
            "cancel_latency_ms": None,
            "order_age_ms": None,
        }
        placeholders = ",".join("?" for _ in QUOTE_DECISION_COLUMNS)
        columns = ",".join(QUOTE_DECISION_COLUMNS)
        self.connection.execute(
            f"INSERT OR REPLACE INTO quote_decisions ({columns}) VALUES ({placeholders})",
            [values[column] for column in QUOTE_DECISION_COLUMNS],
        )
        self.connection.commit()

    def log_fill(self, fill: PaperFill) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO paper_fills (
                fill_id, quote_id, timestamp_ms, coin, side, price, size, notional, fee, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fill.fill_id,
                fill.quote_id,
                fill.timestamp_ms,
                fill.coin,
                fill.side,
                fill.price,
                fill.size,
                fill.notional,
                fill.fee,
                fill.reason,
            ),
        )
        self.connection.execute(
            """
            UPDATE quote_decisions
            SET filled = 1,
                fill_price = ?,
                fees_rebates_estimate = ?,
                order_age_ms = ? - timestamp_ms
            WHERE quote_id = ?
            """,
            (fill.price, fill.fee, fill.timestamp_ms, fill.quote_id),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
