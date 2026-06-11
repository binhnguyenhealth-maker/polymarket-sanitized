from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class Action(str, Enum):
    BUY_YES = "buy_yes"
    BUY_NO = "buy_no"
    HOLD = "hold"
    CLOSE = "close"


class Lane(str, Enum):
    FAST = "fast"
    EVENT = "event"
    SPORT = "sport"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(slots=True)
class Trade:
    timestamp: datetime
    price: float
    size_usd: float
    aggressor: Side


@dataclass(slots=True)
class DetectionSignal:
    name: str
    confidence: float
    detail: str = ""
    direction: int = 0


@dataclass(slots=True)
class RiskAssessment:
    score: float
    level: RiskLevel
    directional_bias: float
    signals: list[DetectionSignal] = field(default_factory=list)


@dataclass(slots=True)
class Forecast:
    source: str
    fair_yes: float
    confidence: float
    rationale: str
    horizon_hours: float


@dataclass(slots=True)
class CostEstimate:
    expected_fee: float
    slippage: float
    safety_margin: float
    total_cost: float
    gross_edge: float
    net_edge: float


@dataclass(slots=True)
class MarketSnapshot:
    market_id: str
    condition_id: str
    token_id: str
    question: str
    slug: str
    outcome: str
    lane: Lane
    yes_price: float
    no_price: float
    best_bid: float
    best_ask: float
    spread: float
    volume_24h: float
    liquidity: float
    hours_to_resolution: float
    hours_since_creation: float = 0.0
    no_token_id: str = ""
    category: str = ""
    source: str = "polymarket"
    neg_risk: bool = False
    neg_risk_event_id: str = ""
    reference_price: float | None = None
    reference_symbol: str | None = None
    best_bid_size: float = 0.0
    best_ask_size: float = 0.0
    microprice: float = 0.0
    order_book_imbalance: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StrategyDecision:
    strategy_name: str
    action: Action
    size_usd: float
    confidence: float
    expected_edge: float
    rationale: str
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)


@dataclass(slots=True)
class ExecutionOverrides:
    entry_aggressiveness: float | None = None
    requote_after_seconds: float | None = None
    cancel_if_gate_invalidated: bool = False
    gate_score: float | None = None
    flow_toxicity_score: float | None = None


@dataclass(slots=True)
class ExecutionIntent:
    market_id: str
    condition_id: str
    token_id: str
    action: Action
    size_usd: float
    confidence: float
    expected_edge: float
    rationale: str
    cost: CostEstimate
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)
    overrides: ExecutionOverrides | None = None


@dataclass(slots=True)
class PositionState:
    market_id: str
    token_id: str
    action: Action
    size_usd: float
    entry_price: float
    opened_at: datetime
    status: str = "open"
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    last_reconciled_at: datetime | None = None
    entry_fee: float = 0.0  # estimated taker fee at entry (from CostEstimate)
    entry_edge: float = 0.0  # expected gross edge captured when the position was opened
    peak_unrealized_pnl: float = 0.0


@dataclass(slots=True)
class ReplayTrade:
    timestamp: datetime
    market_id: str
    question: str
    yes_price: float
    best_bid: float
    best_ask: float
    volume_24h: float
    reference_price: float | None = None
    reference_symbol: str | None = None


@dataclass(slots=True)
class AlphaStudyFoldResult:
    fold_index: int
    calibration_start: datetime
    calibration_end: datetime
    validation_start: datetime
    validation_end: datetime
    test_start: datetime
    test_end: datetime
    trades_considered: int
    trades_taken: int
    win_rate: float
    average_gross_edge: float
    average_net_edge: float
    cumulative_net_edge: float
    p50_compute_ms: float
    p95_compute_ms: float
    passed: bool


@dataclass(slots=True)
class AlphaStudyResult:
    strategy_name: str
    sample_size: int
    trades_considered: int
    trades_taken: int
    win_rate: float
    average_gross_edge: float
    average_net_edge: float
    cumulative_net_edge: float
    p50_compute_ms: float
    p95_compute_ms: float
    latency_budget_ms: int
    reference_symbol: str | None = None
    study_valid: bool = False
    walk_forward_folds: int = 0
    positive_out_of_sample_folds: int = 0
    all_out_of_sample_folds_positive: bool = False
    folds: list[AlphaStudyFoldResult] = field(default_factory=list)
    notes: str = ""


@dataclass(slots=True)
class ExperimentResult:
    strategy_name: str
    lane: Lane
    sample_size: int
    pnl: float
    net_pnl_after_costs: float
    win_rate: float
    max_drawdown: float
    walk_forward_folds: int
    notes: str = ""


@dataclass(slots=True)
class ShadowRunResult:
    snapshots_seen: int
    intents_emitted: int
    positions_opened: int
    positions_closed: int
    realized_pnl: float
    compute_p95_ms: float
    reference_enabled: bool


@dataclass(slots=True)
class EngineResult:
    market: MarketSnapshot
    decision: StrategyDecision
    intent: ExecutionIntent | None
    reference_enabled: bool
    compute_ms: float
    base_decision: StrategyDecision | None = None
