"""Strategy configuration — THE MUTABLE FILE for the agent loop.

The agent modifies this file's parameters. The evaluation harness
(strategy_lab.py) runs the strategy against recorded observations
and reports metrics.

IMPORTANT: generate_signal() receives a sanitized DecisionSnapshot
that contains ONLY information available at signal time. It cannot
access resolution, future prices, or post-entry data.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

_BETA_TOL = 1e-10
_BETA_MAX_ITER = 200
_BETA_TINY = 1e-30


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Return the regularized incomplete beta I(x; a, b)."""
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must be within [0, 1]")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(1.0 - x, b, a)

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _BETA_TINY:
        d = _BETA_TINY
    d = 1.0 / d
    h = d

    for m in range(1, _BETA_MAX_ITER + 1):
        m2 = 2 * m

        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETA_TINY:
            d = _BETA_TINY
        c = 1.0 + aa / c
        if abs(c) < _BETA_TINY:
            c = _BETA_TINY
        d = 1.0 / d
        h *= d * c

        aa = -((a + m) * (qab + m) * x) / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETA_TINY:
            d = _BETA_TINY
        c = 1.0 + aa / c
        if abs(c) < _BETA_TINY:
            c = _BETA_TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _BETA_TOL:
            break

    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - log_beta) / a
    return min(max(front * h, 0.0), 1.0)


def _t_cdf(z: float, df: float) -> float:
    """Return the Student-t CDF for z with df degrees of freedom."""
    if df <= 0:
        raise ValueError("df must be positive")
    if z == 0.0:
        return 0.5
    x = df / (df + z * z)
    beta = _regularized_incomplete_beta(x, df / 2.0, 0.5)
    if z > 0.0:
        return 1.0 - 0.5 * beta
    return 0.5 * beta


def _estimate_df(excess_kurtosis: float, default: float = 5.0) -> float:
    """Estimate Student-t degrees of freedom from excess kurtosis."""
    if not math.isfinite(excess_kurtosis):
        return default
    if excess_kurtosis <= 0.0:
        return 100.0
    return max(4.01, 6.0 / excess_kurtosis + 4.0)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


# Momentum signal edge calibration.
# Recalibrated from full backtest (3,278 windows, walk-forward validated).
# Control dead zone is 3 bps, challengers vary. All buckets included.
_MOMENTUM_EDGE_TABLE: list[tuple[float, float]] = [
    (3.0, 0.05),   # 3-5 bps: marginal edge (backtest 54.8% WR, n=42)
    (5.0, 0.15),   # 5-8 bps: moderate (backtest 65.0% WR, n=20)
    (8.0, 0.20),   # 8-15 bps: real edge (backtest 69.9% WR, n=146)
    (15.0, 0.32),  # 15+ bps: strong edge (backtest 81.8% WR, n=203)
]

# Calibrated win rates per move bucket on T1-CLEAN subset.
# Previous table (2026-04-16, n=472) was fit on journal data that later
# proved 16.34% T1-contaminated (Codex T1 triage — v1 recorder pushed
# flat windows to UP, inflating BUY_YES WRs by ~$337 total). Current
# table is recalibrated on n=337 bucketed trades from 640 T1-clean
# rows (results/phase2_calibration_analysis_rebuild_2026-04-21.md).
# Values below are the Wilson 95% CI lower bound (conservative).
#
# 2026-04-21 rebuild — wave1-1 commit 35c3d3d:
#   bucket     n    wins  WR       CI low   CI high   prev   delta
#   [3, 5)    57    24    42.11%   30.19%   55.02%    0.39   -0.09
#   [5, 8)    62    24    38.71%   27.58%   51.15%    0.45   -0.17
#   [8, 15)   94    62    65.96%   55.92%   74.74%    0.60   -0.04
#   [15, ∞)  124    84    67.74%   59.09%   75.33%    0.73   -0.14
#
# Direction of change: LOWER (more conservative). T1 drift inflated
# accuracy estimates; the EV filter was letting marginal trades
# through that should have been rejected.
#
# USAGE: This direction-agnostic table is retained as the fallback
# for _momentum_accuracy(direction=None). For live deployment, the
# direction-split tables below (pre-reg E6, commit 39f490b +
# a97ea7c) take precedence when the caller passes direction.
_MOMENTUM_ACC_TABLE: list[tuple[float, float]] = [
    (3.0, 0.30),    # 3-5 bps:  24/57  = 42.11%, CI [30.19%, 55.02%]
    (5.0, 0.28),    # 5-8 bps:  24/62  = 38.71%, CI [27.58%, 51.15%]
    (8.0, 0.56),    # 8-15 bps: 62/94  = 65.96%, CI [55.92%, 74.74%]
    (15.0, 0.59),   # 15+ bps:  84/124 = 67.74%, CI [59.09%, 75.33%]
]

# Direction-split tables — pre-reg E6 (commit 39f490b locked, a97ea7c
# second-round revision, see coordination/claude_E6_direction_split_
# accuracy_pre_reg_2026-04-21.md).
#
# Evidence: T1-clean subset n=337 bucketed shows CI-separated
# direction asymmetry in low-magnitude buckets. BUY_NO [3,5) WR
# 32.26% (CI [18.57%, 49.86%]) vs BUY_YES [3,5) WR 53.85%
# (CI [35.46%, 71.24%]) — 21.6pp gap. Consistent with intraday UP
# drift in crypto: when momentum is weak, UP has a bias; when
# momentum is strong, direction IS the signal (symmetric).
#
# Wilson 95% CI lower bounds, per cell:
#
# BUY_YES:
#   [3, 5)    26    14    53.85%   35.46%   71.24%
#   [5, 8)    20    10    50.00%   29.93%   70.07%
#   [8, 15)   47    31    65.96%   51.67%   77.83%
#   [15, ∞)   54    36    66.67%   53.36%   77.76%
#
# BUY_NO:
#   [3, 5)    31    10    32.26%   18.57%   49.86%
#   [5, 8)    42    14    33.33%   21.01%   48.45%
#   [8, 15)   47    31    65.96%   51.67%   77.83%
#   [15, ∞)   70    48    68.57%   56.97%   78.24%
#
# Diagnostic-only per CLAUDE.md §A.6 (all cells n<500). Forward
# holdout from 2026-04-21T16:53:07Z. Evaluate at n>=100 BUY_NO
# bucketed fills per pre-reg §11.
_MOMENTUM_ACC_TABLE_YES: list[tuple[float, float]] = [
    (3.0, 0.35),    # 3-5 bps:  14/26 = 53.85%, CI [35.46%, 71.24%]
    (5.0, 0.30),    # 5-8 bps:  10/20 = 50.00%, CI [29.93%, 70.07%]
    (8.0, 0.52),    # 8-15 bps: 31/47 = 65.96%, CI [51.67%, 77.83%]
    (15.0, 0.53),   # 15+ bps:  36/54 = 66.67%, CI [53.36%, 77.76%]
]

_MOMENTUM_ACC_TABLE_NO: list[tuple[float, float]] = [
    (3.0, 0.19),    # 3-5 bps:  10/31 = 32.26%, CI [18.57%, 49.86%]
    (5.0, 0.21),    # 5-8 bps:  14/42 = 33.33%, CI [21.01%, 48.45%]
    (8.0, 0.52),    # 8-15 bps: 31/47 = 65.96%, CI [51.67%, 77.83%]
    (15.0, 0.57),   # 15+ bps:  48/70 = 68.57%, CI [56.97%, 78.24%]
]

# Per-asset accuracy multiplier — T1-clean subset (n=337 bucketed).
# Previous values (sol=1.22, bnb=0.77) were fit on T1-contaminated
# data. On clean data only SOL retains stat-sig deviation from
# overall WR (70.73% vs 57.57% overall, z=+2.77). BNB's apparent
# under-performance (42.31%) is within noise on n=26 clean rows
# (z=-1.64, not stat-sig at 95%), so it reverts to 1.00.
_ASSET_ACC_MULTIPLIER: dict[str, float] = {
    "sol": 1.23,    # 70.73% / 57.57% overall = 1.23x (n=82, z=+2.77)
    # bnb, btc, eth, doge, xrp: within noise on clean data, no adjustment
}

# Time-of-day UP bias (UTC hour → UP rate from 8,158 observations).
# Hours with strong bias (>10pp from 50%) can boost or penalize signals.
# Positive = UP-biased, negative = DOWN-biased.
_HOUR_UP_BIAS: dict[int, float] = {
    0: -0.07,   # 42.8% UP
    3: -0.10,   # 39.7% UP
    5: +0.10,   # 59.5% UP
    7: +0.18,   # 68.2% UP
    8: +0.11,   # 61.0% UP
    13: -0.16,  # 34.0% UP
    14: -0.24,  # 26.5% UP — strongest DOWN hour
    15: +0.23,  # 72.9% UP
    19: +0.22,  # 71.7% UP
    21: +0.29,  # 78.7% UP — strongest UP hour
    22: +0.24,  # 74.2% UP
}

# Assets ranked by momentum accuracy — from 472 resolved paper trades (2026-04-16).
# Previous values were from 3,278-window backtest which over-estimated all assets
# (e.g. SOL backtest 76.3% vs live 70.0%). These are actual live paper WRs.
# NOTE: Not used by _momentum_accuracy(); kept for reference and position sizer.
_ASSET_MOMENTUM_ACC: dict[str, float] = {
    "sol":  0.700,   # 77/110, CI [60.9%, 77.8%]
    "xrp":  0.571,   # 48/84,  CI [46.5%, 67.2%]
    "btc":  0.538,   # 56/104, CI [44.3%, 63.1%]
    "eth":  0.535,   # 54/101, CI [43.8%, 62.9%]
    "doge": 0.513,   # 20/39,  CI [36.2%, 66.1%]
    "bnb":  0.441,   # 15/34,  CI [28.9%, 60.5%]
}


@dataclass(frozen=True)
class Signal:
    """Output of the signal function."""
    direction: str  # "BUY_YES", "BUY_NO", or "PASS"
    edge: float     # estimated edge (distance from 0.50)
    confidence: float  # 0.0 to 1.0
    # Task E1 (2026-04-17) finding — taker-side entries on Polymarket 5m
    # crypto UpDown FAIL all 3 of 4 promotion criteria (CPCV + DSR +
    # block-bootstrap + red_flags) because the ~5.5c round-trip cost
    # stack (1.56% fee + 1-2c half-spread + 2c slippage) exceeds any
    # measured signal edge on the clean OOS dataset (binance_windows,
    # Feb24-Apr15, n=88,128). Pre-reg commit f43bd98. Output:
    # results/2026-04-17-task-E1-output.md. The default fill_mode
    # stays "taker" here ONLY because existing tests pin it and
    # existing taker lanes live in challenger_strategies.py (out of
    # scope for this task); prefer passing fill_mode="maker"
    # explicitly in NEW lanes.
    fill_mode: str = "taker"  # "taker" (immediate fill at ask/bid) or "maker" (post limit, wait)
    estimated_accuracy: float | None = None  # calibrated win rate for EV filter
    regime_sizing_mult: float = 1.0  # regime router sizing multiplier (0.5-1.0)


class BiasTracker:
    """Tracks rolling UP resolution rate from paper trade results."""

    def __init__(self) -> None:
        self.resolutions: list[tuple[str, str]] = []  # (asset, "UP"/"DOWN")

    def add(self, asset: str, resolution: str) -> None:
        if resolution in ("UP", "DOWN"):
            self.resolutions.append((asset, resolution))

    def rolling_bias(self, lookback: int = 200) -> float:
        recent = self.resolutions[-lookback:]
        if not recent:
            return 0.50
        return sum(1 for _, r in recent if r == "UP") / len(recent)

    def asset_bias(self, asset: str, lookback: int = 200) -> float:
        asset_res = [(a, r) for a, r in self.resolutions if a == asset][-lookback:]
        if not asset_res:
            return 0.50
        return sum(1 for _, r in asset_res if r == "UP") / len(asset_res)

    def total_count(self) -> int:
        return len(self.resolutions)

    def asset_count(self, asset: str) -> int:
        return sum(1 for a, _ in self.resolutions if a == asset)


@dataclass(frozen=True)
class DecisionSnapshot:
    """Sanitized data bundle — ONLY entry-time-available information.

    The eval harness constructs this from the raw observation.
    The strategy function CANNOT access the raw observation.
    """
    # Window metadata
    asset: str                          # "btc", "eth", "sol", ...
    duration_minutes: int               # 5, 15, or 1440
    window_start_ms: int                # scheduled window start (not first tick)

    # Binance price data (truncated to entry time)
    px_open: float                      # first Binance price in window
    px_at_entry: float                  # Binance price at entry_time_s
    n_binance_ticks_to_entry: int       # tick count up to entry
    realized_vol_to_entry: float        # 5s realized vol from window start to entry

    # Polymarket data at entry time
    poly_bid_at_entry: float | None     # best bid at entry_time_s
    poly_ask_at_entry: float | None     # best ask at entry_time_s
    poly_spread_cents: float | None     # spread in cents at entry

    # Chainlink (only open — close is future information)
    chainlink_open: float | None        # first Chainlink price in window

    # Derived
    entry_time_s: int                   # seconds into window for this snapshot
    excess_kurtosis_to_entry: float | None = None
    ewma_vol_to_entry: float | None = None
    poly_mid_at_entry: float | None = None
    bid_depth_at_entry: float | None = None
    ask_depth_at_entry: float | None = None
    depth_imbalance_at_entry: float | None = None
    px_high_to_entry: float | None = None
    px_low_to_entry: float | None = None
    px_range_bps_to_entry: float | None = None
    range_position_at_entry: float | None = None
    rsi_at_entry: float | None = None
    rsi_at_midpoint: float | None = None

    # Full orderbook features (live only — None in backtest)
    book_bid_value: float | None = None       # total $ resting on bid side
    book_ask_value: float | None = None       # total $ resting on ask side
    book_imbalance_ratio: float | None = None # (bid_val - ask_val) / (bid_val + ask_val), range [-1, 1]
    book_weighted_mid: float | None = None    # size-weighted midpoint
    book_n_bid_levels: int | None = None      # number of price levels on bid side
    book_n_ask_levels: int | None = None      # number of price levels on ask side
    book_whale_bid: float | None = None       # largest single bid size (shares)
    book_whale_ask: float | None = None       # largest single ask size (shares)

    # Orderflow (Phase 2 — None until recorder captures is_buyer_maker)
    taker_buy_vol: float | None = None     # sum of (price * qty) for buy-initiated ticks
    taker_sell_vol: float | None = None    # sum of (price * qty) for sell-initiated ticks

    # Spread dynamics (None until sufficient poly ticks in window)
    spread_at_open: float | None = None
    spread_compression_rate: float | None = None

    # Derivatives data (live only — populated by DerivativesDataFetcher)
    funding_rate: float | None = None             # Binance perp funding rate
    open_interest_usd: float | None = None        # Binance perp OI in USD
    oi_delta_5m_pct: float | None = None          # OI change % over last 5min
    taker_buy_sell_ratio: float | None = None     # Binance futures taker aggression
    global_long_ratio: float | None = None        # % of retail accounts long
    top_trader_position_long_ratio: float | None = None  # % of smart money $ long
    coinbase_premium_bps: float | None = None     # Coinbase-Binance price spread
    kraken_premium_bps: float | None = None       # Kraken-Binance price spread
    liq_long_volume_5m: float | None = None       # $ liquidated long in last 5min
    liq_short_volume_5m: float | None = None      # $ liquidated short in last 5min
    fear_greed_index: int | None = None           # 0-100, daily

    # Polymarket native trade flow (from CLOB WebSocket last_trade_price events)
    poly_trades_per_min: float | None = None       # Polymarket trade rate (trades/minute)
    poly_avg_trade_size: float | None = None       # average trade size in USDC
    poly_buy_sell_imbalance: float | None = None   # (buy_vol - sell_vol) / total_vol, range [-1, 1]
    poly_whale_buy_vol: float | None = None        # large trade (>5x median) buy volume in USDC
    poly_whale_sell_vol: float | None = None       # large trade (>5x median) sell volume in USDC
    poly_last_trade_price: float | None = None     # most recent Polymarket trade price

    # --- 10 Advanced Signal Fields ---
    futures_basis_bps: float | None = None       # (mark - index) / index * 10000
    cross_asset_breadth: int | None = None       # count of 6 assets with +ve momentum (0-6)
    vpin: float | None = None                    # Volume-Sync Prob of Informed Trading (0-1)
    spread_velocity_cps: float | None = None     # spread trend slope (cents/second)
    vwap_deviation_bps: float | None = None      # (price - vwap) / vwap * 10000
    deribit_dvol: float | None = None            # BTC/ETH implied vol index
    deribit_put_call_skew: float | None = None   # 25-delta risk reversal
    ibit_gex: float | None = None                # IBIT gamma exposure (notional $)
    liq_proximity_pct: float | None = None       # distance to nearest liq cluster %
    mempool_tx_count: int | None = None          # unconfirmed BTC transactions
    mempool_fee_rate: float | None = None        # fastest fee rate sat/vB
    oi_acceleration: float | None = None         # OI second derivative (pct)
    deribit_term_slope: float | None = None        # ATM IV term structure slope (IV pts/day)
    deribit_max_pain_strike: float | None = None   # Nearest-expiry max pain strike price
    deribit_max_pain_dist_pct: float | None = None # Distance from current price to max pain (%)
    deribit_skew_accel: float | None = None        # Rate of change of put/call skew (per minute)
    deribit_call_wall_dist_pct: float | None = None   # Distance to nearest high-OI call wall (%)
    deribit_put_wall_dist_pct: float | None = None    # Distance to nearest high-OI put wall (%)
    deribit_wall_asymmetry: float | None = None       # Relative upside/downside room from OI walls
    deribit_dvol_zscore: float | None = None          # Rolling z-score of Deribit DVOL
    deribit_term_slope_zscore: float | None = None    # Rolling z-score of term structure slope
    deribit_skew_zscore: float | None = None          # Rolling z-score of put/call skew
    deribit_last_update_ts: float | None = None       # Epoch seconds of latest Deribit update


@dataclass
class StrategyConfig:
    """Tunable strategy parameters.

    The agent modifies these values. The generate_signal() method
    can also be rewritten, but it ONLY receives a DecisionSnapshot.
    """
    # --- Timing (defaults for 5m windows) ---
    entry_time_s: int = 120             # seconds into window to read signal (120s = 72% acc vs 60s = 67%)
    flatten_time_s: int = 270           # seconds into window to flatten

    # --- Duration-specific overrides ---
    # Entry at ~20% of window, flatten at ~90%. Keyed by duration_minutes.
    # If a duration isn't listed, uses the defaults above.
    duration_overrides: dict[int, dict[str, int | float]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.duration_overrides is None:
            self.duration_overrides = {
                5:    {"entry_time_s": 120,  "flatten_time_s": 270},
                15:   {"entry_time_s": 360,  "flatten_time_s": 810},
                60:   {"entry_time_s": 720,  "flatten_time_s": 3240},  # 1h: entry at 12min, flatten at 54min
                1440: {"entry_time_s": 3600, "flatten_time_s": 82800},
            }

    def get_entry_time(self, duration_minutes: int) -> int:
        ov = (self.duration_overrides or {}).get(duration_minutes)
        return int(ov["entry_time_s"]) if ov and "entry_time_s" in ov else self.entry_time_s

    def get_flatten_time(self, duration_minutes: int) -> int:
        ov = (self.duration_overrides or {}).get(duration_minutes)
        return int(ov["flatten_time_s"]) if ov and "flatten_time_s" in ov else self.flatten_time_s

    # --- Thresholds ---
    min_edge: float = 0.02              # legacy fallback (used if asymmetric not set)
    min_edge_yes: float = 0.015         # lower bar for BUY_YES (with the UP bias)
    min_edge_no: float = 0.04           # higher bar for BUY_NO (against the UP bias)
    half_spread: float = 0.03           # our quote half-spread
    max_market_spread_c: float = 3.0    # P1: tightened from 5.0 — <2c stat-sig profitable, 3-5c marginal, >5c loses
    min_entry_price: float | None = 0.50  # live fills below $0.50 were consistently loss-making
    max_entry_price: float | None = 0.55  # P1: tightened from 0.80 — $0.55-0.70 zone is structurally unprofitable
    max_entry_price_yes: float | None = 0.50  # P1: BUY_YES asymmetry — YES fills above $0.50 lose money
    max_no_fill_price: float | None = None  # P2 plumbing: per-lane BUY_NO cap (None = use max_entry_price)
    max_spread_at_create_c: float | None = None
    min_signal_edge: float = 0.05              # Widened from 0.20→0.10→0.05 for faster data collection; strict 0.20 threshold shadow-tagged via passes_strict_filter
    min_confidence_5m: float | None = None
    min_signal_confidence: float | None = None  # minimum confidence for any duration

    # --- Early limit ladder (OCA) ---
    # Place OCA limit orders at window discovery for discounted fills.
    #
    # 2026-04-17 (Task E2 RETIRE): Pre-registered CPCV+holdout evaluation of
    # a disciplined maker-edge strategy on binance_windows Feb24→Apr15 shows:
    #   - Cost-adj IC CI straddles zero on holdout (criterion 1 FAIL)
    #   - red_flags (decay + fat-tailed losses) fire on holdout (criterion 4 FAIL)
    # Pre-reg commit: e0fb5c7
    # Holdout report: data/research/task_e2_holdout_report.json
    # Verdict: NO-MAKER-EDGE (RETIRED)
    #
    # Setting `early_limit_enabled = False` as hard-disable (belt + suspenders
    # with the prior `early_limit_ab_pct = 0.0` from commit e167251).
    #
    # Historical note: 2026-04-17 OCA paired-audit reported +$0.195/share after
    # selection controls (CI [+$0.043, +$0.350]). That audit was on n=94 live
    # trades and mis-specified the fill-probability model. Task E2 corrects
    # with 140 pre-registered CPCV evaluations × holdout; the apparent
    # in-sample edge does not survive OOS IC testing or red-flag checks.
    early_limit_enabled: bool = False             # Disabled — Task E2 RETIRE (2026-04-17)
    early_limit_discounts_c: tuple = (3, 6, 10)   # Discount levels in cents from opening mid
    early_limit_timeout_s: int = 90               # Reduced 240→90 after per-slug parallel lookup + pre-schedule landed
    early_limit_min_momentum_bps: float = 2.0     # Minimum Binance momentum to pick a direction
    # Randomized A/B harness: only a random subset of windows get OCA; the rest
    # get taker-only entry. Default 100.0 = always-on (no randomization, current
    # behavior). Set to e.g. 50.0 to run a proper causal A/B trial where each
    # window is assigned deterministically by slug hash — enables clean matched
    # -pair comparison (same-day, same-asset windows, randomized treatment)
    # without needing to reconstruct the counterfactual. See
    # `coordination/phase2_paired_oca_analysis_spec.md` §"gold standard".
    early_limit_ab_pct: float = 0.0

    # --- Bias correction ---
    # Shifts the signal midpoint from 0.50 to the observed UP resolution rate.
    # Improvement 2: rolling bias activates after bias_min_trades resolved.
    # Improvement 3: per-asset bias activates after bias_min_trades_per_asset.
    bias_correction_enabled: bool = True
    bias_default: float = 0.50          # midpoint before enough data
    bias_min_trades: int = 50           # trades needed for rolling bias
    bias_min_trades_per_asset: int = 200  # trades per asset for per-asset bias
    bias_lookback: int = 200            # max recent trades for rolling window
    bias_floor: float = 0.40            # clamp: never shift below this
    bias_ceiling: float = 0.70          # clamp: never shift above this

    # --- Model ---
    vol_floor: float = 0.001            # minimum realized vol estimate
    use_t_distribution: bool = True
    t_df_default: float = 5.0
    t_df_from_kurtosis: bool = False
    use_ewma_vol: bool = False
    ewma_lambda: float = 0.94
    use_hurst_scaling: bool = False
    hurst_exponent: float = 0.50

    # --- Risk ---
    max_loss_per_window: float = 0.50   # max dollar loss per window

    # --- Asset filter ---
    # Empty tuple = trade all discovered assets.
    # Set to e.g. ("btc", "bnb") to restrict.
    asset_allowlist: tuple[str, ...] = ()
    # Assets to never trade. BNB: 14.7% WR, -$39 across 68 trades.
    asset_blocklist: tuple[str, ...] = ("eth",)  # P1: ETH blocked — worst momentum WR, 0% DOWN at extremes
    # (asset, duration_minutes) combos to block. BTC-5m: 16.9% WR, -$61 on 65 trades.
    asset_duration_blocklist: tuple[tuple[str, int], ...] = ()  # cleared: didn't survive dedup analysis

    # --- Direction filter (evidence-based, 2026-04-22) ---
    # Universal BUY_YES blocklist was WRONG. Per edge_pockets_search
    # (results/edge_pockets_2026-04-22.md) on T1-clean n=640:
    #   - sol|BUY_YES: n=66, WR 66.7% [54.7%, 76.8%], pps +$0.089, +$19.80 total
    #   - Non-SOL BUY_YES: negative in every asset (btc, eth, xrp, doge, bnb)
    # SOL is the exception. Blocklist is now per-asset.
    #
    # Keep `direction_blocklist` empty at the class level (legacy escape
    # hatch for tests that want universal block via explicit override).
    # Real gate is `buy_yes_asset_allowlist` below.
    direction_blocklist: frozenset[str] = frozenset()

    # BUY_YES is allowed ONLY on assets in this set. Empty = block all BUY_YES.
    # Frozenset({"sol"}) = SOL-only (current evidence-based default).
    # To re-open to all assets (pre-blocklist behavior), use
    # `frozenset({"btc","eth","sol","xrp","doge","bnb"})`.
    # Evidence source: results/edge_pockets_2026-04-22.md winner table.
    buy_yes_asset_allowlist: frozenset[str] = frozenset({"sol"})

    # --- Spread randomization ---
    # Draw half_spread from this set per window to collect fill-rate data
    # across spread widths. Set to empty tuple to use fixed half_spread.
    spread_exploration: tuple[float, ...] = (0.02, 0.03, 0.04, 0.05)

    # --- Cheap-side auto-flip ---
    # When natural momentum direction fails EV at current book prices,
    # check if the opposite side has positive EV. Exploits market
    # overconfidence: if our model says 70% UP but market prices YES at
    # $0.85, then NO is underpriced at $0.17 (we think 30% DOWN,
    # market implies only 15%).
    auto_flip_to_cheap_side: bool = False  # live data: net -$81 across all observed flip trades
    min_flip_ev: float = 0.05  # minimum EV margin for flip trades (filters marginal flips)
    min_flip_accuracy: float = 0.25  # reject flips where model gives cheap side <25% chance
    min_flip_depth_imbalance: float = -999.0  # effectively disabled: no significance on deduped data

    # --- Binary spread scaling ---
    use_binary_spread: bool = False
    binary_spread_s_min: float = 0.01
    binary_spread_c1: float = 0.08

    def compute_midpoint(self, asset: str, bias_tracker: "BiasTracker | None" = None) -> float:
        """Compute effective signal midpoint with bias correction."""
        if not self.bias_correction_enabled or bias_tracker is None:
            return self.bias_default

        # Improvement 3: per-asset bias (most specific)
        if bias_tracker.asset_count(asset) >= self.bias_min_trades_per_asset:
            raw = bias_tracker.asset_bias(asset, self.bias_lookback)
            return max(self.bias_floor, min(raw, self.bias_ceiling))

        # Improvement 2: rolling bias (less specific)
        if bias_tracker.total_count() >= self.bias_min_trades:
            raw = bias_tracker.rolling_bias(self.bias_lookback)
            return max(self.bias_floor, min(raw, self.bias_ceiling))

        return self.bias_default

    @staticmethod
    def _book_mid(snap: DecisionSnapshot) -> float | None:
        if snap.poly_mid_at_entry is not None:
            return snap.poly_mid_at_entry
        if snap.poly_bid_at_entry is None or snap.poly_ask_at_entry is None:
            return None
        return round((snap.poly_bid_at_entry + snap.poly_ask_at_entry) / 2.0, 4)

    # --- Momentum dead zone (bps) ---
    # Walk-forward validated: dz=2 gives $1.03/trade OOS (vs $0.95 at dz=3)
    # on 4,415-window dataset. All values 1-3 hold OOS.
    momentum_dead_zone_bps: float = 2.0

    # --- Depth contrarian: DISABLED (backtest used window-avg depth, live
    # uses point-in-time; correlation=0.178; 78.8% accuracy was fake) ---

    @staticmethod
    def _momentum_edge(abs_move_bps: float) -> float:
        """Look up calibrated edge from the momentum edge table."""
        edge = 0.0
        for threshold, e in _MOMENTUM_EDGE_TABLE:
            if abs_move_bps >= threshold:
                edge = e
        return edge

    @staticmethod
    def _momentum_accuracy(
        abs_move_bps: float,
        asset: str | None = None,
        direction: str | None = None,
    ) -> float:
        """Look up calibrated win rate from the momentum accuracy table.

        When ``direction`` is "BUY_YES" or "BUY_NO", dispatches to the
        direction-split tables (pre-reg E6). When ``direction`` is
        None or any other value, falls back to the direction-agnostic
        table for backward compatibility with older callers/tests.

        Applies per-asset multiplier when ``asset`` is provided and
        the asset has a statistically significant deviation from the
        overall mean accuracy (see ``_ASSET_ACC_MULTIPLIER``). The
        multiplier is applied AFTER direction dispatch, so SOL's
        1.23x boost scales both direction-split and direction-agnostic
        values identically.
        """
        if direction == "BUY_YES":
            table: list[tuple[float, float]] = _MOMENTUM_ACC_TABLE_YES
        elif direction == "BUY_NO":
            table = _MOMENTUM_ACC_TABLE_NO
        else:
            table = _MOMENTUM_ACC_TABLE
        acc = 0.50
        for threshold, a in table:
            if abs_move_bps >= threshold:
                acc = a
        if asset is not None:
            mult = _ASSET_ACC_MULTIPLIER.get(asset, 1.0)
            acc = _clamp(acc * mult, 0.01, 0.99)
        return round(acc, 4)

    def _maybe_flip_to_cheap_side(
        self,
        signal: "Signal",
        snap: DecisionSnapshot,
    ) -> "Signal":
        """When natural direction is -EV at current prices, flip to cheap side.

        Exploits market overconfidence: if our model says 70% UP but the
        market prices YES at $0.85, then NO is underpriced at ~$0.17
        (we think 30% DOWN, market implies only 15%).

        Returns the original signal if no flip is needed/possible.
        """
        if not self.auto_flip_to_cheap_side:
            return signal
        if signal.direction == "PASS" or signal.estimated_accuracy is None:
            return signal
        if snap.poly_ask_at_entry is None or snap.poly_bid_at_entry is None:
            return signal
        if snap.poly_ask_at_entry <= 0 or snap.poly_bid_at_entry <= 0:
            return signal

        # Compute fill prices for both sides (taker fills)
        if signal.direction == "BUY_YES":
            natural_fill = snap.poly_ask_at_entry
            flip_fill = round(1.0 - snap.poly_bid_at_entry, 4)
        else:
            natural_fill = round(1.0 - snap.poly_bid_at_entry, 4)
            flip_fill = snap.poly_ask_at_entry

        if natural_fill <= 0 or natural_fill >= 1.0:
            return signal

        # Check if natural direction has positive EV
        natural_ev = signal.estimated_accuracy - natural_fill
        if natural_ev >= 0:
            return signal  # natural is +EV, no need to flip

        # Natural is -EV. Check if flip has +EV.
        if flip_fill <= 0 or flip_fill >= 1.0:
            return signal

        flip_acc = round(1.0 - signal.estimated_accuracy, 4)
        if flip_acc < self.min_flip_accuracy:
            return signal  # model barely disagrees with market, not enough edge
        flip_ev = flip_acc - flip_fill
        if flip_ev < self.min_flip_ev:
            return signal  # flip EV too thin, pass

        # Orderbook confirmation gate: only flip when the book supports the flip direction.
        # Prefer full book imbalance (book_imbalance_ratio) when available (live),
        # fall back to top-of-book depth imbalance (backtest).
        book_imb = snap.book_imbalance_ratio  # full book, live only
        depth_imb = snap.depth_imbalance_at_entry  # top-of-book fallback
        effective_imb = book_imb if book_imb is not None else depth_imb

        if effective_imb is not None:
            # Flip to BUY_NO (expecting DOWN) needs ask-heavy book (imb < 0 means more sellers)
            # Flip to BUY_YES (expecting UP) needs bid-heavy book (imb > 0 means more buyers)
            flip_dir_temp = "BUY_NO" if signal.direction == "BUY_YES" else "BUY_YES"
            if flip_dir_temp == "BUY_NO" and effective_imb > 0.10:
                return signal  # book is bid-heavy = bullish, don't bet DOWN
            if flip_dir_temp == "BUY_YES" and effective_imb < -0.10:
                return signal  # book is ask-heavy = bearish, don't bet UP

        # Flip has positive EV + orderbook support — trade the cheap side
        flip_dir = "BUY_NO" if signal.direction == "BUY_YES" else "BUY_YES"
        return Signal(
            direction=flip_dir,
            edge=round(flip_ev, 4),
            confidence=round(signal.confidence * 0.5, 4),
            fill_mode=signal.fill_mode,
            estimated_accuracy=flip_acc,
        )

    def _generate_momentum_signal(
        self,
        snap: DecisionSnapshot,
        bias_tracker: "BiasTracker | None" = None,
    ) -> Signal:
        """Follow the early Binance move. Data says momentum >> reversion.

        Backtested on 8,104 observations: 72.1% at 120s entry.
        Stripped of overfit features (hour bias, asset filter) per audit.
        """
        if snap.px_open <= 0.0:
            return Signal("PASS", 0.0, 0.0)

        move_bps = (snap.px_at_entry - snap.px_open) / snap.px_open * 10000.0

        if abs(move_bps) < self.momentum_dead_zone_bps:
            return Signal("PASS", 0.0, 0.0)

        direction = "BUY_YES" if move_bps > 0 else "BUY_NO"

        # FIX 1: Kill BUY_NO when poly_mid > 0.70 (data: 8.9% WR on 191 trades, -$33)
        # The market is right that UP is likely. Momentum says "Binance dipped" but
        # the Poly market correctly prices 70-85% UP probability.
        if direction == "BUY_NO" and snap.poly_mid_at_entry is not None and snap.poly_mid_at_entry > 0.70:
            return Signal("PASS", 0.0, 0.0)
        # Symmetric: kill BUY_YES when poly_mid < 0.30 (market says DOWN is likely)
        if direction == "BUY_YES" and snap.poly_mid_at_entry is not None and snap.poly_mid_at_entry < 0.30:
            return Signal("PASS", 0.0, 0.0)

        # FIX 2: Kill trades with high kurtosis (data: kurtosis>=5 → 26% WR, 148 trades, -$26)
        # High kurtosis = fat tails = chaotic price path = unpredictable
        if snap.excess_kurtosis_to_entry is not None and snap.excess_kurtosis_to_entry >= 5.0:
            return Signal("PASS", 0.0, 0.0)

        edge = self._momentum_edge(abs(move_bps))
        accuracy = self._momentum_accuracy(abs(move_bps), asset=snap.asset, direction=direction)
        confidence = min(abs(move_bps) / 15.0, 1.0)

        signal = Signal(direction, edge, confidence, estimated_accuracy=accuracy)
        return self._maybe_flip_to_cheap_side(signal, snap)

    # Hours to block globally (data-driven: hour 02 UTC = 0W/5L, -$227)
    global_hour_blocklist: tuple[int, ...] = (2,)

    def _is_blocked_hour(self, snap: DecisionSnapshot) -> bool:
        """Check if current window is in a blocked hour."""
        if not self.global_hour_blocklist:
            return False
        ws_ms = getattr(snap, "window_start_ms", None)
        if ws_ms is None:
            return False
        from datetime import datetime, timezone
        hour = datetime.fromtimestamp(ws_ms / 1000, tz=timezone.utc).hour
        return hour in self.global_hour_blocklist

    def generate_all_signals(
        self, snap: DecisionSnapshot, bias_tracker: "BiasTracker | None" = None,
    ) -> dict[str, Signal]:
        """Single momentum model only. Depth/combo removed per audit
        (depth used future data, combo was survivorship bias)."""
        if snap.duration_minutes == 15:
            return {"momentum": Signal("PASS", 0.0, 0.0)}
        if self._is_blocked_hour(snap):
            return {"momentum": Signal("PASS", 0.0, 0.0)}
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return {"momentum": Signal("PASS", 0.0, 0.0)}

        return {
            "momentum": self._generate_momentum_signal(snap, bias_tracker),
        }

    def generate_signal(
        self, snap: DecisionSnapshot, bias_tracker: "BiasTracker | None" = None,
    ) -> Signal:
        """Single signal path — momentum only."""
        if snap.duration_minutes == 15:
            return Signal("PASS", 0.0, 0.0)
        if self._is_blocked_hour(snap):
            return Signal("PASS", 0.0, 0.0)
        if snap.poly_spread_cents is not None and snap.poly_spread_cents > self.max_market_spread_c:
            return Signal("PASS", 0.0, 0.0)
        return self._generate_momentum_signal(snap, bias_tracker)


class BaselineConfig(StrategyConfig):
    """Frozen baseline — replicates current dashboard hardcoded params.

    NEVER modify this class. It exists only for A/B comparison.
    """
    def __init__(self) -> None:
        super().__init__(
            entry_time_s=60,
            flatten_time_s=270,
            min_edge=0.02,
            half_spread=0.03,
            max_market_spread_c=50.0,
            momentum_dead_zone_bps=8.0,
            vol_floor=0.001,
            max_loss_per_window=0.50,
        )
