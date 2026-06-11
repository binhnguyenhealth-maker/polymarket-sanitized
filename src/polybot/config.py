from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from dotenv import load_dotenv

from polybot.domain import Lane


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    return float(raw)


def _get_float_or_none(name: str, default: float | None = None) -> float | None:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    return int(raw)


@dataclass(slots=True)
class Settings:
    strategy_name: str = "spike_fade"
    bankroll_usd: float = 0.0
    max_trade_size: float = 20.0
    safety_margin_bps: float = 5.0
    slippage_spread_factor: float = 0.5

    spread_capture_enabled: bool = False
    spread_capture_min_spread: float = 0.02
    spread_capture_max_spread: float = 0.10
    spread_capture_vpin_veto: float = 0.60
    spread_capture_imbalance_max: float = 0.50
    spread_capture_max_position_usd: float = 25.0
    spread_capture_base_size_usd: float = 10.0
    spread_capture_exit_edge: float = 0.02
    exit_edge_fraction: float = 0.40
    inventory_skew_factor: float = 0.5
    max_open_positions: int = 3
    max_daily_loss_usd: float = 10.0

    maker_requote_threshold: float = 0.005
    maker_fee_buffer_bps: float = 0.0
    maker_price_improvement_ticks: float = 0.01
    maker_depth_size_enabled: bool = True
    maker_depth_thin_threshold: float = 200.0
    maker_depth_deep_threshold: float = 5000.0
    maker_depth_thin_multiplier: float = 1.5
    maker_depth_deep_multiplier: float = 0.5
    maker_no_fill_escalation_enabled: bool = True
    fill_predictor_enabled: bool = True
    adaptive_spread_enabled: bool = True
    vpin_spread_scale: float = 0.0

    amm_spread: float = 0.01
    amm_depth: float = 0.10
    amm_delta: float = 0.01
    amm_max_collateral: float = 50.0
    amm_p_min: float = 0.05
    amm_p_max: float = 0.95

    paper_trading_enabled: bool = False
    paper_trading_journal_path: str = "data/paper_trades.jsonl"
    paper_trading_state_path: str = "data/paper_trade_state.json"
    paper_trading_size_usd: float = 5.0
    paper_trading_size_shares: float | None = 10.0  # fixed 10 shares — matches backtest SIZE_SHARES
    paper_trading_entry_time_s: int = 120
    paper_trading_flatten_time_s: int = 270
    paper_trading_max_entry_price: float = 0.95  # engine backstop; per-lane strategy.max_entry_price tightens
    paper_trading_latency_ms: int = 300  # simulated order submission latency (adds 1 tick per trade)

    # --- Live trading ---
    live_trading_enabled: bool = False  # must explicitly opt in
    live_trading_dry_run: bool = True  # logs but doesn't post orders
    live_trading_lane: str = "composite_filter"  # which lane goes live
    live_trading_size_shares: float = 1.0  # start minimum
    live_trading_daily_loss_pct: float = 0.10  # 10% of balance
    live_trading_journal_path: str = "data/live_trades.jsonl"
    live_trading_state_path: str = "data/live_trade_state.json"

    # --- Polymarket CLOB auth ---
    polymarket_private_key: str = ""
    polymarket_api_key: str = ""
    polymarket_secret: str = ""
    polymarket_passphrase: str = ""
    polymarket_funder: str = ""
    polymarket_host: str = "https://clob.polymarket.com"
    polymarket_chain_id: int = 137

    btc_5min_target_windows: int = 3000
    btc_5min_observations_path: str = "data/five_min_observations.jsonl"
    btc_5min_ticks_path: str = "data/five_min_ticks"
    btc_5min_quote_start_offset_seconds: int = 5
    btc_5min_skew_start_seconds: int = 30
    btc_5min_flatten_before_end_seconds: int = 35
    btc_5min_pull_before_end_seconds: int = 15
    btc_5min_settle_wait_seconds: int = 15
    btc_5min_flatten_max_slippage_ticks: int = 2
    btc_5min_reference_divergence_bps: float = 50.0
    btc_5min_min_spread_ticks: float = 2.0
    btc_5min_base_spread_ticks: float = 4.0
    btc_5min_vol_spread_multiplier_enabled: bool = True
    btc_5min_basis_spread_multiplier_enabled: bool = True
    btc_5min_min_edge_to_quote: float = 0.005
    btc_5min_bankroll_fraction: float = 0.025
    btc_5min_bankroll_fraction_min: float = 0.010
    btc_5min_bankroll_fraction_max: float = 0.040
    btc_5min_min_size_usd: float = 2.50
    btc_5min_max_size_usd: float = 50.0

    vpn_monitor_enabled: bool = True
    vpn_check_interval_seconds: int = 10
    vpn_auto_restart: bool = False

    _CRYPTO_PATTERN: ClassVar[re.Pattern[str] | None] = None
    _SPORT_PATTERN: ClassVar[re.Pattern[str] | None] = None

    def __post_init__(self) -> None:
        if not self.strategy_name.strip():
            raise ValueError("strategy_name must be non-empty")
        if self.bankroll_usd < 0:
            raise ValueError("bankroll_usd must be non-negative")
        if self.max_trade_size <= 0:
            raise ValueError("max_trade_size must be positive")
        if self.bankroll_usd > 0 and self.max_trade_size > self.bankroll_usd * 0.5:
            raise ValueError(
                f"max_trade_size ({self.max_trade_size}) must be <= 50% of "
                f"bankroll_usd ({self.bankroll_usd})"
            )
        if self.safety_margin_bps < 0:
            raise ValueError("safety_margin_bps must be non-negative")
        if self.slippage_spread_factor < 0:
            raise ValueError("slippage_spread_factor must be non-negative")
        if self.spread_capture_min_spread < 0:
            raise ValueError("spread_capture_min_spread must be non-negative")
        if self.spread_capture_max_spread <= 0:
            raise ValueError("spread_capture_max_spread must be positive")
        if self.spread_capture_max_spread < self.spread_capture_min_spread:
            raise ValueError("spread_capture_max_spread must be >= spread_capture_min_spread")
        if not (0.0 <= self.spread_capture_vpin_veto <= 1.0):
            raise ValueError("spread_capture_vpin_veto must be in [0, 1]")
        if not (0.0 <= self.spread_capture_imbalance_max <= 1.0):
            raise ValueError("spread_capture_imbalance_max must be in [0, 1]")
        if self.spread_capture_max_position_usd <= 0:
            raise ValueError("spread_capture_max_position_usd must be positive")
        if self.spread_capture_base_size_usd <= 0:
            raise ValueError("spread_capture_base_size_usd must be positive")
        if self.spread_capture_exit_edge < 0:
            raise ValueError("spread_capture_exit_edge must be non-negative")
        if not (0.0 <= self.exit_edge_fraction <= 1.0):
            raise ValueError("exit_edge_fraction must be in [0, 1]")
        if not (0.0 <= self.inventory_skew_factor <= 2.0):
            raise ValueError("inventory_skew_factor must be in [0, 2]")
        if self.max_open_positions <= 0:
            raise ValueError("max_open_positions must be positive")
        if self.max_daily_loss_usd <= 0:
            raise ValueError("max_daily_loss_usd must be positive")
        if self.maker_requote_threshold <= 0:
            raise ValueError("maker_requote_threshold must be positive")
        if self.maker_fee_buffer_bps < 0:
            raise ValueError("maker_fee_buffer_bps must be non-negative")
        if not (0.0 <= self.maker_price_improvement_ticks <= 0.05):
            raise ValueError("maker_price_improvement_ticks must be in [0.0, 0.05]")
        if self.maker_depth_thin_threshold <= 0.0:
            raise ValueError("maker_depth_thin_threshold must be positive")
        if self.maker_depth_deep_threshold <= 0.0:
            raise ValueError("maker_depth_deep_threshold must be positive")
        if self.maker_depth_thin_threshold >= self.maker_depth_deep_threshold:
            raise ValueError("maker_depth_thin_threshold must be < maker_depth_deep_threshold")
        if not (0.0 < self.maker_depth_thin_multiplier <= 5.0):
            raise ValueError("maker_depth_thin_multiplier must be in (0, 5]")
        if not (0.0 < self.maker_depth_deep_multiplier <= 5.0):
            raise ValueError("maker_depth_deep_multiplier must be in (0, 5]")
        if self.vpin_spread_scale < 0:
            raise ValueError("vpin_spread_scale must be non-negative")
        if self.adaptive_spread_enabled and self.vpin_spread_scale > 0.0:
            raise ValueError("adaptive_spread_enabled requires vpin_spread_scale=0")
        if self.amm_spread <= 0.0:
            raise ValueError("amm_spread must be positive")
        if self.amm_depth <= 0.0:
            raise ValueError("amm_depth must be positive")
        if self.amm_delta <= 0.0:
            raise ValueError("amm_delta must be positive")
        if self.amm_max_collateral <= 0.0:
            raise ValueError("amm_max_collateral must be positive")
        if not (0.01 <= self.amm_p_min < self.amm_p_max):
            raise ValueError("amm_p_min must be >= 0.01 and < amm_p_max")
        if self.amm_p_max > 0.99:
            raise ValueError("amm_p_max must be <= 0.99")
        if self.paper_trading_size_usd <= 0.0:
            raise ValueError("paper_trading_size_usd must be positive")
        if self.paper_trading_size_shares is not None and self.paper_trading_size_shares <= 0.0:
            raise ValueError("paper_trading_size_shares must be positive when set")
        if not (0.0 < self.paper_trading_max_entry_price <= 1.0):
            raise ValueError("paper_trading_max_entry_price must be in (0, 1]")
        if self.paper_trading_entry_time_s < 0:
            raise ValueError("paper_trading_entry_time_s must be non-negative")
        if self.paper_trading_flatten_time_s <= self.paper_trading_entry_time_s:
            raise ValueError("paper_trading_flatten_time_s must be > paper_trading_entry_time_s")
        if self.live_trading_size_shares <= 0.0:
            raise ValueError("live_trading_size_shares must be positive")
        if not (0.0 < self.live_trading_daily_loss_pct <= 1.0):
            raise ValueError("live_trading_daily_loss_pct must be in (0, 1]")
        if self.btc_5min_target_windows <= 0:
            raise ValueError("btc_5min_target_windows must be positive")
        if self.btc_5min_quote_start_offset_seconds < 0:
            raise ValueError("btc_5min_quote_start_offset_seconds must be >= 0")
        if self.btc_5min_skew_start_seconds <= self.btc_5min_quote_start_offset_seconds:
            raise ValueError("btc_5min_skew_start_seconds must be > btc_5min_quote_start_offset_seconds")
        if self.btc_5min_flatten_before_end_seconds <= self.btc_5min_pull_before_end_seconds:
            raise ValueError("btc_5min_flatten_before_end_seconds must be > btc_5min_pull_before_end_seconds")
        if self.btc_5min_pull_before_end_seconds <= 0:
            raise ValueError("btc_5min_pull_before_end_seconds must be positive")
        if self.btc_5min_settle_wait_seconds < 0:
            raise ValueError("btc_5min_settle_wait_seconds must be >= 0")
        if self.btc_5min_flatten_max_slippage_ticks < 0:
            raise ValueError("btc_5min_flatten_max_slippage_ticks must be >= 0")
        if self.btc_5min_reference_divergence_bps < 0.0:
            raise ValueError("btc_5min_reference_divergence_bps must be non-negative")
        if self.btc_5min_min_spread_ticks <= 0.0:
            raise ValueError("btc_5min_min_spread_ticks must be positive")
        if self.btc_5min_base_spread_ticks <= 0.0:
            raise ValueError("btc_5min_base_spread_ticks must be positive")
        if self.btc_5min_min_edge_to_quote < 0.0:
            raise ValueError("btc_5min_min_edge_to_quote must be non-negative")
        if not (0.0 < self.btc_5min_bankroll_fraction_min <= self.btc_5min_bankroll_fraction_max <= 1.0):
            raise ValueError("btc_5min bankroll fraction bounds must satisfy 0 < min <= max <= 1")
        if not (
            self.btc_5min_bankroll_fraction_min
            <= self.btc_5min_bankroll_fraction
            <= self.btc_5min_bankroll_fraction_max
        ):
            raise ValueError("btc_5min_bankroll_fraction must be within configured min/max bounds")
        if self.btc_5min_min_size_usd <= 0.0:
            raise ValueError("btc_5min_min_size_usd must be positive")
        if self.btc_5min_max_size_usd < self.btc_5min_min_size_usd:
            raise ValueError("btc_5min_max_size_usd must be >= btc_5min_min_size_usd")
        if self.vpn_check_interval_seconds <= 0:
            raise ValueError("vpn_check_interval_seconds must be positive")

    @classmethod
    def from_env(cls) -> "Settings":
        # Snapshot the real-shell env BEFORE load_dotenv() runs so we can
        # distinguish "value came from .env file only" from "value came from
        # the user's actual shell". After load_dotenv(), os.environ /
        # os.getenv both read the same merged mapping — so comparing them
        # post-facto (the prior implementation at this file's F5 line) could
        # never detect a .env-only value.
        _pre_dotenv_env = dict(os.environ)
        load_dotenv()
        settings = cls(
            strategy_name=os.getenv("STRATEGY_NAME", "spike_fade"),
            bankroll_usd=_get_float("BANKROLL_USD", 0.0),
            max_trade_size=_get_float("MAX_TRADE_SIZE", 20.0),
            safety_margin_bps=_get_float("SAFETY_MARGIN_BPS", 5.0),
            slippage_spread_factor=_get_float("SLIPPAGE_SPREAD_FACTOR", 0.5),
            spread_capture_enabled=_get_bool("SPREAD_CAPTURE_ENABLED", False),
            spread_capture_min_spread=_get_float("SPREAD_CAPTURE_MIN_SPREAD", 0.02),
            spread_capture_max_spread=_get_float("SPREAD_CAPTURE_MAX_SPREAD", 0.10),
            spread_capture_vpin_veto=_get_float("SPREAD_CAPTURE_VPIN_VETO", 0.60),
            spread_capture_imbalance_max=_get_float("SPREAD_CAPTURE_IMBALANCE_MAX", 0.50),
            spread_capture_max_position_usd=_get_float("SPREAD_CAPTURE_MAX_POSITION_USD", 25.0),
            spread_capture_base_size_usd=_get_float("SPREAD_CAPTURE_BASE_SIZE_USD", 10.0),
            spread_capture_exit_edge=_get_float("SPREAD_CAPTURE_EXIT_EDGE", 0.02),
            exit_edge_fraction=_get_float("EXIT_EDGE_FRACTION", 0.40),
            inventory_skew_factor=_get_float("INVENTORY_SKEW_FACTOR", 0.5),
            max_open_positions=_get_int("MAX_OPEN_POSITIONS", 3),
            max_daily_loss_usd=_get_float("MAX_DAILY_LOSS_USD", 10.0),
            maker_requote_threshold=_get_float("MAKER_REQUOTE_THRESHOLD", 0.005),
            maker_fee_buffer_bps=_get_float("MAKER_FEE_BUFFER_BPS", 0.0),
            maker_price_improvement_ticks=_get_float("MAKER_PRICE_IMPROVEMENT_TICKS", 0.01),
            maker_depth_size_enabled=_get_bool("MAKER_DEPTH_SIZE_ENABLED", True),
            maker_depth_thin_threshold=_get_float("MAKER_DEPTH_THIN_THRESHOLD", 200.0),
            maker_depth_deep_threshold=_get_float("MAKER_DEPTH_DEEP_THRESHOLD", 5000.0),
            maker_depth_thin_multiplier=_get_float("MAKER_DEPTH_THIN_MULTIPLIER", 1.5),
            maker_depth_deep_multiplier=_get_float("MAKER_DEPTH_DEEP_MULTIPLIER", 0.5),
            maker_no_fill_escalation_enabled=_get_bool("MAKER_NO_FILL_ESCALATION_ENABLED", True),
            fill_predictor_enabled=_get_bool("FILL_PREDICTOR_ENABLED", True),
            adaptive_spread_enabled=_get_bool("ADAPTIVE_SPREAD_ENABLED", True),
            vpin_spread_scale=_get_float("VPIN_SPREAD_SCALE", 0.0),
            amm_spread=_get_float("AMM_SPREAD", 0.01),
            amm_depth=_get_float("AMM_DEPTH", 0.10),
            amm_delta=_get_float("AMM_DELTA", 0.01),
            amm_max_collateral=_get_float("AMM_MAX_COLLATERAL", 50.0),
            amm_p_min=_get_float("AMM_P_MIN", 0.05),
            amm_p_max=_get_float("AMM_P_MAX", 0.95),
            paper_trading_enabled=_get_bool("PAPER_TRADING_ENABLED", False),
            paper_trading_journal_path=os.getenv("PAPER_TRADING_JOURNAL_PATH", "data/paper_trades.jsonl"),
            paper_trading_state_path=os.getenv("PAPER_TRADING_STATE_PATH", "data/paper_trade_state.json"),
            paper_trading_size_usd=_get_float("PAPER_TRADING_SIZE_USD", 5.0),
            # F4 fix: use the helper's `default=` kwarg, not `or 10.0`. The
            # truthiness fallback converted a deliberate `PAPER_TRADING_SIZE_SHARES=0`
            # (operator intent: disable / reject) into 10.0, bypassing the
            # dataclass validator that rejects <= 0. With `default=10.0`, unset
            # or empty → 10.0; "0" → 0.0 → validator raises, as intended.
            paper_trading_size_shares=_get_float_or_none(
                "PAPER_TRADING_SIZE_SHARES", default=10.0,
            ),
            paper_trading_entry_time_s=_get_int("PAPER_TRADING_ENTRY_TIME_S", 120),
            paper_trading_flatten_time_s=_get_int("PAPER_TRADING_FLATTEN_TIME_S", 270),
            paper_trading_max_entry_price=_get_float("PAPER_TRADING_MAX_ENTRY_PRICE", 0.95),
            live_trading_enabled=_get_bool("LIVE_TRADING_ENABLED", False),
            live_trading_dry_run=_get_bool("LIVE_TRADING_DRY_RUN", True),
            live_trading_lane=os.getenv("LIVE_TRADING_LANE", "composite_filter"),
            live_trading_size_shares=_get_float("LIVE_TRADING_SIZE_SHARES", 1.0),
            live_trading_daily_loss_pct=_get_float("LIVE_TRADING_DAILY_LOSS_PCT", 0.10),
            live_trading_journal_path=os.getenv("LIVE_TRADING_JOURNAL_PATH", "data/live_trades.jsonl"),
            live_trading_state_path=os.getenv("LIVE_TRADING_STATE_PATH", "data/live_trade_state.json"),
            polymarket_private_key=os.getenv("POLYMARKET_PRIVATE_KEY") or os.getenv("PK", ""),
            polymarket_api_key=os.getenv("POLYMARKET_API_KEY") or os.getenv("CLOB_API_KEY", ""),
            polymarket_secret=os.getenv("POLYMARKET_SECRET") or os.getenv("CLOB_API_SECRET", ""),
            polymarket_passphrase=os.getenv("POLYMARKET_PASSPHRASE") or os.getenv("CLOB_API_PASSPHRASE", ""),
            polymarket_funder=os.getenv("POLYMARKET_FUNDER") or os.getenv("FUNDER", ""),
            polymarket_host=os.getenv("POLYMARKET_HOST", "https://clob.polymarket.com"),
            polymarket_chain_id=_get_int("POLYMARKET_CHAIN_ID", 137),
            btc_5min_target_windows=_get_int("BTC_5MIN_TARGET_WINDOWS", 3000),
            btc_5min_observations_path=os.getenv("BTC_5MIN_OBSERVATIONS_PATH", "data/five_min_observations.jsonl"),
            btc_5min_ticks_path=os.getenv("BTC_5MIN_TICKS_PATH", "data/five_min_ticks"),
            btc_5min_quote_start_offset_seconds=_get_int("BTC_5MIN_QUOTE_START_OFFSET_SECONDS", 5),
            btc_5min_skew_start_seconds=_get_int("BTC_5MIN_SKEW_START_SECONDS", 30),
            btc_5min_flatten_before_end_seconds=_get_int("BTC_5MIN_FLATTEN_BEFORE_END_SECONDS", 35),
            btc_5min_pull_before_end_seconds=_get_int("BTC_5MIN_PULL_BEFORE_END_SECONDS", 15),
            btc_5min_settle_wait_seconds=_get_int("BTC_5MIN_SETTLE_WAIT_SECONDS", 15),
            btc_5min_flatten_max_slippage_ticks=_get_int("BTC_5MIN_FLATTEN_MAX_SLIPPAGE_TICKS", 2),
            btc_5min_reference_divergence_bps=_get_float("BTC_5MIN_REFERENCE_DIVERGENCE_BPS", 50.0),
            btc_5min_min_spread_ticks=_get_float("BTC_5MIN_MIN_SPREAD_TICKS", 2.0),
            btc_5min_base_spread_ticks=_get_float("BTC_5MIN_BASE_SPREAD_TICKS", 4.0),
            btc_5min_vol_spread_multiplier_enabled=_get_bool("BTC_5MIN_VOL_SPREAD_MULTIPLIER_ENABLED", True),
            btc_5min_basis_spread_multiplier_enabled=_get_bool("BTC_5MIN_BASIS_SPREAD_MULTIPLIER_ENABLED", True),
            btc_5min_min_edge_to_quote=_get_float("BTC_5MIN_MIN_EDGE_TO_QUOTE", 0.005),
            btc_5min_bankroll_fraction=_get_float("BTC_5MIN_BANKROLL_FRACTION", 0.025),
            btc_5min_bankroll_fraction_min=_get_float("BTC_5MIN_BANKROLL_FRACTION_MIN", 0.010),
            btc_5min_bankroll_fraction_max=_get_float("BTC_5MIN_BANKROLL_FRACTION_MAX", 0.040),
            btc_5min_min_size_usd=_get_float("BTC_5MIN_MIN_SIZE_USD", 2.50),
            btc_5min_max_size_usd=_get_float("BTC_5MIN_MAX_SIZE_USD", 50.0),
            vpn_monitor_enabled=_get_bool("VPN_MONITOR_ENABLED", True),
            vpn_check_interval_seconds=_get_int("VPN_CHECK_INTERVAL_SECONDS", 10),
            vpn_auto_restart=_get_bool("VPN_AUTO_RESTART", False),
        )
        settings.ensure_directories()

        # Warn if live trading secrets come from .env file instead of real env vars
        if settings.live_trading_enabled and not settings.live_trading_dry_run:
            _secret_fields = ["PK", "CLOB_API_KEY", "CLOB_API_SECRET", "CLOB_API_PASSPHRASE"]
            _from_dotenv_only = [
                name for name in _secret_fields
                # F5 fix: compare against the pre-load_dotenv snapshot, NOT
                # against current os.environ (which has already been mutated
                # by load_dotenv and so would always agree with os.getenv).
                if name not in _pre_dotenv_env and os.getenv(name)
            ]
            if _from_dotenv_only:
                import logging as _logging
                _logging.getLogger(__name__).warning(
                    "SECURITY: live trading secrets loaded from .env file: %s. "
                    "For production, export these as real environment variables "
                    "(e.g. `export PK=...`) so they don't persist on disk.",
                    ", ".join(_from_dotenv_only),
                )

        return settings

    def ensure_directories(self) -> None:
        for path in (
            Path(self.paper_trading_journal_path),
            Path(self.paper_trading_state_path),
            Path(self.live_trading_journal_path),
            Path(self.live_trading_state_path),
            Path(self.btc_5min_observations_path),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
        Path(self.btc_5min_ticks_path).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def crypto_keywords() -> tuple[str, ...]:
        return (
            "bitcoin",
            "btc",
            "ethereum",
            "eth",
            "sol",
            "solana",
            "doge",
            "dogecoin",
            "xrp",
            "bnb",
            "crypto",
            "cryptocurrency",
            "avax",
            "avalanche",
            "link",
            "chainlink",
        )

    @staticmethod
    def sport_keywords() -> tuple[str, ...]:
        return (
            "ncaab",
            "ncaa",
            "basketball",
            "serie a",
            "soccer",
            "football",
        )

    @classmethod
    def _crypto_regex(cls) -> re.Pattern[str]:
        if cls._CRYPTO_PATTERN is None:
            escaped = [re.escape(kw) for kw in cls.crypto_keywords()]
            cls._CRYPTO_PATTERN = re.compile(
                r"\b(?:" + "|".join(escaped) + r")\b",
                re.IGNORECASE,
            )
        return cls._CRYPTO_PATTERN

    @classmethod
    def _sport_regex(cls) -> re.Pattern[str]:
        if cls._SPORT_PATTERN is None:
            escaped = [re.escape(kw) for kw in cls.sport_keywords()]
            cls._SPORT_PATTERN = re.compile(
                r"\b(?:" + "|".join(escaped) + r")\b",
                re.IGNORECASE,
            )
        return cls._SPORT_PATTERN

    @staticmethod
    def lane_for_question(question: str, slug: str = "") -> Lane:
        haystack = f"{question} {slug}"
        if Settings._crypto_regex().search(haystack):
            return Lane.FAST
        if Settings._sport_regex().search(haystack):
            return Lane.SPORT
        return Lane.EVENT


__all__ = ["Settings"]
