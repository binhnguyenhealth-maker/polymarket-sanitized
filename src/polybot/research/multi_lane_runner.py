"""Lane registry and runtime wiring for paper trading."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Callable

from polybot.config import Settings
from polybot.research.challenger_strategies import (
    AdverseSelectionRegimeConfig,
    BasisCompositeConfig,
    Basis15mConfig,
    BasisNoBnbEthConfig,
    BasisSolXrpConfig,
    ConfluenceConfig,
    ConfluenceSolBtc5mConfig,
    DivergenceChallengerConfig,
    FlowConfirmedConfig,
    FlowConfirmed2123UtcConfig,
    FlowConfirmedBtcConfig,
    FlowConfirmedDogeConfig,
    FlowConfirmedSolConfig,
    HighConfidenceConfig,
    MeanReversionConfig,
    MomentumSol5mConfig,
    TimeOfDayConfig,
    PolyConfirmationConfig,
    PolyConfirmationSolDoge5mConfig,
    Sniper15mConfig,
    SpreadCompressionConfig,
    StrongMomentumConfig,
    VolRegimeMomentumConfig,
    VolSupertrendChallengerConfig,
    VotingConfig,
    Voting5Sol5mConfig,
    CompositeFilterConfig,
    CompositeVotingConfig,
    BookConfirmedConfig,
    CompositeBookConfig,
    SweetSpotMidConfig,
    SweetSpot60sConfig,
    SweetSpot60sSolConfig,
    SweetSpot15mConfig,
    XrpBtc15mConfig,
    FullStackConfig,
    BuyNo15mConfig,
    Hour12Config,
    WinStreakConfig,
    LateEntry5mConfig,
    CandleSniperConfig,
    CandleSniperMakerConfig,
    Voting6MakerConfig,
    StrongMomentumMakerConfig,
    Hour12MakerConfig,
    ContrarianExtremeConfig,
    DailySniper1440Config,
    HourlySniper1hConfig,
)
from polybot.research.paper_trade_store import PaperTradeStore
from polybot.research.paper_trading_engine import PaperTradingEngine
from polybot.research.strategy_config import StrategyConfig

logger = logging.getLogger(__name__)

PAPER_CONTROL_LANE_ID = "momentum_control"
PAPER_CONTROL_LANE_LABEL = "Momentum Control"
_SIMPLE_DIRECTIONAL_WEIGHT_LANES = frozenset({
    PAPER_CONTROL_LANE_ID,
    "momentum_sol_5m",
    "confluence",
    "confluence_sol_btc_5m",
    "poly_confirmation",
    "poly_confirmation_sol_doge_5m",
    "flow_confirmed",
    "flow_confirmed_sol",
    "flow_confirmed_btc",
    "flow_confirmed_doge",
    "flow_confirmed_21_23utc",
    "voting_5_sol_5m",
})


def lane_path(base_path: Path, lane_id: str) -> Path:
    """Keep the control lane on the legacy path and suffix challenger lanes."""
    if lane_id == PAPER_CONTROL_LANE_ID:
        return base_path
    return base_path.with_name(f"{base_path.stem}_{lane_id}{base_path.suffix}")


def lane_label(lane_id: str) -> str:
    if lane_id == PAPER_CONTROL_LANE_ID:
        return PAPER_CONTROL_LANE_LABEL
    return lane_id.replace("_", " ").title()


@dataclass(frozen=True)
class PaperLaneSpec:
    lane_id: str
    label: str
    enabled: bool
    journal_path: Path
    state_path: Path
    strategy_factory: Callable[[], Any]


@dataclass(frozen=True)
class PaperLaneRuntime:
    spec: PaperLaneSpec
    store: PaperTradeStore
    engine: PaperTradingEngine


class _DirectionalVoteTrackingStrategy:
    """Adapter for simple momentum lanes that only need lane-level feedback.

    The adaptive weight manager expects per-trade vote metadata on the strategy
    instance. StrategyConfig-based lanes do not natively expose that, so this
    wrapper emits one directional vote per filled signal without changing the
    strategy implementations themselves.
    """

    def __init__(self, *, lane_id: str, strategy: Any, weight_manager: Any) -> None:
        self._lane_id = lane_id
        self._strategy = strategy
        self.weight_manager = weight_manager
        self._last_voter_scores: dict[str, tuple[float, str]] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._strategy, name)

    def generate_signal(self, snap: Any, bias_tracker: Any | None = None) -> Any:
        signal = self._strategy.generate_signal(snap, bias_tracker=bias_tracker)
        self._last_voter_scores = None
        if getattr(signal, "direction", "PASS") != "PASS":
            self._last_voter_scores = {self._lane_id: (1.0, signal.direction)}
        return signal


def build_lane_specs(
    *,
    journal_path: Path,
    state_path: Path,
) -> tuple[PaperLaneSpec, ...]:
    """Central registry for paper-live lanes."""
    return (
        PaperLaneSpec(
            lane_id=PAPER_CONTROL_LANE_ID,
            label=PAPER_CONTROL_LANE_LABEL,
            enabled=True,  # keep baseline lane on for dashboard comparability and control tracking
            journal_path=lane_path(journal_path, PAPER_CONTROL_LANE_ID),
            state_path=lane_path(state_path, PAPER_CONTROL_LANE_ID),
            strategy_factory=StrategyConfig,
        ),
        PaperLaneSpec(
            lane_id="momentum_sol_5m",
            label="Momentum SOL 5m",
            enabled=True,  # only consistently positive slice inside momentum control (+$1.00/trade)
            journal_path=lane_path(journal_path, "momentum_sol_5m"),
            state_path=lane_path(state_path, "momentum_sol_5m"),
            strategy_factory=MomentumSol5mConfig,
        ),
        PaperLaneSpec(
            lane_id="vol_regime_momentum",
            label="Vol Regime Momentum",
            enabled=False,  # walk-forward PASS: +$0.36 train, +$3.20 test (low freq)
            journal_path=lane_path(journal_path, "vol_regime_momentum"),
            state_path=lane_path(state_path, "vol_regime_momentum"),
            strategy_factory=VolRegimeMomentumConfig,
        ),
        PaperLaneSpec(
            lane_id="vol_supertrend_challenger",
            label="Vol Supertrend Challenger",
            enabled=False,  # current paper sample is negative with ~51% WR; trim active drag
            journal_path=lane_path(journal_path, "vol_supertrend_challenger"),
            state_path=lane_path(state_path, "vol_supertrend_challenger"),
            strategy_factory=VolSupertrendChallengerConfig,
        ),
        PaperLaneSpec(
            lane_id="divergence_challenger",
            label="Divergence Challenger",
            enabled=False,  # tuned: rsi 70/30→60/40, walk-forward +$0.89 OOS
            journal_path=lane_path(journal_path, "divergence_challenger"),
            state_path=lane_path(state_path, "divergence_challenger"),
            strategy_factory=DivergenceChallengerConfig,
        ),
        PaperLaneSpec(
            lane_id="strong_momentum",
            label="Strong Momentum",
            enabled=False,
            journal_path=lane_path(journal_path, "strong_momentum"),
            state_path=lane_path(state_path, "strong_momentum"),
            strategy_factory=StrongMomentumConfig,
        ),
        PaperLaneSpec(
            lane_id="basis_composite",
            label="Basis Composite",
            enabled=False,
            journal_path=lane_path(journal_path, "basis_composite"),
            state_path=lane_path(state_path, "basis_composite"),
            strategy_factory=BasisCompositeConfig,
        ),
        PaperLaneSpec(
            lane_id="sniper_15m",
            label="Sniper 15m",
            enabled=False,
            journal_path=lane_path(journal_path, "sniper_15m"),
            state_path=lane_path(state_path, "sniper_15m"),
            strategy_factory=Sniper15mConfig,
        ),
        PaperLaneSpec(
            lane_id="high_confidence",
            label="High Confidence",
            enabled=False,
            journal_path=lane_path(journal_path, "high_confidence"),
            state_path=lane_path(state_path, "high_confidence"),
            strategy_factory=HighConfidenceConfig,
        ),
        PaperLaneSpec(
            lane_id="confluence",
            label="Confluence",
            enabled=False,  # diluted by 15m and weaker assets; replaced by focused variant
            journal_path=lane_path(journal_path, "confluence"),
            state_path=lane_path(state_path, "confluence"),
            strategy_factory=ConfluenceConfig,
        ),
        PaperLaneSpec(
            lane_id="confluence_sol_btc_5m",
            label="Confluence SOL+BTC 5m",
            enabled=True,  # positive sub-slice inside confluence (SOL/BTC, 5m only)
            journal_path=lane_path(journal_path, "confluence_sol_btc_5m"),
            state_path=lane_path(state_path, "confluence_sol_btc_5m"),
            strategy_factory=ConfluenceSolBtc5mConfig,
        ),
        PaperLaneSpec(
            lane_id="poly_confirmation",
            label="Poly Confirmation",
            enabled=True,  # live data shows +$1.86/trade, keep running
            journal_path=lane_path(journal_path, "poly_confirmation"),
            state_path=lane_path(state_path, "poly_confirmation"),
            strategy_factory=PolyConfirmationConfig,
        ),
        PaperLaneSpec(
            lane_id="poly_confirmation_sol_doge_5m",
            label="Poly Confirm SOL+DOGE 5m",
            enabled=False,  # Phase 1.2: strict clone of poly_confirmation (SOL+DOGE subset) — double-counts shared trades
            journal_path=lane_path(journal_path, "poly_confirmation_sol_doge_5m"),
            state_path=lane_path(state_path, "poly_confirmation_sol_doge_5m"),
            strategy_factory=PolyConfirmationSolDoge5mConfig,
        ),
        PaperLaneSpec(
            lane_id="flow_confirmed",
            label="Flow Confirmed",
            enabled=True,  # +$40 PnL, 11W/5L, 69% WR in audit
            journal_path=lane_path(journal_path, "flow_confirmed"),
            state_path=lane_path(state_path, "flow_confirmed"),
            strategy_factory=FlowConfirmedConfig,
        ),
        PaperLaneSpec(
            lane_id="flow_confirmed_sol",
            label="Flow Confirmed SOL",
            enabled=False,  # Phase 1.2: strict clone of flow_confirmed (SOL subset) — double-counts shared trades
            journal_path=lane_path(journal_path, "flow_confirmed_sol"),
            state_path=lane_path(state_path, "flow_confirmed_sol"),
            strategy_factory=FlowConfirmedSolConfig,
        ),
        PaperLaneSpec(
            lane_id="flow_confirmed_btc",
            label="Flow Confirmed BTC",
            enabled=False,  # Phase 1.2: strict clone of flow_confirmed (BTC subset) — double-counts shared trades
            journal_path=lane_path(journal_path, "flow_confirmed_btc"),
            state_path=lane_path(state_path, "flow_confirmed_btc"),
            strategy_factory=FlowConfirmedBtcConfig,
        ),
        PaperLaneSpec(
            lane_id="flow_confirmed_doge",
            label="Flow Confirmed DOGE",
            enabled=False,  # Phase 1.2: strict clone of flow_confirmed (DOGE subset) — double-counts shared trades
            journal_path=lane_path(journal_path, "flow_confirmed_doge"),
            state_path=lane_path(state_path, "flow_confirmed_doge"),
            strategy_factory=FlowConfirmedDogeConfig,
        ),
        PaperLaneSpec(
            lane_id="flow_confirmed_21_23utc",
            label="Flow Confirmed 21-23",
            enabled=False,  # Phase 1.2: strict clone of flow_confirmed (hour subset) — double-counts shared trades
            journal_path=lane_path(journal_path, "flow_confirmed_21_23utc"),
            state_path=lane_path(state_path, "flow_confirmed_21_23utc"),
            strategy_factory=FlowConfirmed2123UtcConfig,
        ),
        PaperLaneSpec(
            lane_id="spread_compression",
            label="Spread Compression",
            enabled=False,  # KILLED: -$203 PnL, -$8.13/trade, 29% fill rate
            journal_path=lane_path(journal_path, "spread_compression"),
            state_path=lane_path(state_path, "spread_compression"),
            strategy_factory=SpreadCompressionConfig,
        ),
        PaperLaneSpec(
            lane_id="adverse_selection_regime",
            label="Adverse Selection Regime",
            enabled=False,  # P0: disabled — 81-100% adverse selection rate across maker lanes
            journal_path=lane_path(journal_path, "adverse_selection_regime"),
            state_path=lane_path(state_path, "adverse_selection_regime"),
            strategy_factory=AdverseSelectionRegimeConfig,
        ),
        # --- BasisComposite variants (walk-forward validated) ---
        PaperLaneSpec(
            lane_id="basis_sol_xrp",
            label="Basis SOL+XRP",
            enabled=False,  # walk-forward PASS: +$0.82 train, +$1.85 test
            journal_path=lane_path(journal_path, "basis_sol_xrp"),
            state_path=lane_path(state_path, "basis_sol_xrp"),
            strategy_factory=BasisSolXrpConfig,
        ),
        PaperLaneSpec(
            lane_id="basis_15m",
            label="Basis 15m Only",
            enabled=False,  # walk-forward PASS: +$0.42 train, +$1.62 test
            journal_path=lane_path(journal_path, "basis_15m"),
            state_path=lane_path(state_path, "basis_15m"),
            strategy_factory=Basis15mConfig,
        ),
        PaperLaneSpec(
            lane_id="basis_no_bnb_eth",
            label="Basis No BNB/ETH",
            enabled=False,
            journal_path=lane_path(journal_path, "basis_no_bnb_eth"),
            state_path=lane_path(state_path, "basis_no_bnb_eth"),
            strategy_factory=BasisNoBnbEthConfig,
        ),
        # --- New signal type ---
        PaperLaneSpec(
            lane_id="mean_reversion",
            label="Mean Reversion",
            enabled=False,  # redesigned: exhaustion filters (vol compress + kurtosis), collecting data
            journal_path=lane_path(journal_path, "mean_reversion"),
            state_path=lane_path(state_path, "mean_reversion"),
            strategy_factory=MeanReversionConfig,
        ),
        PaperLaneSpec(
            lane_id="time_of_day",
            label="Time of Day (21-22 UTC)",
            enabled=True,  # +$65 PnL, stat-sig winner in audit
            journal_path=lane_path(journal_path, "time_of_day"),
            state_path=lane_path(state_path, "time_of_day"),
            strategy_factory=TimeOfDayConfig,
        ),
        # --- Voting ensemble lanes ---
        PaperLaneSpec(
            lane_id="voting_5",
            label="Voting ≥5",
            enabled=False,  # currently negative due broad 15m/asset mix; use focused specialist instead
            journal_path=lane_path(journal_path, "voting_5"),
            state_path=lane_path(state_path, "voting_5"),
            strategy_factory=lambda: VotingConfig(min_votes=5),
        ),
        PaperLaneSpec(
            lane_id="voting_5_sol_5m",
            label="Voting ≥5 SOL 5m",
            enabled=True,  # positive high-WR slice inside voting lane
            journal_path=lane_path(journal_path, "voting_5_sol_5m"),
            state_path=lane_path(state_path, "voting_5_sol_5m"),
            strategy_factory=Voting5Sol5mConfig,
        ),
        PaperLaneSpec(
            lane_id="voting_6",
            label="Voting ≥6",
            enabled=False,  # 120s taker = proven breakeven
            journal_path=lane_path(journal_path, "voting_6"),
            state_path=lane_path(state_path, "voting_6"),
            strategy_factory=lambda: VotingConfig(min_votes=6),
        ),
        PaperLaneSpec(
            lane_id="voting_7",
            label="Voting ≥7",
            enabled=False,
            journal_path=lane_path(journal_path, "voting_7"),
            state_path=lane_path(state_path, "voting_7"),
            strategy_factory=lambda: VotingConfig(min_votes=7),
        ),
        # --- Statistically validated composite lanes (survived dedup n=510) ---
        PaperLaneSpec(
            lane_id="composite_filter",
            label="Composite Filter",
            enabled=False,
            journal_path=lane_path(journal_path, "composite_filter"),
            state_path=lane_path(state_path, "composite_filter"),
            strategy_factory=CompositeFilterConfig,
        ),
        PaperLaneSpec(
            lane_id="composite_voting",
            label="Composite Voting",
            enabled=False,
            journal_path=lane_path(journal_path, "composite_voting"),
            state_path=lane_path(state_path, "composite_voting"),
            strategy_factory=CompositeVotingConfig,
        ),
        # --- Orderbook-confirmed lanes (live-only signal, backtest passes through) ---
        PaperLaneSpec(
            lane_id="book_confirmed",
            label="Book Confirmed",
            enabled=False,  # 97% overlap with poly_confirmation, -$0.15/trade, no unique alpha
            journal_path=lane_path(journal_path, "book_confirmed"),
            state_path=lane_path(state_path, "book_confirmed"),
            strategy_factory=BookConfirmedConfig,
        ),
        PaperLaneSpec(
            lane_id="composite_book",
            label="Composite + Book",
            enabled=False,
            journal_path=lane_path(journal_path, "composite_book"),
            state_path=lane_path(state_path, "composite_book"),
            strategy_factory=CompositeBookConfig,
        ),
        # --- Data-driven strategies (614 deduped live trades, CI excludes zero) ---
        PaperLaneSpec(
            lane_id="sweet_spot_mid",
            label="Sweet Spot Mid",
            enabled=True,  # replay-validated 120s sweet spot: 0.45-0.55 with cheap NO fills allowed
            journal_path=lane_path(journal_path, "sweet_spot_mid"),
            state_path=lane_path(state_path, "sweet_spot_mid"),
            strategy_factory=SweetSpotMidConfig,
        ),
        PaperLaneSpec(
            lane_id="sweet_spot_60s",
            label="Sweet Spot 60s",
            enabled=True,  # replay-validated 60s variant: 0.45-0.60 band; live posting still waits on recorder callback
            journal_path=lane_path(journal_path, "sweet_spot_60s"),
            state_path=lane_path(state_path, "sweet_spot_60s"),
            strategy_factory=SweetSpot60sConfig,
        ),
        PaperLaneSpec(
            lane_id="sweet_spot_60s_sol",
            label="Sweet Spot 60s SOL",
            enabled=False,  # Phase 1.2: strict clone of sweet_spot_60s (SOL subset) — double-counts shared trades
            journal_path=lane_path(journal_path, "sweet_spot_60s_sol"),
            state_path=lane_path(state_path, "sweet_spot_60s_sol"),
            strategy_factory=SweetSpot60sSolConfig,
        ),
        PaperLaneSpec(
            lane_id="sweet_spot_15m",
            label="Sweet Spot 15m",
            enabled=False,  # 15m stat-sig loser: -$146, 24% WR, CI [-1.84,-0.55]
            journal_path=lane_path(journal_path, "sweet_spot_15m"),
            state_path=lane_path(state_path, "sweet_spot_15m"),
            strategy_factory=SweetSpot15mConfig,
        ),
        PaperLaneSpec(
            lane_id="xrp_btc_15m",
            label="XRP+BTC 15m",
            enabled=False,
            journal_path=lane_path(journal_path, "xrp_btc_15m"),
            state_path=lane_path(state_path, "xrp_btc_15m"),
            strategy_factory=XrpBtc15mConfig,
        ),
        PaperLaneSpec(
            lane_id="full_stack",
            label="Full Stack",
            enabled=False,  # 15m stat-sig loser: -$146, 24% WR, CI [-1.84,-0.55]
            journal_path=lane_path(journal_path, "full_stack"),
            state_path=lane_path(state_path, "full_stack"),
            strategy_factory=FullStackConfig,
        ),
        PaperLaneSpec(
            lane_id="buy_no_15m",
            label="BUY NO 15m",
            enabled=False,  # 15m stat-sig loser: -$146, 24% WR, CI [-1.84,-0.55]
            journal_path=lane_path(journal_path, "buy_no_15m"),
            state_path=lane_path(state_path, "buy_no_15m"),
            strategy_factory=BuyNo15mConfig,
        ),
        PaperLaneSpec(
            lane_id="hour_12_utc",
            label="Hour 12 UTC",
            enabled=False,  # 120s taker = proven breakeven
            journal_path=lane_path(journal_path, "hour_12_utc"),
            state_path=lane_path(state_path, "hour_12_utc"),
            strategy_factory=Hour12Config,
        ),
        PaperLaneSpec(
            lane_id="win_streak",
            label="Win Streak",
            enabled=False,
            journal_path=lane_path(journal_path, "win_streak"),
            state_path=lane_path(state_path, "win_streak"),
            strategy_factory=WinStreakConfig,
        ),
        PaperLaneSpec(
            lane_id="late_entry_5m",
            label="Late Entry 5m",
            enabled=False,  # 150s taker = worse than 120s (later entry = higher fill)
            journal_path=lane_path(journal_path, "late_entry_5m"),
            state_path=lane_path(state_path, "late_entry_5m"),
            strategy_factory=LateEntry5mConfig,
        ),
        PaperLaneSpec(
            lane_id="candle_sniper",
            label="Candle Sniper",
            enabled=True,  # 17 weighted voters, 30s taker entry, live-validating derivatives
            journal_path=lane_path(journal_path, "candle_sniper"),
            state_path=lane_path(state_path, "candle_sniper"),
            strategy_factory=CandleSniperConfig,
        ),
        PaperLaneSpec(
            lane_id="candle_sniper_maker",
            label="Candle Sniper Maker",
            enabled=False,  # KILLED: -$2.20 PnL, 18% fill rate, not filling
            journal_path=lane_path(journal_path, "candle_sniper_maker"),
            state_path=lane_path(state_path, "candle_sniper_maker"),
            strategy_factory=CandleSniperMakerConfig,
        ),
        PaperLaneSpec(
            lane_id="hourly_sniper_1h",
            label="Hourly Sniper 1h",
            enabled=True,  # HTF-specific: w_momentum 0.15, min_score 0.60, options boosted
            journal_path=lane_path(journal_path, "hourly_sniper_1h"),
            state_path=lane_path(state_path, "hourly_sniper_1h"),
            strategy_factory=HourlySniper1hConfig,
        ),
        PaperLaneSpec(
            lane_id="daily_sniper_1440",
            label="Daily Sniper",
            enabled=True,  # HTF-specific: options/sentiment heavy, momentum=0.08
            journal_path=lane_path(journal_path, "daily_sniper_1440"),
            state_path=lane_path(state_path, "daily_sniper_1440"),
            strategy_factory=DailySniper1440Config,
        ),
        PaperLaneSpec(
            lane_id="contrarian_extreme",
            label="Contrarian Extreme",
            enabled=True,  # Data: 42% DOWN rate at poly_mid>=0.90, EV=$0.36/trade at $0.05-0.10 fills
            journal_path=lane_path(journal_path, "contrarian_extreme"),
            state_path=lane_path(state_path, "contrarian_extreme"),
            strategy_factory=ContrarianExtremeConfig,
        ),
        # --- Maker variants of proven taker signals ---
        PaperLaneSpec(
            lane_id="voting_6_maker",
            label="Voting >=6 Maker",
            enabled=False,  # current sample: low fill rate and negative PnL despite >50% WR
            journal_path=lane_path(journal_path, "voting_6_maker"),
            state_path=lane_path(state_path, "voting_6_maker"),
            strategy_factory=Voting6MakerConfig,
        ),
        PaperLaneSpec(
            lane_id="strong_momentum_maker",
            label="Strong Mom Maker",
            enabled=False,  # KILLED: -$15 PnL despite 73% WR, Kelly oversizes losses
            journal_path=lane_path(journal_path, "strong_momentum_maker"),
            state_path=lane_path(state_path, "strong_momentum_maker"),
            strategy_factory=StrongMomentumMakerConfig,
        ),
        PaperLaneSpec(
            lane_id="hour_12_maker",
            label="Hour 12 Maker",
            enabled=False,  # P0: disabled — maker mode catastrophic (-$560 PnL, adverse selection)
            journal_path=lane_path(journal_path, "hour_12_maker"),
            state_path=lane_path(state_path, "hour_12_maker"),
            strategy_factory=Hour12MakerConfig,
        ),
    )


def _env_flag(name: str) -> bool:
    """Return True if the environment variable is set to a truthy value."""
    return os.environ.get(name, "").lower() in ("1", "true", "yes")


def build_lane_runtimes(
    settings: Settings,
    *,
    notifier: Any | None = None,
    derivatives_fetcher: Any | None = None,
) -> list[PaperLaneRuntime]:
    # --- Phase 1: adaptive voter weights (ADAPTIVE_WEIGHTS_ENABLED) ---
    weight_manager = None
    if _env_flag("ADAPTIVE_WEIGHTS_ENABLED"):
        from polybot.research.weight_manager import VoterWeightManager
        weight_manager = VoterWeightManager()
        wm_path = Path(settings.paper_trading_state_path).parent / "voter_weights.json"
        weight_manager.load_state(wm_path)
        logger.info("Phase 1: VoterWeightManager loaded from %s", wm_path)

    # --- Phase 2: regime routing (REGIME_ROUTING_ENABLED) ---
    regime_router = None
    if _env_flag("REGIME_ROUTING_ENABLED"):
        from polybot.research.regime_router import RegimeRouter
        regime_router = RegimeRouter()
        logger.info("Phase 2: RegimeRouter enabled")

    # --- Phase 4: Kelly position sizing (KELLY_SIZING_ENABLED) ---
    position_sizer = None
    if _env_flag("KELLY_SIZING_ENABLED"):
        from polybot.research.position_sizer import PositionSizer
        position_sizer = PositionSizer(bankroll=1000.0)
        logger.info("Phase 4: PositionSizer enabled (bankroll=$1000)")

    # --- Phase 5: lane consolidation (LANE_CONSOLIDATION_ENABLED) ---
    consolidation_enabled = _env_flag("LANE_CONSOLIDATION_ENABLED")
    consolidator = None
    if consolidation_enabled:
        from polybot.research.signal_consolidator import SignalConsolidator
        consolidator = SignalConsolidator()
        logger.info("Phase 5: SignalConsolidator enabled")

    runtimes: list[PaperLaneRuntime] = []
    for spec in build_lane_specs(
        journal_path=Path(settings.paper_trading_journal_path),
        state_path=Path(settings.paper_trading_state_path),
    ):
        if not spec.enabled:
            continue
        strategy = spec.strategy_factory()

        # Wire Phase 1+2 into strategies that support them
        if weight_manager is not None and hasattr(strategy, "weight_manager"):
            strategy.weight_manager = weight_manager
        elif weight_manager is not None and spec.lane_id in _SIMPLE_DIRECTIONAL_WEIGHT_LANES:
            strategy = _DirectionalVoteTrackingStrategy(
                lane_id=spec.lane_id,
                strategy=strategy,
                weight_manager=weight_manager,
            )
        if regime_router is not None and hasattr(strategy, "regime_router"):
            strategy.regime_router = regime_router

        # Register strategy for consolidation (Phase 5)
        if consolidator is not None:
            consolidator.register(spec.lane_id, strategy)

        store = PaperTradeStore(
            journal_path=spec.journal_path,
            state_path=spec.state_path,
        )
        store.load_state()
        engine = PaperTradingEngine(
            store=store,
            strategy=strategy,
            notifier=notifier,
            entry_time_s=settings.paper_trading_entry_time_s,
            flatten_time_s=settings.paper_trading_flatten_time_s,
            size_usd=settings.paper_trading_size_usd,
            size_shares=settings.paper_trading_size_shares,
            informed_alpha=0.15,
            latency_ms=settings.paper_trading_latency_ms,
            derivatives_fetcher=derivatives_fetcher,
            position_sizer=position_sizer,
        )
        # Maker lane treatment: disable scratch, bypass EV filter, tight spread
        _MAKER_LANES = {
            "candle_sniper_maker", "voting_6_maker", "strong_momentum_maker",
            "hour_12_maker", "spread_compression", "adverse_selection_regime",
        }
        if spec.lane_id in _MAKER_LANES:
            from polybot.research.post_fill_policy import PolicyParams
            engine.post_fill_policy_params = PolicyParams(
                scratch_edge_threshold=-999.0,
                scratch_markout_threshold_bps=-999.0,
                min_seconds_before_action=0.0,
            )
            engine.half_spread = 0.01  # ~$0.55 fills
            engine.max_entry_price = 0.95
            # NOTE: removed estimated_accuracy=1.0 override (2026-04-13)
            # The override was causing Kelly to bet $50+ on maker trades with
            # 40% actual WR, losing $625 in the second half of trading.
            # Maker lanes now use the same calibrated accuracy as taker lanes.
        runtimes.append(PaperLaneRuntime(spec=spec, store=store, engine=engine))

    # Phase 5: if consolidation is enabled, build a single consolidated engine
    # that replaces all individual engines
    if consolidator is not None and consolidator.strategy_count > 0 and runtimes:
        # Pick the most capable strategy as the consolidated engine base.
        # CandleSniperConfig supports weight_manager and regime_router and uses
        # 30s entry (where fill price is best).  Fall back to the first runtime
        # only if no CandleSniper lane was registered.
        from polybot.research.challenger_strategies import CandleSniperConfig as _CSC
        base_runtime = runtimes[0]
        for rt in runtimes:
            if isinstance(rt.engine.strategy, _CSC):
                base_runtime = rt
                break

        first = runtimes[0]  # for path derivation only
        consolidated_store = PaperTradeStore(
            journal_path=first.spec.journal_path.parent / "paper_trades_consolidated.jsonl",
            state_path=first.spec.state_path.parent / "paper_state_consolidated.json",
        )
        consolidated_store.load_state()
        consolidated_engine = PaperTradingEngine(
            store=consolidated_store,
            strategy=base_runtime.engine.strategy,
            notifier=notifier,
            entry_time_s=settings.paper_trading_entry_time_s,
            flatten_time_s=settings.paper_trading_flatten_time_s,
            size_usd=settings.paper_trading_size_usd,
            size_shares=settings.paper_trading_size_shares,
            informed_alpha=0.15,
            latency_ms=settings.paper_trading_latency_ms,
            derivatives_fetcher=derivatives_fetcher,
            position_sizer=position_sizer,
            consolidator=consolidator,
        )
        consolidated_spec = PaperLaneSpec(
            lane_id="consolidated",
            label="Consolidated",
            enabled=True,
            journal_path=consolidated_store._journal_path,
            state_path=consolidated_store._state_path,
            strategy_factory=base_runtime.spec.strategy_factory,
        )
        logger.info(
            "Phase 5: consolidated %d strategies into 1 engine",
            consolidator.strategy_count,
        )
        runtimes = [PaperLaneRuntime(
            spec=consolidated_spec, store=consolidated_store, engine=consolidated_engine,
        )]

    return runtimes


def register_lane_callbacks(recorder: Any, runtimes: list[PaperLaneRuntime]) -> None:
    """Fan one recorder out to every enabled paper-trading lane."""
    for runtime in runtimes:
        recorder.on_discovery(runtime.engine.on_discovery)
        recorder.on_entry(runtime.engine.on_entry)
        recorder.on_cycle(runtime.engine.check_fills)
        recorder.on_resolution(runtime.engine.on_resolution)


def build_live_engine(settings: Settings) -> Any | None:
    """Build a single live engine for the configured lane. Returns None if disabled.

    Kept for backward compatibility with __main__.py. Prefer build_live_engines()
    for multi-lane dry-run.
    """
    engines = build_live_engines(settings)
    return engines[0] if engines else None


def build_live_engines(settings: Settings, *, derivatives_fetcher: Any | None = None) -> list[Any]:
    """Build live trading engines — one per enabled lane in dry-run, one lane in real mode."""
    if not settings.live_trading_enabled:
        return []

    from pathlib import Path
    from py_clob_client.client import ClobClient
    from py_clob_client.clob_types import ApiCreds
    from polybot.research.live_trading_engine import LiveTradingEngine
    from polybot.research.live_trade_store import LiveTradeStore

    specs = build_lane_specs(
        journal_path=Path(settings.paper_trading_journal_path),
        state_path=Path(settings.paper_trading_state_path),
    )

    # Build CLOB client (shared across all engines)
    if settings.live_trading_dry_run:
        clob_client = ClobClient(host=settings.polymarket_host)
    else:
        if not settings.polymarket_private_key:
            logger.warning("LIVE: real mode requires POLYMARKET_PRIVATE_KEY, skipping")
            return []
        missing = [
            name
            for name, value in (
                ("POLYMARKET_API_KEY", settings.polymarket_api_key),
                ("POLYMARKET_SECRET", settings.polymarket_secret),
                ("POLYMARKET_PASSPHRASE", settings.polymarket_passphrase),
            )
            if not value
        ]
        if missing:
            logger.warning("LIVE: real mode missing %s, skipping", ", ".join(missing))
            return []

        creds = ApiCreds(
            api_key=settings.polymarket_api_key,
            api_secret=settings.polymarket_secret,
            api_passphrase=settings.polymarket_passphrase,
        )
        clob_client = ClobClient(
            host=settings.polymarket_host,
            chain_id=settings.polymarket_chain_id,
            key=settings.polymarket_private_key,
            creds=creds,
            funder=settings.polymarket_funder or None,
        )

    # In real mode: only the configured lane. In dry-run: all enabled lanes.
    if settings.live_trading_dry_run:
        target_specs = [s for s in specs if s.enabled]
    else:
        lane_id = settings.live_trading_lane
        target_specs = [s for s in specs if s.lane_id == lane_id]
        if not target_specs:
            logger.error("LIVE: lane '%s' not found in registry", lane_id)
            return []

    # Base paths for live journals
    live_journal = Path(settings.live_trading_journal_path)
    live_state = Path(settings.live_trading_state_path)

    engines: list[Any] = []
    for spec in target_specs:
        # Per-lane journal: data/live_trades_<lane_id>.jsonl
        if len(target_specs) == 1:
            j_path = live_journal
            s_path = live_state
        else:
            j_path = lane_path(live_journal, spec.lane_id)
            s_path = lane_path(live_state, spec.lane_id)

        store = LiveTradeStore(journal_path=j_path, state_path=s_path)
        store.load_state()

        strategy = spec.strategy_factory()
        engine = LiveTradingEngine(
            store=store,
            strategy=strategy,
            clob_client=clob_client,
            size_shares=settings.live_trading_size_shares,
            daily_loss_pct=settings.live_trading_daily_loss_pct,
            dry_run=settings.live_trading_dry_run,
            derivatives_fetcher=derivatives_fetcher,
        )

        if not engine.validate_startup():
            logger.error("LIVE: startup validation FAILED for lane %s, skipping", spec.lane_id)
            continue

        logger.info(
            "LIVE: engine ready — lane=%s, dry_run=%s, size=%.1f shares",
            spec.lane_id, settings.live_trading_dry_run, settings.live_trading_size_shares,
        )
        engines.append(engine)

    return engines


def register_live_callbacks(recorder: Any, engine: Any) -> None:
    """Wire live engine to recorder callbacks."""
    recorder.on_entry(engine.on_entry)
    recorder.on_cycle(engine.check_fills)
    recorder.on_resolution(engine.on_resolution)
