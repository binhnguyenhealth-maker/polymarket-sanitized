from __future__ import annotations

from polybot.config import Settings
from polybot.domain import Action, CostEstimate, Lane, MarketSnapshot
from polybot.utils import clamp as _clamp

# ---------------------------------------------------------------------------
# Polymarket taker-fee parameters (April 2026)
#
# New formula (linear, no exponent):
#   fee_per_share = feeRate × p × (1 - p)
#
# Crypto markets:  feeRate = 0.072
#   Fee peaks at ~1.8% when p = 0.50
# Sports markets:  feeRate = 0.03
#   Fee peaks at ~0.75% when p = 0.50
# Event markets:   feeRate = 0.04-0.05 (varies by category)
# Geopolitics:     fee-free (0%)
#
# Maker rebate rates by category.
# ---------------------------------------------------------------------------

CRYPTO_FEE_RATE: float = 0.072
SPORT_FEE_RATE: float = 0.03
EVENT_FEE_RATE: float = 0.04

CRYPTO_MAKER_REBATE_RATE: float = 0.20
SPORT_MAKER_REBATE_RATE: float = 0.25
EVENT_MAKER_REBATE_RATE: float = 0.25


def _clamp_price(price: float) -> float:
    return _clamp(price, 0.01, 0.99)


def _normalize_lane(lane: Lane | str | None = None, fee_tier: Lane | str | None = None) -> Lane:
    tier = fee_tier if fee_tier is not None else lane
    if tier is None:
        return Lane.FAST
    if isinstance(tier, Lane):
        return tier
    try:
        return Lane(str(tier).lower())
    except ValueError as exc:
        raise ValueError(f"Unsupported fee tier {tier!r}.") from exc


def _fee_parameters(lane: Lane | str | None = None, fee_tier: Lane | str | None = None) -> tuple[float, int]:
    normalized = _normalize_lane(lane=lane, fee_tier=fee_tier)
    if normalized == Lane.FAST:
        return CRYPTO_FEE_RATE, 1
    if normalized == Lane.SPORT:
        return SPORT_FEE_RATE, 1
    return EVENT_FEE_RATE, 1


def dynamic_taker_fee_rate(
    price: float,
    fee_rate: float | None = None,
    exponent: int | None = None,
    *,
    lane: Lane | str | None = None,
    fee_tier: Lane | str | None = None,
) -> float:
    """Return the taker-fee curve multiplier for the selected lane.

    The full fee per share is:
        p * dynamic_taker_fee_rate(...)

    New formula (April 2026): fee = feeRate × p × (1-p)
    So rate = feeRate × (1-p), and fee_per_share = p × rate.

    Examples (crypto, feeRate=0.072):
        p = 0.50  ->  1.80%  (fee/share = $0.009)
        p = 0.40  ->  1.73%  (fee/share = $0.00691)
        p = 0.30  ->  1.51%  (fee/share = $0.00454)
        p = 0.20  ->  1.15%  (fee/share = $0.00230)
        p = 0.10  ->  0.65%  (fee/share = $0.00065)
    """
    default_fee_rate, default_exponent = _fee_parameters(lane=lane, fee_tier=fee_tier)
    fee_rate = default_fee_rate if fee_rate is None else fee_rate
    exponent = default_exponent if exponent is None else exponent
    if fee_rate <= 0.0:
        return 0.0
    if price == 0.0 or price == 1.0:
        return 0.0
    p = _clamp_price(price)
    return fee_rate * (p * (1.0 - p)) ** exponent


def maker_rebate_rate(lane: Lane) -> float:
    """Return the maker rebate percentage for the given market lane."""
    normalized = _normalize_lane(lane=lane)
    if normalized == Lane.FAST:
        return CRYPTO_MAKER_REBATE_RATE
    if normalized == Lane.SPORT:
        return SPORT_MAKER_REBATE_RATE
    return EVENT_MAKER_REBATE_RATE


def _taker_fee_amount(price: float, lane: Lane) -> float:
    if price == 0.0 or price == 1.0:
        return 0.0
    p = _clamp_price(price)
    return p * dynamic_taker_fee_rate(p, lane=lane)


def _maker_rebate_amount(price: float, lane: Lane) -> float:
    return _taker_fee_amount(price, lane) * maker_rebate_rate(lane)


def net_maker_cost(
    entry_price: float,
    exit_price: float,
    lane: Lane,
    *,
    entry_is_taker: bool = False,
    exit_is_taker: bool = False,
) -> float:
    """Estimate net round-trip cost for a maker position.

    Negative values mean spread capture and maker rebates outweigh taker fees.
    """
    entry = _clamp_price(entry_price)
    exit_ = _clamp_price(exit_price)
    spread_cost = entry - exit_
    entry_fee = _taker_fee_amount(entry, lane) if entry_is_taker else -_maker_rebate_amount(entry, lane)
    exit_fee = _taker_fee_amount(exit_, lane) if exit_is_taker else -_maker_rebate_amount(exit_, lane)
    return spread_cost + entry_fee + exit_fee


def estimate_maker_round_trip_fee(
    price: float,
    size_shares: float,
    fee_rate: float,
    fee_exponent: int,
) -> float:
    """Estimate the round-trip fee cost for a maker quote at a given price.

    For a two-sided maker, we need to cover fees on both legs:
    - Entry leg: if we're a maker (resting order), we pay 0 fee and may get a rebate
    - Exit leg: depends on whether exit is maker or taker

    Conservative estimate: assume exit is taker (worst case).
    Returns the minimum spread needed to break even after fees.
    """
    if fee_rate <= 0.0 or price <= 0.0 or price >= 1.0:
        return 0.0

    p = _clamp_price(price)
    # Taker fee per share at this price
    taker_fee_per_share = fee_rate * (p * (1.0 - p)) ** fee_exponent

    # Round-trip: entry is maker (0 fee), exit is taker (worst case)
    # Minimum spread per share to break even = taker_fee_per_share
    return taker_fee_per_share


ALLOWED_FEE_SOURCES: frozenset[str] = frozenset(
    {"gamma", "family_lane_fallback", "unknown"}
)


def get_market_fee_params(raw: dict) -> tuple[float, int, str]:
    """Parse fee parameters from a Gamma-style raw market dict.

    Returns `(fee_rate, fee_exponent, fee_source)`, where `fee_source` is
    one of `"gamma"` (caller supplied `feeRate` explicitly — including
    `feeRate=0`), `"family_lane_fallback"` (supplied only a lane, lane
    default applied), or `"unknown"` (no usable information).

    Invariants (per `coordination/wave2_fee_semantics_patch_spec_2026-04-22.md`
    §3):
      1. Explicit `feeRate=0` wins over lane fallback.
      2. `feeExponent` is preserved when fee_rate is explicit.
      3. `(0.0, 0, "unknown")` is the unambiguous "no information" marker.
      4. `feeRate=None` is treated as missing, not explicit zero.
      5. Negative `feeRate` raises `ValueError`.
    """
    # --- stage 1: detect explicit fee fields, respecting None-as-missing ---
    fee_rate_raw = None
    fee_exp_raw = None
    for key in ("fee_rate", "feeRate"):
        if key in raw and raw[key] is not None:
            fee_rate_raw = raw[key]
            break
    for key in ("fee_exponent", "feeExponent"):
        if key in raw and raw[key] is not None:
            fee_exp_raw = raw[key]
            break

    # --- stage 2: explicit fee path (Case A or B of the spec §3) ---
    if fee_rate_raw is not None:
        try:
            fee_rate = float(fee_rate_raw)
        except (TypeError, ValueError):
            fee_rate = 0.0
        if fee_rate < 0.0:
            raise ValueError(
                f"Negative feeRate not supported: {fee_rate_raw!r}"
            )
        if fee_exp_raw is not None:
            try:
                fee_exponent = int(fee_exp_raw)
            except (TypeError, ValueError):
                fee_exponent = 1 if fee_rate > 0 else 0
        else:
            fee_exponent = 1 if fee_rate > 0 else 0
        return fee_rate, fee_exponent, "gamma"

    # --- stage 3: lane fallback (Case C of the spec §3) ---
    lane_str = raw.get("lane") or raw.get("fee_tier") or ""
    if lane_str:
        try:
            fee_rate, fee_exponent = _fee_parameters(lane=lane_str)
            return fee_rate, fee_exponent, "family_lane_fallback"
        except ValueError:
            pass

    # --- stage 4: unknown (Case D of the spec §3) ---
    return 0.0, 0, "unknown"


class CostModel:
    """Estimate round-trip trading costs with Polymarket's March 2026 fee model.

    The model accounts for:
      1. Taker fee  — lane-specific dynamic fee for crypto and sport, zero for event
      2. Slippage   — fraction of the current spread
      3. Safety margin — fixed buffer in basis points
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def estimate(
        self,
        snapshot: MarketSnapshot,
        action: Action,
        gross_edge: float,
    ) -> CostEstimate:
        entry_price = (
            snapshot.best_ask
            if action == Action.BUY_YES
            else max(1.0 - snapshot.best_bid, 0.0)
        )

        # Model the entry leg as taker-like. Resting exit assumptions remain in
        # strategy/PnL logic; this estimate is just the up-front gate.
        expected_fee = _taker_fee_amount(entry_price, snapshot.lane)

        # --- Slippage ---
        slippage = max(snapshot.spread * self.settings.slippage_spread_factor, 0.0005)

        # --- Safety margin ---
        safety_margin = self.settings.safety_margin_bps / 10_000.0

        total_cost = expected_fee + slippage + safety_margin

        return CostEstimate(
            expected_fee=expected_fee,
            slippage=slippage,
            safety_margin=safety_margin,
            total_cost=total_cost,
            gross_edge=gross_edge,
            net_edge=gross_edge - total_cost,
        )

    @staticmethod
    def should_trade(cost: CostEstimate) -> bool:
        """Gate: only trade when expected net edge is positive after all costs."""
        return cost.net_edge > 0.0
