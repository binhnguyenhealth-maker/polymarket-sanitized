from __future__ import annotations

from hyperliquid_mm.features.inventory_features import inventory_skew_bps


def compute_inventory_skew(
    fair_value: float,
    inventory_notional: float,
    *,
    max_position_notional: float,
    inventory_penalty_bps: float,
) -> tuple[float, float]:
    skew_bps = inventory_skew_bps(
        inventory_notional,
        max_position_notional=max_position_notional,
        inventory_penalty_bps=inventory_penalty_bps,
    )
    return fair_value * skew_bps / 10_000.0, skew_bps
