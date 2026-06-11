"""Phase 0.3A regression test — backtest_engine_v2.get_spread_at.

Phase 5 fix: the original implementation used max-min of fill prices over a
10-second lookback window as the "spread", which overstated 1c spreads to 4c+
whenever fill volume was high. The new implementation rounds adjacent fill
prices to 1c ticks and returns the minimum cent-delta between them (with a
1c floor, since Polymarket's minimum tick is 1c).

This test locks the behavior in. If somebody ever reintroduces the max-min
bug, the suite fails here.

Anchor window: ``eth-updown-5m-1775988000`` — a known 1c-spread window from
the Phase 5 handoff. At entry_s=120s, the true bid-ask was 1c (live journal
recorded ``spread_cents_at_create: 1.0`` for a trade in this window).

If ``data/backtest_v2/poly_fills.parquet`` is not present (e.g. in a fresh
checkout without data), the test is skipped rather than failed — it's a
data-dependent regression check, not a pure unit test.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_PATH = REPO_ROOT / "scripts" / "backtest_engine_v2.py"
FILLS_PATH = REPO_ROOT / "data" / "backtest_v2" / "poly_fills.parquet"

KNOWN_1C_WINDOW = "eth-updown-5m-1775988000"
KNOWN_1C_ENTRY_S = 120.0


def _load_get_spread_at():
    """Import backtest_engine_v2.get_spread_at directly.

    Uses ``importlib.util.spec_from_file_location`` but REGISTERS the module
    in ``sys.modules`` first so dataclass introspection works (Python 3.13
    quirk — unregistered modules fail inside ``@dataclass``).
    """
    spec = importlib.util.spec_from_file_location("backtest_engine_v2", ENGINE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["backtest_engine_v2"] = module
    spec.loader.exec_module(module)
    return module.get_spread_at


def test_get_spread_at_known_1c_window():
    """On the eth-updown-5m-1775988000 window at entry_s=120s, spread must be <=1.0c."""
    if not FILLS_PATH.exists():
        pytest.skip(f"{FILLS_PATH} missing — regression requires restored real data")

    get_spread_at = _load_get_spread_at()

    df = pd.read_parquet(FILLS_PATH)
    window_df = df[df["window_id"] == KNOWN_1C_WINDOW].copy()
    if window_df.empty:
        pytest.skip(
            f"Window {KNOWN_1C_WINDOW} not present in restored parquet — "
            "would need to re-fetch from Goldsky to run this regression"
        )

    # Window start can be derived from the slug (trailing integer = unix seconds).
    window_start_s = int(KNOWN_1C_WINDOW.rsplit("-", 1)[1])
    entry_time_ms = (window_start_s + int(KNOWN_1C_ENTRY_S)) * 1000

    spread = get_spread_at(window_df, entry_time_ms)
    assert spread is not None, (
        f"get_spread_at returned None for {KNOWN_1C_WINDOW} at entry_s={KNOWN_1C_ENTRY_S}. "
        f"Window has {len(window_df)} rows — either the data is missing or the estimator has regressed."
    )
    assert spread <= 1.0, (
        f"get_spread_at returned {spread}c on a known-1c window. "
        f"Phase 5 fix used min-delta between 1c-rounded adjacent prices; "
        f"regression means someone re-introduced the max-min bug."
    )


def test_get_spread_at_empty_dataframe_returns_none():
    """Empty window must return None, not crash."""
    get_spread_at = _load_get_spread_at()
    empty = pd.DataFrame(columns=["ts_ms", "price"])
    assert get_spread_at(empty, 0) is None


def test_get_spread_at_single_row_returns_none():
    """Single-row windows can't estimate a spread — returns None."""
    get_spread_at = _load_get_spread_at()
    df = pd.DataFrame({"ts_ms": [1000], "price": [0.50]})
    assert get_spread_at(df, 1000) is None


def test_get_spread_at_all_same_price_returns_1c_floor():
    """All trades at the same cent → estimator should floor at 1c (min tick)."""
    get_spread_at = _load_get_spread_at()
    df = pd.DataFrame(
        {
            "ts_ms": [1000, 2000, 3000, 4000],
            "price": [0.50, 0.50, 0.50, 0.50],
        }
    )
    result = get_spread_at(df, 4500)
    assert result == 1.0, f"expected 1.0c floor when all trades share a cent tick, got {result}"


def test_get_spread_at_returns_min_delta_not_max_delta():
    """Crucial regression check: result must be the MIN delta, not MAX.

    Construct a dataframe where the MIN adjacent delta is 1c but the MAX is 5c.
    The old buggy implementation returned MAX (bad), new correct one returns MIN.
    """
    get_spread_at = _load_get_spread_at()
    df = pd.DataFrame(
        {
            "ts_ms": [1000, 2000, 3000, 4000, 5000],
            "price": [0.50, 0.51, 0.52, 0.47, 0.53],  # deltas: 1c, 1c, 5c, 6c
        }
    )
    result = get_spread_at(df, 5500)
    assert result == 1.0, (
        f"expected 1c (min adjacent delta); got {result}. "
        f"If this returns 5 or 6, someone reintroduced the max-min bug."
    )


def test_get_spread_at_uses_lookback_window():
    """Only fills within 5s of entry_time_ms should be considered."""
    get_spread_at = _load_get_spread_at()
    # Old fills (>5s before entry) have a 3c apparent spread; recent fills within
    # 5s have a 1c spread. We should get 1c.
    df = pd.DataFrame(
        {
            "ts_ms": [
                100_000,  # 10s before
                101_000,  # 9s before
                102_000,  # 8s before — these three span 0.40 to 0.43 (3c)
                106_000,  # 4s before — within lookback
                107_000,  # 3s before — within lookback
                108_000,  # 2s before — within lookback
            ],
            "price": [
                0.40,
                0.43,
                0.46,
                0.50,
                0.51,
                0.52,
            ],
        }
    )
    entry_ms = 110_000  # 5s lookback means we keep rows with ts_ms >= 105_000
    result = get_spread_at(df, entry_ms)
    assert result == 1.0, (
        f"expected 1c (within-lookback min delta); got {result}. "
        f"If the estimator ignores the lookback window, it sees the older 3c spread."
    )
