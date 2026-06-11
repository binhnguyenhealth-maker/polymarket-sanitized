"""Phase 0.3B regression test — ``scripts/fetch_binance_klines.combine_raw_parquets``.

Locks the Phase 0 fix: combine defaults to globbing the entire cache
directory. Previously the function took ``dates`` as a required driver and
skipped any cached parquet outside that list, which silently dropped earlier
days whenever somebody ran a partial rebuild.

Tests:

1. With no asset/date filters, combine returns all cached rows regardless
   of which dates are in the cache.
2. Date filter only filters when explicitly passed.
3. Asset filter still works as expected.
4. Round-trip a multi-day build: write 3 per-day parquets, combine, verify
   every day is present.
5. Non-matching files (e.g. malformed names, derivatives sidecar parquets)
   are skipped silently, not crashed.
"""
from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "fetch_binance_klines.py"


def _load_module():
    """Register the module in sys.modules so any future dataclasses introspect correctly."""
    spec = importlib.util.spec_from_file_location("fetch_binance_klines", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fetch_binance_klines"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_kline_parquet(path: Path, asset: str, date_str: str):
    """Create a fake per-day parquet with 3 synthetic bars for one asset."""
    day_start = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    base_ms = int(day_start.timestamp() * 1000)
    df = pd.DataFrame(
        {
            "asset": [asset, asset, asset],
            "open_time_ms": [base_ms, base_ms + 60_000, base_ms + 120_000],
            "open": [100.0, 101.0, 102.0],
            "high": [101.5, 102.5, 103.5],
            "low": [99.5, 100.5, 101.5],
            "close": [101.0, 102.0, 103.0],
            "volume": [1.0, 2.0, 3.0],
            "close_time_ms": [base_ms + 59_999, base_ms + 119_999, base_ms + 179_999],
            "quote_volume": [100.0, 200.0, 300.0],
            "n_trades": [10, 20, 30],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def test_combine_defaults_to_full_cache(tmp_path):
    """The fix: with dates=None and assets=None, combine reads every cache file."""
    mod = _load_module()
    raw_dir = tmp_path / "binance_raw"
    # Seed 3 days, 2 assets — 6 files total
    for date_str in ["2026-04-10", "2026-04-11", "2026-04-12"]:
        for asset in ["btc", "eth"]:
            _make_fake_kline_parquet(raw_dir / f"{asset}_{date_str}.parquet", asset, date_str)

    df = mod.combine_raw_parquets(assets=None, dates=None, raw_dir=raw_dir)
    # 3 rows per file * 6 files = 18 rows
    assert len(df) == 18, f"expected 18 rows from 6 files, got {len(df)}"
    assert set(df["asset"].unique()) == {"btc", "eth"}
    # Every day should be represented
    unique_dates = sorted(
        pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
        .dt.strftime("%Y-%m-%d")
        .unique()
    )
    assert unique_dates == ["2026-04-10", "2026-04-11", "2026-04-12"]


def test_combine_date_filter_is_optional(tmp_path):
    """When dates filter is passed, only matching days included. When None, all included."""
    mod = _load_module()
    raw_dir = tmp_path / "binance_raw"
    for date_str in ["2026-04-10", "2026-04-11", "2026-04-12"]:
        _make_fake_kline_parquet(raw_dir / f"btc_{date_str}.parquet", "btc", date_str)

    # Filter to one day only
    only_apr11 = [datetime.strptime("2026-04-11", "%Y-%m-%d").replace(tzinfo=timezone.utc)]
    filtered = mod.combine_raw_parquets(assets=None, dates=only_apr11, raw_dir=raw_dir)
    assert len(filtered) == 3  # 3 bars for one day

    # No filter = all days
    full = mod.combine_raw_parquets(assets=None, dates=None, raw_dir=raw_dir)
    assert len(full) == 9  # 3 days * 3 bars


def test_combine_asset_filter(tmp_path):
    """Asset filter restricts to named assets only."""
    mod = _load_module()
    raw_dir = tmp_path / "binance_raw"
    _make_fake_kline_parquet(raw_dir / "btc_2026-04-10.parquet", "btc", "2026-04-10")
    _make_fake_kline_parquet(raw_dir / "eth_2026-04-10.parquet", "eth", "2026-04-10")
    _make_fake_kline_parquet(raw_dir / "sol_2026-04-10.parquet", "sol", "2026-04-10")

    df_btc_only = mod.combine_raw_parquets(assets=["btc"], dates=None, raw_dir=raw_dir)
    assert df_btc_only["asset"].unique().tolist() == ["btc"]
    assert len(df_btc_only) == 3

    df_btc_eth = mod.combine_raw_parquets(assets=["btc", "eth"], dates=None, raw_dir=raw_dir)
    assert set(df_btc_eth["asset"].unique()) == {"btc", "eth"}
    assert len(df_btc_eth) == 6


def test_combine_round_trip_partial_rebuild(tmp_path):
    """Reproduce the exact Phase 5 bug scenario.

    Setup: cache has 3 cached days (Apr 10, 11, 12).
    Previously: running with ``dates=[Apr 12]`` would drop Apr 10 and 11.
    After fix: the CLI ``dates`` argument should NOT reach combine at all
    (main() passes None); this test confirms combine produces the full cache
    when given None, which is what main() now passes.
    """
    mod = _load_module()
    raw_dir = tmp_path / "binance_raw"
    for date_str in ["2026-04-10", "2026-04-11", "2026-04-12"]:
        _make_fake_kline_parquet(raw_dir / f"btc_{date_str}.parquet", "btc", date_str)

    df = mod.combine_raw_parquets(assets=["btc"], dates=None, raw_dir=raw_dir)
    dates_present = sorted(
        pd.to_datetime(df["open_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d").unique()
    )
    assert dates_present == ["2026-04-10", "2026-04-11", "2026-04-12"], (
        "partial rebuild regression: earlier days dropped from combined parquet"
    )


def test_combine_ignores_unrelated_files(tmp_path):
    """Files that don't match ``<asset>_<YYYY-MM-DD>.parquet`` are skipped."""
    mod = _load_module()
    raw_dir = tmp_path / "binance_raw"
    # Valid file
    _make_fake_kline_parquet(raw_dir / "btc_2026-04-10.parquet", "btc", "2026-04-10")
    # Non-matching files that should be silently ignored
    (raw_dir / "derivatives_cache.parquet").write_bytes(b"fake")
    (raw_dir / "README.md").write_text("notes")
    (raw_dir / "malformed.parquet").write_bytes(b"fake")

    df = mod.combine_raw_parquets(assets=None, dates=None, raw_dir=raw_dir)
    assert len(df) == 3
    assert df["asset"].unique().tolist() == ["btc"]


def test_combine_errors_when_cache_empty(tmp_path):
    """Empty cache → helpful SystemExit, not silent empty DataFrame."""
    mod = _load_module()
    raw_dir = tmp_path / "binance_raw"
    raw_dir.mkdir()
    with pytest.raises(SystemExit):
        mod.combine_raw_parquets(assets=None, dates=None, raw_dir=raw_dir)
