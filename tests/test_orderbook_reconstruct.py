"""Phase 0.3D tests — observations-book index builder + orderbook_reconstruct.

Covers:

1. ``scripts/build_observations_book_index.build_index`` streams a fake
   observations JSONL and emits one parquet row per window with the expected
   schema and per-window summary stats.
2. ``scripts/orderbook_reconstruct.get_book_at`` resolves the primary path
   (observations index) when a window is present.
3. ``get_book_at`` falls back to fills-derived heuristic when the window is
   not in the index.
4. ``get_book_at`` returns None when neither source can help.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_observations_book_index.py"
RECONSTRUCT_SCRIPT = REPO_ROOT / "scripts" / "orderbook_reconstruct.py"


def _load(script_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_fake_observation_jsonl(path: Path, windows: list[dict]):
    """Write a fake observations JSONL with one event per entry in ``windows``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for w in windows:
            f.write(json.dumps(w) + "\n")


def _make_fake_window_event(
    window_id: str,
    asset: str,
    duration: int,
    ts_iso_start: str,
    ts_iso_end: str,
    resolution: str,
    bids: list[float],
    asks: list[float],
    bid_depths: list[float],
    ask_depths: list[float],
) -> dict:
    mids = [(b + a) / 2 for b, a in zip(bids, asks)]
    spreads = [(a - b) * 100 for b, a in zip(bids, asks)]
    return {
        "asset": asset,
        "duration_minutes": duration,
        "window_id": window_id,
        "window_start": ts_iso_start,
        "window_end": ts_iso_end,
        "resolution": resolution,
        "polymarket_best_bid": bids,
        "polymarket_best_ask": asks,
        "polymarket_mid": mids,
        "polymarket_bid_depth": bid_depths,
        "polymarket_ask_depth": ask_depths,
        "n_polymarket_ticks": len(bids),
        "avg_spread_cents": sum(spreads) / len(spreads) if spreads else 0.0,
        "avg_bid_depth_shares": sum(bid_depths) / len(bid_depths) if bid_depths else 0.0,
        "avg_ask_depth_shares": sum(ask_depths) / len(ask_depths) if ask_depths else 0.0,
    }


# ── build_index ─────────────────────────────────────────────────────


def test_build_index_extracts_per_window_summary(tmp_path):
    build_mod = _load(BUILD_SCRIPT, "build_observations_book_index")

    windows = [
        _make_fake_window_event(
            window_id="btc-updown-5m-1775779200",
            asset="btc",
            duration=5,
            ts_iso_start="2026-04-10T00:00:00+00:00",
            ts_iso_end="2026-04-10T00:05:00+00:00",
            resolution="UP",
            bids=[0.50, 0.51, 0.52],
            asks=[0.52, 0.53, 0.54],
            bid_depths=[100, 110, 120],
            ask_depths=[90, 95, 105],
        ),
        _make_fake_window_event(
            window_id="eth-updown-5m-1775779500",
            asset="eth",
            duration=5,
            ts_iso_start="2026-04-10T00:05:00+00:00",
            ts_iso_end="2026-04-10T00:10:00+00:00",
            resolution="DOWN",
            bids=[0.30, 0.28, 0.26],
            asks=[0.34, 0.32, 0.30],
            bid_depths=[50, 60, 55],
            ask_depths=[45, 50, 55],
        ),
    ]
    input_path = tmp_path / "obs.jsonl"
    output_path = tmp_path / "index.parquet"
    _write_fake_observation_jsonl(input_path, windows)

    n = build_mod.build_index(input_path, output_path)
    assert n == 2
    assert output_path.exists()

    df = pd.read_parquet(output_path)
    assert len(df) == 2
    assert set(df["window_id"]) == {
        "btc-updown-5m-1775779200",
        "eth-updown-5m-1775779500",
    }

    btc = df[df["window_id"] == "btc-updown-5m-1775779200"].iloc[0]
    assert btc["asset"] == "btc"
    assert btc["duration_minutes"] == 5
    assert btc["resolution"] == "UP"
    assert btc["median_best_bid"] == 0.51  # median of [0.50, 0.51, 0.52]
    assert btc["median_best_ask"] == 0.53  # median of [0.52, 0.53, 0.54]
    assert btc["first_best_bid"] == 0.50
    assert btc["last_best_bid"] == 0.52
    assert btc["n_polymarket_ticks"] == 3


def test_build_index_respects_limit(tmp_path):
    build_mod = _load(BUILD_SCRIPT, "build_observations_book_index")

    windows = [
        _make_fake_window_event(
            window_id=f"btc-updown-5m-{1775779200 + i * 300}",
            asset="btc",
            duration=5,
            ts_iso_start="2026-04-10T00:00:00+00:00",
            ts_iso_end="2026-04-10T00:05:00+00:00",
            resolution="UP",
            bids=[0.50],
            asks=[0.52],
            bid_depths=[100],
            ask_depths=[90],
        )
        for i in range(10)
    ]
    input_path = tmp_path / "obs.jsonl"
    output_path = tmp_path / "index.parquet"
    _write_fake_observation_jsonl(input_path, windows)

    n = build_mod.build_index(input_path, output_path, limit=3)
    assert n == 3


def test_build_index_handles_production_ts_value_pairs(tmp_path):
    """Production observations store each polymarket tick as ``[ts_ms, value]``
    pairs, not scalar floats. The builder must unpack the second element.
    """
    build_mod = _load(BUILD_SCRIPT, "build_observations_book_index")

    # Simulate the real production shape: lists of [ts_ms, value] pairs.
    event = {
        "asset": "btc",
        "duration_minutes": 5,
        "window_id": "btc-updown-5m-1775779200",
        "window_start": "2026-04-10T00:00:00+00:00",
        "window_end": "2026-04-10T00:05:00+00:00",
        "resolution": "UP",
        "polymarket_best_bid": [
            [1775779200100, 0.50],
            [1775779200200, 0.51],
            [1775779200300, 0.52],
        ],
        "polymarket_best_ask": [
            [1775779200100, 0.52],
            [1775779200200, 0.53],
            [1775779200300, 0.54],
        ],
        "polymarket_mid": [
            [1775779200100, 0.51],
            [1775779200200, 0.52],
            [1775779200300, 0.53],
        ],
        "polymarket_bid_depth": [
            [1775779200100, 100],
            [1775779200200, 110],
            [1775779200300, 120],
        ],
        "polymarket_ask_depth": [
            [1775779200100, 90],
            [1775779200200, 95],
            [1775779200300, 105],
        ],
        "n_polymarket_ticks": 3,
        "avg_spread_cents": 2.0,
        "avg_bid_depth_shares": 110,
        "avg_ask_depth_shares": 97,
    }
    input_path = tmp_path / "obs.jsonl"
    output_path = tmp_path / "index.parquet"
    _write_fake_observation_jsonl(input_path, [event])

    n = build_mod.build_index(input_path, output_path)
    assert n == 1

    df = pd.read_parquet(output_path)
    row = df.iloc[0]
    assert row["median_best_bid"] == 0.51
    assert row["median_best_ask"] == 0.53
    assert row["first_best_bid"] == 0.50
    assert row["last_best_bid"] == 0.52
    assert row["median_bid_depth"] == 110.0


def test_build_index_handles_empty_ticks(tmp_path):
    """A window with empty polymarket_* lists should still produce a row (medians=None)."""
    build_mod = _load(BUILD_SCRIPT, "build_observations_book_index")

    event = _make_fake_window_event(
        "btc-updown-5m-1775779200",
        "btc",
        5,
        "2026-04-10T00:00:00+00:00",
        "2026-04-10T00:05:00+00:00",
        "UP",
        bids=[],
        asks=[],
        bid_depths=[],
        ask_depths=[],
    )
    input_path = tmp_path / "obs.jsonl"
    output_path = tmp_path / "index.parquet"
    _write_fake_observation_jsonl(input_path, [event])

    n = build_mod.build_index(input_path, output_path)
    assert n == 1
    df = pd.read_parquet(output_path)
    row = df.iloc[0]
    assert row["n_polymarket_ticks"] == 0
    assert pd.isna(row["median_best_bid"])
    assert pd.isna(row["median_best_ask"])
    # Aggregate fields are 0 because there's nothing to average
    assert row["avg_spread_cents"] == 0.0


# ── get_book_at (primary path via index) ───────────────────────────


def test_get_book_at_uses_observations_index(tmp_path):
    """When the window is in the index, primary path returns ``source=observations_index``."""
    recon = _load(RECONSTRUCT_SCRIPT, "orderbook_reconstruct")
    build_mod = _load(BUILD_SCRIPT, "build_observations_book_index")

    event = _make_fake_window_event(
        "btc-updown-5m-1775779200",
        "btc",
        5,
        "2026-04-10T00:00:00+00:00",
        "2026-04-10T00:05:00+00:00",
        "UP",
        bids=[0.50, 0.51, 0.52],
        asks=[0.52, 0.53, 0.54],
        bid_depths=[100, 110, 120],
        ask_depths=[90, 95, 105],
    )
    input_path = tmp_path / "obs.jsonl"
    index_path = tmp_path / "index.parquet"
    _write_fake_observation_jsonl(input_path, [event])
    build_mod.build_index(input_path, index_path)

    recon.reset_caches()  # ensure we pick up the fresh index
    result = recon.get_book_at(
        "btc-updown-5m-1775779200",
        ts_ms=1775779260 * 1000,  # 60s into the window
        index_path=index_path,
        fills_path=tmp_path / "no_such_fills.parquet",
    )
    assert result is not None
    assert result["source"] == "observations_index"
    assert result["confidence"] == "high"
    assert result["best_bid"] == 0.51
    assert result["best_ask"] == 0.53
    assert result["spread_cents"] == pytest.approx(2.0, abs=0.01)
    # mid should be the median of mids = (0.51+0.52+0.53)/1 ≈ 0.52
    assert result["mid"] == pytest.approx(0.52, abs=0.01)


def test_get_book_at_falls_back_when_index_missing_window(tmp_path):
    """When window is not in the index, fall back to fills-derived heuristic."""
    recon = _load(RECONSTRUCT_SCRIPT, "orderbook_reconstruct")

    # Empty index
    empty_index_path = tmp_path / "empty_index.parquet"
    pd.DataFrame(
        {
            "window_id": pd.Series([], dtype="string"),
            "asset": pd.Series([], dtype="string"),
            "duration_minutes": pd.Series([], dtype="int32"),
            "window_start_ms": pd.Series([], dtype="int64"),
            "window_end_ms": pd.Series([], dtype="int64"),
            "resolution": pd.Series([], dtype="string"),
            "n_polymarket_ticks": pd.Series([], dtype="int64"),
            "avg_spread_cents": pd.Series([], dtype="float64"),
            "avg_bid_depth_shares": pd.Series([], dtype="float64"),
            "avg_ask_depth_shares": pd.Series([], dtype="float64"),
            "median_best_bid": pd.Series([], dtype="float64"),
            "median_best_ask": pd.Series([], dtype="float64"),
            "median_mid": pd.Series([], dtype="float64"),
            "median_bid_depth": pd.Series([], dtype="float64"),
            "median_ask_depth": pd.Series([], dtype="float64"),
            "first_best_bid": pd.Series([], dtype="float64"),
            "first_best_ask": pd.Series([], dtype="float64"),
            "last_best_bid": pd.Series([], dtype="float64"),
            "last_best_ask": pd.Series([], dtype="float64"),
        }
    ).to_parquet(empty_index_path, index=False)

    # Tiny poly fills with 1c tick pattern
    fills_path = tmp_path / "fills.parquet"
    pd.DataFrame(
        {
            "window_id": ["btc-updown-5m-1775779200"] * 4,
            "ts_ms": [1775779260_000, 1775779261_000, 1775779262_000, 1775779263_000],
            "price": [0.50, 0.51, 0.50, 0.51],
        }
    ).to_parquet(fills_path, index=False)

    recon.reset_caches()
    result = recon.get_book_at(
        "btc-updown-5m-1775779200",
        ts_ms=1775779264 * 1000,
        index_path=empty_index_path,
        fills_path=fills_path,
    )
    assert result is not None, "fallback path must produce a result when fills are present"
    assert result["source"] == "goldsky_fills_fallback"
    assert result["confidence"] == "low"
    # Min adjacent cent-delta is 1c
    assert result["spread_cents"] == pytest.approx(1.0, abs=0.01)


def test_get_book_at_returns_none_when_nothing_available(tmp_path):
    """No index, no fills → return None, don't crash."""
    recon = _load(RECONSTRUCT_SCRIPT, "orderbook_reconstruct")

    missing_index = tmp_path / "missing_index.parquet"
    missing_fills = tmp_path / "missing_fills.parquet"
    recon.reset_caches()

    result = recon.get_book_at(
        "btc-updown-5m-nonexistent",
        ts_ms=0,
        index_path=missing_index,
        fills_path=missing_fills,
    )
    assert result is None


def test_get_book_at_caches_index_between_calls(tmp_path):
    """Second call with the same index path must not re-read the parquet."""
    recon = _load(RECONSTRUCT_SCRIPT, "orderbook_reconstruct")
    build_mod = _load(BUILD_SCRIPT, "build_observations_book_index")

    event = _make_fake_window_event(
        "btc-updown-5m-1775779200",
        "btc",
        5,
        "2026-04-10T00:00:00+00:00",
        "2026-04-10T00:05:00+00:00",
        "UP",
        bids=[0.50],
        asks=[0.52],
        bid_depths=[100],
        ask_depths=[90],
    )
    input_path = tmp_path / "obs.jsonl"
    index_path = tmp_path / "index.parquet"
    _write_fake_observation_jsonl(input_path, [event])
    build_mod.build_index(input_path, index_path)

    recon.reset_caches()
    r1 = recon.get_book_at(
        "btc-updown-5m-1775779200",
        ts_ms=1775779260 * 1000,
        index_path=index_path,
        fills_path=tmp_path / "no_fills.parquet",
    )
    # Delete the index file between calls; cache must still hit
    index_path.unlink()
    r2 = recon.get_book_at(
        "btc-updown-5m-1775779200",
        ts_ms=1775779260 * 1000,
        index_path=index_path,
        fills_path=tmp_path / "no_fills.parquet",
    )
    assert r1 is not None and r2 is not None
    assert r1["best_bid"] == r2["best_bid"]
    assert r1["best_ask"] == r2["best_ask"]
