"""Polybot Dashboard V2 — minimalist FastAPI app on port 8052.

Serves the v3 frontend (`dashboard_v3.html` + `dashboard_v3.{js,css}`) and
six API routes. Every metric shown on the dashboard flows through one of
the `/api/*` routes, each of which calls exactly one function in
`polybot.dashboard.aggregator` (single-source-of-truth pattern). Only
`/api/v2/regime_stats` has its own helper in this module; all other
computations live in the aggregator.

Usage:
    PYTHONPATH=src python3 -m polybot.dashboard.btc5m_dashboard_v2 [--port 8052]

History:
- 2026-04-17: v3 frontend introduced; v2 Python server (this file) kept serving
  both v2 and v3 templates during the rollout.
- 2026-04-21: full cleanup. Retired v1 server, v1/v2 static assets, v1/v2
  templates, and 6 orphan `/api/v2/*` routes + their helpers. See the T1/T2
  closure commits and the Phase 1 replay punchlist for context.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from polybot.dashboard.aggregator import (
    FRESH_N_TARGET,
    NONCRYPTO_OBSERVATIONS_PATH,
    T1_CUTOVER_MS,
    aggregate_fills_progress,
    aggregate_health,
    aggregate_live,
    aggregate_noncrypto_observations,
    aggregate_performance,
    aggregate_tripwires,
)
from polybot.costs import dynamic_taker_fee_rate
from polybot.research import shadow_alpha_eval
from polybot.research.evidence_ledger import (
    SnapshotMissingError,
    compute_evidence_buckets,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="Polybot Dashboard V2")

DASH_DIR = Path(__file__).parent
app.mount("/static", StaticFiles(directory=str(DASH_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(DASH_DIR / "templates"))

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")
RESET_FILE = DATA_DIR / "last_reset_ms.txt"
RECORDER_LOG = DATA_DIR / "btc5m_recorder.log"
PAPER_TRADES_JSONL = DATA_DIR / "paper_trades.jsonl"
NONCRYPTO_STATUS_JSON = DATA_DIR / "noncrypto_recorder_status.json"
NONCRYPTO_JOURNAL_JSONL = DATA_DIR / "noncrypto_observations.jsonl"
WAVE2_RECORDER_LOG = DATA_DIR / "wave2_live_recorder.log"
SHADOW_SOURCE_JSONL = DATA_DIR / "wave2_shadow_alpha_source.jsonl"
SHADOW_PREDICTIONS_JSONL = DATA_DIR / "wave2_shadow_alpha_predictions.jsonl"
SHADOW_RESOLUTIONS_JSONL = DATA_DIR / "wave2_shadow_alpha_resolutions.jsonl"
SHADOW_STATUS_JSON = DATA_DIR / "wave2_shadow_alpha_status.json"
SHADOW_RUNNER_LOG = DATA_DIR / "wave2_shadow_alpha.log"
SHADOW_SOURCE_STATUS_JSON = DATA_DIR / "wave2_shadow_alpha_source_status.json"
SHADOW_SOURCE_LOG = DATA_DIR / "wave2_shadow_alpha_source.log"
SHADOW_REPLAY_NOTE = DATA_DIR / "wave2_shadow_alpha_replay_note.md"
SHADOW_EMPTY_FEED_STALE_S = 30 * 60
_LOCAL_TZ = datetime.now().astimezone().tzinfo or timezone.utc
V03_MULTILANE_DIR = DATA_DIR / "wave2_shadow_alpha_v03_multilane"
V04_INVERSE_DIR = DATA_DIR / "wave2_shadow_alpha_v04_inverse_candidates"

# Archive-path guard (M1 invariant per C10 v2). Shadow-alpha paths are
# hardcoded to the live `data/` root; any predictions/source/resolutions
# path containing `replay_archives/` must fail dashboard init — the
# dashboard is strictly forbidden from rendering replay-diagnostic numbers
# as live evidence.
for _guard_path in (
    SHADOW_SOURCE_JSONL,
    SHADOW_PREDICTIONS_JSONL,
    SHADOW_RESOLUTIONS_JSONL,
):
    if "replay_archives" in _guard_path.parts or "replay_archives" in str(
        _guard_path
    ):
        raise RuntimeError(
            f"blocked_archive_path: {_guard_path} resolves under "
            f"'replay_archives/'. Dashboard init refuses archive paths per "
            f"C10 v2 §8.4 (M1)."
        )
del _guard_path

# ---------------------------------------------------------------------------
# Tripwire predictions (Simons replay/reality gate)
# ---------------------------------------------------------------------------

_TRIPWIRE_PREDICTIONS: list[dict[str, Any]] = [
    {
        "name": "OCA audit (n=40 paired, Test B)",
        "cohort": "oca",
        "predicted_mean_per_share": 0.1061,
        "predicted_ci": [0.0338, 0.1766],
        "min_n": 50,
    },
]

# ---------------------------------------------------------------------------
# Lightweight per-route TTL cache so rapid poll doesn't hammer the JSONL
# ---------------------------------------------------------------------------

_route_cache: dict[str, tuple[float, Any]] = {}
_ops_monitor_state: dict[str, int | None] = {
    "last_seen_ms": None,
    "journal_size_bytes": None,
    "stalled_since_ms": None,
}


def _cached(key: str, ttl_s: float, fn: Callable[[], Any]) -> Any:
    now = time.time()
    hit = _route_cache.get(key)
    if hit and now - hit[0] < ttl_s:
        return hit[1]
    val = fn()
    _route_cache[key] = (now, val)
    return val


def _local_midnight_ms() -> int:
    now_local = datetime.now(_LOCAL_TZ)
    midnight = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(midnight.timestamp() * 1000)


def _read_reset_ms() -> int:
    """Read the PnL-reset epoch (ms) from disk, or 0 if none set."""
    if RESET_FILE.exists():
        try:
            return int(RESET_FILE.read_text().strip())
        except (ValueError, OSError):
            pass
    return 0


def _normalize_asset(raw: Any) -> str:
    return str(raw or "").strip().lower()


def _iso_utc(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _iso_to_ms(raw: Any) -> int | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return int(dt.timestamp() * 1000)


def _safe_file_meta(path: Path, *, now_ms: int) -> dict[str, Any]:
    if not path.exists():
        return {
            "path": str(path),
            "exists": False,
            "size_bytes": 0,
            "size_mb": 0.0,
            "mtime_ms": None,
            "mtime_iso": None,
            "age_s": None,
        }
    try:
        stat = path.stat()
    except OSError:
        return {
            "path": str(path),
            "exists": False,
            "size_bytes": 0,
            "size_mb": 0.0,
            "mtime_ms": None,
            "mtime_iso": None,
            "age_s": None,
        }
    mtime_ms = int(stat.st_mtime * 1000)
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": int(stat.st_size),
        "size_mb": round(float(stat.st_size) / (1024 * 1024), 2),
        "mtime_ms": mtime_ms,
        "mtime_iso": _iso_utc(mtime_ms),
        "age_s": round(max(0, now_ms - mtime_ms) / 1000.0, 3),
    }


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _stream_jsonl(path: Path) -> list[dict[str, Any]]:
    """Best-effort JSONL loader for small operator files.

    Shadow v0 files are expected to stay small in early runs; malformed lines
    are skipped so a partial write cannot break dashboard polling.
    """
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    try:
        with path.open() as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict):
                    rows.append(rec)
    except OSError:
        return []
    return rows


def _safe_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return 0.0


def _heartbeat_age_s(payload: dict[str, Any], now_ms: int) -> float | None:
    heartbeat_ms = _iso_to_ms(payload.get("heartbeat_utc"))
    if heartbeat_ms is None:
        return None
    return round(max(0.0, (now_ms - heartbeat_ms) / 1000.0), 3)


def _v03_resolution_by_market(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    priority = {
        "binance_candle_close": 3,
        "polymarket_clob_close": 2,
        "uma_oracle": 1,
    }
    chosen: dict[str, dict[str, Any]] = {}
    for row in rows:
        market_id = str(row.get("market_id") or "")
        if not market_id:
            continue
        prev = chosen.get(market_id)
        if prev is None:
            chosen[market_id] = row
            continue
        prev_score = priority.get(str(prev.get("resolution_source") or ""), 0)
        score = priority.get(str(row.get("resolution_source") or ""), 0)
        if score > prev_score:
            chosen[market_id] = row
    return chosen


def _v03_pnl_at_entry(
    pred: dict[str, Any],
    resolution: dict[str, Any],
    *,
    entry: float,
    notional: float,
) -> float:
    """NET PnL after Polymarket taker fee.

    Fee model: per-share fee = entry_price * dynamic_taker_fee_rate(entry_price, lane="fast"),
    where 'fast' is the crypto 5m lane (feeRate=0.072, curve = price*(1-price)).
    Fee charged on entry only (taker, one-sided) per polybot.costs convention.

    Pre-2026-05-04 this returned GROSS PnL; the trustworthiness audit found the
    omitted fee shifts breakeven WR by 5-10 percentage points, which is exactly
    the gap between the v0.3/v0.4 lanes' observed ~66% WR and apparent profitability.
    """
    side = str(pred.get("predicted_side") or "").upper()
    outcome = int(_safe_float(resolution.get("resolved_outcome")))
    if side not in {"UP", "DOWN"} or entry <= 0.0 or notional <= 0.0:
        return 0.0
    # Per resolver convention (scripts/wave2_shadow_alpha_resolver.py:723):
    #   resolved_outcome = 1 if px_close > px_open else 0  (1=UP won, 0=DOWN won)
    # A bet on UP wins when UP wins (outcome==1); DOWN wins when DOWN wins (outcome==0).
    # Sign was previously inverted (fixed 2026-05-04 — see retrospective).
    win = (side == "UP" and outcome == 1) or (side == "DOWN" and outcome == 0)
    shares = notional / entry
    gross = (shares if win else 0.0) - notional
    fee_per_share = entry * dynamic_taker_fee_rate(entry, lane="fast")
    fee_cost = shares * fee_per_share
    return gross - fee_cost


def _v03_pnl(pred: dict[str, Any], resolution: dict[str, Any]) -> float:
    return _v03_pnl_at_entry(
        pred,
        resolution,
        entry=_safe_float(pred.get("entry_price")),
        notional=_safe_float(pred.get("paper_notional_usd") or pred.get("notional_usd") or 10.0),
    )


def _v04_executable_pnl(pred: dict[str, Any], resolution: dict[str, Any]) -> tuple[float | None, str]:
    """Return live-realistic PnL — net of fees, with slippage haircut.

    Three paths in order of preference:
      1. Exact best-size rows: use `executable_entry_price` + `executable_filled_notional_usd`
         (depth-aware fill modeled at runner time, available for v0.4 inverse rows).
      2. Depth-aware fallback: if `clob_ask_size_observed_*` and order notional fit,
         fill at observed ask + small adverse-selection haircut.
      3. Slippage proxy: ideal_entry + $0.01, applied to ALL lanes (was experiment-gated;
         removed gate 2026-05-04 per trustworthiness audit so every lane shows realistic
         exec PnL, not just v0.4).
    """
    notional = _safe_float(pred.get("executable_filled_notional_usd"))
    entry = _safe_float(pred.get("executable_entry_price"))
    source = str(pred.get("executable_depth_source") or "")
    if entry > 0 and notional > 0:
        return _v03_pnl_at_entry(pred, resolution, entry=entry, notional=notional), source or "executable_fields"

    ideal_entry = _safe_float(pred.get("entry_price"))
    paper_notional = _safe_float(pred.get("paper_notional_usd") or pred.get("notional_usd") or 10.0)
    if ideal_entry <= 0 or paper_notional <= 0:
        return None, "missing_entry"

    # Path 2: depth-aware fill. If we observed the best-ask size for our side and
    # our order is smaller than that, we fill at the observed ask (no walk-the-book).
    side = str(pred.get("predicted_side") or "").upper()
    if side == "UP":
        ask_size = _safe_float(pred.get("clob_ask_size_observed_up"))
    else:
        ask_size = _safe_float(pred.get("clob_ask_size_observed_down"))
    shares_needed = paper_notional / ideal_entry if ideal_entry > 0 else 0.0
    if ask_size > 0 and shares_needed <= ask_size:
        # Order fits in best-ask depth — apply small adverse-selection haircut
        # (~$0.005, half the +1c fallback) since you'd hit the displayed ask immediately.
        haircut_entry = min(0.99, ideal_entry + 0.005)
        return _v03_pnl_at_entry(pred, resolution, entry=haircut_entry, notional=paper_notional), "depth_aware_within_best_ask"

    # Path 3: conservative +1c slippage proxy (now applies to ALL lanes, not just v0.4).
    fallback_entry = min(0.99, ideal_entry + 0.01)
    return _v03_pnl_at_entry(pred, resolution, entry=fallback_entry, notional=paper_notional), "dashboard_plus_1c_fallback"


def _wave2_multilane_payload(base_dir: Path, *, warning: str) -> dict[str, Any]:
    registry_path = base_dir / "lane_registry.json"
    scan_path = base_dir / "asset_market_scan.json"
    scan_assets: dict[str, dict[str, Any]] = {}
    if scan_path.exists():
        scan_payload = _safe_read_json(scan_path) or {}
        for asset_row in scan_payload.get("assets") or []:
            if isinstance(asset_row, dict):
                key = str(asset_row.get("asset") or "").lower()
                if key:
                    scan_assets[key] = asset_row
    if not registry_path.exists():
        return {
            "rows": [],
            "assets": [],
            "asset_coverage": [],
            "paper_only": True,
            "observation_only": True,
        }
    try:
        registry = json.loads(registry_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {
            "rows": [],
            "assets": [],
            "asset_coverage": [],
            "paper_only": True,
            "observation_only": True,
        }

    # Per-lane paper bankroll convention (handoff 2026-05-01).
    # Each lane is a separate $100 paper account; do not sum across lanes.
    starting_equity_usd = 100.0
    now_ms = int(time.time() * 1000)
    now_iso = _iso_utc(now_ms)
    rows: list[dict[str, Any]] = []
    earliest_first_pred_iso: str | None = None
    for lane in registry.get("lanes") or []:
        lane_id = str(lane.get("lane_id") or "")
        pred_path = base_dir / f"{lane_id}_predictions.jsonl"
        res_path = base_dir / f"{lane_id}_resolutions.jsonl"
        status_path = base_dir / f"{lane_id}_status.json"
        preds = _stream_jsonl(pred_path)
        ress = _stream_jsonl(res_path)
        status = _safe_read_json(status_path) or {}
        status_heartbeat_age_s = _heartbeat_age_s(status, now_ms)
        raw_status = status.get("state", "idle")
        display_status = raw_status
        active_blocker = status.get("active_blocker")
        if status_heartbeat_age_s is None:
            display_status = "unknown"
            active_blocker = active_blocker or "MISSING_RUNNER_HEARTBEAT"
        elif status_heartbeat_age_s > 15 * 60:
            display_status = "stale"
            active_blocker = active_blocker or "RUNNER_HEARTBEAT_STALE"
        preds_by_market = {str(p.get("market_id") or ""): p for p in preds}
        res_by_market = _v03_resolution_by_market(ress)
        resolved_pairs = [
            (preds_by_market[mid], res)
            for mid, res in res_by_market.items()
            if mid in preds_by_market
        ]
        pnls = [_v03_pnl(pred, res) for pred, res in resolved_pairs]
        executable_results = [_v04_executable_pnl(pred, res) for pred, res in resolved_pairs]
        executable_pnls = [pnl for pnl, _source in executable_results if pnl is not None]
        executable_sources = [_source for pnl, _source in executable_results if pnl is not None]
        net = sum(pnls)
        executable_net = sum(executable_pnls) if executable_pnls else None
        wins = sum(1 for pnl in pnls if pnl > 0)
        losses = sum(1 for pnl in pnls if pnl < 0)
        eq = 0.0
        peak = 0.0
        max_dd = 0.0
        for pnl in pnls:
            eq += pnl
            peak = max(peak, eq)
            max_dd = max(max_dd, peak - eq)
        last_res = max(
            (str(r.get("resolution_ts_utc") or r.get("resolution_time_utc") or "") for r in ress),
            default="",
        )
        last_trade_elapsed_hours: float | None = None
        # Bankroll-view selections: prefer executable PnL; fall back to ideal.
        selected_pnl = executable_net if executable_net is not None else net
        ending_equity_usd = round(starting_equity_usd + selected_pnl, 6)
        roi_pct = round((selected_pnl / starting_equity_usd) * 100.0, 6)
        max_dd_pct = round((abs(max_dd) / starting_equity_usd) * 100.0, 6)
        # Lane elapsed uses prediction_time_utc from the first prediction row,
        # not file mtime. Zero predictions => null elapsed (per handoff §2).
        first_pred_iso: str | None = None
        last_pred_iso: str | None = None
        if preds:
            first_pred_iso = str(preds[0].get("prediction_time_utc") or "") or None
            last_pred_iso = str(preds[-1].get("prediction_time_utc") or "") or None
            last_trade_ms = _iso_to_ms(last_pred_iso)
            if last_trade_ms is not None:
                last_trade_elapsed_hours = round(
                    max(0.0, (now_ms - last_trade_ms) / 3_600_000.0), 4
                )
        if last_trade_elapsed_hours is None and last_res:
            last_trade_ms = _iso_to_ms(last_res)
            if last_trade_ms is not None:
                last_trade_elapsed_hours = round(
                    max(0.0, (now_ms - last_trade_ms) / 3_600_000.0), 4
                )
        elapsed_hours: float | None = None
        if first_pred_iso:
            t0 = _iso_to_ms(first_pred_iso)
            if t0 is not None:
                elapsed_hours = round(
                    max(0.0, (now_ms - t0) / 3_600_000.0), 4
                )
            if (
                earliest_first_pred_iso is None
                or first_pred_iso < earliest_first_pred_iso
            ):
                earliest_first_pred_iso = first_pred_iso
        # Conservative paper-fill-quality indicator: share of resolved
        # trades that fell back from an exact best-ask depth to the +1c
        # dashboard fallback.
        fallback_share = (
            round(
                sum(1 for src in executable_sources if "missing" in src or "fallback" in src)
                / len(executable_sources),
                6,
            )
            if executable_sources
            else None
        )
        # Average ideal entry price across all predictions in this lane.
        # For paper trading, entry_price IS the fill price the lane bought at.
        # Min/max bracket the entry-price filter range the lane actually saw.
        entry_prices = [
            _safe_float(p.get("entry_price")) for p in preds
            if _safe_float(p.get("entry_price")) > 0.0
        ]
        avg_entry_price = (
            round(sum(entry_prices) / len(entry_prices), 4)
            if entry_prices
            else None
        )
        min_entry_price = round(min(entry_prices), 4) if entry_prices else None
        max_entry_price = round(max(entry_prices), 4) if entry_prices else None
        rows.append(
            {
                "lane_id": lane_id,
                "asset": lane.get("asset"),
                "status": display_status,
                "raw_status": raw_status,
                "status_heartbeat_age_s": status_heartbeat_age_s,
                "n_predictions": len(preds),
                "n_resolved": len(pnls),
                "n_eff": float(len(pnls)),
                "net_pnl": round(net, 6),
                "net_pnl_per_trade": round(net / len(pnls), 6) if pnls else 0.0,
                "executable_net_pnl": round(executable_net, 6) if executable_net is not None else None,
                "executable_pnl_per_trade": (round(executable_net / len(executable_pnls), 6) if executable_net is not None and executable_pnls else None),
                "executable_fill_rate": round(sum(_safe_float(p.get("executable_fill_fraction")) for p, _r in resolved_pairs) / len(resolved_pairs), 6) if resolved_pairs and any(p.get("executable_fill_fraction") is not None for p, _r in resolved_pairs) else None,
                "live_realism_depth_missing_count": sum(1 for src in executable_sources if "missing" in src or "fallback" in src),
                "ideal_minus_executable_pnl": round(net - executable_net, 6) if executable_net is not None else None,
                "win_rate": round((wins / (wins + losses)) if (wins + losses) else 0.0, 6),
                "max_drawdown": round(max_dd, 6),
                "alpha_label": "OBSERVATION_ONLY_ALPHA",
                "last_prediction_utc": preds[-1].get("prediction_time_utc") if preds else None,
                "last_resolution_utc": last_res or None,
                "elapsed_since_last_trade_hours": last_trade_elapsed_hours,
                "active_blocker": active_blocker,
                "paper_only": True,
                "observation_only": True,
                # Per-lane $100 paper bankroll view (handoff 2026-05-01 §2):
                "starting_equity_usd": starting_equity_usd,
                "paper_notional_usd": _safe_float(lane.get("paper_notional_usd")) or 10.0,
                "ending_equity_usd": ending_equity_usd,
                "roi_pct": roi_pct,
                "max_dd_pct": max_dd_pct,
                "elapsed_hours": elapsed_hours,
                "first_prediction_utc": first_pred_iso,
                "last_prediction_utc_bankroll": last_pred_iso,
                "fallback_share": fallback_share,
                # Avg / min / max entry price across predictions —
                # the actual fill prices this lane bought at.
                "avg_entry_price": avg_entry_price,
                "min_entry_price": min_entry_price,
                "max_entry_price": max_entry_price,
            }
        )
    # Unique-market summary is the deploy-relevant view: one trade per market.
    # Lane-summed PnL is exploratory and can double-count the same market.
    unique_first: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for lane in registry.get("lanes") or []:
        lane_id = str(lane.get("lane_id") or "")
        pred_path = base_dir / f"{lane_id}_predictions.jsonl"
        res_path = base_dir / f"{lane_id}_resolutions.jsonl"
        preds = _stream_jsonl(pred_path)
        ress = _stream_jsonl(res_path)
        preds_by_market = {str(p.get("market_id") or ""): p for p in preds}
        res_by_market = _v03_resolution_by_market(ress)
        for mid, res in res_by_market.items():
            pred = preds_by_market.get(mid)
            if pred is None or mid in unique_first:
                continue
            unique_first[mid] = (pred, res)
    unique_ideal_pnls = [_v03_pnl(pred, res) for pred, res in unique_first.values()]
    unique_exec_results = [_v04_executable_pnl(pred, res) for pred, res in unique_first.values()]
    unique_exec_pnls = [pnl for pnl, _src in unique_exec_results if pnl is not None]
    unique_exec_sources = [src for pnl, src in unique_exec_results if pnl is not None]
    unique_wins = sum(1 for pnl in unique_ideal_pnls if pnl > 0)
    unique_losses = sum(1 for pnl in unique_ideal_pnls if pnl < 0)
    unique_summary = {
        "unique_resolved_markets": len(unique_first),
        "unique_ideal_pnl": round(sum(unique_ideal_pnls), 6),
        "unique_executable_pnl": round(sum(unique_exec_pnls), 6) if unique_exec_pnls else None,
        "unique_executable_pnl_per_market": (round(sum(unique_exec_pnls) / len(unique_exec_pnls), 6) if unique_exec_pnls else None),
        "unique_win_rate": round(unique_wins / (unique_wins + unique_losses), 6) if (unique_wins + unique_losses) else 0.0,
        "duplicate_factor": round((sum(int(r.get("n_resolved") or 0) for r in rows) / len(unique_first)), 6) if unique_first else 0.0,
        "depth_missing_count": sum(1 for src in unique_exec_sources if "missing" in src or "fallback" in src),
    }

    asset_coverage = []
    for a in registry.get("assets") or []:
        asset = str(a.get("asset") or "").lower()
        lane_count = sum(1 for r in rows if str(r.get("asset") or "").lower() == asset)
        scan_row = scan_assets.get(asset, {})
        launch_status = scan_row.get("launch_status") or a.get("launch_status")
        asset_coverage.append(
            {
                "asset": asset,
                "symbol": a.get("symbol"),
                "universe_tag": a.get("universe_tag"),
                "launch_status": launch_status,
                "active_blocker": (
                    scan_row.get("block_reason")
                    or ("BLOCK_NO_MARKETS" if launch_status != "LAUNCH_NOW" else None)
                ),
                "active_5m_markets_found": scan_row.get("active_5m_markets_found"),
                "lane_count": lane_count,
            }
        )
    # Bankroll-view headlines (handoff 2026-05-01 §2):
    #   - best_lane_current_equity / best_lane_roi: rank lanes with at
    #     least one resolved trade by ending_equity_usd / roi_pct.
    #   - global_first_prediction_utc: earliest first-prediction across
    #     lanes, used by the dashboard for "elapsed since launch".
    bankroll_eligible = [r for r in rows if r["n_resolved"] > 0]
    if bankroll_eligible:
        best_equity_row = max(bankroll_eligible, key=lambda r: r["ending_equity_usd"])
        best_roi_row = max(bankroll_eligible, key=lambda r: r["roi_pct"])
    else:
        best_equity_row = None
        best_roi_row = None
    global_elapsed_hours: float | None = None
    if earliest_first_pred_iso:
        t0 = _iso_to_ms(earliest_first_pred_iso)
        if t0 is not None:
            global_elapsed_hours = round(
                max(0.0, (now_ms - t0) / 3_600_000.0), 4
            )
    bankroll_summary = {
        "starting_equity_usd": starting_equity_usd,
        "paper_notional_usd_default": 10.0,
        "best_lane_current_equity": (
            {
                "lane_id": best_equity_row["lane_id"],
                "ending_equity_usd": best_equity_row["ending_equity_usd"],
                "roi_pct": best_equity_row["roi_pct"],
                "n_resolved": best_equity_row["n_resolved"],
            }
            if best_equity_row
            else None
        ),
        "best_lane_roi": (
            {
                "lane_id": best_roi_row["lane_id"],
                "roi_pct": best_roi_row["roi_pct"],
                "ending_equity_usd": best_roi_row["ending_equity_usd"],
                "n_resolved": best_roi_row["n_resolved"],
            }
            if best_roi_row
            else None
        ),
        "global_first_prediction_utc": earliest_first_pred_iso,
        "global_elapsed_hours": global_elapsed_hours,
        "as_of_utc": now_iso,
        "lane_account_warning": (
            "Each lane is a separate $100 paper account using $10 per "
            "qualifying trade. Do not sum lane PnL across overlapping lanes. "
            "Unique-market PnL is the closest proxy for one live account."
        ),
    }
    return {
        "rows": rows,
        "assets": registry.get("assets") or [],
        "asset_coverage": asset_coverage,
        "unique_market_summary": unique_summary,
        "paper_only": True,
        "observation_only": True,
        "warning": warning,
        "bankroll_summary": bankroll_summary,
    }


def _wave2_multilane_v03_payload() -> dict[str, Any]:
    return _wave2_multilane_payload(
        V03_MULTILANE_DIR,
        warning=(
            "v0.3 lanes are parallel exploratory paper observations. "
            "Promotion requires a separate locked gate with multiple-testing correction."
        ),
    )


def _wave2_inverse_v04_payload() -> dict[str, Any]:
    return _wave2_multilane_payload(
        V04_INVERSE_DIR,
        warning=(
            "v0.4 inverse candidates are a clean forward-only paper test of selected "
            "opposite-side pockets. Do not merge with v0.3 broad-pack PnL."
        ),
    )


def _run_unified_shadow_alpha_eval() -> dict[str, Any]:
    """Delegate to the unified evaluator module. Every shadow-alpha metric
    on the dashboard MUST flow through this function — no local math per
    C10 v2 §7.6. Dashboard is import + call + render only.

    Archive-path guard: SHADOW_PREDICTIONS_JSONL etc. are hardcoded to the
    live (non-archive) paths; shadow_alpha_eval will raise InvariantError
    if any path resolves under data/replay_archives/. We surface the
    exception as a NO_DATA stub so the dashboard keeps rendering.
    """
    try:
        result = shadow_alpha_eval.run_evaluation(
            predictions_path=str(SHADOW_PREDICTIONS_JSONL),
            resolutions_path=str(SHADOW_RESOLUTIONS_JSONL),
            source_path=str(SHADOW_SOURCE_JSONL),
            holdout_only=False,
            require_invariants=False,
        )
    except shadow_alpha_eval.InvariantError as exc:
        return {
            "status": "NO_DATA",
            "notes": [f"archive-path guard tripped: {exc}"],
            "aggregate": {
                "n_resolved": 0, "gross_pnl": 0.0, "net_pnl": 0.0,
                "net_pnl_per_trade": 0.0, "win_rate": 0.0,
                "rolling_consistency_10": 0.0, "max_drawdown": 0.0,
                "final_status": "NO_DATA",
            },
            "cohorts": {},
            "contamination_summary": {
                "n_total_predictions": 0, "n_resolved": 0, "n_unresolved": 0,
                "n_true_forward": 0, "n_historical_reconstructed": 0,
                "n_ambiguous_post_close": 0, "n_ambiguous_unresolved": 0,
                "n_ambiguous_unknown_window": 0,
                "share_true_forward": 0.0, "share_reconstructed": 0.0,
                "contamination_ok": True,
            },
            "data_integrity": {},
            "invariants_ok": True,
            "invariants": {"failures": []},
            "constants": {
                "N_DECISION_FLOOR": shadow_alpha_eval.N_DECISION_FLOOR,
                "N_SIGNAL_GRADE": shadow_alpha_eval.N_SIGNAL_GRADE,
                "ROLLING_WINDOW": shadow_alpha_eval.ROLLING_WINDOW,
                "CONSISTENCY_THRESHOLD":
                    shadow_alpha_eval.CONSISTENCY_THRESHOLD,
                "MAX_DRAWDOWN_CAP": shadow_alpha_eval.MAX_DRAWDOWN_CAP,
            },
        }
    return result


def _shadow_predictions_empty_or_missing() -> bool:
    """True iff data/wave2_shadow_alpha_predictions.jsonl is absent or
    contains zero non-blank lines.
    """
    p = SHADOW_PREDICTIONS_JSONL
    if not p.exists():
        return True
    try:
        with p.open() as f:
            for line in f:
                if line.strip():
                    return False
    except OSError:
        return True
    return True


def _build_shadow_alpha_payload() -> dict[str, Any]:
    """Single-source snapshot for Wave 2 Shadow Alpha v0 monitoring.

    When the predictions file is empty or missing, returns the C10 v2
    §8.3 NO_DATA short-circuit payload — `{state, message, n_resolved,
    n_forward, last_update_utc}` — under the `alpha` key and a minimal
    envelope so frontends do not crash.
    """
    now_ms = int(time.time() * 1000)
    # C10 v2 §8.3: empty/missing predictions file = NO_DATA pending launch.
    if _shadow_predictions_empty_or_missing():
        status = _safe_read_json(SHADOW_STATUS_JSON) or {}
        source_status = _safe_read_json(SHADOW_SOURCE_STATUS_JSON) or {}
        status_meta = _safe_file_meta(SHADOW_STATUS_JSON, now_ms=now_ms)
        source_status_meta = _safe_file_meta(SHADOW_SOURCE_STATUS_JSON, now_ms=now_ms)
        pred_meta = _safe_file_meta(SHADOW_PREDICTIONS_JSONL, now_ms=now_ms)
        source_meta = _safe_file_meta(SHADOW_SOURCE_JSONL, now_ms=now_ms)
        paper_meta = _safe_file_meta(PAPER_TRADES_JSONL, now_ms=now_ms)
        log_meta = _safe_file_meta(SHADOW_RUNNER_LOG, now_ms=now_ms)
        source_log_meta = _safe_file_meta(SHADOW_SOURCE_LOG, now_ms=now_ms)
        procs = _proc_counts()
        shadow_heartbeat_ms = _iso_to_ms(status.get("heartbeat_utc"))
        source_heartbeat_ms = _iso_to_ms(source_status.get("heartbeat_utc"))
        shadow_heartbeat_age_s = (
            round(max(0, now_ms - shadow_heartbeat_ms) / 1000.0, 3)
            if shadow_heartbeat_ms is not None
            else None
        )
        source_heartbeat_age_s = (
            round(max(0, now_ms - source_heartbeat_ms) / 1000.0, 3)
            if source_heartbeat_ms is not None
            else None
        )
        alerts = [
            {
                "level": "yellow",
                "code": "PREDICTIONS_EMPTY",
                "message": (
                    "v0.1 shadow predictions file has no rows "
                    "(v0.1 is retired; v0.2 axis-2 is the active experiment)"
                ),
            }
        ]
        paper_age_s = paper_meta.get("age_s")
        if isinstance(paper_age_s, (int, float)) and paper_age_s > SHADOW_EMPTY_FEED_STALE_S:
            alerts.insert(
                0,
                {
                    "level": "red",
                    "code": "UPSTREAM_JOURNAL_STALE",
                    "message": (
                        "paper_trades.jsonl idle "
                        f"{paper_age_s:.0f}s — v0.1 feed disconnected "
                        "(v0.1 retired; v0.2 axis-2 is the active experiment)"
                    ),
                },
            )
        if source_meta.get("exists") and int(source_meta.get("size_bytes") or 0) == 0:
            alerts.append({
                "level": "yellow",
                "code": "SOURCE_EMPTY",
                "message": (
                    "v0.1 source file has no events "
                    "(v0.1 retired; v0.2 axis-2 is the active experiment)"
                ),
            })
        return {
            "as_of_ms": now_ms,
            "as_of_iso": _iso_utc(now_ms),
            "service": {
                "running": procs["shadow_workers"] > 0,
                "worker_count": procs["shadow_workers"],
                "process_chain_count": procs["shadow_chain"],
                "state": str(status.get("state") or ""),
                "heartbeat_age_s": shadow_heartbeat_age_s,
                "stop_command": "screen -S wave2_shadow_v0_1_runner -X quit",
            },
            "source_service": {
                "running": procs["shadow_source_workers"] > 0,
                "worker_count": procs["shadow_source_workers"],
                "process_chain_count": procs["shadow_source_chain"],
                "state": str(source_status.get("state") or ""),
                "heartbeat_age_s": source_heartbeat_age_s,
                "stop_command": "screen -S wave2_shadow_v0_1_producer -X quit",
            },
            "recorder_service": {
                "running": procs["btc5m_workers"] > 0,
                "worker_count": procs["btc5m_workers"],
                "process_chain_count": procs["btc5m_chain"],
                "stop_command": "screen -S recorder -X quit",
            },
            "alpha": {
                "state": "NO_DATA",
                "message": (
                    "forward run has no predictions; check alerts for "
                    "upstream feed blockers"
                ),
                "n_resolved": 0,
                "n_forward": 0,
                "last_update_utc": None,
                "status": "NO_DATA",
            },
            "metrics": {
                "source_rows": 0,
                "prediction_rows": 0,
                "unique_prediction_markets": 0,
                "side_counts": {"UP": 0, "DOWN": 0},
                "shadow_heartbeat_age_s": shadow_heartbeat_age_s,
                "source_heartbeat_age_s": source_heartbeat_age_s,
                "upstream_paper_trades_age_s": paper_age_s,
                "upstream_paper_trades_mtime_utc": paper_meta.get("mtime_iso"),
                "last_prediction_time_utc": None,
                "last_source_market_id": None,
            },
            "status": status,
            "source_status": source_status,
            "alerts": alerts,
            "files": {
                "status_json": status_meta,
                "source_status_json": source_status_meta,
                "predictions_jsonl": pred_meta,
                "source_jsonl": source_meta,
                "upstream_paper_trades_jsonl": paper_meta,
                "runner_log": log_meta,
                "source_producer_log": source_log_meta,
            },
        }

    status = _safe_read_json(SHADOW_STATUS_JSON) or {}
    status_meta = _safe_file_meta(SHADOW_STATUS_JSON, now_ms=now_ms)
    source_status = _safe_read_json(SHADOW_SOURCE_STATUS_JSON) or {}
    source_status_meta = _safe_file_meta(SHADOW_SOURCE_STATUS_JSON, now_ms=now_ms)
    pred_meta = _safe_file_meta(SHADOW_PREDICTIONS_JSONL, now_ms=now_ms)
    source_meta = _safe_file_meta(SHADOW_SOURCE_JSONL, now_ms=now_ms)
    log_meta = _safe_file_meta(SHADOW_RUNNER_LOG, now_ms=now_ms)
    source_log_meta = _safe_file_meta(SHADOW_SOURCE_LOG, now_ms=now_ms)
    replay_note_meta = _safe_file_meta(SHADOW_REPLAY_NOTE, now_ms=now_ms)
    procs = _proc_counts()

    predictions = _stream_jsonl(SHADOW_PREDICTIONS_JSONL)
    source_rows = _stream_jsonl(SHADOW_SOURCE_JSONL)
    unique_market_ids = {
        str(rec.get("market_id"))
        for rec in predictions
        if rec.get("market_id")
    }
    side_counts = {"UP": 0, "DOWN": 0}
    for rec in predictions:
        side = str(rec.get("predicted_side") or "").upper()
        if side in side_counts:
            side_counts[side] += 1

    # Delegate to the unified evaluator (polybot.research.shadow_alpha_eval).
    # Dashboard performs NO local shadow-alpha math per C10 v2 §7.6.
    alpha = _run_unified_shadow_alpha_eval()
    # Preserve the keys legacy UI widgets expected so the older
    # `/api/shadow_alpha` surface (now HTTP 410 Gone) and any transitional
    # readers do not crash on key lookups. These are projections of the
    # unified EvalResult, not re-computed math.
    alpha_aggregate = alpha.get("aggregate") or {}
    legacy_projection = {
        "n_predictions_total": len(predictions),
        "n_resolved": alpha_aggregate.get("n_resolved", 0),
        "n_unresolved": (alpha.get("contamination_summary") or {}).get(
            "n_unresolved", 0
        ),
        "n_bad": 0,
        "gross_pnl": alpha_aggregate.get("gross_pnl", 0.0),
        "net_pnl": alpha_aggregate.get("net_pnl", 0.0),
        "net_pnl_per_trade": alpha_aggregate.get("net_pnl_per_trade", 0.0),
        "win_rate": alpha_aggregate.get("win_rate", 0.0),
        "rolling_consistency_10": alpha_aggregate.get(
            "rolling_consistency_10", 0.0
        ),
        "max_drawdown": alpha_aggregate.get("max_drawdown", 0.0),
        "n_decision_floor": (alpha.get("constants") or {}).get(
            "N_DECISION_FLOOR", 50
        ),
        "n_signal_grade": (alpha.get("constants") or {}).get(
            "N_SIGNAL_GRADE", 500
        ),
        "consistency_threshold": (alpha.get("constants") or {}).get(
            "CONSISTENCY_THRESHOLD", 0.70
        ),
        "max_drawdown_cap": (alpha.get("constants") or {}).get(
            "MAX_DRAWDOWN_CAP", 150.0
        ),
    }
    for k, v in legacy_projection.items():
        alpha.setdefault(k, v)
    latest_prediction = predictions[-1] if predictions else None
    latest_source = source_rows[-1] if source_rows else None
    shadow_heartbeat_ms = _iso_to_ms(status.get("heartbeat_utc"))
    source_heartbeat_ms = _iso_to_ms(source_status.get("heartbeat_utc"))
    shadow_heartbeat_age_s = (
        round(max(0, now_ms - shadow_heartbeat_ms) / 1000.0, 3)
        if shadow_heartbeat_ms is not None
        else None
    )
    source_heartbeat_age_s = (
        round(max(0, now_ms - source_heartbeat_ms) / 1000.0, 3)
        if source_heartbeat_ms is not None
        else None
    )
    shadow_running = procs["shadow_workers"] > 0
    source_running = procs["shadow_source_workers"] > 0
    shadow_state = str(status.get("state") or "")
    source_state = str(source_status.get("state") or "")
    replay_only = (
        shadow_state.startswith("frozen_replay_only")
        or source_state.startswith("frozen_replay_only")
        or replay_note_meta.get("exists") is True
    )
    evidence = {
        "replay_only": replay_only,
        "decision_grade": "invalid_replay" if replay_only else "pending",
        "forward_valid": False if replay_only else None,
        "label": "REPLAY_ONLY_DIAGNOSTIC" if replay_only else "UNASSESSED",
        "message": (
            "Current shadow alpha files are frozen as replay-diagnostic only. "
            "Do not use these metrics as forward evidence."
            if replay_only
            else "No replay-only freeze flag detected."
        ),
        "note_path": str(SHADOW_REPLAY_NOTE),
        "note_exists": replay_note_meta.get("exists") is True,
    }

    alerts: list[dict[str, str]] = []
    if replay_only:
        alerts.append({
            "level": "red",
            "code": "REPLAY_ONLY",
            "message": evidence["message"],
        })
    elif not shadow_running:
        alerts.append({
            "level": "red",
            "code": "SHADOW_OFFLINE",
            "message": "shadow runner process is not running",
        })
    if shadow_state.startswith(("blocked", "failed", "refused")):
        alerts.append({
            "level": "red",
            "code": "SHADOW_STATE_BAD",
            "message": f"shadow state is {shadow_state}",
        })
    if shadow_running and isinstance(shadow_heartbeat_age_s, (int, float)) and shadow_heartbeat_age_s > 180:
        alerts.append({
            "level": "yellow",
            "code": "SHADOW_HEARTBEAT_STALE",
            "message": f"shadow heartbeat stale ({shadow_heartbeat_age_s:.0f}s)",
        })
    if (not replay_only) and not source_running:
        alerts.append({
            "level": "yellow",
            "code": "SOURCE_PRODUCER_OFFLINE",
            "message": "source producer process is not running",
        })
    if source_running and isinstance(source_heartbeat_age_s, (int, float)) and source_heartbeat_age_s > 180:
        alerts.append({
            "level": "yellow",
            "code": "SOURCE_HEARTBEAT_STALE",
            "message": f"source producer heartbeat stale ({source_heartbeat_age_s:.0f}s)",
        })
    if len(source_rows) == 0:
        alerts.append({
            "level": "yellow",
            "code": "SOURCE_EMPTY",
            "message": "source file has no events yet",
        })
    if len(predictions) == 0:
        alerts.append({
            "level": "yellow",
            "code": "PREDICTIONS_EMPTY",
            "message": "shadow predictions file has no rows yet",
        })
    if alpha["n_resolved"] == 0:
        alerts.append({
            "level": "yellow",
            "code": "ALPHA_NO_RESOLVED",
            "message": "no resolved shadow trades yet; PnL is not decision-grade",
        })
    if replay_only:
        alerts.append({
            "level": "red",
            "code": "FORWARD_INVALID",
            "message": "headline PnL is replay-diagnostic and must not enter manager gate decisions",
        })
    elif alpha["status"] in {"FAIL", "FAIL_RISK_CAP"}:
        alerts.append({
            "level": "red",
            "code": "ALPHA_FAIL",
            "message": f"alpha status={alpha['status']} net_pnl={alpha['net_pnl']}",
        })
    elif alpha["status"] == "MIXED":
        alerts.append({
            "level": "yellow",
            "code": "ALPHA_MIXED",
            "message": "alpha is mixed (one criterion passes, one fails)",
        })
    if not alerts:
        alerts.append({
            "level": "green",
            "code": "NO_ALERTS",
            "message": "shadow pipeline healthy",
        })

    return {
        "as_of_ms": now_ms,
        "as_of_iso": _iso_utc(now_ms),
        "service": {
            "running": shadow_running,
            "worker_count": procs["shadow_workers"],
            "process_chain_count": procs["shadow_chain"],
            "state": shadow_state,
            "heartbeat_age_s": shadow_heartbeat_age_s,
            "start_command": (
                "screen -dmS wave2_shadow_v0 bash -c "
                "'PYTHONPATH=src:scripts python3 scripts/wave2_shadow_alpha_v0.py ...'"
            ),
            "stop_command": "screen -S wave2_shadow_v0 -X quit",
        },
        "source_service": {
            "running": source_running,
            "worker_count": procs["shadow_source_workers"],
            "process_chain_count": procs["shadow_source_chain"],
            "state": str(source_status.get("state") or ""),
            "heartbeat_age_s": source_heartbeat_age_s,
            "start_command": (
                "screen -dmS wave2_shadow_src bash -c "
                "'PYTHONPATH=src:scripts python3 scripts/wave2_shadow_alpha_source_producer.py ...'"
            ),
            "stop_command": "screen -S wave2_shadow_src -X quit",
        },
        "recorder_service": {
            "running": procs["btc5m_workers"] > 0,
            "worker_count": procs["btc5m_workers"],
            "process_chain_count": procs["btc5m_chain"],
            "stop_command": "screen -S recorder -X quit",
        },
        "files": {
            "status_json": status_meta,
            "source_status_json": source_status_meta,
            "predictions_jsonl": pred_meta,
            "source_jsonl": source_meta,
            "upstream_paper_trades_jsonl": _safe_file_meta(
                PAPER_TRADES_JSONL, now_ms=now_ms
            ),
            "runner_log": log_meta,
            "source_producer_log": source_log_meta,
            "replay_note": replay_note_meta,
        },
        "status": status,
        "source_status": source_status,
        "alpha": alpha,
        "evidence": evidence,
        "metrics": {
            "source_rows": len(source_rows),
            "prediction_rows": len(predictions),
            "unique_prediction_markets": len(unique_market_ids),
            "side_counts": side_counts,
            "shadow_heartbeat_age_s": shadow_heartbeat_age_s,
            "source_heartbeat_age_s": source_heartbeat_age_s,
            "last_prediction_time_utc": (
                latest_prediction.get("prediction_time_utc")
                if isinstance(latest_prediction, dict)
                else None
            ),
            "last_source_market_id": (
                latest_source.get("market_id")
                if isinstance(latest_source, dict)
                else None
            ),
        },
        "alerts": alerts,
    }


def _ps_snapshot() -> list[tuple[int, str]]:
    """Return process list as (pid, command). Never raises."""
    try:
        out = subprocess.run(
            ["ps", "-ax", "-o", "pid=,command="],
            check=False,
            capture_output=True,
            text=True,
        ).stdout
    except OSError:
        return []
    rows: list[tuple[int, str]] = []
    for raw in out.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if not parts:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        cmd = parts[1] if len(parts) > 1 else ""
        rows.append((pid, cmd))
    return rows


def _proc_counts() -> dict[str, Any]:
    rows = _ps_snapshot()

    def _count(sub: str, *, worker_only: bool = False) -> int:
        c = 0
        for _pid, cmd in rows:
            if sub not in cmd:
                continue
            if worker_only:
                # Keep only the leaf Python worker, not screen/login/bash wrappers.
                if "SCREEN -dmS" in cmd or "login -pflq" in cmd or "bash -c" in cmd:
                    continue
                if "Contents/MacOS/Python" not in cmd and "python3 -m" not in cmd:
                    continue
            c += 1
        return c

    return {
        "wave2_live_chain": _count("scripts/wave2_live_recorder.py"),
        "wave2_live_workers": _count(
            "scripts/wave2_live_recorder.py", worker_only=True
        ),
        "shadow_chain": _count("scripts/wave2_shadow_alpha_v0.py"),
        "shadow_workers": _count(
            "scripts/wave2_shadow_alpha_v0.py", worker_only=True
        ),
        "shadow_source_chain": _count("scripts/wave2_shadow_alpha_source_producer.py"),
        "shadow_source_workers": _count(
            "scripts/wave2_shadow_alpha_source_producer.py", worker_only=True
        ),
        "btc5m_chain": _count("research-capture --profile btc5m"),
        "btc5m_workers": _count(
            "research-capture --profile btc5m", worker_only=True
        ),
        "dash_chain": _count("polybot.dashboard.btc5m_dashboard_v2"),
        "dash_workers": _count(
            "polybot.dashboard.btc5m_dashboard_v2", worker_only=True
        ),
    }


def _build_ops_status_payload() -> dict[str, Any]:
    """Lightweight operator snapshot focused on drift/kill decisions."""
    now_ms = int(time.time() * 1000)
    procs = _proc_counts()
    status_meta = _safe_file_meta(NONCRYPTO_STATUS_JSON, now_ms=now_ms)
    journal_meta = _safe_file_meta(NONCRYPTO_JOURNAL_JSONL, now_ms=now_ms)
    wave2_log_meta = _safe_file_meta(WAVE2_RECORDER_LOG, now_ms=now_ms)
    status = _safe_read_json(NONCRYPTO_STATUS_JSON) or {}

    status_age_s = status_meta.get("age_s")
    wave2_running = procs["wave2_live_workers"] > 0
    btc_running = procs["btc5m_workers"] > 0
    dash_running = procs["dash_workers"] > 0

    # Journal-size stall detector (runtime memory, no heavy scans)
    prev_seen = _ops_monitor_state.get("last_seen_ms")
    prev_size = _ops_monitor_state.get("journal_size_bytes")
    prev_stalled = _ops_monitor_state.get("stalled_since_ms")
    cur_size = journal_meta.get("size_bytes") if journal_meta.get("exists") else None
    stalled_since = prev_stalled
    if cur_size is None:
        stalled_since = None
    elif prev_size is None or cur_size > prev_size:
        stalled_since = None
    elif wave2_running:
        stalled_since = prev_stalled if prev_stalled is not None else prev_seen
    else:
        stalled_since = None
    _ops_monitor_state["last_seen_ms"] = now_ms
    _ops_monitor_state["journal_size_bytes"] = int(cur_size) if isinstance(
        cur_size, (int, float)
    ) else None
    _ops_monitor_state["stalled_since_ms"] = stalled_since
    stalled_s = (
        round((now_ms - stalled_since) / 1000.0, 3)
        if isinstance(stalled_since, (int, float))
        else None
    )

    drift_flags: list[dict[str, str]] = []
    if not wave2_running:
        drift_flags.append({
            "level": "red",
            "code": "WAVE2_OFFLINE",
            "message": "wave2_live_recorder worker not running",
        })
    if procs["wave2_live_workers"] > 1:
        drift_flags.append({
            "level": "red",
            "code": "WAVE2_MULTI_WORKER",
            "message": (
                f"{procs['wave2_live_workers']} wave2 worker processes detected; "
                "expected 1"
            ),
        })
    if status_meta.get("exists") is not True:
        drift_flags.append({
            "level": "red",
            "code": "STATUS_MISSING",
            "message": f"missing status file: {NONCRYPTO_STATUS_JSON}",
        })
    elif isinstance(status_age_s, (int, float)) and status_age_s > 600:
        drift_flags.append({
            "level": "red",
            "code": "STATUS_STALE",
            "message": f"status file stale ({status_age_s:.0f}s old)",
        })
    if wave2_running and isinstance(stalled_s, (int, float)) and stalled_s > 900:
        drift_flags.append({
            "level": "red",
            "code": "JOURNAL_STALLED",
            "message": f"journal size unchanged for {stalled_s:.0f}s",
        })
    if (
        status
        and status.get("bucket_by") not in (None, "poll_timestamp")
    ):
        drift_flags.append({
            "level": "red",
            "code": "BUCKET_DRIFT",
            "message": (
                f"bucket_by={status.get('bucket_by')!r}; expected 'poll_timestamp'"
            ),
        })
    if not btc_running:
        drift_flags.append({
            "level": "yellow",
            "code": "BTC5M_OFFLINE",
            "message": "btc5m research-capture worker not running",
        })
    if not dash_running:
        drift_flags.append({
            "level": "yellow",
            "code": "DASH_OFFLINE",
            "message": "dashboard worker not running",
        })
    if not drift_flags:
        drift_flags.append({
            "level": "green",
            "code": "NO_DRIFT_FLAGS",
            "message": "no drift flags currently tripped",
        })

    return {
        "as_of_ms": now_ms,
        "as_of_iso": _iso_utc(now_ms),
        "mode": "wave2_observation_gate",
        "services": {
            "wave2_live_recorder": {
                "running": wave2_running,
                "worker_count": procs["wave2_live_workers"],
                "process_chain_count": procs["wave2_live_chain"],
                "kill_command": "screen -S wave2_live -X quit",
            },
            "btc5m_recorder": {
                "running": btc_running,
                "worker_count": procs["btc5m_workers"],
                "process_chain_count": procs["btc5m_chain"],
                "kill_command": "screen -S recorder -X quit",
            },
            "dashboard": {
                "running": dash_running,
                "worker_count": procs["dash_workers"],
                "process_chain_count": procs["dash_chain"],
                "kill_command": "screen -S dashv2 -X quit",
            },
        },
        "files": {
            "noncrypto_status_json": status_meta,
            "noncrypto_journal_jsonl": journal_meta,
            "wave2_recorder_log": wave2_log_meta,
            "journal_stalled_s": stalled_s,
        },
        "gate": {
            "bucket_by": status.get("bucket_by"),
            "cycle": status.get("cycle"),
            "known_slug_count": status.get("known_slug_count"),
            "resolved_total": status.get("resolved_total"),
            "live_resolved_total": status.get("live_resolved_total"),
            "backfill_resolved_total": status.get("backfill_resolved_total"),
            "resolved_by_day_live": status.get("resolved_by_day_live") or {},
            "resolved_by_day_backfill": status.get("resolved_by_day_backfill") or {},
            "resolution": status.get("resolution") or {},
        },
        "drift_flags": drift_flags,
        "kill_switch": {
            "stop_wave2": "screen -S wave2_live -X quit",
            "stop_btc5m": "screen -S recorder -X quit",
            "stop_dashboard": "screen -S dashv2 -X quit",
            "stop_all_three": (
                "screen -S wave2_live -X quit && "
                "screen -S recorder -X quit && "
                "screen -S dashv2 -X quit"
            ),
        },
    }


# ---------------------------------------------------------------------------
# Regime tracker — used only by /api/v2/regime_stats
# ---------------------------------------------------------------------------

_regime_tracker_ref: Any = None


def set_regime_tracker(tracker: Any) -> None:
    """Register the live ``AssetRegimeTracker`` so `/api/v2/regime_stats` can
    read in-memory rolling win-rate. When the tracker is ``None`` (default),
    the route falls back to computing from the paper-trades journal.
    """
    global _regime_tracker_ref
    _regime_tracker_ref = tracker


def _compute_regime_stats_from_journals(
    *,
    since_ms: int = 0,
    asset: str = "all",
) -> list[dict[str, Any]]:
    """Fallback: per-asset rolling win rate (30-trade window) computed from
    the post-reset slice of `paper_trades.jsonl`. Streams the journal
    line-by-line per CLAUDE.md Large File Safety rule.
    """
    WINDOW = 30
    outcomes: dict[str, deque] = {}
    target_asset = _normalize_asset(asset)

    if not PAPER_TRADES_JSONL.exists():
        return []

    with PAPER_TRADES_JSONL.open() as f:
        for line in f:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("event") != "resolve":
                continue
            o = ev.get("order") or {}
            ts = int(o.get("resolution_ts_ms") or 0)
            if since_ms > 0 and ts < since_ms:
                continue
            a = _normalize_asset(o.get("asset"))
            if not a:
                continue
            if target_asset not in ("", "all") and a != target_asset:
                continue
            if a not in outcomes:
                outcomes[a] = deque(maxlen=WINDOW)
            pnl = float(o.get("pnl") or 0)
            outcomes[a].append(pnl > 0)

    result = []
    for a in sorted(outcomes):
        dq = outcomes[a]
        n = len(dq)
        if n == 0:
            continue
        wins = sum(dq)
        result.append({
            "asset": a,
            "window": n,
            "wins": wins,
            "win_rate": round(wins / n * 100, 1),
        })
    return result


# ===========================================================================
# Routes — one per metric group, each calls exactly one aggregator function
# ===========================================================================

@app.get("/", response_class=HTMLResponse)
async def root(request: Request) -> HTMLResponse:
    """Serve the v3 dashboard HTML with cache-busted static-asset references.

    The `asset_version` is computed from the combined mtime of dashboard_v3.js
    and dashboard_v3.css so the browser always fetches fresh assets when
    either file changes — no more stale-cache debugging sessions.
    """
    js_path = DASH_DIR / "static" / "dashboard_v3.js"
    css_path = DASH_DIR / "static" / "dashboard_v3.css"
    mtime = 0
    for p in (js_path, css_path):
        if p.exists():
            mtime = max(mtime, int(p.stat().st_mtime))
    asset_version = str(mtime) or "0"
    return templates.TemplateResponse(
        "dashboard_v3.html",
        {"request": request, "asset_version": asset_version},
    )


@app.get("/ops", response_class=HTMLResponse)
async def ops_root(request: Request) -> HTMLResponse:
    """Simple operator dashboard: drift flags + kill commands."""
    js_path = DASH_DIR / "static" / "ops_dashboard.js"
    css_path = DASH_DIR / "static" / "ops_dashboard.css"
    mtime = 0
    for p in (js_path, css_path):
        if p.exists():
            mtime = max(mtime, int(p.stat().st_mtime))
    asset_version = str(mtime) or "0"
    return templates.TemplateResponse(
        "ops_dashboard.html",
        {"request": request, "asset_version": asset_version},
    )


@app.get("/shadow", response_class=HTMLResponse)
async def shadow_root(_request: Request) -> HTMLResponse:
    """Operator dashboard for Wave 2 Shadow Alpha v0."""
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Polymarket Alpha Dashboard</title>
  <style>
    :root {
      --bg: #070b12;
      --panel: #111827;
      --panel-2: #0f172a;
      --line: #23314a;
      --text: #e6edf7;
      --muted: #8ea2bf;
      --good: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
      --blue: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      font-family: "IBM Plex Mono", "JetBrains Mono", SFMono-Regular, Menlo, monospace;
      margin: 0;
      color: var(--text);
      background: radial-gradient(1200px 500px at 10% -20%, #1b2a45 0%, transparent 60%), var(--bg);
      min-height: 100vh;
    }
    .wrap { max-width: 1240px; margin: 18px auto 40px; padding: 0 14px; }
    h1 { margin: 0; font-size: 24px; letter-spacing: 0.2px; }
    .muted { color: var(--muted); }
    .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    .top {
      border: 1px solid var(--line);
      background: linear-gradient(180deg, #121a2a 0%, #0c1322 100%);
      border-radius: 12px;
      padding: 14px;
      margin-bottom: 12px;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border-radius: 999px;
      padding: 6px 12px;
      font-weight: 700;
      font-size: 13px;
      border: 1px solid transparent;
    }
    .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
    .pill.good { color: #baf7cc; border-color: #1b5f34; background: rgba(34,197,94,.14); }
    .pill.warn { color: #ffdf9c; border-color: #7d5311; background: rgba(245,158,11,.13); }
    .pill.bad { color: #ffc6c6; border-color: #7a2525; background: rgba(239,68,68,.14); }
    .links { margin-left: auto; display: flex; gap: 10px; flex-wrap: wrap; }
    a { color: var(--blue); text-decoration: none; }
    a:hover { text-decoration: underline; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .card {
      border: 1px solid var(--line);
      border-radius: 12px;
      background: var(--panel);
      padding: 12px;
    }
    .label { font-size: 12px; color: var(--muted); margin-bottom: 6px; text-transform: uppercase; letter-spacing: .4px; }
    .big { font-size: 24px; font-weight: 700; line-height: 1.1; }
    .sub { font-size: 13px; color: var(--muted); margin-top: 4px; }
    .panel-title { font-size: 14px; font-weight: 700; margin-bottom: 10px; color: #c7d7ef; }
    .pipeline {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 10px;
    }
    .step {
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px;
      background: var(--panel-2);
    }
    .step.good { border-color: #1f7d49; }
    .step.warn { border-color: #93630f; }
    .step.bad { border-color: #8a2d2d; }
    .step h3 { margin: 0 0 8px; font-size: 13px; }
    .alerts { margin: 0; padding-left: 16px; }
    .alerts li { margin: 2px 0; }
    .alerts .red { color: #ffb4b4; }
    .alerts .yellow { color: #ffdf9c; }
    .alerts .green { color: #baf7cc; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { border-top: 1px solid var(--line); padding: 7px 6px; text-align: left; }
    th { color: var(--muted); font-weight: 600; }
    .mono { font-family: inherit; white-space: pre-wrap; word-break: break-word; }
    details { margin-top: 10px; }
    summary { cursor: pointer; color: var(--muted); }
    /* -- AXIS-2 V0.2 MANAGER DASHBOARD ---------------------------------- */
    #axis2-panel {
      border-color: #38bdf8;
      background:
        radial-gradient(900px 220px at 0% 0%, rgba(56,189,248,.18), transparent 60%),
        linear-gradient(180deg, #0d1b2f 0%, #0c1322 100%);
      margin-top: 18px;
    }
    #axis2-panel .panel-title {
      color: #bae6fd;
      font-size: 17px;
      letter-spacing: 0.3px;
    }
    #axis2-panel .axis2-subtitle {
      font-size: 12px;
      color: var(--muted);
      margin-top: -4px;
      margin-bottom: 12px;
      line-height: 1.5;
    }
    .axis2-banner {
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px 12px;
      margin-bottom: 10px;
      font-weight: 700;
      font-size: 13px;
      letter-spacing: 0.2px;
    }
    .axis2-banner.error {
      border-color: #8a2d2d;
      background: rgba(239,68,68,.18);
      color: #ffc6c6;
    }
    .axis2-banner.diagnostic {
      border-color: #7d5311;
      background: rgba(245,158,11,.13);
      color: #ffdf9c;
    }
    .axis2-manager-grid {
      display: grid;
      grid-template-columns: minmax(260px, 1.2fr) minmax(260px, 1fr);
      gap: 12px;
      margin-bottom: 12px;
    }
    .axis2-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 10px;
    }
    .axis2-card {
      border: 1px solid var(--line);
      border-radius: 12px;
      background: rgba(15,23,42,.92);
      padding: 12px;
    }
    .axis2-card.hot { border-color: #1f7d49; background: rgba(20,83,45,.22); }
    .axis2-card.watch { border-color: #93630f; background: rgba(120,53,15,.20); }
    .axis2-card.stop { border-color: #8a2d2d; background: rgba(127,29,29,.22); }
    .axis2-card .label {
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: .4px;
      margin-bottom: 6px;
    }
    .axis2-card .big {
      font-size: 26px;
      font-weight: 800;
      line-height: 1.05;
    }
    .axis2-card .sub {
      font-size: 12px;
      color: var(--muted);
      margin-top: 6px;
      line-height: 1.45;
    }
    .axis2-hero {
      border: 1px solid #1f7d49;
      border-radius: 14px;
      padding: 14px;
      background: rgba(20,83,45,.18);
    }
    .axis2-hero .label { color: #baf7cc; }
    .axis2-hero-number { font-size: 46px; font-weight: 900; line-height: .95; color: #baf7cc; }
    .axis2-hero-line { color: #d9fbe5; margin-top: 8px; font-size: 13px; }
    .axis2-progress-row { margin-top: 10px; }
    .axis2-progress-label { display:flex; justify-content:space-between; gap:10px; font-size:12px; color:var(--muted); margin-bottom:4px; }
    .axis2-progress-shell { height: 11px; border:1px solid var(--line); border-radius:999px; overflow:hidden; background:#07111f; }
    .axis2-progress-fill { height:100%; width:0%; background:linear-gradient(90deg,#38bdf8,#22c55e); transition:width .4s ease; }
    .axis2-decision-list { margin: 0; padding-left: 18px; color: var(--muted); font-size: 13px; line-height: 1.6; }
    .axis2-decision-list strong { color: var(--text); }
    .axis2-lag-chip {
      display: inline-block;
      border-radius: 999px;
      padding: 2px 8px;
      font-size: 11px;
      font-weight: 700;
      margin-right: 4px;
      border: 1px solid transparent;
    }
    .axis2-lag-chip.green { color: #baf7cc; border-color: #1b5f34; background: rgba(34,197,94,.14); }
    .axis2-lag-chip.yellow { color: #ffdf9c; border-color: #7d5311; background: rgba(245,158,11,.13); }
    .axis2-lag-chip.red { color: #ffc6c6; border-color: #7a2525; background: rgba(239,68,68,.14); }
    .axis2-mini-table td { border-top: 1px solid rgba(35,49,74,.7); padding: 5px 4px; }
    @media (max-width: 780px) { .axis2-manager-grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="top">
      <div class="row">
        <h1>Polymarket Alpha Dashboard</h1>
        <div id="overall-pill" class="pill warn"><span class="dot"></span><span>Loading</span></div>
        <div class="links">
          <a href="/api/shadow_alpha_axis2" target="_blank">axis-2 alpha</a>
          <a href="/api/shadow_alpha_axis2_poll_lag" target="_blank">lag</a>
          <a href="/api/health" target="_blank">health api</a>
          <a href="/api/shadow_alpha_v2" target="_blank">v0.1 diagnostic</a>
        </div>
      </div>
      <div class="row" style="margin-top:8px">
        <div class="muted">Last update: <span id="as-of">-</span></div>
        <div class="muted">Shadow state: <span id="shadow-state">-</span></div>
        <div class="muted">Source state: <span id="source-state">-</span></div>
      </div>
      <div id="overall-msg" class="sub" style="margin-top:8px">Fetching snapshot...</div>
    </div>

    <!-- AXIS-2 V0.2 MANAGER DASHBOARD -->
    <div class="card" id="axis2-panel">
      <div class="panel-title">Shadow Alpha v0.2 — Live Paper Alpha</div>
      <div class="axis2-subtitle">
        <span id="axis2-status" style="display:none">Shadow Alpha v0.2 (axis-2) · DIAGNOSTIC ONLY — NOT A DEPLOYMENT SIGNAL · Wave 2 Shadow Alpha v0.1</span>
        This is the current critical-path experiment. It uses independent Binance + Polymarket CLOB polling, paper trades only, and should be judged by clean true-forward PnL after costs. Raw endpoints:
        <a href="/api/shadow_alpha_axis2" target="_blank">alpha</a>,
        <a href="/api/shadow_alpha_axis2_poll_lag" target="_blank">lag</a>,
        <a href="/api/shadow_alpha_axis2_refusals" target="_blank">refusals</a>,
        <a href="/api/shadow_alpha_axis2_trades" target="_blank">trades</a>.
      </div>
      <div id="axis2-error-banner" class="axis2-banner error" style="display:none;">
        <span>STOP · </span><span id="axis2-error-code">—</span>
        <span style="margin-left:8px; font-weight:400;">·</span>
        <span id="axis2-error-message" style="margin-left:8px; font-weight:400;">—</span>
      </div>
      <div id="axis2-diagnostic-banner" class="axis2-banner diagnostic" style="display:none;">
        Observation only until enough resolved clean trades accumulate.
      </div>

      <div class="axis2-manager-grid">
        <div class="axis2-hero">
          <div class="label">Are we making money?</div>
          <div id="axis2-net-pnl" class="axis2-hero-number">—</div>
          <div id="axis2-pnl-line" class="axis2-hero-line">Waiting for resolved paper trades.</div>
          <div class="axis2-progress-row">
            <div class="axis2-progress-label"><span>Preliminary readout</span><span id="axis2-progress-30-label">— / 30</span></div>
            <div class="axis2-progress-shell"><div id="axis2-progress-30" class="axis2-progress-fill"></div></div>
          </div>
          <div class="axis2-progress-row">
            <div class="axis2-progress-label"><span>Decision readout</span><span id="axis2-progress-100-label">— / 100</span></div>
            <div class="axis2-progress-shell"><div id="axis2-progress-100" class="axis2-progress-fill"></div></div>
          </div>
        </div>
        <div class="axis2-card">
          <div class="label">Manager verdict</div>
          <div id="axis2-manager-verdict" class="big">—</div>
          <div id="axis2-manager-reason" class="sub">—</div>
          <ol class="axis2-decision-list">
            <li><strong>Stop now</strong> if invariants fail or max drawdown &gt; $150.</li>
            <li><strong>Ignore as evidence</strong> while n_eff &lt; 30.</li>
            <li><strong>Review seriously</strong> at n_eff ≥ 30; decide at n_eff ≥ 100.</li>
          </ol>
        </div>
      </div>

      <div class="axis2-grid">
        <div class="axis2-card hot"><div class="label">Resolved / Open</div><div id="axis2-counts" class="big">—</div><div id="axis2-counts-sub" class="sub">—</div></div>
        <div class="axis2-card"><div class="label">Win Rate</div><div id="axis2-win-rate" class="big">—</div><div id="axis2-win-sub" class="sub">—</div></div>
        <div class="axis2-card"><div class="label">PnL / Trade</div><div id="axis2-pnl-trade" class="big">—</div><div id="axis2-pnl-trade-sub" class="sub">after fees</div></div>
        <div class="axis2-card"><div class="label">Risk</div><div id="axis2-max-dd" class="big">—</div><div id="axis2-risk-sub" class="sub">drawdown cap: $150</div></div>
        <div class="axis2-card"><div class="label">Trust</div><div id="axis2-trust" class="big">—</div><div id="axis2-trust-sub" class="sub">—</div></div>
        <div class="axis2-card"><div class="label">Pipeline Heartbeats</div><div id="axis2-heartbeats" class="sub">—</div></div>
        <div class="axis2-card"><div class="label">Poll Lag</div><div id="axis2-lag-summary" class="sub">—</div></div>
        <div class="axis2-card"><div class="label">Refusals</div><div id="axis2-refusals" class="sub">—</div></div>
      </div>
      <div class="axis2-card" style="margin-top:10px;">
        <div class="label">All Paper Trades So Far</div>
        <table class="axis2-mini-table"><thead><tr><th>Window</th><th>Side</th><th>Entry</th><th>Outcome</th><th>PnL</th><th>Source</th></tr></thead><tbody id="axis2-recent-body"><tr><td colspan="6" class="muted">loading…</td></tr></tbody></table>
      </div>
    </div>


    <div id="evidence-banner" class="card" style="margin-bottom:12px; border-color:#8a2d2d; background:rgba(127,29,29,.22); display:none;">
      <div class="panel-title" style="color:#fecaca">Evidence Status</div>
      <div id="evidence-title" class="big" style="font-size:20px">-</div>
      <div id="evidence-msg" class="sub" style="color:#fecaca">-</div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="label">Shadow Runner</div>
        <div id="k-shadow" class="big">-</div>
        <div id="k-shadow-sub" class="sub">-</div>
      </div>
      <div class="card">
        <div class="label">Source Producer</div>
        <div id="k-source" class="big">-</div>
        <div id="k-source-sub" class="sub">-</div>
      </div>
      <div class="card">
        <div class="label">BTC Recorder</div>
        <div id="k-recorder" class="big">-</div>
        <div id="k-recorder-sub" class="sub">-</div>
      </div>
      <div class="card">
        <div class="label">Source Rows</div>
        <div id="k-source-rows" class="big">-</div>
        <div id="k-source-rows-sub" class="sub">-</div>
      </div>
      <div class="card">
        <div class="label">Predictions</div>
        <div id="k-preds" class="big">-</div>
        <div id="k-preds-sub" class="sub">-</div>
      </div>
      <div class="card">
        <div class="label">Direction Mix</div>
        <div id="k-mix" class="big">-</div>
        <div id="k-mix-sub" class="sub">UP/DOWN split</div>
      </div>
      <div class="card">
        <div class="label">Alpha Status</div>
        <div id="k-alpha-status" class="big">-</div>
        <div id="k-alpha-status-sub" class="sub">resolved n: -</div>
      </div>
      <div class="card">
        <div class="label">Net PnL (Resolved)</div>
        <div id="k-alpha-net" class="big">-</div>
        <div id="k-alpha-net-sub" class="sub">per trade: -</div>
      </div>
      <div class="card">
        <div class="label">Win Rate (Resolved)</div>
        <div id="k-alpha-win" class="big">-</div>
        <div id="k-alpha-win-sub" class="sub">max drawdown: -</div>
      </div>
    </div>

    <div class="card" style="margin-bottom:12px">
      <div class="panel-title">Pipeline Stages</div>
      <div class="pipeline">
        <div id="step-recorder" class="step"><h3>1) BTC Recorder</h3><div id="step-recorder-txt" class="sub">-</div></div>
        <div id="step-producer" class="step"><h3>2) Source Producer</h3><div id="step-producer-txt" class="sub">-</div></div>
        <div id="step-source" class="step"><h3>3) Source File</h3><div id="step-source-txt" class="sub">-</div></div>
        <div id="step-shadow" class="step"><h3>4) Shadow Runner</h3><div id="step-shadow-txt" class="sub">-</div></div>
        <div id="step-preds" class="step"><h3>5) Predictions</h3><div id="step-preds-txt" class="sub">-</div></div>
        <div id="step-alpha" class="step"><h3>6) Alpha Metrics</h3><div id="step-alpha-txt" class="sub">-</div></div>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="panel-title">Alerts</div>
        <ul id="alerts" class="alerts"></ul>
      </div>
      <div class="card">
        <div class="panel-title">Control Commands</div>
        <div class="mono" id="cmds">-</div>
      </div>
    </div>

    <div class="card" style="margin-top:12px">
      <div class="panel-title">File Freshness</div>
      <table>
        <thead>
          <tr><th>File</th><th>Exists</th><th>Size</th><th>Age</th><th>Updated</th></tr>
        </thead>
        <tbody id="files-body"></tbody>
      </table>
      <details>
        <summary>Raw payload</summary>
        <pre id="raw" class="mono"></pre>
      </details>
    </div>

  </div>
  <script>
    function n(v) {
      if (v == null || Number.isNaN(Number(v))) return "-";
      return Number(v).toLocaleString();
    }
    function usd(v) {
      if (v == null || Number.isNaN(Number(v))) return "-";
      const x = Number(v);
      const sign = x > 0 ? "+" : "";
      return sign + "$" + x.toFixed(2);
    }
    function sec(v) {
      if (v == null || Number.isNaN(Number(v))) return "-";
      const s = Number(v);
      if (s < 60) return s.toFixed(0) + "s";
      if (s < 3600) return (s / 60).toFixed(1) + "m";
      return (s / 3600).toFixed(2) + "h";
    }
    function setPill(level, txt) {
      const pill = document.getElementById("overall-pill");
      pill.className = "pill " + level;
      pill.querySelector("span:last-child").textContent = txt;
    }
    function setStep(id, level, text) {
      const el = document.getElementById(id);
      el.className = "step " + level;
      const t = document.getElementById(id + "-txt");
      if (t) t.textContent = text;
    }
    function boolText(v) { return v ? "ON" : "OFF"; }
    function levelFromAlerts(alerts) {
      if (!Array.isArray(alerts) || alerts.length === 0) return "warn";
      if (alerts.some(a => a.level === "red")) return "bad";
      if (alerts.some(a => a.level === "yellow")) return "warn";
      return "good";
    }
    async function tick() {
      try {
        const r = await fetch("/api/shadow_alpha_v2");
        const d = await r.json();
        const m = d.metrics || {};
        const alpha = d.alpha || {};
        const svc = d.service || {};
        const src = d.source_service || {};
        const rec = d.recorder_service || {};
        const evidence = d.evidence || {};

        document.getElementById("as-of").textContent = d.as_of_iso || "-";
        document.getElementById("shadow-state").textContent = svc.state || "-";
        document.getElementById("source-state").textContent = src.state || "-";

        const alerts = Array.isArray(d.alerts) ? d.alerts : [];
        const overallLevel = levelFromAlerts(alerts);
        const v01OnlyCodes = new Set(["UPSTREAM_JOURNAL_STALE", "PREDICTIONS_EMPTY", "SOURCE_EMPTY"]);
        const v01OnlyStale = alerts.length > 0 && alerts.every(a => v01OnlyCodes.has(a.code || ""));
        if (evidence.replay_only) {
          setPill("bad", "REPLAY ONLY");
          document.getElementById("overall-msg").textContent = evidence.message || "Shadow lane frozen as replay-only.";
        } else if (v01OnlyStale) {
          setPill("warn", "V0.1 STALE");
          document.getElementById("overall-msg").textContent = "v0.1 diagnostics are stale; the active alpha experiment is v0.2 below.";
        } else if (overallLevel === "bad") {
          setPill("bad", "ATTENTION");
          document.getElementById("overall-msg").textContent = "Pipeline has at least one blocking issue.";
        } else if (overallLevel === "warn") {
          setPill("warn", "RUNNING WITH WARNINGS");
          document.getElementById("overall-msg").textContent = "System is live, but one or more stages are stale or empty.";
        } else {
          setPill("good", "HEALTHY");
          document.getElementById("overall-msg").textContent = "All core shadow stages are healthy.";
        }

        const banner = document.getElementById("evidence-banner");
        if (evidence.replay_only) {
          banner.style.display = "block";
          document.getElementById("evidence-title").textContent = evidence.label || "REPLAY_ONLY_DIAGNOSTIC";
          document.getElementById("evidence-msg").textContent = evidence.message || "-";
        } else {
          banner.style.display = "none";
        }

        document.getElementById("k-shadow").textContent = boolText(svc.running);
        document.getElementById("k-shadow-sub").textContent = "state=" + (svc.state || "-") + " | heartbeat=" + sec(svc.heartbeat_age_s);
        document.getElementById("k-source").textContent = boolText(src.running);
        document.getElementById("k-source-sub").textContent = "state=" + (src.state || "-") + " | heartbeat=" + sec(src.heartbeat_age_s);
        document.getElementById("k-recorder").textContent = boolText(rec.running);
        document.getElementById("k-recorder-sub").textContent = "workers=" + n(rec.worker_count);
        document.getElementById("k-source-rows").textContent = n(m.source_rows);
        document.getElementById("k-source-rows-sub").textContent = "unique markets=" + n(m.unique_prediction_markets);
        document.getElementById("k-preds").textContent = n(m.prediction_rows);
        document.getElementById("k-preds-sub").textContent = "events_seen=" + n((d.status || {}).events_seen) + ", emitted=" + n((d.status || {}).predictions_emitted);
        document.getElementById("k-mix").textContent = "UP " + n((m.side_counts || {}).UP) + " / DOWN " + n((m.side_counts || {}).DOWN);
        document.getElementById("k-mix-sub").textContent = "last prediction: " + (m.last_prediction_time_utc || "-");
        document.getElementById("k-alpha-status").textContent = evidence.replay_only ? (evidence.label || "REPLAY_ONLY_DIAGNOSTIC") : (alpha.status || "-");
        document.getElementById("k-alpha-status-sub").textContent = evidence.replay_only
          ? "resolved n=" + n(alpha.n_resolved) + " / decision-use=INVALID"
          : "resolved n=" + n(alpha.n_resolved) + " / unresolved=" + n(alpha.n_unresolved);
        document.getElementById("k-alpha-net").textContent = usd(alpha.net_pnl);
        document.getElementById("k-alpha-net-sub").textContent = evidence.replay_only
          ? "replay-diagnostic only | gross: " + usd(alpha.gross_pnl)
          : "per trade: " + usd(alpha.net_pnl_per_trade) + " | gross: " + usd(alpha.gross_pnl);
        document.getElementById("k-alpha-win").textContent = (alpha.win_rate != null ? (Number(alpha.win_rate) * 100).toFixed(1) + "%" : "-");
        document.getElementById("k-alpha-win-sub").textContent = evidence.replay_only
          ? "not forward-valid | max drawdown: " + usd(alpha.max_drawdown)
          : "max drawdown: " + usd(alpha.max_drawdown);

        setStep("step-recorder", rec.running ? "good" : "bad", "running=" + boolText(rec.running));
        setStep("step-producer", evidence.replay_only ? "warn" : (src.running ? "good" : "warn"), "running=" + boolText(src.running) + ", heartbeat=" + sec(src.heartbeat_age_s));
        setStep("step-source", (m.source_rows || 0) > 0 ? "good" : "warn", "rows=" + n(m.source_rows) + ", last market=" + (m.last_source_market_id || "-"));
        const shadowBadState = String(svc.state || "").startsWith("blocked") || String(svc.state || "").startsWith("failed") || String(svc.state || "").startsWith("refused");
        setStep("step-shadow", evidence.replay_only ? "bad" : ((svc.running && !shadowBadState) ? "good" : "bad"), "running=" + boolText(svc.running) + ", state=" + (svc.state || "-"));
        setStep("step-preds", (m.prediction_rows || 0) > 0 ? "good" : "warn", "rows=" + n(m.prediction_rows));
        const alphaStatus = String(alpha.status || "");
        let alphaLevel = "warn";
        if (evidence.replay_only) alphaLevel = "bad";
        else if (alphaStatus === "PASS_SIGNAL_GRADE" || alphaStatus === "PASS_PRELIMINARY") alphaLevel = "good";
        else if (alphaStatus === "FAIL" || alphaStatus === "FAIL_RISK_CAP") alphaLevel = "bad";
        else if (alphaStatus === "NO_DATA") alphaLevel = "warn";
        setStep(
          "step-alpha",
          alphaLevel,
          "status=" + (evidence.replay_only ? (evidence.label || "REPLAY_ONLY_DIAGNOSTIC") : (alpha.status || "-")) +
          ", resolved n=" + n(alpha.n_resolved) +
          ", net=" + usd(alpha.net_pnl)
        );

        const alertsEl = document.getElementById("alerts");
        alertsEl.innerHTML = "";
        for (const a of alerts) {
          const li = document.createElement("li");
          li.className = a.level || "yellow";
          li.textContent = "[" + (a.code || "ALERT") + "] " + (a.message || "");
          alertsEl.appendChild(li);
        }

        document.getElementById("cmds").textContent =
          "stop shadow: " + (svc.stop_command || "-") + "\\n" +
          "stop source: " + (src.stop_command || "-") + "\\n" +
          "stop recorder: " + (rec.stop_command || "-");

        const files = d.files || {};
        const rows = [
          ["shadow status", files.status_json],
          ["source status", files.source_status_json],
          ["source jsonl", files.source_jsonl],
          ["predictions jsonl", files.predictions_jsonl],
          ["upstream paper trades", files.upstream_paper_trades_jsonl],
          ["replay note", files.replay_note],
          ["shadow log", files.runner_log],
          ["source log", files.source_producer_log],
        ];
        const body = document.getElementById("files-body");
        body.innerHTML = "";
        for (const [name, meta] of rows) {
          const tr = document.createElement("tr");
          const exists = meta && meta.exists ? "yes" : "no";
          const size = meta && meta.size_bytes != null ? n(meta.size_bytes) + " B" : "-";
          const age = meta ? sec(meta.age_s) : "-";
          const when = meta && meta.mtime_iso ? meta.mtime_iso : "-";
          tr.innerHTML = "<td>" + name + "</td><td>" + exists + "</td><td>" + size + "</td><td>" + age + "</td><td>" + when + "</td>";
          body.appendChild(tr);
        }

        document.getElementById("raw").textContent = JSON.stringify(d, null, 2);
      } catch (e) {
        setPill("bad", "FETCH ERROR");
        document.getElementById("overall-msg").textContent = "Failed to fetch /api/shadow_alpha_v2: " + e;
      }
    }
    tick();
    setInterval(tick, 2000);

    // -------------------------------------------------------------------
    // AXIS-2 V0.2 independent manager dashboard.
    // Fetches ONLY from /api/shadow_alpha_axis2 family; never blends with
    // v0.1 (/api/shadow_alpha_v2). Paper-only until manager sign-off.
    // -------------------------------------------------------------------
    function pct(v) {
      if (v == null || Number.isNaN(Number(v))) return "-";
      return (Number(v) * 100).toFixed(1) + "%";
    }
    function clampPct(v, target) {
      if (!target || target <= 0) return 0;
      return Math.max(0, Math.min(100, (Number(v || 0) / target) * 100));
    }
    function ageFromIso(iso) {
      if (!iso) return "-";
      const t = Date.parse(iso);
      if (!Number.isFinite(t)) return "-";
      return sec((Date.now() - t) / 1000);
    }
    function compactUtc(iso) {
      if (!iso) return "-";
      const t = Date.parse(iso);
      if (!Number.isFinite(t)) return iso;
      return new Date(t).toISOString().slice(11, 19) + "Z";
    }
    function axis2LagChip(ms, greenMax, yellowMax) {
      if (ms == null || Number.isNaN(Number(ms))) {
        return '<span class="axis2-lag-chip yellow">—</span>';
      }
      const v = Number(ms);
      const band = v <= greenMax ? "green" : v <= yellowMax ? "yellow" : "red";
      return '<span class="axis2-lag-chip ' + band + '">' + v.toFixed(0) + 'ms</span>';
    }
    function axis2Badge(label, ok) {
      const cls = ok ? "green" : "red";
      return '<span class="axis2-lag-chip ' + cls + '">' + label + '</span>';
    }
    function axis2Verdict(alpha2, banner, contam) {
      const agg = alpha2.aggregate || {};
      const failures = (((alpha2.invariants || {}).failures) || []);
      const nEff = Number(agg.n_eff || 0);
      const dd = Number(agg.max_drawdown || 0);
      const net = Number(agg.net_pnl || 0);
      if (banner.error_banner || failures.length > 0) {
        return ["STOP", "Data invariant failed. Pull the plug until fixed.", "stop"];
      }
      if (dd > 150) {
        return ["STOP", "Max drawdown breached the $150 paper risk cap.", "stop"];
      }
      if ((contam.share_reconstructed || 0) > 0 || contam.contamination_ok === false) {
        return ["DO NOT TRUST", "Some rows are reconstructed or contaminated.", "stop"];
      }
      if (nEff < 30) {
        return ["KEEP COLLECTING", "PnL is visible, but n_eff is below 30; this is not evidence yet.", "watch"];
      }
      if (nEff < 100) {
        return [net > 0 ? "PRELIM POSITIVE" : "PRELIM NEGATIVE", "Enough for a first review, not enough for a decision.", net > 0 ? "hot" : "watch"];
      }
      return [net > 0 ? "DECISION REVIEW" : "KILL REVIEW", "n_eff ≥ 100. Manager should review the pre-reg pass/fail criteria.", net > 0 ? "hot" : "stop"];
    }
    async function axis2Tick() {
      try {
        const [ar, lr, rr, tr] = await Promise.all([
          fetch("/api/shadow_alpha_axis2").then(r => r.json()).catch(() => null),
          fetch("/api/shadow_alpha_axis2_poll_lag").then(r => r.json()).catch(() => null),
          fetch("/api/shadow_alpha_axis2_refusals").then(r => r.json()).catch(() => null),
          fetch("/api/shadow_alpha_axis2_trades").then(r => r.json()).catch(() => null),
        ]);
        const alpha2 = (ar && ar.alpha) || {};
        const banner = (ar && ar.banner) || {};
        const agg = alpha2.aggregate || {};
        const cohorts = alpha2.cohorts || {};
        const tf = cohorts.true_forward || agg;
        const contam = alpha2.contamination_summary || {};
        const constants = alpha2.constants || {};
        const failures = (((alpha2.invariants || {}).failures) || []).map(String);
        const nTotal = Number(contam.n_total_predictions || 0);
        const nResolved = Number(agg.n_resolved || tf.n_resolved || 0);
        const nOpen = Number(contam.n_unresolved || Math.max(0, nTotal - nResolved));
        const nEff = Number(agg.n_eff || tf.n_eff || 0);
        const prelimFloor = Number(constants.N_PRELIMINARY_FLOOR || 30);
        const decisionFloor = Number(constants.N_DECISION_FLOOR || 100);
        const net = Number(agg.net_pnl || tf.net_pnl || 0);
        const maxDd = Number(agg.max_drawdown || tf.max_drawdown || 0);

        const errBanner = document.getElementById("axis2-error-banner");
        if (banner.error_banner || failures.length > 0) {
          errBanner.style.display = "";
          document.getElementById("axis2-error-code").textContent =
            banner.error_code || alpha2.error_code || "INVARIANT";
          document.getElementById("axis2-error-message").textContent =
            banner.error_message || failures[0] || "data invariant violated";
        } else {
          errBanner.style.display = "none";
        }
        const diagBanner = document.getElementById("axis2-diagnostic-banner");
        if (banner.diagnostic_only) {
          diagBanner.style.display = "";
          diagBanner.textContent = banner.diagnostic_text || "Observation only until enough resolved clean trades accumulate.";
        } else {
          diagBanner.style.display = "none";
        }

        document.getElementById("axis2-net-pnl").textContent = usd(net);
        document.getElementById("axis2-pnl-line").textContent =
          nResolved + " resolved clean paper trades · " + nOpen + " open · status " + (alpha2.status || "-");
        document.getElementById("axis2-progress-30").style.width = clampPct(nEff, prelimFloor) + "%";
        document.getElementById("axis2-progress-100").style.width = clampPct(nEff, decisionFloor) + "%";
        document.getElementById("axis2-progress-30-label").textContent = nEff.toFixed(0) + " / " + prelimFloor;
        document.getElementById("axis2-progress-100-label").textContent = nEff.toFixed(0) + " / " + decisionFloor;

        const [verdict, reason, vclass] = axis2Verdict(alpha2, banner, contam);
        const verdictEl = document.getElementById("axis2-manager-verdict");
        verdictEl.textContent = verdict;
        const verdictCard = verdictEl.closest(".axis2-card");
        if (verdictCard) verdictCard.className = "axis2-card " + vclass;
        document.getElementById("axis2-manager-reason").textContent = reason;

        document.getElementById("axis2-counts").textContent = nResolved + " / " + nOpen;
        document.getElementById("axis2-counts-sub").textContent =
          "total predictions " + nTotal + " · true-forward share " + pct(contam.share_true_forward);
        document.getElementById("axis2-win-rate").textContent = pct(agg.win_rate || tf.win_rate);
        document.getElementById("axis2-win-sub").textContent =
          "rolling 20 consistency " + pct(agg.rolling_consistency_20 || tf.rolling_consistency_20);
        document.getElementById("axis2-pnl-trade").textContent = usd(agg.net_pnl_per_trade_cost_adjusted || tf.net_pnl_per_trade_cost_adjusted || agg.net_pnl_per_trade);
        document.getElementById("axis2-pnl-trade-sub").textContent =
          "gross " + usd(agg.gross_pnl || tf.gross_pnl) + " · CS lower " + Number(agg.cs_lower || tf.cs_lower || 0).toFixed(2);
        document.getElementById("axis2-max-dd").textContent = usd(-Math.abs(maxDd));
        document.getElementById("axis2-risk-sub").textContent =
          "cap $150 · used " + ((maxDd / 150) * 100).toFixed(1) + "%";
        document.getElementById("axis2-trust").textContent =
          (alpha2.invariants_ok && contam.contamination_ok !== false) ? "CLEAN" : "BROKEN";
        document.getElementById("axis2-trust-sub").innerHTML =
          axis2Badge("E7", !failures.some(f => f.startsWith("E7"))) +
          axis2Badge("E8", !failures.some(f => f.startsWith("E8"))) +
          axis2Badge("E9", !failures.some(f => f.startsWith("E9"))) +
          axis2Badge("E10", !failures.some(f => f.startsWith("E10"))) +
          " reconstructed " + n(contam.n_historical_reconstructed || 0);

        const hb = (rr && rr.heartbeats) || {};
        document.getElementById("axis2-heartbeats").innerHTML =
          "Binance " + ageFromIso(hb.binance_utc) + " ago<br>" +
          "CLOB " + ageFromIso(hb.clob_utc) + " ago<br>" +
          "Merger " + ageFromIso(hb.merger_utc || (ar && ar.merger_status && ar.merger_status.heartbeat_utc)) + " ago<br>" +
          "Runner " + ageFromIso(hb.runner_utc || (ar && ar.runner_status && ar.runner_status.heartbeat_utc)) + " ago<br>" +
          "Resolver " + ageFromIso(hb.resolver_utc) + " ago";

        if (lr) {
          const b = lr.binance || {};
          const c = lr.clob || {};
          document.getElementById("axis2-lag-summary").innerHTML =
            "Binance p50/p95/p99 " + axis2LagChip(b.p50_ms, 1000, 2000) + axis2LagChip(b.p95_ms, 1000, 2000) + axis2LagChip(b.p99_ms, 1000, 2000) +
            "<br>CLOB p50/p95/p99 " + axis2LagChip(c.p50_ms, 3000, 5000) + axis2LagChip(c.p95_ms, 3000, 5000) + axis2LagChip(c.p99_ms, 3000, 5000);
        }
        if (rr) {
          const counters = rr.counters || {};
          const lines = [];
          for (const [comp, dict] of Object.entries(counters)) {
            if (!dict || typeof dict !== "object") continue;
            const hardish = Object.entries(dict).filter(([k, v]) => Number(v) && !String(k).startsWith("warn"));
            const total = hardish.reduce((acc, [, v]) => acc + Number(v || 0), 0);
            lines.push(comp + ": " + (total === 0 ? "0 hard" : total + " hard"));
          }
          document.getElementById("axis2-refusals").textContent = lines.length ? lines.join(" · ") : "—";
        }

        const tradeRows = (tr && tr.rows) || [];
        const tableRows = tradeRows.length ? tradeRows.map((r) => {
          const pnl = r.net_pnl == null ? "OPEN" : usd(r.net_pnl);
          const pnlClass = r.net_pnl == null ? "muted" : (Number(r.net_pnl) >= 0 ? "green" : "red");
          const outcome = r.outcome_side || "OPEN";
          return `<tr>
            <td>${compactUtc(r.window_start_utc)}</td>
            <td>${r.predicted_side || "-"}</td>
            <td>${r.entry_price == null ? "-" : Number(r.entry_price).toFixed(2)}</td>
            <td>${outcome}</td>
            <td class="${pnlClass}">${pnl}</td>
            <td>${r.resolution_source || r.status || "-"}</td>
          </tr>`;
        }).join("") : '<tr><td colspan="6" class="muted">no trades yet</td></tr>';
        document.getElementById("axis2-recent-body").innerHTML = tableRows;
      } catch (e) {
        // Swallow quietly; the panel keeps its last-good values.
      }
    }
    axis2Tick();
    setInterval(axis2Tick, 3000);
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/api/shadow_alpha")
def api_shadow_alpha() -> JSONResponse:
    """Retired endpoint. The legacy local-math shadow-alpha eval is
    deleted; callers must migrate to `/api/shadow_alpha_v2` which returns
    the canonical EvalResult from the unified evaluator.
    """
    return JSONResponse(
        {
            "error": "Gone",
            "code": "HTTP_410_SHADOW_ALPHA_V1_RETIRED",
            "message": (
                "/api/shadow_alpha (legacy local-math) is retired per "
                "C10 v2 §7.6. Use /api/shadow_alpha_v2 for the unified "
                "EvalResult JSON. Dashboard widgets read from the new "
                "endpoint."
            ),
            "redirect_to": "/api/shadow_alpha_v2",
        },
        status_code=410,
    )


@app.get("/pnl", response_class=HTMLResponse)
async def pnl_focus_root(_request: Request) -> HTMLResponse:
    """Minimal PnL-focused operator view.

    This page intentionally hides most pipeline detail and only surfaces
    core alpha metrics + recent resolved outcomes.
    """
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PnL Focus Dashboard</title>
  <style>
    :root {
      --bg: #070a12;
      --panel: #111827;
      --line: #263246;
      --text: #e5edf9;
      --muted: #95a9c7;
      --green: #22c55e;
      --red: #ef4444;
      --amber: #f59e0b;
      --cyan: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--text);
      background: radial-gradient(1100px 520px at 12% -18%, #1a2a47 0%, transparent 60%), var(--bg);
      font-family: "IBM Plex Sans", "Avenir Next", "Segoe UI", sans-serif;
    }
    .wrap { max-width: 1680px; margin: 20px auto 36px; padding: 0 14px; }
    .top {
      border: 1px solid var(--line);
      background: linear-gradient(180deg, #121a2b, #0c1320);
      border-radius: 14px;
      padding: 14px;
      margin-bottom: 12px;
    }
    h1 { margin: 0; font-size: 22px; }
    .sub { color: var(--muted); font-size: 13px; margin-top: 5px; }
    .links { margin-top: 8px; display: flex; flex-wrap: wrap; gap: 10px; }
    a { color: var(--cyan); text-decoration: none; }
    a:hover { text-decoration: underline; }
    .kpis {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .card {
      border: 1px solid var(--line);
      border-radius: 12px;
      background: var(--panel);
      padding: 11px 12px;
      overflow: hidden;
    }
    .table-scroll { overflow-x: auto; margin: 8px -12px -11px; padding: 0 12px 11px; }
    .pnl-table { min-width: 1280px; table-layout: fixed; }
    .pnl-table th, .pnl-table td { vertical-align: middle; }
    /* 12 cols: lane(25) status(8) elapsed(6) lastTrade(6) resolved(5)
       avgFill(7) equity(7) return(7) execPnl(7) winRate(6) maxDD(7) fill(9) = 100 */
    .inverse-table th:nth-child(1), .inverse-table td:nth-child(1) { width: 25%; }
    .inverse-table th:nth-child(2), .inverse-table td:nth-child(2) { width: 8%; }
    .inverse-table th:nth-child(3), .inverse-table td:nth-child(3),
    .inverse-table th:nth-child(4), .inverse-table td:nth-child(4) { width: 6%; }
    .inverse-table th:nth-child(5), .inverse-table td:nth-child(5) { width: 5%; }
    .inverse-table th:nth-child(6), .inverse-table td:nth-child(6) { width: 7%; }
    .inverse-table th:nth-child(7), .inverse-table td:nth-child(7),
    .inverse-table th:nth-child(8), .inverse-table td:nth-child(8),
    .inverse-table th:nth-child(9), .inverse-table td:nth-child(9) { width: 7%; }
    .inverse-table th:nth-child(10), .inverse-table td:nth-child(10) { width: 6%; }
    .inverse-table th:nth-child(11), .inverse-table td:nth-child(11) { width: 7%; }
    .inverse-table th:nth-child(12), .inverse-table td:nth-child(12) { width: 9%; }
    .lane-name { display: block; overflow-wrap: anywhere; line-height: 1.25; }
    .lane-badges, .fill-stack { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }
    .fill-stack { justify-content: flex-start; }
    .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; }
    .value { font-size: 22px; font-weight: 700; margin-top: 3px; }
    .value.good { color: #bbf7d0; }
    .value.bad { color: #fecaca; }
    .value.warn { color: #fde68a; }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 9px 8px; text-align: left; border-bottom: 1px solid var(--line); font-size: 13px; }
    th { color: var(--muted); font-weight: 600; }
    .num { text-align: right; font-variant-numeric: tabular-nums; }
    .mono { font-family: "IBM Plex Mono", Menlo, monospace; font-size: 12px; }
    .pill { display: inline-flex; align-items: center; border-radius: 999px; padding: 2px 8px; font-size: 11px; font-weight: 700; white-space: nowrap; }
    .pill.ok { background: rgba(34,197,94,.16); color: #bbf7d0; border: 1px solid rgba(34,197,94,.35); }
    .pill.warn { background: rgba(245,158,11,.16); color: #fde68a; border: 1px solid rgba(245,158,11,.35); }
    .pill.bad { background: rgba(239,68,68,.16); color: #fecaca; border: 1px solid rgba(239,68,68,.35); }
    @media (max-width: 980px) {
      .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 640px) {
      .kpis { grid-template-columns: 1fr; }
      th:nth-child(7), td:nth-child(7),
      th:nth-child(8), td:nth-child(8) { display: none; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="top">
      <h1>PnL Focus Dashboard</h1>
      <div class="sub">
        Decision view only. Main number is unique-market executable PnL for v0.4 inverse; lane totals are secondary.
      </div>
      <div class="links">
        <a href="/shadow" target="_blank">full dashboard</a>
        <a href="/api/shadow_alpha_axis2" target="_blank">v0.2 api</a>
        <a href="/api/shadow_alpha_axis2b" target="_blank">v0.2b api</a>
        <a href="/api/shadow_alpha_axis2c" target="_blank">v0.2c api</a>
        <a href="/api/wave2_multilane_v03" target="_blank">v0.3 api</a>
        <a href="/api/wave2_inverse_v04" target="_blank">v0.4 inverse api</a>
        <a href="/api/evidence_ledger" target="_blank">evidence ledger</a>
      </div>
    </div>

    <div class="kpis">
      <div class="card">
        <div class="label">Best Lane Current Equity</div>
        <div id="best-equity" class="value">-</div>
      </div>
      <div class="card">
        <div class="label">Best Lane ROI</div>
        <div id="best-roi" class="value">-</div>
      </div>
      <div class="card">
        <div class="label">Unique-Market Exec PnL</div>
        <div id="best-net" class="value">-</div>
        <div class="sub" style="margin-top:4px;">one-trade-per-market view</div>
      </div>
      <div class="card">
        <div class="label">Elapsed since v0.4 launch</div>
        <div id="elapsed" class="value mono">-</div>
        <div class="sub" id="asof" style="margin-top:4px;">-</div>
      </div>
    </div>

    <div class="card" style="margin-bottom:12px; background:#1a1408; border-color:#5b3d12;">
      <div class="label" style="color:#fde68a;">v0.4 paper bankroll convention</div>
      <div style="margin-top:6px; font-size:13px; color:#fde68a;" id="bankroll-warning">
        Each lane is a separate $100 paper account using $10 per qualifying
        trade. Do not sum lane PnL across overlapping lanes. Unique-market
        PnL is the closest proxy for one live account.
      </div>
    </div>

    <div class="card" style="margin-bottom:12px; display:none;">
      <div class="label" style="margin-bottom:8px;">Asset Coverage</div>
      <table>
        <thead>
          <tr>
            <th>Asset</th>
            <th>Symbol</th>
            <th>Status</th>
            <th>Universe</th>
          </tr>
        </thead>
        <tbody id="asset-body">
          <tr><td colspan="4" class="mono">loading...</td></tr>
        </tbody>
      </table>
    </div>

    <div class="card" style="margin-bottom:12px; display:none;">
      <div class="label" style="margin-bottom:8px;">Variant PnL Snapshot</div>
      <table>
        <thead>
          <tr>
            <th>Variant</th>
            <th>Status</th>
            <th class="num">Resolved</th>
            <th class="num">Net PnL</th>
            <th class="num">PnL/Trade</th>
            <th class="num">Win Rate</th>
            <th class="num">Max DD</th>
            <th class="num">n_eff</th>
          </tr>
        </thead>
        <tbody id="variant-body">
          <tr><td colspan="8" class="mono">loading…</td></tr>
        </tbody>
      </table>
    </div>

    <div class="card" style="margin-bottom:12px; display:none;">
      <div class="label" style="margin-bottom:8px;">v0.3 Multilane PnL</div>
      <table>
        <thead>
          <tr>
            <th>Lane</th>
            <th>Status</th>
            <th class="num">Last Trade Ago</th>
            <th class="num">Resolved</th>
            <th class="num">Net PnL</th>
            <th class="num">Win Rate</th>
            <th class="num">Max DD</th>
          </tr>
        </thead>
        <tbody id="lane-body">
          <tr><td colspan="7" class="mono">loading…</td></tr>
        </tbody>
      </table>
    </div>

    <div class="card" style="margin-bottom:12px;">
      <div class="label" style="margin-bottom:8px;">v0.4 Inverse Per-Lane $100 Paper Bankroll</div>
      <div class="table-scroll">
      <table class="pnl-table inverse-table">
        <thead>
          <tr>
            <th>Lane</th>
            <th>Status</th>
            <th class="num">Elapsed</th>
            <th class="num">Last Trade Ago</th>
            <th class="num">Resolved</th>
            <th class="num">Avg Fill</th>
            <th class="num">Current Equity</th>
            <th class="num">Return %</th>
            <th class="num">Exec PnL</th>
            <th class="num">Win Rate</th>
            <th class="num">Max DD %</th>
            <th>Fill / Fallback</th>
          </tr>
        </thead>
        <tbody id="inverse-body">
          <tr><td colspan="12" class="mono">loading…</td></tr>
        </tbody>
      </table>
      </div>
    </div>

    <div class="card" style="display:none;">
      <div class="label" style="margin-bottom:8px;">Recent Resolved Trades (v0.2 baseline)</div>
      <table>
        <thead>
          <tr>
            <th>Window</th>
            <th>Side</th>
            <th class="num">Entry</th>
            <th>Outcome</th>
            <th class="num">Net PnL</th>
            <th>Source</th>
          </tr>
        </thead>
        <tbody id="trade-body">
          <tr><td colspan="6" class="mono">loading…</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    function usd(v) {
      if (v == null || Number.isNaN(Number(v))) return "-";
      const x = Number(v);
      const sign = x > 0 ? "+" : "";
      return sign + "$" + x.toFixed(2);
    }
    function pct(v) {
      if (v == null || Number.isNaN(Number(v))) return "-";
      return (Number(v) * 100).toFixed(1) + "%";
    }
    function n(v) {
      if (v == null || Number.isNaN(Number(v))) return "-";
      return Number(v).toLocaleString();
    }
    function statusPill(status) {
      const s = String(status || "-").toUpperCase();
      if (s.includes("PASS") || s.includes("RUNNING")) return '<span class="pill ok">' + s + '</span>';
      if (s.includes("FAIL") || s.includes("ERROR")) return '<span class="pill bad">' + s + '</span>';
      return '<span class="pill warn">' + s + '</span>';
    }
    function compactUtc(iso) {
      if (!iso) return "-";
      const t = Date.parse(iso);
      if (!Number.isFinite(t)) return iso;
      return new Date(t).toISOString().slice(11, 19) + "Z";
    }
    function parseVariant(payload) {
      const alpha = (payload && payload.alpha) || {};
      const agg = alpha.aggregate || {};
      const contam = alpha.contamination_summary || {};
      return {
        status: alpha.status || "NO_DATA",
        nResolved: Number(contam.n_resolved != null ? contam.n_resolved : (agg.n_resolved || 0)),
        net: Number(agg.net_pnl || 0),
        per: Number(agg.net_pnl_per_trade_cost_adjusted || agg.net_pnl_per_trade || 0),
        win: Number(agg.win_rate || 0),
        dd: Number(agg.max_drawdown || 0),
        nEff: Number(agg.n_eff || 0)
      };
    }
    function valueClass(v) {
      if (!Number.isFinite(v) || v === 0) return "";
      return v > 0 ? "good" : "bad";
    }
    function edgeScore(r) {
      // Quality > volume: require at least a small sample, then rank by
      // PnL/trade, win rate, and drawdown. Raw dollars are shown separately.
      if (!r || r.nResolved < 30 || !Number.isFinite(r.per)) return -Infinity;
      const ddPenalty = Math.abs(Number(r.dd || 0)) / 100.0;
      return (Number(r.per || 0) * 2.0) + (Number(r.win || 0) * 5.0) - ddPenalty;
    }
    function fmtUsd2(v) {
      if (v == null || Number.isNaN(Number(v))) return "-";
      const x = Number(v);
      return "$" + x.toFixed(2);
    }
    function fmtPct(v) {
      if (v == null || Number.isNaN(Number(v))) return "-";
      const x = Number(v);
      const sign = x > 0 ? "+" : "";
      return sign + x.toFixed(2) + "%";
    }
    function fmtElapsed(hours) {
      if (hours == null || Number.isNaN(Number(hours))) return "-";
      const h = Number(hours);
      if (h < 24) return h.toFixed(1) + "h";
      return (h / 24).toFixed(1) + "d";
    }
    function renderDecisionSummary(v04Raw) {
      const s = (v04Raw && v04Raw.unique_market_summary) || {};
      const bk = (v04Raw && v04Raw.bankroll_summary) || {};
      const exec = s.unique_executable_pnl;
      const bestEl = document.getElementById("best-net");
      bestEl.textContent = exec == null ? "waiting" : usd(exec);
      bestEl.className = "value " + (Number(exec || 0) >= 0 ? "good" : "bad");
      const equityEl = document.getElementById("best-equity");
      const roiEl = document.getElementById("best-roi");
      const elapsedEl = document.getElementById("elapsed");
      const ble = bk.best_lane_current_equity;
      const blr = bk.best_lane_roi;
      if (ble) {
        equityEl.textContent = fmtUsd2(ble.ending_equity_usd) + " · " + ble.lane_id;
        equityEl.className = "value " + (Number(ble.ending_equity_usd || 0) >= 100 ? "good" : "bad");
      } else {
        equityEl.textContent = "waiting";
        equityEl.className = "value warn";
      }
      if (blr) {
        roiEl.textContent = fmtPct(blr.roi_pct) + " · " + blr.lane_id;
        roiEl.className = "value " + (Number(blr.roi_pct || 0) >= 0 ? "good" : "bad");
      } else {
        roiEl.textContent = "waiting";
        roiEl.className = "value warn";
      }
      elapsedEl.textContent = fmtElapsed(bk.global_elapsed_hours);
      const warnEl = document.getElementById("bankroll-warning");
      if (warnEl && bk.lane_account_warning) {
        warnEl.textContent = bk.lane_account_warning;
      }
    }
    function renderSummary(rows) {
      const withNet = rows.filter(r => Number.isFinite(r.net));
      const byResolved = rows.slice().sort((a, b) => b.nResolved - a.nResolved);
      const edgeRanked = rows.slice().sort((a, b) => edgeScore(b) - edgeScore(a));
      const edge = edgeScore(edgeRanked[0]) > -Infinity ? edgeRanked[0] : null;
      const rawBest = withNet.slice().sort((a, b) => b.net - a.net)[0];

      const bestEl = document.getElementById("best-net");
      const worstEl = document.getElementById("worst-net");
      const mostEl = document.getElementById("most-resolved");

      bestEl.textContent = edge ? (edge.name + " " + usd(edge.per) + "/trade") : "need n≥30";
      bestEl.className = "value " + (edge ? valueClass(edge.per) : "warn");
      worstEl.textContent = rawBest ? (rawBest.name + " " + usd(rawBest.net)) : "-";
      worstEl.className = "value " + (rawBest ? valueClass(rawBest.net) : "");
      mostEl.textContent = byResolved.length ? (byResolved[0].name + " " + n(byResolved[0].nResolved)) : "-";
    }
    function renderVariants(rows) {
      const body = document.getElementById("variant-body");
      body.innerHTML = rows.map(r => `
        <tr>
          <td>${r.name}</td>
          <td>${statusPill(r.status)}</td>
          <td class="num">${n(r.nResolved)}</td>
          <td class="num ${r.net >= 0 ? "good" : "bad"}">${usd(r.net)}</td>
          <td class="num ${r.per >= 0 ? "good" : "bad"}">${usd(r.per)}</td>
          <td class="num">${pct(r.win)}</td>
          <td class="num bad">${usd(-Math.abs(r.dd))}</td>
          <td class="num">${r.nEff.toFixed(1)}</td>
        </tr>
      `).join("");
    }
    function renderLanes(rows) {
      const body = document.getElementById("lane-body");
      if (!rows || rows.length === 0) {
        body.innerHTML = '<tr><td colspan="7" class="mono">no v0.3 lane rows yet</td></tr>';
        return;
      }
      const sorted = rows.slice().sort((a, b) => Number(b.n_resolved || 0) - Number(a.n_resolved || 0));
      body.innerHTML = sorted.map(r => `
        <tr>
          <td class="mono">${r.lane_id || "-"}</td>
          <td>${statusPill(r.status || "-")}</td>
          <td class="num mono">${fmtElapsed(r.elapsed_since_last_trade_hours)}</td>
          <td class="num">${n(r.n_resolved || 0)}</td>
          <td class="num ${Number(r.net_pnl || 0) >= 0 ? "good" : "bad"}">${usd(r.net_pnl || 0)}</td>
          <td class="num">${pct(r.win_rate || 0)}</td>
          <td class="num bad">${usd(-Math.abs(Number(r.max_drawdown || 0)))}</td>
        </tr>
      `).join("");
    }
    function renderInverse(rows) {
      const body = document.getElementById("inverse-body");
      if (!rows || rows.length === 0) {
        body.innerHTML = '<tr><td colspan="12" class="mono">waiting for fresh inverse candidate rows</td></tr>';
        return;
      }
      // Sort by current equity descending (rank lanes by paper-bankroll).
      const sorted = rows.slice().sort((a, b) => {
        return Number(b.ending_equity_usd || 0) - Number(a.ending_equity_usd || 0);
      });
      body.innerHTML = sorted.map(r => {
        const exec = r.executable_net_pnl;
        const fill = r.executable_fill_rate;
        const missing = Number(r.live_realism_depth_missing_count || 0);
        const startEq = Number(r.starting_equity_usd ?? 100);
        const endEq = Number(r.ending_equity_usd ?? startEq);
        const roi = Number(r.roi_pct ?? 0);
        const ddPct = Number(r.max_dd_pct ?? 0);
        const avgFill = r.avg_entry_price;
        const minFill = r.min_entry_price;
        const maxFill = r.max_entry_price;
        // "$0.612 (0.55-0.79)" — avg with min-max range tooltip
        const fillCell = avgFill == null
          ? "-"
          : `<span title="min ${Number(minFill).toFixed(2)} / max ${Number(maxFill).toFixed(2)}">$${Number(avgFill).toFixed(3)}</span>`;
        const blocker = r.active_blocker ? " <span class='pill warn'>" + r.active_blocker + "</span>" : "";
        return `
        <tr>
          <td class="mono"><span class="lane-name">${r.lane_id || "-"}</span>${missing ? "<span class='lane-badges'><span class='pill warn'>fallback " + missing + "</span></span>" : ""}</td>
          <td>${statusPill(r.status || "-")}${blocker}</td>
          <td class="num mono">${fmtElapsed(r.elapsed_hours)}</td>
          <td class="num mono">${fmtElapsed(r.elapsed_since_last_trade_hours)}</td>
          <td class="num">${n(r.n_resolved || 0)}</td>
          <td class="num mono">${fillCell}</td>
          <td class="num mono ${endEq >= startEq ? "good" : "bad"}">${fmtUsd2(endEq)}</td>
          <td class="num ${roi >= 0 ? "good" : "bad"}">${fmtPct(roi)}</td>
          <td class="num ${Number(exec || 0) >= 0 ? "good" : "bad"}">${exec == null ? "-" : usd(exec)}</td>
          <td class="num">${pct(r.win_rate || 0)}</td>
          <td class="num bad">${"-" + ddPct.toFixed(2) + "%"}</td>
          <td><span>${fill == null ? "-" : pct(fill)}</span>${missing ? "<span class='fill-stack'><span class='pill warn'>+1c fallback</span></span>" : ""}</td>
        </tr>`;
      }).join("");
    }
    function renderAssets(rows) {
      const body = document.getElementById("asset-body");
      if (!rows || rows.length === 0) {
        body.innerHTML = '<tr><td colspan="4" class="mono">no asset registry loaded</td></tr>';
        return;
      }
      body.innerHTML = rows.map(r => `
        <tr>
          <td class="mono">${r.asset || "-"}</td>
          <td class="mono">${r.symbol || "-"}</td>
          <td>${statusPill(r.launch_status || "-")}</td>
          <td class="mono">${r.universe_tag || "-"}</td>
        </tr>
      `).join("");
    }
    function renderTrades(rows) {
      const body = document.getElementById("trade-body");
      if (!rows || rows.length === 0) {
        body.innerHTML = '<tr><td colspan="6" class="mono">no resolved baseline trades yet</td></tr>';
        return;
      }
      const resolved = rows.filter(r => r.net_pnl != null).slice(-20).reverse();
      body.innerHTML = resolved.length ? resolved.map(r => `
        <tr>
          <td>${compactUtc(r.window_start_utc)}</td>
          <td>${r.predicted_side || "-"}</td>
          <td class="num">${r.entry_price == null ? "-" : Number(r.entry_price).toFixed(2)}</td>
          <td>${r.outcome_side || "-"}</td>
          <td class="num ${Number(r.net_pnl || 0) >= 0 ? "good" : "bad"}">${usd(r.net_pnl)}</td>
          <td>${r.resolution_source || "-"}</td>
        </tr>
      `).join("") : '<tr><td colspan="6" class="mono">no resolved baseline trades yet</td></tr>';
    }
    async function tick() {
      try {
        const [v02Raw, v02bRaw, v02cRaw, v03Raw, v04Raw, tradesRaw] = await Promise.all([
          fetch("/api/shadow_alpha_axis2").then(r => r.json()).catch(() => null),
          fetch("/api/shadow_alpha_axis2b").then(r => r.json()).catch(() => null),
          fetch("/api/shadow_alpha_axis2c").then(r => r.json()).catch(() => null),
          fetch("/api/wave2_multilane_v03").then(r => r.json()).catch(() => null),
          fetch("/api/wave2_inverse_v04").then(r => r.json()).catch(() => null),
          fetch("/api/shadow_alpha_axis2_trades").then(r => r.json()).catch(() => null),
        ]);

        const variants = [
          { name: "v0.2 baseline", ...parseVariant(v02Raw) },
          { name: "v0.2b conviction", ...parseVariant(v02bRaw) },
          { name: "v0.2c down-filter", ...parseVariant(v02cRaw) },
        ];
        renderDecisionSummary(v04Raw);
        renderVariants(variants);
        renderAssets((v03Raw && v03Raw.assets) || []);
        renderLanes((v03Raw && v03Raw.rows) || []);
        renderInverse((v04Raw && v04Raw.rows) || []);
        renderTrades((tradesRaw && tradesRaw.rows) || []);

        document.getElementById("asof").textContent = new Date().toISOString().replace("T", " ").slice(0, 19) + "Z";
      } catch (_err) {
        // keep last good frame
      }
    }
    tick();
    setInterval(tick, 3000);
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/api/shadow_alpha_v2")
def api_shadow_alpha_v2() -> JSONResponse:
    """Wave 2 Shadow Alpha v0.1 canonical EvalResult endpoint.

    Returns the payload produced by `_build_shadow_alpha_payload()`, with
    `alpha` being the verbatim `EvalResult` from the unified evaluator
    module (`polybot.research.shadow_alpha_eval.run_evaluation`). When
    the predictions file is missing or empty the aggregator's NO_DATA
    short-circuit engages and the payload reports
    `state=NO_DATA, n_resolved=0, n_forward=0` per C10 v2 §8.3.
    """
    return JSONResponse(
        _cached("shadow_alpha_v2", 1.0, _build_shadow_alpha_payload)
    )


@app.get("/api/ops_status")
def api_ops_status() -> JSONResponse:
    return JSONResponse(_cached("ops_status", 2.0, _build_ops_status_payload))


@app.get("/api/health")
def api_health() -> JSONResponse:
    """Health tab payload. Extended for Wave 2 Day 4 with a `noncrypto`
    subkey populated from `aggregate_noncrypto_observations()`. Keeping it
    under a single endpoint preserves the "one payload per tab" contract
    from CLAUDE.md's "Dashboard Is The Source Of Truth" section — adding
    a separate `/api/noncrypto` would split health-tab state across two
    endpoints the frontend has to reconcile.
    """
    def _build() -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        payload = aggregate_health(
            jsonl_path=PAPER_TRADES_JSONL,
            recorder_log=RECORDER_LOG,
            now_ms=now_ms,
        )
        # Wave 2 Day 4: observation-journal summary for the Health tab.
        # Missing-file case returns a zero-valued dict (journal lands Day 5).
        payload["noncrypto"] = aggregate_noncrypto_observations(
            journal_path=NONCRYPTO_OBSERVATIONS_PATH, now_ms=now_ms,
        )
        return payload
    return JSONResponse(_cached("health", 1.0, _build))


@app.get("/api/performance")
def api_performance(window: str = "today") -> JSONResponse:
    end_ms = int(time.time() * 1000)
    if window == "today":
        start_ms = _local_midnight_ms()
    elif window == "24h":
        start_ms = end_ms - 86_400_000
    elif window == "7d":
        start_ms = end_ms - 7 * 86_400_000
    elif window == "all":
        start_ms = 0
    else:
        start_ms = _local_midnight_ms()
    # Quantize end_ms to 2 s so cache key is stable within TTL.
    key = f"performance:{window}:{start_ms}:{end_ms // 2000 * 2000}"

    def _build() -> dict[str, Any]:
        return aggregate_performance(
            PAPER_TRADES_JSONL,
            window_start_ms=start_ms,
            window_end_ms=end_ms,
        )
    return JSONResponse(_cached(key, 2.0, _build))


@app.get("/api/live")
def api_live() -> JSONResponse:
    def _build() -> dict[str, Any]:
        return aggregate_live(
            jsonl_path=PAPER_TRADES_JSONL,
            now_ms=int(time.time() * 1000),
        )
    return JSONResponse(_cached("live", 1.0, _build))


@app.get("/api/tripwires")
def api_tripwires() -> JSONResponse:
    end_ms = int(time.time() * 1000)

    def _build() -> list[dict[str, Any]]:
        return aggregate_tripwires(
            jsonl_path=PAPER_TRADES_JSONL,
            predictions=_TRIPWIRE_PREDICTIONS,
            window_start_ms=0,
            window_end_ms=end_ms,
        )
    return JSONResponse(_cached("tripwires", 5.0, _build))


@app.get("/api/fills_progress")
def api_fills_progress() -> JSONResponse:
    """Hero endpoint for the dashboard: comprehensive view of post-T1
    journal accumulation toward the 500-trade research gate. Every derived
    number in the payload has its raw inputs also in the payload so the
    frontend can expose the math.
    """
    def _build() -> dict[str, Any]:
        return aggregate_fills_progress(
            jsonl_path=PAPER_TRADES_JSONL,
            now_ms=int(time.time() * 1000),
        )
    return JSONResponse(_cached("fills_progress", 2.0, _build))


@app.get("/api/v2/regime_stats")
def api_regime_stats(
    asset: str = "all",
    duration: str = "all",  # retained for URL back-compat; unused by the fallback
    since: str = "",
) -> JSONResponse:
    """Per-asset rolling win rate. Prefers the live `AssetRegimeTracker`
    when registered via `set_regime_tracker()`; otherwise falls back to
    journal-derived rolling window.
    """
    if since and since not in ("all", ""):
        try:
            since_ms = int(since)
        except ValueError:
            since_ms = _read_reset_ms()
    else:
        since_ms = _read_reset_ms()

    source = "journal"
    assets: list[dict[str, Any]] = []

    tracker = _regime_tracker_ref
    if tracker is not None and hasattr(tracker, "_outcomes"):
        source = "live"
        for a in sorted(tracker._outcomes):
            dq = tracker._outcomes[a]
            n = len(dq)
            if n == 0:
                continue
            wins = sum(dq)
            assets.append({
                "asset": a,
                "window": n,
                "wins": wins,
                "win_rate": round(wins / n * 100, 1),
            })
    else:
        assets = _compute_regime_stats_from_journals(
            since_ms=since_ms,
            asset=asset or "all",
        )

    return JSONResponse({"source": source, "assets": assets})


# ---------------------------------------------------------------------------
# Project status metadata — drives `/api/project` (phase/gates/timeline).
#
# Hardcoded here for now per the punchlist; migrate to a config file if the
# project grows more phases or the timeline starts changing frequently.
# ---------------------------------------------------------------------------

_PROJECT_STATIC = {
    "current_phase": "observation-journal-accumulation",
    "phase_description": (
        "Observation mode — waiting on journal n \u2265 500 resolves for "
        "Wave 1 to start"
    ),
    # phase_started_ms is filled in at request time from T1_CUTOVER_MS so the
    # value can't drift from the aggregator's canonical cutover.
    "timeline_done": [
        {
            "name": "T1 fix rollout",
            "at_iso": "2026-04-20T00:35:00Z",
            "status": "done",
        },
        {
            "name": "T2 rebuild verified clean",
            "at_iso": "2026-04-21T05:00:00Z",
            "status": "done",
        },
        {
            "name": "T3 red_flags revision",
            "at_iso": "2026-04-20T00:00:00Z",
            "status": "done",
        },
        {
            "name": "Wave 0 complete (6/6 items)",
            "at_iso": "2026-04-20T22:00:00Z",
            "status": "done",
        },
    ],
    "gates": {
        "t1_live_replay": {
            "status": "closed_clean",
            "closed_at_iso": "2026-04-20T00:35:00Z",
            "commit": "0c76e49",
        },
        "t2_fills_parquet": {
            "status": "closed_clean",
            "closed_at_iso": "2026-04-21T05:00:00Z",
            "commit": "bbb5422",
        },
        "t3_red_flags": {
            "status": "closed_revised",
            "closed_at_iso": "2026-04-20T00:00:00Z",
            "commit": "e2740b8",
        },
    },
}

# Wave 1 sequential work budget per Phase 1 punchlist v2.1.
_WAVE1_DURATION_MS = 10 * 86_400_000
# Buffer for exhaustion verdict audits + write-up after Wave 1.
_EXHAUSTION_BUFFER_MS = 7 * 86_400_000


def _ms_to_iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _build_project_payload() -> dict[str, Any]:
    """Compose the `/api/project` response. Reuses `aggregate_health()` so
    `next_milestone.eta_ms` matches the Health endpoint to the millisecond.
    """
    health = aggregate_health(
        jsonl_path=PAPER_TRADES_JSONL,
        recorder_log=RECORDER_LOG,
        now_ms=int(time.time() * 1000),
    )

    post_t1_n = int(health.get("post_t1_resolve_count") or 0)
    rate_per_hour = float(health.get("post_t1_rate_per_hour") or 0.0)
    rate_per_day = rate_per_hour * 24.0
    progress_pct = float(health.get("post_t1_progress_pct") or 0.0)
    eta_ms = health.get("post_t1_eta_ms")  # mirrors aggregate_health exactly
    eta_iso = _ms_to_iso(eta_ms) if eta_ms is not None else None

    # Blocker string: per-spec formatting using the same numbers the Health
    # tab shows. No parallel computation path.
    if rate_per_hour <= 0:
        blocker = "journal rate not yet established"
    else:
        blocker = (
            f"journal at {post_t1_n}/{FRESH_N_TARGET} resolves; "
            f"rate ~{rate_per_day:.1f}/day"
        )

    # Downstream milestone ETAs chain off the n≥500 ETA; if that's null
    # (no rate yet), everything downstream stays null too.
    if eta_ms is not None:
        wave1_eta_ms: int | None = eta_ms + _WAVE1_DURATION_MS
        exhaustion_eta_ms: int | None = wave1_eta_ms + _EXHAUSTION_BUFFER_MS
    else:
        wave1_eta_ms = None
        exhaustion_eta_ms = None

    next_milestone = {
        "name": f"Journal n \u2265 {FRESH_N_TARGET}",
        "eta_iso": eta_iso,
        "eta_ms": eta_ms,
        "progress_pct": progress_pct,
    }

    timeline: list[dict[str, Any]] = list(_PROJECT_STATIC["timeline_done"])
    timeline.append({
        "name": f"Journal n \u2265 {FRESH_N_TARGET}",
        "eta_iso": eta_iso,
        "eta_ms": eta_ms,
        "status": "in_progress",
    })
    timeline.append({
        "name": "Wave 1 execution complete",
        "eta_iso": _ms_to_iso(wave1_eta_ms),
        "eta_ms": wave1_eta_ms,
        "status": "pending",
    })
    timeline.append({
        "name": "Exhaustion verdict on Strategy A",
        "eta_iso": _ms_to_iso(exhaustion_eta_ms),
        "eta_ms": exhaustion_eta_ms,
        "status": "pending",
    })

    return {
        "current_phase": _PROJECT_STATIC["current_phase"],
        "phase_description": _PROJECT_STATIC["phase_description"],
        "phase_started_iso": _ms_to_iso(T1_CUTOVER_MS),
        "phase_started_ms": T1_CUTOVER_MS,
        "next_milestone": next_milestone,
        "blocker": blocker,
        "timeline": timeline,
        "gates": _PROJECT_STATIC["gates"],
    }


@app.get("/api/project")
def api_project() -> JSONResponse:
    """Project metadata: current phase, gates, timeline, next-milestone ETA.

    Reuses `aggregate_health()` internally so `next_milestone.eta_ms` is
    identical to Health's `post_t1_eta_ms` (single source of truth).
    """
    return JSONResponse(_cached("project", 10.0, _build_project_payload))


# ===========================================================================
# AXIS-2 V0.2 — Additive endpoints, helpers, and data-paths (Task F).
# Rules of engagement (Task F spec):
#   - Purely additive. None of the code above is modified.
#   - v0.2 reads ONLY axis-2 dedicated paths (prefixed `_axis2_*` /
#     `_binance_*` / `_clob_*`). The v0.1 unprefixed paths above are
#     untouched; no v0.2 code reads them.
#   - v0.2 does NOT read the main-bot paper-trades or live-trades journal.
#   - v0.2 delegates math to `polybot.research.shadow_alpha_eval_v0_2`, never
#     to the v0.1 evaluator module.
#   - v0.2 endpoint surfaces `status="ERROR"` on InvariantError (closes
#     audit MEDIUM-6). The v0.1 endpoint's silent NO_DATA fallback is
#     preserved unchanged.
# ===========================================================================

from polybot.research import shadow_alpha_eval_v0_2  # noqa: E402

# ---- axis-2 data paths (all `_axis2_*` / `_binance_*` / `_clob_*`) --------
AXIS2_PREDICTIONS_JSONL = DATA_DIR / "wave2_shadow_alpha_axis2_predictions.jsonl"
AXIS2_RESOLUTIONS_JSONL = DATA_DIR / "wave2_shadow_alpha_axis2_resolutions.jsonl"
AXIS2_SOURCE_JSONL = DATA_DIR / "wave2_shadow_alpha_axis2_source.jsonl"
AXIS2_RUNNER_STATUS_JSON = DATA_DIR / "wave2_shadow_alpha_axis2_status.json"
AXIS2_MERGER_STATUS_JSON = DATA_DIR / "wave2_shadow_alpha_axis2_merger_status.json"
AXIS2_RESOLVER_STATUS_JSON = (
    DATA_DIR / "wave2_shadow_alpha_axis2_resolver_status.json"
)
AXIS2_BINANCE_STATUS_JSON = DATA_DIR / "wave2_shadow_alpha_binance_status.json"
AXIS2_CLOB_STATUS_JSON = DATA_DIR / "wave2_shadow_alpha_clob_status.json"
AXIS2_BINANCE_TICKS_JSONL = DATA_DIR / "wave2_shadow_alpha_binance_ticks.jsonl"
AXIS2_CLOB_TICKS_JSONL = DATA_DIR / "wave2_shadow_alpha_clob_ticks.jsonl"
AXIS2_EVIDENCE_SNAPSHOT_DIR = (
    DATA_DIR / "wave2_shadow_alpha_v0.2_orphan_race_20260427T174552Z"
)
AXIS2_QUARANTINE_MANIFEST_JSON = (
    DATA_DIR / "wave2_shadow_alpha_axis2_quarantine_manifest.json"
)

# Archive-path guard for v0.2 axis-2 source/predictions/resolutions. Mirrors
# the module-init guard at lines 84-97; any axis-2 path resolving under
# `replay_archives/` must fail dashboard init.
for _axis2_guard_path in (
    AXIS2_PREDICTIONS_JSONL,
    AXIS2_RESOLUTIONS_JSONL,
    AXIS2_SOURCE_JSONL,
):
    if "replay_archives" in _axis2_guard_path.parts or "replay_archives" in str(
        _axis2_guard_path
    ):
        raise RuntimeError(
            f"blocked_archive_path_axis2: {_axis2_guard_path} resolves "
            f"under 'replay_archives/'. Axis-2 dashboard refuses archive "
            f"paths per C10 v2 §8.4 (M1) and pre-reg §17."
        )
del _axis2_guard_path

# Banner vocabulary per pre-reg §4 + D §3.3.
AXIS2_DIAGNOSTIC_BANNER_TEXT: str = (
    "DIAGNOSTIC ONLY — NOT A DEPLOYMENT SIGNAL"
)

# Poll-lag band thresholds (D §3.4 / pre-reg §6.1/6.2).
AXIS2_BINANCE_LAG_GREEN_MAX_MS: int = 1000
AXIS2_BINANCE_LAG_YELLOW_MAX_MS: int = 2000
AXIS2_CLOB_LAG_GREEN_MAX_MS: int = 3000
AXIS2_CLOB_LAG_YELLOW_MAX_MS: int = 5000

# 24h refusal-counter rollup lookback.
AXIS2_REFUSAL_LOOKBACK_S: int = 24 * 3600

# Known refusal-counter key families (axis-2 Binance + CLOB + merger +
# runner + resolver). Missing keys in a status file are reported as 0.
AXIS2_BINANCE_REFUSAL_KEYS: tuple[str, ...] = (
    "refused_poll_lag_over_2s",
    "refused_stale_feed",
    "refused_sanity",
    "refused_crossed_book_persistent",
    "refused_clock_regressed",
    "refused_ntp_drift",
    "refused_excessive_missed_windows",
    "warn_poll_lag_over_500ms",
    "warn_crossed_book_transient",
    "downgraded_to_trade_mid",
)
AXIS2_CLOB_REFUSAL_KEYS: tuple[str, ...] = (
    "refused_poll_lag_over_5s",
    "refused_one_side_missing",
    "refused_late_discovery",
    "refused_crossed_book",
    "market_404_at_poll",
    "ws_asset_id_drift_hard_fails",
    "gamma_silent_warn_count",
    "ask_sum_outside_sleeve_warn",
)


def _run_unified_shadow_alpha_axis2_eval(
    predictions_path: Path | None = None,
    resolutions_path: Path | None = None,
    source_path: Path | None = None,
) -> dict[str, Any]:
    """Delegate to the v0.2 evaluator and return the EvalResult with
    MEDIUM-6 strict-error-visible behavior.

    Unlike the v0.1 sibling `_run_unified_shadow_alpha_eval`, this helper
    does NOT wrap `InvariantError` into a silent `NO_DATA`. On
    `InvariantError` it returns an explicit `status="ERROR"` payload with
    `error_code` + `error_message` fields for the red banner. Closes audit
    MEDIUM-6 (per pre-reg §4, D §3.5, MASTER §8).

    Defaults: axis-2 predictions/resolutions/source paths. The module
    refuses to accept a v0.1 unprefixed resolutions path — the
    shadow_alpha_eval_v0_2 module's `_assert_not_archive` fires on any
    path under `replay_archives/`. The axis-2 dedicated path literal is
    the ONLY resolutions literal that appears in this new code.
    """
    preds = predictions_path or AXIS2_PREDICTIONS_JSONL
    res = resolutions_path or AXIS2_RESOLUTIONS_JSONL
    src = source_path or AXIS2_SOURCE_JSONL
    try:
        result = shadow_alpha_eval_v0_2.run_evaluation(
            predictions_path=str(preds),
            resolutions_path=str(res),
            source_path=str(src),
            holdout_only=False,
            require_invariants=False,
        )
    except shadow_alpha_eval_v0_2.InvariantError as exc:
        # MEDIUM-6: ERROR state surfaces with error_code + message so the UI
        # can render the red banner. Do NOT degrade silently to NO_DATA.
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        return {
            "status": "ERROR",
            "error_code": type(exc).__name__,
            "error_message": str(exc),
            "last_invariant_error_utc": now_iso,
            "notes": [
                f"axis-2 evaluator refused the call: {exc}",
                "Dashboard red banner is the operator signal; "
                "see D §3.5 / MEDIUM-6.",
            ],
            "aggregate": shadow_alpha_eval_v0_2._zero_cohort_metrics(),
            "cohorts": {
                c: shadow_alpha_eval_v0_2._zero_cohort_metrics()
                for c in shadow_alpha_eval_v0_2.COHORTS
            },
            "contamination_summary": {
                "n_total_predictions": 0,
                "n_resolved": 0,
                "n_unresolved": 0,
                "n_true_forward": 0,
                "n_historical_reconstructed": 0,
                "n_ambiguous_post_close": 0,
                "n_ambiguous_unresolved": 0,
                "n_ambiguous_unknown_window": 0,
                "n_ambiguous_canceled": 0,
                "n_ambiguous_tie": 0,
                "share_true_forward": 0.0,
                "share_reconstructed": 0.0,
                "contamination_ok": True,
            },
            "data_integrity": {
                "predictions_path": str(preds),
                "resolutions_path": str(res),
                "source_path": str(src),
                "timestamp_of_compute": now_iso,
                "evaluator_version": shadow_alpha_eval_v0_2.EVALUATOR_VERSION,
            },
            "invariants_ok": False,
            "invariants": {"failures": [f"InvariantError: {exc}"]},
            "constants": {
                "N_PRELIMINARY_FLOOR": (
                    shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
                ),
                "N_DECISION_FLOOR": shadow_alpha_eval_v0_2.N_DECISION_FLOOR,
                "N_SIGNAL_GRADE": shadow_alpha_eval_v0_2.N_SIGNAL_GRADE,
                "ROLLING_WINDOW": shadow_alpha_eval_v0_2.ROLLING_WINDOW,
                "CONSISTENCY_THRESHOLD": (
                    shadow_alpha_eval_v0_2.CONSISTENCY_THRESHOLD
                ),
                "MAX_DRAWDOWN_CAP": shadow_alpha_eval_v0_2.MAX_DRAWDOWN_CAP,
                "SEQUENTIAL_RHO": shadow_alpha_eval_v0_2.SEQUENTIAL_RHO,
                "SEQUENTIAL_ALPHA_PAPER": (
                    shadow_alpha_eval_v0_2.SEQUENTIAL_ALPHA_PAPER
                ),
            },
        }
    return result


def _axis2_predictions_empty_or_missing(
    preds_path: Path | None = None,
) -> bool:
    """True iff the axis-2 predictions file is absent, empty, or whitespace.
    Mirrors the v0.1 `_shadow_predictions_empty_or_missing` behavior so the
    NO_DATA short-circuit in `/api/shadow_alpha_axis2` is symmetric.
    """
    p = preds_path or AXIS2_PREDICTIONS_JSONL
    if not p.exists():
        return True
    try:
        with p.open() as f:
            for line in f:
                if line.strip():
                    return False
    except OSError:
        return True
    return True


def _axis2_lag_band(
    p50_ms: float | None,
    *,
    green_max: int,
    yellow_max: int,
) -> str:
    """Return a color band for a poll-lag p50 value.

    Color bands (D §3.4):
      - green  ≤ green_max
      - yellow ≤ yellow_max
      - red    > yellow_max
      - unknown if p50 is None
    """
    if p50_ms is None:
        return "unknown"
    if p50_ms <= green_max:
        return "green"
    if p50_ms <= yellow_max:
        return "yellow"
    return "red"


def _axis2_percentiles_from_ticks(
    ticks_path: Path,
    lag_field: str,
    *,
    max_rows: int = 20_000,
) -> dict[str, float | int | None]:
    """Stream-compute p50/p95/p99 from a ticks file's lag field.

    Bounded to `max_rows` most-recent rows so large tick files never load
    fully into memory. Empty / missing file → all-None payload.
    """
    if not ticks_path.exists():
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "n": 0}
    tail: deque[float] = deque(maxlen=max_rows)
    try:
        with ticks_path.open() as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                v = rec.get(lag_field)
                if isinstance(v, (int, float)):
                    tail.append(float(v))
    except OSError:
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "n": 0}
    if not tail:
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "n": 0}
    data = sorted(tail)
    n = len(data)

    def _pct(q: float) -> float:
        if n == 1:
            return data[0]
        idx = q * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return data[lo] * (1 - frac) + data[hi] * frac

    return {
        "p50_ms": round(_pct(0.50), 2),
        "p95_ms": round(_pct(0.95), 2),
        "p99_ms": round(_pct(0.99), 2),
        "n": n,
    }



def _axis2_trade_side_won(predicted_side: str, outcome: int) -> bool:
    side = str(predicted_side or "").upper()
    return (side == "UP" and outcome == 1) or (side == "DOWN" and outcome == 0)


def _build_shadow_alpha_axis2_trades_payload() -> dict[str, Any]:
    """Return every axis-2 paper trade joined with its canonical resolution.

    This is display-only. PnL math delegates to the same v0.2 evaluator helper
    used by the summary endpoint, so the table cannot drift from the headline
    net PnL.
    """
    now_ms = int(time.time() * 1000)
    predictions = shadow_alpha_eval_v0_2.load_predictions(
        str(AXIS2_PREDICTIONS_JSONL)
    )
    resolutions = shadow_alpha_eval_v0_2.load_resolutions(
        str(AXIS2_RESOLUTIONS_JSONL)
    )
    sources = shadow_alpha_eval_v0_2.load_source_rows(str(AXIS2_SOURCE_JSONL))
    rows: list[dict[str, Any]] = []
    total_net = 0.0
    resolved_count = 0
    win_count = 0

    for pred in predictions:
        mid = str(pred.get("market_id") or "")
        if not mid:
            continue
        res = resolutions.get(mid)
        src = sources.get(mid)
        try:
            cohort = shadow_alpha_eval_v0_2.classify_cohort(pred, src, res)
        except (KeyError, ValueError):
            cohort = "ambiguous_unknown_window"

        row: dict[str, Any] = {
            "market_id": mid,
            "window_start_utc": pred.get("market_window_start_utc"),
            "prediction_time_utc": pred.get("prediction_time_utc"),
            "predicted_side": pred.get("predicted_side"),
            "entry_price": pred.get("entry_price"),
            "notional_usd": pred.get("notional_usd", 10.0),
            "cohort": cohort,
            "status": "OPEN",
            "resolution_source": None,
            "resolved_outcome": None,
            "outcome_side": None,
            "gross_pnl": None,
            "net_pnl": None,
            "won": None,
            "resolution_time_utc": None,
            "resolution_sources_seen": [],
            "binance_lag_ms": pred.get("binance_poll_lag_ms_at_t_plus_30s"),
            "clob_lag_ms": pred.get("clob_poll_lag_ms_at_t_plus_30s"),
        }

        if res is not None and "resolved_outcome" in res:
            try:
                outcome = int(res["resolved_outcome"])
                rec = dict(pred)
                for k, v in res.items():
                    if k not in {"market_id", "__sources__"}:
                        rec[k] = v
                gross, net = shadow_alpha_eval_v0_2.compute_trade_pnl(rec)
                won = _axis2_trade_side_won(str(pred.get("predicted_side")), outcome)
                row.update({
                    "status": "RESOLVED",
                    "resolution_source": res.get("resolution_source"),
                    "resolved_outcome": outcome,
                    "outcome_side": "UP" if outcome == 1 else "DOWN",
                    "gross_pnl": round(gross, 4),
                    "net_pnl": round(net, 4),
                    "won": won,
                    "resolution_time_utc": res.get("resolution_ts_utc"),
                    "resolution_sources_seen": [
                        r.get("resolution_source")
                        for r in (res.get("__sources__") or [])
                        if isinstance(r, dict)
                    ],
                })
                resolved_count += 1
                total_net += net
                if won:
                    win_count += 1
            except (TypeError, ValueError, KeyError):
                row["status"] = "BAD_ROW"
        rows.append(row)

    def _sort_key(r: dict[str, Any]) -> tuple[str, str]:
        return (
            str(r.get("window_start_utc") or ""),
            str(r.get("market_id") or ""),
        )

    rows.sort(key=_sort_key)
    return {
        "as_of_ms": now_ms,
        "as_of_iso": _iso_utc(now_ms),
        "axis": "axis-2",
        "rows": rows,
        "summary": {
            "n_total": len(rows),
            "n_resolved": resolved_count,
            "n_open": len(rows) - resolved_count,
            "wins": win_count,
            "losses": resolved_count - win_count,
            "win_rate": round(win_count / resolved_count, 4) if resolved_count else 0.0,
            "net_pnl": round(total_net, 4),
        },
    }


def _build_shadow_alpha_axis2_payload() -> dict[str, Any]:
    """Axis-2 endpoint payload: pure v0.2 numbers. No v0.1 blending.

    NO_DATA short-circuits when the axis-2 predictions file is absent or
    empty. ERROR surfaces when `run_evaluation` raises `InvariantError`.
    Otherwise the verbatim `EvalResult` is returned under `alpha`, alongside
    a diagnostic-banner flag when `n_eff < N_PRELIMINARY_FLOOR`.
    """
    now_ms = int(time.time() * 1000)
    preds_meta = _safe_file_meta(AXIS2_PREDICTIONS_JSONL, now_ms=now_ms)
    src_meta = _safe_file_meta(AXIS2_SOURCE_JSONL, now_ms=now_ms)
    res_meta = _safe_file_meta(AXIS2_RESOLUTIONS_JSONL, now_ms=now_ms)
    runner_status = _safe_read_json(AXIS2_RUNNER_STATUS_JSON) or {}
    merger_status = _safe_read_json(AXIS2_MERGER_STATUS_JSON) or {}

    # NO_DATA short-circuit — predictions empty / missing.
    if _axis2_predictions_empty_or_missing():
        alpha: dict[str, Any] = {
            "status": "NO_DATA",
            "notes": [
                "axis-2 predictions file empty or missing; forward run "
                "has not started or has produced no rows yet.",
            ],
            "aggregate": shadow_alpha_eval_v0_2._zero_cohort_metrics(),
            "cohorts": {},
            "contamination_summary": {
                "n_total_predictions": 0, "n_resolved": 0, "n_unresolved": 0,
                "n_true_forward": 0, "n_historical_reconstructed": 0,
                "n_ambiguous_post_close": 0, "n_ambiguous_unresolved": 0,
                "n_ambiguous_unknown_window": 0,
                "n_ambiguous_canceled": 0, "n_ambiguous_tie": 0,
                "share_true_forward": 0.0, "share_reconstructed": 0.0,
                "contamination_ok": True,
            },
            "invariants_ok": True,
            "invariants": {"failures": []},
            "data_integrity": {
                "predictions_path": str(AXIS2_PREDICTIONS_JSONL),
                "resolutions_path": str(AXIS2_RESOLUTIONS_JSONL),
                "source_path": str(AXIS2_SOURCE_JSONL),
            },
            "constants": {
                "N_PRELIMINARY_FLOOR": (
                    shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
                ),
                "N_DECISION_FLOOR": shadow_alpha_eval_v0_2.N_DECISION_FLOOR,
                "N_SIGNAL_GRADE": shadow_alpha_eval_v0_2.N_SIGNAL_GRADE,
                "ROLLING_WINDOW": shadow_alpha_eval_v0_2.ROLLING_WINDOW,
                "CONSISTENCY_THRESHOLD": (
                    shadow_alpha_eval_v0_2.CONSISTENCY_THRESHOLD
                ),
                "MAX_DRAWDOWN_CAP": shadow_alpha_eval_v0_2.MAX_DRAWDOWN_CAP,
            },
        }
    else:
        alpha = _run_unified_shadow_alpha_axis2_eval()

    # Diagnostic banner: n_eff below PRELIMINARY_FLOOR AND not NO_DATA/ERROR.
    tf_metrics = (alpha.get("cohorts") or {}).get("true_forward") or {}
    n_eff_tf = float(tf_metrics.get("n_eff") or 0.0)
    n_raw_tf = int(tf_metrics.get("n_resolved") or 0)
    below_prelim = (
        alpha.get("status") not in {"NO_DATA", "ERROR"}
        and n_raw_tf > 0
        and n_eff_tf < shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
    )
    banner = {
        "diagnostic_only": bool(below_prelim),
        "diagnostic_text": (
            AXIS2_DIAGNOSTIC_BANNER_TEXT if below_prelim else None
        ),
        "error_banner": alpha.get("status") == "ERROR",
        "error_message": alpha.get("error_message"),
        "error_code": alpha.get("error_code"),
        "last_invariant_error_utc": alpha.get("last_invariant_error_utc"),
    }

    return {
        "as_of_ms": now_ms,
        "as_of_iso": _iso_utc(now_ms),
        "axis": "axis-2",
        "tab": "shadow_v0_2",
        "alpha": alpha,
        "banner": banner,
        "files": {
            "predictions_jsonl": preds_meta,
            "source_jsonl": src_meta,
            "resolutions_jsonl": res_meta,
            "runner_status_json": _safe_file_meta(
                AXIS2_RUNNER_STATUS_JSON, now_ms=now_ms
            ),
            "merger_status_json": _safe_file_meta(
                AXIS2_MERGER_STATUS_JSON, now_ms=now_ms
            ),
            "binance_status_json": _safe_file_meta(
                AXIS2_BINANCE_STATUS_JSON, now_ms=now_ms
            ),
            "clob_status_json": _safe_file_meta(
                AXIS2_CLOB_STATUS_JSON, now_ms=now_ms
            ),
        },
        "runner_status": runner_status,
        "merger_status": merger_status,
        "paths": {
            "predictions": str(AXIS2_PREDICTIONS_JSONL),
            "resolutions": str(AXIS2_RESOLUTIONS_JSONL),
            "source": str(AXIS2_SOURCE_JSONL),
        },
    }


def _build_shadow_alpha_axis2_poll_lag_payload() -> dict[str, Any]:
    """Poll-lag widget payload: p50/p95/p99 for Binance and CLOB pollers.

    Source of truth: the status files written by the pollers (Binance +
    CLOB) — canonical refusal counters + heartbeat. Percentiles are
    stream-computed from the tick files since the pollers do not currently
    persist running lag percentiles themselves. `n` is the sample size
    used for the percentile computation (up to a bounded rolling window).
    Band color is derived from p50 per D §3.4.
    """
    now_ms = int(time.time() * 1000)
    binance_status = _safe_read_json(AXIS2_BINANCE_STATUS_JSON) or {}
    clob_status = _safe_read_json(AXIS2_CLOB_STATUS_JSON) or {}
    binance_pct = _axis2_percentiles_from_ticks(
        AXIS2_BINANCE_TICKS_JSONL, "poll_lag_ms"
    )
    clob_pct = _axis2_percentiles_from_ticks(
        AXIS2_CLOB_TICKS_JSONL, "clob_poll_lag_ms"
    )
    binance_band = _axis2_lag_band(
        binance_pct.get("p50_ms"),
        green_max=AXIS2_BINANCE_LAG_GREEN_MAX_MS,
        yellow_max=AXIS2_BINANCE_LAG_YELLOW_MAX_MS,
    )
    clob_band = _axis2_lag_band(
        clob_pct.get("p50_ms"),
        green_max=AXIS2_CLOB_LAG_GREEN_MAX_MS,
        yellow_max=AXIS2_CLOB_LAG_YELLOW_MAX_MS,
    )
    binance_hb = binance_status.get("last_heartbeat_utc") or (
        binance_status.get("heartbeat_utc")
    )
    clob_hb = clob_status.get("heartbeat_utc")
    binance_hb_ms = _iso_to_ms(binance_hb)
    clob_hb_ms = _iso_to_ms(clob_hb)
    return {
        "as_of_ms": now_ms,
        "as_of_iso": _iso_utc(now_ms),
        "binance": {
            "p50_ms": binance_pct.get("p50_ms"),
            "p95_ms": binance_pct.get("p95_ms"),
            "p99_ms": binance_pct.get("p99_ms"),
            "n": binance_pct.get("n", 0),
            "band": binance_band,
            "green_max_ms": AXIS2_BINANCE_LAG_GREEN_MAX_MS,
            "yellow_max_ms": AXIS2_BINANCE_LAG_YELLOW_MAX_MS,
            "heartbeat_utc": binance_hb,
            "heartbeat_age_s": (
                round(max(0, now_ms - binance_hb_ms) / 1000.0, 3)
                if binance_hb_ms is not None else None
            ),
        },
        "clob": {
            "p50_ms": clob_pct.get("p50_ms"),
            "p95_ms": clob_pct.get("p95_ms"),
            "p99_ms": clob_pct.get("p99_ms"),
            "n": clob_pct.get("n", 0),
            "band": clob_band,
            "green_max_ms": AXIS2_CLOB_LAG_GREEN_MAX_MS,
            "yellow_max_ms": AXIS2_CLOB_LAG_YELLOW_MAX_MS,
            "heartbeat_utc": clob_hb,
            "heartbeat_age_s": (
                round(max(0, now_ms - clob_hb_ms) / 1000.0, 3)
                if clob_hb_ms is not None else None
            ),
        },
    }


def _build_shadow_alpha_axis2_refusals_payload() -> dict[str, Any]:
    """Refusal-counter rollup across the 5 axis-2 components.

    Reads counters off each component's status.json atomically. No
    historical trend — just the current counter snapshot. The UI plots
    deltas by storing its own prior-snapshot state client-side; we
    deliberately avoid a server-side ring buffer to keep the endpoint
    stateless (and to avoid collision with v0.1 caching).
    """
    now_ms = int(time.time() * 1000)
    binance_status = _safe_read_json(AXIS2_BINANCE_STATUS_JSON) or {}
    clob_status = _safe_read_json(AXIS2_CLOB_STATUS_JSON) or {}
    merger_status = _safe_read_json(AXIS2_MERGER_STATUS_JSON) or {}
    runner_status = _safe_read_json(AXIS2_RUNNER_STATUS_JSON) or {}
    resolver_status = _safe_read_json(AXIS2_RESOLVER_STATUS_JSON) or {}

    # Binance poller status: counters live under `refused_counters` dict.
    binance_counters_raw = binance_status.get("refused_counters") or {}
    binance_counters: dict[str, int] = {
        k: int(binance_counters_raw.get(k) or 0)
        for k in AXIS2_BINANCE_REFUSAL_KEYS
    }
    # Include any additional counters the poller writes that we don't
    # pre-enumerate — for forward compatibility.
    for k, v in binance_counters_raw.items():
        if k not in binance_counters and isinstance(v, (int, float)):
            binance_counters[k] = int(v)

    # CLOB poller status: counters are top-level ints on the status doc.
    clob_counters: dict[str, int] = {
        k: int(clob_status.get(k) or 0)
        for k in AXIS2_CLOB_REFUSAL_KEYS
    }

    # Merger / runner / resolver may use a `refused_counters` dict or
    # top-level `refused_*` keys. Pick whichever is present.
    def _extract_refused(status_doc: dict[str, Any]) -> dict[str, int]:
        out: dict[str, int] = {}
        bucket = status_doc.get("refused_counters") or {}
        if isinstance(bucket, dict):
            for k, v in bucket.items():
                if isinstance(v, (int, float)):
                    out[k] = int(v)
        for k, v in status_doc.items():
            if (
                isinstance(k, str)
                and (k.startswith("refused_") or k.startswith("warn_"))
                and isinstance(v, (int, float))
            ):
                out[k] = int(v)
        return out

    merger_counters = _extract_refused(merger_status)
    runner_counters = _extract_refused(runner_status)
    resolver_counters = _extract_refused(resolver_status)

    return {
        "as_of_ms": now_ms,
        "as_of_iso": _iso_utc(now_ms),
        "lookback_s": AXIS2_REFUSAL_LOOKBACK_S,
        "counters": {
            "binance": binance_counters,
            "clob": clob_counters,
            "merger": merger_counters,
            "runner": runner_counters,
            "resolver": resolver_counters,
        },
        "heartbeats": {
            "binance_utc": (
                binance_status.get("last_heartbeat_utc")
                or binance_status.get("heartbeat_utc")
            ),
            "clob_utc": clob_status.get("heartbeat_utc"),
            "merger_utc": merger_status.get("heartbeat_utc"),
            "runner_utc": runner_status.get("heartbeat_utc"),
            "resolver_utc": resolver_status.get("heartbeat_utc"),
        },
    }


@app.get("/api/shadow_alpha_axis2")
def api_shadow_alpha_axis2() -> JSONResponse:
    """Wave 2 Shadow Alpha v0.2 (axis-2) canonical EvalResult endpoint.

    Returns `_build_shadow_alpha_axis2_payload()`. On `InvariantError` the
    payload surfaces `status="ERROR"` with `error_code` + `error_message`
    for the red banner (MEDIUM-6 close). On empty/missing predictions the
    payload returns `status="NO_DATA"` per pre-reg §4 vocabulary.

    This endpoint is fully decoupled from `/api/shadow_alpha_v2` (v0.1).
    Neither endpoint reads the other's data paths. Neither widget blends
    cross-axis numbers (asserted by test_dashboard_has_no_cross_axis_blend).
    """
    return JSONResponse(
        _cached(
            "shadow_alpha_axis2", 1.0, _build_shadow_alpha_axis2_payload
        )
    )


@app.get("/api/shadow_alpha_axis2_trades")
def api_shadow_alpha_axis2_trades() -> JSONResponse:
    """All v0.2 axis-2 paper trades joined to canonical resolutions."""
    return JSONResponse(
        _cached("shadow_alpha_axis2_trades", 1.0, _build_shadow_alpha_axis2_trades_payload)
    )


@app.get("/api/shadow_alpha_axis2_poll_lag")
def api_shadow_alpha_axis2_poll_lag() -> JSONResponse:
    """Poll-lag widget payload for the v0.2 Shadow tab. Reports
    p50/p95/p99 for Binance (target ≤ 2000 ms) and CLOB (target ≤ 5000
    ms) pollers with green/yellow/red bands derived from p50.
    """
    return JSONResponse(
        _cached(
            "shadow_alpha_axis2_poll_lag", 2.0,
            _build_shadow_alpha_axis2_poll_lag_payload,
        )
    )


@app.get("/api/shadow_alpha_axis2_refusals")
def api_shadow_alpha_axis2_refusals() -> JSONResponse:
    """Refusal-counter rollup across the 5 axis-2 components (Binance,
    CLOB, merger, runner, resolver). Counters come off each component's
    status.json. The 24h lookback window is advisory; this endpoint is
    stateless and returns the current snapshot.
    """
    return JSONResponse(
        _cached(
            "shadow_alpha_axis2_refusals", 2.0,
            _build_shadow_alpha_axis2_refusals_payload,
        )
    )


# ===========================================================================
# End of AXIS-2 V0.2 additive section.
# ===========================================================================


# ===========================================================================
# AXIS-2 V0.2b additive section (conviction-filter parallel paper variant).
# Reads disjoint output paths; never blends with /api/shadow_alpha_axis2.
# ===========================================================================

AXIS2B_PREDICTIONS_JSONL = DATA_DIR / "wave2_shadow_alpha_axis2b_predictions.jsonl"
AXIS2B_RESOLUTIONS_JSONL = DATA_DIR / "wave2_shadow_alpha_axis2b_resolutions.jsonl"
AXIS2B_RUNNER_STATUS_JSON = DATA_DIR / "wave2_shadow_alpha_axis2b_status.json"
AXIS2B_RESOLVER_STATUS_JSON = (
    DATA_DIR / "wave2_shadow_alpha_axis2b_resolver_status.json"
)

# Archive guard for the v0.2b output paths (M1 invariant parity).
for _axis2b_guard_path in (
    AXIS2B_PREDICTIONS_JSONL,
    AXIS2B_RESOLUTIONS_JSONL,
):
    if "replay_archives" in _axis2b_guard_path.parts or "replay_archives" in str(
        _axis2b_guard_path
    ):
        raise RuntimeError(
            f"blocked_archive_path_axis2b: {_axis2b_guard_path} resolves "
            f"under 'replay_archives/'."
        )
del _axis2b_guard_path

AXIS2B_DIAGNOSTIC_BANNER_TEXT: str = (
    "AXIS-2B (conviction filter, paper-only) — DIAGNOSTIC ONLY"
)


def _run_unified_shadow_alpha_axis2b_eval() -> dict[str, Any]:
    """Delegate to the v0.2 evaluator with axis-2b paths.

    Mirrors `_run_unified_shadow_alpha_axis2_eval` but points at v0.2b
    predictions / resolutions and the SHARED v0.2 axis-2 source jsonl
    (the source stream is read-only; v0.2b reuses it). Strict-error
    surfacing identical to the axis-2 baseline endpoint.
    """
    preds = AXIS2B_PREDICTIONS_JSONL
    res = AXIS2B_RESOLUTIONS_JSONL
    src = AXIS2_SOURCE_JSONL  # shared upstream
    try:
        result = shadow_alpha_eval_v0_2.run_evaluation(
            predictions_path=str(preds),
            resolutions_path=str(res),
            source_path=str(src),
            holdout_only=False,
            require_invariants=False,
        )
    except shadow_alpha_eval_v0_2.InvariantError as exc:
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        return {
            "status": "ERROR",
            "error_code": type(exc).__name__,
            "error_message": str(exc),
            "last_invariant_error_utc": now_iso,
            "notes": [f"axis-2b evaluator refused the call: {exc}"],
            "aggregate": shadow_alpha_eval_v0_2._zero_cohort_metrics(),
            "cohorts": {
                c: shadow_alpha_eval_v0_2._zero_cohort_metrics()
                for c in shadow_alpha_eval_v0_2.COHORTS
            },
            "contamination_summary": {
                "n_total_predictions": 0,
                "n_resolved": 0,
                "n_unresolved": 0,
                "n_true_forward": 0,
                "n_historical_reconstructed": 0,
                "n_ambiguous_post_close": 0,
                "n_ambiguous_unresolved": 0,
                "n_ambiguous_unknown_window": 0,
                "n_ambiguous_canceled": 0,
                "n_ambiguous_tie": 0,
                "share_true_forward": 0.0,
                "share_reconstructed": 0.0,
                "contamination_ok": True,
            },
            "data_integrity": {
                "predictions_path": str(preds),
                "resolutions_path": str(res),
                "source_path": str(src),
                "timestamp_of_compute": now_iso,
                "evaluator_version": shadow_alpha_eval_v0_2.EVALUATOR_VERSION,
            },
            "invariants_ok": False,
            "invariants": {"failures": [f"InvariantError: {exc}"]},
            "constants": {
                "N_PRELIMINARY_FLOOR": (
                    shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
                ),
                "N_DECISION_FLOOR": shadow_alpha_eval_v0_2.N_DECISION_FLOOR,
                "N_SIGNAL_GRADE": shadow_alpha_eval_v0_2.N_SIGNAL_GRADE,
            },
        }
    return result


def _axis2b_predictions_empty_or_missing() -> bool:
    p = AXIS2B_PREDICTIONS_JSONL
    if not p.exists():
        return True
    try:
        with p.open() as f:
            for line in f:
                if line.strip():
                    return False
    except OSError:
        return True
    return True


def _build_shadow_alpha_axis2b_payload() -> dict[str, Any]:
    """Axis-2b endpoint payload (conviction-filter cohort).

    Mirrors `_build_shadow_alpha_axis2_payload` shape so dashboard widgets
    can reuse the same renderer. Reads only axis-2b output files (with
    the exception of the shared upstream source jsonl, read-only).
    """
    now_ms = int(time.time() * 1000)
    preds_meta = _safe_file_meta(AXIS2B_PREDICTIONS_JSONL, now_ms=now_ms)
    src_meta = _safe_file_meta(AXIS2_SOURCE_JSONL, now_ms=now_ms)
    res_meta = _safe_file_meta(AXIS2B_RESOLUTIONS_JSONL, now_ms=now_ms)
    runner_status = _safe_read_json(AXIS2B_RUNNER_STATUS_JSON) or {}
    resolver_status = _safe_read_json(AXIS2B_RESOLVER_STATUS_JSON) or {}

    if _axis2b_predictions_empty_or_missing():
        alpha: dict[str, Any] = {
            "status": "NO_DATA",
            "notes": [
                "axis-2b predictions file empty or missing; conviction-"
                "filter forward run has not produced any rows yet.",
            ],
            "aggregate": shadow_alpha_eval_v0_2._zero_cohort_metrics(),
            "cohorts": {},
            "contamination_summary": {
                "n_total_predictions": 0,
                "n_resolved": 0,
                "n_unresolved": 0,
                "n_true_forward": 0,
                "n_historical_reconstructed": 0,
                "n_ambiguous_post_close": 0,
                "n_ambiguous_unresolved": 0,
                "n_ambiguous_unknown_window": 0,
                "n_ambiguous_canceled": 0,
                "n_ambiguous_tie": 0,
                "share_true_forward": 0.0,
                "share_reconstructed": 0.0,
                "contamination_ok": True,
            },
            "invariants_ok": True,
            "invariants": {"failures": []},
            "data_integrity": {
                "predictions_path": str(AXIS2B_PREDICTIONS_JSONL),
                "resolutions_path": str(AXIS2B_RESOLUTIONS_JSONL),
                "source_path": str(AXIS2_SOURCE_JSONL),
            },
            "constants": {
                "N_PRELIMINARY_FLOOR": (
                    shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
                ),
                "N_DECISION_FLOOR": shadow_alpha_eval_v0_2.N_DECISION_FLOOR,
                "N_SIGNAL_GRADE": shadow_alpha_eval_v0_2.N_SIGNAL_GRADE,
                "ROLLING_WINDOW": shadow_alpha_eval_v0_2.ROLLING_WINDOW,
                "CONSISTENCY_THRESHOLD": (
                    shadow_alpha_eval_v0_2.CONSISTENCY_THRESHOLD
                ),
                "MAX_DRAWDOWN_CAP": shadow_alpha_eval_v0_2.MAX_DRAWDOWN_CAP,
            },
        }
    else:
        alpha = _run_unified_shadow_alpha_axis2b_eval()

    tf_metrics = (alpha.get("cohorts") or {}).get("true_forward") or {}
    n_eff_tf = float(tf_metrics.get("n_eff") or 0.0)
    n_raw_tf = int(tf_metrics.get("n_resolved") or 0)
    below_prelim = (
        alpha.get("status") not in {"NO_DATA", "ERROR"}
        and n_raw_tf > 0
        and n_eff_tf < shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
    )
    banner = {
        "diagnostic_only": bool(below_prelim) or alpha.get("status") in {
            "OBSERVATION_ONLY",
            "PRELIMINARY_DIAGNOSTIC",
        },
        "diagnostic_text": AXIS2B_DIAGNOSTIC_BANNER_TEXT,
        "error_banner": alpha.get("status") == "ERROR",
        "error_message": alpha.get("error_message"),
        "error_code": alpha.get("error_code"),
        "last_invariant_error_utc": alpha.get("last_invariant_error_utc"),
        "filter_summary": {
            "momentum_bps_threshold": (runner_status.get("filter") or {}).get(
                "momentum_bps_threshold"
            ),
            "entry_price_threshold": (runner_status.get("filter") or {}).get(
                "entry_price_threshold"
            ),
        },
    }

    return {
        "as_of_ms": now_ms,
        "as_of_iso": _iso_utc(now_ms),
        "axis": "axis-2b",
        "tab": "shadow_v0_2b",
        "variant": "axis2b",
        "alpha": alpha,
        "banner": banner,
        "files": {
            "predictions_jsonl": preds_meta,
            "source_jsonl": src_meta,
            "resolutions_jsonl": res_meta,
            "runner_status_json": _safe_file_meta(
                AXIS2B_RUNNER_STATUS_JSON, now_ms=now_ms
            ),
            "resolver_status_json": _safe_file_meta(
                AXIS2B_RESOLVER_STATUS_JSON, now_ms=now_ms
            ),
        },
        "runner_status": runner_status,
        "resolver_status": resolver_status,
        "paths": {
            "predictions": str(AXIS2B_PREDICTIONS_JSONL),
            "resolutions": str(AXIS2B_RESOLUTIONS_JSONL),
            "source": str(AXIS2_SOURCE_JSONL),
        },
    }


def _summarize_alpha_for_compare(payload: dict[str, Any]) -> dict[str, Any]:
    """Pull side-by-side summary fields out of a single-axis payload."""
    alpha = payload.get("alpha") or {}
    cohorts = alpha.get("cohorts") or {}
    tf = cohorts.get("true_forward") or {}
    contam = alpha.get("contamination_summary") or {}
    return {
        "status": alpha.get("status"),
        "n_total_predictions": int(contam.get("n_total_predictions") or 0),
        "n_resolved": int(contam.get("n_resolved") or 0),
        "n_unresolved": int(contam.get("n_unresolved") or 0),
        "n_true_forward": int(contam.get("n_true_forward") or 0),
        "share_true_forward": float(contam.get("share_true_forward") or 0.0),
        "true_forward": {
            "n_resolved": int(tf.get("n_resolved") or 0),
            "n_eff": float(tf.get("n_eff") or 0.0),
            "net_pnl": float(tf.get("net_pnl") or 0.0),
            "gross_pnl": float(tf.get("gross_pnl") or 0.0),
            "win_rate": float(tf.get("win_rate") or 0.0),
            "net_pnl_per_trade": float(tf.get("net_pnl_per_trade") or 0.0),
            "net_pnl_per_trade_cost_adjusted": float(
                tf.get("net_pnl_per_trade_cost_adjusted") or 0.0
            ),
            "max_drawdown": float(tf.get("max_drawdown") or 0.0),
            "rolling_consistency_20": float(
                tf.get("rolling_consistency_20") or 0.0
            ),
            "cs_lower": tf.get("cs_lower"),
            "cs_upper": tf.get("cs_upper"),
        },
        "invariants_ok": bool(alpha.get("invariants_ok") is True),
        "invariant_failures": list(
            (alpha.get("invariants") or {}).get("failures") or []
        ),
    }


def _build_shadow_alpha_compare_payload() -> dict[str, Any]:
    """Side-by-side payload for v0.2 baseline vs v0.2b conviction-filter.

    NEVER blends numbers — each variant's payload is computed independently
    from its own files and surfaced as its own object. The compare endpoint
    is purely a presentation join.
    """
    now_ms = int(time.time() * 1000)
    baseline = _build_shadow_alpha_axis2_payload()
    variant = _build_shadow_alpha_axis2b_payload()
    return {
        "as_of_ms": now_ms,
        "as_of_iso": _iso_utc(now_ms),
        "axis2_baseline": _summarize_alpha_for_compare(baseline),
        "axis2b_conviction_filter": _summarize_alpha_for_compare(variant),
        "paths": {
            "axis2_baseline": baseline.get("paths") or {},
            "axis2b_conviction_filter": variant.get("paths") or {},
        },
        "files": {
            "axis2_baseline": baseline.get("files") or {},
            "axis2b_conviction_filter": variant.get("files") or {},
        },
        "filter_config": (variant.get("banner") or {}).get(
            "filter_summary"
        ) or {},
    }


@app.get("/api/shadow_alpha_axis2b")
def api_shadow_alpha_axis2b() -> JSONResponse:
    """Wave 2 Shadow Alpha v0.2b conviction-filter EvalResult endpoint.

    Pure v0.2b numbers from `data/wave2_shadow_alpha_axis2b_*` files.
    No baseline blending. NO_DATA short-circuits when the v0.2b
    predictions file is empty / missing. ERROR surfaces on
    `InvariantError` for the red banner.
    """
    return JSONResponse(
        _cached(
            "shadow_alpha_axis2b", 1.0, _build_shadow_alpha_axis2b_payload
        )
    )


@app.get("/api/shadow_alpha_compare")
def api_shadow_alpha_compare() -> JSONResponse:
    """Side-by-side payload for v0.2 baseline vs v0.2b conviction-filter.

    Computes each variant's metrics independently from its own files, then
    joins them in the response. The two are NEVER blended into a single
    aggregate — Codex / operator can compare cohort sizes, win rates, and
    PnL trajectories side-by-side without cross-variant contamination.
    """
    return JSONResponse(
        _cached(
            "shadow_alpha_compare", 1.0, _build_shadow_alpha_compare_payload
        )
    )


# ===========================================================================
# End of AXIS-2 V0.2b additive section.
# ===========================================================================


# ===========================================================================
# AXIS-2 V0.2c additive section (DOWN-filtered parallel paper variant).
# Reads disjoint output paths; never blends with /api/shadow_alpha_axis2 or
# /api/shadow_alpha_axis2b. v0.2c starts as OBSERVATION_ONLY until promoted.
# ===========================================================================

AXIS2C_PREDICTIONS_JSONL = (
    DATA_DIR / "wave2_shadow_alpha_axis2c_predictions.jsonl"
)
AXIS2C_RESOLUTIONS_JSONL = (
    DATA_DIR / "wave2_shadow_alpha_axis2c_resolutions.jsonl"
)
AXIS2C_RUNNER_STATUS_JSON = (
    DATA_DIR / "wave2_shadow_alpha_axis2c_status.json"
)
AXIS2C_RESOLVER_STATUS_JSON = (
    DATA_DIR / "wave2_shadow_alpha_axis2c_resolver_status.json"
)

# Archive guard for v0.2c output paths (M1 invariant parity).
for _axis2c_guard_path in (
    AXIS2C_PREDICTIONS_JSONL,
    AXIS2C_RESOLUTIONS_JSONL,
):
    if "replay_archives" in _axis2c_guard_path.parts or "replay_archives" in str(
        _axis2c_guard_path
    ):
        raise RuntimeError(
            f"blocked_archive_path_axis2c: {_axis2c_guard_path} resolves "
            f"under 'replay_archives/'."
        )
del _axis2c_guard_path

AXIS2C_DIAGNOSTIC_BANNER_TEXT: str = (
    "AXIS-2C (DOWN-filter, paper-only, OBSERVATION_ONLY) — DIAGNOSTIC ONLY"
)


def _run_unified_shadow_alpha_axis2c_eval() -> dict[str, Any]:
    """Delegate to the v0.2 evaluator with axis-2c paths.

    Mirrors `_run_unified_shadow_alpha_axis2b_eval` but points at v0.2c
    predictions / resolutions and the SHARED v0.2 axis-2 source jsonl
    (the source stream is read-only; v0.2c reuses it). Strict-error
    surfacing identical to the axis-2 baseline endpoint.
    """
    preds = AXIS2C_PREDICTIONS_JSONL
    res = AXIS2C_RESOLUTIONS_JSONL
    src = AXIS2_SOURCE_JSONL  # shared upstream
    try:
        result = shadow_alpha_eval_v0_2.run_evaluation(
            predictions_path=str(preds),
            resolutions_path=str(res),
            source_path=str(src),
            holdout_only=False,
            require_invariants=False,
        )
    except shadow_alpha_eval_v0_2.InvariantError as exc:
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        return {
            "status": "ERROR",
            "error_code": type(exc).__name__,
            "error_message": str(exc),
            "last_invariant_error_utc": now_iso,
            "notes": [f"axis-2c evaluator refused the call: {exc}"],
            "aggregate": shadow_alpha_eval_v0_2._zero_cohort_metrics(),
            "cohorts": {
                c: shadow_alpha_eval_v0_2._zero_cohort_metrics()
                for c in shadow_alpha_eval_v0_2.COHORTS
            },
            "contamination_summary": {
                "n_total_predictions": 0,
                "n_resolved": 0,
                "n_unresolved": 0,
                "n_true_forward": 0,
                "n_historical_reconstructed": 0,
                "n_ambiguous_post_close": 0,
                "n_ambiguous_unresolved": 0,
                "n_ambiguous_unknown_window": 0,
                "n_ambiguous_canceled": 0,
                "n_ambiguous_tie": 0,
                "share_true_forward": 0.0,
                "share_reconstructed": 0.0,
                "contamination_ok": True,
            },
            "data_integrity": {
                "predictions_path": str(preds),
                "resolutions_path": str(res),
                "source_path": str(src),
                "timestamp_of_compute": now_iso,
                "evaluator_version": shadow_alpha_eval_v0_2.EVALUATOR_VERSION,
            },
            "invariants_ok": False,
            "invariants": {"failures": [f"InvariantError: {exc}"]},
            "constants": {
                "N_PRELIMINARY_FLOOR": (
                    shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
                ),
                "N_DECISION_FLOOR": shadow_alpha_eval_v0_2.N_DECISION_FLOOR,
                "N_SIGNAL_GRADE": shadow_alpha_eval_v0_2.N_SIGNAL_GRADE,
            },
        }
    return result


def _axis2c_predictions_empty_or_missing() -> bool:
    p = AXIS2C_PREDICTIONS_JSONL
    if not p.exists():
        return True
    try:
        with p.open() as f:
            for line in f:
                if line.strip():
                    return False
    except OSError:
        return True
    return True


def _build_shadow_alpha_axis2c_payload() -> dict[str, Any]:
    """Axis-2c endpoint payload (DOWN-filter cohort).

    Mirrors `_build_shadow_alpha_axis2b_payload` shape so dashboard
    widgets can reuse the same renderer. Reads only axis-2c output
    files (with the exception of the shared upstream source jsonl,
    read-only).
    """
    now_ms = int(time.time() * 1000)
    preds_meta = _safe_file_meta(AXIS2C_PREDICTIONS_JSONL, now_ms=now_ms)
    src_meta = _safe_file_meta(AXIS2_SOURCE_JSONL, now_ms=now_ms)
    res_meta = _safe_file_meta(AXIS2C_RESOLUTIONS_JSONL, now_ms=now_ms)
    runner_status = _safe_read_json(AXIS2C_RUNNER_STATUS_JSON) or {}
    resolver_status = _safe_read_json(AXIS2C_RESOLVER_STATUS_JSON) or {}

    if _axis2c_predictions_empty_or_missing():
        alpha: dict[str, Any] = {
            "status": "NO_DATA",
            "notes": [
                "axis-2c predictions file empty or missing; DOWN-filter "
                "forward run has not produced any rows yet.",
            ],
            "aggregate": shadow_alpha_eval_v0_2._zero_cohort_metrics(),
            "cohorts": {},
            "contamination_summary": {
                "n_total_predictions": 0,
                "n_resolved": 0,
                "n_unresolved": 0,
                "n_true_forward": 0,
                "n_historical_reconstructed": 0,
                "n_ambiguous_post_close": 0,
                "n_ambiguous_unresolved": 0,
                "n_ambiguous_unknown_window": 0,
                "n_ambiguous_canceled": 0,
                "n_ambiguous_tie": 0,
                "share_true_forward": 0.0,
                "share_reconstructed": 0.0,
                "contamination_ok": True,
            },
            "invariants_ok": True,
            "invariants": {"failures": []},
            "data_integrity": {
                "predictions_path": str(AXIS2C_PREDICTIONS_JSONL),
                "resolutions_path": str(AXIS2C_RESOLUTIONS_JSONL),
                "source_path": str(AXIS2_SOURCE_JSONL),
            },
            "constants": {
                "N_PRELIMINARY_FLOOR": (
                    shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
                ),
                "N_DECISION_FLOOR": shadow_alpha_eval_v0_2.N_DECISION_FLOOR,
                "N_SIGNAL_GRADE": shadow_alpha_eval_v0_2.N_SIGNAL_GRADE,
                "ROLLING_WINDOW": shadow_alpha_eval_v0_2.ROLLING_WINDOW,
                "CONSISTENCY_THRESHOLD": (
                    shadow_alpha_eval_v0_2.CONSISTENCY_THRESHOLD
                ),
                "MAX_DRAWDOWN_CAP": shadow_alpha_eval_v0_2.MAX_DRAWDOWN_CAP,
            },
        }
    else:
        alpha = _run_unified_shadow_alpha_axis2c_eval()

    tf_metrics = (alpha.get("cohorts") or {}).get("true_forward") or {}
    n_eff_tf = float(tf_metrics.get("n_eff") or 0.0)
    n_raw_tf = int(tf_metrics.get("n_resolved") or 0)
    below_prelim = (
        alpha.get("status") not in {"NO_DATA", "ERROR"}
        and n_raw_tf > 0
        and n_eff_tf < shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
    )
    filter_block = runner_status.get("filter") or {}
    banner = {
        # v0.2c is OBSERVATION_ONLY by spec — diagnostic_only is always
        # set when status is NOT NO_DATA / ERROR, regardless of n_eff,
        # so the dashboard cannot accidentally promote a low-n cohort
        # to decision-grade alpha.
        "diagnostic_only": (
            bool(below_prelim)
            or alpha.get("status") in {
                "OBSERVATION_ONLY",
                "PRELIMINARY_DIAGNOSTIC",
            }
            or (
                alpha.get("status") not in {"NO_DATA", "ERROR"}
            )
        ),
        "diagnostic_text": AXIS2C_DIAGNOSTIC_BANNER_TEXT,
        "observation_only": True,
        "error_banner": alpha.get("status") == "ERROR",
        "error_message": alpha.get("error_message"),
        "error_code": alpha.get("error_code"),
        "last_invariant_error_utc": alpha.get("last_invariant_error_utc"),
        "filter_summary": {
            "predicted_side": filter_block.get("predicted_side"),
            "aligned_momentum_bps_threshold": filter_block.get(
                "aligned_momentum_bps_threshold"
            ),
            "entry_price_threshold": filter_block.get(
                "entry_price_threshold"
            ),
            "clob_poll_lag_max_ms": filter_block.get(
                "clob_poll_lag_max_ms"
            ),
            "universe_tag": filter_block.get("universe_tag"),
        },
    }

    return {
        "as_of_ms": now_ms,
        "as_of_iso": _iso_utc(now_ms),
        "axis": "axis-2c",
        "tab": "shadow_v0_2c",
        "variant": "axis2c",
        "alpha": alpha,
        "banner": banner,
        "files": {
            "predictions_jsonl": preds_meta,
            "source_jsonl": src_meta,
            "resolutions_jsonl": res_meta,
            "runner_status_json": _safe_file_meta(
                AXIS2C_RUNNER_STATUS_JSON, now_ms=now_ms
            ),
            "resolver_status_json": _safe_file_meta(
                AXIS2C_RESOLVER_STATUS_JSON, now_ms=now_ms
            ),
        },
        "runner_status": runner_status,
        "resolver_status": resolver_status,
        "paths": {
            "predictions": str(AXIS2C_PREDICTIONS_JSONL),
            "resolutions": str(AXIS2C_RESOLUTIONS_JSONL),
            "source": str(AXIS2_SOURCE_JSONL),
        },
    }


@app.get("/api/shadow_alpha_axis2c")
def api_shadow_alpha_axis2c() -> JSONResponse:
    """Wave 2 Shadow Alpha v0.2c DOWN-filter EvalResult endpoint.

    Pure v0.2c numbers from `data/wave2_shadow_alpha_axis2c_*` files.
    No baseline blending. NO_DATA short-circuits when the v0.2c
    predictions file is empty / missing. ERROR surfaces on
    `InvariantError` for the red banner. v0.2c is OBSERVATION_ONLY by
    spec — the banner always carries `observation_only: true` so the
    dashboard cannot promote it to decision-grade alpha.
    """
    return JSONResponse(
        _cached(
            "shadow_alpha_axis2c", 1.0, _build_shadow_alpha_axis2c_payload
        )
    )


# ===========================================================================
# End of AXIS-2 V0.2c additive section.
# ===========================================================================


# ===========================================================================
# WAVE 2 PIPELINE HEALTH + VARIANT COMPARE (additive endpoints; Codex 2026-04-26)
#
# Two new endpoints power the operator-facing pipeline-health card and the
# v0.2 vs v0.2b side-by-side comparison panel:
#   - /api/wave2_pipeline_health  — green/yellow/red dots per component,
#                                   plus rows/hour throughput.
#   - /api/wave2_variant_compare  — flat side-by-side metrics for v0.2 vs
#                                   v0.2b. Reuses the FROZEN evaluator math
#                                   (`shadow_alpha_eval_v0_2.run_evaluation`).
#
# Rules:
#   - Purely additive. Existing endpoints, helpers, and shapes unchanged.
#   - Reuses path constants already defined above (AXIS2_*, AXIS2B_*).
#   - Adds a single new path constant: WATCHDOG_STATUS_JSON (read-only;
#     written by a parallel watchdog task).
#   - Reuses _safe_read_json, _safe_file_meta, _iso_to_ms, _proc_counts,
#     _cached.
#   - rows/hour calculation is bounded: tail-scan up to N most-recent bytes
#     to count timestamps in the last 3600 s. TTL-cached for 30 s so a
#     5 s dashboard tick does not re-scan repeatedly.
# ===========================================================================

# Watchdog status JSON is OPTIONAL — only present when the parallel watchdog
# task is running. Read-only for the dashboard (writer is the watchdog).
WATCHDOG_STATUS_JSON = DATA_DIR / "wave2_shadow_alpha_watchdog_status.json"

# Status thresholds per Codex roadmap §B (overrideable via constants).
PIPELINE_HEALTH_POLLER_GREEN_S: int = 60
PIPELINE_HEALTH_POLLER_YELLOW_S: int = 300
PIPELINE_HEALTH_MERGER_GREEN_S: int = 120
PIPELINE_HEALTH_MERGER_YELLOW_S: int = 600
PIPELINE_HEALTH_RUNNER_GREEN_S: int = 120
PIPELINE_HEALTH_RUNNER_YELLOW_S: int = 600
PIPELINE_HEALTH_RESOLVER_GREEN_S: int = 300
PIPELINE_HEALTH_RESOLVER_YELLOW_S: int = 1800
PIPELINE_HEALTH_WATCHDOG_GREEN_S: int = 120
PIPELINE_HEALTH_WATCHDOG_YELLOW_S: int = 300

# Cache TTL for the rows-per-hour computation (file scan cost amortizer).
PIPELINE_HEALTH_RPH_TTL_S: float = 30.0
# Cache TTL for the full pipeline-health payload (cheaper than RPH; covers
# heartbeat-age + classification work). 5 s matches dashboard tick cadence.
PIPELINE_HEALTH_PAYLOAD_TTL_S: float = 5.0
# Cache TTL for the variant-compare payload — reuses heavy
# `run_evaluation` calls; 5 s avoids hammering it on every poll.
VARIANT_COMPARE_TTL_S: float = 5.0
EVIDENCE_LEDGER_TTL_S: float = 5.0

# Process-name substrings used by `_proc_counts()` for the per-component
# `process_running` flag. We attempt to find a known process indicator;
# absence means we report `process_running=false` and gray status.
_PIPELINE_PROC_NAME_SUBSTRINGS = {
    "binance_poller": "wave2_axis2_binance_poller",
    "clob_poller": "wave2_axis2_clob_poller",
    "merger": "wave2_axis2_merger",
    "runner_v02": "wave2_shadow_alpha_axis2",
    "runner_v02b": "wave2_shadow_alpha_axis2b",
    # v0.2c (DOWN-filter parallel paper variant): unique substring is the
    # axis2c runner script name.
    "runner_v02c": "wave2_shadow_alpha_axis2c_runner",
    "resolver": "wave2_axis2_resolver",
    # Dedicated v0.2b resolver — same script as the v0.2 resolver, but
    # the axis2b predictions path appears in the same command line so
    # this substring discriminator catches it.
    "resolver_v02b": "axis2b_predictions",
    # Same trick for v0.2c — the axis2c predictions path discriminates
    # the v0.2c resolver invocation from v0.2 / v0.2b.
    "resolver_v02c": "axis2c_predictions",
    "runner_v03": "wave2_shadow_alpha_multilane_runner",
    "resolver_v03": "wave2_shadow_alpha_multilane_resolver",
    "watchdog": "wave2_shadow_alpha_watchdog",
}

# State strings that force the component into "red" regardless of heartbeat.
_PIPELINE_RED_STATE_PREFIXES: tuple[str, ...] = (
    "blocked",
    "failed",
    "refused",
    "frozen_replay",
    "halted",
    "error",
)

# Watchdog per-process states that force the dashboard component to red.
# Match is case-insensitive against the watchdog status JSON's
# ``processes[<name>].state`` field.  Source of truth:
# `scripts/wave2_shadow_alpha_watchdog.py` `classify()` verdicts.
_WATCHDOG_HARD_ALERT_STATES: frozenset[str] = frozenset({
    "DUPLICATE_PROCESSES",
    "ORPHAN_DETECTED",
    "CONTAMINATED",
    "RAW_MUTATION_CONFIRMED",
    "HALTED",
    "ERROR",
    "STALE",
})

# Mapping from dashboard component name → watchdog ``processes`` key.
# The dashboard renames a few of the watchdog's component names
# (``axis2b_runner`` is rendered as ``runner_v02b``); this table is the
# explicit, code-cited bridge.  An entry of ``None`` means the dashboard
# component has no watchdog counterpart (e.g. the watchdog component
# itself, since the watchdog cannot self-monitor in its own status JSON).
_DASHBOARD_NAME_TO_WATCHDOG_KEY: dict[str, str | None] = {
    "binance_poller": "binance_poller",
    "clob_poller": "clob_poller",
    "axis2_merger": "axis2_merger",
    "axis2_runner": "axis2_runner",
    "runner_v02b": "axis2b_runner",
    # v0.2c bridge: dashboard renders the runner / resolver under
    # ``runner_v02c`` / ``resolver_v02c`` while the watchdog tracks
    # them as ``axis2c_runner`` / ``axis2c_resolver``.
    "runner_v02c": "axis2c_runner",
    "axis2_resolver": "axis2_resolver",
    "resolver_v02b": "axis2b_resolver",
    "resolver_v02c": "axis2c_resolver",
    "runner_v03": "v03_multilane_runner",
    "resolver_v03": "v03_multilane_resolver",
    "watchdog": None,
}


def _lookup_watchdog_overlay(
    watchdog_payload: dict[str, Any] | None,
    dashboard_name: str,
) -> dict[str, Any] | None:
    """Extract the watchdog overlay fields for a dashboard component.

    Returns a dict with ``state``, ``alert``, ``alert_reason``,
    ``pattern_match_count``, ``last_action``, or ``None`` if the watchdog
    payload is missing/malformed or the dashboard component has no
    watchdog counterpart.  Never raises.
    """

    key = _DASHBOARD_NAME_TO_WATCHDOG_KEY.get(dashboard_name)
    if key is None:
        return None
    if not isinstance(watchdog_payload, dict):
        return None
    procs = watchdog_payload.get("processes")
    if not isinstance(procs, dict):
        return None
    entry = procs.get(key)
    if not isinstance(entry, dict):
        return None
    state = entry.get("state")
    alert = entry.get("alert")
    return {
        "state": state if isinstance(state, str) else None,
        "alert": bool(alert) if isinstance(alert, bool) else False,
        "alert_reason": (
            entry.get("alert_reason")
            if isinstance(entry.get("alert_reason"), str)
            else None
        ),
        "pattern_match_count": (
            entry.get("pattern_match_count")
            if isinstance(entry.get("pattern_match_count"), (int, float))
            else None
        ),
        "last_action": (
            entry.get("last_action")
            if isinstance(entry.get("last_action"), str)
            else None
        ),
    }


def _watchdog_overlay_forces_red(overlay: dict[str, Any] | None) -> bool:
    """Return True iff the watchdog overlay says this component must be red.

    A component is forced red if either:
      - the overlay's ``state`` is in ``_WATCHDOG_HARD_ALERT_STATES``, OR
      - ``alert`` is True (any reason).

    A missing overlay (``None``) does NOT force red — the dashboard falls
    back to its existing heartbeat / status logic.
    """

    if not overlay:
        return False
    if overlay.get("alert") is True:
        return True
    state = overlay.get("state")
    if isinstance(state, str) and state.upper() in _WATCHDOG_HARD_ALERT_STATES:
        return True
    return False


def _extract_disabled_monitors(
    watchdog_payload: dict[str, Any] | None,
) -> list[str]:
    """Extract the watchdog's `disabled_monitors` list (operator pause).

    Returns an empty list if the payload is missing/malformed or the
    field is absent.  Strings are de-duped while preserving order.
    """

    if not isinstance(watchdog_payload, dict):
        return []
    raw = watchdog_payload.get("disabled_monitors")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for x in raw:
        if isinstance(x, str) and x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _build_paused_pipeline_component(
    *,
    name: str,
    label: str,
    watchdog_key: str,
    status_path: Path,
    now_ms: int,
) -> dict[str, Any]:
    """Build a synthetic 'paused' component when watchdog has the
    monitor in disabled_monitors AND its status JSON is absent.

    Renders as gray (not red) with state='paused' and `paused=True` so
    the dashboard JS can render an explicit "PAUSED" badge instead of
    silently omitting the component.  Per handoff §5 P0-B: do not show
    red as if broken.
    """

    return {
        "name": name,
        "label": label,
        "status": "gray",
        "heartbeat_age_s": None,
        "stale_threshold_s": None,
        "state": "paused",
        "process_running": False,
        "process_name": watchdog_key,
        "status_json_path": str(status_path),
        "status_json_present": False,
        "heartbeat_utc": None,
        "blocker": None,
        "paused": True,
        "paused_reason": "operator_disabled_via_watchdog_config",
    }


def _classify_pipeline_status(
    *,
    state: str | None,
    heartbeat_age_s: float | None,
    process_running: bool,
    status_json_present: bool,
    green_s: int,
    yellow_s: int,
) -> str:
    """Map (state, heartbeat_age_s, process_running, status_json_present)
    to one of {green, yellow, red, gray}.

    Rules (matches Codex roadmap §B + task-spec status thresholds):
      - status JSON missing AND not running    -> gray
      - state matches a red-state prefix       -> red
      - process not running                    -> red
      - heartbeat age unknown but file present -> red (we cannot prove fresh)
      - heartbeat_age_s <= green_s             -> green
      - heartbeat_age_s <= yellow_s            -> yellow
      - heartbeat_age_s >  yellow_s            -> red
    """
    if not status_json_present and not process_running:
        return "gray"
    state_norm = (state or "").strip().lower()
    if state_norm:
        for prefix in _PIPELINE_RED_STATE_PREFIXES:
            if state_norm.startswith(prefix):
                return "red"
    if not process_running:
        return "red"
    if heartbeat_age_s is None:
        # File exists but has no parseable heartbeat — treat as red.
        return "red"
    if heartbeat_age_s <= green_s:
        return "green"
    if heartbeat_age_s <= yellow_s:
        return "yellow"
    return "red"


def _component_process_running(component_key: str) -> tuple[bool, str]:
    """Return (running, process_name_substring) using `_ps_snapshot()`.

    Single grep across ps output. Substrings are static so missing
    component keys silently return (False, "")."""
    sub = _PIPELINE_PROC_NAME_SUBSTRINGS.get(component_key, "")
    if not sub:
        return (False, "")
    try:
        rows = _ps_snapshot()
    except Exception:
        return (False, sub)
    for _pid, cmd in rows:
        if sub in cmd:
            return (True, sub)
    return (False, sub)


def _component_blocker_text(
    *,
    name: str,
    status_color: str,
    state: str | None,
    heartbeat_age_s: float | None,
    yellow_s: int,
    watchdog_overlay: dict[str, Any] | None = None,
) -> str | None:
    """Plain-English blocker for a component when not green.

    Returns None when status is green or gray-with-no-state.

    When a ``watchdog_overlay`` is provided AND its hard-alert flag is
    set, the watchdog's verdict takes priority over the heartbeat-based
    blocker text — otherwise an operator could see a green-leaning
    blocker ("yellow / heartbeat fresh") even though the watchdog has
    refused all restarts on a hard alert (e.g. ``DUPLICATE_PROCESSES``).
    """
    if status_color == "green":
        return None
    # Watchdog hard-alert wins — this is the load-bearing fix.
    if watchdog_overlay and _watchdog_overlay_forces_red(watchdog_overlay):
        wd_state = watchdog_overlay.get("state") or "watchdog_alert"
        wd_reason = watchdog_overlay.get("alert_reason")
        wd_action = watchdog_overlay.get("last_action")
        suffix_bits: list[str] = []
        if wd_reason:
            suffix_bits.append(str(wd_reason))
        if wd_action:
            suffix_bits.append(f"action={wd_action}")
        suffix = f" ({'; '.join(suffix_bits)})" if suffix_bits else ""
        return f"{name}: watchdog {wd_state}{suffix}"
    if status_color == "gray":
        return f"{name}: status JSON missing and process not running"
    state_norm = (state or "").strip().lower()
    if state_norm:
        for prefix in _PIPELINE_RED_STATE_PREFIXES:
            if state_norm.startswith(prefix):
                return f"{name}: state={state}"
    if heartbeat_age_s is None:
        return f"{name}: no heartbeat in status JSON"
    if heartbeat_age_s > yellow_s:
        return (
            f"{name}: heartbeat stale ({heartbeat_age_s:.0f}s old, "
            f"yellow ≤ {yellow_s}s)"
        )
    return f"{name}: yellow (age {heartbeat_age_s:.0f}s)"


def _build_pipeline_component(
    *,
    name: str,
    label: str,
    status_path: Path,
    green_s: int,
    yellow_s: int,
    process_key: str,
    now_ms: int,
    watchdog_payload: dict[str, Any] | None = None,
    disabled_monitors: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build one entry of the pipeline_health components[] array.

    When ``watchdog_payload`` is provided (the deserialised contents of
    ``data/wave2_shadow_alpha_watchdog_status.json``), the component
    payload is augmented with watchdog overlay fields and — if the
    watchdog has an active hard-alert for this component — its status
    is forced to ``red`` regardless of heartbeat freshness.  This closes
    the operator-trust gap where the dashboard reported "All systems
    healthy" while the watchdog reported ``DUPLICATE_PROCESSES`` on
    every component.
    """
    raw = _safe_read_json(status_path) or {}
    file_meta = _safe_file_meta(status_path, now_ms=now_ms)
    json_present = bool(file_meta.get("exists"))

    # Heartbeat candidates (different writers use different keys).
    hb_iso = (
        raw.get("heartbeat_utc")
        or raw.get("last_heartbeat_utc")
        or raw.get("heartbeat_ts_utc")
    )
    hb_ms = _iso_to_ms(hb_iso)
    if hb_ms is None and json_present:
        # Fall back to file mtime so the operator at least sees an age.
        hb_ms = file_meta.get("mtime_ms")
    heartbeat_age_s: float | None = (
        round(max(0, now_ms - hb_ms) / 1000.0, 3) if hb_ms is not None else None
    )

    process_running, process_name = _component_process_running(process_key)
    state = raw.get("state")
    color = _classify_pipeline_status(
        state=state if isinstance(state, str) else None,
        heartbeat_age_s=heartbeat_age_s,
        process_running=process_running,
        status_json_present=json_present,
        green_s=green_s,
        yellow_s=yellow_s,
    )

    # Watchdog overlay: hard-alert states (DUPLICATE_PROCESSES, ORPHAN_DETECTED,
    # CONTAMINATED, etc.) and any ``alert: true`` force the component to red,
    # and the active blocker mentions the watchdog reason.  A missing watchdog
    # payload is non-blocking — the dashboard falls back to the existing logic.
    overlay = _lookup_watchdog_overlay(watchdog_payload, name)
    overlay_forces_red = _watchdog_overlay_forces_red(overlay)
    if overlay_forces_red:
        color = "red"

    # Operator pause: if the watchdog config has this dashboard component
    # in `disabled_monitors`, the component is intentionally paused and
    # MUST NOT render red (paused != broken).  Downgrade red→gray and
    # set a `paused` flag for dashboard JS.
    watchdog_key = _DASHBOARD_NAME_TO_WATCHDOG_KEY.get(name)
    is_paused = bool(
        watchdog_key is not None
        and watchdog_key in (disabled_monitors or ())
    )
    if is_paused and color == "red":
        color = "gray"

    blocker = _component_blocker_text(
        name=label,
        status_color=color,
        state=state if isinstance(state, str) else None,
        heartbeat_age_s=heartbeat_age_s,
        yellow_s=yellow_s,
        watchdog_overlay=overlay,
    )
    payload: dict[str, Any] = {
        "name": name,
        "label": label,
        "status": color,
        "heartbeat_age_s": heartbeat_age_s,
        "stale_threshold_s": yellow_s,
        "state": state if isinstance(state, str) else None,
        "process_running": process_running,
        "process_name": process_name,
        "status_json_path": str(status_path),
        "status_json_present": json_present,
        "heartbeat_utc": hb_iso if isinstance(hb_iso, str) else None,
        "blocker": blocker,
    }
    if overlay is not None:
        payload["watchdog_state"] = overlay.get("state")
        payload["watchdog_alert"] = bool(overlay.get("alert"))
        payload["watchdog_alert_reason"] = overlay.get("alert_reason")
        payload["watchdog_pattern_match_count"] = overlay.get(
            "pattern_match_count"
        )
        payload["watchdog_last_action"] = overlay.get("last_action")
    if is_paused:
        payload["paused"] = True
        payload["paused_reason"] = "operator_disabled_via_watchdog_config"
    return payload


# Ordered severity for active_blocker selection (highest first).
_PIPELINE_STATUS_SEVERITY: dict[str, int] = {
    "red": 4,
    "yellow": 3,
    "gray": 2,
    "green": 1,
}


def _select_active_blocker(components: list[dict[str, Any]]) -> str:
    """Return the highest-severity component's blocker, else 'All systems healthy'."""
    worst: tuple[int, str | None] = (0, None)
    for c in components:
        sev = _PIPELINE_STATUS_SEVERITY.get(c.get("status") or "", 0)
        blk = c.get("blocker")
        if sev > worst[0] and blk:
            worst = (sev, str(blk))
    return worst[1] or "All systems healthy"


def _count_recent_jsonl_rows(
    path: Path,
    *,
    now_ms: int,
    window_s: int = 3600,
    timestamp_keys: tuple[str, ...] = (
        "logged_at_utc",
        "prediction_time_utc",
        "source_committed_at_utc",
        "heartbeat_utc",
    ),
    max_tail_bytes: int = 4 * 1024 * 1024,
) -> tuple[int, int | None]:
    """Tail-scan a JSONL file for rows whose timestamp falls in the last
    `window_s` seconds.

    Returns (count, last_row_ms). last_row_ms is the most-recent timestamp
    found in the tail buffer (None if no parseable row found).

    Bounded by `max_tail_bytes` (default 4 MB) so a multi-GB file never
    triggers a full scan. Caller is expected to TTL-cache the result; we
    do NOT cache here (mtime checks happen one level up).
    """
    if not path.exists():
        return (0, None)
    try:
        size = path.stat().st_size
    except OSError:
        return (0, None)
    if size <= 0:
        return (0, None)
    seek_to = max(0, size - max_tail_bytes)
    try:
        with path.open("rb") as f:
            f.seek(seek_to)
            buf = f.read()
    except OSError:
        return (0, None)
    if not buf:
        return (0, None)
    # Drop the (possibly partial) first line if we seeked past byte 0.
    text = buf.decode("utf-8", errors="replace")
    if seek_to > 0:
        nl = text.find("\n")
        if nl >= 0:
            text = text[nl + 1 :]
    cutoff_ms = now_ms - (window_s * 1000)
    count = 0
    last_ms: int | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        ts_ms: int | None = None
        for key in timestamp_keys:
            v = rec.get(key)
            if isinstance(v, str):
                ts_ms = _iso_to_ms(v)
                if ts_ms is not None:
                    break
            elif isinstance(v, (int, float)):
                # ms epoch heuristic
                ts_ms = int(v)
                break
        if ts_ms is None:
            continue
        if last_ms is None or ts_ms > last_ms:
            last_ms = ts_ms
        if ts_ms >= cutoff_ms:
            count += 1
    return (count, last_ms)


def _rows_per_hour_cached(path: Path, *, now_ms: int) -> dict[str, Any]:
    """TTL-cached wrapper around `_count_recent_jsonl_rows` keyed by file
    path + (mtime, size). Returns dict with `count`, `last_row_ms`, and
    `last_row_age_s`.

    Cache key intentionally encodes (mtime, size) so a stable file returns
    cached counts; an updated file invalidates only its own entry.
    """
    if not path.exists():
        return {"count": 0, "last_row_ms": None, "last_row_age_s": None}
    try:
        st = path.stat()
        cache_key = f"rph::{path}::{int(st.st_mtime)}::{st.st_size}"
    except OSError:
        return {"count": 0, "last_row_ms": None, "last_row_age_s": None}

    def _compute() -> dict[str, Any]:
        count, last_ms = _count_recent_jsonl_rows(path, now_ms=now_ms)
        last_age_s = (
            round(max(0, now_ms - last_ms) / 1000.0, 3)
            if last_ms is not None
            else None
        )
        return {
            "count": count,
            "last_row_ms": last_ms,
            "last_row_age_s": last_age_s,
        }

    return _cached(cache_key, PIPELINE_HEALTH_RPH_TTL_S, _compute)


def _build_pipeline_health_payload() -> dict[str, Any]:
    """Wave 2 Pipeline Health card payload. Single source of truth for the
    `/api/wave2_pipeline_health` endpoint."""
    now_ms = int(time.time() * 1000)
    components: list[dict[str, Any]] = []

    # Read the watchdog status JSON ONCE up-front so each component can
    # be augmented with its watchdog overlay (state, alert, alert_reason,
    # pattern_match_count, last_action).  When the JSON is missing or
    # malformed the overlay is None and components fall back to the
    # existing heartbeat-based logic — never crash the dashboard.
    watchdog_payload = _safe_read_json(WATCHDOG_STATUS_JSON)
    disabled_monitors = _extract_disabled_monitors(watchdog_payload)

    # Always-present components (NOTE: gray status when status JSON missing).
    components.append(_build_pipeline_component(
        name="binance_poller",
        label="Binance poller",
        status_path=AXIS2_BINANCE_STATUS_JSON,
        green_s=PIPELINE_HEALTH_POLLER_GREEN_S,
        yellow_s=PIPELINE_HEALTH_POLLER_YELLOW_S,
        process_key="binance_poller",
        now_ms=now_ms,
        watchdog_payload=watchdog_payload,
        disabled_monitors=disabled_monitors,
    ))
    components.append(_build_pipeline_component(
        name="clob_poller",
        label="CLOB poller",
        status_path=AXIS2_CLOB_STATUS_JSON,
        green_s=PIPELINE_HEALTH_POLLER_GREEN_S,
        yellow_s=PIPELINE_HEALTH_POLLER_YELLOW_S,
        process_key="clob_poller",
        now_ms=now_ms,
        watchdog_payload=watchdog_payload,
        disabled_monitors=disabled_monitors,
    ))
    components.append(_build_pipeline_component(
        name="axis2_merger",
        label="Merger",
        status_path=AXIS2_MERGER_STATUS_JSON,
        green_s=PIPELINE_HEALTH_MERGER_GREEN_S,
        yellow_s=PIPELINE_HEALTH_MERGER_YELLOW_S,
        process_key="merger",
        now_ms=now_ms,
        watchdog_payload=watchdog_payload,
        disabled_monitors=disabled_monitors,
    ))
    components.append(_build_pipeline_component(
        name="axis2_runner",
        label="Baseline runner (v0.2)",
        status_path=AXIS2_RUNNER_STATUS_JSON,
        green_s=PIPELINE_HEALTH_RUNNER_GREEN_S,
        yellow_s=PIPELINE_HEALTH_RUNNER_YELLOW_S,
        process_key="runner_v02",
        now_ms=now_ms,
        watchdog_payload=watchdog_payload,
        disabled_monitors=disabled_monitors,
    ))

    # v0.2b runner — render conditionally:
    #   (a) status JSON exists OR process running → real component (passed
    #       through disabled_monitors so a paused-but-still-warm runner
    #       cannot render red)
    #   (b) neither, but watchdog has axis2b_runner in disabled_monitors →
    #       synthetic gray "paused" component so the operator sees the
    #       pause explicitly rather than a silent omission.
    #   (c) neither and not in disabled_monitors → omit (existing behavior)
    v02b_status_present = AXIS2B_RUNNER_STATUS_JSON.exists()
    v02b_proc_running, _ = _component_process_running("runner_v02b")
    v02b_present = v02b_status_present or v02b_proc_running
    v02b_disabled = "axis2b_runner" in disabled_monitors
    if v02b_present:
        components.append(_build_pipeline_component(
            name="runner_v02b",
            label="v0.2b runner",
            status_path=AXIS2B_RUNNER_STATUS_JSON,
            green_s=PIPELINE_HEALTH_RUNNER_GREEN_S,
            yellow_s=PIPELINE_HEALTH_RUNNER_YELLOW_S,
            process_key="runner_v02b",
            now_ms=now_ms,
            watchdog_payload=watchdog_payload,
            disabled_monitors=disabled_monitors,
        ))
    elif v02b_disabled:
        components.append(_build_paused_pipeline_component(
            name="runner_v02b",
            label="v0.2b runner",
            watchdog_key="axis2b_runner",
            status_path=AXIS2B_RUNNER_STATUS_JSON,
            now_ms=now_ms,
        ))

    # Dedicated v0.2b resolver — surfaces alongside the v0.2b runner so
    # the operator can see both legs of the v0.2b pipeline.  Same
    # paused-vs-omitted logic as the runner.
    v02b_resolver_status_present = AXIS2B_RESOLVER_STATUS_JSON.exists()
    v02b_resolver_proc_running, _ = _component_process_running(
        "resolver_v02b"
    )
    v02b_resolver_present = (
        v02b_resolver_status_present or v02b_resolver_proc_running
    )
    v02b_resolver_disabled = "axis2b_resolver" in disabled_monitors
    if v02b_resolver_present:
        components.append(_build_pipeline_component(
            name="resolver_v02b",
            label="v0.2b resolver",
            status_path=AXIS2B_RESOLVER_STATUS_JSON,
            green_s=PIPELINE_HEALTH_RESOLVER_GREEN_S,
            yellow_s=PIPELINE_HEALTH_RESOLVER_YELLOW_S,
            process_key="resolver_v02b",
            now_ms=now_ms,
            watchdog_payload=watchdog_payload,
            disabled_monitors=disabled_monitors,
        ))
    elif v02b_resolver_disabled:
        components.append(_build_paused_pipeline_component(
            name="resolver_v02b",
            label="v0.2b resolver",
            watchdog_key="axis2b_resolver",
            status_path=AXIS2B_RESOLVER_STATUS_JSON,
            now_ms=now_ms,
        ))

    # v0.2c runner / resolver — same conditional rendering pattern as
    # v0.2b. Render real component when status JSON is present OR
    # process is running; render paused when watchdog has the monitor
    # in disabled_monitors but neither file/process exist; otherwise
    # omit. v0.2c starts on a clean launch with no status JSON, so
    # operators rely on watchdog `enabled_monitors` to surface it.
    v02c_status_present = AXIS2C_RUNNER_STATUS_JSON.exists()
    v02c_proc_running, _ = _component_process_running("runner_v02c")
    v02c_present = v02c_status_present or v02c_proc_running
    v02c_disabled = "axis2c_runner" in disabled_monitors
    if v02c_present:
        components.append(_build_pipeline_component(
            name="runner_v02c",
            label="v0.2c runner (DOWN-filter)",
            status_path=AXIS2C_RUNNER_STATUS_JSON,
            green_s=PIPELINE_HEALTH_RUNNER_GREEN_S,
            yellow_s=PIPELINE_HEALTH_RUNNER_YELLOW_S,
            process_key="runner_v02c",
            now_ms=now_ms,
            watchdog_payload=watchdog_payload,
            disabled_monitors=disabled_monitors,
        ))
    elif v02c_disabled:
        components.append(_build_paused_pipeline_component(
            name="runner_v02c",
            label="v0.2c runner (DOWN-filter)",
            watchdog_key="axis2c_runner",
            status_path=AXIS2C_RUNNER_STATUS_JSON,
            now_ms=now_ms,
        ))

    v02c_resolver_status_present = AXIS2C_RESOLVER_STATUS_JSON.exists()
    v02c_resolver_proc_running, _ = _component_process_running(
        "resolver_v02c"
    )
    v02c_resolver_present = (
        v02c_resolver_status_present or v02c_resolver_proc_running
    )
    v02c_resolver_disabled = "axis2c_resolver" in disabled_monitors
    if v02c_resolver_present:
        components.append(_build_pipeline_component(
            name="resolver_v02c",
            label="v0.2c resolver",
            status_path=AXIS2C_RESOLVER_STATUS_JSON,
            green_s=PIPELINE_HEALTH_RESOLVER_GREEN_S,
            yellow_s=PIPELINE_HEALTH_RESOLVER_YELLOW_S,
            process_key="resolver_v02c",
            now_ms=now_ms,
            watchdog_payload=watchdog_payload,
            disabled_monitors=disabled_monitors,
        ))
    elif v02c_resolver_disabled:
        components.append(_build_paused_pipeline_component(
            name="resolver_v02c",
            label="v0.2c resolver",
            watchdog_key="axis2c_resolver",
            status_path=AXIS2C_RESOLVER_STATUS_JSON,
            now_ms=now_ms,
        ))

    v03_runner_status = V03_MULTILANE_DIR / "runner_status.json"
    v03_resolver_status = V03_MULTILANE_DIR / "resolver_supervisor_status.json"
    v03_runner_present = (
        v03_runner_status.exists()
        or _component_process_running("runner_v03")[0]
    )
    v03_runner_disabled = "v03_multilane_runner" in disabled_monitors
    if v03_runner_present:
        components.append(_build_pipeline_component(
            name="runner_v03",
            label="v0.3 multilane runner",
            status_path=v03_runner_status,
            green_s=PIPELINE_HEALTH_RUNNER_GREEN_S,
            yellow_s=PIPELINE_HEALTH_RUNNER_YELLOW_S,
            process_key="runner_v03",
            now_ms=now_ms,
            watchdog_payload=watchdog_payload,
            disabled_monitors=disabled_monitors,
        ))
    elif v03_runner_disabled:
        components.append(_build_paused_pipeline_component(
            name="runner_v03",
            label="v0.3 multilane runner",
            watchdog_key="v03_multilane_runner",
            status_path=v03_runner_status,
            now_ms=now_ms,
        ))

    v03_resolver_present = (
        v03_resolver_status.exists()
        or _component_process_running("resolver_v03")[0]
    )
    v03_resolver_disabled = "v03_multilane_resolver" in disabled_monitors
    if v03_resolver_present:
        components.append(_build_pipeline_component(
            name="resolver_v03",
            label="v0.3 multilane resolver",
            status_path=v03_resolver_status,
            green_s=PIPELINE_HEALTH_RESOLVER_GREEN_S,
            yellow_s=PIPELINE_HEALTH_RESOLVER_YELLOW_S,
            process_key="resolver_v03",
            now_ms=now_ms,
            watchdog_payload=watchdog_payload,
            disabled_monitors=disabled_monitors,
        ))
    elif v03_resolver_disabled:
        components.append(_build_paused_pipeline_component(
            name="resolver_v03",
            label="v0.3 multilane resolver",
            watchdog_key="v03_multilane_resolver",
            status_path=v03_resolver_status,
            now_ms=now_ms,
        ))

    components.append(_build_pipeline_component(
        name="axis2_resolver",
        label="Resolver",
        status_path=AXIS2_RESOLVER_STATUS_JSON,
        green_s=PIPELINE_HEALTH_RESOLVER_GREEN_S,
        yellow_s=PIPELINE_HEALTH_RESOLVER_YELLOW_S,
        process_key="resolver",
        now_ms=now_ms,
        watchdog_payload=watchdog_payload,
        disabled_monitors=disabled_monitors,
    ))

    # Watchdog — only surface if status JSON present OR process running.
    watchdog_status_present = WATCHDOG_STATUS_JSON.exists()
    watchdog_proc_running, _ = _component_process_running("watchdog")
    watchdog_present = watchdog_status_present or watchdog_proc_running
    if watchdog_present:
        components.append(_build_pipeline_component(
            name="watchdog",
            label="Watchdog",
            status_path=WATCHDOG_STATUS_JSON,
            green_s=PIPELINE_HEALTH_WATCHDOG_GREEN_S,
            yellow_s=PIPELINE_HEALTH_WATCHDOG_YELLOW_S,
            process_key="watchdog",
            now_ms=now_ms,
            watchdog_payload=watchdog_payload,
            disabled_monitors=disabled_monitors,
        ))

    # Data-flow stats — file mtimes + tail rows-per-hour.
    src_meta = _safe_file_meta(AXIS2_SOURCE_JSONL, now_ms=now_ms)
    pred_meta_v02 = _safe_file_meta(AXIS2_PREDICTIONS_JSONL, now_ms=now_ms)
    pred_meta_v02b = _safe_file_meta(AXIS2B_PREDICTIONS_JSONL, now_ms=now_ms)
    pred_meta_v02c = _safe_file_meta(AXIS2C_PREDICTIONS_JSONL, now_ms=now_ms)

    src_rph = _rows_per_hour_cached(AXIS2_SOURCE_JSONL, now_ms=now_ms)
    v02_rph = _rows_per_hour_cached(AXIS2_PREDICTIONS_JSONL, now_ms=now_ms)
    v02b_rph: dict[str, Any] | None = None
    if v02b_present:
        v02b_rph = _rows_per_hour_cached(AXIS2B_PREDICTIONS_JSONL, now_ms=now_ms)
    v02c_rph: dict[str, Any] | None = None
    if v02c_present:
        v02c_rph = _rows_per_hour_cached(AXIS2C_PREDICTIONS_JSONL, now_ms=now_ms)

    data_flow = {
        "last_source_row_ms": src_rph.get("last_row_ms") or src_meta.get("mtime_ms"),
        "last_source_row_age_s": (
            src_rph.get("last_row_age_s")
            if src_rph.get("last_row_age_s") is not None
            else src_meta.get("age_s")
        ),
        "last_prediction_ms_v02": (
            v02_rph.get("last_row_ms") or pred_meta_v02.get("mtime_ms")
        ),
        "last_prediction_age_s_v02": (
            v02_rph.get("last_row_age_s")
            if v02_rph.get("last_row_age_s") is not None
            else pred_meta_v02.get("age_s")
        ),
        "last_prediction_ms_v02b": (
            (v02b_rph.get("last_row_ms") if v02b_rph else None)
            or pred_meta_v02b.get("mtime_ms")
        ),
        "last_prediction_age_s_v02b": (
            (v02b_rph.get("last_row_age_s") if v02b_rph else None)
            if v02b_rph is not None and v02b_rph.get("last_row_age_s") is not None
            else (pred_meta_v02b.get("age_s") if v02b_present else None)
        ),
        "last_prediction_ms_v02c": (
            (v02c_rph.get("last_row_ms") if v02c_rph else None)
            or pred_meta_v02c.get("mtime_ms")
        ),
        "last_prediction_age_s_v02c": (
            (v02c_rph.get("last_row_age_s") if v02c_rph else None)
            if v02c_rph is not None and v02c_rph.get("last_row_age_s") is not None
            else (pred_meta_v02c.get("age_s") if v02c_present else None)
        ),
        "source_rows_per_hour": float(src_rph.get("count") or 0),
        "predictions_per_hour_v02": float(v02_rph.get("count") or 0),
        "predictions_per_hour_v02b": (
            float(v02b_rph.get("count") or 0) if v02b_rph else None
        ),
        "predictions_per_hour_v02c": (
            float(v02c_rph.get("count") or 0) if v02c_rph else None
        ),
    }

    active_blocker = _select_active_blocker(components)

    return {
        "schema_version": "v1",
        "now_ms": now_ms,
        "now_utc": _iso_utc(now_ms),
        "components": components,
        "data_flow": data_flow,
        "active_blocker": active_blocker,
        "v02b_present": v02b_present,
        "v02c_present": v02c_present,
        "watchdog_present": watchdog_present,
        # True iff the watchdog status JSON existed AND parsed cleanly when
        # this payload was built.  When False, components do NOT include
        # ``watchdog_state`` overlays and the operator should treat the
        # heartbeat-based status as primary.
        "watchdog_overlay_applied": watchdog_payload is not None,
        # Operator-paused monitor names (echoed verbatim from the watchdog
        # status JSON's `disabled_monitors` field).  Empty list when the
        # watchdog is missing the field or has no pauses.  Dashboard JS
        # reads this to render explicit "PAUSED" badges.
        "disabled_monitors": disabled_monitors,
        "files": {
            "source_jsonl": src_meta,
            "predictions_v02_jsonl": pred_meta_v02,
            "predictions_v02b_jsonl": pred_meta_v02b,
            "predictions_v02c_jsonl": pred_meta_v02c,
            "watchdog_status_json": _safe_file_meta(
                WATCHDOG_STATUS_JSON, now_ms=now_ms
            ),
        },
    }


def _alpha_metrics_for_variant_compare(
    payload: dict[str, Any], *, variant: str, predictions_path: str
) -> dict[str, Any]:
    """Flatten an axis-2 / axis-2b payload into the variant-compare shape.

    The schema is intentionally flat (no nested cohorts) so the dashboard
    table renders without further client-side reshaping. Numbers are pulled
    from `cohorts.true_forward` (the cohort that drives status-grading);
    `n_total` / `n_resolved` / `n_open` come from `contamination_summary`.
    """
    alpha = payload.get("alpha") or {}
    cohorts = alpha.get("cohorts") or {}
    tf = cohorts.get("true_forward") or {}
    contam = alpha.get("contamination_summary") or {}
    invariants = alpha.get("invariants") or {}
    failures = list(invariants.get("failures") or [])

    n_total = int(contam.get("n_total_predictions") or 0)
    n_resolved = int(tf.get("n_resolved") or contam.get("n_resolved") or 0)
    n_open = max(0, n_total - int(contam.get("n_resolved") or 0))
    win_rate = float(tf.get("win_rate") or 0.0)
    wins = int(round(win_rate * n_resolved)) if n_resolved else 0
    losses = max(0, n_resolved - wins)
    return {
        "variant": variant,
        "present": True,
        "predictions_path": predictions_path,
        "status_label": alpha.get("status"),
        "n_total": n_total,
        "n_resolved": n_resolved,
        "n_open": n_open,
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 4),
        "net_pnl": round(float(tf.get("net_pnl") or 0.0), 4),
        "gross_pnl": round(float(tf.get("gross_pnl") or 0.0), 4),
        "avg_net_per_trade": round(float(tf.get("net_pnl_per_trade") or 0.0), 4),
        "max_drawdown": round(float(tf.get("max_drawdown") or 0.0), 4),
        "n_eff": round(float(tf.get("n_eff") or 0.0), 4),
        "true_forward_share": round(
            float(contam.get("share_true_forward") or 0.0), 4
        ),
        "invariant_failures": len(failures),
        "invariant_failure_messages": failures[:8],  # cap so payload stays small
        "rolling_consistency_20": round(
            float(tf.get("rolling_consistency_20") or 0.0), 4
        ),
        "cs_lower": tf.get("cs_lower"),
        "cs_upper": tf.get("cs_upper"),
        "filter_acceptance_rate": None,  # filled in by caller for v0.2b only
    }


def _v02b_filter_acceptance_rate() -> float | None:
    """Compute v0.2b filter acceptance rate from the runner status JSON.

    Reads `rows_accepted` and `source_rows_seen` (less pre-cutoff rejects).
    Returns None when status JSON is missing or numerator/denominator are
    unusable.
    """
    raw = _safe_read_json(AXIS2B_RUNNER_STATUS_JSON)
    if not isinstance(raw, dict):
        return None
    accepted = raw.get("rows_accepted")
    seen = raw.get("source_rows_seen")
    pre_cutoff = raw.get("rows_rejected_pre_cutoff") or 0
    if not isinstance(accepted, (int, float)) or not isinstance(seen, (int, float)):
        return None
    eligible = float(seen) - float(pre_cutoff or 0)
    if eligible <= 0:
        return None
    rate = float(accepted) / eligible
    if rate < 0:
        return 0.0
    if rate > 1:
        return 1.0
    return round(rate, 4)


def _build_variant_compare_payload() -> dict[str, Any]:
    """v0.2 baseline vs v0.2b conviction-filter side-by-side comparison.

    Reuses the FROZEN evaluator math:
      - v0.2 metrics ⇐ `_build_shadow_alpha_axis2_payload()`
      - v0.2b metrics ⇐ `_build_shadow_alpha_axis2b_payload()`

    Each variant is computed independently from its own predictions /
    resolutions; numbers are NEVER blended cross-variant.

    When the v0.2b predictions file is absent or empty, the v02b block
    returns `present=false` and omits metric keys (per task spec — "do not
    fabricate zeros"). A surfaced `error` key on either side indicates an
    InvariantError or runtime exception during evaluator dispatch.
    """
    now_ms = int(time.time() * 1000)

    # v0.2 — always computed.
    v02_block: dict[str, Any]
    try:
        v02_payload = _build_shadow_alpha_axis2_payload()
        v02_block = _alpha_metrics_for_variant_compare(
            v02_payload,
            variant="axis2",
            predictions_path=str(AXIS2_PREDICTIONS_JSONL),
        )
        if v02_payload.get("alpha", {}).get("status") == "ERROR":
            v02_block["error"] = (
                v02_payload.get("alpha", {}).get("error_message")
                or "InvariantError"
            )
            v02_block["error_code"] = (
                v02_payload.get("alpha", {}).get("error_code")
            )
    except Exception as exc:  # defensive — never let compare crash dashboard
        v02_block = {
            "variant": "axis2",
            "present": True,
            "predictions_path": str(AXIS2_PREDICTIONS_JSONL),
            "error": f"{type(exc).__name__}: {exc}",
        }

    # v0.2b — only computed when predictions present.
    v02b_block: dict[str, Any]
    if _axis2b_predictions_empty_or_missing():
        v02b_block = {
            "variant": "axis2b",
            "present": False,
            "predictions_path": str(AXIS2B_PREDICTIONS_JSONL),
        }
    else:
        try:
            v02b_payload = _build_shadow_alpha_axis2b_payload()
            v02b_block = _alpha_metrics_for_variant_compare(
                v02b_payload,
                variant="axis2b",
                predictions_path=str(AXIS2B_PREDICTIONS_JSONL),
            )
            v02b_block["filter_acceptance_rate"] = _v02b_filter_acceptance_rate()
            if v02b_payload.get("alpha", {}).get("status") == "ERROR":
                v02b_block["error"] = (
                    v02b_payload.get("alpha", {}).get("error_message")
                    or "InvariantError"
                )
                v02b_block["error_code"] = (
                    v02b_payload.get("alpha", {}).get("error_code")
                )
        except Exception as exc:
            v02b_block = {
                "variant": "axis2b",
                "present": True,
                "predictions_path": str(AXIS2B_PREDICTIONS_JSONL),
                "error": f"{type(exc).__name__}: {exc}",
            }

    return {
        "schema_version": "v1",
        "now_ms": now_ms,
        "now_utc": _iso_utc(now_ms),
        "v02": v02_block,
        "v02b": v02b_block,
    }


def _build_evidence_ledger_payload() -> dict[str, Any]:
    """Decision-safe evidence ledger for the operator dashboard.

    This endpoint is intentionally separate from `/api/wave2_variant_compare`.
    The compare endpoint reports current-file process metrics; this endpoint
    reports decision evidence buckets and conservative alpha labels:
    contaminated archive, clean-prefix salvage, fresh post-cleanup v0.2,
    v0.2b hypothesis archive, and fresh v0.2b.
    """
    now_ms = int(time.time() * 1000)
    try:
        payload = compute_evidence_buckets(
            snapshot_dir=AXIS2_EVIDENCE_SNAPSHOT_DIR,
            data_dir=DATA_DIR,
            quarantine_manifest_path=AXIS2_QUARANTINE_MANIFEST_JSON,
        )
    except SnapshotMissingError as exc:
        return {
            "schema_version": "v1",
            "status": "ERROR",
            "error_code": "SnapshotMissingError",
            "error": str(exc),
            "now_ms": now_ms,
            "now_utc": _iso_utc(now_ms),
            "buckets": [],
            "raw_mutation_observed": None,
            "raw_mutation_evidence": [],
            "operator_message": (
                "Evidence ledger unavailable. Do not use dashboard alpha "
                "numbers for decisions until the immutable snapshot is present."
            ),
        }
    except Exception as exc:  # defensive: dashboard must fail visibly
        return {
            "schema_version": "v1",
            "status": "ERROR",
            "error_code": type(exc).__name__,
            "error": str(exc),
            "now_ms": now_ms,
            "now_utc": _iso_utc(now_ms),
            "buckets": [],
            "raw_mutation_observed": None,
            "raw_mutation_evidence": [],
            "operator_message": (
                "Evidence ledger failed. Do not use dashboard alpha numbers "
                "for decisions until this endpoint is healthy."
            ),
        }

    payload = dict(payload)
    payload["schema_version"] = "v1"
    payload["status"] = "OK"
    payload["now_ms"] = now_ms
    payload["now_utc"] = _iso_utc(now_ms)
    labels = {b.get("alpha_label") for b in payload.get("buckets", [])}
    payload["decision_grade_alpha_present"] = "DECISION_GRADE_ALPHA" in labels
    payload["operator_message"] = (
        "NO_DECISION_GRADE_ALPHA"
        if not payload["decision_grade_alpha_present"]
        else "REVIEW_REQUIRED_DECISION_GRADE_ALPHA_PRESENT"
    )
    return payload


@app.get("/api/wave2_pipeline_health")
def api_wave2_pipeline_health() -> JSONResponse:
    """Pipeline health for the Wave 2 Shadow Alpha card.

    Reads each component's status JSON, classifies green/yellow/red/gray
    per the heartbeat-age thresholds, surfaces `active_blocker` plain-
    English text, and reports rows-per-hour throughput on the source +
    predictions files. Cached 5 s.
    """
    return JSONResponse(
        _cached(
            "wave2_pipeline_health",
            PIPELINE_HEALTH_PAYLOAD_TTL_S,
            _build_pipeline_health_payload,
        )
    )


@app.get("/api/wave2_variant_compare")
def api_wave2_variant_compare() -> JSONResponse:
    """v0.2 baseline vs v0.2b conviction filter — side-by-side metrics.

    Reuses the v0.2 evaluator math via `_build_shadow_alpha_axis2_payload`
    / `_build_shadow_alpha_axis2b_payload`. Each variant's metrics are
    computed independently from its own files; numbers are never blended.
    When v0.2b predictions are missing/empty, the `v02b` block returns
    `present=false` and omits metric keys. Cached 5 s.
    """
    return JSONResponse(
        _cached(
            "wave2_variant_compare",
            VARIANT_COMPARE_TTL_S,
            _build_variant_compare_payload,
        )
    )


@app.get("/api/evidence_ledger")
def api_evidence_ledger() -> JSONResponse:
    """Decision-safe Wave 2 evidence ledger.

    This is the operator-facing truth source for "is alpha decision-grade?"
    It must not be replaced by `/api/wave2_variant_compare`, which is a
    current-file process comparison and can include contaminated/provenance-
    tainted metrics.
    """
    return JSONResponse(
        _cached(
            "evidence_ledger",
            EVIDENCE_LEDGER_TTL_S,
            _build_evidence_ledger_payload,
        )
    )


@app.get("/api/wave2_evidence_ledger")
def api_wave2_evidence_ledger() -> JSONResponse:
    """Alias for `/api/evidence_ledger` for discoverability."""
    return api_evidence_ledger()


@app.get("/api/wave2_multilane_v03")
def api_wave2_multilane_v03() -> JSONResponse:
    return JSONResponse(
        _cached(
            "wave2_multilane_v03",
            5.0,
            _wave2_multilane_v03_payload,
        )
    )


@app.get("/api/wave2_inverse_v04")
def api_wave2_inverse_v04() -> JSONResponse:
    return JSONResponse(
        _cached(
            "wave2_inverse_v04",
            5.0,
            _wave2_inverse_v04_payload,
        )
    )


# ===========================================================================
# End of Wave 2 pipeline-health + variant-compare additive section.
# ===========================================================================


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Polybot Dashboard V2")
    parser.add_argument("--port", type=int, default=8052)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
