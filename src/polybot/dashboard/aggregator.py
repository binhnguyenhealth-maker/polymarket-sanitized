"""Dashboard aggregator — single source of truth for every metric shown on the dashboard.

Each aggregator function returns a fully-formed payload for one tab. Widgets on
that tab read from this payload only; no widget computes its own aggregate.
This is the architectural fix for the "two widgets disagree on PnL" bug.

T1 cutover (2026-04-20T00:35:00Z): the recorder, engine, and strategy_sim were
aligned to v2 canonical window semantics at commit 0c76e49. All journal rows
with resolution_ts_ms < T1_CUTOVER_MS are diagnostic-only and should never be
mixed with post-cutover rows for decision-grade purposes.
"""
from __future__ import annotations
import json
import logging
import random
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Wave 2 Day-4 default journal path for non-crypto observations. Handled
# gracefully when the file does not exist (Day 1-4 reality — first rows land
# Day 5 per the Wave 2 spec §7).
NONCRYPTO_OBSERVATIONS_PATH = Path("data/noncrypto_observations.jsonl")

# Cutover timestamp: 2026-04-20T00:35:00 UTC. Journal rows resolved after this
# moment are the post-T1-fix cohort; earlier rows are tainted by the bug at
# commit 0c76e49's parent (pre-fix resolution semantics).
T1_CUTOVER_MS = int(datetime(2026, 4, 20, 0, 35, 0, tzinfo=timezone.utc).timestamp() * 1000)

# E6 lock timestamp: 2026-04-21T16:53:07 UTC (commit 39f490b). Trades resolved
# after this moment used the direction-split _MOMENTUM_ACC_TABLE. The E6
# holdout gate wants n>=100 post-lock BUY_NO bucketed fills before eval.
E6_LOCK_MS = int(datetime(2026, 4, 21, 16, 53, 7, tzinfo=timezone.utc).timestamp() * 1000)

# Statistical-power floor for decision-grade studies (CLAUDE.md §Simons-First).
FRESH_N_TARGET = 500

# E6 holdout gate: n>=100 post-lock BUY_NO bucketed trades triggers evaluation.
E6_HOLDOUT_N_TARGET = 100

# Path to the canonical v2 windows parquet — used by the residual-drift monitor.
V2_WINDOWS_PATH = Path("data/backtest_v2/binance_windows.parquet")


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# Cached v2 window-id -> resolution map. Populated once per process; requires a
# dashboard restart if the parquet is regenerated.
_V2_RESOLUTION_CACHE: dict[str, str] | None = None


def _v2_resolution_map() -> dict[str, str]:
    """Return a cached {window_id: resolution} map from the v2 parquet.

    Called from aggregate_health to compute the T1 residual-drift monitor
    without re-reading the parquet on every request. If load fails (missing
    file, pyarrow unavailable), returns an empty dict — monitor then reports
    "map unavailable" and all journal rows flag as orphan.
    """
    global _V2_RESOLUTION_CACHE
    if _V2_RESOLUTION_CACHE is None:
        try:
            import pyarrow.parquet as pq
            if V2_WINDOWS_PATH.exists():
                table = pq.read_table(str(V2_WINDOWS_PATH), columns=["window_id", "resolution"])
                _V2_RESOLUTION_CACHE = dict(zip(
                    table.column("window_id").to_pylist(),
                    table.column("resolution").to_pylist(),
                ))
            else:
                _V2_RESOLUTION_CACHE = {}
        except Exception:
            _V2_RESOLUTION_CACHE = {}
    return _V2_RESOLUTION_CACHE


def _empty_performance() -> dict[str, Any]:
    return {
        "window_start_ms": 0, "window_end_ms": 0,
        "today_pnl": 0.0, "today_resolved_n": 0, "today_wins": 0, "today_wr": 0.0,
        "per_asset": [], "per_lane": [],
        "oca_pnl": 0.0, "oca_resolved_n": 0, "oca_wins": 0, "oca_wr": 0.0,
        "strict_pnl": 0.0, "strict_resolved_n": 0, "strict_wins": 0, "strict_wr": 0.0,
        "trade_tape": [], "cumulative": [],
        "t1_cutover_ms": T1_CUTOVER_MS,
        "post_t1_pnl": 0.0, "post_t1_resolved_n": 0,
        "post_t1_wins": 0, "post_t1_wr": 0.0,
    }


def aggregate_performance(jsonl_path: Path, *, window_start_ms: int, window_end_ms: int) -> dict[str, Any]:
    """Single-pass aggregator for the Performance tab.

    Every widget on that tab reads from this payload only. Two widgets cannot
    disagree because there is only one number per fact.

    Dedupe rule: one resolved row per slug (latest resolution_ts_ms wins).
    """
    path = Path(jsonl_path)
    if not path.exists():
        return _empty_performance()

    resolves_by_slug: dict[str, dict[str, Any]] = {}
    with path.open() as f:
        for line in f:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("event") != "resolve":
                continue
            o = ev.get("order") or {}
            ts = o.get("resolution_ts_ms") or 0
            if ts < window_start_ms or ts >= window_end_ms:
                continue
            slug = o.get("slug")
            if not slug:
                continue
            prev = resolves_by_slug.get(slug)
            if prev is None or ts > (prev.get("resolution_ts_ms") or 0):
                resolves_by_slug[slug] = o

    orders = list(resolves_by_slug.values())

    total_pnl = sum(_safe_float(o.get("pnl")) for o in orders)
    wins = sum(1 for o in orders if _safe_float(o.get("pnl")) > 0)
    n = len(orders)

    # Per-asset breakdown
    by_asset: dict[str, list[dict]] = defaultdict(list)
    for o in orders:
        by_asset[o.get("asset") or "?"].append(o)
    per_asset = []
    for asset, items in sorted(by_asset.items()):
        a_pnl = sum(_safe_float(o.get("pnl")) for o in items)
        a_wins = sum(1 for o in items if _safe_float(o.get("pnl")) > 0)
        a_fills = [_safe_float(o.get("fill_price")) for o in items if o.get("fill_price") is not None]
        a_edges = [_safe_float(o.get("signal_edge")) for o in items if o.get("signal_edge") is not None]
        per_asset.append({
            "asset": asset,
            "n": len(items),
            "wins": a_wins,
            "wr": (a_wins / len(items)) if items else 0.0,
            "pnl": round(a_pnl, 2),
            "avg_fill": round(sum(a_fills) / len(a_fills), 4) if a_fills else None,
            "avg_edge": round(sum(a_edges) / len(a_edges), 4) if a_edges else None,
        })

    # Per-lane breakdown (using fill_mode as proxy; real lane_id lookup is a follow-up)
    by_lane: dict[str, list[dict]] = defaultdict(list)
    for o in orders:
        by_lane[o.get("fill_mode") or "?"].append(o)
    per_lane = []
    for lane, items in sorted(by_lane.items()):
        l_pnl = sum(_safe_float(o.get("pnl")) for o in items)
        l_wins = sum(1 for o in items if _safe_float(o.get("pnl")) > 0)
        per_lane.append({
            "lane": lane,
            "n": len(items),
            "wins": l_wins,
            "wr": (l_wins / len(items)) if items else 0.0,
            "pnl": round(l_pnl, 2),
        })

    # OCA cohort
    oca = [o for o in orders if o.get("oca_group_id")]
    oca_pnl = sum(_safe_float(o.get("pnl")) for o in oca)
    oca_wins = sum(1 for o in oca if _safe_float(o.get("pnl")) > 0)

    # Strict cohort (edge >= 0.20, spread <= 3c)
    strict = [
        o for o in orders
        if _safe_float(o.get("signal_edge")) >= 0.20
        and _safe_float(o.get("spread_cents_at_fill") or o.get("spread_cents_at_create") or 99) <= 3.0
    ]
    strict_pnl = sum(_safe_float(o.get("pnl")) for o in strict)
    strict_wins = sum(1 for o in strict if _safe_float(o.get("pnl")) > 0)

    # Trade tape: last 30 resolves sorted by resolution_ts_ms desc, already deduped by slug
    tape_orders = sorted(orders, key=lambda o: o.get("resolution_ts_ms") or 0, reverse=True)[:30]
    trade_tape = [
        {
            "ts_ms": o.get("resolution_ts_ms"),
            "slug": o.get("slug"),
            "asset": o.get("asset"),
            "duration_minutes": o.get("duration_minutes"),
            "direction": o.get("direction"),
            "fill_price": o.get("fill_price"),
            "fill_mode": o.get("fill_mode"),
            "signal_edge_c": round(_safe_float(o.get("signal_edge")) * 100, 1),
            "spread_c": o.get("spread_cents_at_fill") or o.get("spread_cents_at_create"),
            "pnl": o.get("pnl"),
            "pnl_per_share": o.get("pnl_per_share"),
            "is_oca": bool(o.get("oca_group_id")),
        }
        for o in tape_orders
    ]

    # Cumulative curve: sorted by resolution_ts_ms asc, running sum of pnl
    curve_orders = sorted(orders, key=lambda o: o.get("resolution_ts_ms") or 0)
    cum = 0.0
    cumulative = []
    for o in curve_orders:
        cum += _safe_float(o.get("pnl"))
        cumulative.append({"ts_ms": o.get("resolution_ts_ms"), "cum_pnl": round(cum, 2)})

    # Post-T1-cutover cohort (the only journal rows that are decision-grade per
    # CLAUDE.md doctrine post-2026-04-20T00:35Z). Computed over the same
    # deduped `orders` set so window_start/end still bound the query.
    post_t1_orders = [o for o in orders if (o.get("resolution_ts_ms") or 0) >= T1_CUTOVER_MS]
    post_t1_pnl = sum(_safe_float(o.get("pnl")) for o in post_t1_orders)
    post_t1_wins = sum(1 for o in post_t1_orders if _safe_float(o.get("pnl")) > 0)
    post_t1_n = len(post_t1_orders)

    return {
        "window_start_ms": window_start_ms,
        "window_end_ms": window_end_ms,
        "today_pnl": round(total_pnl, 2),
        "today_resolved_n": n,
        "today_wins": wins,
        "today_wr": (wins / n) if n else 0.0,
        "per_asset": per_asset,
        "per_lane": per_lane,
        "oca_pnl": round(oca_pnl, 2),
        "oca_resolved_n": len(oca),
        "oca_wins": oca_wins,
        "oca_wr": (oca_wins / len(oca)) if oca else 0.0,
        "strict_pnl": round(strict_pnl, 2),
        "strict_resolved_n": len(strict),
        "strict_wins": strict_wins,
        "strict_wr": (strict_wins / len(strict)) if strict else 0.0,
        "trade_tape": trade_tape,
        "cumulative": cumulative,
        # Post-T1-fix cohort stats — for the dashboard's "since T1 fix" card
        # and for anything that needs a decision-grade slice.
        "t1_cutover_ms": T1_CUTOVER_MS,
        "post_t1_pnl": round(post_t1_pnl, 2),
        "post_t1_resolved_n": post_t1_n,
        "post_t1_wins": post_t1_wins,
        "post_t1_wr": (post_t1_wins / post_t1_n) if post_t1_n else 0.0,
    }


def _pgrep_count(pattern: str) -> int:
    """Count processes matching pattern. Returns 0 on any error."""
    try:
        r = subprocess.run(
            ["pgrep", "-fa", pattern],
            capture_output=True, text=True, timeout=2,
        )
        return len([l for l in r.stdout.splitlines() if l.strip()])
    except Exception:
        return 0


def aggregate_health(*, jsonl_path: Path, recorder_log: Path, now_ms: int,
                     pgrep_fn: Callable[[str], int] = _pgrep_count) -> dict[str, Any]:
    """Snapshot of pipeline health. Single pass over the JSONL for freshness info."""
    last_fill_ms: int | None = None
    last_resolve_ms: int | None = None
    resolve_count_last_hour = 0
    hour_ago_ms = now_ms - 3_600_000

    # Post-T1-cutover resolve tracking — for the n≥500 countdown widget and the
    # residual-drift monitor (CLAUDE.md "dashboard is source of truth" rule).
    post_t1_resolve_count = 0
    post_t1_resolves_by_slug: dict[str, dict[str, Any]] = {}

    path = Path(jsonl_path)
    if path.exists():
        with path.open() as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                et = ev.get("event")
                o = ev.get("order") or {}
                if et == "fill":
                    ts = o.get("fill_ts_ms") or 0
                    if ts and (last_fill_ms is None or ts > last_fill_ms):
                        last_fill_ms = ts
                elif et == "resolve":
                    ts = o.get("resolution_ts_ms") or 0
                    if ts and (last_resolve_ms is None or ts > last_resolve_ms):
                        last_resolve_ms = ts
                    if ts >= hour_ago_ms:
                        resolve_count_last_hour += 1
                    if ts >= T1_CUTOVER_MS:
                        post_t1_resolve_count += 1
                        slug = o.get("slug")
                        if slug:
                            # Dedupe by slug (latest resolve wins). Keep the minimal
                            # fields the residual monitor needs.
                            prev = post_t1_resolves_by_slug.get(slug)
                            if prev is None or ts > (prev.get("resolution_ts_ms") or 0):
                                post_t1_resolves_by_slug[slug] = {
                                    "slug": slug,
                                    "resolution": o.get("resolution"),
                                    "resolution_ts_ms": ts,
                                }

    # Tail the recorder log for recent warnings
    recent_warnings: list[str] = []
    log_last_write_ms: int | None = None
    log_path = Path(recorder_log)
    if log_path.exists():
        try:
            st = log_path.stat()
            log_last_write_ms = int(st.st_mtime * 1000)
            tail_bytes = min(65536, st.st_size)
            with log_path.open("rb") as f:
                f.seek(-tail_bytes, 2)
                tail = f.read().decode("utf-8", errors="ignore").splitlines()
            for line in reversed(tail):
                if " WARNING " in line or " ERROR " in line or " CRITICAL " in line:
                    recent_warnings.append(line)
                    if len(recent_warnings) >= 10:
                        break
        except Exception:
            pass

    last_fill_age_s = (now_ms - last_fill_ms) / 1000.0 if last_fill_ms else None
    last_resolve_age_s = (now_ms - last_resolve_ms) / 1000.0 if last_resolve_ms else None
    heartbeat_age_s = (now_ms - log_last_write_ms) / 1000.0 if log_last_write_ms else None

    # Research-data coverage: inspect the backtest_v2 parquets so the dashboard
    # reflects what historical data is available (per CLAUDE.md "dashboard is
    # the source of truth" rule).
    research_data = _research_data_coverage()

    # n≥500 countdown: linear extrapolation from observed rate since cutover.
    ms_since_cutover = max(0, now_ms - T1_CUTOVER_MS)
    hours_since_cutover = ms_since_cutover / 3_600_000.0
    rate_per_hour = (post_t1_resolve_count / hours_since_cutover) if hours_since_cutover > 0 else 0.0
    remaining_to_target = max(0, FRESH_N_TARGET - post_t1_resolve_count)
    eta_hours = (remaining_to_target / rate_per_hour) if rate_per_hour > 0 else None
    eta_ms = int(now_ms + eta_hours * 3_600_000) if eta_hours is not None else None

    # Residual-drift monitor: for each unique post-cutover resolve (deduped by
    # slug), look up the v2 canonical resolution and compare. Target: 0
    # mismatches. This is the live equivalent of
    # results/t1_residual_monitor_2026-04-20.md.
    v2_map = _v2_resolution_map()
    rm_matched = 0
    rm_mismatched = 0
    rm_orphan = 0
    rm_unknown_in_journal = 0
    rm_mismatch_samples: list[dict[str, Any]] = []
    for slug, row in post_t1_resolves_by_slug.items():
        jr = row.get("resolution")
        v2r = v2_map.get(slug)
        if jr == "UNKNOWN":
            rm_unknown_in_journal += 1
        if v2r is None:
            rm_orphan += 1
            continue
        if jr == v2r:
            rm_matched += 1
        else:
            rm_mismatched += 1
            if len(rm_mismatch_samples) < 10:
                rm_mismatch_samples.append({
                    "slug": slug,
                    "journal_resolution": jr,
                    "v2_resolution": v2r,
                    "resolution_ts_ms": row.get("resolution_ts_ms"),
                })

    return {
        "now_ms": now_ms,
        "recorder_procs": pgrep_fn("research-capture"),
        "dashboard_procs": pgrep_fn("btc5m_dashboard"),
        "last_fill_ms": last_fill_ms,
        "last_fill_age_s": last_fill_age_s,
        "last_resolve_ms": last_resolve_ms,
        "last_resolve_age_s": last_resolve_age_s,
        "heartbeat_age_s": heartbeat_age_s,
        "resolves_last_hour": resolve_count_last_hour,
        "recent_warnings": recent_warnings,
        "research_data": research_data,
        # n≥500 countdown (CLAUDE.md Simons-First statistical-power floor)
        "t1_cutover_ms": T1_CUTOVER_MS,
        "post_t1_resolve_count": post_t1_resolve_count,
        "fresh_n_target": FRESH_N_TARGET,
        "post_t1_progress_pct": round(
            100.0 * min(1.0, post_t1_resolve_count / FRESH_N_TARGET), 1
        ),
        "post_t1_rate_per_hour": round(rate_per_hour, 2),
        "post_t1_eta_hours": round(eta_hours, 1) if eta_hours is not None else None,
        "post_t1_eta_ms": eta_ms,
        # Residual-drift monitor (Wave 0 Item 10 wired inline)
        "residual_monitor": {
            "matched": rm_matched,
            "mismatched": rm_mismatched,
            "orphan_no_v2_window": rm_orphan,
            "unknown_in_journal": rm_unknown_in_journal,
            "v2_map_loaded": len(v2_map) > 0,
            "mismatch_samples": rm_mismatch_samples,
        },
    }


_BACKTEST_PARQUETS = {
    "binance_klines":  {"path": "data/backtest_v2/binance_klines.parquet",  "ts_col": "open_time_ms"},
    "binance_windows": {"path": "data/backtest_v2/binance_windows.parquet", "ts_col": "window_start_ms"},
    "poly_fills":      {"path": "data/backtest_v2/poly_fills.parquet",      "ts_col": "ts_ms"},
    "derivatives":     {"path": "data/backtest_v2/derivatives.parquet",     "ts_col": "ts_ms"},
    "features":        {"path": "data/backtest_v2/features.parquet",        "ts_col": "window_start_ms"},
}


def _research_data_coverage() -> list[dict[str, Any]]:
    """Inspect each backtest parquet for row count + date range + size.
    Called from aggregate_health; cached inside dashboard route for TTL."""
    out: list[dict[str, Any]] = []
    try:
        import pyarrow.parquet as pq
    except Exception:
        return out
    for name, meta in _BACKTEST_PARQUETS.items():
        entry: dict[str, Any] = {"name": name, "path": meta["path"]}
        p = Path(meta["path"])
        if not p.exists():
            entry.update({"exists": False, "rows": 0, "size_mb": 0.0,
                          "min_ts_ms": None, "max_ts_ms": None, "span_days": None})
            out.append(entry)
            continue
        try:
            pmeta = pq.read_metadata(str(p))
            rows = pmeta.num_rows
            size_mb = p.stat().st_size / 1024 / 1024
            # Read only the ts column for min/max
            col = meta["ts_col"]
            try:
                table = pq.read_table(str(p), columns=[col])
                ts = table.column(col).to_pylist()
                mn = min(ts) if ts else None
                mx = max(ts) if ts else None
            except Exception:
                mn = mx = None
            span_days = ((mx - mn) / (1000 * 86400)) if (mn and mx) else None
            entry.update({
                "exists": True,
                "rows": rows,
                "size_mb": round(size_mb, 2),
                "min_ts_ms": mn,
                "max_ts_ms": mx,
                "span_days": round(span_days, 1) if span_days is not None else None,
            })
        except Exception as e:
            entry.update({"exists": True, "rows": 0, "size_mb": 0.0,
                          "min_ts_ms": None, "max_ts_ms": None,
                          "span_days": None, "error": str(e)[:120]})
        out.append(entry)
    return out


def aggregate_live(*, jsonl_path: Path, now_ms: int) -> dict[str, Any]:
    """Snapshot of currently-open orders for the Live Decisions tab.

    Open set = orders that have a create event but no terminal event
    (resolve / void / expire).  Fill events update the snapshot but do not close it.
    """
    open_orders: dict[str, dict] = {}

    path = Path(jsonl_path)
    if path.exists():
        with path.open() as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                et = ev.get("event")
                o = ev.get("order") or {}
                oid = o.get("order_id")
                if not oid:
                    continue
                if et == "create":
                    open_orders[oid] = o
                elif et == "fill":
                    if oid in open_orders:
                        open_orders[oid] = o
                elif et in ("resolve", "void", "expire"):
                    open_orders.pop(oid, None)

    opens = list(open_orders.values())
    return {
        "now_ms": now_ms,
        "open_order_count": len(opens),
        "open_orders": opens,
    }


def _bootstrap_ci(values: list[float], iters: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(iters):
        s = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    lo = means[int(0.025 * iters)]
    hi = means[int(0.975 * iters)]
    return (lo, hi)


def aggregate_tripwires(
    *, jsonl_path: Path, predictions: list[dict[str, Any]],
    window_start_ms: int, window_end_ms: int,
) -> list[dict[str, Any]]:
    """For each prediction, pull the matching live cohort and decide whether
    the replay/reality CI has diverged enough to fire a tripwire.

    Prediction dict shape:
        {"name": str, "cohort": "oca" | "strict" | "all",
         "predicted_mean_per_share": float,
         "predicted_ci": [lo, hi],
         "min_n": int  (default 50)}

    Returns one result dict per prediction with fired/overlap/live stats.
    """
    path = Path(jsonl_path)
    resolves_by_slug: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("event") != "resolve":
                    continue
                o = ev.get("order") or {}
                ts = o.get("resolution_ts_ms") or 0
                if ts < window_start_ms or ts >= window_end_ms:
                    continue
                slug = o.get("slug")
                if not slug:
                    continue
                prev = resolves_by_slug.get(slug)
                if prev is None or ts > (prev.get("resolution_ts_ms") or 0):
                    resolves_by_slug[slug] = o

    def _cohort_values(cohort: str) -> list[float]:
        rows = []
        for o in resolves_by_slug.values():
            if cohort == "oca" and not o.get("oca_group_id"):
                continue
            if cohort == "strict":
                if _safe_float(o.get("signal_edge")) < 0.20:
                    continue
                spread = _safe_float(
                    o.get("spread_cents_at_fill") or o.get("spread_cents_at_create") or 99
                )
                if spread > 3.0:
                    continue
            # cohort == "all" → no filter
            pps = o.get("pnl_per_share")
            if isinstance(pps, (int, float)):
                rows.append(float(pps))
        return rows

    out = []
    for pred in predictions:
        values = _cohort_values(pred["cohort"])
        n = len(values)
        min_n = pred.get("min_n", 50)
        pred_lo, pred_hi = pred["predicted_ci"]
        if n < min_n:
            out.append({
                "name": pred["name"],
                "cohort": pred["cohort"],
                "live_n": n,
                "live_mean": None,
                "live_ci": None,
                "predicted_mean": pred["predicted_mean_per_share"],
                "predicted_ci": [pred_lo, pred_hi],
                "overlap": None,
                "fired": False,
                "reason": "n_below_threshold",
            })
            continue
        live_mean = sum(values) / n
        live_lo, live_hi = _bootstrap_ci(values)
        overlap = not (live_hi < pred_lo or live_lo > pred_hi)
        fired = (not overlap) and n >= min_n
        out.append({
            "name": pred["name"],
            "cohort": pred["cohort"],
            "live_n": n,
            "live_mean": round(live_mean, 4),
            "live_ci": [round(live_lo, 4), round(live_hi, 4)],
            "predicted_mean": pred["predicted_mean_per_share"],
            "predicted_ci": [pred_lo, pred_hi],
            "overlap": overlap,
            "fired": fired,
            "reason": "disagrees" if fired else ("overlap" if overlap else "edge_case"),
        })
    return out


# ===========================================================================
# aggregate_noncrypto_observations — Wave 2 Day-4 observation journal summary
# ===========================================================================
#
# Streams `data/noncrypto_observations.jsonl` line-by-line (CLAUDE.md Large
# File Safety rule) and returns the single payload the Health tab renders for
# the "Non-crypto Observations" panel.
#
# Spec references:
# - `Upload/wave2_pivot_implementation_spec_2026-04-22.md` §7 Day 4 / §10a
# - `Upload/wave2_pivot_implementation_spec_v3_addendum_2026-04-22.md` §B.3
#   (throughput buckets by `poll_timestamp_ms` UTC date, mapped from the spec's
#    "written_at" vocabulary).
#
# Schema of the rows this aggregator consumes is documented in
# `src/polybot/research/noncrypto_observation_store.py`.

_PERCENTILE_TARGETS = (50, 90, 99)


def _percentile(sorted_values: list[float], pct: int) -> float | None:
    """Nearest-rank percentile (no interpolation).

    Chosen over numpy.percentile to avoid adding numpy to the dashboard path
    and because dashboard latency tables already report integer-rank p50/90/99
    elsewhere. For 11 values, nearest-rank gives p50=v[5], p90=v[9], p99=v[10]
    — matches the unit-test assertion shape exactly.
    """
    if not sorted_values:
        return None
    n = len(sorted_values)
    # Nearest-rank index. For p50 of n=11 → ceil(0.5 * 11) = 6 → index 5.
    # For p99 of n=11 → ceil(0.99 * 11) = 11 → index 10 (last).
    import math
    idx = max(0, min(n - 1, math.ceil(pct / 100.0 * n) - 1))
    return float(sorted_values[idx])


def _utc_day_from_ms(ms: int | None) -> str | None:
    """Return YYYY-MM-DD UTC for a millisecond epoch, or None if unusable."""
    if not isinstance(ms, (int, float)) or ms <= 0:
        return None
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return None


def _empty_noncrypto_observations() -> dict[str, Any]:
    """Zero-valued payload — returned when the journal is missing or empty.

    Shape matches a populated payload so the frontend never branches on
    presence/absence; it just checks `total_rows == 0` for the "Day 5+" copy.
    """
    return {
        "total_rows": 0,
        "rows_last_7d": 0,
        "resolved_count": 0,
        "pending_count": 0,
        "timeout_count": 0,
        "early_close_count": 0,
        "resolved_per_day": {},
        "resolved_by_day_live": {},
        "uma_latency_s": {"p50": None, "p90": None, "p99": None},
        "fee_source_distribution": {},
        "family_counts": {},
        "last_poll_ms": 0,
    }


def aggregate_noncrypto_observations(
    *,
    journal_path: Path | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Single-pass aggregator for the Wave 2 non-crypto observation journal.

    Args:
        journal_path: JSONL path. Defaults to
            `data/noncrypto_observations.jsonl`. If the file is missing or
            empty, returns a zero-valued payload (required — the journal
            does not exist until Wave 2 Day 5 observations begin landing).
        now_ms: wall-clock epoch ms used to compute the 7-day recency
            window. Defaults to current time; unit tests inject a fixed
            value to avoid midnight-crossing flakes.

    Returns (all keys always present, even when total_rows == 0):
        total_rows: every row in the journal.
        rows_last_7d: rows whose `poll_timestamp_ms` is within 7 * 86400 s
            of `now_ms`.
        resolved_count / pending_count / timeout_count: tallies by
            `uma_status`.
        resolved_per_day: dict[YYYY-MM-DD UTC, int] bucketed by
            `poll_timestamp_ms` (v3 addendum §B.3 "written_at" semantics).
            Only `uma_status == "resolved"` rows contribute. Rows without
            a parseable `poll_timestamp_ms` are silently skipped from
            per-day bucketing (they still count toward total_rows).
        uma_latency_s: {"p50", "p90", "p99"} over `latency_s` for
            `uma_status == "resolved"` rows only. None when no resolved
            rows carry a latency value.
        fee_source_distribution: counts per `fee_source` value. A
            null/missing `fee_source` is bucketed as "unknown" so schema
            drift surfaces visibly.
        family_counts: counts per market `family` (EL / NE / ...).
        last_poll_ms: max `poll_timestamp_ms` across all rows (0 when
            the journal has no valid rows).
    """
    path = journal_path if journal_path is not None else NONCRYPTO_OBSERVATIONS_PATH
    if not path.exists():
        return _empty_noncrypto_observations()
    if now_ms is None:
        now_ms = int(time.time() * 1000)

    total_rows = 0
    rows_last_7d = 0
    resolved_count = 0
    pending_count = 0
    timeout_count = 0
    early_close_count = 0  # resolved rows with latency_s < 0 (early-close)
    last_poll_ms = 0
    resolved_per_day: dict[str, int] = defaultdict(int)
    # Gate-truth metric per user directive 2026-04-22: Day-6/7 kill-test uses
    # `resolved_by_day_live` — live-only daily counts. Backfill rows are
    # one-shot ingestion and do not represent forward capture capability.
    # `resolved_per_day` (all resolved including backfill) is telemetry only.
    resolved_by_day_live: dict[str, int] = defaultdict(int)
    fee_source_distribution: dict[str, int] = defaultdict(int)
    family_counts: dict[str, int] = defaultdict(int)
    # Streaming list of resolved latencies — bounded by n_resolved, not n_rows.
    # On the scale of Wave 2 (thousands of rows, single-day recorder uptime)
    # this stays trivially small. We sort once at the end to derive percentiles.
    # Positive-only: early-close markets (latency_s < 0) are counted separately
    # in early_close_count and NOT mixed into the latency percentile calc.
    resolved_latencies: list[float] = []

    cutoff_7d_ms = now_ms - 7 * 86_400_000

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # CLAUDE.md: log loud, continue. Do not let one corrupt line
                # break the dashboard.
                logger.warning("Skipping corrupt line in %s", path)
                continue

            total_rows += 1

            # Poll timestamp — per-day bucketing, recency window, last-poll.
            poll_ms = row.get("poll_timestamp_ms")
            if isinstance(poll_ms, (int, float)) and poll_ms > 0:
                poll_ms_int = int(poll_ms)
                if poll_ms_int > last_poll_ms:
                    last_poll_ms = poll_ms_int
                if poll_ms_int >= cutoff_7d_ms:
                    rows_last_7d += 1
            else:
                poll_ms_int = None

            # uma_status counts
            status = row.get("uma_status")
            if status == "resolved":
                resolved_count += 1
                latency = row.get("latency_s")
                # Filter to post-endDate latencies only. Early-close markets
                # (closedTime < endDate, e.g., Macron stepped down before
                # the poll deadline) produce negative "latency" — that's
                # lifecycle, not UMA lag. Task 01 measured 27.5% of
                # recently-closed EL markets as early-close; including them
                # contaminates the p50 by pulling it to large negative values.
                # Spec §4b.2 UMA latency gate measures post-endDate time.
                if isinstance(latency, (int, float)) and latency >= 0:
                    resolved_latencies.append(float(latency))
                if isinstance(latency, (int, float)) and latency < 0:
                    early_close_count += 1
                # Per-day bucket by poll_timestamp_ms (v3 addendum §B.3).
                day = _utc_day_from_ms(poll_ms_int)
                if day is not None:
                    resolved_per_day[day] += 1
                    # Gate-truth: only `observation_type == "live"` rows
                    # count toward Day-6/7 kill-test pass/fail per user
                    # directive 2026-04-22. Backfill rows contribute to
                    # `resolved_per_day` (telemetry) but NOT here.
                    if row.get("observation_type") == "live":
                        resolved_by_day_live[day] += 1
            elif status == "pending":
                pending_count += 1
            elif status == "timeout":
                timeout_count += 1

            # fee_source distribution
            fs = row.get("fee_source")
            if not isinstance(fs, str) or not fs:
                fs = "unknown"
            fee_source_distribution[fs] += 1

            # family counts (useful for EL/NE split surfaced in the panel)
            fam = row.get("family")
            if isinstance(fam, str) and fam:
                family_counts[fam] += 1

    # Percentiles on a sorted copy — nearest-rank
    resolved_latencies.sort()
    latency_payload = {
        f"p{p}": _percentile(resolved_latencies, p) for p in _PERCENTILE_TARGETS
    }

    return {
        "total_rows": total_rows,
        "rows_last_7d": rows_last_7d,
        "resolved_count": resolved_count,
        "pending_count": pending_count,
        "timeout_count": timeout_count,
        "early_close_count": early_close_count,
        "resolved_per_day": dict(resolved_per_day),
        # Gate-truth for Day-6/7 kill-test (user directive 2026-04-22).
        # Use this, NOT resolved_count or resolved_per_day, for §4b.1.
        "resolved_by_day_live": dict(resolved_by_day_live),
        "uma_latency_s": latency_payload,
        "fee_source_distribution": dict(fee_source_distribution),
        "family_counts": dict(family_counts),
        "last_poll_ms": last_poll_ms,
    }


# ===========================================================================
# aggregate_fills_progress — the dashboard HERO endpoint
# ===========================================================================
#
# Single-pass walk over the journal, building a per-order state machine so we
# can answer the question the dashboard is centered on: "how many clean trades
# have we logged since T1 cutover, and how fast are we getting to 500?".
#
# Every derived number in the returned dict has its raw inputs also in the
# dict — the dashboard exposes the math so the operator can verify.

def aggregate_fills_progress(
    *,
    jsonl_path: Path,
    cutover_ms: int = T1_CUTOVER_MS,
    target_n: int = FRESH_N_TARGET,
    now_ms: int,
    recent_resolve_limit: int = 15,
) -> dict[str, Any]:
    """Return a comprehensive view of post-cutover journal progress toward
    the `target_n` (500-trade research gate).

    A trade counts as 'clean' if it has a fill event AND a resolve event with
    resolution in {UP, DOWN} AND its resolution_ts_ms is at or after the
    cutover. Each unique slug counts once.
    """
    # Per-order state
    orders: dict[str, dict[str, Any]] = {}

    def _ev_ts_ms(event_dict: dict, order: dict) -> int:
        """Pick the most-representative ts_ms for an event. Events carry a
        top-level `timestamp` occasionally; otherwise fall back to any order-
        level timestamp that reflects the event's wall-clock moment."""
        for cand in (
            event_dict.get("timestamp"),
            order.get("void_ts_ms"),
            order.get("expired_at_ms"),
            order.get("fill_ts_ms"),
            order.get("resolution_ts_ms"),
            order.get("created_at_ms"),
        ):
            if cand:
                try:
                    return int(float(cand))
                except (TypeError, ValueError):
                    pass
        return 0

    with Path(jsonl_path).open() as f:
        for line in f:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            et = ev.get("event")
            o = ev.get("order") or {}
            oid = o.get("order_id")
            if not oid:
                continue
            rec = orders.setdefault(oid, {
                "slug": None, "asset": None, "duration_minutes": None,
                "had_create": False, "had_fill": False, "had_void": False,
                "void_ts_ms": 0,
                "resolution": None, "resolution_ts_ms": 0,
                "px_open": None, "binance_close": None,
                "fill_price": None,
                "fill_ts_ms": 0,
                # For the "last resolves" table — captured from whichever
                # event first carries them (direction/size on create,
                # pnl on resolve).
                "direction": None,
                "size_shares": None,
                "pnl": None,
                "pnl_per_share": None,
            })
            # Capture identity fields whenever they appear.
            for k in ("slug", "asset", "duration_minutes"):
                if rec[k] is None and o.get(k) is not None:
                    rec[k] = o.get(k)
            # Direction + size are set at create time and carried on the
            # same order dict through to resolve. Pick them up the first
            # time they appear.
            if rec["direction"] is None and o.get("direction") is not None:
                rec["direction"] = o.get("direction")
            if rec["size_shares"] is None and o.get("size_shares") is not None:
                rec["size_shares"] = _safe_float(o.get("size_shares"))
            if et == "create":
                rec["had_create"] = True
            elif et == "fill":
                rec["had_fill"] = True
                if rec["fill_price"] is None and o.get("fill_price") is not None:
                    rec["fill_price"] = _safe_float(o.get("fill_price"))
                if o.get("fill_ts_ms"):
                    rec["fill_ts_ms"] = int(o.get("fill_ts_ms"))
            elif et == "void":
                rec["had_void"] = True
                rec["void_ts_ms"] = _ev_ts_ms(ev, o)
            elif et == "resolve":
                rec["resolution"] = o.get("resolution")
                rec["resolution_ts_ms"] = int(o.get("resolution_ts_ms") or 0)
                if rec["px_open"] is None and o.get("px_open") is not None:
                    rec["px_open"] = _safe_float(o.get("px_open"))
                if rec["binance_close"] is None and o.get("binance_close") is not None:
                    rec["binance_close"] = _safe_float(o.get("binance_close"))
                # Resolve event carries the final PnL (computed by the engine).
                if o.get("pnl") is not None:
                    rec["pnl"] = _safe_float(o.get("pnl"))
                if o.get("pnl_per_share") is not None:
                    rec["pnl_per_share"] = _safe_float(o.get("pnl_per_share"))

    # Filter to post-cutover resolves
    post = [r for r in orders.values() if r["resolution_ts_ms"] >= cutover_ms]

    up = [r for r in post if r["resolution"] == "UP"]
    down = [r for r in post if r["resolution"] == "DOWN"]
    unknown = [r for r in post if r["resolution"] == "UNKNOWN"]
    filled = [r for r in post if r["had_fill"]]
    unfilled = [r for r in post if not r["had_fill"]]

    clean = [r for r in post if r["resolution"] in ("UP", "DOWN") and r["had_fill"]]
    clean_slugs = {r["slug"] for r in clean if r["slug"]}
    clean_count = len(clean_slugs)

    # Voided orders — event=void post-cutover (separate from resolve events).
    # Only count voids whose void_ts_ms is at or after cutover; otherwise the
    # metric reflects the entire history (misleading for "post-cutover waste").
    voided_post_cutover = sum(
        1 for r in orders.values()
        if r["had_void"] and r["void_ts_ms"] >= cutover_ms
    )

    # Rate math — since cutover
    elapsed_ms = max(1, now_ms - cutover_ms)
    elapsed_h = elapsed_ms / 3_600_000.0
    rate_since_per_hour = clean_count / elapsed_h if elapsed_h > 0 else 0.0
    rate_since_per_day = rate_since_per_hour * 24.0

    remaining = max(0, target_n - clean_count)
    eta_conservative_ms: int | None = None
    if rate_since_per_hour > 0:
        eta_conservative_ms = int(now_ms + (remaining / rate_since_per_hour) * 3_600_000)

    # Rate math — last 12 hours (recent/realistic)
    last_12h_ms = now_ms - 12 * 3_600_000
    clean_last_12h = [r for r in clean if r["resolution_ts_ms"] >= last_12h_ms]
    # Anchor window to cutover if bot only just started
    window_start_ms_12h = max(last_12h_ms, cutover_ms)
    window_hours_12h = max(0.25, (now_ms - window_start_ms_12h) / 3_600_000.0)
    rate_recent_per_hour = len(clean_last_12h) / window_hours_12h if window_hours_12h > 0 else 0.0
    rate_recent_per_day = rate_recent_per_hour * 24.0
    eta_recent_ms: int | None = None
    if rate_recent_per_hour > 0:
        eta_recent_ms = int(now_ms + (remaining / rate_recent_per_hour) * 3_600_000)

    # Per-hour histogram (last 24 hours, clean trades only)
    hist: list[dict[str, Any]] = []
    for h_ago in range(24):
        bucket_end = now_ms - h_ago * 3_600_000
        bucket_start = bucket_end - 3_600_000
        count = sum(
            1 for r in clean
            if bucket_start <= r["resolution_ts_ms"] < bucket_end
        )
        hist.append({
            "hour_start_ms": bucket_start,
            "hour_end_ms": bucket_end,
            "count": count,
        })
    hist.reverse()  # oldest first

    # Recent resolves list (newest first). Also carries direction + PnL so
    # the dashboard can show whether each trade made money.
    recent = sorted(post, key=lambda r: r["resolution_ts_ms"], reverse=True)[:recent_resolve_limit]
    recent_out = [
        {
            "resolution_ts_ms": r["resolution_ts_ms"],
            "slug": r["slug"],
            "asset": r["asset"],
            "duration_minutes": r["duration_minutes"],
            "resolution": r["resolution"],
            "had_fill": r["had_fill"],
            "px_open": r["px_open"],
            "binance_close": r["binance_close"],
            "direction": r["direction"],
            "size_shares": r["size_shares"],
            "fill_price": r["fill_price"],
            "pnl": r["pnl"],
            "pnl_per_share": r["pnl_per_share"],
            "is_clean": (r["resolution"] in ("UP", "DOWN")) and r["had_fill"],
        }
        for r in recent
    ]

    first_post_cutover_ms = min((r["resolution_ts_ms"] for r in post), default=0)
    last_resolve_ms = max((r["resolution_ts_ms"] for r in post), default=0)

    # E6 direction-split monitor — BUY_YES vs BUY_NO on clean trades, split
    # pre-E6-lock vs post-E6-lock. The hypothesis under test is that
    # post-lock BUY_NO trades will have materially better PnL than pre-lock
    # BUY_NO because the direction-split table rejects the worst BUY_NO
    # signals (pre-reg E6 in coordination/claude_E6_direction_split_accuracy_
    # pre_reg_2026-04-21.md).
    def _dir_stats(rs: list[dict]) -> dict[str, Any]:
        n = len(rs)
        wins = sum(1 for r in rs if _safe_float(r.get("pnl")) > 0)
        pnl = sum(_safe_float(r.get("pnl")) for r in rs)
        pnl_per_share_vals = [
            _safe_float(r.get("pnl_per_share"))
            for r in rs
            if r.get("pnl_per_share") is not None
        ]
        avg_pps = (sum(pnl_per_share_vals) / len(pnl_per_share_vals)) if pnl_per_share_vals else 0.0
        return {
            "n": n,
            "wins": wins,
            "wr": round(wins / n, 4) if n else 0.0,
            "pnl_usd": round(pnl, 2),
            "mean_pnl_per_share": round(avg_pps, 4),
        }

    direction_breakdown: dict[str, Any] = {
        "e6_lock_ms": E6_LOCK_MS,
        "e6_holdout_n_target": E6_HOLDOUT_N_TARGET,
        "pre_e6": {
            "BUY_YES": _dir_stats([r for r in clean
                                   if r["direction"] == "BUY_YES"
                                   and r["resolution_ts_ms"] < E6_LOCK_MS]),
            "BUY_NO":  _dir_stats([r for r in clean
                                   if r["direction"] == "BUY_NO"
                                   and r["resolution_ts_ms"] < E6_LOCK_MS]),
        },
        "post_e6": {
            "BUY_YES": _dir_stats([r for r in clean
                                   if r["direction"] == "BUY_YES"
                                   and r["resolution_ts_ms"] >= E6_LOCK_MS]),
            "BUY_NO":  _dir_stats([r for r in clean
                                   if r["direction"] == "BUY_NO"
                                   and r["resolution_ts_ms"] >= E6_LOCK_MS]),
        },
    }
    # BUY_NO holdout progress: how many clean BUY_NO fills since E6 lock?
    post_lock_no_n = direction_breakdown["post_e6"]["BUY_NO"]["n"]
    direction_breakdown["holdout_progress"] = {
        "buy_no_post_lock_n": post_lock_no_n,
        "target": E6_HOLDOUT_N_TARGET,
        "pct": round(100.0 * post_lock_no_n / E6_HOLDOUT_N_TARGET, 2)
               if E6_HOLDOUT_N_TARGET else 0.0,
        "remaining": max(0, E6_HOLDOUT_N_TARGET - post_lock_no_n),
        "eval_ready": post_lock_no_n >= E6_HOLDOUT_N_TARGET,
    }

    return {
        "now_ms": now_ms,
        "cutover_ms": cutover_ms,
        "cutover_iso": datetime.fromtimestamp(cutover_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_n": target_n,
        "clean_count": clean_count,
        "remaining": remaining,
        "progress_pct": round(100.0 * clean_count / target_n, 2) if target_n else 0.0,
        "breakdown": {
            "total_resolves": len(post),
            "up": len(up),
            "down": len(down),
            "unknown": len(unknown),
            "other": len(post) - len(up) - len(down) - len(unknown),
            "filled": len(filled),
            "unfilled": len(unfilled),
            "voided": voided_post_cutover,
            "clean_unique_slug": clean_count,
        },
        "rate_since_cutover": {
            "trades": clean_count,
            "hours": round(elapsed_h, 2),
            "per_hour": round(rate_since_per_hour, 4),
            "per_day": round(rate_since_per_day, 2),
            "eta_ms": eta_conservative_ms,
        },
        "rate_last_12h": {
            "trades": len(clean_last_12h),
            "hours": round(window_hours_12h, 2),
            "per_hour": round(rate_recent_per_hour, 4),
            "per_day": round(rate_recent_per_day, 2),
            "eta_ms": eta_recent_ms,
        },
        "first_post_cutover_resolve_ms": first_post_cutover_ms,
        "last_resolve_ms": last_resolve_ms,
        "startup_silence_hours": round(
            ((first_post_cutover_ms - cutover_ms) / 3_600_000.0) if first_post_cutover_ms else 0.0,
            2,
        ),
        "recent_resolves": recent_out,
        "per_hour_last_24h": hist,
        "direction_breakdown": direction_breakdown,
    }
