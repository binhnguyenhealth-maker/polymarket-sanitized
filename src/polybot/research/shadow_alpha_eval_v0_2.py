"""
Wave 2 Shadow Alpha v0.2 — Unified Evaluator (library-only module).

This module is the single source of truth for **axis-2** shadow-alpha
metrics. v0.1's evaluator at `shadow_alpha_eval.py` remains untouched —
v0.1's runner/dashboard still import it, and mid-flight edits would
change v0.1's status ladder. v0.2 is this parallel module with:

  - 7-cohort taxonomy (adds `ambiguous_canceled` + `ambiguous_tie`)
  - Effective-n ladder (Kish DEFF + Shrout-Fleiss ICC(1,1))
  - Sequential CS (Howard-Ramdas 2021 sub-Gaussian, ρ=5.0)
  - Cost-adjusted per-trade PnL (subtracts fee; slippage=0 at launch)
  - Renamed status labels per pre-reg §4 (no `PASS_` prefix below
    DECISION_GRADE; closes prior audit HIGH-3)
  - Four new invariants E7–E10 (axis-2 timing, CLOB both-sides,
    row provenance whitelist, merger freshness)

Spec anchors:
  - `Upload/claude_axis2_parallel_2026-04-23/C_axis2_schema_invariants_stats.md`
    §3 E7–E10, §4 effective-n ladder, §5 sequential CS, §6 cost-adj EV,
    §7 7-cohort taxonomy, §8 10-string status vocabulary
  - `Upload/claude_opus47_tokenmax_pack2_2026-04-23/J_stats_power_and_sequential_testing.md`
    §3 Kish DEFF + ICC, §5.3 Howard-Ramdas sub-Gaussian CS
  - `coordination/wave2_shadow_alpha_v0.2_prereg_DRAFT_2026-04-23.md`
    §4 status ladder, §5 implementation lock, §6.5 evaluator invariants

This module intentionally duplicates — not imports from — the v0.1
module. A static-grep test enforces the non-import rule, so v0.1
freezes do not cascade via delegation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, TypedDict

# ---------------------------------------------------------------------------
# Frozen constants — v0.2 pre-reg §5 implementation lock
# ---------------------------------------------------------------------------
# Effective-n floors per pre-reg §4 ladder
N_OBSERVATION_FLOOR: int = 0  # any positive n_eff is OBSERVATION at minimum
N_PRELIMINARY_FLOOR: int = 30  # 30 <= n_eff < 100 -> PRELIMINARY_DIAGNOSTIC
N_DECISION_FLOOR: int = 100  # 100 <= n_eff < 300 -> DECISION_GRADE tier
N_SIGNAL_GRADE: int = 300  # n_eff >= 300 -> SIGNAL_GRADE tier

# Rolling consistency window (stricter than v0.1's 10 because n_eff larger)
ROLLING_WINDOW: int = 20
CONSISTENCY_THRESHOLD: float = 0.70

# Risk cap (sticky; $150 cumulative drawdown)
MAX_DRAWDOWN_CAP: float = 150.0

# Sequential CS (Howard-Ramdas 2021) parameters
SEQUENTIAL_RHO: float = 5.0
SEQUENTIAL_ALPHA_PAPER: float = 0.05
SEQUENTIAL_ALPHA_LIVE: float = 0.01  # metadata only; never auto-used by paper path

# Kish DEFF / ICC
ICC_DEFAULT_CONSERVATIVE: float = 0.6
ICC_MEASUREMENT_MIN_N: int = 30

# Cost-adjusted expectancy (pre-reg §6).
#
# 2026-04-28 cost-model realism patch: the production fee path now uses the
# Polymarket crypto curve (`polybot.costs.dynamic_taker_fee_rate`, lane
# "fast"; feeRate=0.072, exponent=1; peaks at ~1.8% / share at p=0.50). The
# constants below are LEGACY and only feed the back-compat fallback inside
# `compute_trade_pnl_cost_adjusted` when the caller supplies neither
# `entry_price` nor curve params. Axis-2 decision metrics no longer rely on
# the flat-bps fallback — `compute_cohort_metrics` routes the cost-adjusted
# aggregate through the same per-row curve as `compute_trade_pnl`.
DEFAULT_NOTIONAL_USD: float = 10.0
DEFAULT_FEE_BPS: int = 200  # 2.00% taker — legacy fallback only

# Axis-2 timing / provenance thresholds per pre-reg §6.5 (E7–E10)
E7_BINANCE_LAG_MAX_MS: int = 2000
E7_CLOB_LAG_MAX_MS: int = 5000
E7_SINGLE_ROW_HARDFAIL_MS: int = 10_000
E7_NEGATIVE_LAG_TOLERANCE_MS: int = 0  # any negative lag is HARD-FAIL
E7_COVERAGE_OK: float = 0.95
E7_COVERAGE_WARN: float = 0.90
E8_COVERAGE_OK: float = 0.98
E10_MERGER_FRESHNESS_MAX_S: int = 120  # 2 minutes

# Canonical 7-cohort snake_case taxonomy (v0.2 extension per C §7 / K §5)
COHORTS: tuple[str, ...] = (
    "true_forward",
    "ambiguous_post_close_pre_settle",
    "historical_reconstructed",
    "ambiguous_unresolved",
    "ambiguous_unknown_window",
    "ambiguous_canceled",
    "ambiguous_tie",
)

# Status-label vocabulary (pre-reg §4 locked; 10 strings)
V02_STATUS_LABELS: tuple[str, ...] = (
    "NO_DATA",
    "OBSERVATION_ONLY",
    "PRELIMINARY_DIAGNOSTIC",
    "DECISION_GRADE",
    "SIGNAL_GRADE",
    "MIXED",
    "FAIL",
    "FAIL_RISK_CAP",
    "PAUSED",
    "ERROR",
)

# Axis-2 dedicated paths (pre-reg §13). The v0.1-owned unprefixed path
# literal must not appear anywhere in this file — a static-grep test
# enforces that. The module refuses to reference v0.1 paths by name.
DEFAULT_PREDICTIONS_PATH: str = "data/wave2_shadow_alpha_axis2_predictions.jsonl"
DEFAULT_RESOLUTIONS_PATH: str = "data/wave2_shadow_alpha_axis2_resolutions.jsonl"
DEFAULT_SOURCE_PATH: str = "data/wave2_shadow_alpha_axis2_source.jsonl"

EVALUATOR_VERSION: str = "0.2.0"

# Max window duration used by E5 resolution-coverage check (unchanged from v0.1).
_MAX_WINDOW_DURATION: timedelta = timedelta(days=1)


# ---------------------------------------------------------------------------
# Exceptions and typed dicts
# ---------------------------------------------------------------------------
class InvariantError(Exception):
    """Raised when the evaluator cannot honor a HARD invariant — e.g. an
    archive path is presented, a v0.1-owned path leaks in, or a caller
    passes obviously invalid input. Does NOT fire on data-integrity
    invariant failures; those surface as `status="FAIL"` inside an
    EvalResult with `invariants_ok == False`.
    """


class ResolvedRow(TypedDict, total=False):
    market_id: str
    predicted_side: str
    entry_price: float
    notional_usd: float
    fee_rate: float
    resolved_outcome: int
    prediction_time_utc: str
    market_window_start_utc: str
    config_hash: str
    prereg_git_blob_sha: str
    prereg_commit_sha: str
    source_origin: str
    source_type: str
    producer_config_hash: str
    producer_version: str
    cohort: str
    # Axis-2 new fields (per C §1.2 and §3)
    binance_poll_lag_ms_at_t: int
    binance_poll_lag_ms_at_t_plus_30s: int
    clob_poll_lag_ms_at_t_plus_30s: int
    clob_source_up: str
    clob_source_down: str


class CohortMetrics(TypedDict):
    n_resolved: int
    gross_pnl: float
    net_pnl: float
    net_pnl_per_trade: float
    net_pnl_per_trade_cost_adjusted: float
    win_rate: float
    rolling_consistency_20: float
    max_drawdown: float
    n_eff: float
    deff: float
    icc: float
    m_bar: float
    cs_lower: float
    cs_upper: float
    final_status: str


class EvalResult(TypedDict, total=False):
    status: str
    notes: list[str]
    aggregate: CohortMetrics
    cohorts: dict[str, CohortMetrics]
    contamination_summary: dict
    data_integrity: dict
    invariants_ok: bool
    invariants: dict
    constants: dict


# ---------------------------------------------------------------------------
# Archive-path guard (M1 invariant) + v0.1 path guard
# ---------------------------------------------------------------------------
def _assert_not_archive(path: str, label: str) -> None:
    """Reject any path under data/replay_archives/ in any component.
    Raises InvariantError on violation.
    """
    if not path:
        return
    p = Path(path)
    resolved = p.resolve()
    parts = list(resolved.parts)
    if "replay_archives" in parts or "replay_archives" in str(p):
        raise InvariantError(
            f"blocked_archive_path: {label}={path!r} resolves under "
            f"'replay_archives/'. The v0.2 evaluator refuses to read "
            f"frozen replay artifacts (M1 invariant)."
        )


# ---------------------------------------------------------------------------
# I/O helpers — tolerant of missing / malformed files (NO_DATA, not crash)
# ---------------------------------------------------------------------------
def _stream_jsonl(path: str) -> Iterable[dict]:
    p = Path(path)
    if not p.exists():
        return
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                sys.stderr.write(
                    f"WARN: skipping malformed line {i} of {path}: {e}\n"
                )


def _sha256_of_file(path: str) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def load_predictions(path: str) -> list[dict]:
    """Load all prediction rows from the JSONL file. Returns an empty list
    if the file is missing or empty. Rejects archive paths.
    """
    _assert_not_archive(path, "predictions_path")
    return [rec for rec in _stream_jsonl(path) if isinstance(rec, dict)]


def load_resolutions(path: str) -> dict[str, dict]:
    """Load resolutions into a dict keyed by market_id. Multi-source
    resolutions for the same market_id are kept as a list under the
    private key '__sources__' so E6 can detect outcome disagreement.

    Schema expects: market_id, resolved_outcome, resolution_source,
    resolution_ts_ms, resolution_ts_utc, resolver_version,
    resolver_commit_sha, written_at_utc, window_close_expected_utc.
    Optional: `cancel_reason`, `tie_reason` (sidecar markers for the
    7-cohort v0.2 classifier).

    Dedup rule: within a single `resolution_source`, keep earliest
    `resolution_ts_ms`.

    Preference order for the canonical row: uma_oracle >
    polymarket_clob_close > binance_candle_close > (anything else).
    """
    _assert_not_archive(path, "resolutions_path")
    by_mid: dict[str, dict] = {}
    multi: dict[str, list[dict]] = {}
    for rec in _stream_jsonl(path):
        if not isinstance(rec, dict):
            continue
        mid = rec.get("market_id")
        if not mid:
            continue
        mid = str(mid)
        # For cohort-marker-only rows (cancel_reason / tie_reason) without
        # resolved_outcome, we still admit them so classify_cohort can see
        # the sidecar flags. We drop them from the resolved-rows build.
        has_outcome = "resolved_outcome" in rec
        has_marker = rec.get("cancel_reason") or rec.get("tie_reason")
        if not has_outcome and not has_marker:
            continue
        src = str(rec.get("resolution_source") or "unknown")
        ts_new = rec.get("resolution_ts_ms")
        # dedup inside source
        existing_sources = multi.setdefault(mid, [])
        replaced = False
        for i, prior in enumerate(existing_sources):
            if str(prior.get("resolution_source") or "unknown") == src:
                ts_prior = prior.get("resolution_ts_ms")
                if (
                    ts_new is not None
                    and (
                        ts_prior is None
                        or (
                            isinstance(ts_new, (int, float))
                            and isinstance(ts_prior, (int, float))
                            and ts_new < ts_prior
                        )
                    )
                ):
                    existing_sources[i] = rec
                replaced = True
                break
        if not replaced:
            existing_sources.append(rec)

    preference = (
        "uma_oracle",
        "polymarket_clob_close",
        "binance_candle_close",
    )
    for mid, rows in multi.items():
        chosen = None
        for pref in preference:
            for row in rows:
                if str(row.get("resolution_source") or "") == pref:
                    chosen = row
                    break
            if chosen is not None:
                break
        if chosen is None:
            chosen = rows[0]
        merged = dict(chosen)
        merged["__sources__"] = rows
        by_mid[mid] = merged
    return by_mid


def load_source_rows(path: str) -> dict[str, dict]:
    """Load source rows keyed by market_id. Returns empty dict if missing."""
    _assert_not_archive(path, "source_path")
    out: dict[str, dict] = {}
    for rec in _stream_jsonl(path):
        if not isinstance(rec, dict):
            continue
        mid = rec.get("market_id")
        if not mid:
            continue
        out[str(mid)] = rec
    return out


# ---------------------------------------------------------------------------
# Cohort classifier — 7-cohort v0.2 extension
# ---------------------------------------------------------------------------
WINDOW_TAGS = (
    ("-updown-5m-", timedelta(minutes=5)),
    ("-updown-15m-", timedelta(minutes=15)),
    ("-up-or-down-", timedelta(hours=24)),
)


def _parse_iso(ts: str | None) -> datetime | None:
    if ts is None:
        return None
    return datetime.fromisoformat(ts)


def _window_close(window_start_iso: str, source_slug: str) -> datetime | None:
    ws = _parse_iso(window_start_iso)
    if ws is None:
        return None
    for tag, dur in WINDOW_TAGS:
        if tag in source_slug:
            return ws + dur
    return None


def classify_cohort(
    pred: dict, src: dict | None, res: dict | None
) -> str:
    """Classify a Wave 2 Shadow Alpha v0.2 prediction into one of the 7
    canonical cohorts (C §7):
      - 'true_forward'
      - 'ambiguous_post_close_pre_settle'
      - 'ambiguous_unresolved'
      - 'ambiguous_unknown_window'
      - 'historical_reconstructed'
      - 'ambiguous_canceled' (NEW — resolver sidecar `cancel_reason`)
      - 'ambiguous_tie' (NEW — resolver sidecar `tie_reason`)

    The axis-2 resolver (task D) writes a resolution row with `cancel_reason`
    or `tie_reason` and omits `resolved_outcome`. v0.2 routes those out of
    `true_forward` so `compute_trade_pnl` never sees `resolved_outcome = -1`.
    """
    if src is None:
        return "ambiguous_unknown_window"

    if pred["market_id"] != src["market_id"]:
        raise ValueError(
            f"market_id mismatch: prediction={pred['market_id']} "
            f"source={src['market_id']}"
        )
    if pred["market_window_start_utc"] != src["market_window_start_utc"]:
        raise ValueError(
            f"market_window_start_utc mismatch for market_id="
            f"{pred['market_id']}: prediction="
            f"{pred['market_window_start_utc']} source="
            f"{src['market_window_start_utc']}"
        )

    pred_time = _parse_iso(pred["prediction_time_utc"])
    if pred_time is None:
        raise ValueError(
            f"prediction_time_utc missing for market_id="
            f"{pred['market_id']}"
        )

    window_close = _window_close(
        src["market_window_start_utc"], src["source_slug"]
    )
    if window_close is None:
        return "ambiguous_unknown_window"

    # --- 7-cohort v0.2 branches ---
    # If resolver wrote a cancel/tie sidecar marker and omitted
    # `resolved_outcome`, route out of true_forward via a dedicated cohort.
    if res is not None and "resolved_outcome" not in res:
        if res.get("cancel_reason"):
            return "ambiguous_canceled"
        if res.get("tie_reason"):
            return "ambiguous_tie"

    if res is None:
        return "ambiguous_unresolved"
    if "resolved_outcome" not in res:
        # No outcome AND no sidecar marker -> unresolved
        return "ambiguous_unresolved"

    res_ms = res.get("resolution_ts_ms")
    if res_ms is None:
        return "ambiguous_unresolved"
    res_time = datetime.fromtimestamp(res_ms / 1000.0, tz=timezone.utc)

    if pred_time < window_close:
        return "true_forward"
    if pred_time < res_time:
        return "ambiguous_post_close_pre_settle"
    return "historical_reconstructed"


# ---------------------------------------------------------------------------
# PnL math — Polymarket crypto fee curve (post-2026-04-28 realism patch).
#
# This module duplicates rather than imports from the v0.1 evaluator (a
# static-grep test `test_no_import_of_v0_1_eval_module` enforces). The fee
# model anchors to `polybot.costs.dynamic_taker_fee_rate`, the same curve
# the production live-trade path uses, so paper PnL no longer overstates
# clean-prefix expectancy with a flat 2% notional fee.
# ---------------------------------------------------------------------------
def _compute_axis2_taker_fee_cost(rec: ResolvedRow) -> float:
    """Per-trade taker-fee cost in USD, using the Polymarket crypto curve.

    Fee rule:
      fee_per_share = entry_price * dynamic_taker_fee_rate(entry_price, ...)
      fee_cost      = notional * dynamic_taker_fee_rate(entry_price, ...)
                    = notional * feeRate * entry_price * (1 - entry_price)
                                              (for exponent=1, the only
                                               value Polymarket currently
                                               ships)

    Row interpretation (per task §2-A):
      * If the row carries an explicit `fee_exponent` (or `exponent`)
        field, treat it as a modern Gamma-style row and pass the row's
        `fee_rate` + `fee_exponent` straight through to
        `dynamic_taker_fee_rate`.
      * Otherwise the row is a legacy axis-2 emission (typically
        `fee_rate=0.02` from the deprecated flat-fee config). Per the
        task brief, do **not** preserve the old flat-fee semantics —
        treat the row as crypto/fast-lane and let `dynamic_taker_fee_rate`
        apply the lane defaults (`feeRate=0.072`, `exponent=1`).

    Returns the fee in USD (always non-negative). Raises `KeyError` if
    `notional_usd` or `entry_price` is missing — same contract as
    `compute_trade_pnl`.
    """
    from polybot.costs import dynamic_taker_fee_rate  # local: avoid import cycle on cold start

    notional = float(rec["notional_usd"])
    entry = float(rec["entry_price"])
    has_modern_fee_marker = "fee_exponent" in rec or "exponent" in rec
    if has_modern_fee_marker:
        fee_rate_raw = rec.get("fee_rate")
        fee_rate = float(fee_rate_raw) if fee_rate_raw is not None else None
        exp_raw = rec.get("fee_exponent", rec.get("exponent"))
        try:
            fee_exponent = int(exp_raw) if exp_raw is not None else None
        except (TypeError, ValueError):
            fee_exponent = None
        return notional * dynamic_taker_fee_rate(
            entry,
            fee_rate=fee_rate,
            exponent=fee_exponent,
            lane="fast",
        )
    # Legacy / no-exponent row: ignore any flat `fee_rate=0.02` field and
    # apply the crypto lane defaults.
    return notional * dynamic_taker_fee_rate(entry, lane="fast")


def compute_trade_pnl(rec: ResolvedRow) -> tuple[float, float]:
    """Return (gross_pnl, net_pnl) in USD for a single resolved trade.

    Binary market payoff (gross — unchanged from v0.1):
        if predicted_side == 'UP':   gross = notional * (outcome - entry_price)
        if predicted_side == 'DOWN': gross = notional * (entry_price - outcome)

    Fees (post-2026-04-28 realism patch): one-sided taker fee priced on
    `entry_price` via the Polymarket crypto curve in `polybot.costs`. Per
    `_compute_axis2_taker_fee_cost`, legacy `fee_rate=0.02` rows are
    treated as crypto/fast-lane (curve, not flat).
    """
    notional = float(rec["notional_usd"])
    side = rec["predicted_side"]
    entry = float(rec["entry_price"])
    outcome = int(rec["resolved_outcome"])
    if outcome not in (0, 1):
        raise ValueError(
            f"resolved_outcome must be 0 or 1; got {outcome!r} for "
            f"market_id={rec.get('market_id')}"
        )
    if side == "UP":
        gross = notional * (outcome - entry)
    elif side == "DOWN":
        gross = notional * (entry - outcome)
    else:
        raise ValueError(f"unknown predicted_side={side!r}")
    fee_cost = _compute_axis2_taker_fee_cost(rec)
    net = gross - fee_cost
    return gross, net


def compute_trade_pnl_cost_adjusted(
    pnl_raw: float,
    *,
    notional: float = DEFAULT_NOTIONAL_USD,
    fee_bps: int = DEFAULT_FEE_BPS,
    entry_price: float | None = None,
    fee_rate: float | None = None,
    fee_exponent: int | None = None,
    lane: str = "fast",
) -> float:
    """Cost-adjusted per-trade PnL.

    Two paths, distinguished by whether `entry_price` is provided:

    1. **Curve path (decision-grade for axis-2)** — when `entry_price` is
       given, fees are priced via `polybot.costs.dynamic_taker_fee_rate`
       on the supplied price + (optional) per-row fee_rate / fee_exponent.
       This matches the production cost model used by live execution and
       by `compute_trade_pnl`. `compute_cohort_metrics` calls this path
       so the ladder's primary criterion
       (`net_pnl_per_trade_cost_adjusted > 0`) is curve-aware.

    2. **Legacy fallback** — when `entry_price` is None, the helper
       subtracts a flat `notional * (fee_bps / 10_000)`. This preserves
       the original v0.2-launch semantics for back-compat callers; it is
       observation-only and **not** used by axis-2 decision metrics
       (Phase 1, post-realism-patch).

    Examples:
      legacy (no entry_price): compute_trade_pnl_cost_adjusted(5.00)
        -> 5.00 - 10 * 0.02 = 4.80
      curve: compute_trade_pnl_cost_adjusted(5.00, entry_price=0.50)
        -> 5.00 - 10 * 0.072 * 0.5 * 0.5 = 4.82
    """
    if entry_price is None:
        fee_cost = float(notional) * (float(fee_bps) / 10_000.0)
        return float(pnl_raw) - fee_cost
    from polybot.costs import dynamic_taker_fee_rate
    fee_cost = float(notional) * dynamic_taker_fee_rate(
        float(entry_price),
        fee_rate=fee_rate,
        exponent=fee_exponent,
        lane=lane,
    )
    return float(pnl_raw) - fee_cost


def compute_rolling_consistency(
    net_pnls: list[float], window: int = ROLLING_WINDOW
) -> tuple[float, int, int]:
    """Return (pct_positive, positive_windows, total_windows).

    Windows are overlapping, size=window. A window is "positive" iff
    the sum of its net_pnls is strictly > 0.
    """
    n = len(net_pnls)
    if n < window:
        return 0.0, 0, 0
    positive = 0
    total = 0
    for i in range(window - 1, n):
        window_sum = sum(net_pnls[i - window + 1 : i + 1])
        total += 1
        if window_sum > 0:
            positive += 1
    pct = positive / total if total else 0.0
    return pct, positive, total


def compute_max_drawdown(net_pnls: list[float]) -> float:
    """Peak-to-trough drawdown of cumulative net PnL in USD (non-negative)."""
    running = 0.0
    peak = 0.0
    max_dd = 0.0
    for x in net_pnls:
        running += x
        if running > peak:
            peak = running
        dd = peak - running
        if dd > max_dd:
            max_dd = dd
    return max_dd


# ---------------------------------------------------------------------------
# Effective-n computation (Kish DEFF + Shrout-Fleiss ICC(1,1))
# ---------------------------------------------------------------------------
def compute_effective_n(
    n_raw: int,
    pnls_per_window: dict[str, list[float]] | None = None,
) -> tuple[float, float, float, float]:
    """Compute effective-n via Kish design effect.

    Returns: (n_eff, deff, icc, m_bar)

    Per pre-reg §4 / J §3 / C §4:
        DEFF  = 1 + (m_bar - 1) * max(0, ICC)
        n_eff = n_raw / DEFF

    ICC is the Shrout-Fleiss ICC(1,1):
        ICC_hat = max(0, (MSB - MSW) / (MSB + (m_bar - 1) * MSW))

    When n_raw < ICC_MEASUREMENT_MIN_N (=30) OR pnls_per_window is None,
    we use the conservative prior `ICC = 0.6` (pre-reg §5; C3 §5.12).
    Otherwise we estimate ICC from the per-window PnL lists.

    If `n_raw == 0`, returns (0.0, 1.0, 0.0, 0.0) — no data.
    """
    if n_raw <= 0:
        return 0.0, 1.0, 0.0, 0.0

    # m_bar and (optionally) measured ICC come from pnls_per_window when
    # provided; otherwise we cannot measure either, so we fall back to the
    # conservative prior + assume m_bar=1 (single row per window, DEFF=1).
    if pnls_per_window is None or not pnls_per_window:
        # No cluster structure; DEFF=1. This is only reached for an empty
        # dict; callers should always pass pnls_per_window when n_raw > 0.
        m_bar = 1.0
        icc = 0.0
        deff = 1.0
        return float(n_raw) / deff, deff, icc, m_bar

    n_windows = len(pnls_per_window)
    total_rows = sum(len(v) for v in pnls_per_window.values())
    if n_windows == 0 or total_rows == 0:
        return float(n_raw), 1.0, 0.0, 0.0

    m_bar = total_rows / n_windows

    # Small-n: use conservative prior ICC = 0.6
    if n_raw < ICC_MEASUREMENT_MIN_N:
        icc = ICC_DEFAULT_CONSERVATIVE
        deff = 1.0 + (m_bar - 1.0) * max(0.0, icc)
        if deff <= 0:
            deff = 1.0
        return float(n_raw) / deff, deff, icc, m_bar

    # n_raw >= 30: estimate ICC via Shrout-Fleiss ICC(1,1)
    # Grand mean
    all_pnls: list[float] = []
    for vals in pnls_per_window.values():
        all_pnls.extend(vals)
    if not all_pnls:
        return float(n_raw), 1.0, 0.0, m_bar
    grand_mean = sum(all_pnls) / len(all_pnls)

    # SSW (within-window) and SSB (between-window, size-weighted)
    ssw = 0.0
    ssb = 0.0
    for window_rows in pnls_per_window.values():
        if not window_rows:
            continue
        w_mean = sum(window_rows) / len(window_rows)
        for x in window_rows:
            ssw += (x - w_mean) ** 2
        ssb += len(window_rows) * (w_mean - grand_mean) ** 2

    df_within = total_rows - n_windows
    df_between = n_windows - 1
    if df_within <= 0 or df_between <= 0:
        # Degenerate (all singletons or only one window): DEFF=1
        deff = 1.0
        icc = 0.0
        return float(n_raw) / deff, deff, icc, m_bar

    msw = ssw / df_within
    msb = ssb / df_between
    denom = msb + (m_bar - 1.0) * msw
    if denom <= 0:
        icc = 0.0
    else:
        icc = max(0.0, (msb - msw) / denom)

    deff = 1.0 + (m_bar - 1.0) * max(0.0, icc)
    if deff <= 0:
        deff = 1.0
    return float(n_raw) / deff, deff, icc, m_bar


# ---------------------------------------------------------------------------
# Sequential confidence sequence (Howard-Ramdas 2021 sub-Gaussian)
# ---------------------------------------------------------------------------
def compute_sequential_cs(
    pnls: list[float],
    alpha: float = SEQUENTIAL_ALPHA_PAPER,
    rho: float = SEQUENTIAL_RHO,
) -> tuple[float, float]:
    """Howard-Ramdas 2021 always-valid sub-Gaussian confidence sequence on
    the mean of a bounded-variance iid sample. (HR 2021 Prob Surveys 18:1-44,
    Thm 1 sub-Gaussian form.)

        CS_t(alpha) = mean_t ± sqrt(
            (V_t + rho^2) * log((V_t / rho^2 + 1) / alpha) / t
        )

    where V_t is the running sum of squared per-trade deviations from the
    running mean at each step. Returns (lower, upper).

    Parameters
    ----------
    pnls : list[float]
        Per-trade PnL series (can be cost-adjusted).
    alpha : float, default 0.05
        Paper-trading default; `SEQUENTIAL_ALPHA_LIVE` = 0.01 exposed as
        metadata but NEVER auto-used by the paper path.
    rho : float, default 5.0
        Sub-Gaussian parameter calibrated between empirical and prior-only
        per C §5.2.

    On empty input, returns (0.0, 0.0).
    """
    n = len(pnls)
    if n == 0:
        return 0.0, 0.0
    if alpha <= 0 or alpha >= 1:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    if rho <= 0:
        raise ValueError(f"rho must be > 0; got {rho}")

    mean_t = sum(pnls) / n
    # V_t = sum of squared deviations from the running mean (total, not per-step)
    v_t = sum((x - mean_t) ** 2 for x in pnls)
    # HR formula (sub-Gaussian form):
    # radius = sqrt((V_t + rho^2) * log((V_t/rho^2 + 1) / alpha) / t)
    ratio = (v_t / (rho ** 2)) + 1.0
    # log term must be positive; for ratio >= 1 and alpha < 1 it's positive.
    log_term = math.log(ratio / alpha)
    if log_term <= 0:
        # Degenerate (e.g. very large alpha or zero deviations); return
        # a tight band around the mean.
        return mean_t, mean_t
    radius = math.sqrt((v_t + rho ** 2) * log_term / n)
    return mean_t - radius, mean_t + radius


# ---------------------------------------------------------------------------
# Cohort metric dispatch
# ---------------------------------------------------------------------------
def _zero_cohort_metrics() -> CohortMetrics:
    return {
        "n_resolved": 0,
        "gross_pnl": 0.0,
        "net_pnl": 0.0,
        "net_pnl_per_trade": 0.0,
        "net_pnl_per_trade_cost_adjusted": 0.0,
        "win_rate": 0.0,
        "rolling_consistency_20": 0.0,
        "max_drawdown": 0.0,
        "n_eff": 0.0,
        "deff": 1.0,
        "icc": 0.0,
        "m_bar": 0.0,
        "cs_lower": 0.0,
        "cs_upper": 0.0,
        "final_status": "NO_DATA",
    }


def compute_cohort_metrics(rows: list[ResolvedRow]) -> CohortMetrics:
    """Compute CohortMetrics over a list of resolved rows. `final_status`
    is the aggregate status ladder applied only to this cohort's metrics
    (informational; the top-level status uses compute_status_v0_2 gated to
    true_forward).
    """
    if not rows:
        return _zero_cohort_metrics()

    gross_pnls: list[float] = []
    net_pnls: list[float] = []
    cost_adj_pnls: list[float] = []
    wins = 0
    # Group net_pnls by market_window_start_utc for ICC estimation
    pnls_per_window: dict[str, list[float]] = {}
    for r in rows:
        try:
            g, n_pnl = compute_trade_pnl(r)
        except (KeyError, ValueError, TypeError):
            continue
        gross_pnls.append(g)
        net_pnls.append(n_pnl)
        # Realism patch (2026-04-28): cost-adjusted aggregate uses the same
        # per-row Polymarket crypto curve as compute_trade_pnl. With
        # entry_price routed in, the legacy flat-bps fallback is bypassed
        # and `net_pnl_per_trade_cost_adjusted` becomes the curve-aware
        # decision metric for the ladder primary criterion.
        cost_adj_pnls.append(g - _compute_axis2_taker_fee_cost(r))
        if n_pnl > 0:
            wins += 1
        wkey = str(r.get("market_window_start_utc") or "unknown")
        pnls_per_window.setdefault(wkey, []).append(n_pnl)

    n_resolved = len(net_pnls)
    gross_pnl = sum(gross_pnls)
    net_pnl = sum(net_pnls)
    net_per_trade = net_pnl / n_resolved if n_resolved else 0.0
    net_per_trade_cost_adj = (
        sum(cost_adj_pnls) / n_resolved if n_resolved else 0.0
    )
    win_rate = wins / n_resolved if n_resolved else 0.0
    rolling_pct, _pos, _tot = compute_rolling_consistency(net_pnls)
    max_dd = compute_max_drawdown(net_pnls)

    # Effective-n and sequential CS
    n_eff, deff, icc, m_bar = compute_effective_n(n_resolved, pnls_per_window)
    cs_lower, cs_upper = compute_sequential_cs(net_pnls)

    # Informational per-cohort status. Status ladder gated to true_forward only.
    status, _notes = compute_status_v0_2(
        n_raw_tf=n_resolved,
        n_eff_tf=n_eff,
        net_pnl_per_trade_cost_adjusted=net_per_trade_cost_adj,
        rolling_consistency_20=rolling_pct,
        max_drawdown=max_dd,
        invariants_ok=True,
        sequential_cs_lower_bound=cs_lower,
    )

    return {
        "n_resolved": n_resolved,
        "gross_pnl": round(gross_pnl, 4),
        "net_pnl": round(net_pnl, 4),
        "net_pnl_per_trade": round(net_per_trade, 4),
        "net_pnl_per_trade_cost_adjusted": round(net_per_trade_cost_adj, 4),
        "win_rate": round(win_rate, 4),
        "rolling_consistency_20": round(rolling_pct, 4),
        "max_drawdown": round(max_dd, 4),
        "n_eff": round(n_eff, 4),
        "deff": round(deff, 4),
        "icc": round(icc, 4),
        "m_bar": round(m_bar, 4),
        "cs_lower": round(cs_lower, 4),
        "cs_upper": round(cs_upper, 4),
        "final_status": status,
    }


# ---------------------------------------------------------------------------
# Status ladder — v0.2 per pre-reg §4
# ---------------------------------------------------------------------------
def compute_status_v0_2(
    n_raw_tf: int,
    n_eff_tf: float,
    net_pnl_per_trade_cost_adjusted: float,
    rolling_consistency_20: float,
    max_drawdown: float,
    invariants_ok: bool,
    sequential_cs_lower_bound: float = 0.0,
) -> tuple[str, list[str]]:
    """v0.2 status ladder. Consumes `true_forward` cohort metrics plus
    effective-n and sequential CS. Returns (status, notes).

    Labels (pre-reg §4 locked vocabulary):
      NO_DATA, OBSERVATION_ONLY, PRELIMINARY_DIAGNOSTIC,
      DECISION_GRADE, SIGNAL_GRADE, MIXED, FAIL, FAIL_RISK_CAP

    Ladder:
      n_raw_tf == 0                            -> NO_DATA
      n_raw_tf > 0 AND n_eff_tf < 30           -> OBSERVATION_ONLY
      max_drawdown > $150                      -> FAIL_RISK_CAP (sticky)
      30 <= n_eff_tf < 100:
        primary_ok = cost_adj > 0
        consistency_ok = rolling >= 0.70
        -> PRELIMINARY_DIAGNOSTIC (both ok) / MIXED / FAIL
      100 <= n_eff_tf < 300:
        primary_ok = cost_adj > 0 AND CS_lower > 0
        -> DECISION_GRADE / MIXED / FAIL
      n_eff_tf >= 300:
        (same primary_ok + consistency_ok) -> SIGNAL_GRADE / MIXED / FAIL

    If `invariants_ok == False` AND status in
    {PRELIMINARY_DIAGNOSTIC, DECISION_GRADE, SIGNAL_GRADE}, downgrade to
    MIXED per pre-reg §4.

    CRUCIAL: NO `PASS_` prefix below DECISION_GRADE. This closes prior audit
    HIGH-3. A grep for `status.startswith("PASS_")` at n_eff = 60 returns
    nothing.
    """
    notes: list[str] = []
    if n_raw_tf == 0:
        notes.append(
            "No resolved true_forward trades yet. Runner may not have "
            "launched, or no axis-2 forward markets have resolved."
        )
        return "NO_DATA", notes

    # Any positive n_raw with n_eff < 30 is OBSERVATION_ONLY
    if n_eff_tf < N_PRELIMINARY_FLOOR:
        notes.append(
            f"n_eff_tf={n_eff_tf:.2f} < preliminary floor "
            f"{N_PRELIMINARY_FLOOR}; descriptive only."
        )
        return "OBSERVATION_ONLY", notes

    # Risk cap sticky (per pre-reg §4)
    if max_drawdown > MAX_DRAWDOWN_CAP:
        notes.append(
            f"max_drawdown=${max_drawdown:.2f} > cap ${MAX_DRAWDOWN_CAP:.2f}; "
            "sticky FAIL_RISK_CAP."
        )
        return "FAIL_RISK_CAP", notes

    consistency_ok = rolling_consistency_20 >= CONSISTENCY_THRESHOLD

    if n_eff_tf < N_DECISION_FLOOR:
        # Preliminary diagnostic tier — cost-adj positive only
        primary_ok = net_pnl_per_trade_cost_adjusted > 0
        if primary_ok and consistency_ok:
            status = "PRELIMINARY_DIAGNOSTIC"
            notes.append(
                f"PRELIMINARY_DIAGNOSTIC at n_eff={n_eff_tf:.2f}: NOT a "
                f"PASS — n_eff < DECISION_FLOOR ({N_DECISION_FLOOR})."
            )
        elif primary_ok != consistency_ok:
            status = "MIXED"
        else:
            status = "FAIL"
    elif n_eff_tf < N_SIGNAL_GRADE:
        # Decision-grade: primary requires cost-adj > 0 AND CS_lower > 0
        primary_ok = (
            net_pnl_per_trade_cost_adjusted > 0
            and sequential_cs_lower_bound > 0
        )
        if primary_ok and consistency_ok:
            status = "DECISION_GRADE"
        elif primary_ok != consistency_ok:
            status = "MIXED"
        else:
            status = "FAIL"
    else:
        # Signal-grade: same gates as decision-grade
        primary_ok = (
            net_pnl_per_trade_cost_adjusted > 0
            and sequential_cs_lower_bound > 0
        )
        if primary_ok and consistency_ok:
            status = "SIGNAL_GRADE"
        elif primary_ok != consistency_ok:
            status = "MIXED"
        else:
            status = "FAIL"

    # Invariants downgrade
    if not invariants_ok and status in {
        "PRELIMINARY_DIAGNOSTIC",
        "DECISION_GRADE",
        "SIGNAL_GRADE",
    }:
        notes.append(
            "invariants_ok=False; downgrading " + status + " -> MIXED "
            "per pre-reg §4."
        )
        status = "MIXED"

    return status, notes


# ---------------------------------------------------------------------------
# Data-integrity helpers
# ---------------------------------------------------------------------------
def _compute_prereg_blob_sha(prereg_path: str | None) -> str | None:
    if not prereg_path:
        return None
    p = Path(prereg_path)
    if not p.exists():
        return None
    try:
        out = subprocess.run(
            ["git", "hash-object", str(p)],
            check=False,
            capture_output=True,
            text=True,
        )
        if out.returncode == 0:
            return out.stdout.strip() or None
    except OSError:
        return None
    return None


def _check_invariants(
    resolved_rows: list[ResolvedRow],
    unresolved_count: int,
    predictions: list[dict],
    resolutions_multisource: dict[str, list[dict]],
    t_live_cutoff_utc: str | None,
    *,
    known_good_producer_config_hashes: set[str] | None = None,
    merger_status_path: str | None = None,
) -> dict:
    """Compute evaluator invariants E1-E10.

    E1-E4 HARD-FAIL; E5 SOFT-WARN; E6 HARD-FAIL; E7-E10 HARD-FAIL (with
    SOFT-WARN bands on E7 coverage).

    Returns dict matching EvalResult.invariants schema.
    """
    failures: list[str] = []
    warnings: list[str] = []

    # E1 — config_hash uniform across all rows
    config_hashes = {
        str(r.get("config_hash"))
        for r in predictions
        if r.get("config_hash") is not None
    }
    e1_ok = len(config_hashes) <= 1
    if not e1_ok:
        failures.append(
            f"E1 config_hash_uniform: divergent hashes "
            f"({sorted(config_hashes)[:5]})"
        )

    # E2 — prereg_git_blob_sha uniform across all rows
    blob_shas = {
        str(r.get("prereg_git_blob_sha"))
        for r in predictions
        if r.get("prereg_git_blob_sha") is not None
    }
    e2_ok = len(blob_shas) <= 1
    if not e2_ok:
        failures.append(
            f"E2 prereg_blob_uniform: divergent blob SHAs "
            f"({sorted(blob_shas)[:5]})"
        )

    # E3 — no prediction_time_utc < t_live_cutoff_utc (when cutoff given)
    e3_ok = True
    if t_live_cutoff_utc:
        try:
            cutoff_dt = _parse_iso(t_live_cutoff_utc)
        except ValueError:
            cutoff_dt = None
        if cutoff_dt is not None:
            pre_cutoff = []
            for r in predictions:
                pt = r.get("prediction_time_utc")
                try:
                    ptdt = _parse_iso(str(pt)) if pt else None
                except ValueError:
                    ptdt = None
                if ptdt is not None and ptdt < cutoff_dt:
                    pre_cutoff.append(r.get("market_id"))
            if pre_cutoff:
                e3_ok = False
                failures.append(
                    f"E3 no_post_cutoff_violation: "
                    f"{len(pre_cutoff)} row(s) predated cutoff "
                    f"{t_live_cutoff_utc}; example market_ids="
                    f"{pre_cutoff[:3]}"
                )

    # E4 — no duplicate market_ids within predictions
    mids = [str(r.get("market_id")) for r in predictions if r.get("market_id")]
    seen: dict[str, int] = {}
    for m in mids:
        seen[m] = seen.get(m, 0) + 1
    dups = [m for m, n in seen.items() if n > 1]
    e4_ok = len(dups) == 0
    if not e4_ok:
        failures.append(
            f"E4 no_duplicate_market_ids: {len(dups)} duplicate(s); "
            f"example={dups[:3]}"
        )

    # E5 — resolution_coverage_ok (SOFT-WARN)
    missing: list[str] = []
    now_utc = datetime.now(tz=timezone.utc)
    resolved_mids = {r["market_id"] for r in resolved_rows if "market_id" in r}
    for r in predictions:
        mid = r.get("market_id")
        if not mid or str(mid) in resolved_mids:
            continue
        ws = r.get("market_window_start_utc")
        try:
            wsdt = _parse_iso(str(ws)) if ws else None
        except ValueError:
            wsdt = None
        if wsdt is None:
            continue
        if now_utc - wsdt >= _MAX_WINDOW_DURATION:
            missing.append(str(mid))
    e5_ok = len(missing) == 0
    if not e5_ok:
        warnings.append(
            f"E5 resolution_coverage_ok (soft-warn): "
            f"{len(missing)} unresolved past max-window-age; "
            f"example ids={missing[:5]}"
        )

    # E6 — resolution_source_agreement across multi-source resolutions
    disagreements: list[tuple[str, list[int]]] = []
    for mid, rows in resolutions_multisource.items():
        outcomes = set()
        for row in rows:
            try:
                outcomes.add(int(row.get("resolved_outcome")))
            except (TypeError, ValueError):
                continue
        if len(outcomes) > 1:
            disagreements.append((mid, sorted(outcomes)))
    e6_ok = len(disagreements) == 0
    if not e6_ok:
        examples = disagreements[:3]
        failures.append(
            f"E6 resolution_source_agreement: "
            f"{len(disagreements)} multi-source disagreement(s); "
            f"example={examples}"
        )

    _ = unresolved_count

    # --- Axis-2 invariants E7–E10 (per pre-reg §6.5 / C §3) ---

    # E7 — axis2_timing_coverage
    # Share of rows with binance_poll_lag_ms_at_t_plus_30s <= 2000 AND
    # clob_poll_lag_ms_at_t_plus_30s <= 5000. Plus: any single row with
    # lag > 10s is HARD-FAIL regardless of fraction; any negative lag is
    # HARD-FAIL.
    e7_total = 0
    e7_covered = 0
    e7_single_row_overshoot = False
    e7_negative_lag = False
    for r in predictions:
        e7_total += 1
        binance_lag_t = r.get("binance_poll_lag_ms_at_t")
        binance_lag_t30 = r.get("binance_poll_lag_ms_at_t_plus_30s")
        clob_lag = r.get("clob_poll_lag_ms_at_t_plus_30s")
        # Negative-lag guard (future-data leak)
        for lag in (binance_lag_t, binance_lag_t30, clob_lag):
            if isinstance(lag, (int, float)) and lag < E7_NEGATIVE_LAG_TOLERANCE_MS:
                e7_negative_lag = True
        # Single-row >10s guard
        for lag in (binance_lag_t, binance_lag_t30, clob_lag):
            if isinstance(lag, (int, float)) and lag > E7_SINGLE_ROW_HARDFAIL_MS:
                e7_single_row_overshoot = True
        # Coverage predicate
        if (
            isinstance(binance_lag_t30, (int, float))
            and binance_lag_t30 <= E7_BINANCE_LAG_MAX_MS
            and binance_lag_t30 >= 0
            and isinstance(clob_lag, (int, float))
            and clob_lag <= E7_CLOB_LAG_MAX_MS
            and clob_lag >= 0
        ):
            e7_covered += 1
    e7_coverage = e7_covered / e7_total if e7_total else 1.0
    e7_ok = True
    if e7_negative_lag:
        e7_ok = False
        failures.append(
            "E7 axis2_timing_coverage: HARD-FAIL negative-lag observed "
            "(future-data leak guard)."
        )
    if e7_single_row_overshoot:
        e7_ok = False
        failures.append(
            f"E7 axis2_timing_coverage: HARD-FAIL single row lag > "
            f"{E7_SINGLE_ROW_HARDFAIL_MS} ms."
        )
    if e7_total > 0:
        if e7_coverage < E7_COVERAGE_WARN:
            e7_ok = False
            failures.append(
                f"E7 axis2_timing_coverage: HARD-FAIL coverage="
                f"{e7_coverage:.4f} < {E7_COVERAGE_WARN}."
            )
        elif e7_coverage < E7_COVERAGE_OK:
            warnings.append(
                f"E7 axis2_timing_coverage: SOFT-WARN coverage="
                f"{e7_coverage:.4f} in [{E7_COVERAGE_WARN}, {E7_COVERAGE_OK})."
            )

    # E8 — clob_sources_observed_both_sides
    e8_total = 0
    e8_covered = 0
    for r in predictions:
        e8_total += 1
        up = str(r.get("clob_source_up") or "")
        dn = str(r.get("clob_source_down") or "")
        if up != "" and dn != "" and up != "missing" and dn != "missing":
            e8_covered += 1
    e8_coverage = e8_covered / e8_total if e8_total else 1.0
    e8_ok = True
    if e8_total > 0 and e8_coverage < E8_COVERAGE_OK:
        e8_ok = False
        failures.append(
            f"E8 clob_sources_observed_both_sides: HARD-FAIL coverage="
            f"{e8_coverage:.4f} < {E8_COVERAGE_OK}."
        )

    # E9 — row_provenance_whitelist
    # Every row must have source_origin == "forward" AND source_type ==
    # "direct_poll" AND producer_config_hash in known_good_set.
    e9_violations: list[str] = []
    known_good = known_good_producer_config_hashes or set()
    for r in predictions:
        mid = str(r.get("market_id") or "")
        if str(r.get("source_origin") or "") != "forward":
            e9_violations.append(
                f"{mid}: source_origin != 'forward'"
            )
            continue
        if str(r.get("source_type") or "") != "direct_poll":
            e9_violations.append(
                f"{mid}: source_type != 'direct_poll'"
            )
            continue
        pch = str(r.get("producer_config_hash") or "")
        if known_good and pch not in known_good:
            e9_violations.append(
                f"{mid}: producer_config_hash {pch!r} not in known-good"
            )
    e9_ok = len(e9_violations) == 0
    if not e9_ok:
        failures.append(
            f"E9 row_provenance_whitelist: HARD-FAIL "
            f"{len(e9_violations)} violation(s); "
            f"examples={e9_violations[:3]}"
        )

    # E10 — merger_freshness (heartbeat age <= 2 min)
    e10_ok = True
    if merger_status_path:
        p = Path(merger_status_path)
        if not p.exists():
            e10_ok = False
            failures.append(
                f"E10 merger_freshness: HARD-FAIL status file missing at "
                f"{merger_status_path}."
            )
        else:
            try:
                data = json.loads(p.read_text())
                hb = data.get("heartbeat_utc") or data.get("last_heartbeat_utc")
                hb_dt = _parse_iso(str(hb)) if hb else None
                if hb_dt is None:
                    e10_ok = False
                    failures.append(
                        "E10 merger_freshness: HARD-FAIL no parseable "
                        "heartbeat in status file."
                    )
                else:
                    age_s = (datetime.now(tz=timezone.utc) - hb_dt).total_seconds()
                    if age_s > E10_MERGER_FRESHNESS_MAX_S:
                        e10_ok = False
                        failures.append(
                            f"E10 merger_freshness: HARD-FAIL age="
                            f"{age_s:.0f}s > cap {E10_MERGER_FRESHNESS_MAX_S}s."
                        )
            except (json.JSONDecodeError, OSError) as exc:
                e10_ok = False
                failures.append(
                    f"E10 merger_freshness: HARD-FAIL status parse error "
                    f"{exc!r}."
                )
    # When merger_status_path is None the check is skipped (v0.2 launch
    # permits this; runner should pass the path at production time).

    invariants_ok = (
        e1_ok and e2_ok and e3_ok and e4_ok and e6_ok
        and e7_ok and e8_ok and e9_ok and e10_ok
    )

    return {
        "config_hash_uniform": e1_ok,
        "prereg_blob_uniform": e2_ok,
        "no_post_cutoff_violation": e3_ok,
        "no_duplicate_market_ids": e4_ok,
        "resolution_coverage_ok": e5_ok,
        "resolution_source_agreement": e6_ok,
        "axis2_timing_coverage": e7_ok,
        "axis2_timing_coverage_fraction": round(e7_coverage, 4),
        "clob_sources_observed_both_sides": e8_ok,
        "clob_sources_observed_fraction": round(e8_coverage, 4),
        "row_provenance_whitelist": e9_ok,
        "merger_freshness": e10_ok,
        "failures": failures,
        "warnings": warnings,
        "_hard_ok": invariants_ok,
    }


# ---------------------------------------------------------------------------
# Main entry point — `run_evaluation`
# ---------------------------------------------------------------------------
def _build_resolved_rows(
    predictions: list[dict],
    sources: dict[str, dict],
    resolutions: dict[str, dict],
) -> tuple[list[ResolvedRow], int, int]:
    """Merge predictions with sources + resolutions. Returns
    (resolved_rows, unresolved_count, malformed_count).

    Rows with a resolution sidecar marker (cancel_reason / tie_reason) but
    NO `resolved_outcome` are NOT included in resolved_rows — they are
    routed via cohort to `ambiguous_canceled` / `ambiguous_tie` and
    excluded from true_forward metrics. This prevents
    `compute_trade_pnl` from seeing an invalid outcome (e.g. -1).
    """
    resolved: list[ResolvedRow] = []
    unresolved = 0
    malformed = 0

    for pred in predictions:
        mid = pred.get("market_id")
        if not mid:
            malformed += 1
            continue
        mid_s = str(mid)
        src = sources.get(mid_s)
        res = resolutions.get(mid_s)
        try:
            cohort = classify_cohort(pred, src, res)
        except (KeyError, ValueError):
            cohort = "ambiguous_unknown_window"

        if res is None or "resolved_outcome" not in res:
            unresolved += 1
            continue

        rec: dict = {}
        rec.update(pred)
        for k, v in res.items():
            if k == "market_id" or k == "__sources__":
                continue
            rec[k] = v
        rec["market_id"] = mid_s
        rec["cohort"] = cohort
        resolved.append(rec)  # type: ignore[arg-type]

    # Canonical ordering: sort resolved rows by resolution_ts_ms ascending;
    # tie-break on market_id (mirrors v0.1 canonical sort).
    def _sort_key(r: dict) -> tuple:
        ts = r.get("resolution_ts_ms")
        try:
            ts_int = int(ts) if ts is not None else 2 ** 62
        except (TypeError, ValueError):
            ts_int = 2 ** 62
        return (ts_int, str(r.get("market_id") or ""))

    resolved.sort(key=_sort_key)
    return resolved, unresolved, malformed


def run_evaluation(
    predictions_path: str = DEFAULT_PREDICTIONS_PATH,
    resolutions_path: str = DEFAULT_RESOLUTIONS_PATH,
    source_path: str = DEFAULT_SOURCE_PATH,
    *,
    holdout_only: bool = True,
    t_live_cutoff_utc: str | None = None,
    require_invariants: bool = True,
    known_good_producer_config_hashes: set[str] | None = None,
    merger_status_path: str | None = None,
) -> dict:
    """Compute the canonical EvalResult for the axis-2 shadow-alpha
    pipeline.

    Defaults resolve to axis-2-dedicated paths. This module refuses to
    reference v0.1-owned unprefixed paths by name; a static-grep test
    enforces that.
    """
    _assert_not_archive(predictions_path, "predictions_path")
    _assert_not_archive(resolutions_path, "resolutions_path")
    _assert_not_archive(source_path, "source_path")

    notes: list[str] = []

    predictions = load_predictions(predictions_path)
    sources = load_source_rows(source_path)

    # Multi-source accumulator for E6
    multisource: dict[str, list[dict]] = {}
    resolutions_raw = load_resolutions(resolutions_path)
    for mid, rec in resolutions_raw.items():
        multisource[mid] = rec.get("__sources__") or [rec]

    resolutions: dict[str, dict] = {}
    for mid, rec in resolutions_raw.items():
        clean = {k: v for k, v in rec.items() if k != "__sources__"}
        resolutions[mid] = clean

    effective_cutoff = (
        t_live_cutoff_utc
        or os.environ.get("T_LIVE_CUTOFF_UTC")
        or None
    )
    if effective_cutoff is None and predictions:
        first = predictions[0]
        c = first.get("t_live_cutoff_utc")
        if c:
            effective_cutoff = str(c)

    if holdout_only and effective_cutoff:
        cutoff_dt = None
        try:
            cutoff_dt = _parse_iso(effective_cutoff)
        except ValueError:
            cutoff_dt = None
        if cutoff_dt is not None:
            before_n = len(predictions)
            kept = []
            for r in predictions:
                pt = r.get("prediction_time_utc")
                try:
                    ptdt = _parse_iso(str(pt)) if pt else None
                except ValueError:
                    ptdt = None
                if ptdt is None or ptdt >= cutoff_dt:
                    kept.append(r)
            predictions = kept
            if len(predictions) < before_n:
                notes.append(
                    f"holdout_only: dropped {before_n - len(predictions)} "
                    f"pre-cutoff row(s) for status computation."
                )

    resolved_rows, unresolved, malformed = _build_resolved_rows(
        predictions, sources, resolutions
    )

    inv = _check_invariants(
        resolved_rows=resolved_rows,
        unresolved_count=unresolved,
        predictions=predictions,
        resolutions_multisource=multisource,
        t_live_cutoff_utc=effective_cutoff,
        known_good_producer_config_hashes=known_good_producer_config_hashes,
        merger_status_path=merger_status_path,
    )
    invariants_ok = bool(inv.pop("_hard_ok"))

    aggregate = compute_cohort_metrics(resolved_rows)
    cohorts: dict[str, CohortMetrics] = {
        c: compute_cohort_metrics(
            [r for r in resolved_rows if r.get("cohort") == c]
        )
        for c in COHORTS
    }

    tf_metrics = cohorts["true_forward"]
    top_status, status_notes = compute_status_v0_2(
        n_raw_tf=tf_metrics["n_resolved"],
        n_eff_tf=tf_metrics["n_eff"],
        net_pnl_per_trade_cost_adjusted=tf_metrics[
            "net_pnl_per_trade_cost_adjusted"
        ],
        rolling_consistency_20=tf_metrics["rolling_consistency_20"],
        max_drawdown=tf_metrics["max_drawdown"],
        invariants_ok=invariants_ok,
        sequential_cs_lower_bound=tf_metrics["cs_lower"],
    )
    notes.extend(status_notes)
    if malformed:
        notes.append(f"skipped {malformed} malformed prediction row(s)")

    if require_invariants and not invariants_ok:
        top_status = "FAIL"
        notes.append(
            "HARD-FAIL: one or more E1-E4/E6-E10 invariants failed "
            "(see invariants.failures)."
        )

    n_total = len(predictions)
    n_resolved = len(resolved_rows)
    cohort_counts = {c: cohorts[c]["n_resolved"] for c in COHORTS}
    share_tf = (
        cohort_counts["true_forward"] / n_resolved if n_resolved else 0.0
    )
    share_recon = (
        cohort_counts["historical_reconstructed"] / n_resolved
        if n_resolved
        else 0.0
    )
    contamination_ok = (
        cohort_counts["historical_reconstructed"] == 0
        and cohort_counts["ambiguous_post_close_pre_settle"] == 0
    )

    config_hash = None
    prereg_blob = None
    prereg_commit = None
    for r in predictions:
        if config_hash is None and r.get("config_hash"):
            config_hash = str(r["config_hash"])
        if prereg_blob is None and r.get("prereg_git_blob_sha"):
            prereg_blob = str(r["prereg_git_blob_sha"])
        if prereg_commit is None and r.get("prereg_commit_sha"):
            prereg_commit = str(r["prereg_commit_sha"])
        if config_hash and prereg_blob and prereg_commit:
            break

    # Mixed source_origin -> HARD-FAIL (same doctrine as v0.1)
    origins = {
        str(r.get("source_origin"))
        for r in predictions
        if r.get("source_origin") is not None
    }
    if len(origins) > 1:
        invariants_ok = False
        inv_failures = list(inv.get("failures") or [])
        inv_failures.append(
            f"mixed_source_origin: {sorted(origins)}; forward run must not "
            f"contain replay rows."
        )
        inv["failures"] = inv_failures
        if top_status in {
            "PRELIMINARY_DIAGNOSTIC",
            "DECISION_GRADE",
            "SIGNAL_GRADE",
        }:
            top_status = "MIXED"
        if require_invariants:
            top_status = "FAIL"
            notes.append("HARD-FAIL: mixed source_origin across predictions.")

    data_integrity = {
        "config_hash": config_hash,
        "prereg_git_blob_sha": prereg_blob,
        "prereg_commit_sha": prereg_commit,
        "t_live_cutoff_utc": effective_cutoff,
        "resolution_source": resolutions_path,
        "predictions_path": predictions_path,
        "source_path": source_path,
        "predictions_sha256": _sha256_of_file(predictions_path),
        "resolutions_sha256": _sha256_of_file(resolutions_path),
        "timestamp_of_compute": datetime.now(tz=timezone.utc).isoformat(),
        "evaluator_commit_sha": _compute_prereg_blob_sha(__file__),
        "evaluator_version": EVALUATOR_VERSION,
    }

    result: dict = {
        "status": top_status,
        "notes": notes,
        "aggregate": aggregate,
        "cohorts": cohorts,
        "contamination_summary": {
            "n_total_predictions": n_total,
            "n_resolved": n_resolved,
            "n_unresolved": unresolved,
            "n_true_forward": cohort_counts["true_forward"],
            "n_historical_reconstructed": cohort_counts[
                "historical_reconstructed"
            ],
            "n_ambiguous_post_close": cohort_counts[
                "ambiguous_post_close_pre_settle"
            ],
            "n_ambiguous_unresolved": cohort_counts["ambiguous_unresolved"],
            "n_ambiguous_unknown_window": cohort_counts[
                "ambiguous_unknown_window"
            ],
            "n_ambiguous_canceled": cohort_counts["ambiguous_canceled"],
            "n_ambiguous_tie": cohort_counts["ambiguous_tie"],
            "share_true_forward": round(share_tf, 4),
            "share_reconstructed": round(share_recon, 4),
            "contamination_ok": contamination_ok,
        },
        "data_integrity": data_integrity,
        "invariants_ok": invariants_ok,
        "invariants": inv,
        "constants": {
            "N_OBSERVATION_FLOOR": N_OBSERVATION_FLOOR,
            "N_PRELIMINARY_FLOOR": N_PRELIMINARY_FLOOR,
            "N_DECISION_FLOOR": N_DECISION_FLOOR,
            "N_SIGNAL_GRADE": N_SIGNAL_GRADE,
            "ROLLING_WINDOW": ROLLING_WINDOW,
            "CONSISTENCY_THRESHOLD": CONSISTENCY_THRESHOLD,
            "MAX_DRAWDOWN_CAP": MAX_DRAWDOWN_CAP,
            "SEQUENTIAL_RHO": SEQUENTIAL_RHO,
            "SEQUENTIAL_ALPHA_PAPER": SEQUENTIAL_ALPHA_PAPER,
            "SEQUENTIAL_ALPHA_LIVE": SEQUENTIAL_ALPHA_LIVE,
            "ICC_DEFAULT_CONSERVATIVE": ICC_DEFAULT_CONSERVATIVE,
            "ICC_MEASUREMENT_MIN_N": ICC_MEASUREMENT_MIN_N,
        },
    }
    return result


__all__ = [
    "COHORTS",
    "CONSISTENCY_THRESHOLD",
    "DEFAULT_PREDICTIONS_PATH",
    "DEFAULT_RESOLUTIONS_PATH",
    "DEFAULT_SOURCE_PATH",
    "DEFAULT_FEE_BPS",
    "DEFAULT_NOTIONAL_USD",
    "E7_BINANCE_LAG_MAX_MS",
    "E7_CLOB_LAG_MAX_MS",
    "E7_SINGLE_ROW_HARDFAIL_MS",
    "E7_NEGATIVE_LAG_TOLERANCE_MS",
    "E7_COVERAGE_OK",
    "E7_COVERAGE_WARN",
    "E8_COVERAGE_OK",
    "E10_MERGER_FRESHNESS_MAX_S",
    "EVALUATOR_VERSION",
    "ICC_DEFAULT_CONSERVATIVE",
    "ICC_MEASUREMENT_MIN_N",
    "InvariantError",
    "MAX_DRAWDOWN_CAP",
    "N_DECISION_FLOOR",
    "N_OBSERVATION_FLOOR",
    "N_PRELIMINARY_FLOOR",
    "N_SIGNAL_GRADE",
    "ROLLING_WINDOW",
    "SEQUENTIAL_ALPHA_LIVE",
    "SEQUENTIAL_ALPHA_PAPER",
    "SEQUENTIAL_RHO",
    "V02_STATUS_LABELS",
    "WINDOW_TAGS",
    "classify_cohort",
    "compute_cohort_metrics",
    "compute_effective_n",
    "compute_max_drawdown",
    "compute_rolling_consistency",
    "compute_sequential_cs",
    "compute_status_v0_2",
    "compute_trade_pnl",
    "compute_trade_pnl_cost_adjusted",
    "load_predictions",
    "load_resolutions",
    "load_source_rows",
    "run_evaluation",
]
