"""
Wave 2 Shadow Alpha v0.1 — Unified Evaluator (library-only module).

This module is the single source of truth for shadow-alpha metrics. Both
the CLI at scripts/wave2_shadow_alpha_eval.py and the dashboard at
src/polybot/dashboard/btc5m_dashboard_v2.py import run_evaluation() and
render the returned EvalResult verbatim. Neither performs local math.

Contract per C10 v2 spec (Upload/analysis_opus47_2026-04-23/
C10_forward_only_shadow_rewrite_spec_v2.md):

- Frozen constants copied VERBATIM from
  scripts/wave2_shadow_alpha_eval.py:56-60.
- Cohort classifier copied VERBATIM from
  Upload/analysis_opus47_2026-04-23/C6_scratch/B_classifier.py:77-133
  (copied on 2026-04-23 by Agent D; do not mutate the rule set here —
  if the taxonomy must change, amend the pre-reg first).
- Status ladder gated to the `true_forward` cohort only per C10 v2 §7.4.
- 6 evaluator invariants (E1-E6) per C10 v2 §6: E1-E4 HARD-FAIL, E5
  SOFT-WARN, E6 HARD-FAIL.
- Archive-path guard: any path containing 'replay_archives/' is refused
  via InvariantError (M1).
- No import-time side effects. Pure library.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, TypedDict

# ---------------------------------------------------------------------------
# Frozen constants — copied VERBATIM from
# scripts/wave2_shadow_alpha_eval.py:56-60
# ---------------------------------------------------------------------------
N_DECISION_FLOOR: int = 50
ROLLING_WINDOW: int = 10
CONSISTENCY_THRESHOLD: float = 0.70
MAX_DRAWDOWN_CAP: float = 150.0
N_SIGNAL_GRADE: int = 500

# Canonical 5-cohort snake_case taxonomy (C10 v2 §1.2 / Fix 4)
COHORTS: tuple[str, ...] = (
    "true_forward",
    "ambiguous_post_close_pre_settle",
    "historical_reconstructed",
    "ambiguous_unresolved",
    "ambiguous_unknown_window",
)

DEFAULT_PREDICTIONS_PATH: str = "data/wave2_shadow_alpha_predictions.jsonl"
DEFAULT_RESOLUTIONS_PATH: str = "data/wave2_shadow_alpha_resolutions.jsonl"
DEFAULT_SOURCE_PATH: str = "data/wave2_shadow_alpha_source.jsonl"

EVALUATOR_VERSION: str = "1.0.0"

# Max window duration used by E5 resolution-coverage check. A prediction
# whose window is older than this bound should have a resolution row;
# otherwise a SOFT-WARN is emitted. 24h is conservative enough to cover
# any supported binary window (5m / 15m / daily).
_MAX_WINDOW_DURATION: timedelta = timedelta(days=1)


# ---------------------------------------------------------------------------
# Exceptions and typed dicts (contract per C10 v2 §7.2/§7.3)
# ---------------------------------------------------------------------------
class InvariantError(Exception):
    """Raised when the evaluator cannot honor a HARD invariant — e.g. an
    archive path is presented, or a caller passes obviously invalid input.
    Does NOT fire on data-integrity invariant failures; those surface as
    `status="FAIL"` inside an EvalResult with `invariants_ok == False`.
    """


class ResolvedRow(TypedDict, total=False):
    # Minimum fields required by compute_trade_pnl; extra fields are
    # allowed and ignored.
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
    cohort: str


class CohortMetrics(TypedDict):
    n_resolved: int
    gross_pnl: float
    net_pnl: float
    net_pnl_per_trade: float
    win_rate: float
    rolling_consistency_10: float
    max_drawdown: float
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
# Archive-path guard (M1 invariant)
# ---------------------------------------------------------------------------
def _assert_not_archive(path: str, label: str) -> None:
    """Reject any path under data/replay_archives/ in any component.
    Raises InvariantError on violation.
    """
    if not path:
        return
    p = Path(path)
    # Use resolved parts to defeat simple symlink games; also inspect the
    # raw string for lenient match.
    resolved = p.resolve()
    parts = list(resolved.parts)
    if "replay_archives" in parts or "replay_archives" in str(p):
        raise InvariantError(
            f"blocked_archive_path: {label}={path!r} resolves under "
            f"'replay_archives/'. The unified evaluator refuses to read "
            f"frozen replay artifacts per C10 v2 §8.4 (M1 invariant)."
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

    Schema per C10 v2 §5.3 expects: market_id, resolved_outcome,
    resolution_source, resolution_ts_ms, resolution_ts_utc,
    resolver_version, resolver_commit_sha, written_at_utc,
    window_close_expected_utc. Only market_id + resolved_outcome are
    required; extra fields are carried through.

    Dedup rule: within a single `resolution_source`, keep earliest
    `resolution_ts_ms` (mirrors C6 B_classifier).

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
        if not mid or "resolved_outcome" not in rec:
            continue
        mid = str(mid)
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
        # Later rows overwrite earlier ones; producer should dedup upstream.
        out[str(mid)] = rec
    return out


# ---------------------------------------------------------------------------
# Cohort classifier — copied VERBATIM from
# Upload/analysis_opus47_2026-04-23/C6_scratch/B_classifier.py:53-133 on
# 2026-04-23 by Agent D. The C6 source path lives outside src/polybot/
# and is not importable; copy-with-attribution is mandated by the task
# spec. DO NOT mutate the rule set here without a pre-reg amendment.
# ---------------------------------------------------------------------------
WINDOW_TAGS = (
    ("-updown-5m-", timedelta(minutes=5)),
    ("-updown-15m-", timedelta(minutes=15)),
    ("-up-or-down-", timedelta(hours=24)),  # daily "3pm-et" form
)


def _parse_iso(ts: str | None) -> datetime | None:
    if ts is None:
        return None
    # Source/prediction files use ISO-8601 with +00:00 offset.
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
    """Classify a Wave 2 Shadow Alpha v0 prediction into one of the 5
    canonical cohorts (C10 v2 §1.2):
      - 'true_forward'
      - 'ambiguous_post_close_pre_settle'
      - 'ambiguous_unresolved'
      - 'ambiguous_unknown_window'
      - 'historical_reconstructed'

    Rule set verbatim from C6 B_classifier.classify(). The `src` argument
    is nullable: when the source row is missing, we fall back to
    ambiguous_unknown_window (no slug -> no window class).
    """
    # Source row optional; the original C6 classifier required it because
    # it was paired 1:1. In the unified evaluator the source might be
    # missing when upstream is still warming up; treat absence as unknown
    # window (the C6 branch for missing slug already yields this cohort).
    if src is None:
        return "ambiguous_unknown_window"

    # --- integrity gates (fail loud, never misclassify silently) ---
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

    # --- window-close derivation ---
    window_close = _window_close(
        src["market_window_start_utc"], src["source_slug"]
    )
    if window_close is None:
        return "ambiguous_unknown_window"

    # --- resolution time derivation ---
    if res is None:
        return "ambiguous_unresolved"
    res_ms = res.get("resolution_ts_ms")
    if res_ms is None:
        return "ambiguous_unresolved"
    res_time = datetime.fromtimestamp(res_ms / 1000.0, tz=timezone.utc)

    # --- cohort cut (strict: before Binance candle close) ---
    if pred_time < window_close:
        return "true_forward"

    # --- loose bar: post-close but pre-settle ---
    if pred_time < res_time:
        return "ambiguous_post_close_pre_settle"

    # --- post-hoc ---
    return "historical_reconstructed"


# ---------------------------------------------------------------------------
# PnL math — copied VERBATIM from scripts/wave2_shadow_alpha_eval.py:143-210
# (frozen per pre-reg §5). DO NOT mutate arithmetic.
# ---------------------------------------------------------------------------
def compute_trade_pnl(rec: ResolvedRow) -> tuple[float, float]:
    """Return (gross_pnl, net_pnl) in USD for a single resolved trade.

    Binary market payoff:
        if predicted_side == 'UP':  gross = notional * (outcome - entry_price)
        if predicted_side == 'DOWN': gross = notional * ((1 - outcome) - (1 - entry_price))
                                         = notional * (entry_price - outcome)
    Fees: notional * fee_rate (taker, one-sided).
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
    fee_rate = float(rec.get("fee_rate", 0.02))
    fee_cost = notional * fee_rate
    net = gross - fee_cost
    return gross, net


def compute_rolling_consistency(
    net_pnls: list[float], window: int = ROLLING_WINDOW
) -> tuple[float, int, int]:
    """Return (pct_positive, positive_windows, total_windows).

    Windows are overlapping, size=window. A window is "positive" iff
    the sum of its net_pnls is strictly > 0. Ties break as non-positive.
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
    """Peak-to-trough drawdown of cumulative net PnL in USD.

    Returns a non-negative number (drawdown magnitude).
    """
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
# Cohort metric dispatch
# ---------------------------------------------------------------------------
def _zero_cohort_metrics() -> CohortMetrics:
    return {
        "n_resolved": 0,
        "gross_pnl": 0.0,
        "net_pnl": 0.0,
        "net_pnl_per_trade": 0.0,
        "win_rate": 0.0,
        "rolling_consistency_10": 0.0,
        "max_drawdown": 0.0,
        "final_status": "NO_DATA",
    }


def compute_cohort_metrics(rows: list[ResolvedRow]) -> CohortMetrics:
    """Compute the 8-field CohortMetrics over a list of resolved rows.
    `final_status` is the aggregate status ladder applied only to this
    cohort's metrics (informational; the top-level status uses
    compute_status() gated to true_forward).
    """
    if not rows:
        return _zero_cohort_metrics()

    gross_pnls: list[float] = []
    net_pnls: list[float] = []
    wins = 0
    for r in rows:
        try:
            g, n_pnl = compute_trade_pnl(r)
        except (KeyError, ValueError, TypeError):
            continue
        gross_pnls.append(g)
        net_pnls.append(n_pnl)
        if n_pnl > 0:
            wins += 1

    n_resolved = len(net_pnls)
    gross_pnl = sum(gross_pnls)
    net_pnl = sum(net_pnls)
    net_per_trade = net_pnl / n_resolved if n_resolved else 0.0
    win_rate = wins / n_resolved if n_resolved else 0.0
    rolling_pct, _pos, _tot = compute_rolling_consistency(net_pnls)
    max_dd = compute_max_drawdown(net_pnls)

    # Informational per-cohort status. True gate is compute_status() on
    # true_forward only.
    status, _notes = compute_status(
        n_resolved, net_per_trade, rolling_pct, max_dd,
        invariants_ok=True,
    )

    return {
        "n_resolved": n_resolved,
        "gross_pnl": round(gross_pnl, 4),
        "net_pnl": round(net_pnl, 4),
        "net_pnl_per_trade": round(net_per_trade, 4),
        "win_rate": round(win_rate, 4),
        "rolling_consistency_10": round(rolling_pct, 4),
        "max_drawdown": round(max_dd, 4),
        "final_status": status,
    }


def compute_status(
    n_tf: int,
    pnl_per_trade: float,
    rolling_pct: float,
    max_dd: float,
    invariants_ok: bool,
) -> tuple[str, list[str]]:
    """Status ladder per pre-reg §4, consuming `true_forward` metrics
    only (C10 v2 §7.4). Returns (status, notes).

    If `invariants_ok == False`, any PASS_* result downgrades to MIXED.
    """
    notes: list[str] = []
    if n_tf == 0:
        notes.append(
            "No resolved true_forward trades yet. Runner may not have "
            "launched (pre-reg §13 Section J Override), or no forward "
            "markets have resolved."
        )
        return "NO_DATA", notes
    if n_tf < N_DECISION_FLOOR:
        notes.append(
            f"n_true_forward={n_tf} < decision floor {N_DECISION_FLOOR}; "
            "no pass/fail claim."
        )
        return "INSUFFICIENT_SAMPLE", notes
    if max_dd > MAX_DRAWDOWN_CAP:
        notes.append(
            f"max_drawdown=${max_dd:.2f} > cap ${MAX_DRAWDOWN_CAP:.2f}; "
            "sticky failure per pre-reg §4."
        )
        return "FAIL_RISK_CAP", notes

    primary_ok = pnl_per_trade > 0
    consistency_ok = rolling_pct >= CONSISTENCY_THRESHOLD

    status = "FAIL"
    if primary_ok and consistency_ok:
        if n_tf >= N_SIGNAL_GRADE:
            status = "PASS_SIGNAL_GRADE"
        else:
            status = "PASS_PRELIMINARY"
            notes.append(
                f"PRELIMINARY only: n={n_tf} below signal-grade "
                f"threshold {N_SIGNAL_GRADE}."
            )
    elif primary_ok != consistency_ok:
        status = "MIXED"

    if not invariants_ok and status.startswith("PASS_"):
        notes.append(
            "invariants_ok=False; downgrading PASS -> MIXED per C10 v2 §7.4."
        )
        status = "MIXED"
    return status, notes


# ---------------------------------------------------------------------------
# Data-integrity helpers
# ---------------------------------------------------------------------------
def _compute_prereg_blob_sha(prereg_path: str | None) -> str | None:
    """Compute blob SHA of the pre-reg file via `git hash-object`. Returns
    None if the file is missing or git is unavailable. Used for drift
    detection (Fix 2 from C10 v2); NOT for invariant checks directly.
    """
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
) -> dict:
    """Compute evaluator invariants E1-E6 per C10 v2 §6.
    E1-E4 HARD-FAIL; E5 SOFT-WARN; E6 HARD-FAIL.
    Returns dict matching EvalResult.invariants schema.
    """
    failures: list[str] = []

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

    # E5 — resolution_coverage_ok (SOFT-WARN). Missing ids listed.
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
        failures.append(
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

    # `unresolved_count` is reported upstream but does not gate E5 by itself.
    _ = unresolved_count

    # invariants_ok: E1, E2, E3, E4, E6 are HARD; E5 is SOFT.
    invariants_ok = e1_ok and e2_ok and e3_ok and e4_ok and e6_ok

    return {
        "config_hash_uniform": e1_ok,
        "prereg_blob_uniform": e2_ok,
        "no_post_cutoff_violation": e3_ok,
        "no_duplicate_market_ids": e4_ok,
        "resolution_coverage_ok": e5_ok,
        "resolution_source_agreement": e6_ok,
        "failures": failures,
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
    (resolved_rows, unresolved_count, malformed_count). A `resolved_row`
    is one where resolutions has a matching market_id AND the prediction
    still contains the fields compute_trade_pnl needs.

    Each row gets a `cohort` field attached by classify_cohort().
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
        # Carry resolution fields (excluding market_id, preserved from pred)
        for k, v in res.items():
            if k == "market_id" or k == "__sources__":
                continue
            rec[k] = v
        rec["market_id"] = mid_s
        rec["cohort"] = cohort
        resolved.append(rec)  # type: ignore[arg-type]

    # Canonical ordering per C6 §5: sort resolved rows by resolution_ts_ms
    # ascending; tie-break on market_id. This fixes the path-dependent
    # drift between CLI (pred_time sort) and dashboard (insertion order),
    # and makes `max_drawdown` / `rolling_consistency_10` deterministic.
    def _sort_key(r: dict) -> tuple:
        ts = r.get("resolution_ts_ms")
        try:
            ts_int = int(ts) if ts is not None else 2**62
        except (TypeError, ValueError):
            ts_int = 2**62
        return (ts_int, str(r.get("market_id") or ""))
    resolved.sort(key=_sort_key)

    return resolved, unresolved, malformed


def _filter_true_forward(rows: list[ResolvedRow]) -> list[ResolvedRow]:
    return [r for r in rows if r.get("cohort") == "true_forward"]


def run_evaluation(
    predictions_path: str = DEFAULT_PREDICTIONS_PATH,
    resolutions_path: str = DEFAULT_RESOLUTIONS_PATH,
    source_path: str = DEFAULT_SOURCE_PATH,
    *,
    holdout_only: bool = True,
    t_live_cutoff_utc: str | None = None,
    require_invariants: bool = True,
) -> dict:
    """Compute the canonical EvalResult for the shadow-alpha pipeline.

    Parameters
    ----------
    predictions_path : str
        Path to wave2_shadow_alpha_predictions.jsonl. NO_DATA if missing.
    resolutions_path : str
        Path to wave2_shadow_alpha_resolutions.jsonl. Missing is treated
        as zero-resolution (everything unresolved).
    source_path : str
        Path to wave2_shadow_alpha_source.jsonl. Missing source means all
        cohorts fall back to ambiguous_unknown_window.
    holdout_only : bool, default True
        When True, rows with prediction_time_utc before the effective
        cutoff (argument override -> env T_LIVE_CUTOFF_UTC -> first row's
        t_live_cutoff_utc) are dropped before status computation. When
        False, all rows count toward aggregate + cohort metrics.
    t_live_cutoff_utc : str | None
        Explicit cutoff override. When provided, E3 enforces it.
    require_invariants : bool, default True
        When True, a HARD-FAIL invariant (E1-E4, E6) forces status="FAIL"
        and invariants_ok=False. When False (back-compat only), status is
        computed regardless but invariants_ok still reflects reality.

    Returns
    -------
    dict matching EvalResult TypedDict.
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

    # Drop the private key before downstream consumption
    resolutions: dict[str, dict] = {}
    for mid, rec in resolutions_raw.items():
        clean = {k: v for k, v in rec.items() if k != "__sources__"}
        resolutions[mid] = clean

    # Determine effective cutoff for E3 / holdout filter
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

    # Holdout filtering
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

    # --- Invariants ---
    inv = _check_invariants(
        resolved_rows=resolved_rows,
        unresolved_count=unresolved,
        predictions=predictions,
        resolutions_multisource=multisource,
        t_live_cutoff_utc=effective_cutoff,
    )
    invariants_ok = bool(inv.pop("_hard_ok"))

    # --- Metrics ---
    aggregate = compute_cohort_metrics(resolved_rows)
    cohorts: dict[str, CohortMetrics] = {
        c: compute_cohort_metrics(
            [r for r in resolved_rows if r.get("cohort") == c]
        )
        for c in COHORTS
    }

    # --- Top-level status (gated to true_forward, C10 v2 §7.4) ---
    tf_metrics = cohorts["true_forward"]
    top_status, status_notes = compute_status(
        n_tf=tf_metrics["n_resolved"],
        pnl_per_trade=tf_metrics["net_pnl_per_trade"],
        rolling_pct=tf_metrics["rolling_consistency_10"],
        max_dd=tf_metrics["max_drawdown"],
        invariants_ok=invariants_ok,
    )
    notes.extend(status_notes)
    if malformed:
        notes.append(f"skipped {malformed} malformed prediction row(s)")

    # Hard-fail on HARD invariants when requested
    if require_invariants and not invariants_ok:
        top_status = "FAIL"
        notes.append(
            "HARD-FAIL: one or more E1-E4/E6 invariants failed "
            "(see invariants.failures)."
        )

    # --- Contamination summary (informational) ---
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

    # --- Data integrity: hashes + origin ---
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

    # Detect mixed source_origin across predictions — HARD-FAIL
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
        if top_status.startswith("PASS_"):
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
            "share_true_forward": round(share_tf, 4),
            "share_reconstructed": round(share_recon, 4),
            "contamination_ok": contamination_ok,
        },
        "data_integrity": data_integrity,
        "invariants_ok": invariants_ok,
        "invariants": inv,
        "constants": {
            "N_DECISION_FLOOR": N_DECISION_FLOOR,
            "N_SIGNAL_GRADE": N_SIGNAL_GRADE,
            "ROLLING_WINDOW": ROLLING_WINDOW,
            "CONSISTENCY_THRESHOLD": CONSISTENCY_THRESHOLD,
            "MAX_DRAWDOWN_CAP": MAX_DRAWDOWN_CAP,
        },
    }
    return result


__all__ = [
    "COHORTS",
    "CONSISTENCY_THRESHOLD",
    "DEFAULT_PREDICTIONS_PATH",
    "DEFAULT_RESOLUTIONS_PATH",
    "DEFAULT_SOURCE_PATH",
    "EVALUATOR_VERSION",
    "InvariantError",
    "MAX_DRAWDOWN_CAP",
    "N_DECISION_FLOOR",
    "N_SIGNAL_GRADE",
    "ROLLING_WINDOW",
    "WINDOW_TAGS",
    "classify_cohort",
    "compute_cohort_metrics",
    "compute_max_drawdown",
    "compute_rolling_consistency",
    "compute_status",
    "compute_trade_pnl",
    "load_predictions",
    "load_resolutions",
    "load_source_rows",
    "run_evaluation",
]
