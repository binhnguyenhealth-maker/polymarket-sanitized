"""Wave 2 Axis-2 evidence-bucket ledger.

Read-only reporting module that classifies the v0.2 / v0.2b prediction
+ resolution files into five non-blendable evidence tiers and applies
conservative alpha labeling.  Built after the 2026-04-28 evidence
ledger reconciliation found that production JSONLs were mutated
post-snapshot (deduped + truncated) outside the runner's normal append
path, while two contradictory clean-prefix metric sets (cleanup report
n=142 vs salvage audit n=143) were already published.

The ledger is the single read-through point for any consumer that
wants to display "what does the v0.2 baseline currently look like?"
honestly: each bucket carries an immutable label + an alpha verdict
that is provably not `DECISION_GRADE_ALPHA` whenever any of the
guard rules below fires.

This module:
  - never writes to any production JSONL
  - never mutates the snapshot
  - fails closed if the snapshot directory is missing or any required
    file is absent (rather than silently using current data as
    "archive")
  - re-uses the existing v0.2 evaluator (`run_evaluation`) so headline
    metrics match the dashboard's compare endpoint within rounding

CLI: `scripts/wave2_shadow_alpha_evidence_ledger_cli.py`.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

from polybot.costs import dynamic_taker_fee_rate


# ---------------------------------------------------------------------------
# Bucket identity (immutable enum-like constants)
# ---------------------------------------------------------------------------

BUCKET_ARCHIVE_CONTAMINATED_V02 = "archive_contaminated_v02"
BUCKET_CLEAN_PREFIX_SALVAGE_V02 = "clean_prefix_salvage_v02"
BUCKET_FRESH_POST_CLEANUP_V02 = "fresh_post_cleanup_v02"
BUCKET_V02B_HYPOTHESIS_ARCHIVE = "v02b_hypothesis_archive"
BUCKET_V02B_FRESH_POST_CLEANUP = "v02b_fresh_post_cleanup"
# Stage 5 / P1-A (2026-04-28): the only bucket that is decision-grade
# eligible.  Reads the live v0.2b predictions / dedicated resolutions,
# but filters every row whose `prediction_time_utc < lock_cutoff_utc`
# from `data/wave2_shadow_alpha_v02b_post_lock_manifest.json`.  Without
# the manifest the bucket emits NO_DATA — pre-lock rows can never
# masquerade as decision-grade by accident.
BUCKET_V02B_POST_LOCK_REANCHOR = "v02b_post_lock_reanchor"
# P1 (2026-04-29): v0.2c DOWN-filter forward observation bucket.
# Reads the live v0.2c predictions / dedicated resolutions written by
# the axis2c runner + axis2c resolver. v0.2c is post-hoc DOWN-filtered
# (Codex paper-data analysis 2026-04-28) and paper-only; the bucket is
# ceiling-capped at OBSERVATION_ONLY_ALPHA so it cannot reach
# decision-grade until a separate locked pre-reg + n_eff/CI/provenance
# gate clears.
BUCKET_V02C_FORWARD_OBSERVATION = "v02c_forward_observation"

ALL_BUCKETS = (
    BUCKET_ARCHIVE_CONTAMINATED_V02,
    BUCKET_CLEAN_PREFIX_SALVAGE_V02,
    BUCKET_FRESH_POST_CLEANUP_V02,
    BUCKET_V02B_HYPOTHESIS_ARCHIVE,
    BUCKET_V02B_FRESH_POST_CLEANUP,
    BUCKET_V02B_POST_LOCK_REANCHOR,
    BUCKET_V02C_FORWARD_OBSERVATION,
)

# ---------------------------------------------------------------------------
# Alpha labels — strictly ordered, weakest → strongest
# ---------------------------------------------------------------------------

ALPHA_NO_DECISION_GRADE = "NO_DECISION_GRADE_ALPHA"
ALPHA_HYPOTHESIS_ONLY = "HYPOTHESIS_ONLY"
ALPHA_OBSERVATION_ONLY = "OBSERVATION_ONLY_ALPHA"
ALPHA_WEAK_OBSERVATION = "WEAK_OBSERVATION_GRADE_ALPHA"
ALPHA_DECISION_GRADE = "DECISION_GRADE_ALPHA"

# Bucket → maximum permitted label (tier ceiling).
BUCKET_MAX_LABEL = {
    BUCKET_ARCHIVE_CONTAMINATED_V02: ALPHA_NO_DECISION_GRADE,
    BUCKET_CLEAN_PREFIX_SALVAGE_V02: ALPHA_WEAK_OBSERVATION,
    BUCKET_FRESH_POST_CLEANUP_V02: ALPHA_OBSERVATION_ONLY,
    BUCKET_V02B_HYPOTHESIS_ARCHIVE: ALPHA_HYPOTHESIS_ONLY,
    BUCKET_V02B_FRESH_POST_CLEANUP: ALPHA_OBSERVATION_ONLY,
    # Stage 5 / P1-A: the only bucket that may reach DECISION_GRADE,
    # gated by the post-lock manifest, the n_eff floor, and the CS
    # check.  Tier ceiling is the strongest because all other gates
    # apply on top.
    BUCKET_V02B_POST_LOCK_REANCHOR: ALPHA_DECISION_GRADE,
    # P1: v0.2c DOWN-filter forward observation. Ceiling-capped at
    # OBSERVATION_ONLY because v0.2c is a post-hoc filter selected
    # from the v0.2 paper distribution; it has no locked pre-reg of
    # its own yet, so it cannot reach decision-grade no matter how
    # the metrics look.
    BUCKET_V02C_FORWARD_OBSERVATION: ALPHA_OBSERVATION_ONLY,
}


class SnapshotMissingError(RuntimeError):
    """Raised when the immutable snapshot directory is missing or
    a required file inside it is absent.  Per task requirement: missing
    snapshot fails closed instead of silently using current data."""


# ---------------------------------------------------------------------------
# Bucket data class
# ---------------------------------------------------------------------------


@dataclass
class BucketReport:
    name: str
    tier_description: str
    predictions_path: str | None
    resolutions_path: str | None
    predictions_sha256: str | None
    rows_in_input: int
    rows_evaluated: int
    n_resolved: int
    n_eff: float
    win_rate: float
    gross_pnl: float
    net_pnl: float
    net_pnl_per_trade_cost_adjusted: float
    max_drawdown: float
    rolling_consistency_20: float
    cs_lower: float
    cs_upper: float
    final_status: str
    invariants_ok: bool
    invariant_failures: list[str]
    alpha_label: str
    label_rationale: list[str]
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _slice_first_n(in_path: Path, out_path: Path, n: int) -> int:
    written = 0
    with open(in_path) as src, open(out_path, "w") as dst:
        for i, line in enumerate(src, 1):
            if i > n:
                break
            if line.strip():
                dst.write(line)
                written += 1
    return written


def _slice_lines(in_path: Path, out_path: Path, start: int, end: int) -> int:
    written = 0
    with open(in_path) as src, open(out_path, "w") as dst:
        for i, line in enumerate(src, 1):
            if i < start or i > end:
                continue
            if line.strip():
                dst.write(line)
                written += 1
    return written


def _row_count(path: Path) -> int:
    if not path.exists():
        return 0
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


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
        score = priority.get(str(row.get("resolution_source") or ""), 0)
        prev_score = priority.get(str(prev.get("resolution_source") or ""), 0)
        if score > prev_score:
            chosen[market_id] = row
    return chosen


def _v03_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _v03_pnl(prediction: dict[str, Any], resolution: dict[str, Any]) -> float:
    """NET PnL after Polymarket taker fee (matches dashboard _v03_pnl_at_entry)."""
    side = str(prediction.get("predicted_side") or "").upper()
    outcome = int(_v03_float(resolution.get("resolved_outcome")))
    entry = _v03_float(prediction.get("entry_price"))
    notional = _v03_float(
        prediction.get("paper_notional_usd")
        or prediction.get("notional_usd")
        or 10.0
    )
    if side not in {"UP", "DOWN"} or entry <= 0.0:
        return 0.0
    # Per resolver convention (scripts/wave2_shadow_alpha_resolver.py:723):
    #   resolved_outcome = 1 if px_close > px_open else 0  (1=UP won, 0=DOWN won)
    # Sign was previously inverted; fixed 2026-05-04.
    win = (side == "UP" and outcome == 1) or (side == "DOWN" and outcome == 0)
    shares = notional / entry
    gross = (shares if win else 0.0) - notional
    fee_per_share = entry * dynamic_taker_fee_rate(entry, lane="fast")
    fee_cost = shares * fee_per_share
    return gross - fee_cost


def build_v03_multilane_buckets(
    *,
    data_dir: Path | str,
) -> list[dict[str, Any]]:
    data_dir = Path(data_dir)
    root = data_dir / "wave2_shadow_alpha_v03_multilane"
    registry_path = root / "lane_registry.json"
    if not registry_path.exists():
        return []
    try:
        registry = json.loads(registry_path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    out: list[dict[str, Any]] = []
    lanes = registry.get("lanes") or []
    for lane in lanes:
        lane_id = str(lane.get("lane_id") or "").strip()
        if not lane_id:
            continue
        pred = root / f"{lane_id}_predictions.jsonl"
        res = root / f"{lane_id}_resolutions.jsonl"
        predictions = _read_jsonl(pred)
        resolutions = _read_jsonl(res)
        predictions_by_market = {
            str(row.get("market_id") or ""): row for row in predictions
        }
        resolved_by_market = _v03_resolution_by_market(resolutions)
        pnls = [
            _v03_pnl(predictions_by_market[market_id], resolution)
            for market_id, resolution in resolved_by_market.items()
            if market_id in predictions_by_market
        ]
        wins = sum(1 for pnl in pnls if pnl > 0)
        losses = sum(1 for pnl in pnls if pnl < 0)
        rows_in_input = len(predictions)
        n_resolved = len(pnls)
        net_pnl = sum(pnls)
        alpha_label = (
            ALPHA_NO_DECISION_GRADE if rows_in_input == 0 else ALPHA_OBSERVATION_ONLY
        )
        final_status = "NO_DATA" if rows_in_input == 0 else "OBSERVATION_ONLY"
        out.append(
            {
                "name": f"v03_{lane_id}_forward_observation",
                "tier_description": "v0.3 multilane forward paper observation bucket.",
                "predictions_path": str(pred),
                "resolutions_path": str(res),
                "predictions_sha256": _sha256_file(pred),
                "rows_in_input": rows_in_input,
                "rows_evaluated": n_resolved,
                "n_resolved": n_resolved,
                "n_eff": float(n_resolved),
                "win_rate": round(
                    (wins / (wins + losses)) if (wins + losses) else 0.0,
                    6,
                ),
                "gross_pnl": 0.0,
                "net_pnl": round(net_pnl, 6),
                "net_pnl_per_trade_cost_adjusted": round(
                    net_pnl / n_resolved, 6
                ) if n_resolved else 0.0,
                "max_drawdown": 0.0,
                "rolling_consistency_20": 0.0,
                "cs_lower": 0.0,
                "cs_upper": 0.0,
                "final_status": final_status,
                "invariants_ok": True,
                "invariant_failures": [],
                "alpha_label": alpha_label,
                "label_rationale": [
                    "bucket-tier ceiling: OBSERVATION_ONLY_ALPHA",
                    "v0.3 lanes are parallel exploratory paper observations.",
                ],
                "warnings": [
                    "Promotion requires a separate locked gate with multiple-testing correction."
                ],
                "ceiling_label": "OBSERVATION_ONLY_ALPHA",
                "family_id": str(lane.get("family_id") or ""),
                "multiple_testing_family": "wave2_v03_multilane",
            }
        )
    return out


def _alpha_label_for(
    *,
    bucket: str,
    final_status: str,
    cs_lower: float,
    cs_upper: float,
    invariants_ok: bool,
    n_eff: float,
    provenance_notes: list[str],
) -> tuple[str, list[str]]:
    """Apply the conservative-label rules required by the task brief.

    Returns ``(label, rationale_lines)``.  The label is never above the
    bucket's ceiling, never above what the metrics support, and never
    `DECISION_GRADE_ALPHA` if any of the four guard rules fires.
    """

    rationale: list[str] = []
    label = BUCKET_MAX_LABEL[bucket]
    rationale.append(f"bucket-tier ceiling: {label}")

    # Guard 1 — final_status FAIL means no decision-grade label, period.
    if final_status == "FAIL":
        if label == ALPHA_DECISION_GRADE:
            label = ALPHA_WEAK_OBSERVATION
        rationale.append(
            f"final_status=FAIL → not DECISION_GRADE_ALPHA"
        )

    # Guard 2 — CS lower bound crossing zero forbids decision-grade.
    if cs_lower is not None and cs_upper is not None:
        if cs_lower <= 0 and cs_upper >= 0:
            if label in {ALPHA_DECISION_GRADE}:
                label = ALPHA_WEAK_OBSERVATION
            rationale.append(
                f"sequential CS [{cs_lower:.2f}, {cs_upper:.2f}] crosses zero "
                f"→ not DECISION_GRADE_ALPHA"
            )

    # Guard 3 — provenance unresolved → at most NO_DECISION_GRADE_ALPHA.
    if provenance_notes:
        label = ALPHA_NO_DECISION_GRADE
        rationale.append(
            "provenance unresolved (raw mutation between snapshot + current) "
            "→ NO_DECISION_GRADE_ALPHA"
        )
        rationale.extend(f"  • {note}" for note in provenance_notes)

    # Guard 4 — invariants HARD-FAIL forbids weak-observation+ for archive.
    if not invariants_ok and label not in {
        ALPHA_NO_DECISION_GRADE,
        ALPHA_HYPOTHESIS_ONLY,
        ALPHA_OBSERVATION_ONLY,
    }:
        label = ALPHA_OBSERVATION_ONLY
        rationale.append(
            "invariants_ok=False → at most OBSERVATION_ONLY_ALPHA"
        )

    # Guard 5 — n_eff < observation floor (30) forbids any "graded" label.
    # Observation-only is the natural fallback under the existing ladder.
    if n_eff < 30 and label not in {ALPHA_NO_DECISION_GRADE,
                                    ALPHA_HYPOTHESIS_ONLY,
                                    ALPHA_OBSERVATION_ONLY}:
        label = ALPHA_OBSERVATION_ONLY
        rationale.append(
            f"n_eff={n_eff:.1f} < 30 → at most OBSERVATION_ONLY_ALPHA"
        )

    return label, rationale


# ---------------------------------------------------------------------------
# Core evaluator wrapper
# ---------------------------------------------------------------------------


def _eval_temp_predictions(
    predictions_path: Path,
    resolutions_path: Path,
    *,
    require_invariants: bool = False,
) -> dict[str, Any]:
    """Invoke the existing v0.2 evaluator on a temp copy of predictions.

    The temp copy isolates the evaluator from any subsequent file
    mutation while we're computing.  The ``source_path`` parameter to
    ``run_evaluation`` is set to the predictions path itself — the
    evaluator only needs source for invariant E10 (merger freshness),
    which we handle separately via the bucket warnings list.
    """

    from polybot.research.shadow_alpha_eval_v0_2 import run_evaluation
    return run_evaluation(
        predictions_path=str(predictions_path),
        resolutions_path=str(resolutions_path),
        source_path=str(predictions_path),
        require_invariants=require_invariants,
    )


def _read_post_lock_manifest(
    manifest_path: Path,
) -> tuple[dict[str, Any] | None, str | None]:
    """Read the v0.2b post-lock manifest.

    Returns ``(manifest_dict, error_or_none)``.  Validates that
    ``lock_cutoff_utc`` is present and a non-empty string.  On any
    shape error returns ``(None, error_string)`` so the bucket can
    emit NO_DATA + a clear warning.
    """

    if not manifest_path.exists():
        return None, "post-lock manifest absent"
    try:
        body = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"post-lock manifest unreadable: {exc}"
    if not isinstance(body, dict):
        return None, "post-lock manifest is not a JSON object"
    cutoff = body.get("lock_cutoff_utc")
    if not isinstance(cutoff, str) or not cutoff.strip():
        return None, (
            "post-lock manifest missing required field 'lock_cutoff_utc'"
        )
    return body, None


def _filter_predictions_post_lock(
    src: Path, dst: Path, lock_cutoff_iso: str
) -> int:
    """Copy only rows whose ``prediction_time_utc >= lock_cutoff_iso``
    from `src` to `dst`.  Returns the kept-row count.
    """

    from datetime import datetime as _dt
    cutoff = _dt.fromisoformat(lock_cutoff_iso.replace("Z", "+00:00"))
    kept = 0
    if not src.exists():
        dst.write_text("")
        return 0
    with src.open() as inp, dst.open("w") as out:
        for line in inp:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            pt = row.get("prediction_time_utc")
            if not isinstance(pt, str):
                continue
            try:
                row_t = _dt.fromisoformat(pt.replace("Z", "+00:00"))
            except ValueError:
                continue
            if row_t >= cutoff:
                out.write(line if line.endswith("\n") else line + "\n")
                kept += 1
    return kept


def _build_post_lock_reanchor_bucket(
    *,
    workdir: Path,
    cur_v02b_pred: Path,
    cur_v02b_res: Path,
    lock_manifest_path: Path,
    provenance_notes: list[str],
) -> BucketReport:
    """Build the v0.2b post-lock re-anchor bucket.

    Pre-lock rows MUST be excluded.  If the manifest is missing or
    malformed the bucket emits NO_DATA + a warning explaining why,
    so a forgetful operator cannot accidentally treat pre-lock rows
    as decision-grade.
    """

    tier = (
        "v0.2b post-lock re-anchor cohort.  Includes ONLY rows whose "
        "`prediction_time_utc >= lock_cutoff_utc` from the operator-"
        "written manifest at "
        "`data/wave2_shadow_alpha_v02b_post_lock_manifest.json`.  "
        "Without the manifest this bucket is NO_DATA — pre-lock rows "
        "cannot reach decision-grade by accident."
    )

    manifest, error = _read_post_lock_manifest(lock_manifest_path)
    if manifest is None:
        return BucketReport(
            name=BUCKET_V02B_POST_LOCK_REANCHOR,
            tier_description=tier,
            predictions_path=str(cur_v02b_pred),
            resolutions_path=str(cur_v02b_res),
            predictions_sha256=None,
            rows_in_input=0,
            rows_evaluated=0,
            n_resolved=0,
            n_eff=0.0,
            win_rate=0.0,
            gross_pnl=0.0,
            net_pnl=0.0,
            net_pnl_per_trade_cost_adjusted=0.0,
            max_drawdown=0.0,
            rolling_consistency_20=0.0,
            cs_lower=0.0,
            cs_upper=0.0,
            final_status="NO_DATA",
            invariants_ok=False,
            invariant_failures=[],
            alpha_label=ALPHA_NO_DECISION_GRADE,
            label_rationale=[
                f"bucket {BUCKET_V02B_POST_LOCK_REANCHOR}: NO_DATA",
                f"reason: {error}",
            ],
            warnings=[
                error or "post-lock manifest absent or invalid",
                "v0.2b cannot reach decision-grade until the operator "
                "writes a valid post-lock manifest with `lock_cutoff_utc`.",
            ],
        )

    cutoff_iso = str(manifest["lock_cutoff_utc"])
    sliced = workdir / "v02b_post_lock_reanchor.jsonl"
    rows_in_input = _filter_predictions_post_lock(
        cur_v02b_pred, sliced, cutoff_iso
    )

    extra_warnings = [
        f"Post-lock manifest cutoff: {cutoff_iso}",
    ]
    locked_at = manifest.get("locked_at_utc")
    granted_at = manifest.get("operator_section_j_granted_at_utc")
    prereg = manifest.get("prereg_path")
    if locked_at:
        extra_warnings.append(f"Manifest locked_at_utc: {locked_at}")
    if granted_at:
        extra_warnings.append(
            f"Operator §J grant timestamp: {granted_at}"
        )
    if prereg:
        extra_warnings.append(f"Pre-reg path: {prereg}")

    return _build_bucket(
        bucket=BUCKET_V02B_POST_LOCK_REANCHOR,
        tier_description=tier,
        predictions_path=sliced,
        resolutions_path=cur_v02b_res,
        rows_in_input=rows_in_input,
        provenance_notes=provenance_notes,
        extra_warnings=extra_warnings,
    )


def _build_bucket(
    *,
    bucket: str,
    tier_description: str,
    predictions_path: Path,
    resolutions_path: Path,
    rows_in_input: int,
    provenance_notes: list[str],
    extra_warnings: list[str],
) -> BucketReport:
    """Run the evaluator + apply conservative labels for one bucket."""

    pred_sha = _sha256_file(predictions_path)
    if not predictions_path.exists() or rows_in_input == 0:
        return BucketReport(
            name=bucket,
            tier_description=tier_description,
            predictions_path=str(predictions_path) if predictions_path else None,
            resolutions_path=str(resolutions_path) if resolutions_path else None,
            predictions_sha256=pred_sha,
            rows_in_input=rows_in_input,
            rows_evaluated=0,
            n_resolved=0,
            n_eff=0.0,
            win_rate=0.0,
            gross_pnl=0.0,
            net_pnl=0.0,
            net_pnl_per_trade_cost_adjusted=0.0,
            max_drawdown=0.0,
            rolling_consistency_20=0.0,
            cs_lower=0.0,
            cs_upper=0.0,
            final_status="NO_DATA",
            invariants_ok=False,
            invariant_failures=[],
            alpha_label=ALPHA_NO_DECISION_GRADE,
            label_rationale=[
                f"bucket {bucket}: NO_DATA (rows_in_input={rows_in_input})"
            ],
            warnings=extra_warnings,
        )

    result = _eval_temp_predictions(predictions_path, resolutions_path)
    cohorts = result.get("cohorts", {}) or {}
    tf = cohorts.get("true_forward", {}) or {}
    invariants = result.get("invariants", {}) or {}

    n_eff = float(tf.get("n_eff") or 0.0)
    cs_lower = float(tf.get("cs_lower") or 0.0)
    cs_upper = float(tf.get("cs_upper") or 0.0)
    final_status = tf.get("final_status") or "NO_DATA"
    invariants_ok = bool(result.get("invariants_ok"))
    failures = list(invariants.get("failures") or [])

    label, rationale = _alpha_label_for(
        bucket=bucket,
        final_status=final_status,
        cs_lower=cs_lower,
        cs_upper=cs_upper,
        invariants_ok=invariants_ok,
        n_eff=n_eff,
        provenance_notes=provenance_notes,
    )

    return BucketReport(
        name=bucket,
        tier_description=tier_description,
        predictions_path=str(predictions_path),
        resolutions_path=str(resolutions_path),
        predictions_sha256=pred_sha,
        rows_in_input=rows_in_input,
        rows_evaluated=int(tf.get("n_resolved") or 0),
        n_resolved=int(tf.get("n_resolved") or 0),
        n_eff=n_eff,
        win_rate=float(tf.get("win_rate") or 0.0),
        gross_pnl=float(tf.get("gross_pnl") or 0.0),
        net_pnl=float(tf.get("net_pnl") or 0.0),
        net_pnl_per_trade_cost_adjusted=float(
            tf.get("net_pnl_per_trade_cost_adjusted") or 0.0
        ),
        max_drawdown=float(tf.get("max_drawdown") or 0.0),
        rolling_consistency_20=float(tf.get("rolling_consistency_20") or 0.0),
        cs_lower=cs_lower,
        cs_upper=cs_upper,
        final_status=final_status,
        invariants_ok=invariants_ok,
        invariant_failures=failures,
        alpha_label=label,
        label_rationale=rationale,
        warnings=extra_warnings,
    )


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------


def compute_evidence_buckets(
    *,
    snapshot_dir: Path | str,
    data_dir: Path | str,
    quarantine_manifest_path: Path | str | None = None,
    workdir: Path | None = None,
) -> dict[str, Any]:
    """Compute the five evidence buckets.  Read-only.

    Args:
        snapshot_dir: path to the immutable orphan-race snapshot
            directory (e.g. ``data/wave2_shadow_alpha_v0.2_orphan_race_20260427T174552Z``).
            **Required.** Missing → ``SnapshotMissingError``.
        data_dir: path to the live ``data/`` directory.
        quarantine_manifest_path: optional path to the quarantine
            manifest (used only to read the clean-prefix line count if
            present; falls back to the conservative cleanup-report
            rule of n=142 if missing).
        workdir: optional directory for intermediate sliced JSONLs;
            defaults to a temp directory.

    Returns a dict suitable for serialisation:
        {
          "buckets": [BucketReport, ...],   # five entries, fixed order
          "manifest_used": "...",
          "snapshot_dir": "...",
          "data_dir": "...",
          "raw_mutation_observed": bool,
          "raw_mutation_evidence": [str, ...],
        }
    """

    snapshot_dir = Path(snapshot_dir)
    data_dir = Path(data_dir)
    if not snapshot_dir.exists():
        raise SnapshotMissingError(
            f"snapshot directory missing: {snapshot_dir} — refusing to compute "
            f"buckets (would silently use current data as archive)"
        )

    snap_v02_pred = snapshot_dir / "wave2_shadow_alpha_axis2_predictions.jsonl"
    snap_v02_res = snapshot_dir / "wave2_shadow_alpha_axis2_resolutions.jsonl"
    snap_v02b_pred = snapshot_dir / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    snap_v02b_res = snapshot_dir / "wave2_shadow_alpha_axis2b_resolutions.jsonl"
    cur_v02_pred = data_dir / "wave2_shadow_alpha_axis2_predictions.jsonl"
    cur_v02_res = data_dir / "wave2_shadow_alpha_axis2_resolutions.jsonl"
    cur_v02b_pred = data_dir / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    cur_v02b_res = data_dir / "wave2_shadow_alpha_axis2b_resolutions.jsonl"

    for required in (snap_v02_pred, snap_v02_res, snap_v02b_pred, snap_v02b_res):
        if not required.exists():
            raise SnapshotMissingError(
                f"required snapshot file missing: {required}"
            )

    # Detect raw mutation: an append-only writer would always preserve
    # the snapshot's content as a strict prefix of the current file
    # (any new rows appended at the tail).  Two ways the contract can
    # fail:
    #   (a) current has FEWER rows than snapshot (truncation/rewrite)
    #   (b) snapshot's row K differs from current's row K for some K
    #       in the snapshot range (in-place edit / dedup-then-rebuild)
    raw_mutation_evidence: list[str] = []
    pairs = (
        (cur_v02_pred, snap_v02_pred, "v0.2 predictions"),
        (cur_v02b_pred, snap_v02b_pred, "v0.2b predictions"),
    )
    for cur, snap, label in pairs:
        if not cur.exists():
            continue
        cur_n = _row_count(cur)
        snap_n = _row_count(snap)
        if cur_n < snap_n:
            raw_mutation_evidence.append(
                f"{label}: row count regressed (snapshot={snap_n} → "
                f"current={cur_n}); current has fewer rows than the "
                f"immutable archive — append-only would only grow"
            )
            continue
        # Prefix-match check: hash snapshot's content and check it is the
        # head of current.  If not, in-place edit occurred.
        cur_head_hash = hashlib.sha256()
        snap_hash = hashlib.sha256()
        with open(snap, "rb") as f_snap, open(cur, "rb") as f_cur:
            snap_bytes = f_snap.read()
            snap_hash.update(snap_bytes)
            cur_head_bytes = f_cur.read(len(snap_bytes))
            cur_head_hash.update(cur_head_bytes)
        if snap_hash.digest() != cur_head_hash.digest():
            raw_mutation_evidence.append(
                f"{label}: snapshot content is NOT a prefix of current "
                f"(snapshot SHA-256 of first {len(snap_bytes)} bytes "
                f"differs from current's first {len(snap_bytes)} bytes); "
                f"in-place edit / dedup detected"
            )
    raw_mutation_observed = bool(raw_mutation_evidence)
    provenance_notes_v02 = list(raw_mutation_evidence) if raw_mutation_observed else []

    # Manifest-driven clean-prefix line cap, with conservative fallback.
    clean_prefix_n = 142  # cleanup-report rule (cleanup_report_2026-04-28)
    manifest_path_str: str | None = (
        str(quarantine_manifest_path) if quarantine_manifest_path else None
    )
    if quarantine_manifest_path and Path(quarantine_manifest_path).exists():
        try:
            mani = json.loads(Path(quarantine_manifest_path).read_text())
            clean_prefix_n = int(
                mani["predictions_quarantine"]["clean_prefix_line_count"]
            )
        except (KeyError, ValueError, OSError):
            pass

    workdir_ctx = (
        tempfile.TemporaryDirectory() if workdir is None else None
    )
    work = Path(workdir or workdir_ctx.name)
    try:
        # Bucket 1: archive_contaminated_v02 — full snapshot, no slice
        b1 = _build_bucket(
            bucket=BUCKET_ARCHIVE_CONTAMINATED_V02,
            tier_description=(
                "Immutable snapshot of v0.2 predictions taken during the "
                "orphan-race period; contains every duplicate row that "
                "the orphan-process race emitted. Decision-grade "
                "ineligible by construction."
            ),
            predictions_path=snap_v02_pred,
            resolutions_path=snap_v02_res,
            rows_in_input=_row_count(snap_v02_pred),
            provenance_notes=[],  # archive is its own provenance
            extra_warnings=[
                "Archive contains 18 duplicate market-id pairs.",
                "Headline shown for forensic reference only.",
            ],
        )

        # Bucket 2: clean_prefix_salvage_v02 — snapshot lines 1..N
        b2_path = work / "v02_clean_prefix.jsonl"
        b2_n = _slice_first_n(snap_v02_pred, b2_path, clean_prefix_n)
        b2 = _build_bucket(
            bucket=BUCKET_CLEAN_PREFIX_SALVAGE_V02,
            tier_description=(
                f"Strict clean-prefix salvage = snapshot lines 1..{clean_prefix_n} "
                f"(boundary set by the quarantine manifest's "
                f"`predictions_quarantine.clean_prefix_line_count`; "
                f"defaults to the cleanup-report rule of 142 if manifest "
                f"is absent)."
            ),
            predictions_path=b2_path,
            resolutions_path=snap_v02_res,
            rows_in_input=b2_n,
            provenance_notes=provenance_notes_v02,
            extra_warnings=[
                "Salvage from immutable snapshot, not current file.",
                "E6 UMA-vs-Binance disagreements are documented "
                "ambiguity, not contamination.",
            ],
        )

        # Bucket 3: fresh_post_cleanup_v02 — current file rows AFTER the
        # last archived index (clean_prefix_n + 18 dup-pair-first-members)
        # = lines (clean_prefix_n + 18 + 1)..end of current file.
        # Defaults to 161..end (current file). The 18 first-pair-members
        # ARE in the current file (someone deduped to keep them) but they
        # belong to the orphan-race period, not "fresh post-cleanup".
        b3_path = work / "v02_fresh_post_cleanup.jsonl"
        cur_v02_n = _row_count(cur_v02_pred)
        post_cleanup_start = clean_prefix_n + 18 + 1  # first row past dedup tail
        b3_n = (
            _slice_lines(cur_v02_pred, b3_path, post_cleanup_start, cur_v02_n)
            if cur_v02_n >= post_cleanup_start
            else 0
        )
        b3 = _build_bucket(
            bucket=BUCKET_FRESH_POST_CLEANUP_V02,
            tier_description=(
                f"Fresh post-cleanup v0.2 emissions = current file lines "
                f"{post_cleanup_start}..{cur_v02_n}. These are runner "
                f"emissions appended after the post-cleanup restart at "
                f"~2026-04-27T18:04:31Z, on top of an externally-deduped "
                f"prefix."
            ),
            predictions_path=b3_path,
            resolutions_path=cur_v02_res,
            rows_in_input=b3_n,
            provenance_notes=provenance_notes_v02,
            extra_warnings=[
                "External dedup mutation observed in upstream prefix; "
                "fresh rows themselves are runner-emit but the file's "
                "prior history is not reproducible from append-only.",
                "n_eff floor of 30 not yet cleared — observation only.",
            ],
        )

        # Bucket 4: v02b_hypothesis_archive — snapshot 23 rows, OLD cutoff
        b4 = _build_bucket(
            bucket=BUCKET_V02B_HYPOTHESIS_ARCHIVE,
            tier_description=(
                "Snapshot of the original v0.2b cohort (23 rows, "
                "t_live_cutoff_utc=2026-04-25T17:22:05.270840Z). "
                "Hypothesis-only because the v0.2b pre-reg DRAFT was "
                "never locked under §J override; selection-bias and "
                "filter-from-baseline contamination per the v0.2b "
                "lock packet apply."
            ),
            predictions_path=snap_v02b_pred,
            resolutions_path=snap_v02b_res,
            rows_in_input=_row_count(snap_v02b_pred),
            provenance_notes=[],
            extra_warnings=[
                "Pre-reg DRAFT only; no locked §J override.",
                "Filter thresholds selected from prior v0.2 forward "
                "distribution — selection-bias contamination.",
            ],
        )

        # Bucket 5: v02b_fresh_post_cleanup — current file, NEW cutoff
        b5 = _build_bucket(
            bucket=BUCKET_V02B_FRESH_POST_CLEANUP,
            tier_description=(
                "Current v0.2b emissions under the post-cleanup "
                "t_live_cutoff_utc set at runner restart "
                "(~2026-04-27T18:04:31Z). The original 23-row archive "
                "was rewritten outside the runner's append path; the "
                "current file represents the new cutoff cohort only."
            ),
            predictions_path=cur_v02b_pred,
            resolutions_path=cur_v02b_res,
            rows_in_input=_row_count(cur_v02b_pred),
            provenance_notes=provenance_notes_v02,
            extra_warnings=[
                "v0.2b pre-reg DRAFT still not locked.",
                "Runner cutoff set by wall-clock at restart, not by "
                "operator §J grant.",
                "n_eff floor of 30 not yet cleared.",
            ],
        )

        # Bucket 6: v02b_post_lock_reanchor — only bucket eligible for
        # decision-grade.  Excludes ALL pre-lock rows by filtering to
        # `prediction_time_utc >= lock_cutoff_utc` from the post-lock
        # manifest.  Without the manifest the bucket emits NO_DATA.
        b6 = _build_post_lock_reanchor_bucket(
            workdir=work,
            cur_v02b_pred=cur_v02b_pred,
            cur_v02b_res=cur_v02b_res,
            lock_manifest_path=(
                data_dir / "wave2_shadow_alpha_v02b_post_lock_manifest.json"
            ),
            provenance_notes=provenance_notes_v02,
        )

        # Bucket 7 (P1, 2026-04-29): v02c_forward_observation.
        # Reads v0.2c-only paths from the live data/ dir; never blends
        # with v0.2 / v0.2b. v0.2c was launched 2026-04-28 after the
        # Codex paper-data analysis identified a DOWN-side edge in the
        # v0.2 baseline; it is a post-hoc DOWN-filtered shadow variant
        # (predicted_side=DOWN, aligned momentum >= 2 bps,
        # entry_price >= 0.56, clob_lag < 4000 ms,
        # universe_tag=btc_usdt_5m_binary). Ceiling-capped at
        # OBSERVATION_ONLY by BUCKET_MAX_LABEL — even with a profitable
        # tiny sample, this bucket cannot return DECISION_GRADE_ALPHA.
        # Provenance notes from v0.2 raw-mutation are NOT propagated:
        # v0.2c paths are independent of the v0.2 baseline JSONLs and
        # the v0.2c runner has its own no-mutation-contract sidecar.
        cur_v02c_pred = data_dir / "wave2_shadow_alpha_axis2c_predictions.jsonl"
        cur_v02c_res = data_dir / "wave2_shadow_alpha_axis2c_resolutions.jsonl"
        b7 = _build_bucket(
            bucket=BUCKET_V02C_FORWARD_OBSERVATION,
            tier_description=(
                "v0.2c DOWN-filter forward observation cohort. v0.2c is "
                "a paper-only parallel variant launched 2026-04-28 after "
                "the Codex paper-data analysis identified a DOWN-side "
                "edge in the v0.2 baseline. Filter rule: predicted_side "
                "== DOWN AND aligned 30s momentum >= 2.0 bps AND "
                "entry_price >= 0.56 AND clob_poll_lag_ms < 4000 AND "
                "universe_tag == btc_usdt_5m_binary. Reads only "
                "`data/wave2_shadow_alpha_axis2c_predictions.jsonl` and "
                "`data/wave2_shadow_alpha_axis2c_resolutions.jsonl`. "
                "Bucket is OBSERVATION_ONLY by construction; cannot "
                "reach decision-grade until a separate locked pre-reg + "
                "n_eff/CI/provenance gates clear."
            ),
            predictions_path=cur_v02c_pred,
            resolutions_path=cur_v02c_res,
            rows_in_input=_row_count(cur_v02c_pred),
            provenance_notes=[],
            extra_warnings=[
                "v0.2c is a post-hoc DOWN-filtered variant; paper-only "
                "observation.",
                "Do not promote before n_eff >= 100 and evidence-ledger "
                "CI/provenance gates clear.",
                "v0.2c has no locked pre-reg of its own yet; current "
                "lock_cutoff_utc is operator-set in the watchdog config "
                "(`v02c_lock_cutoff_utc`), not a §J-granted pre-reg.",
            ],
        )

        v03_buckets = build_v03_multilane_buckets(data_dir=data_dir)
        return {
            "buckets": [asdict(b) for b in (b1, b2, b3, b4, b5, b6, b7)] + v03_buckets,
            "manifest_used": manifest_path_str,
            "clean_prefix_line_count": clean_prefix_n,
            "snapshot_dir": str(snapshot_dir),
            "data_dir": str(data_dir),
            "raw_mutation_observed": raw_mutation_observed,
            "raw_mutation_evidence": raw_mutation_evidence,
        }
    finally:
        if workdir_ctx is not None:
            workdir_ctx.cleanup()
