"""Unit tests for ``polybot.research.evidence_ledger``.

The module is read-only against snapshot + current data dirs.  Tests
build synthetic snapshots/current dirs in tmp_path and never touch
production files.  Each test focuses on one of the ledger's contracts:

    1. snapshot vs current files are kept distinct (no blending)
    2. contaminated archive never appears as live/fresh
    3. clean-prefix salvage cannot produce DECISION_GRADE_ALPHA when
       final_status=FAIL or CS crosses zero
    4. v0.2b 23-row archive is HYPOTHESIS_ONLY
    5. current v0.2b fresh bucket starts from post-cleanup data only
    6. payload includes bucket labels and warnings
    7. missing snapshot fails closed (raises SnapshotMissingError),
       not silently using current data
    8. raw-mutation detector catches both row-count regression AND
       in-place-edit (snapshot content not a prefix of current)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from polybot.research import evidence_ledger as el  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic-fixture helpers
# ---------------------------------------------------------------------------


def _make_pred_row(*, market_id: str, pred_time: str, side: str = "UP",
                   entry: float = 0.55, **extra) -> dict:
    """Build a minimal v0.2-shaped prediction row."""

    base = {
        "market_id": market_id,
        "market_window_start_utc": pred_time.split("T")[0] + "T00:00:00+00:00",
        "prediction_time_utc": pred_time,
        "predicted_side": side,
        "entry_price_side": side,
        "entry_price": entry,
        "notional_usd": 10.0,
        "fee_rate": 0.02,
        "slippage_bps": 0,
        "signal_name": "momentum_30s_v02",
        "binance_mid_at_t": 50000.0,
        "binance_mid_at_t_plus_30s": 50010.0,
        "poly_ask_up_at_t_plus_30s": entry,
        "poly_ask_down_at_t_plus_30s": 1.0 - entry,
        "config_hash": "test_v02",
        "logged_at_utc": pred_time,
        "t_live_cutoff_utc": "2026-04-24T09:58:16Z",
        "runner_version": "0.1.0",
        "source_origin": "forward",
        "source_type": "direct_poll",
    }
    base.update(extra)
    return base


def _make_res_rows(*, market_id: str, outcome: int) -> list[dict]:
    """Build minimal v0.2-shaped resolutions (uma + binance, agreeing)."""

    return [
        {
            "market_id": market_id,
            "resolution_outcome": outcome,
            "resolution_source": "uma_oracle",
            "resolution_time_utc": "2026-04-24T10:00:00+00:00",
            "__sources__": [
                {"resolution_source": "uma_oracle", "resolution_outcome": outcome},
            ],
        },
    ]


def _build_synthetic_dataset(
    *,
    snapshot_dir: Path,
    data_dir: Path,
    n_clean_prefix: int = 5,
    n_dups: int = 2,
    n_post_cleanup_appends: int = 0,
    write_v02b: bool = True,
    v02b_archive_rows: int = 3,
    v02b_current_rows: int = 0,
    v02b_current_cutoff: str = "2026-04-27T18:00:00+00:00",
):
    """Build a minimal snapshot + current pair that the ledger can
    classify into the five buckets.

    Parameters control how the dataset is shaped to exercise specific
    code paths (mutation detection, dedup, archive separation).
    """

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    snap_pred = snapshot_dir / "wave2_shadow_alpha_axis2_predictions.jsonl"
    snap_res = snapshot_dir / "wave2_shadow_alpha_axis2_resolutions.jsonl"
    snap_v02b_pred = snapshot_dir / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    snap_v02b_res = snapshot_dir / "wave2_shadow_alpha_axis2b_resolutions.jsonl"
    cur_pred = data_dir / "wave2_shadow_alpha_axis2_predictions.jsonl"
    cur_res = data_dir / "wave2_shadow_alpha_axis2_resolutions.jsonl"
    cur_v02b_pred = data_dir / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    cur_v02b_res = data_dir / "wave2_shadow_alpha_axis2b_resolutions.jsonl"

    # --- v0.2 baseline snapshot ---
    pred_rows: list[dict] = []
    res_rows: list[dict] = []
    for i in range(n_clean_prefix):
        mid = f"100{i:03d}"
        # alternate side for some PnL variety
        outcome = i % 2
        side = "UP" if outcome == 1 else "DOWN"
        pred_rows.append(_make_pred_row(
            market_id=mid,
            pred_time=f"2026-04-26T0{i % 10}:00:00.000000+00:00",
            side=side,
        ))
        res_rows.extend(_make_res_rows(market_id=mid, outcome=outcome))
    # add n_dups duplicate pairs (orphan-race signature)
    for j in range(n_dups):
        mid = f"200{j:03d}"
        outcome = j % 2
        side = "UP" if outcome == 1 else "DOWN"
        pt = f"2026-04-27T07:{30 + j}:30.000000+00:00"
        pt2 = f"2026-04-27T07:{30 + j}:31.000000+00:00"
        pred_rows.append(_make_pred_row(market_id=mid, pred_time=pt, side=side))
        pred_rows.append(_make_pred_row(market_id=mid, pred_time=pt2, side=side))
        res_rows.extend(_make_res_rows(market_id=mid, outcome=outcome))

    snap_pred.write_text("\n".join(json.dumps(r, sort_keys=True) for r in pred_rows) + "\n")
    snap_res.write_text("\n".join(json.dumps(r, sort_keys=True) for r in res_rows) + "\n")

    # --- v0.2 current = snapshot UNCHANGED + n_post_cleanup_appends rows ---
    cur_rows = list(pred_rows)
    for k in range(n_post_cleanup_appends):
        mid = f"300{k:03d}"
        outcome = k % 2
        side = "UP" if outcome == 1 else "DOWN"
        cur_rows.append(_make_pred_row(
            market_id=mid,
            pred_time=f"2026-04-27T19:{k:02d}:00.000000+00:00",
            side=side,
        ))
        res_rows.append(_make_res_rows(market_id=mid, outcome=outcome)[0])
    cur_pred.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in cur_rows) + "\n"
    )
    cur_res.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in res_rows) + "\n"
    )

    # --- v0.2b snapshot + current ---
    if write_v02b:
        v02b_snap_rows = []
        v02b_snap_res_rows = []
        for i in range(v02b_archive_rows):
            mid = f"V0001{i}"
            v02b_snap_rows.append(_make_pred_row(
                market_id=mid,
                pred_time=f"2026-04-25T18:{i:02d}:00.000000+00:00",
                t_live_cutoff_utc="2026-04-25T17:22:05.270840+00:00",
                runner_version="0.2b.1",
                config_hash="d93290773f48898f",
                variant="axis2b",
            ))
            v02b_snap_res_rows.extend(_make_res_rows(market_id=mid, outcome=i % 2))
        snap_v02b_pred.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in v02b_snap_rows) + "\n"
            if v02b_snap_rows else ""
        )
        snap_v02b_res.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in v02b_snap_res_rows) + "\n"
            if v02b_snap_res_rows else ""
        )

        v02b_cur_rows = []
        v02b_cur_res_rows = []
        for i in range(v02b_current_rows):
            mid = f"V0002{i}"
            v02b_cur_rows.append(_make_pred_row(
                market_id=mid,
                pred_time=f"2026-04-27T19:{i:02d}:00.000000+00:00",
                t_live_cutoff_utc=v02b_current_cutoff,
                runner_version="0.2b.1",
                config_hash="d93290773f48898f",
                variant="axis2b",
            ))
            v02b_cur_res_rows.extend(_make_res_rows(market_id=mid, outcome=i % 2))
        cur_v02b_pred.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in v02b_cur_rows) + "\n"
            if v02b_cur_rows else ""
        )
        cur_v02b_res.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in v02b_cur_res_rows) + "\n"
            if v02b_cur_res_rows else ""
        )

    return {
        "snap_pred": snap_pred,
        "snap_v02b_pred": snap_v02b_pred,
        "cur_pred": cur_pred,
        "cur_v02b_pred": cur_v02b_pred,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_compute_returns_five_named_buckets(tmp_path):
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    bucket_names = [b["name"] for b in payload["buckets"]]
    assert bucket_names == list(el.ALL_BUCKETS), bucket_names
    # All ALL_BUCKETS entries must be present — historically 5, now 6
    # after the Stage 5 / P1-A v02b_post_lock_reanchor bucket landed.
    assert len(payload["buckets"]) == len(el.ALL_BUCKETS)


def test_missing_snapshot_fails_closed(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with pytest.raises(el.SnapshotMissingError) as exc:
        el.compute_evidence_buckets(
            snapshot_dir=tmp_path / "does_not_exist",
            data_dir=data,
        )
    assert "snapshot directory missing" in str(exc.value)


def test_missing_snapshot_file_fails_closed(tmp_path):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    # Create only ONE of the four required snapshot files; ledger must refuse.
    (snapshot / "wave2_shadow_alpha_axis2_predictions.jsonl").write_text("")
    data = tmp_path / "data"
    data.mkdir()
    with pytest.raises(el.SnapshotMissingError):
        el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)


def test_archive_bucket_carries_archive_label_only(tmp_path):
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    archive = next(b for b in payload["buckets"]
                   if b["name"] == el.BUCKET_ARCHIVE_CONTAMINATED_V02)
    # Per BUCKET_MAX_LABEL: archive ceiling is NO_DECISION_GRADE_ALPHA.
    assert archive["alpha_label"] == el.ALPHA_NO_DECISION_GRADE
    # Predictions path must be the SNAPSHOT path, never the current path.
    assert "snap" in archive["predictions_path"]
    assert "/data/" not in archive["predictions_path"] or "snap" in archive["predictions_path"]


def test_clean_prefix_bucket_uses_snapshot_not_current(tmp_path):
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data,
                             n_clean_prefix=10, n_dups=3)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    clean = next(b for b in payload["buckets"]
                 if b["name"] == el.BUCKET_CLEAN_PREFIX_SALVAGE_V02)
    # Predictions path is a sliced temp file (so the snapshot isn't
    # mutated by the slice), but the RESOLUTIONS must still come from
    # the snapshot — never from current.
    assert "snap" in (clean["resolutions_path"] or "")
    # Default clean_prefix_n=142 — but our synthetic dataset only has
    # 10+6=16 rows, so all 16 are kept.
    assert clean["rows_in_input"] == 16


def test_clean_prefix_never_decision_grade_when_status_fail(tmp_path):
    """If the salvage cohort hits FAIL final_status (cs spans zero), the
    label MUST not be DECISION_GRADE_ALPHA."""

    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    for b in payload["buckets"]:
        if b["final_status"] == "FAIL":
            assert b["alpha_label"] != el.ALPHA_DECISION_GRADE, (
                f"{b['name']} has FAIL status but label "
                f"{b['alpha_label']!r} is DECISION_GRADE"
            )
        if b["cs_lower"] is not None and b["cs_upper"] is not None:
            if b["cs_lower"] <= 0 and b["cs_upper"] >= 0 and b["cs_upper"] > 0:
                assert b["alpha_label"] != el.ALPHA_DECISION_GRADE, (
                    f"{b['name']} has CS crossing zero but label is DECISION_GRADE"
                )


def test_v02b_archive_is_hypothesis_only(tmp_path):
    """The 23-row v0.2b archive bucket must carry HYPOTHESIS_ONLY label."""

    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data,
                             v02b_archive_rows=5, v02b_current_rows=0)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    arch = next(b for b in payload["buckets"]
                if b["name"] == el.BUCKET_V02B_HYPOTHESIS_ARCHIVE)
    assert arch["alpha_label"] == el.ALPHA_HYPOTHESIS_ONLY
    assert "snap" in arch["predictions_path"]
    assert arch["rows_in_input"] == 5


def test_v02b_fresh_bucket_uses_current_only(tmp_path):
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(
        snapshot_dir=snapshot,
        data_dir=data,
        v02b_archive_rows=3,
        v02b_current_rows=2,
        v02b_current_cutoff="2026-04-27T18:04:31+00:00",
    )
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    fresh = next(b for b in payload["buckets"]
                 if b["name"] == el.BUCKET_V02B_FRESH_POST_CLEANUP)
    # Fresh predictions path is CURRENT, not snapshot.
    assert "snap" not in fresh["predictions_path"]
    # Rows in input = CURRENT count, not archive count.
    assert fresh["rows_in_input"] == 2


def test_archive_and_current_paths_are_disjoint_across_buckets(tmp_path):
    """Snapshot vs current must never blend within a single bucket."""

    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data,
                             v02b_archive_rows=3, v02b_current_rows=2)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    archive_buckets = {
        el.BUCKET_ARCHIVE_CONTAMINATED_V02,
        el.BUCKET_CLEAN_PREFIX_SALVAGE_V02,
        el.BUCKET_V02B_HYPOTHESIS_ARCHIVE,
    }
    current_buckets = {
        el.BUCKET_FRESH_POST_CLEANUP_V02,
        el.BUCKET_V02B_FRESH_POST_CLEANUP,
    }
    for b in payload["buckets"]:
        if b["name"] in archive_buckets:
            # archive bucket's predictions path must reference snap dir
            # (or be a temp slice file derived from snap content)
            assert b["resolutions_path"] is None or "snap" in (
                b["resolutions_path"] or ""
            ), f"{b['name']}: archive bucket pulled resolutions from current"
        if b["name"] in current_buckets:
            # current bucket's resolutions must come from the live dir,
            # never from snap
            res = b["resolutions_path"] or ""
            assert "snap" not in res, (
                f"{b['name']}: current bucket pulled resolutions from snapshot"
            )


def test_payload_includes_warnings_per_bucket(tmp_path):
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data,
                             v02b_archive_rows=3, v02b_current_rows=2)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    for b in payload["buckets"]:
        assert isinstance(b["warnings"], list), f"{b['name']}: warnings missing"
        # Every non-NO_DATA bucket must surface AT LEAST one warning so
        # consumers can never display a metric without a caveat.
        if b["final_status"] != "NO_DATA":
            assert len(b["warnings"]) >= 1, (
                f"{b['name']}: no warnings on a populated bucket"
            )


def test_raw_mutation_detector_catches_in_place_edit(tmp_path):
    """Snapshot and current have IDENTICAL row counts but different content
    in the prefix — exactly the dedup-then-rewrite pattern that hit
    production.  The detector must catch this via prefix-hash comparison,
    not row count alone."""

    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data,
                             n_clean_prefix=5, n_dups=3,
                             n_post_cleanup_appends=0)
    snap_pred = snapshot / "wave2_shadow_alpha_axis2_predictions.jsonl"
    cur_pred = data / "wave2_shadow_alpha_axis2_predictions.jsonl"
    # Mutate current: rewrite the file (same row count, different content).
    snap_lines = snap_pred.read_text().splitlines()
    # Reverse first 4 lines to simulate in-place edit (different bytes,
    # same row count).
    mutated = snap_lines[3::-1] + snap_lines[4:]
    cur_pred.write_text("\n".join(mutated) + "\n")

    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    assert payload["raw_mutation_observed"] is True
    assert any(
        "in-place edit" in e or "snapshot content is NOT a prefix" in e
        for e in payload["raw_mutation_evidence"]
    ), payload["raw_mutation_evidence"]


def test_raw_mutation_detector_catches_row_count_regression(tmp_path):
    """Truncation/rewrite that drops rows is also caught."""

    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(
        snapshot_dir=snapshot, data_dir=data,
        v02b_archive_rows=10, v02b_current_rows=2,
    )
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    assert payload["raw_mutation_observed"] is True
    assert any(
        "v0.2b predictions: row count regressed" in e
        for e in payload["raw_mutation_evidence"]
    ), payload["raw_mutation_evidence"]
    # And the v0.2b fresh bucket must include this in its label rationale.
    fresh = next(b for b in payload["buckets"]
                 if b["name"] == el.BUCKET_V02B_FRESH_POST_CLEANUP)
    assert any("provenance unresolved" in line.lower()
               for line in fresh["label_rationale"]), fresh["label_rationale"]


def test_provenance_unresolved_forces_no_decision_grade_label(tmp_path):
    """If raw_mutation is observed, every v0.2 bucket that depends on
    current data must downgrade to NO_DECISION_GRADE_ALPHA regardless of
    metrics."""

    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data,
                             v02b_archive_rows=10, v02b_current_rows=2)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    # Verify mutation IS observed
    assert payload["raw_mutation_observed"] is True
    # Buckets that consume from current data inherit the provenance taint.
    fresh_v02 = next(b for b in payload["buckets"]
                     if b["name"] == el.BUCKET_FRESH_POST_CLEANUP_V02)
    fresh_v02b = next(b for b in payload["buckets"]
                      if b["name"] == el.BUCKET_V02B_FRESH_POST_CLEANUP)
    # Both must be downgraded to NO_DECISION_GRADE_ALPHA via the label rule.
    assert fresh_v02["alpha_label"] == el.ALPHA_NO_DECISION_GRADE
    assert fresh_v02b["alpha_label"] == el.ALPHA_NO_DECISION_GRADE


# ---------------------------------------------------------------------------
# v02b_post_lock_reanchor bucket (Stage 5 / P1-A 2026-04-28)
#
# This bucket excludes ALL pre-lock v0.2b rows.  It reads:
#   - data/wave2_shadow_alpha_axis2b_predictions.jsonl  (current file)
#   - data/wave2_shadow_alpha_axis2b_resolutions.jsonl (current file —
#     written by the dedicated v0.2b resolver from Stage 4)
# and filters by `prediction_time_utc >= lock_cutoff_utc` from a
# manifest the operator writes at lock time.  Without the manifest the
# bucket emits NO_DATA — the bucket cannot exist before lock.
# ---------------------------------------------------------------------------


def test_post_lock_reanchor_bucket_is_in_all_buckets():
    """The new bucket constant exists, has a tier ceiling, and appears in
    ALL_BUCKETS so it always shows up in compute_evidence_buckets output."""
    assert hasattr(el, "BUCKET_V02B_POST_LOCK_REANCHOR")
    assert el.BUCKET_V02B_POST_LOCK_REANCHOR in el.ALL_BUCKETS
    assert el.BUCKET_V02B_POST_LOCK_REANCHOR in el.BUCKET_MAX_LABEL


def test_post_lock_reanchor_bucket_emits_no_data_without_manifest(tmp_path):
    """Before the operator writes the lock manifest, the bucket MUST emit
    NO_DATA so a forgetful operator cannot accidentally treat pre-lock
    rows as decision-grade."""
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(
        snapshot_dir=snapshot,
        data_dir=data,
        v02b_current_rows=5,
    )
    # No lock manifest written.
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    bucket = next(
        b for b in payload["buckets"]
        if b["name"] == el.BUCKET_V02B_POST_LOCK_REANCHOR
    )
    assert bucket["final_status"] == "NO_DATA"
    assert bucket["n_resolved"] == 0


def test_post_lock_reanchor_bucket_excludes_pre_lock_rows(tmp_path):
    """When a lock manifest is present, the bucket MUST include only
    rows whose prediction_time_utc is >= lock_cutoff_utc.  Rows from
    earlier are excluded — this is the whole point of the bucket."""
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    snapshot.mkdir()
    data.mkdir()

    # Build a baseline v0.2 snapshot for compute_evidence_buckets to
    # process the other 5 buckets without complaining.
    _build_synthetic_dataset(
        snapshot_dir=snapshot, data_dir=data, write_v02b=True
    )

    # Overwrite the v0.2b current file with three rows whose
    # prediction_time_utc straddles the lock cutoff: 1 pre-lock, 2 post.
    cur_v02b_pred = data / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    cur_v02b_res = data / "wave2_shadow_alpha_axis2b_resolutions.jsonl"

    pre_lock = _make_pred_row(
        market_id="pre_lock_1",
        pred_time="2026-04-28T11:00:00+00:00",
        signal_name="momentum_30s_v02b",
    )
    post_lock_a = _make_pred_row(
        market_id="post_lock_a",
        pred_time="2026-04-29T01:00:00+00:00",
        signal_name="momentum_30s_v02b",
    )
    post_lock_b = _make_pred_row(
        market_id="post_lock_b",
        pred_time="2026-04-29T02:00:00+00:00",
        signal_name="momentum_30s_v02b",
    )
    cur_v02b_pred.write_text(
        json.dumps(pre_lock) + "\n"
        + json.dumps(post_lock_a) + "\n"
        + json.dumps(post_lock_b) + "\n"
    )
    res_lines = []
    for mid, outcome in (
        ("pre_lock_1", 1),
        ("post_lock_a", 1),
        ("post_lock_b", 0),
    ):
        for r in _make_res_rows(market_id=mid, outcome=outcome):
            res_lines.append(json.dumps(r))
    cur_v02b_res.write_text("\n".join(res_lines) + "\n")

    # Write the lock manifest with cutoff = 2026-04-29T00:00:00Z.
    manifest = data / "wave2_shadow_alpha_v02b_post_lock_manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": "v1",
        "lock_cutoff_utc": "2026-04-29T00:00:00+00:00",
        "lock_commit_sha": "deadbeef",
        "locked_at_utc": "2026-04-28T23:59:00+00:00",
        "operator_section_j_granted_at_utc": "2026-04-28T23:50:00+00:00",
        "prereg_path": (
            "coordination/wave2_shadow_alpha_v0.2b_prereg_LOCKED_2026-04-28.md"
        ),
    }))

    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    bucket = next(
        b for b in payload["buckets"]
        if b["name"] == el.BUCKET_V02B_POST_LOCK_REANCHOR
    )
    # 2 post-lock rows passed the filter; 1 pre-lock row excluded.
    # `rows_in_input` is the count of pre-evaluator-join rows in the
    # sliced JSONL; resolution-join validation requires the production
    # resolver-emitted `resolution_ts_ms` field which the test helper
    # does not synthesize (covered by the v0.2 evaluator's own tests).
    assert bucket["rows_in_input"] == 2, (
        f"expected 2 post-lock rows; got rows_in_input={bucket['rows_in_input']}"
    )
    # Manifest fields surface in warnings for operator visibility.
    assert any("2026-04-29T00:00:00" in w for w in bucket["warnings"])


def test_post_lock_reanchor_manifest_shape_validated(tmp_path):
    """If the lock manifest exists but is malformed (missing
    `lock_cutoff_utc`), the bucket MUST emit NO_DATA + a warning rather
    than silently using pre-lock rows."""
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(
        snapshot_dir=snapshot, data_dir=data, v02b_current_rows=5
    )
    manifest = data / "wave2_shadow_alpha_v02b_post_lock_manifest.json"
    manifest.write_text(json.dumps({"schema_version": "v1"}))  # missing field

    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    bucket = next(
        b for b in payload["buckets"]
        if b["name"] == el.BUCKET_V02B_POST_LOCK_REANCHOR
    )
    assert bucket["final_status"] == "NO_DATA"
    assert any(
        "manifest" in w.lower() or "lock_cutoff" in w.lower()
        for w in bucket["warnings"]
    )


# ---------------------------------------------------------------------------
# v02c_forward_observation bucket (P1, 2026-04-29)
#
# v0.2c is a paper-only DOWN-filtered shadow variant that runs alongside
# v0.2 / v0.2b. Reads only:
#   - data/wave2_shadow_alpha_axis2c_predictions.jsonl
#   - data/wave2_shadow_alpha_axis2c_resolutions.jsonl
# Ceiling-capped at OBSERVATION_ONLY_ALPHA: the bucket cannot reach
# decision-grade no matter how the metrics look, until a separate
# locked pre-reg + n_eff/CI/provenance gate clears.
# ---------------------------------------------------------------------------


def _make_v02c_pred_row(*, market_id: str, pred_time: str,
                        entry: float = 0.65) -> dict:
    """Build a minimal v0.2c-shaped prediction row (DOWN side)."""
    return {
        "market_id": market_id,
        "market_window_start_utc": pred_time.split("T")[0] + "T00:00:00+00:00",
        "prediction_time_utc": pred_time,
        "predicted_side": "DOWN",
        "entry_price_side": "DOWN",
        "entry_price": entry,
        "notional_usd": 10.0,
        "fee_rate": 0.02,
        "slippage_bps": 0,
        "signal_name": "down_filtered_v02c",
        "binance_mid_at_t": 50000.0,
        "binance_mid_at_t_plus_30s": 49900.0,
        "poly_ask_up_at_t_plus_30s": 1.0 - entry,
        "poly_ask_down_at_t_plus_30s": entry,
        "config_hash": "082b1162189450a8",
        "v02c_config_hash": "082b1162189450a8",
        "v02c_aligned_momentum_bps": 20.0,
        "logged_at_utc": pred_time,
        "t_live_cutoff_utc": "2026-04-28T17:00:00+00:00",
        "runner_version": "0.2c.1",
        "variant": "axis2c",
        "source_origin": "forward",
        "source_type": "direct_poll",
        "universe_tag": "btc_usdt_5m_binary",
    }


def _write_v02c_files(
    data_dir: Path,
    *,
    pred_rows: list[dict],
    res_rows: list[dict],
) -> tuple[Path, Path]:
    """Write v0.2c predictions + resolutions JSONLs into ``data_dir``."""
    pred = data_dir / "wave2_shadow_alpha_axis2c_predictions.jsonl"
    res = data_dir / "wave2_shadow_alpha_axis2c_resolutions.jsonl"
    if pred_rows:
        pred.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in pred_rows) + "\n"
        )
    else:
        pred.write_text("")
    if res_rows:
        res.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in res_rows) + "\n"
        )
    else:
        res.write_text("")
    return pred, res


def test_v02c_bucket_constant_and_ceiling_registered():
    """The v0.2c bucket constant exists, has a tier ceiling, and appears
    in ALL_BUCKETS so it always shows up in compute output."""
    assert hasattr(el, "BUCKET_V02C_FORWARD_OBSERVATION")
    assert el.BUCKET_V02C_FORWARD_OBSERVATION == "v02c_forward_observation"
    assert el.BUCKET_V02C_FORWARD_OBSERVATION in el.ALL_BUCKETS
    # Ceiling MUST be OBSERVATION_ONLY — never decision-grade.
    assert (
        el.BUCKET_MAX_LABEL[el.BUCKET_V02C_FORWARD_OBSERVATION]
        == el.ALPHA_OBSERVATION_ONLY
    )


def test_v02c_bucket_appears_after_v02b_buckets(tmp_path):
    """Bucket order must be deterministic, with v0.2c after v0.2b buckets."""
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    bucket_names = [b["name"] for b in payload["buckets"]]
    # All seven buckets present, in ALL_BUCKETS order.
    assert bucket_names == list(el.ALL_BUCKETS)
    # And v0.2c is the LAST entry (after every v0.2b bucket).
    assert bucket_names[-1] == el.BUCKET_V02C_FORWARD_OBSERVATION
    # Every v0.2b bucket appears strictly before v0.2c.
    v02c_idx = bucket_names.index(el.BUCKET_V02C_FORWARD_OBSERVATION)
    for v02b_name in (
        el.BUCKET_V02B_HYPOTHESIS_ARCHIVE,
        el.BUCKET_V02B_FRESH_POST_CLEANUP,
        el.BUCKET_V02B_POST_LOCK_REANCHOR,
    ):
        assert bucket_names.index(v02b_name) < v02c_idx


def test_v02c_bucket_no_data_when_files_missing(tmp_path):
    """If the v0.2c predictions/resolutions JSONLs are absent, the bucket
    must emit NO_DATA — never crash, never silently use v0.2/v0.2b data."""
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data)
    # Do NOT write any v0.2c files.
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    bucket = next(
        b for b in payload["buckets"]
        if b["name"] == el.BUCKET_V02C_FORWARD_OBSERVATION
    )
    assert bucket["final_status"] == "NO_DATA"
    assert bucket["rows_in_input"] == 0
    assert bucket["n_resolved"] == 0
    assert bucket["alpha_label"] == el.ALPHA_NO_DECISION_GRADE
    # Predictions/resolutions paths reference axis2c only — never v0.2/v0.2b.
    assert "axis2c" in (bucket["predictions_path"] or "")
    assert "axis2c" in (bucket["resolutions_path"] or "")
    assert "axis2_predictions" not in (bucket["predictions_path"] or "")
    assert "axis2b_predictions" not in (bucket["predictions_path"] or "")
    assert "axis2_resolutions" not in (bucket["resolutions_path"] or "")
    assert "axis2b_resolutions" not in (bucket["resolutions_path"] or "")


def test_v02c_bucket_reads_only_axis2c_paths(tmp_path):
    """Even when v0.2/v0.2b files are populated, the v0.2c bucket's
    predictions/resolutions paths must reference axis2c only."""
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(
        snapshot_dir=snapshot, data_dir=data,
        v02b_archive_rows=3, v02b_current_rows=2,
    )
    # Write some v0.2c rows so the bucket is non-NO_DATA.
    rows = [
        _make_v02c_pred_row(
            market_id=f"v02c_path_{i}",
            pred_time=f"2026-04-28T18:0{i}:00.000000+00:00",
            entry=0.65,
        )
        for i in range(2)
    ]
    res = []
    for r in rows:
        res.extend(_make_res_rows(market_id=r["market_id"], outcome=1))
    _write_v02c_files(data, pred_rows=rows, res_rows=res)

    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    bucket = next(
        b for b in payload["buckets"]
        if b["name"] == el.BUCKET_V02C_FORWARD_OBSERVATION
    )
    pred_path = bucket["predictions_path"] or ""
    res_path = bucket["resolutions_path"] or ""
    assert pred_path.endswith("wave2_shadow_alpha_axis2c_predictions.jsonl"), pred_path
    assert res_path.endswith("wave2_shadow_alpha_axis2c_resolutions.jsonl"), res_path
    # No v0.2 / v0.2b leakage in either path.
    for forbidden in (
        "wave2_shadow_alpha_axis2_predictions",
        "wave2_shadow_alpha_axis2_resolutions",
        "wave2_shadow_alpha_axis2b_predictions",
        "wave2_shadow_alpha_axis2b_resolutions",
    ):
        assert forbidden not in pred_path, (forbidden, pred_path)
        assert forbidden not in res_path, (forbidden, res_path)
    # rows_in_input matches the v0.2c file row count, not v0.2 / v0.2b.
    assert bucket["rows_in_input"] == 2


def test_v02c_bucket_low_n_profitable_never_decision_grade(tmp_path):
    """Even with a small profitable v0.2c sample (every prediction wins),
    the bucket MUST stay at OBSERVATION_ONLY_ALPHA. Two guards cooperate:
    BUCKET_MAX_LABEL ceiling + n_eff < 30 floor."""
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data)

    # 5 winning DOWN trades, all resolving outcome=1 → DOWN entry side
    # wins → uniformly profitable cohort.
    pred_rows = []
    res_rows = []
    for i in range(5):
        mid = f"v02c_win_{i}"
        pred_rows.append(_make_v02c_pred_row(
            market_id=mid,
            pred_time=f"2026-04-28T18:0{i}:00.000000+00:00",
            entry=0.65,
        ))
        # outcome=1 + DOWN side + entry 0.65 → win for DOWN ticket
        res_rows.extend(_make_res_rows(market_id=mid, outcome=1))
    _write_v02c_files(data, pred_rows=pred_rows, res_rows=res_rows)

    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    bucket = next(
        b for b in payload["buckets"]
        if b["name"] == el.BUCKET_V02C_FORWARD_OBSERVATION
    )
    # No matter what the metrics show, the label MUST NOT be decision-grade.
    assert bucket["alpha_label"] != el.ALPHA_DECISION_GRADE
    assert bucket["alpha_label"] != el.ALPHA_WEAK_OBSERVATION
    # The bucket-tier ceiling enforces OBSERVATION_ONLY (or weaker).
    assert bucket["alpha_label"] in {
        el.ALPHA_OBSERVATION_ONLY,
        el.ALPHA_NO_DECISION_GRADE,
        el.ALPHA_HYPOTHESIS_ONLY,
    }
    # Sanity: the bucket-tier rationale line is recorded.
    assert any(
        "OBSERVATION_ONLY_ALPHA" in line for line in bucket["label_rationale"]
    )


def test_v02c_bucket_warnings_carry_observation_only_caveats(tmp_path):
    """The bucket's warnings list must include the operator-facing
    caveats that v0.2c is post-hoc and observation-only."""
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    _build_synthetic_dataset(snapshot_dir=snapshot, data_dir=data)
    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    bucket = next(
        b for b in payload["buckets"]
        if b["name"] == el.BUCKET_V02C_FORWARD_OBSERVATION
    )
    warnings_text = " | ".join(bucket["warnings"]).lower()
    assert "post-hoc" in warnings_text
    assert "down" in warnings_text
    assert "observation" in warnings_text
    assert "n_eff" in warnings_text or "ci" in warnings_text


def test_v02c_bucket_unaffected_by_v02_raw_mutation(tmp_path):
    """v0.2c paths are independent of v0.2/v0.2b. Even when the v0.2 raw
    mutation detector fires, the v0.2c bucket's label MUST come from its
    own ceiling (OBSERVATION_ONLY) — NOT NO_DECISION_GRADE_ALPHA via the
    v0.2 provenance-taint guard. This proves no cross-variant blending."""
    snapshot = tmp_path / "snap"
    data = tmp_path / "data"
    # Force a v0.2 raw-mutation by writing v02b_archive=10 vs current=2
    # (row count regression on v0.2b path).
    _build_synthetic_dataset(
        snapshot_dir=snapshot, data_dir=data,
        v02b_archive_rows=10, v02b_current_rows=2,
    )
    # Write a clean v0.2c cohort.
    rows = [
        _make_v02c_pred_row(
            market_id=f"v02c_clean_{i}",
            pred_time=f"2026-04-28T18:0{i}:00.000000+00:00",
            entry=0.65,
        )
        for i in range(3)
    ]
    res = []
    for r in rows:
        res.extend(_make_res_rows(market_id=r["market_id"], outcome=1))
    _write_v02c_files(data, pred_rows=rows, res_rows=res)

    payload = el.compute_evidence_buckets(snapshot_dir=snapshot, data_dir=data)
    assert payload["raw_mutation_observed"] is True
    bucket = next(
        b for b in payload["buckets"]
        if b["name"] == el.BUCKET_V02C_FORWARD_OBSERVATION
    )
    # v0.2 provenance taint must NOT propagate into v0.2c label or
    # rationale; v0.2c's label rationale should only mention its own
    # tier ceiling and (optionally) n_eff / final_status. No mention
    # of "provenance unresolved" since v0.2c paths are independent.
    rationale_text = " | ".join(bucket["label_rationale"]).lower()
    assert "provenance unresolved" not in rationale_text, rationale_text


def test_v02c_runner_no_static_reference_to_baseline_paths():
    """Static-grep proof: the bucket-build code path for v0.2c must
    name only axis2c paths. The evidence_ledger.py source between the
    'Bucket 7' marker and the return statement must not reference any
    forbidden v0.2 / v0.2b prediction/resolution leaf."""
    src_path = (
        Path(__file__).resolve().parents[1]
        / "src" / "polybot" / "research" / "evidence_ledger.py"
    )
    text = src_path.read_text()
    # Carve out the bucket 7 block.
    marker = "# Bucket 7"
    assert marker in text, "evidence_ledger.py is missing the 'Bucket 7' marker"
    after_marker = text[text.index(marker):]
    # End of the block at the first 'return {' after the marker.
    end_idx = after_marker.index("return {")
    block = after_marker[:end_idx]
    # Forbidden literal leaf names.
    for forbidden in (
        "wave2_shadow_alpha_axis2_predictions.jsonl",
        "wave2_shadow_alpha_axis2_resolutions.jsonl",
        "wave2_shadow_alpha_axis2b_predictions.jsonl",
        "wave2_shadow_alpha_axis2b_resolutions.jsonl",
    ):
        assert forbidden not in block, (
            f"v0.2c bucket block names forbidden leaf {forbidden!r}"
        )
    # And the block MUST name v0.2c paths.
    assert "wave2_shadow_alpha_axis2c_predictions.jsonl" in block
    assert "wave2_shadow_alpha_axis2c_resolutions.jsonl" in block


def test_v03_multilane_registry_produces_buckets(tmp_path):
    data = tmp_path / "data"
    (data / "wave2_shadow_alpha_v03_multilane").mkdir(parents=True)
    reg = {
        "lanes": [
            {
                "lane_id": "btc_down_entry_ge_056",
                "asset": "btc",
                "family_id": "btc_down_entry_ge_056",
            }
        ]
    }
    (data / "wave2_shadow_alpha_v03_multilane" / "lane_registry.json").write_text(
        json.dumps(reg)
    )
    (data / "wave2_shadow_alpha_v03_multilane" / "btc_down_entry_ge_056_predictions.jsonl").write_text(
        json.dumps({"market_id": "m1"}) + "\n"
    )
    buckets = el.build_v03_multilane_buckets(data_dir=data)
    assert len(buckets) == 1
    b = buckets[0]
    assert b["name"] == "v03_btc_down_entry_ge_056_forward_observation"
    assert b["alpha_label"] == el.ALPHA_OBSERVATION_ONLY
    assert b["multiple_testing_family"] == "wave2_v03_multilane"


def test_v03_multilane_registry_produces_non_btc_bucket(tmp_path):
    data = tmp_path / "data"
    root = data / "wave2_shadow_alpha_v03_multilane"
    root.mkdir(parents=True)
    (root / "lane_registry.json").write_text(json.dumps({
        "lanes": [{"lane_id": "eth_down_entry_ge_056", "asset": "eth", "family_id": "eth_down_entry_ge_056"}]
    }))
    (root / "eth_down_entry_ge_056_predictions.jsonl").write_text(json.dumps({"market_id": "m1"}) + "\n")
    bucket = el.build_v03_multilane_buckets(data_dir=data)[0]
    assert bucket["name"] == "v03_eth_down_entry_ge_056_forward_observation"
    assert bucket["alpha_label"] == el.ALPHA_OBSERVATION_ONLY


def test_v03_multilane_missing_lane_file_is_no_data(tmp_path):
    data = tmp_path / "data"
    root = data / "wave2_shadow_alpha_v03_multilane"
    root.mkdir(parents=True)
    (root / "lane_registry.json").write_text(json.dumps({
        "lanes": [{"lane_id": "btc_missing", "asset": "btc"}]
    }))
    bucket = el.build_v03_multilane_buckets(data_dir=data)[0]
    assert bucket["final_status"] == "NO_DATA"
    assert bucket["rows_in_input"] == 0
    assert bucket["alpha_label"] == el.ALPHA_NO_DECISION_GRADE
