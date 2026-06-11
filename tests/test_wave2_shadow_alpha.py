"""Smoke + unit tests for Wave 2 Shadow Alpha v0 runner and evaluator.

Isolation contract:
  - Runner writes ONLY to the configured predictions/status paths.
  - No write to Wave 2 paths (data/noncrypto_observations.jsonl,
    data/noncrypto_recorder_status.json, data/wave2_live_recorder.log).
  - Live mode refuses to start without --section-j-override-confirmed
    AND a filled Section J Override block in the pre-reg file.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import wave2_shadow_alpha_v0 as runner
import wave2_shadow_alpha_eval as evaluator


# Default cutoff used by the test helpers. Must be:
#   - <= current wall clock (so emitted predictions aren't pre-cutoff)
#   - <= Granted at (UTC) in _VALID_OVERRIDE_FIELDS (R5 granted_at >= cutoff)
# 2020-01-01 satisfies both and is safely before any present-day run.
_DEFAULT_CUTOFF = "2020-01-01T00:00:00+00:00"


def _compute_blob_sha(path: Path) -> str:
    """Compute git blob SHA of a file on disk (no git tracking required)."""
    result = subprocess.run(
        ["git", "hash-object", str(path)],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# Runner — signal correctness
# ---------------------------------------------------------------------------
def test_momentum_signal_up_when_price_rises():
    assert runner.compute_v0_momentum_signal(64000.0, 64010.0) == "UP"


def test_momentum_signal_down_when_price_falls():
    assert runner.compute_v0_momentum_signal(64000.0, 63990.0) == "DOWN"


def test_momentum_signal_tie_breaks_down():
    assert runner.compute_v0_momentum_signal(64000.0, 64000.0) == "DOWN"


def test_build_prediction_record_fields_present():
    event = {
        "market_id": "M1",
        "market_window_start_utc": "2026-04-22T00:00:00+00:00",
        "binance_mid_at_t": 64000.0,
        "binance_mid_at_t_plus_30s": 64010.0,
        "poly_ask_up_at_t_plus_30s": 0.55,
        "poly_ask_down_at_t_plus_30s": 0.47,
        "resolution_time_utc": "2026-04-22T00:05:00+00:00",
    }
    rec = runner.build_prediction_record(event)
    assert rec["market_id"] == "M1"
    assert rec["predicted_side"] == "UP"
    assert rec["entry_price"] == 0.55
    assert rec["notional_usd"] == runner.FROZEN_V0_CONFIG["sizing_notional_usd"]
    assert rec["signal_name"] == "momentum_30s"


# ---------------------------------------------------------------------------
# Runner — isolation + frozen config hash
# ---------------------------------------------------------------------------
def test_refuses_to_write_to_wave2_journal(tmp_path):
    forbidden = "data/noncrypto_observations.jsonl"
    with pytest.raises(RuntimeError, match="Wave 2 path"):
        runner.emit_prediction({"market_id": "X"}, forbidden)


def test_refuses_to_write_status_to_wave2_status(tmp_path):
    forbidden = "data/noncrypto_recorder_status.json"
    with pytest.raises(RuntimeError, match="Wave 2 path"):
        runner.update_status(forbidden, "test")


def test_frozen_config_hash_stable():
    h1 = runner.frozen_config_hash()
    h2 = runner.frozen_config_hash()
    assert h1 == h2
    assert len(h1) == 16


# ---------------------------------------------------------------------------
# Runner — smoke test end-to-end
# ---------------------------------------------------------------------------
def test_run_smoke_test_writes_valid_outputs(tmp_path):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    rc = runner.run_smoke_test(str(preds), str(status))
    assert rc == 0

    # Predictions file has exactly one parseable JSONL line, and the
    # signal is correct given the synthetic event.
    lines = [l for l in preds.read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["market_id"].startswith("SMOKE_TEST")
    assert rec["predicted_side"] == "UP"
    assert rec["config_hash"] == runner.frozen_config_hash()
    assert rec["source"] == "smoke_test"

    # Status file is parseable and reports smoke_test_pass.
    status_payload = json.loads(status.read_text())
    assert status_payload["state"] == "smoke_test_pass"
    assert status_payload["config_hash"] == runner.frozen_config_hash()


def test_config_hash_drift_detected(tmp_path):
    preds = tmp_path / "preds.jsonl"
    # Write a stale first line with a different config_hash.
    stale = {
        "market_id": "M1",
        "config_hash": "0000000000000000",
        "predicted_side": "UP",
    }
    preds.write_text(json.dumps(stale) + "\n")
    err = runner.check_config_hash_against_first_prediction(str(preds))
    assert err is not None
    assert "config_hash drift" in err


def test_config_hash_match_accepted(tmp_path):
    preds = tmp_path / "preds.jsonl"
    good = {
        "market_id": "M1",
        "config_hash": runner.frozen_config_hash(),
        "predicted_side": "UP",
    }
    preds.write_text(json.dumps(good) + "\n")
    err = runner.check_config_hash_against_first_prediction(str(preds))
    assert err is None


def test_empty_predictions_file_ok(tmp_path):
    preds = tmp_path / "preds.jsonl"
    preds.write_text("")
    assert runner.check_config_hash_against_first_prediction(str(preds)) is None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_VALID_OVERRIDE_FIELDS = {
    "granted_by": "test-user@example.com",
    "granted_at_utc": "2026-04-23T12:00:00Z",
    "scope": (
        "launch Wave 2 Shadow Alpha v0 in session wave2_shadow_v0 on "
        "2026-04-23 before the Wave 1 manager gate returns"
    ),
    "rationale": (
        "pipeline validation before committing capacity; narrow and "
        "time-limited Section J exception"
    ),
    "stop_condition": (
        "stop if max_drawdown > $150 or n >= 100 and status is FAIL"
    ),
}


def _write_valid_override_prereg(
    path,
    include_template_fence=True,
    t_live_cutoff_utc: str | None = None,
    launch_at_cutoff: bool = True,
    granted_at_utc: str | None = None,
    blob_sha_override: str | None = None,
):
    """Write a pre-reg file whose §13 contains a fully-filled
    OVERRIDE GRANTED block (outside any fenced code example) AND a §14
    HOLDOUT CUTOFF block.

    When include_template_fence=True, the file also contains the
    <placeholder>-style template inside a fenced code block — this
    exists to assert the detector ignores fenced examples.

    The §14 block carries `t_live_cutoff_utc` and `prereg_git_blob_sha`.
    Because the blob SHA of the file changes every time the claimed SHA
    inside the file changes (self-reference), we write the file twice:
    (1) with a placeholder SHA, (2) overwrite `prereg_git_blob_sha` with
    the blob SHA of pass-1. The runner's R4 blob-drift check must be
    monkeypatched in callers that exercise live-mode flow. (See
    `_install_blob_sha_match` below.)
    """
    cutoff = t_live_cutoff_utc or _DEFAULT_CUTOFF
    granted_at = granted_at_utc or _VALID_OVERRIDE_FIELDS["granted_at_utc"]
    text = [
        "# v0 pre-reg\n\n",
        "## 13. Section J Override\n\n",
    ]
    if include_template_fence:
        text.append(
            "Template (not a grant; must be parsed out):\n\n"
            "```\n"
            "OVERRIDE GRANTED\n"
            "Granted by: <user name / handle>\n"
            "Granted at (UTC): <timestamp>\n"
            "Scope: <scope>\n"
            "Rationale: <1-3 sentences>\n"
            "Stop condition: <one sentence>\n"
            "```\n\n"
        )
    text.append("OVERRIDE GRANTED\n")
    text.append(f"Granted by: {_VALID_OVERRIDE_FIELDS['granted_by']}\n")
    text.append(f"Granted at (UTC): {granted_at}\n")
    text.append(f"Scope: {_VALID_OVERRIDE_FIELDS['scope']}\n")
    text.append(f"Rationale: {_VALID_OVERRIDE_FIELDS['rationale']}\n")
    text.append(
        f"Stop condition: {_VALID_OVERRIDE_FIELDS['stop_condition']}\n"
    )
    if launch_at_cutoff:
        text.append(f"Launch at t_live_cutoff_utc: {cutoff}\n")
    text.append("\n## 14. Holdout Binding\n\n")
    text.append(f"t_live_cutoff_utc: {cutoff}\n")
    text.append(f"prereg_file_path: {path.name}\n")
    blob_sha = blob_sha_override or "a" * 40
    text.append(f"prereg_git_blob_sha: {blob_sha}\n")
    path.write_text("".join(text))
    return path


def _install_blob_sha_match(monkeypatch, prereg_path):
    """Monkeypatch runner.compute_prereg_blob_sha to return the SHA
    claimed inside §14 of prereg_path, so R4 passes in tests that write
    a synthetic pre-reg. Dedicated canonical-lock tests cover the
    self-reference resolution; these tests only need the behaviour where
    R4 passes when the file is unmodified post-lock.
    """
    claimed = runner.parse_section_14_holdout_cutoff(
        str(prereg_path)
    ).get("prereg_git_blob_sha")

    def _fake(_path):
        return claimed

    monkeypatch.setattr(runner, "compute_prereg_blob_sha", _fake)
    return claimed


def test_prereg_blob_sha_canonicalizes_lock_metadata(tmp_path):
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        "## 14. Holdout Binding\n\n"
        "t_live_cutoff_utc: 2026-04-23T12:00:00+00:00\n"
        "prereg_git_blob_sha: <FILL ON LOCK>\n"
        "prereg_commit_sha: <FILL ON LOCK COMMIT>\n"
        "prereg_commit_utc: <FILL ON LOCK COMMIT>\n"
        "holdout_begins_at_utc: <FILL ON LAUNCH>\n"
        "holdout_first_prediction_record_sha256: <FILL ON LAUNCH>\n"
    )
    digest = runner.compute_prereg_blob_sha(str(prereg))
    prereg.write_text(
        "## 14. Holdout Binding\n\n"
        "t_live_cutoff_utc: 2026-04-23T12:00:00+00:00\n"
        f"prereg_git_blob_sha: {digest}\n"
        f"prereg_commit_sha: {'a' * 40}\n"
        "prereg_commit_utc: 2026-04-23T12:34:56+00:00\n"
        "holdout_begins_at_utc: 2026-04-23T12:35:30+00:00\n"
        f"holdout_first_prediction_record_sha256: {'b' * 64}\n"
    )
    assert runner.compute_prereg_blob_sha(str(prereg)) == digest

    prereg.write_text(prereg.read_text().replace("12:00:00", "12:01:00"))
    assert runner.compute_prereg_blob_sha(str(prereg)) != digest


# ---------------------------------------------------------------------------
# Runner — Section J gate
# ---------------------------------------------------------------------------
def test_section_j_override_missing_returns_block_code(tmp_path):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    rc = runner.main(
        [
            "--predictions-path",
            str(preds),
            "--status-path",
            str(status),
        ]
    )
    assert rc == 3
    assert json.loads(status.read_text())["state"] == "blocked_section_j_flag_missing"


def test_section_j_override_flag_but_prereg_missing(tmp_path):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    # prereg path points to a file without OVERRIDE GRANTED
    prereg = tmp_path / "prereg_draft.md"
    prereg.write_text("# draft only\n\n## 13. Section J Override\n\nstatus: empty\n")

    rc = runner.main(
        [
            "--predictions-path",
            str(preds),
            "--status-path",
            str(status),
            "--prereg-path",
            str(prereg),
            "--section-j-override-confirmed",
        ]
    )
    assert rc == 4
    assert (
        json.loads(status.read_text())["state"]
        == "blocked_section_j_prereg_missing"
    )


def test_section_j_override_present_but_no_source(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg_locked.md")
    _install_blob_sha_match(monkeypatch, prereg)

    rc = runner.main(
        [
            "--predictions-path",
            str(preds),
            "--status-path",
            str(status),
            "--prereg-path",
            str(prereg),
            "--section-j-override-confirmed",
        ]
    )
    assert rc == 5
    assert (
        json.loads(status.read_text())["state"]
        == "blocked_missing_source"
    )


# ---------------------------------------------------------------------------
# Runner — Section J override detection (bug #1 regression)
# The old regex `## 13. ... OVERRIDE GRANTED` matched the template text
# inside the pre-reg's own fenced example. New detector must:
#   (a) strip fenced code blocks before searching
#   (b) require all five fields with non-placeholder values
#   (c) require an ISO-like UTC timestamp
# ---------------------------------------------------------------------------
def test_override_detect_template_only_inside_fence_fails(tmp_path):
    """The old buggy regex matched this. The new detector must not."""
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        "## 13. Section J Override\n\n"
        "To override, append a block like:\n\n"
        "```\n"
        "OVERRIDE GRANTED\n"
        "Granted by: <user name / handle>\n"
        "Granted at (UTC): <timestamp>\n"
        "Scope: <scope>\n"
        "Rationale: <1-3 sentences>\n"
        "Stop condition: <one sentence>\n"
        "```\n"
    )
    assert runner.section_j_override_present(str(prereg)) is False


def test_override_detect_template_only_in_fence_via_main_returns_4(tmp_path):
    """End-to-end: a runner invoked against a prereg that only has the
    template-inside-fence must exit with code 4 (prereg missing)."""
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        "## 13. Section J Override\n\n"
        "```\n"
        "OVERRIDE GRANTED\n"
        "Granted by: <user>\n"
        "Granted at (UTC): <timestamp>\n"
        "Scope: <scope>\n"
        "Rationale: <rationale>\n"
        "Stop condition: <stop>\n"
        "```\n"
    )
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
        ]
    )
    assert rc == 4
    assert (
        json.loads(status.read_text())["state"]
        == "blocked_section_j_prereg_missing"
    )


def test_override_detect_placeholder_values_outside_fence_fails(tmp_path):
    """OVERRIDE GRANTED outside a fence, but all values are <placeholders>."""
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        "## 13. Section J Override\n\n"
        "OVERRIDE GRANTED\n"
        "Granted by: <user name / handle>\n"
        "Granted at (UTC): <timestamp>\n"
        "Scope: <scope>\n"
        "Rationale: <rationale>\n"
        "Stop condition: <stop>\n"
    )
    assert runner.section_j_override_present(str(prereg)) is False


def test_override_detect_missing_single_field_fails(tmp_path):
    """All fields filled except Stop condition — should still fail."""
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        "## 13. Section J Override\n\n"
        "OVERRIDE GRANTED\n"
        "Granted by: real-user@example.com\n"
        "Granted at (UTC): 2026-04-23T12:00:00Z\n"
        "Scope: real scope statement\n"
        "Rationale: real rationale sentence\n"
        # Stop condition intentionally omitted
    )
    assert runner.section_j_override_present(str(prereg)) is False


def test_override_detect_non_datetime_utc_fails(tmp_path):
    """UTC field must look like an ISO-8601 datetime."""
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        "## 13. Section J Override\n\n"
        "OVERRIDE GRANTED\n"
        "Granted by: real-user@example.com\n"
        "Granted at (UTC): today around noon\n"
        "Scope: real scope\n"
        "Rationale: real rationale\n"
        "Stop condition: real stop\n"
    )
    assert runner.section_j_override_present(str(prereg)) is False


def test_override_detect_filled_block_outside_fence_passes(tmp_path):
    """All five fields filled with real values outside any fence → pass."""
    prereg = _write_valid_override_prereg(
        tmp_path / "prereg.md", include_template_fence=False
    )
    assert runner.section_j_override_present(str(prereg)) is True


def test_override_detect_template_plus_filled_block_passes(tmp_path):
    """Template inside a fence + filled block outside → pass (the filled
    block is what the detector keys on; the template is stripped)."""
    prereg = _write_valid_override_prereg(
        tmp_path / "prereg.md", include_template_fence=True
    )
    assert runner.section_j_override_present(str(prereg)) is True


def test_override_detect_no_section_13_fails(tmp_path):
    """Prereg file with no §13 at all → False."""
    prereg = tmp_path / "prereg.md"
    prereg.write_text("# only a title, no §13\n")
    assert runner.section_j_override_present(str(prereg)) is False


def test_override_detect_empty_utc_value_fails(tmp_path):
    """UTC field present but empty value → False."""
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        "## 13. Section J Override\n\n"
        "OVERRIDE GRANTED\n"
        "Granted by: real-user@example.com\n"
        "Granted at (UTC): \n"
        "Scope: real scope\n"
        "Rationale: real rationale\n"
        "Stop condition: real stop\n"
    )
    assert runner.section_j_override_present(str(prereg)) is False


# ---------------------------------------------------------------------------
# Runner — The v0.1 DRAFT pre-reg must NOT pass the override check
# (its §13 contains OVERRIDE GRANTED inside a fenced template only)
#
# NOTE: the v0 pre-reg (wave2_shadow_alpha_v0_prereg_2026-04-22.md) had its
# §13 Section J Override filled by the operator on 2026-04-22T18:50:00Z for
# the v0 replay run, so it correctly DOES trigger the detector now. That
# pre-reg is frozen. The v0.1 DRAFT at
# coordination/wave2_shadow_alpha_v0.1_prereg_DRAFT_2026-04-23.md carries
# the template-only §13 that this canary verifies against.
# ---------------------------------------------------------------------------
def test_actual_repo_prereg_v0_1_draft_does_not_spuriously_trigger():
    """The v0.1 DRAFT pre-reg has its §13 template inside a fenced code
    block, with no filled block outside. Detector must return False.
    """
    repo_prereg = (
        Path(__file__).resolve().parent.parent
        / "coordination"
        / "wave2_shadow_alpha_v0.1_prereg_DRAFT_2026-04-23.md"
    )
    if not repo_prereg.exists():
        pytest.skip(f"{repo_prereg} not present in this working copy")
    assert runner.section_j_override_present(str(repo_prereg)) is False


def test_v0_prereg_does_have_filled_override_as_expected():
    """The v0 pre-reg (frozen, archived) has a real §J override granted
    by the operator on 2026-04-22T18:50:00Z. This test documents that
    historical fact; it is NOT a canary for DRAFT files.
    """
    repo_prereg = (
        Path(__file__).resolve().parent.parent
        / "coordination"
        / "wave2_shadow_alpha_v0_prereg_2026-04-22.md"
    )
    if not repo_prereg.exists():
        pytest.skip(f"{repo_prereg} not present in this working copy")
    # The v0 override was real; detector should say True.
    assert runner.section_j_override_present(str(repo_prereg)) is True


# ---------------------------------------------------------------------------
# Runner — live loop reads events from source, writes predictions
# ---------------------------------------------------------------------------
def _write_three_events(source_path):
    # Dates after _DEFAULT_CUTOFF so R12 per-row cutoff check passes.
    events = [
        {
            "market_id": f"M{i}",
            "market_window_start_utc": f"2026-04-24T00:0{i}:00+00:00",
            "binance_mid_at_t": 64000.0,
            "binance_mid_at_t_plus_30s": 64000.0 + (10.0 if i % 2 else -10.0),
            "poly_ask_up_at_t_plus_30s": 0.52,
            "poly_ask_down_at_t_plus_30s": 0.50,
            "resolution_time_utc": f"2026-04-24T00:0{i}:30+00:00",
        }
        for i in range(3)
    ]
    source_path.write_text("\n".join(json.dumps(e) for e in events) + "\n")


def test_live_loop_consumes_source_and_emits_predictions(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg_locked.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    _write_three_events(source)

    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "0.01",
            "--max-runtime-s", "0.5",
            "--warmup-timeout-s", "5.0",
            "--warmup-min-events", "1",
        ]
    )
    assert rc == 0
    lines = [l for l in preds.read_text().splitlines() if l.strip()]
    assert len(lines) == 3
    recs = [json.loads(l) for l in lines]
    mids = {r["market_id"] for r in recs}
    assert mids == {"M0", "M1", "M2"}
    # M0 tie-break → DOWN, M1 up, M2 down
    by_id = {r["market_id"]: r["predicted_side"] for r in recs}
    assert by_id["M0"] == "DOWN"  # 0 tie → DOWN
    assert by_id["M1"] == "UP"
    assert by_id["M2"] == "DOWN"
    # Heartbeat wrote warmup_passed=True at some point.
    assert json.loads(status.read_text()).get("warmup_passed") is True

    # Second run: now that dedup is via the predictions file (Option B),
    # all 3 market_ids are already seen, so 0 new rows are emitted.
    rc2 = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "0.01",
            "--max-runtime-s", "0.3",
            "--warmup-timeout-s", "5.0",
            "--warmup-min-events", "1",
        ]
    )
    assert rc2 == 0
    lines_after = [l for l in preds.read_text().splitlines() if l.strip()]
    # Option B dedup: second run re-reads predictions file and skips all
    # duplicates. 3 rows total (NOT 6 — duplicate emission is a bug per
    # C10 v2 §4 runner row 8).
    assert len(lines_after) == 3


# ---------------------------------------------------------------------------
# Runner — Source gate (bug #2 regression)
# --source presence ≠ source exists and events are flowing. Fixes:
#   (a) startup: if --source path doesn't exist, exit 6
#   (b) mid-run: if warmup_min_events doesn't arrive within
#       warmup_timeout_s, exit 7 with state=failed_warmup_timeout
# ---------------------------------------------------------------------------
def test_source_file_does_not_exist_blocked(tmp_path):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    bogus = tmp_path / "does_not_exist_yet.jsonl"
    assert not bogus.exists()
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(bogus),
        ]
    )
    assert rc == 6
    payload = json.loads(status.read_text())
    assert payload["state"] == "blocked_source_not_found"
    assert payload["source_path"] == str(bogus)
    # Source file must not be silently created by the runner
    assert not bogus.exists()


def test_source_warmup_timeout_fails(tmp_path, monkeypatch):
    """Source file exists but no events arrive → warmup timeout fail."""
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    source.touch()  # exists, empty
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--warmup-timeout-s", "0.3",
            "--warmup-min-events", "1",
            "--max-runtime-s", "5.0",  # plenty of headroom
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "1.0",
        ]
    )
    assert rc == 7
    payload = json.loads(status.read_text())
    assert payload["state"] == "failed_warmup_timeout"
    assert payload["events_seen"] == 0
    assert payload["warmup_min_events"] == 1
    assert payload["warmup_timeout_s"] == 0.3
    # No predictions emitted while warming up.
    assert not preds.exists() or preds.read_text().strip() == ""


def test_source_warmup_passes_when_events_arrive(tmp_path, monkeypatch):
    """Events available before warmup deadline → run proceeds normally."""
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    _write_three_events(source)
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--warmup-timeout-s", "1.0",
            "--warmup-min-events", "2",
            "--max-runtime-s", "0.5",
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "0.05",
        ]
    )
    assert rc == 0
    assert len([l for l in preds.read_text().splitlines() if l.strip()]) == 3
    # Heartbeat records warmup as passed
    assert json.loads(status.read_text()).get("warmup_passed") is True


def test_source_warmup_min_events_zero_skips_warmup(tmp_path, monkeypatch):
    """warmup_min_events=0 → warmup auto-passes even with no events."""
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    source.touch()
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--warmup-timeout-s", "0.2",
            "--warmup-min-events", "0",
            "--max-runtime-s", "0.4",
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "0.05",
        ]
    )
    assert rc == 0
    payload = json.loads(status.read_text())
    assert payload["state"] == "stopped"
    assert payload.get("warmup_passed") is True


def test_source_warmup_min_events_not_met_high_threshold(tmp_path, monkeypatch):
    """warmup_min_events=5 but only 2 events arrive → warmup timeout."""
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    # Shift events past the §14 cutoff (2026-04-23T10:00...) to avoid
    # per-row pre-cutoff rejection.
    events = [
        {
            "market_id": f"M{i}",
            "market_window_start_utc": f"2026-04-24T00:0{i}:00+00:00",
            "binance_mid_at_t": 64000.0,
            "binance_mid_at_t_plus_30s": 64010.0,
            "poly_ask_up_at_t_plus_30s": 0.52,
            "poly_ask_down_at_t_plus_30s": 0.50,
            "resolution_time_utc": f"2026-04-24T00:0{i}:30+00:00",
        }
        for i in range(2)
    ]
    source.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--warmup-timeout-s", "0.3",
            "--warmup-min-events", "5",
            "--max-runtime-s", "5.0",
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "1.0",
        ]
    )
    assert rc == 7
    payload = json.loads(status.read_text())
    assert payload["state"] == "failed_warmup_timeout"
    assert payload["events_seen"] == 2
    assert payload["warmup_min_events"] == 5


def test_invalid_negative_warmup_timeout_blocked(tmp_path):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    source = tmp_path / "source.jsonl"
    source.touch()
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--warmup-timeout-s", "-1",
        ]
    )
    assert rc == 8
    assert (
        json.loads(status.read_text())["state"]
        == "blocked_invalid_warmup_timeout"
    )


# ---------------------------------------------------------------------------
# Evaluator — math
# ---------------------------------------------------------------------------
def _resolved_record(mid, side, entry, outcome, notional=10.0, fee=0.02):
    return {
        "market_id": mid,
        "predicted_side": side,
        "entry_price": entry,
        "notional_usd": notional,
        "fee_rate": fee,
        "resolved_outcome": outcome,
        "prediction_time_utc": f"2026-04-22T00:00:{int(mid[1:]):02d}+00:00",
    }


def test_compute_trade_pnl_up_win():
    rec = _resolved_record("M1", "UP", 0.50, 1)
    gross, net = evaluator.compute_trade_pnl(rec)
    assert gross == pytest.approx(10.0 * (1 - 0.50))  # $5.00
    assert net == pytest.approx(5.0 - 0.20)  # minus 2% fee on $10


def test_compute_trade_pnl_up_loss():
    rec = _resolved_record("M1", "UP", 0.50, 0)
    gross, net = evaluator.compute_trade_pnl(rec)
    assert gross == pytest.approx(-5.0)
    assert net == pytest.approx(-5.0 - 0.20)


def test_compute_trade_pnl_down_win():
    rec = _resolved_record("M1", "DOWN", 0.50, 0)
    gross, net = evaluator.compute_trade_pnl(rec)
    # DOWN side: gross = notional * (entry - outcome) = 10 * (0.5 - 0) = 5
    assert gross == pytest.approx(5.0)
    assert net == pytest.approx(5.0 - 0.20)


def test_compute_trade_pnl_down_loss():
    rec = _resolved_record("M1", "DOWN", 0.50, 1)
    gross, net = evaluator.compute_trade_pnl(rec)
    assert gross == pytest.approx(-5.0)
    assert net == pytest.approx(-5.0 - 0.20)


def test_compute_trade_pnl_rejects_bad_outcome():
    rec = _resolved_record("M1", "UP", 0.5, 0)
    rec["resolved_outcome"] = 2
    with pytest.raises(ValueError):
        evaluator.compute_trade_pnl(rec)


def test_rolling_consistency_basic():
    net_pnls = [1.0] * 10  # one window of 10, all positive
    pct, pos, total = evaluator.compute_rolling_consistency(net_pnls, window=10)
    assert total == 1
    assert pos == 1
    assert pct == 1.0


def test_rolling_consistency_below_window():
    pct, pos, total = evaluator.compute_rolling_consistency([1.0] * 9, window=10)
    assert total == 0
    assert pos == 0
    assert pct == 0.0


def test_rolling_consistency_mixed():
    # 11 trades, windows 0..9 and 1..10
    net_pnls = [2.0] * 9 + [-100.0, 2.0]
    pct, pos, total = evaluator.compute_rolling_consistency(net_pnls, window=10)
    assert total == 2
    # window [0..9] = 9*2 + (-100) = -82 → negative
    # window [1..10] = 8*2 + (-100) + 2 = -82 → negative
    assert pos == 0
    assert pct == 0.0


def test_max_drawdown_rising_only():
    assert evaluator.compute_max_drawdown([1.0, 1.0, 1.0]) == 0.0


def test_max_drawdown_single_loss():
    # cum = [1, 2, -8], peak=2, trough=-8 → dd = 10
    assert evaluator.compute_max_drawdown([1.0, 1.0, -10.0]) == pytest.approx(10.0)


def test_max_drawdown_recovery():
    # cum = [5, 0, -5, 0, 5]; peak=5, trough=-5 → dd = 10
    assert evaluator.compute_max_drawdown(
        [5.0, -5.0, -5.0, 5.0, 5.0]
    ) == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# Evaluator — status ladder
# ---------------------------------------------------------------------------
def test_status_no_data():
    m = evaluator.compute_metrics([])
    assert m["status"] == "NO_DATA"
    assert m["n"] == 0


def test_status_insufficient_sample():
    resolved = [
        _resolved_record(f"M{i}", "UP", 0.4, 1)
        for i in range(10)
    ]
    m = evaluator.compute_metrics(resolved)
    assert m["status"] == "INSUFFICIENT_SAMPLE"
    assert m["n"] == 10


def test_status_pass_preliminary():
    # 50 resolved trades, all wins at entry=0.4, outcome=1, UP
    # gross per trade = 10 * (1 - 0.4) = 6; net = 6 - 0.2 = 5.80
    # All rolling windows are positive → consistency=1.0; max_dd=0
    resolved = [
        _resolved_record(f"M{i:03d}", "UP", 0.4, 1) for i in range(50)
    ]
    m = evaluator.compute_metrics(resolved)
    assert m["status"] == "PASS_PRELIMINARY"
    assert m["n"] == 50
    assert m["net_pnl_per_trade"] == pytest.approx(5.80)


def test_status_pass_signal_grade():
    resolved = [
        _resolved_record(f"M{i:04d}", "UP", 0.4, 1) for i in range(500)
    ]
    m = evaluator.compute_metrics(resolved)
    assert m["status"] == "PASS_SIGNAL_GRADE"
    assert m["n"] == 500


def test_status_fail_when_all_losses():
    resolved = [
        _resolved_record(f"M{i:03d}", "UP", 0.6, 0) for i in range(50)
    ]
    # gross = 10*(0-0.6) = -6; net = -6.2
    m = evaluator.compute_metrics(resolved)
    # This will also violate the drawdown cap quickly, so expect FAIL_RISK_CAP
    assert m["status"] == "FAIL_RISK_CAP"


def test_status_fail_risk_cap_sticky():
    # 25 wins then 25 losses → cum runs up $145, then drops $155 → dd > 150
    wins = [_resolved_record(f"M{i:03d}", "UP", 0.4, 1) for i in range(25)]
    losses = [
        _resolved_record(f"M{i:03d}", "UP", 0.6, 0) for i in range(25, 50)
    ]
    m = evaluator.compute_metrics(wins + losses)
    assert m["max_drawdown"] > evaluator.MAX_DRAWDOWN_CAP
    assert m["status"] == "FAIL_RISK_CAP"


# ---------------------------------------------------------------------------
# Evaluator — shape A/B resolution merging
# ---------------------------------------------------------------------------
def test_shape_a_resolution_merge(tmp_path):
    preds = tmp_path / "preds.jsonl"
    rows = [
        {
            "market_id": "M1",
            "predicted_side": "UP",
            "entry_price": 0.5,
            "notional_usd": 10.0,
            "fee_rate": 0.02,
            "prediction_time_utc": "2026-04-22T00:00:01+00:00",
        },
        {"market_id": "M1", "resolved_outcome": 1},
        {
            "market_id": "M2",
            "predicted_side": "DOWN",
            "entry_price": 0.5,
            "notional_usd": 10.0,
            "fee_rate": 0.02,
            "prediction_time_utc": "2026-04-22T00:00:02+00:00",
        },
    ]
    preds.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    resolved = evaluator.load_predictions_and_resolutions(str(preds))
    # Only M1 is resolved
    assert len(resolved) == 1
    assert resolved[0]["market_id"] == "M1"
    assert resolved[0]["resolved_outcome"] == 1


def test_shape_b_sidecar_overrides_shape_a(tmp_path, capsys):
    preds = tmp_path / "preds.jsonl"
    res = tmp_path / "resolutions.jsonl"
    preds.write_text(
        json.dumps(
            {
                "market_id": "M1",
                "predicted_side": "UP",
                "entry_price": 0.5,
                "notional_usd": 10.0,
                "fee_rate": 0.02,
                "prediction_time_utc": "2026-04-22T00:00:01+00:00",
            }
        )
        + "\n"
        + json.dumps({"market_id": "M1", "resolved_outcome": 0})
        + "\n"
    )
    res.write_text(json.dumps({"market_id": "M1", "resolved_outcome": 1}) + "\n")

    resolved = evaluator.load_predictions_and_resolutions(str(preds), str(res))
    assert len(resolved) == 1
    assert resolved[0]["resolved_outcome"] == 1
    captured = capsys.readouterr()
    assert "resolution conflict" in captured.err


# ---------------------------------------------------------------------------
# C10 v2 axis-1 rewrite — new runner tests (§9.2)
# ---------------------------------------------------------------------------
def _write_source_event(
    source_path,
    market_id="MFWD1",
    window_start="2026-04-24T00:00:00+00:00",
    source_origin="forward",
    cutoff=_DEFAULT_CUTOFF,
    journal_line_number=1,
    producer_config_hash="abcdef0123456789",
    extra=None,
):
    """Write a single source row that passes R11/R12 by default."""
    row = {
        "market_id": market_id,
        "market_window_start_utc": window_start,
        "binance_mid_at_t": 64000.0,
        "binance_mid_at_t_plus_30s": 64010.0,
        "poly_ask_up_at_t_plus_30s": 0.52,
        "poly_ask_down_at_t_plus_30s": 0.50,
        "resolution_time_utc": "2026-04-24T00:05:00+00:00",
        "source_origin": source_origin,
        "source_type": "direct_poll",
        "source_slug": "btc-updown-5m-1776988800",
        "source_asset": "btc",
        "source_created_at_utc": "2026-04-24T00:00:31+00:00",
        "source_committed_at_utc": "2026-04-24T00:00:52+00:00",
        "universe_tag": "btc_usdt_5m_binary",
        "t_live_cutoff_utc": cutoff,
        "t_live_cutoff_source": "cli",
        "journal_line_number": journal_line_number,
        "producer_config_hash": producer_config_hash,
        "producer_version": "axis2-merger-0.2.0",
        "binance_poll_lag_ms_at_t": 250,
        "binance_poll_lag_ms_at_t_plus_30s": 300,
        "clob_poll_lag_ms_at_t_plus_30s": 900,
        "clob_source_up": "rest_book",
        "clob_source_down": "rest_book",
        "clob_bid_observed_up": 0.47,
        "clob_bid_observed_down": 0.51,
    }
    if extra:
        row.update(extra)
    source_path.write_text(json.dumps(row) + "\n")


# R11 — reject replay-origin rows in forward mode
def test_runner_rejects_replay_source_rows(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    _write_source_event(source, source_origin="replay")
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "0.5",
            "--max-runtime-s", "1.0",
            "--warmup-timeout-s", "5.0",
            "--warmup-min-events", "0",
        ]
    )
    assert rc == 18
    payload = json.loads(status.read_text())
    assert payload["state"] == "refused_source_origin_mode"
    assert payload["n_refused_source_origin"] >= 1


# Option B dedup — rebuild from predictions file
def test_runner_refuses_to_reemit_market_id(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    _write_source_event(source, market_id="MDEDUP1")
    # First run: emits 1 prediction
    rc1 = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "0.5",
            "--max-runtime-s", "0.3",
            "--warmup-timeout-s", "5.0",
            "--warmup-min-events", "0",
        ]
    )
    assert rc1 == 0
    n1 = sum(1 for l in preds.read_text().splitlines() if l.strip())
    assert n1 == 1
    first_prediction = json.loads(preds.read_text().splitlines()[0])
    assert first_prediction["source_slug"] == "btc-updown-5m-1776988800"
    assert first_prediction["source_asset"] == "btc"
    assert first_prediction["source_type"] == "direct_poll"
    assert first_prediction["universe_tag"] == "btc_usdt_5m_binary"
    assert first_prediction["binance_poll_lag_ms_at_t_plus_30s"] == 300
    assert first_prediction["clob_poll_lag_ms_at_t_plus_30s"] == 900
    assert first_prediction["clob_source_up"] == "rest_book"
    assert first_prediction["clob_source_down"] == "rest_book"

    # Second run: rebuild dedup from predictions file — must not re-emit.
    # Shift source to simulate same event reappearing (cursor drift; but
    # dedup by market_id in predictions file wins).
    source.write_text(source.read_text() + json.dumps({
        "market_id": "MDEDUP1",  # duplicate market_id
        "market_window_start_utc": "2026-04-24T00:00:00+00:00",
        "binance_mid_at_t": 64000.0,
        "binance_mid_at_t_plus_30s": 64010.0,
        "poly_ask_up_at_t_plus_30s": 0.52,
        "poly_ask_down_at_t_plus_30s": 0.50,
        "resolution_time_utc": "2026-04-24T00:05:00+00:00",
        "source_origin": "forward",
        "t_live_cutoff_utc": _DEFAULT_CUTOFF,
    }) + "\n")
    # New market_id to confirm run isn't broken
    source.write_text(source.read_text() + json.dumps({
        "market_id": "MNEW1",
        "market_window_start_utc": "2026-04-24T01:00:00+00:00",
        "binance_mid_at_t": 64000.0,
        "binance_mid_at_t_plus_30s": 64010.0,
        "poly_ask_up_at_t_plus_30s": 0.52,
        "poly_ask_down_at_t_plus_30s": 0.50,
        "resolution_time_utc": "2026-04-24T01:05:00+00:00",
        "source_origin": "forward",
        "t_live_cutoff_utc": _DEFAULT_CUTOFF,
    }) + "\n")
    rc2 = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "0.5",
            "--max-runtime-s", "0.3",
            "--warmup-timeout-s", "5.0",
            "--warmup-min-events", "0",
        ]
    )
    assert rc2 == 0
    recs = [json.loads(l) for l in preds.read_text().splitlines() if l.strip()]
    mids = [r["market_id"] for r in recs]
    assert mids.count("MDEDUP1") == 1  # not re-emitted
    assert "MNEW1" in mids


# R4 — pre-reg blob SHA drift blocks startup
def test_runner_holdout_binding_drift_blocks_startup(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    # Monkeypatch blob SHA to a non-matching value
    monkeypatch.setattr(
        runner, "compute_prereg_blob_sha", lambda p: "f" * 40
    )
    source = tmp_path / "source.jsonl"
    source.touch()
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
        ]
    )
    assert rc == 9
    payload = json.loads(status.read_text())
    assert payload["state"] == "blocked_prereg_blob_drift"
    assert payload["actual_blob"] == "f" * 40


# R3 + R4 — section J and §14 both required
def test_runner_section_j_plus_holdout_both_required(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    # Pre-reg with §J filled but NO §14 block
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        "## 13. Section J Override\n\n"
        "OVERRIDE GRANTED\n"
        "Granted by: real-user@example.com\n"
        "Granted at (UTC): 2026-04-23T12:00:00Z\n"
        "Scope: test scope\n"
        "Rationale: test\n"
        "Stop condition: test\n"
    )
    source = tmp_path / "source.jsonl"
    source.touch()
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
        ]
    )
    assert rc == 9
    assert json.loads(status.read_text())["state"] == "blocked_cutoff_missing"


# M1 — refuse archive path as source or predictions
def test_runner_refuses_archive_path_as_source_or_predictions(
    tmp_path, monkeypatch
):
    preds = tmp_path / "data" / "replay_archives" / "preds.jsonl"
    preds.parent.mkdir(parents=True, exist_ok=True)
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    source.touch()
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
        ]
    )
    assert rc == 8
    assert json.loads(status.read_text())["state"] == "blocked_archive_path"


def test_runner_refuses_symlink_to_archive_path(
    tmp_path, monkeypatch
):
    archive = tmp_path / "data" / "replay_archives"
    archive.mkdir(parents=True)
    archived_source = archive / "source.jsonl"
    archived_source.touch()
    source = tmp_path / "source_link.jsonl"
    source.symlink_to(archived_source)

    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)

    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
        ]
    )
    assert rc == 8
    assert json.loads(status.read_text())["state"] == "blocked_archive_path"


# Prediction time >= cutoff (per-row stamping)
def test_runner_stamps_prediction_time_after_cutoff(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    _write_source_event(source, market_id="MSTAMP1")
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--heartbeat-interval-s", "0.5",
            "--max-runtime-s", "0.3",
            "--warmup-timeout-s", "5.0",
            "--warmup-min-events", "0",
        ]
    )
    assert rc == 0
    lines = [l for l in preds.read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["prediction_time_utc"] >= _DEFAULT_CUTOFF
    assert rec["t_live_cutoff_utc"] == _DEFAULT_CUTOFF
    assert "prereg_git_blob_sha" in rec
    assert "signal_inputs_hash" in rec
    assert rec["entry_price_side"] == rec["predicted_side"]
    assert rec["source_origin"] == "forward"


# R5 — override predates cutoff
def test_runner_refuses_retroactive_override(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    # Granted at BEFORE cutoff — retroactive
    prereg = _write_valid_override_prereg(
        tmp_path / "prereg.md",
        t_live_cutoff_utc="2026-04-23T12:00:00+00:00",
        granted_at_utc="2026-04-22T08:00:00Z",
    )
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    source.touch()
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
        ]
    )
    assert rc == 17
    assert (
        json.loads(status.read_text())["state"]
        == "blocked_override_predates_cutoff"
    )


# R6 — section J Launch at t_live_cutoff_utc mismatch
def test_runner_section_j_cutoff_mismatch(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    # Write prereg with mismatching Launch at t_live_cutoff_utc vs §14.
    prereg_path = tmp_path / "prereg.md"
    text = (
        "## 13. Section J Override\n\n"
        "OVERRIDE GRANTED\n"
        "Granted by: real-user@example.com\n"
        "Granted at (UTC): 2026-04-23T12:00:00Z\n"
        "Scope: test scope\n"
        "Rationale: test rationale\n"
        "Stop condition: test stop\n"
        "Launch at t_live_cutoff_utc: 2020-01-01T00:00:00+00:00\n"
        "\n## 14. Holdout Binding\n\n"
        "t_live_cutoff_utc: 2020-06-01T00:00:00+00:00\n"
        "prereg_file_path: prereg.md\n"
        f"prereg_git_blob_sha: {'a' * 40}\n"
    )
    prereg_path.write_text(text)
    _install_blob_sha_match(monkeypatch, prereg_path)
    source = tmp_path / "source.jsonl"
    source.touch()
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg_path),
            "--section-j-override-confirmed",
            "--source", str(source),
        ]
    )
    assert rc == 19
    assert (
        json.loads(status.read_text())["state"]
        == "blocked_override_cutoff_mismatch"
    )


# R9 — cursor cutoff/blob drift
def test_runner_refuses_on_cursor_cutoff_drift(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor_path = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    source.touch()
    # Seed cursor with DIFFERENT cutoff than §14.
    cursor_path.write_text(json.dumps({
        "source_byte_offset": 0,
        "source_path_resolved": str(source.resolve()),
        "source_inode": source.stat().st_ino,
        "source_size_floor": 0,
        "t_live_cutoff_utc": "1999-12-31T00:00:00+00:00",  # drift
        "prereg_git_blob_sha": "a" * 40,
        "config_hash": runner.frozen_config_hash(),
        "cursor_schema_version": runner.CURSOR_SCHEMA_VERSION,
        "events_seen": 0,
        "predictions_emitted": 0,
        "last_prediction_market_id": None,
        "last_prediction_time_utc": "2020-01-01T00:00:00+00:00",
        "cursor_written_at_utc": "2020-01-01T00:00:00+00:00",
    }))
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor_path),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--warmup-timeout-s", "2.0",
            "--max-runtime-s", "1.0",
            "--warmup-min-events", "0",
        ]
    )
    assert rc == 11
    assert (
        json.loads(status.read_text())["state"]
        == "refused_cutoff_or_blob_drift_via_cursor"
    )


# R10 — source rotation (inode change)
def test_runner_refuses_on_source_rotation(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor_path = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    claimed_blob = _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    source.touch()
    # Seed cursor with WRONG inode to simulate rotation.
    cursor_path.write_text(json.dumps({
        "source_byte_offset": 0,
        "source_path_resolved": str(source.resolve()),
        "source_inode": 99999999,  # bogus inode
        "source_size_floor": 0,
        "t_live_cutoff_utc": _DEFAULT_CUTOFF,
        "prereg_git_blob_sha": claimed_blob,
        "config_hash": runner.frozen_config_hash(),
        "cursor_schema_version": runner.CURSOR_SCHEMA_VERSION,
        "events_seen": 0,
        "predictions_emitted": 0,
        "last_prediction_market_id": None,
        "last_prediction_time_utc": "2020-01-01T00:00:00+00:00",
        "cursor_written_at_utc": "2020-01-01T00:00:00+00:00",
    }))
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor_path),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--warmup-timeout-s", "2.0",
            "--max-runtime-s", "1.0",
            "--warmup-min-events", "0",
        ]
    )
    assert rc == 16
    assert json.loads(status.read_text())["state"] == "refused_source_rotated"


# R13 — predictions file contains pre-cutoff row
def test_runner_refuses_contaminated_predictions_file(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    source.touch()
    # Seed predictions file with a pre-cutoff row.
    preds.write_text(json.dumps({
        "market_id": "OLD1",
        "prediction_time_utc": "1999-01-01T00:00:00+00:00",
        "config_hash": runner.frozen_config_hash(),
        "t_live_cutoff_utc": _DEFAULT_CUTOFF,
        "prereg_git_blob_sha": "a" * 40,
    }) + "\n")
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--warmup-timeout-s", "1.0",
            "--max-runtime-s", "0.5",
            "--warmup-min-events", "0",
        ]
    )
    assert rc == 12
    assert (
        json.loads(status.read_text())["state"]
        == "refused_contaminated_predictions_file"
    )


# R14 — duplicate market_id inside predictions file
def test_runner_refuses_on_duplicate_market_id_in_predictions(
    tmp_path, monkeypatch
):
    preds = tmp_path / "preds.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    prereg = _write_valid_override_prereg(tmp_path / "prereg.md")
    claimed_blob = _install_blob_sha_match(monkeypatch, prereg)
    source = tmp_path / "source.jsonl"
    source.touch()
    # Two rows with same market_id in predictions file.
    row1 = {
        "market_id": "DUP1",
        "prediction_time_utc": "2024-01-01T00:00:00+00:00",
        "config_hash": runner.frozen_config_hash(),
        "t_live_cutoff_utc": _DEFAULT_CUTOFF,
        "prereg_git_blob_sha": claimed_blob,
    }
    row2 = dict(row1)
    row2["prediction_time_utc"] = "2024-01-02T00:00:00+00:00"
    preds.write_text(json.dumps(row1) + "\n" + json.dumps(row2) + "\n")
    rc = runner.main(
        [
            "--predictions-path", str(preds),
            "--status-path", str(status),
            "--cursor-path", str(cursor),
            "--prereg-path", str(prereg),
            "--section-j-override-confirmed",
            "--source", str(source),
            "--poll-interval-s", "0.05",
            "--warmup-timeout-s", "1.0",
            "--max-runtime-s", "0.5",
            "--warmup-min-events", "0",
        ]
    )
    assert rc == 15
    assert (
        json.loads(status.read_text())["state"]
        == "refused_duplicate_in_predictions_file"
    )


# R15 — signal code SHA-256 unchanged
def test_signal_code_sha256_unchanged():
    actual = runner.compute_signal_code_sha256()
    assert actual == runner.SIGNAL_CODE_SHA256_EXPECTED


# Additional: smoke-test isolation (C10 v2 §4 runner row 11)
def test_smoke_test_defaults_to_smoke_paths(tmp_path, monkeypatch):
    """Default --smoke-test should write to smoke paths, not production."""
    # Point both smoke path defaults into tmp_path (patch module-level).
    monkeypatch.setattr(
        runner, "DEFAULT_SMOKE_PREDICTIONS_PATH",
        str(tmp_path / "smoke_preds.jsonl"),
    )
    monkeypatch.setattr(
        runner, "DEFAULT_SMOKE_STATUS_PATH",
        str(tmp_path / "smoke_status.json"),
    )
    # Production paths NOT touched:
    prod_preds = tmp_path / "prod_preds.jsonl"
    prod_status = tmp_path / "prod_status.json"
    monkeypatch.setattr(runner, "DEFAULT_PREDICTIONS_PATH", str(prod_preds))
    monkeypatch.setattr(runner, "DEFAULT_STATUS_PATH", str(prod_status))

    rc = runner.main(["--smoke-test"])
    assert rc == 0
    assert Path(tmp_path / "smoke_preds.jsonl").exists()
    assert Path(tmp_path / "smoke_status.json").exists()
    assert not prod_preds.exists()
    assert not prod_status.exists()
