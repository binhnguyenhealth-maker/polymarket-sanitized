"""Tests for the Wave 2 Shadow Alpha v0.2b conviction-filter paper variant.

Coverage:
  - Filter accepts high-momentum / high-entry rows.
  - Filter rejects low-momentum rows (counts in rows_rejected_low_momentum).
  - Filter rejects low-entry rows (counts in rows_rejected_low_entry).
  - Filter rejects rows missing required fields (rejected_other).
  - Runner refuses baseline (v0.2 axis-2 + v0.1) output paths.
  - Runner refuses replay/archive paths.
  - Runner refuses non-forward source_origin.
  - Runner refuses non-direct_poll source_type.
  - Pre-cutoff source rows are skipped (rows_rejected_pre_cutoff++).
  - Predictions file scan rebuilds dedup set + invariant guards.
  - Emitted predictions never go to baseline files.
  - The evaluator scores v0.2b predictions/resolutions correctly.
  - The dashboard /api/shadow_alpha_axis2b returns NO_DATA when empty.
  - The dashboard /api/shadow_alpha_axis2b returns live counts when populated.
  - The dashboard /api/shadow_alpha_compare returns both variants without
    blending them.

All tests use pytest tmp_path fixtures and synthetic JSONL — no real
files are read.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import polybot.dashboard.btc5m_dashboard_v2 as dashboard
from polybot.research import shadow_alpha_eval_v0_2

import wave2_shadow_alpha_axis2b_runner as runner


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ws() -> datetime:
    return datetime(2026, 4, 26, 12, 0, tzinfo=timezone.utc)


def _source_row(
    market_id: str,
    *,
    mid_t: float = 60_000.0,
    mid_t30: float | None = None,
    poly_ask_up: float = 0.32,
    poly_ask_down: float = 0.69,
    source_origin: str = "forward",
    source_type: str = "direct_poll",
    window_start: datetime | None = None,
    extra: dict | None = None,
) -> dict:
    """Build a synthetic axis-2 source row matching the merger's schema."""
    if mid_t30 is None:
        # Default: +25 bps move so accept tier
        mid_t30 = mid_t * 1.0025
    ws = window_start or _ws()
    row = {
        "market_id": market_id,
        "market_window_start_utc": ws.isoformat(),
        "binance_mid_at_t": float(mid_t),
        "binance_mid_at_t_plus_30s": float(mid_t30),
        "poly_ask_up_at_t_plus_30s": float(poly_ask_up),
        "poly_ask_down_at_t_plus_30s": float(poly_ask_down),
        "source_origin": source_origin,
        "source_type": source_type,
        "source_slug": f"btc-updown-5m-{int(ws.timestamp())}",
        "source_asset": "btc",
        "logged_at_utc": ws.isoformat(),
        "producer_config_hash": "test_producer_hash",
        "producer_version": "axis2b-test-0.0.1",
        "t_live_cutoff_source": "test",
        "binance_poll_lag_ms_at_t": 300,
        "binance_poll_lag_ms_at_t_plus_30s": 320,
        "clob_poll_lag_ms_at_t_plus_30s": 800,
        "clob_source_up": "rest_book",
        "clob_source_down": "rest_book",
    }
    if extra:
        row.update(extra)
    return row


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True))
            f.write("\n")


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True))
        f.write("\n")


def _file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure filter unit tests
# ---------------------------------------------------------------------------
class TestApplyConvictionFilter:
    def test_accepts_high_momentum_high_entry_up(self) -> None:
        row = _source_row(
            "m1",
            mid_t=60_000.0,
            mid_t30=60_120.0,  # +20 bps move → momentum_bps == 20
            poly_ask_up=0.65,
            poly_ask_down=0.40,
        )
        d = runner.apply_conviction_filter(row)
        assert d.accepted is True
        assert d.rejected_reason is None
        assert d.side == "UP"
        assert d.entry_price == pytest.approx(0.65)
        assert d.momentum_bps == pytest.approx(20.0, rel=1e-6)

    def test_accepts_high_momentum_high_entry_down(self) -> None:
        row = _source_row(
            "m2",
            mid_t=60_000.0,
            mid_t30=59_880.0,  # -20 bps move → still 20 bps momentum (abs)
            poly_ask_up=0.30,
            poly_ask_down=0.70,
        )
        d = runner.apply_conviction_filter(row)
        assert d.accepted is True
        assert d.side == "DOWN"
        assert d.entry_price == pytest.approx(0.70)
        assert d.momentum_bps == pytest.approx(20.0, rel=1e-6)

    def test_rejects_low_momentum(self) -> None:
        row = _source_row(
            "m3",
            mid_t=60_000.0,
            mid_t30=60_006.0,  # +1 bps move → below threshold
            poly_ask_up=0.65,
            poly_ask_down=0.40,
        )
        d = runner.apply_conviction_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "low_momentum"
        assert d.momentum_bps == pytest.approx(1.0, rel=1e-6)

    def test_rejects_low_entry_price(self) -> None:
        row = _source_row(
            "m4",
            mid_t=60_000.0,
            mid_t30=60_120.0,  # +20 bps fine
            poly_ask_up=0.55,  # below 0.60 threshold for UP side
            poly_ask_down=0.50,
        )
        d = runner.apply_conviction_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "low_entry"
        assert d.side == "UP"
        assert d.entry_price == pytest.approx(0.55)

    def test_exact_threshold_momentum_2bps_accepted(self) -> None:
        row = _source_row(
            "m5",
            mid_t=60_000.0,
            mid_t30=60_012.0,  # +2 bps (exactly at threshold)
            poly_ask_up=0.65,
            poly_ask_down=0.40,
        )
        d = runner.apply_conviction_filter(row)
        assert d.accepted is True

    def test_exact_threshold_entry_60c_accepted(self) -> None:
        row = _source_row(
            "m6",
            mid_t=60_000.0,
            mid_t30=60_120.0,
            poly_ask_up=0.60,  # exactly at threshold
            poly_ask_down=0.50,
        )
        d = runner.apply_conviction_filter(row)
        assert d.accepted is True
        assert d.entry_price == pytest.approx(0.60)

    def test_missing_field_returns_other(self) -> None:
        row = {"market_id": "m7", "binance_mid_at_t": 60_000.0}
        d = runner.apply_conviction_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "other"

    def test_zero_mid_returns_other(self) -> None:
        row = _source_row("m8", mid_t=0.0, mid_t30=0.0)
        d = runner.apply_conviction_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "other"

    def test_momentum_bps_function_direct(self) -> None:
        assert runner.momentum_bps(60_000.0, 60_120.0) == pytest.approx(20.0)
        assert runner.momentum_bps(60_000.0, 59_880.0) == pytest.approx(20.0)
        assert runner.momentum_bps(60_000.0, 60_000.0) == pytest.approx(0.0)
        assert runner.momentum_bps(0.0, 60_000.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Path guard tests
# ---------------------------------------------------------------------------
class TestPathGuards:
    @pytest.mark.parametrize(
        "leaf",
        [
            "wave2_shadow_alpha_axis2_predictions.jsonl",
            "wave2_shadow_alpha_axis2_resolutions.jsonl",
            "wave2_shadow_alpha_axis2_status.json",
            "wave2_shadow_alpha_axis2_cursor.json",
            "wave2_shadow_alpha_axis2_resolver_status.json",
            "wave2_shadow_alpha_axis2_resolver_cursor.json",
            "wave2_shadow_alpha_predictions.jsonl",
            "wave2_shadow_alpha_resolutions.jsonl",
            "wave2_shadow_alpha_status.json",
            "wave2_shadow_alpha_cursor.json",
            "paper_trades.jsonl",
            "live_trades.jsonl",
        ],
    )
    def test_baseline_paths_refused(self, leaf: str, tmp_path: Path) -> None:
        path = tmp_path / leaf
        with pytest.raises(RuntimeError, match="refuses to use a baseline"):
            runner._assert_not_baseline_output_path(str(path), "predictions")

    def test_axis2b_path_accepted(self, tmp_path: Path) -> None:
        path = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
        # Should not raise.
        runner._assert_not_baseline_output_path(str(path), "predictions")

    def test_archive_path_refused(self, tmp_path: Path) -> None:
        archive_dir = tmp_path / "data" / "replay_archives" / "snap"
        archive_dir.mkdir(parents=True)
        path = archive_dir / "wave2_shadow_alpha_axis2b_predictions.jsonl"
        path.touch()
        with pytest.raises(RuntimeError, match="refused_archive_path"):
            runner._assert_not_archive_path(str(path))

    def test_emit_prediction_refuses_baseline_path(
        self, tmp_path: Path
    ) -> None:
        baseline = tmp_path / "wave2_shadow_alpha_axis2_predictions.jsonl"
        decision = runner.FilterDecision(
            accepted=True,
            rejected_reason=None,
            side="UP",
            entry_price=0.65,
            momentum_bps=20.0,
        )
        event = _source_row("mid_baseline_block", mid_t=60_000.0, mid_t30=60_120.0,
                            poly_ask_up=0.65, poly_ask_down=0.40)
        record = runner.build_prediction_record(event, decision)
        with pytest.raises(RuntimeError, match="refuses to use a baseline"):
            runner.emit_prediction(
                record,
                str(baseline),
                t_live_cutoff_utc="2026-04-26T00:00:00+00:00",
                source_row=event,
            )


# ---------------------------------------------------------------------------
# Build / emit tests
# ---------------------------------------------------------------------------
class TestPredictionEmit:
    def test_record_matches_baseline_shape(self) -> None:
        event = _source_row("m9", mid_t=60_000.0, mid_t30=60_120.0,
                            poly_ask_up=0.65, poly_ask_down=0.40)
        decision = runner.apply_conviction_filter(event)
        record = runner.build_prediction_record(event, decision)
        # Shape must include the fields the v0.2 evaluator reads
        for key in (
            "market_id", "market_window_start_utc", "prediction_time_utc",
            "predicted_side", "entry_price", "notional_usd", "fee_rate",
            "slippage_bps", "signal_name", "binance_mid_at_t",
            "binance_mid_at_t_plus_30s", "poly_ask_up_at_t_plus_30s",
            "poly_ask_down_at_t_plus_30s", "v02b_momentum_bps",
            "v02b_filter_momentum_bps_threshold",
            "v02b_filter_entry_price_threshold", "v02b_config_hash",
        ):
            assert key in record, f"missing field: {key}"
        assert record["signal_name"] == runner.SIGNAL_NAME
        assert record["entry_price"] == pytest.approx(0.65)
        assert record["notional_usd"] == 10.0
        assert record["fee_rate"] == 0.02

    def test_emit_writes_one_line_with_provenance(self, tmp_path: Path) -> None:
        out = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
        event = _source_row("m10", mid_t=60_000.0, mid_t30=60_120.0,
                            poly_ask_up=0.65, poly_ask_down=0.40)
        decision = runner.apply_conviction_filter(event)
        record = runner.build_prediction_record(event, decision)
        runner.emit_prediction(
            record, str(out),
            t_live_cutoff_utc="2026-04-26T00:00:00+00:00",
            source_row=event,
        )
        lines = out.read_text().strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["market_id"] == "m10"
        assert rec["source_origin"] == "forward"
        assert rec["source_type"] == "direct_poll"
        assert rec["t_live_cutoff_utc"] == "2026-04-26T00:00:00+00:00"
        assert rec["variant"] == "axis2b"
        assert rec["v02b_momentum_bps"] == pytest.approx(20.0)
        assert rec["config_hash"] == runner.v02b_config_hash()
        assert rec["v02b_config_hash"] == runner.v02b_config_hash()


# ---------------------------------------------------------------------------
# Live-mode end-to-end integration tests (run_live with synthetic source)
# ---------------------------------------------------------------------------
def _setup_live_run(
    tmp_path: Path,
    rows: list[dict],
    cutoff: str = "2026-04-26T00:00:00+00:00",
    max_runtime_s: float = 1.5,
) -> tuple[runner.LiveRunConfig, Path, Path, Path]:
    src = tmp_path / "axis2_source.jsonl"
    preds = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    status = tmp_path / "wave2_shadow_alpha_axis2b_status.json"
    cursor = tmp_path / "wave2_shadow_alpha_axis2b_cursor.json"
    _write_jsonl(src, rows)
    cfg = runner.LiveRunConfig(
        source_path=str(src),
        predictions_path=str(preds),
        status_path=str(status),
        cursor_path=str(cursor),
        t_live_cutoff_utc=cutoff,
        poll_interval_s=0.05,
        heartbeat_interval_s=0.05,
        max_runtime_s=max_runtime_s,
    )
    return cfg, src, preds, status


class TestRunLive:
    def test_filter_accepts_and_rejects_per_diagnostics(
        self, tmp_path: Path
    ) -> None:
        rows = [
            # Accepted: +20 bps momentum, entry 0.65 (UP)
            _source_row(
                "accepted_up", mid_t=60_000.0, mid_t30=60_120.0,
                poly_ask_up=0.65, poly_ask_down=0.40,
            ),
            # Rejected low_momentum: +1 bps
            _source_row(
                "rej_low_mom", mid_t=60_000.0, mid_t30=60_006.0,
                poly_ask_up=0.70, poly_ask_down=0.40,
            ),
            # Rejected low_entry: +20 bps but UP entry only 0.55
            _source_row(
                "rej_low_entry", mid_t=60_000.0, mid_t30=60_120.0,
                poly_ask_up=0.55, poly_ask_down=0.50,
            ),
            # Accepted: -20 bps move (DOWN), entry 0.70
            _source_row(
                "accepted_down", mid_t=60_000.0, mid_t30=59_880.0,
                poly_ask_up=0.30, poly_ask_down=0.70,
            ),
        ]
        cfg, src, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 0
        emitted = preds.read_text().strip().splitlines()
        emitted_ids = [json.loads(l)["market_id"] for l in emitted]
        assert sorted(emitted_ids) == ["accepted_down", "accepted_up"]
        s = json.loads(status.read_text())
        assert s["rows_accepted"] == 2
        assert s["rows_rejected_low_momentum"] == 1
        assert s["rows_rejected_low_entry"] == 1
        assert s["source_rows_seen"] == 4
        assert s["rows_rejected_pre_cutoff"] == 0
        assert s["latest_momentum_bps"] is not None
        assert s["latest_entry_price"] is not None

    def test_pre_cutoff_rows_skipped(self, tmp_path: Path) -> None:
        old_window = datetime(2026, 4, 25, 0, 0, tzinfo=timezone.utc)
        new_window = datetime(2026, 4, 26, 12, 0, tzinfo=timezone.utc)
        rows = [
            _source_row(
                "old_row", mid_t=60_000.0, mid_t30=60_120.0,
                poly_ask_up=0.65, poly_ask_down=0.40,
                window_start=old_window,
            ),
            _source_row(
                "new_row", mid_t=60_000.0, mid_t30=60_120.0,
                poly_ask_up=0.65, poly_ask_down=0.40,
                window_start=new_window,
            ),
        ]
        cfg, _, preds, status = _setup_live_run(
            tmp_path, rows, cutoff="2026-04-26T00:00:00+00:00",
        )
        rc = runner.run_live(cfg)
        assert rc == 0
        emitted_ids = [
            json.loads(l)["market_id"]
            for l in preds.read_text().strip().splitlines()
        ]
        assert emitted_ids == ["new_row"]
        s = json.loads(status.read_text())
        assert s["rows_rejected_pre_cutoff"] == 1
        assert s["rows_accepted"] == 1

    def test_non_forward_source_origin_hard_exits(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _source_row(
                "replay_row",
                mid_t=60_000.0,
                mid_t30=60_120.0,
                poly_ask_up=0.65,
                poly_ask_down=0.40,
                source_origin="replay",
            ),
        ]
        cfg, _, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 18
        s = json.loads(status.read_text())
        # The status file is written at exit time (the finally block) so the
        # final state is "stopped" with the rejection counter recorded.
        assert s["rows_rejected_source_origin"] >= 1
        assert s["last_refused_reason"] is not None
        assert "source_origin" in s["last_refused_reason"]
        # Predictions file may not exist (no rows ever emitted); if it
        # does it must be empty.
        assert (not preds.exists()) or preds.read_text().strip() == ""

    def test_non_direct_poll_source_type_hard_exits(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _source_row(
                "wrong_type",
                mid_t=60_000.0,
                mid_t30=60_120.0,
                poly_ask_up=0.65,
                poly_ask_down=0.40,
                source_type="websocket_aggregated",
            ),
        ]
        cfg, _, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 18
        s = json.loads(status.read_text())
        assert s["rows_rejected_source_type"] >= 1

    def test_dedup_on_restart(self, tmp_path: Path) -> None:
        rows = [
            _source_row(
                "dup1", mid_t=60_000.0, mid_t30=60_120.0,
                poly_ask_up=0.65, poly_ask_down=0.40,
            ),
        ]
        cfg, src, preds, status = _setup_live_run(tmp_path, rows)
        rc1 = runner.run_live(cfg)
        assert rc1 == 0
        # Append another DIFFERENT row plus a duplicate of the first
        new_row = _source_row(
            "dup2", mid_t=60_000.0, mid_t30=60_120.0,
            poly_ask_up=0.65, poly_ask_down=0.40,
        )
        # Re-write the source with both rows and run again
        with src.open("a") as f:
            f.write(json.dumps(new_row, sort_keys=True) + "\n")
        # Manually inject a duplicate of dup1 as a fresh source row
        dup_again = _source_row(
            "dup1", mid_t=60_000.0, mid_t30=60_120.0,
            poly_ask_up=0.65, poly_ask_down=0.40,
        )
        with src.open("a") as f:
            f.write(json.dumps(dup_again, sort_keys=True) + "\n")
        rc2 = runner.run_live(cfg)
        assert rc2 == 0
        emitted = [
            json.loads(l) for l in preds.read_text().strip().splitlines()
        ]
        emitted_ids = [r["market_id"] for r in emitted]
        # dup1 should appear exactly once (initial run); dup2 added once
        assert emitted_ids == ["dup1", "dup2"]


# ---------------------------------------------------------------------------
# Baseline-isolation: full pipeline cannot touch v0.2 baseline files
# ---------------------------------------------------------------------------
class TestBaselineIsolation:
    def test_runner_writes_only_to_axis2b_paths(self, tmp_path: Path) -> None:
        # Simulate baseline files alongside the test sandbox.
        baseline_preds = tmp_path / "wave2_shadow_alpha_axis2_predictions.jsonl"
        baseline_preds.write_text(json.dumps({"market_id": "BASELINE"}) + "\n")
        baseline_status = tmp_path / "wave2_shadow_alpha_axis2_status.json"
        baseline_status.write_text("{}")

        baseline_preds_sha_before = _file_sha256(baseline_preds)
        baseline_status_sha_before = _file_sha256(baseline_status)

        rows = [
            _source_row("m_iso", mid_t=60_000.0, mid_t30=60_120.0,
                        poly_ask_up=0.65, poly_ask_down=0.40),
        ]
        cfg, _, _, _ = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 0

        baseline_preds_sha_after = _file_sha256(baseline_preds)
        baseline_status_sha_after = _file_sha256(baseline_status)

        assert baseline_preds_sha_before == baseline_preds_sha_after
        assert baseline_status_sha_before == baseline_status_sha_after

    def test_paths_are_axis2b_only(self) -> None:
        assert "axis2b" in runner.DEFAULT_PREDICTIONS_PATH
        assert "axis2b" in runner.DEFAULT_STATUS_PATH
        assert "axis2b" in runner.DEFAULT_CURSOR_PATH
        # Source is intentionally shared (read-only):
        assert runner.DEFAULT_SOURCE_PATH.endswith(
            "wave2_shadow_alpha_axis2_source.jsonl"
        )


# ---------------------------------------------------------------------------
# Evaluator coverage: v0.2 evaluator should score v0.2b rows
# ---------------------------------------------------------------------------
class TestEvaluatorOnAxis2b:
    def _build_resolved_pair(self, market_id: str, side: str,
                             entry: float, outcome: int,
                             cutoff: str) -> tuple[dict, dict, dict]:
        ws = datetime(2026, 4, 26, 12, 0, tzinfo=timezone.utc)
        pt = ws + timedelta(seconds=30)
        decision = runner.FilterDecision(
            accepted=True, rejected_reason=None, side=side,
            entry_price=entry, momentum_bps=20.0,
        )
        # Construct an event compatible with build_prediction_record
        if side == "UP":
            mid_t30 = 60_120.0
            poly_up, poly_down = entry, 0.40
        else:
            mid_t30 = 59_880.0
            poly_up, poly_down = 0.40, entry
        event = _source_row(
            market_id, mid_t=60_000.0, mid_t30=mid_t30,
            poly_ask_up=poly_up, poly_ask_down=poly_down,
            window_start=ws,
        )
        rec = runner.build_prediction_record(event, decision)
        # Add fields the runner's emit_prediction would set
        rec["logged_at_utc"] = pt.isoformat()
        rec["t_live_cutoff_utc"] = cutoff
        rec["prediction_time_utc"] = pt.isoformat()
        rec["config_hash"] = runner.v02b_config_hash()
        rec["variant"] = "axis2b"
        rec["source_origin"] = "forward"
        rec["source_type"] = "direct_poll"
        rec["source_slug"] = event["source_slug"]
        rec["source_asset"] = "btc"
        # Source row + resolution row
        src = dict(event)
        src["source_slug"] = event["source_slug"]
        res = {
            "market_id": market_id,
            "resolved_outcome": outcome,
            "resolution_source": "uma_oracle",
            "resolution_ts_ms": int(
                (ws + timedelta(minutes=10)).timestamp() * 1000
            ),
            "resolution_ts_utc": (ws + timedelta(minutes=10)).isoformat(),
            "resolver_version": "0.2.0",
            "written_at_utc": (ws + timedelta(minutes=10)).isoformat(),
            "window_close_expected_utc": (
                ws + timedelta(minutes=5)
            ).isoformat(),
        }
        return rec, src, res

    def test_evaluator_runs_on_v02b_rows(self, tmp_path: Path) -> None:
        cutoff = "2026-04-26T00:00:00+00:00"
        preds_path = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
        res_path = tmp_path / "wave2_shadow_alpha_axis2b_resolutions.jsonl"
        src_path = tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"

        # 5 winning trades (UP, outcome=1) + 2 losing trades (UP, outcome=0)
        rows = []
        for i in range(5):
            rec, src, res = self._build_resolved_pair(
                f"win_{i}", "UP", 0.65, outcome=1, cutoff=cutoff,
            )
            rows.append((rec, src, res))
        for i in range(2):
            rec, src, res = self._build_resolved_pair(
                f"loss_{i}", "UP", 0.65, outcome=0, cutoff=cutoff,
            )
            rows.append((rec, src, res))

        _write_jsonl(preds_path, [r[0] for r in rows])
        _write_jsonl(src_path, [r[1] for r in rows])
        _write_jsonl(res_path, [r[2] for r in rows])

        result = shadow_alpha_eval_v0_2.run_evaluation(
            predictions_path=str(preds_path),
            resolutions_path=str(res_path),
            source_path=str(src_path),
            holdout_only=False,
            require_invariants=False,
        )
        # Status will be OBSERVATION_ONLY (n=7 < 30). That's expected and
        # confirms the evaluator scored the v0.2b cohort end-to-end.
        assert result["status"] in {
            "OBSERVATION_ONLY",
            "PRELIMINARY_DIAGNOSTIC",
        }
        tf = result["cohorts"]["true_forward"]
        assert tf["n_resolved"] == 7
        # notional = $10. Per-trade gross = 10 * (outcome - entry) for UP.
        # 5 wins * 10 * (1 - 0.65) = 5 * 3.50 = $17.50
        # 2 losses * 10 * (0 - 0.65) = 2 * -6.50 = -$13.00
        # gross = $4.50
        assert tf["gross_pnl"] == pytest.approx(4.50, abs=1e-6)
        # net trades through compute_trade_pnl_cost_adjusted; we only confirm
        # it is finite and that win_rate matches.
        assert isinstance(tf["net_pnl"], (int, float))
        # win_rate is rounded to 4 decimal places by the evaluator
        assert tf["win_rate"] == pytest.approx(5 / 7, abs=1e-4)


# ---------------------------------------------------------------------------
# Dashboard endpoint tests
# ---------------------------------------------------------------------------
def _patch_axis2b_paths(monkeypatch, tmp_path: Path) -> dict[str, Path]:
    """Repoint every axis-2 + axis-2b path at a tmp dir so tests are hermetic."""
    # axis2b
    preds = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    res = tmp_path / "wave2_shadow_alpha_axis2b_resolutions.jsonl"
    runner_status = tmp_path / "wave2_shadow_alpha_axis2b_status.json"
    resolver_status = tmp_path / "wave2_shadow_alpha_axis2b_resolver_status.json"
    monkeypatch.setattr(dashboard, "AXIS2B_PREDICTIONS_JSONL", preds)
    monkeypatch.setattr(dashboard, "AXIS2B_RESOLUTIONS_JSONL", res)
    monkeypatch.setattr(dashboard, "AXIS2B_RUNNER_STATUS_JSON", runner_status)
    monkeypatch.setattr(
        dashboard, "AXIS2B_RESOLVER_STATUS_JSON", resolver_status
    )
    # axis2 baseline (used by the compare endpoint and by axis2b's
    # shared-source pointer)
    src = tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"
    base_preds = tmp_path / "wave2_shadow_alpha_axis2_predictions.jsonl"
    base_res = tmp_path / "wave2_shadow_alpha_axis2_resolutions.jsonl"
    base_runner_status = tmp_path / "wave2_shadow_alpha_axis2_status.json"
    base_merger_status = tmp_path / "wave2_shadow_alpha_axis2_merger_status.json"
    base_resolver_status = tmp_path / "wave2_shadow_alpha_axis2_resolver_status.json"
    monkeypatch.setattr(dashboard, "AXIS2_SOURCE_JSONL", src)
    monkeypatch.setattr(dashboard, "AXIS2_PREDICTIONS_JSONL", base_preds)
    monkeypatch.setattr(dashboard, "AXIS2_RESOLUTIONS_JSONL", base_res)
    monkeypatch.setattr(dashboard, "AXIS2_RUNNER_STATUS_JSON", base_runner_status)
    monkeypatch.setattr(dashboard, "AXIS2_MERGER_STATUS_JSON", base_merger_status)
    monkeypatch.setattr(
        dashboard, "AXIS2_RESOLVER_STATUS_JSON", base_resolver_status
    )
    monkeypatch.setattr(dashboard, "_route_cache", {})
    monkeypatch.setattr(dashboard, "_ps_snapshot", lambda: [])
    return {
        "preds": preds, "res": res, "runner_status": runner_status,
        "resolver_status": resolver_status, "src": src,
        "base_preds": base_preds, "base_res": base_res,
        "base_runner_status": base_runner_status,
        "base_merger_status": base_merger_status,
        "base_resolver_status": base_resolver_status,
    }


class TestDashboardAxis2bEndpoint:
    def test_endpoint_returns_no_data_when_empty(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        paths = _patch_axis2b_paths(monkeypatch, tmp_path)
        paths["preds"].write_text("")
        client = TestClient(dashboard.app)
        r = client.get("/api/shadow_alpha_axis2b")
        assert r.status_code == 200
        body = r.json()
        assert body["axis"] == "axis-2b"
        assert body["variant"] == "axis2b"
        assert body["alpha"]["status"] == "NO_DATA"

    def test_endpoint_returns_no_data_when_file_missing(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        _patch_axis2b_paths(monkeypatch, tmp_path)
        client = TestClient(dashboard.app)
        r = client.get("/api/shadow_alpha_axis2b")
        assert r.status_code == 200
        assert r.json()["alpha"]["status"] == "NO_DATA"

    def test_endpoint_returns_live_counts_when_populated(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        paths = _patch_axis2b_paths(monkeypatch, tmp_path)
        ws = datetime(2026, 4, 26, 12, 0, tzinfo=timezone.utc)
        pt = ws + timedelta(seconds=30)
        pred = {
            "market_id": "mid_d1",
            "market_window_start_utc": ws.isoformat(),
            "prediction_time_utc": pt.isoformat(),
            "predicted_side": "UP",
            "entry_price_side": "UP",
            "entry_price": 0.65,
            "notional_usd": 10.0,
            "fee_rate": 0.02,
            "config_hash": runner.v02b_config_hash(),
            "v02b_config_hash": runner.v02b_config_hash(),
            "v02b_momentum_bps": 20.0,
            "signal_name": runner.SIGNAL_NAME,
            "binance_mid_at_t": 60_000.0,
            "binance_mid_at_t_plus_30s": 60_120.0,
            "binance_poll_lag_ms_at_t": 300,
            "binance_poll_lag_ms_at_t_plus_30s": 320,
            "poly_ask_up_at_t_plus_30s": 0.65,
            "poly_ask_down_at_t_plus_30s": 0.40,
            "clob_poll_lag_ms_at_t_plus_30s": 800,
            "clob_bid_observed_up": 0.64,
            "clob_bid_observed_down": 0.39,
            "clob_source_up": "ws",
            "clob_source_down": "ws",
            "source_origin": "forward",
            "source_type": "direct_poll",
            "source_slug": "btc-updown-5m-1777140000",
            "source_asset": "btc",
            "producer_config_hash": "test_producer",
            "producer_version": "axis2b-test",
            "variant": "axis2b",
            "t_live_cutoff_utc": ws.isoformat(),
        }
        src = {
            "market_id": "mid_d1",
            "market_window_start_utc": ws.isoformat(),
            "source_slug": "btc-updown-5m-1777140000",
            "source_asset": "btc",
            "source_origin": "forward",
            "source_type": "direct_poll",
            "logged_at_utc": pt.isoformat(),
        }
        res = {
            "market_id": "mid_d1",
            "resolved_outcome": 1,
            "resolution_source": "uma_oracle",
            "resolution_ts_ms": int((ws + timedelta(minutes=10)).timestamp() * 1000),
        }
        _write_jsonl(paths["preds"], [pred])
        _write_jsonl(paths["src"], [src])
        _write_jsonl(paths["res"], [res])
        client = TestClient(dashboard.app)
        r = client.get("/api/shadow_alpha_axis2b")
        assert r.status_code == 200
        body = r.json()
        assert body["axis"] == "axis-2b"
        assert body["alpha"]["status"] in {
            "OBSERVATION_ONLY",
            "PRELIMINARY_DIAGNOSTIC",
            "DECISION_GRADE",
            "SIGNAL_GRADE",
            "MIXED",
            "FAIL",
        }
        contam = body["alpha"]["contamination_summary"]
        assert contam["n_total_predictions"] == 1
        assert contam["n_resolved"] == 1


class TestDashboardCompareEndpoint:
    def test_compare_returns_both_variants_no_blend(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        paths = _patch_axis2b_paths(monkeypatch, tmp_path)
        # Populate baseline with 1 row
        ws = datetime(2026, 4, 26, 12, 0, tzinfo=timezone.utc)
        pt = ws + timedelta(seconds=30)
        baseline_pred = {
            "market_id": "baseline_1",
            "market_window_start_utc": ws.isoformat(),
            "prediction_time_utc": pt.isoformat(),
            "predicted_side": "UP",
            "entry_price_side": "UP",
            "entry_price": 0.30,
            "notional_usd": 10.0,
            "fee_rate": 0.02,
            "config_hash": "baseline_hash",
            "signal_name": "momentum_30s",
            "binance_mid_at_t": 60_000.0,
            "binance_mid_at_t_plus_30s": 60_006.0,
            "binance_poll_lag_ms_at_t": 300,
            "binance_poll_lag_ms_at_t_plus_30s": 320,
            "poly_ask_up_at_t_plus_30s": 0.30,
            "poly_ask_down_at_t_plus_30s": 0.72,
            "clob_poll_lag_ms_at_t_plus_30s": 800,
            "clob_bid_observed_up": 0.29,
            "clob_bid_observed_down": 0.71,
            "clob_source_up": "ws",
            "clob_source_down": "ws",
            "source_origin": "forward",
            "source_type": "direct_poll",
            "source_slug": "btc-updown-5m-1777140000",
            "source_asset": "btc",
            "producer_config_hash": "test_producer",
            "producer_version": "axis2-test",
            "t_live_cutoff_utc": ws.isoformat(),
        }
        # Populate axis2b with 2 rows
        axis2b_pred_a = dict(baseline_pred)
        axis2b_pred_a.update({
            "market_id": "axis2b_a",
            "entry_price": 0.65,
            "v02b_momentum_bps": 20.0,
            "v02b_config_hash": runner.v02b_config_hash(),
            "config_hash": runner.v02b_config_hash(),
            "signal_name": runner.SIGNAL_NAME,
            "variant": "axis2b",
        })
        axis2b_pred_b = dict(axis2b_pred_a)
        axis2b_pred_b["market_id"] = "axis2b_b"
        # Source rows for cohort classification
        src_rows = []
        for mid in ("baseline_1", "axis2b_a", "axis2b_b"):
            src_rows.append({
                "market_id": mid,
                "market_window_start_utc": ws.isoformat(),
                "source_slug": "btc-updown-5m-1777140000",
                "source_asset": "btc",
                "source_origin": "forward",
                "source_type": "direct_poll",
                "logged_at_utc": pt.isoformat(),
            })
        # Resolutions: baseline_1 wins, axis2b_a wins, axis2b_b loses
        resolutions = []
        for mid, outcome in [
            ("baseline_1", 1),
            ("axis2b_a", 1),
            ("axis2b_b", 0),
        ]:
            resolutions.append({
                "market_id": mid,
                "resolved_outcome": outcome,
                "resolution_source": "uma_oracle",
                "resolution_ts_ms": int(
                    (ws + timedelta(minutes=10)).timestamp() * 1000
                ),
            })

        _write_jsonl(paths["base_preds"], [baseline_pred])
        _write_jsonl(paths["preds"], [axis2b_pred_a, axis2b_pred_b])
        _write_jsonl(paths["src"], src_rows)
        _write_jsonl(paths["base_res"], [r for r in resolutions if "baseline_1" == r["market_id"]])
        _write_jsonl(paths["res"], [r for r in resolutions if r["market_id"].startswith("axis2b_")])

        client = TestClient(dashboard.app)
        r = client.get("/api/shadow_alpha_compare")
        assert r.status_code == 200
        body = r.json()
        assert "axis2_baseline" in body
        assert "axis2b_conviction_filter" in body
        baseline_summary = body["axis2_baseline"]
        v02b_summary = body["axis2b_conviction_filter"]
        # Each side reports its own counts independently
        assert baseline_summary["n_total_predictions"] == 1
        assert v02b_summary["n_total_predictions"] == 2
        # No blending — paths come from their own variants
        assert "axis2b" in body["paths"]["axis2b_conviction_filter"][
            "predictions"
        ]
        assert "axis2b" not in body["paths"]["axis2_baseline"][
            "predictions"
        ]
        # No accidental blended sums
        # Baseline n_resolved is independent from axis2b n_resolved
        assert baseline_summary["n_resolved"] != v02b_summary["n_resolved"]


# ---------------------------------------------------------------------------
# CLI guard tests
# ---------------------------------------------------------------------------
class TestCLI:
    def test_main_blocks_without_paper_shadow_flag(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"
        src.write_text("")
        argv = [
            "--source", str(src),
            "--predictions-path", str(
                tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
            ),
            "--status-path", str(
                tmp_path / "wave2_shadow_alpha_axis2b_status.json"
            ),
            "--cursor-path", str(
                tmp_path / "wave2_shadow_alpha_axis2b_cursor.json"
            ),
        ]
        rc = runner.main(argv)
        assert rc == 3

    def test_main_blocks_when_predictions_path_is_baseline(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"
        src.write_text("")
        baseline = tmp_path / "wave2_shadow_alpha_axis2_predictions.jsonl"
        argv = [
            "--paper-shadow-confirmed",
            "--source", str(src),
            "--predictions-path", str(baseline),
            "--status-path", str(
                tmp_path / "wave2_shadow_alpha_axis2b_status.json"
            ),
            "--cursor-path", str(
                tmp_path / "wave2_shadow_alpha_axis2b_cursor.json"
            ),
        ]
        rc = runner.main(argv)
        assert rc == 8

    def test_main_blocks_when_source_missing(self, tmp_path: Path) -> None:
        argv = [
            "--paper-shadow-confirmed",
            "--source", str(tmp_path / "nope.jsonl"),
            "--predictions-path", str(
                tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
            ),
            "--status-path", str(
                tmp_path / "wave2_shadow_alpha_axis2b_status.json"
            ),
            "--cursor-path", str(
                tmp_path / "wave2_shadow_alpha_axis2b_cursor.json"
            ),
        ]
        rc = runner.main(argv)
        assert rc == 6
