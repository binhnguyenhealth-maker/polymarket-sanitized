"""Tests for the Wave 2 Shadow Alpha v0.2c DOWN-filter paper variant.

Coverage maps to the 10 required test scenarios in
``Upload/claude_task_v02c_down_filtered_shadow_variant_2026-04-28.md`` §5:

  1. v0.2c emits only DOWN predictions.
  2. v0.2c refuses/filters rows with aligned momentum < 2.0 bps.
  3. v0.2c refuses/filters rows with entry_price < 0.56.
  4. v0.2c refuses/filters rows with clob_poll_lag_ms_at_t_plus_30s >= 4000.
  5. v0.2c refuses non-BTC-5m or non-forward rows.
  6. v0.2c writes only to axis2c paths.
  7. Static grep / unit test proves v0.2c code does not write
     v0.2 / v0.2b / unprefixed JSONLs.
  8. No-mutation guard applies to v0.2c predictions/resolutions.
  9. Watchdog can monitor axis2c_runner / axis2c_resolver via explicit
     config, not status-file auto-discovery only.
 10. Dashboard / evidence-ledger includes v0.2c as observation-only and
     does not promote decision-grade alpha at low n.

All tests use pytest tmp_path fixtures and synthetic JSONL — no real
files are read.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import polybot.dashboard.btc5m_dashboard_v2 as dashboard

import wave2_shadow_alpha_axis2c_runner as runner
import wave2_shadow_alpha_no_mutation_guard as guard
import wave2_shadow_alpha_watchdog as wd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ws() -> datetime:
    return datetime(2026, 4, 28, 12, 0, tzinfo=timezone.utc)


def _down_row(
    market_id: str,
    *,
    mid_t: float = 60_000.0,
    aligned_bps: float = 20.0,
    poly_ask_down: float = 0.65,
    poly_ask_up: float = 0.32,
    universe_tag: str = "btc_usdt_5m_binary",
    source_origin: str = "forward",
    source_type: str = "direct_poll",
    clob_lag_ms: float = 800.0,
    window_start: datetime | None = None,
    extra: dict | None = None,
) -> dict:
    """Build a synthetic axis-2 source row that yields DOWN side with the
    requested aligned momentum (positive == BTC moved with the prediction).

    For DOWN, ``mid_t30 = mid_t * (1 - aligned_bps/10000)``.
    """
    mid_t30 = mid_t * (1.0 - float(aligned_bps) / 10_000.0)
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
        "universe_tag": universe_tag,
        "logged_at_utc": ws.isoformat(),
        "producer_config_hash": "test_producer_hash",
        "producer_version": "axis2c-test-0.0.1",
        "t_live_cutoff_source": "test",
        "binance_poll_lag_ms_at_t": 300,
        "binance_poll_lag_ms_at_t_plus_30s": 320,
        "clob_poll_lag_ms_at_t_plus_30s": float(clob_lag_ms),
        "clob_source_up": "rest_book",
        "clob_source_down": "rest_book",
    }
    if extra:
        row.update(extra)
    return row


def _up_row(
    market_id: str,
    *,
    mid_t: float = 60_000.0,
    raw_bps: float = 20.0,
    poly_ask_up: float = 0.65,
    poly_ask_down: float = 0.32,
    universe_tag: str = "btc_usdt_5m_binary",
    clob_lag_ms: float = 800.0,
    window_start: datetime | None = None,
) -> dict:
    """A synthetic source row that resolves to UP side (mid_t30 > mid_t)."""
    mid_t30 = mid_t * (1.0 + float(raw_bps) / 10_000.0)
    ws = window_start or _ws()
    return {
        "market_id": market_id,
        "market_window_start_utc": ws.isoformat(),
        "binance_mid_at_t": float(mid_t),
        "binance_mid_at_t_plus_30s": float(mid_t30),
        "poly_ask_up_at_t_plus_30s": float(poly_ask_up),
        "poly_ask_down_at_t_plus_30s": float(poly_ask_down),
        "source_origin": "forward",
        "source_type": "direct_poll",
        "source_slug": f"btc-updown-5m-{int(ws.timestamp())}",
        "source_asset": "btc",
        "universe_tag": universe_tag,
        "logged_at_utc": ws.isoformat(),
        "producer_config_hash": "test_producer_hash",
        "producer_version": "axis2c-test-0.0.1",
        "t_live_cutoff_source": "test",
        "binance_poll_lag_ms_at_t": 300,
        "binance_poll_lag_ms_at_t_plus_30s": 320,
        "clob_poll_lag_ms_at_t_plus_30s": float(clob_lag_ms),
        "clob_source_up": "rest_book",
        "clob_source_down": "rest_book",
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True))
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
# §5.1 — v0.2c emits only DOWN predictions
# ---------------------------------------------------------------------------
class TestEmitsOnlyDown:
    def test_filter_accepts_down_side(self) -> None:
        row = _down_row("d1", aligned_bps=20.0, poly_ask_down=0.65)
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is True
        assert d.side == "DOWN"
        assert d.entry_price == pytest.approx(0.65)
        assert d.aligned_momentum_bps == pytest.approx(20.0, abs=1e-6)

    def test_filter_rejects_up_side_as_not_down(self) -> None:
        row = _up_row("u1", raw_bps=20.0, poly_ask_up=0.70)
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "not_down_side"
        assert d.side == "UP"
        # aligned_momentum_bps for UP equals +raw, but for the
        # prediction-side (DOWN) it would be -raw (negative). The
        # decision returns aligned for the predicted_side path; here
        # side==UP so aligned_momentum_bps is +raw_bps.
        assert d.aligned_momentum_bps == pytest.approx(20.0, abs=1e-6)

    def test_run_live_emits_only_down_rows(self, tmp_path: Path) -> None:
        rows = [
            # 3 valid DOWN rows (-20 bps each, entry 0.65)
            _down_row("d_ok_1", aligned_bps=20.0, poly_ask_down=0.65),
            _down_row("d_ok_2", aligned_bps=20.0, poly_ask_down=0.65),
            _down_row("d_ok_3", aligned_bps=20.0, poly_ask_down=0.65),
            # 2 UP rows that should never emit
            _up_row("u_skip_1", raw_bps=20.0, poly_ask_up=0.70),
            _up_row("u_skip_2", raw_bps=10.0, poly_ask_up=0.62),
        ]
        cfg, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 0
        emitted = [
            json.loads(line)
            for line in preds.read_text().strip().splitlines()
        ]
        assert len(emitted) == 3
        for rec in emitted:
            assert rec["predicted_side"] == "DOWN"
            assert rec["entry_price_side"] == "DOWN"
            assert rec["variant"] == "axis2c"
        s = json.loads(status.read_text())
        assert s["rows_accepted"] == 3
        assert s["rows_rejected_not_down_side"] == 2


# ---------------------------------------------------------------------------
# §5.2 — v0.2c refuses/filters rows with aligned momentum < 2.0 bps
# ---------------------------------------------------------------------------
class TestRejectsLowMomentum:
    def test_filter_rejects_aligned_below_two_bps(self) -> None:
        row = _down_row("low_mom", aligned_bps=1.0, poly_ask_down=0.65)
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "low_momentum"
        assert d.side == "DOWN"
        assert d.aligned_momentum_bps == pytest.approx(1.0, abs=1e-6)

    def test_filter_accepts_aligned_at_exactly_two_bps(self) -> None:
        row = _down_row("exact_mom", aligned_bps=2.0, poly_ask_down=0.65)
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is True
        assert d.aligned_momentum_bps == pytest.approx(2.0, abs=1e-6)

    def test_run_live_counts_low_momentum_in_status(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _down_row("ok", aligned_bps=20.0, poly_ask_down=0.65),
            _down_row("rej_lowmom_1", aligned_bps=1.0, poly_ask_down=0.65),
            _down_row("rej_lowmom_2", aligned_bps=0.5, poly_ask_down=0.65),
        ]
        cfg, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 0
        s = json.loads(status.read_text())
        assert s["rows_accepted"] == 1
        assert s["rows_rejected_low_momentum"] == 2


# ---------------------------------------------------------------------------
# §5.3 — v0.2c refuses/filters rows with entry_price < 0.56
# ---------------------------------------------------------------------------
class TestRejectsLowEntry:
    def test_filter_rejects_entry_below_threshold(self) -> None:
        row = _down_row(
            "low_entry", aligned_bps=20.0, poly_ask_down=0.55,
        )
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "low_entry"
        assert d.entry_price == pytest.approx(0.55)

    def test_filter_accepts_entry_at_exactly_threshold(self) -> None:
        row = _down_row(
            "exact_entry", aligned_bps=20.0, poly_ask_down=0.56,
        )
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is True
        assert d.entry_price == pytest.approx(0.56)

    def test_run_live_counts_low_entry_in_status(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _down_row("ok", aligned_bps=20.0, poly_ask_down=0.65),
            _down_row("rej_55", aligned_bps=20.0, poly_ask_down=0.55),
            _down_row("rej_50", aligned_bps=20.0, poly_ask_down=0.50),
        ]
        cfg, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 0
        s = json.loads(status.read_text())
        assert s["rows_accepted"] == 1
        assert s["rows_rejected_low_entry"] == 2


# ---------------------------------------------------------------------------
# §5.4 — v0.2c refuses/filters rows with clob_poll_lag_ms >= 4000
# ---------------------------------------------------------------------------
class TestRejectsHighClobLag:
    def test_filter_rejects_lag_at_4000(self) -> None:
        row = _down_row(
            "lag_4000", aligned_bps=20.0, poly_ask_down=0.65,
            clob_lag_ms=4000.0,
        )
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "high_clob_lag"
        assert d.clob_lag_ms == pytest.approx(4000.0)

    def test_filter_rejects_lag_above_4000(self) -> None:
        row = _down_row(
            "lag_5000", aligned_bps=20.0, poly_ask_down=0.65,
            clob_lag_ms=5000.0,
        )
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "high_clob_lag"

    def test_filter_accepts_lag_just_below_4000(self) -> None:
        row = _down_row(
            "lag_3999", aligned_bps=20.0, poly_ask_down=0.65,
            clob_lag_ms=3999.0,
        )
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is True
        assert d.clob_lag_ms == pytest.approx(3999.0)

    def test_filter_rejects_missing_lag_field(self) -> None:
        row = _down_row("no_lag", aligned_bps=20.0, poly_ask_down=0.65)
        del row["clob_poll_lag_ms_at_t_plus_30s"]
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "high_clob_lag"

    def test_run_live_counts_high_clob_lag_in_status(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _down_row("ok", aligned_bps=20.0, poly_ask_down=0.65,
                      clob_lag_ms=800.0),
            _down_row("rej_lag1", aligned_bps=20.0, poly_ask_down=0.65,
                      clob_lag_ms=4500.0),
            _down_row("rej_lag2", aligned_bps=20.0, poly_ask_down=0.65,
                      clob_lag_ms=10_000.0),
        ]
        cfg, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 0
        s = json.loads(status.read_text())
        assert s["rows_accepted"] == 1
        assert s["rows_rejected_high_clob_lag"] == 2


# ---------------------------------------------------------------------------
# §5.5 — v0.2c refuses non-BTC-5m or non-forward rows
# ---------------------------------------------------------------------------
class TestRejectsWrongUniverseAndNonForward:
    def test_filter_rejects_missing_universe_tag(self) -> None:
        row = _down_row("no_universe", aligned_bps=20.0,
                        poly_ask_down=0.65)
        del row["universe_tag"]
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "wrong_universe"

    def test_filter_rejects_wrong_universe_tag(self) -> None:
        row = _down_row(
            "wrong_universe", aligned_bps=20.0, poly_ask_down=0.65,
            universe_tag="eth_usdt_5m_binary",
        )
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is False
        assert d.rejected_reason == "wrong_universe"
        assert d.universe_tag == "eth_usdt_5m_binary"

    def test_filter_accepts_correct_universe(self) -> None:
        row = _down_row(
            "btc", aligned_bps=20.0, poly_ask_down=0.65,
            universe_tag="btc_usdt_5m_binary",
        )
        d = runner.apply_axis2c_filter(row)
        assert d.accepted is True

    def test_run_live_hard_exits_on_non_forward_origin(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _down_row(
                "replay_row", aligned_bps=20.0, poly_ask_down=0.65,
                source_origin="replay",
            ),
        ]
        cfg, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 18
        s = json.loads(status.read_text())
        assert s["rows_rejected_source_origin"] >= 1
        # No prediction file should ever exist when the very first row
        # is hard-refused for source_origin.
        assert (not preds.exists()) or preds.read_text().strip() == ""

    def test_run_live_hard_exits_on_non_direct_poll_type(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _down_row(
                "ws_row", aligned_bps=20.0, poly_ask_down=0.65,
                source_type="websocket_aggregated",
            ),
        ]
        cfg, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 18
        s = json.loads(status.read_text())
        assert s["rows_rejected_source_type"] >= 1

    def test_run_live_counts_wrong_universe_in_status(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _down_row("ok", aligned_bps=20.0, poly_ask_down=0.65),
            _down_row("rej_eth", aligned_bps=20.0, poly_ask_down=0.65,
                      universe_tag="eth_usdt_5m_binary"),
            _down_row("rej_sol", aligned_bps=20.0, poly_ask_down=0.65,
                      universe_tag="sol_usdt_5m_binary"),
        ]
        cfg, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 0
        s = json.loads(status.read_text())
        assert s["rows_accepted"] == 1
        assert s["rows_rejected_wrong_universe"] == 2


# ---------------------------------------------------------------------------
# §5.6 — v0.2c writes only to axis2c paths
# ---------------------------------------------------------------------------
class TestPathGuards:
    @pytest.mark.parametrize(
        "leaf",
        [
            # v0.2 baseline
            "wave2_shadow_alpha_axis2_predictions.jsonl",
            "wave2_shadow_alpha_axis2_resolutions.jsonl",
            "wave2_shadow_alpha_axis2_status.json",
            "wave2_shadow_alpha_axis2_cursor.json",
            "wave2_shadow_alpha_axis2_resolver_status.json",
            "wave2_shadow_alpha_axis2_resolver_cursor.json",
            # v0.2b sibling
            "wave2_shadow_alpha_axis2b_predictions.jsonl",
            "wave2_shadow_alpha_axis2b_resolutions.jsonl",
            "wave2_shadow_alpha_axis2b_status.json",
            "wave2_shadow_alpha_axis2b_cursor.json",
            "wave2_shadow_alpha_axis2b_resolver_status.json",
            "wave2_shadow_alpha_axis2b_resolver_cursor.json",
            # v0.1 frozen
            "wave2_shadow_alpha_predictions.jsonl",
            "wave2_shadow_alpha_resolutions.jsonl",
            "wave2_shadow_alpha_status.json",
            "wave2_shadow_alpha_cursor.json",
            "wave2_shadow_alpha_source.jsonl",
            # Live-trade paths must never be touched
            "paper_trades.jsonl",
            "live_trades.jsonl",
        ],
    )
    def test_baseline_and_sibling_paths_refused(
        self, leaf: str, tmp_path: Path
    ) -> None:
        path = tmp_path / leaf
        with pytest.raises(RuntimeError, match="refuses to use a baseline"):
            runner._assert_not_baseline_output_path(str(path), "predictions")

    def test_axis2c_path_accepted(self, tmp_path: Path) -> None:
        path = tmp_path / "wave2_shadow_alpha_axis2c_predictions.jsonl"
        runner._assert_not_baseline_output_path(str(path), "predictions")

    def test_archive_path_refused(self, tmp_path: Path) -> None:
        archive_dir = tmp_path / "data" / "replay_archives" / "snap"
        archive_dir.mkdir(parents=True)
        path = archive_dir / "wave2_shadow_alpha_axis2c_predictions.jsonl"
        path.touch()
        with pytest.raises(RuntimeError, match="refused_archive_path"):
            runner._assert_not_archive_path(str(path))

    def test_emit_prediction_refuses_baseline_path(
        self, tmp_path: Path
    ) -> None:
        baseline = tmp_path / "wave2_shadow_alpha_axis2_predictions.jsonl"
        decision = runner.FilterDecision(
            accepted=True, rejected_reason=None, side="DOWN",
            entry_price=0.65, aligned_momentum_bps=20.0,
            raw_momentum_bps=-20.0, clob_lag_ms=800.0,
            universe_tag="btc_usdt_5m_binary",
        )
        event = _down_row("baseline_block", aligned_bps=20.0,
                          poly_ask_down=0.65)
        record = runner.build_prediction_record(event, decision)
        with pytest.raises(RuntimeError, match="refuses to use a baseline"):
            runner.emit_prediction(
                record, str(baseline),
                t_live_cutoff_utc="2026-04-28T00:00:00+00:00",
                source_row=event,
            )

    def test_emit_prediction_refuses_axis2b_path(
        self, tmp_path: Path
    ) -> None:
        sibling = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
        decision = runner.FilterDecision(
            accepted=True, rejected_reason=None, side="DOWN",
            entry_price=0.65, aligned_momentum_bps=20.0,
            raw_momentum_bps=-20.0, clob_lag_ms=800.0,
            universe_tag="btc_usdt_5m_binary",
        )
        event = _down_row("sibling_block", aligned_bps=20.0,
                          poly_ask_down=0.65)
        record = runner.build_prediction_record(event, decision)
        with pytest.raises(RuntimeError, match="refuses to use a baseline"):
            runner.emit_prediction(
                record, str(sibling),
                t_live_cutoff_utc="2026-04-28T00:00:00+00:00",
                source_row=event,
            )

    def test_default_paths_are_axis2c_only(self) -> None:
        assert "axis2c" in runner.DEFAULT_PREDICTIONS_PATH
        assert "axis2c" in runner.DEFAULT_STATUS_PATH
        assert "axis2c" in runner.DEFAULT_CURSOR_PATH
        # Source is intentionally shared (read-only):
        assert runner.DEFAULT_SOURCE_PATH.endswith(
            "wave2_shadow_alpha_axis2_source.jsonl"
        )

    def test_runner_writes_only_to_axis2c_paths(self, tmp_path: Path) -> None:
        # Pre-populate baseline/sibling files alongside the test sandbox
        # and snapshot their hashes; v0.2c run must leave them untouched.
        baseline_preds = tmp_path / "wave2_shadow_alpha_axis2_predictions.jsonl"
        baseline_preds.write_text(
            json.dumps({"market_id": "BASELINE_v0_2"}) + "\n"
        )
        sibling_preds = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
        sibling_preds.write_text(
            json.dumps({"market_id": "BASELINE_v0_2b"}) + "\n"
        )
        baseline_status = tmp_path / "wave2_shadow_alpha_axis2_status.json"
        baseline_status.write_text("{}")
        sibling_status = tmp_path / "wave2_shadow_alpha_axis2b_status.json"
        sibling_status.write_text("{}")
        baseline_pred_sha = _file_sha256(baseline_preds)
        sibling_pred_sha = _file_sha256(sibling_preds)
        baseline_status_sha = _file_sha256(baseline_status)
        sibling_status_sha = _file_sha256(sibling_status)

        rows = [
            _down_row("isolated_1", aligned_bps=20.0, poly_ask_down=0.65),
            _down_row("isolated_2", aligned_bps=15.0, poly_ask_down=0.66),
        ]
        cfg, preds, status = _setup_live_run(tmp_path, rows)
        rc = runner.run_live(cfg)
        assert rc == 0

        # Hashes of v0.2 / v0.2b files must be unchanged.
        assert _file_sha256(baseline_preds) == baseline_pred_sha
        assert _file_sha256(sibling_preds) == sibling_pred_sha
        assert _file_sha256(baseline_status) == baseline_status_sha
        assert _file_sha256(sibling_status) == sibling_status_sha


# ---------------------------------------------------------------------------
# §5.7 — Static grep proof: v0.2c source code does not write
#                          v0.2 / v0.2b / unprefixed JSONLs.
# ---------------------------------------------------------------------------
class TestStaticGrepNoForbiddenWrites:
    def test_runner_source_has_no_forbidden_default_paths(self) -> None:
        """The runner module's CLI defaults and FORBIDDEN_OUTPUT_LEAVES
        must not name any v0.2 / v0.2b / unprefixed output JSONL as a
        write target."""
        # Defaults must contain "axis2c" and never "axis2_predictions" or
        # "axis2b_predictions" or unprefixed leaves.
        for default in (
            runner.DEFAULT_PREDICTIONS_PATH,
            runner.DEFAULT_STATUS_PATH,
            runner.DEFAULT_CURSOR_PATH,
        ):
            assert "axis2c" in default, default
            for forbidden in (
                "wave2_shadow_alpha_axis2_predictions",
                "wave2_shadow_alpha_axis2_resolutions",
                "wave2_shadow_alpha_axis2_status.json",
                "wave2_shadow_alpha_axis2_cursor.json",
                "wave2_shadow_alpha_axis2b_predictions",
                "wave2_shadow_alpha_axis2b_resolutions",
                "wave2_shadow_alpha_axis2b_status.json",
                "wave2_shadow_alpha_axis2b_cursor.json",
                "wave2_shadow_alpha_predictions.jsonl",
                "wave2_shadow_alpha_resolutions.jsonl",
                "wave2_shadow_alpha_status.json",
                "wave2_shadow_alpha_cursor.json",
            ):
                assert forbidden not in default, (
                    f"v0.2c default path {default} names forbidden leaf "
                    f"{forbidden}"
                )

    def test_forbidden_output_leaves_set_covers_baseline_and_sibling(
        self,
    ) -> None:
        leaves = set(runner.FORBIDDEN_OUTPUT_LEAVES)
        for leaf in (
            "wave2_shadow_alpha_axis2_predictions.jsonl",
            "wave2_shadow_alpha_axis2_resolutions.jsonl",
            "wave2_shadow_alpha_axis2b_predictions.jsonl",
            "wave2_shadow_alpha_axis2b_resolutions.jsonl",
            "wave2_shadow_alpha_predictions.jsonl",
            "wave2_shadow_alpha_resolutions.jsonl",
            "wave2_shadow_alpha_source.jsonl",
            "paper_trades.jsonl",
            "live_trades.jsonl",
        ):
            assert leaf in leaves, (
                f"FORBIDDEN_OUTPUT_LEAVES is missing {leaf!r}"
            )

    def test_runner_source_has_no_open_write_to_forbidden_leaves(
        self,
    ) -> None:
        """Grep the v0.2c runner source for any literal axis2 /
        axis2b / unprefixed predictions / resolutions / status / cursor
        target paired with an ``open(... "w")`` or ``open(... "a")``.
        The runner uses string FRAGMENTS to construct forbidden leaves
        (so a literal substring match would be a false positive); but
        no full forbidden filename should appear in any context other
        than FORBIDDEN_OUTPUT_LEAVES.
        """
        path = (
            Path(__file__).resolve().parent.parent
            / "scripts" / "wave2_shadow_alpha_axis2c_runner.py"
        )
        text = path.read_text()
        # The fragments inside FORBIDDEN_OUTPUT_LEAVES will look like
        #   "wave2" + "_shadow_alpha_axis2_predictions" + ".jsonl"
        # to defeat literal-leaf grep. So we strip those quoted-fragment
        # constructions from the text before checking.
        # First remove the FORBIDDEN_OUTPUT_LEAVES block itself.
        text_no_forbidden_block = re.sub(
            r"FORBIDDEN_OUTPUT_LEAVES.*?\n\)\n",
            "",
            text,
            flags=re.DOTALL,
        )
        # Now strip the leaf-fragment definitions (lines of the form
        # ``_AX2_*_LEAF = "wave2" + ... + ".jsonl"``).
        text_no_fragments = re.sub(
            r"_(?:AX2|AX2B|V01)_[A-Z_]+_LEAF\s*=\s*[^\n]+\n",
            "",
            text_no_forbidden_block,
        )
        for forbidden_leaf in (
            "wave2_shadow_alpha_axis2_predictions.jsonl",
            "wave2_shadow_alpha_axis2_resolutions.jsonl",
            "wave2_shadow_alpha_axis2b_predictions.jsonl",
            "wave2_shadow_alpha_axis2b_resolutions.jsonl",
            "wave2_shadow_alpha_predictions.jsonl",
            "wave2_shadow_alpha_resolutions.jsonl",
        ):
            assert forbidden_leaf not in text_no_fragments, (
                f"v0.2c runner source contains a literal forbidden leaf "
                f"{forbidden_leaf!r} outside the FORBIDDEN_OUTPUT_LEAVES "
                f"block — that means a write path may target it"
            )


# ---------------------------------------------------------------------------
# §5.8 — No-mutation guard applies to v0.2c predictions/resolutions
# ---------------------------------------------------------------------------
class TestNoMutationGuardWiring:
    def test_runner_imports_no_mutation_guard(self) -> None:
        g = runner._import_no_mutation_guard()
        assert g is not None
        # Sanity: shared exit codes / errors are reachable through the
        # imported module.
        assert hasattr(g, "EXIT_RAW_MUTATION")
        assert hasattr(g, "EXIT_DUPLICATE_WRITER")
        assert hasattr(g, "RawMutationError")
        assert hasattr(g, "snapshot_jsonl")
        assert hasattr(g, "verify_append_only")

    def test_run_live_returns_exit_raw_mutation_on_truncation(
        self, tmp_path: Path
    ) -> None:
        """End-to-end: same pattern as v0.2b's no-mutation test —
        seed predictions JSONL with a row, snapshot it, truncate
        underneath the runner, then call run_live with the snapshot
        — runner should exit ``EXIT_RAW_MUTATION``."""
        pred = tmp_path / "wave2_shadow_alpha_axis2c_predictions.jsonl"
        pred.write_text(
            json.dumps({"market_id": "OLD", "variant": "axis2c"}) + "\n"
        )
        snap = guard.snapshot_jsonl(pred)
        # Truncate after snapshot — this simulates an external mutation.
        pred.write_text("")

        src = tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"
        src.write_text("")
        status = tmp_path / "wave2_shadow_alpha_axis2c_status.json"
        cursor = tmp_path / "wave2_shadow_alpha_axis2c_cursor.json"
        cfg = runner.LiveRunConfig(
            source_path=str(src),
            predictions_path=str(pred),
            status_path=str(status),
            cursor_path=str(cursor),
            t_live_cutoff_utc="2026-04-28T00:00:00+00:00",
            poll_interval_s=0.05,
            heartbeat_interval_s=0.05,
            max_runtime_s=0.5,
            predictions_snapshot=snap,
        )
        rc = runner.run_live(cfg)
        assert rc == guard.EXIT_RAW_MUTATION
        s = json.loads(status.read_text())
        assert s["state"] == "refused_raw_mutation"

    def test_main_refuses_when_no_mutation_guard_missing(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """v0.2c runner.main must refuse with EXIT_NO_MUTATION_GUARD_MISSING
        when the no-mutation guard module cannot be imported."""
        monkeypatch.setattr(
            runner, "_import_no_mutation_guard", lambda: None
        )
        src = tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"
        src.write_text("")
        argv = [
            "--paper-shadow-confirmed",
            "--source", str(src),
            "--predictions-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_predictions.jsonl"
            ),
            "--status-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_status.json"
            ),
            "--cursor-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_cursor.json"
            ),
        ]
        rc = runner.main(argv)
        assert rc == guard.EXIT_NO_MUTATION_GUARD_MISSING
        s = json.loads(
            (tmp_path / "wave2_shadow_alpha_axis2c_status.json").read_text()
        )
        assert s["state"] == "refused_no_mutation_guard_missing"

    def test_main_refuses_duplicate_writer(self, tmp_path: Path) -> None:
        """If a flock is already held on the predictions path, v0.2c
        main() must exit EXIT_DUPLICATE_WRITER."""
        pred = tmp_path / "wave2_shadow_alpha_axis2c_predictions.jsonl"
        # Acquire the lock as if another v0.2c runner already has it.
        held = guard.acquire_writer_lock(pred)
        try:
            src = tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"
            src.write_text("")
            argv = [
                "--paper-shadow-confirmed",
                "--source", str(src),
                "--predictions-path", str(pred),
                "--status-path", str(
                    tmp_path / "wave2_shadow_alpha_axis2c_status.json"
                ),
                "--cursor-path", str(
                    tmp_path / "wave2_shadow_alpha_axis2c_cursor.json"
                ),
            ]
            rc = runner.main(argv)
            assert rc == guard.EXIT_DUPLICATE_WRITER
        finally:
            held.close()


# ---------------------------------------------------------------------------
# §5.9 — Watchdog can monitor axis2c via explicit config
# ---------------------------------------------------------------------------
class TestWatchdogExplicitConfig:
    def test_default_monitor_list_includes_axis2c_when_flag_true(
        self,
    ) -> None:
        rt = wd.RuntimeMetadata()
        monitors = wd.default_monitor_list(
            include_axis2b=False, include_axis2c=True, runtime=rt,
        )
        names = [m["name"] for m in monitors]
        assert "axis2c_runner" in names
        assert "axis2c_resolver" in names

    def test_default_monitor_list_excludes_axis2c_by_default(self) -> None:
        rt = wd.RuntimeMetadata()
        monitors = wd.default_monitor_list(include_axis2b=False, runtime=rt)
        names = [m["name"] for m in monitors]
        assert "axis2c_runner" not in names
        assert "axis2c_resolver" not in names

    def test_runbook_command_for_axis2c_runner_uses_axis2c_paths(
        self,
    ) -> None:
        rt = wd.RuntimeMetadata(
            v02c_lock_cutoff_utc="2026-04-28T13:00:00Z",
            resolver_commit_sha="abcdef0",
        )
        cmd = wd._runbook_command("axis2c_runner", rt)
        assert "wave2_shadow_alpha_axis2c_runner.py" in cmd
        assert "data/wave2_shadow_alpha_axis2c_predictions.jsonl" in cmd
        assert "data/wave2_shadow_alpha_axis2c_status.json" in cmd
        assert "data/wave2_shadow_alpha_axis2c_cursor.json" in cmd
        assert "data/wave2_shadow_alpha_axis2_source.jsonl" in cmd
        # The lock cutoff must be threaded into --t-live-cutoff-utc.
        assert "2026-04-28T13:00:00Z" in cmd
        assert "--paper-shadow-confirmed" in cmd
        # Must NOT mention v0.2 baseline / v0.2b output paths.
        assert "axis2_predictions" not in cmd or "axis2c_predictions" in cmd
        assert "axis2b_predictions.jsonl" not in cmd

    def test_runbook_command_for_axis2c_resolver_uses_axis2c_paths(
        self,
    ) -> None:
        rt = wd.RuntimeMetadata(resolver_commit_sha="abcdef0")
        cmd = wd._runbook_command("axis2c_resolver", rt)
        assert "wave2_shadow_alpha_resolver.py" in cmd
        assert (
            "--predictions data/wave2_shadow_alpha_axis2c_predictions.jsonl"
            in cmd
        )
        assert (
            "--resolutions data/wave2_shadow_alpha_axis2c_resolutions.jsonl"
            in cmd
        )
        assert "axis2c_abcdef0" in cmd  # resolver-commit-sha disambiguator
        assert "axis2b_predictions.jsonl" not in cmd

    def test_runbook_command_omits_cutoff_when_unset(self) -> None:
        rt = wd.RuntimeMetadata()  # no v02c_lock_cutoff_utc
        cmd = wd._runbook_command("axis2c_runner", rt)
        assert "--t-live-cutoff-utc" not in cmd

    def test_load_config_includes_axis2c_when_explicitly_enabled(
        self, tmp_path: Path
    ) -> None:
        config_path = tmp_path / "watchdog_config.json"
        config_path.write_text(
            json.dumps({
                "schema_version": "v1",
                "t_live_cutoff_utc": "2026-04-28T00:00:00Z",
                "prereg_path": "coordination/test_prereg.md",
                "resolver_commit_sha": "abcdef0",
                "v02c_lock_cutoff_utc": "2026-04-28T13:00:00Z",
                "enabled_monitors": [
                    "axis2c_runner",
                    "axis2c_resolver",
                ],
            })
        )
        config = wd.load_config(
            config_path=str(config_path),
            status_out=str(tmp_path / "wd_status.json"),
            log_path=str(tmp_path / "wd_log.log"),
            interval_s=60,
            once=True,
            dry_run=True,
        )
        names = [m["name"] for m in config.monitors]
        assert "axis2c_runner" in names
        assert "axis2c_resolver" in names
        assert config.runtime.v02c_lock_cutoff_utc == "2026-04-28T13:00:00Z"
        # And the runbook command for axis2c_runner is present and
        # uses axis2c paths.
        runner_entry = next(
            m for m in config.monitors if m["name"] == "axis2c_runner"
        )
        assert (
            "wave2_shadow_alpha_axis2c_runner.py"
            in runner_entry["restart_command"]
        )

    def test_load_config_disabled_monitor_pauses_axis2c(
        self, tmp_path: Path
    ) -> None:
        """When operator pauses axis2c via disabled_monitors, the
        watchdog's monitor list must not include axis2c_*."""
        config_path = tmp_path / "watchdog_config.json"
        config_path.write_text(
            json.dumps({
                "schema_version": "v1",
                "t_live_cutoff_utc": "2026-04-28T00:00:00Z",
                "prereg_path": "coordination/test_prereg.md",
                "resolver_commit_sha": "abcdef0",
                "enabled_monitors": [
                    "axis2c_runner",
                    "axis2c_resolver",
                ],
                "disabled_monitors": [
                    "axis2c_runner",
                    "axis2c_resolver",
                ],
            })
        )
        config = wd.load_config(
            config_path=str(config_path),
            status_out=str(tmp_path / "wd_status.json"),
            log_path=str(tmp_path / "wd_log.log"),
            interval_s=60,
            once=True,
            dry_run=True,
        )
        names = [m["name"] for m in config.monitors]
        assert "axis2c_runner" not in names
        assert "axis2c_resolver" not in names
        # disabled_monitors is still surfaced verbatim
        assert "axis2c_runner" in config.disabled_monitors
        assert "axis2c_resolver" in config.disabled_monitors


# ---------------------------------------------------------------------------
# §5.10 — Dashboard / evidence-ledger surface v0.2c as observation-only
# ---------------------------------------------------------------------------
def _patch_axis2c_paths(monkeypatch, tmp_path: Path) -> dict[str, Path]:
    """Repoint every axis-2 + axis-2c path at a tmp dir so tests are hermetic."""
    src = tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"
    preds = tmp_path / "wave2_shadow_alpha_axis2c_predictions.jsonl"
    res = tmp_path / "wave2_shadow_alpha_axis2c_resolutions.jsonl"
    runner_status = tmp_path / "wave2_shadow_alpha_axis2c_status.json"
    resolver_status = tmp_path / "wave2_shadow_alpha_axis2c_resolver_status.json"
    monkeypatch.setattr(dashboard, "AXIS2C_PREDICTIONS_JSONL", preds)
    monkeypatch.setattr(dashboard, "AXIS2C_RESOLUTIONS_JSONL", res)
    monkeypatch.setattr(dashboard, "AXIS2C_RUNNER_STATUS_JSON", runner_status)
    monkeypatch.setattr(
        dashboard, "AXIS2C_RESOLVER_STATUS_JSON", resolver_status
    )
    monkeypatch.setattr(dashboard, "AXIS2_SOURCE_JSONL", src)
    monkeypatch.setattr(dashboard, "_route_cache", {})
    monkeypatch.setattr(dashboard, "_ps_snapshot", lambda: [])
    return {
        "preds": preds, "res": res,
        "runner_status": runner_status,
        "resolver_status": resolver_status,
        "src": src,
    }


class TestDashboardAxis2cEndpoint:
    def test_endpoint_returns_no_data_when_empty(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        paths = _patch_axis2c_paths(monkeypatch, tmp_path)
        paths["preds"].write_text("")
        client = TestClient(dashboard.app)
        r = client.get("/api/shadow_alpha_axis2c")
        assert r.status_code == 200
        body = r.json()
        assert body["axis"] == "axis-2c"
        assert body["variant"] == "axis2c"
        assert body["alpha"]["status"] == "NO_DATA"
        assert body["banner"]["observation_only"] is True

    def test_endpoint_returns_no_data_when_file_missing(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        _patch_axis2c_paths(monkeypatch, tmp_path)
        client = TestClient(dashboard.app)
        r = client.get("/api/shadow_alpha_axis2c")
        assert r.status_code == 200
        body = r.json()
        assert body["alpha"]["status"] == "NO_DATA"
        assert body["banner"]["observation_only"] is True

    def test_endpoint_paths_are_axis2c_only(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        paths = _patch_axis2c_paths(monkeypatch, tmp_path)
        paths["preds"].write_text("")
        client = TestClient(dashboard.app)
        r = client.get("/api/shadow_alpha_axis2c")
        body = r.json()
        assert "axis2c" in body["paths"]["predictions"]
        assert "axis2c" in body["paths"]["resolutions"]
        # Source is shared with axis2 baseline (read-only).
        assert "axis2_source" in body["paths"]["source"]

    def test_endpoint_low_n_remains_observation_only(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """Even with a few resolved rows, v0.2c must remain
        OBSERVATION_ONLY at low n_eff. The banner.observation_only flag
        is the load-bearing assertion: dashboard must NOT promote a
        small cohort to decision-grade alpha."""
        paths = _patch_axis2c_paths(monkeypatch, tmp_path)
        ws = datetime(2026, 4, 28, 12, 0, tzinfo=timezone.utc)
        pt = ws + timedelta(seconds=30)
        # 3 winning DOWN trades — well below N_PRELIMINARY_FLOOR.
        preds: list[dict] = []
        srcs: list[dict] = []
        ress: list[dict] = []
        for i in range(3):
            mid = f"v02c_low_n_{i}"
            event = _down_row(mid, aligned_bps=20.0, poly_ask_down=0.65,
                              window_start=ws)
            decision = runner.FilterDecision(
                accepted=True, rejected_reason=None, side="DOWN",
                entry_price=0.65, aligned_momentum_bps=20.0,
                raw_momentum_bps=-20.0, clob_lag_ms=800.0,
                universe_tag="btc_usdt_5m_binary",
            )
            rec = runner.build_prediction_record(event, decision)
            rec["logged_at_utc"] = pt.isoformat()
            rec["t_live_cutoff_utc"] = "2026-04-28T00:00:00+00:00"
            rec["prediction_time_utc"] = pt.isoformat()
            rec["config_hash"] = runner.v02c_config_hash()
            rec["variant"] = "axis2c"
            rec["source_origin"] = "forward"
            rec["source_type"] = "direct_poll"
            rec["source_slug"] = event["source_slug"]
            rec["source_asset"] = "btc"
            preds.append(rec)
            srcs.append(dict(event))
            ress.append({
                "market_id": mid,
                "resolved_outcome": 1,  # all wins (DOWN entry, outcome=1)
                "resolution_source": "uma_oracle",
                "resolution_ts_ms": int(
                    (ws + timedelta(minutes=10)).timestamp() * 1000
                ),
                "resolution_ts_utc": (
                    ws + timedelta(minutes=10)
                ).isoformat(),
                "resolver_version": "0.2.0",
                "written_at_utc": (
                    ws + timedelta(minutes=10)
                ).isoformat(),
                "window_close_expected_utc": (
                    ws + timedelta(minutes=5)
                ).isoformat(),
            })
        _write_jsonl(paths["preds"], preds)
        _write_jsonl(paths["src"], srcs)
        _write_jsonl(paths["res"], ress)

        client = TestClient(dashboard.app)
        r = client.get("/api/shadow_alpha_axis2c")
        body = r.json()
        # Status SHOULD be OBSERVATION_ONLY or PRELIMINARY_DIAGNOSTIC at
        # this n; certainly NOT DECISION_GRADE / SIGNAL_GRADE.
        status_label = body["alpha"]["status"]
        assert status_label not in {"DECISION_GRADE", "SIGNAL_GRADE"}, (
            f"v0.2c got promoted to {status_label} at n=3 — observation_only "
            f"contract violated"
        )
        # The diagnostic banner must always carry observation_only=true.
        assert body["banner"]["observation_only"] is True
        assert body["banner"]["diagnostic_only"] is True


class TestPipelineHealthSurface:
    def test_pipeline_health_includes_v02c_present_field(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        # Empty axis2c state — v02c_present should be False.
        _patch_axis2c_paths(monkeypatch, tmp_path)
        # Also patch the v0.2 / v0.2b paths so the dashboard's pipeline
        # health doesn't depend on real on-disk files.
        monkeypatch.setattr(
            dashboard, "AXIS2_BINANCE_STATUS_JSON",
            tmp_path / "binance_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_CLOB_STATUS_JSON",
            tmp_path / "clob_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_MERGER_STATUS_JSON",
            tmp_path / "merger_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_RUNNER_STATUS_JSON",
            tmp_path / "axis2_runner_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_RESOLVER_STATUS_JSON",
            tmp_path / "axis2_resolver_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_PREDICTIONS_JSONL",
            tmp_path / "axis2_predictions.jsonl",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2B_PREDICTIONS_JSONL",
            tmp_path / "axis2b_predictions.jsonl",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2B_RUNNER_STATUS_JSON",
            tmp_path / "axis2b_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2B_RESOLVER_STATUS_JSON",
            tmp_path / "axis2b_resolver_status.json",
        )
        monkeypatch.setattr(
            dashboard, "WATCHDOG_STATUS_JSON",
            tmp_path / "wd_status.json",
        )
        client = TestClient(dashboard.app)
        r = client.get("/api/wave2_pipeline_health")
        assert r.status_code == 200
        body = r.json()
        assert "v02c_present" in body
        assert body["v02c_present"] is False
        # When absent, no `runner_v02c` component is surfaced.
        names = [c["name"] for c in body["components"]]
        assert "runner_v02c" not in names
        assert "resolver_v02c" not in names

    def test_pipeline_health_renders_v02c_when_status_present(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        paths = _patch_axis2c_paths(monkeypatch, tmp_path)
        paths["runner_status"].write_text(json.dumps({
            "state": "live_running",
            "heartbeat_utc": datetime.now(timezone.utc).isoformat(),
            "variant": "axis2c",
        }))
        # Patch sibling status paths so they're hermetically empty.
        monkeypatch.setattr(
            dashboard, "AXIS2_BINANCE_STATUS_JSON",
            tmp_path / "binance_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_CLOB_STATUS_JSON",
            tmp_path / "clob_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_MERGER_STATUS_JSON",
            tmp_path / "merger_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_RUNNER_STATUS_JSON",
            tmp_path / "axis2_runner_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_RESOLVER_STATUS_JSON",
            tmp_path / "axis2_resolver_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2_PREDICTIONS_JSONL",
            tmp_path / "axis2_predictions.jsonl",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2B_PREDICTIONS_JSONL",
            tmp_path / "axis2b_predictions.jsonl",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2B_RUNNER_STATUS_JSON",
            tmp_path / "axis2b_status.json",
        )
        monkeypatch.setattr(
            dashboard, "AXIS2B_RESOLVER_STATUS_JSON",
            tmp_path / "axis2b_resolver_status.json",
        )
        monkeypatch.setattr(
            dashboard, "WATCHDOG_STATUS_JSON",
            tmp_path / "wd_status.json",
        )
        client = TestClient(dashboard.app)
        r = client.get("/api/wave2_pipeline_health")
        body = r.json()
        assert body["v02c_present"] is True
        names = [c["name"] for c in body["components"]]
        assert "runner_v02c" in names

    def test_dashboard_to_watchdog_key_includes_axis2c(self) -> None:
        # Bridge map MUST recognise the v0.2c dashboard names.
        assert (
            dashboard._DASHBOARD_NAME_TO_WATCHDOG_KEY["runner_v02c"]
            == "axis2c_runner"
        )
        assert (
            dashboard._DASHBOARD_NAME_TO_WATCHDOG_KEY["resolver_v02c"]
            == "axis2c_resolver"
        )


# ---------------------------------------------------------------------------
# Build / emit shape parity
# ---------------------------------------------------------------------------
class TestPredictionEmitShape:
    def test_record_shape_matches_baseline(self) -> None:
        event = _down_row("rec_shape", aligned_bps=20.0,
                          poly_ask_down=0.65)
        decision = runner.apply_axis2c_filter(event)
        record = runner.build_prediction_record(event, decision)
        for key in (
            "market_id", "market_window_start_utc", "prediction_time_utc",
            "predicted_side", "entry_price", "notional_usd", "fee_rate",
            "slippage_bps", "signal_name", "binance_mid_at_t",
            "binance_mid_at_t_plus_30s", "poly_ask_up_at_t_plus_30s",
            "poly_ask_down_at_t_plus_30s",
            "v02c_aligned_momentum_bps",
            "v02c_filter_aligned_momentum_bps_threshold",
            "v02c_filter_entry_price_threshold",
            "v02c_filter_clob_poll_lag_max_ms",
            "v02c_filter_predicted_side",
            "v02c_filter_universe_tag",
            "v02c_config_hash",
        ):
            assert key in record, f"missing field: {key}"
        assert record["signal_name"] == runner.SIGNAL_NAME
        assert record["entry_price"] == pytest.approx(0.65)
        assert record["notional_usd"] == 10.0
        assert record["fee_rate"] == 0.02
        assert record["predicted_side"] == "DOWN"
        assert record["v02c_filter_predicted_side"] == "DOWN"
        assert record["v02c_filter_universe_tag"] == "btc_usdt_5m_binary"

    def test_emit_writes_one_line_with_provenance(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "wave2_shadow_alpha_axis2c_predictions.jsonl"
        event = _down_row("emit_provenance", aligned_bps=20.0,
                          poly_ask_down=0.65)
        decision = runner.apply_axis2c_filter(event)
        record = runner.build_prediction_record(event, decision)
        runner.emit_prediction(
            record, str(out),
            t_live_cutoff_utc="2026-04-28T00:00:00+00:00",
            source_row=event,
        )
        lines = out.read_text().strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["market_id"] == "emit_provenance"
        assert rec["source_origin"] == "forward"
        assert rec["source_type"] == "direct_poll"
        assert rec["t_live_cutoff_utc"] == "2026-04-28T00:00:00+00:00"
        assert rec["variant"] == "axis2c"
        assert rec["v02c_aligned_momentum_bps"] == pytest.approx(20.0)
        assert rec["config_hash"] == runner.v02c_config_hash()
        assert rec["v02c_config_hash"] == runner.v02c_config_hash()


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
                tmp_path / "wave2_shadow_alpha_axis2c_predictions.jsonl"
            ),
            "--status-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_status.json"
            ),
            "--cursor-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_cursor.json"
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
                tmp_path / "wave2_shadow_alpha_axis2c_status.json"
            ),
            "--cursor-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_cursor.json"
            ),
        ]
        rc = runner.main(argv)
        assert rc == 8

    def test_main_blocks_when_predictions_path_is_axis2b(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"
        src.write_text("")
        sibling = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
        argv = [
            "--paper-shadow-confirmed",
            "--source", str(src),
            "--predictions-path", str(sibling),
            "--status-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_status.json"
            ),
            "--cursor-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_cursor.json"
            ),
        ]
        rc = runner.main(argv)
        assert rc == 8

    def test_main_blocks_when_source_missing(self, tmp_path: Path) -> None:
        argv = [
            "--paper-shadow-confirmed",
            "--source", str(tmp_path / "nope.jsonl"),
            "--predictions-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_predictions.jsonl"
            ),
            "--status-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_status.json"
            ),
            "--cursor-path", str(
                tmp_path / "wave2_shadow_alpha_axis2c_cursor.json"
            ),
        ]
        rc = runner.main(argv)
        assert rc == 6


# ---------------------------------------------------------------------------
# Pure-math unit tests (signal helpers)
# ---------------------------------------------------------------------------
class TestSignalMath:
    def test_raw_momentum_bps_signed(self) -> None:
        assert runner.raw_momentum_bps(60_000.0, 60_120.0) == pytest.approx(
            20.0
        )
        assert runner.raw_momentum_bps(60_000.0, 59_880.0) == pytest.approx(
            -20.0
        )
        assert runner.raw_momentum_bps(60_000.0, 60_000.0) == pytest.approx(
            0.0
        )
        assert runner.raw_momentum_bps(0.0, 60_000.0) == pytest.approx(0.0)

    def test_aligned_momentum_for_down_negates_raw(self) -> None:
        assert runner.aligned_momentum_bps(-20.0, "DOWN") == pytest.approx(
            20.0
        )
        assert runner.aligned_momentum_bps(20.0, "DOWN") == pytest.approx(
            -20.0
        )

    def test_aligned_momentum_for_up_keeps_raw(self) -> None:
        assert runner.aligned_momentum_bps(20.0, "UP") == pytest.approx(
            20.0
        )
        assert runner.aligned_momentum_bps(-20.0, "UP") == pytest.approx(
            -20.0
        )

    def test_predicted_side_strict_greater_for_up(self) -> None:
        assert (
            runner.predicted_side_from_mids(60_000.0, 60_001.0)
            == "UP"
        )
        assert (
            runner.predicted_side_from_mids(60_000.0, 59_999.0)
            == "DOWN"
        )
        # Tie → DOWN by v0.2 baseline convention.
        assert (
            runner.predicted_side_from_mids(60_000.0, 60_000.0)
            == "DOWN"
        )


# ---------------------------------------------------------------------------
# Run-live shared setup helper
# ---------------------------------------------------------------------------
def _setup_live_run(
    tmp_path: Path,
    rows: list[dict],
    cutoff: str = "2026-04-28T00:00:00+00:00",
    max_runtime_s: float = 1.0,
) -> tuple[runner.LiveRunConfig, Path, Path]:
    """Set up a hermetic v0.2c run. The predictions JSONL is placed
    under ``tmp_path/data/`` so that the no-mutation guard's sidecar
    path auto-detection (in ``snapshot_sidecar_path``) writes the
    sidecar under ``tmp_path/data/evidence_snapshots/`` instead of the
    repo's production ``data/evidence_snapshots/`` directory. Without
    this, post_append_checkpoint sidecars from accepted-row tests would
    leak into production state and refuse the next runner start.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    src = data_dir / "wave2_shadow_alpha_axis2_source.jsonl"
    preds = data_dir / "wave2_shadow_alpha_axis2c_predictions.jsonl"
    status = data_dir / "wave2_shadow_alpha_axis2c_status.json"
    cursor = data_dir / "wave2_shadow_alpha_axis2c_cursor.json"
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
    return cfg, preds, status
