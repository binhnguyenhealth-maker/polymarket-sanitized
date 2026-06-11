"""Tests for /api/wave2_variant_compare.

Three cases per `Upload/claude_task_dashboard_health_panel_2026-04-26.md`:

  1. v0.2 only present — returns metrics for v0.2, v02b.present == false.
  2. Both present — returns metrics for both; numbers come from
     `shadow_alpha_eval_v0_2.run_evaluation` (frozen evaluator math).
  3. InvariantError on v0.2b — payload still surfaces v0.2 normally;
     the v02b block carries an `error` key with the InvariantError message.

Tests use `tmp_path` + monkeypatch on the new path constants only. No real
data/ files are read or modified.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import polybot.dashboard.btc5m_dashboard_v2 as dashboard
from polybot.research import shadow_alpha_eval_v0_2


# ---------------------------------------------------------------------------
# Helpers (mirror tests/test_dashboard_shadow_alpha_axis2_endpoint.py)
# ---------------------------------------------------------------------------

def _patch_compare_paths(monkeypatch, tmp_path: Path) -> dict[str, Path]:
    """Repoint axis-2 + axis-2b path constants at tmp."""
    paths = {
        "axis2_pred": tmp_path / "axis2_predictions.jsonl",
        "axis2_res": tmp_path / "axis2_resolutions.jsonl",
        "axis2_src": tmp_path / "axis2_source.jsonl",
        "axis2_runner_status": tmp_path / "axis2_runner_status.json",
        "axis2_merger_status": tmp_path / "axis2_merger_status.json",
        "axis2_resolver_status": tmp_path / "axis2_resolver_status.json",
        "axis2_binance_status": tmp_path / "binance_status.json",
        "axis2_clob_status": tmp_path / "clob_status.json",
        "axis2_binance_ticks": tmp_path / "binance_ticks.jsonl",
        "axis2_clob_ticks": tmp_path / "clob_ticks.jsonl",
        "axis2b_pred": tmp_path / "axis2b_predictions.jsonl",
        "axis2b_res": tmp_path / "axis2b_resolutions.jsonl",
        "axis2b_runner_status": tmp_path / "axis2b_runner_status.json",
        "axis2b_resolver_status": tmp_path / "axis2b_resolver_status.json",
        "watchdog_status": tmp_path / "watchdog_status.json",
    }
    monkeypatch.setattr(dashboard, "AXIS2_PREDICTIONS_JSONL", paths["axis2_pred"])
    monkeypatch.setattr(dashboard, "AXIS2_RESOLUTIONS_JSONL", paths["axis2_res"])
    monkeypatch.setattr(dashboard, "AXIS2_SOURCE_JSONL", paths["axis2_src"])
    monkeypatch.setattr(
        dashboard, "AXIS2_RUNNER_STATUS_JSON", paths["axis2_runner_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_MERGER_STATUS_JSON", paths["axis2_merger_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_RESOLVER_STATUS_JSON", paths["axis2_resolver_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_BINANCE_STATUS_JSON", paths["axis2_binance_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_CLOB_STATUS_JSON", paths["axis2_clob_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_BINANCE_TICKS_JSONL", paths["axis2_binance_ticks"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_CLOB_TICKS_JSONL", paths["axis2_clob_ticks"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2B_PREDICTIONS_JSONL", paths["axis2b_pred"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2B_RESOLUTIONS_JSONL", paths["axis2b_res"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2B_RUNNER_STATUS_JSON", paths["axis2b_runner_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2B_RESOLVER_STATUS_JSON", paths["axis2b_resolver_status"]
    )
    monkeypatch.setattr(
        dashboard, "WATCHDOG_STATUS_JSON", paths["watchdog_status"]
    )
    monkeypatch.setattr(dashboard, "_route_cache", {})
    monkeypatch.setattr(dashboard, "_ps_snapshot", lambda: [])
    return paths


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True))
            f.write("\n")


def _forward_pred(market_id: str, *, side: str = "UP",
                    entry_price: float = 0.30) -> dict:
    """Build a true_forward axis-2 prediction row."""
    ws = datetime(2026, 4, 23, 14, 0, tzinfo=timezone.utc)
    pt = ws + timedelta(seconds=30)
    return {
        "market_id": market_id,
        "market_window_start_utc": ws.isoformat(),
        "prediction_time_utc": pt.isoformat(),
        "t_live_cutoff_utc": ws.isoformat(),
        "predicted_side": side,
        "entry_price": entry_price,
        "notional_usd": 10.0,
        "fee_rate": 0.02,
        "config_hash": "ax2_ch_0001",
        "prereg_git_blob_sha": "v0_2_blob_aaaa",
        "prereg_commit_sha": "deadbeefcafe",
        "source_origin": "forward",
        "source_type": "direct_poll",
        "producer_config_hash": "producer_cfg_aaaa",
        "producer_version": "0.2.0",
        "binance_mid_at_t": 100.0,
        "binance_mid_at_t_plus_30s": 100.5,
        "binance_poll_lag_ms_at_t": 500,
        "binance_poll_lag_ms_at_t_plus_30s": 800,
        "binance_mid_source": "bookTicker",
        "poly_ask_up_at_t_plus_30s": 0.55,
        "poly_ask_down_at_t_plus_30s": 0.45,
        "clob_poll_lag_ms_at_t_plus_30s": 2000,
        "clob_bid_observed_up": 0.44,
        "clob_bid_observed_down": 0.54,
        "clob_source_up": "ws",
        "clob_source_down": "ws",
    }


def _source_row(market_id: str) -> dict:
    ws = datetime(2026, 4, 23, 14, 0, tzinfo=timezone.utc)
    return {
        "market_id": market_id,
        "market_window_start_utc": ws.isoformat(),
        "source_slug": "btc-updown-5m-12345",
        "source_asset": "btc",
        "source_type": "direct_poll",
        "source_origin": "forward",
        "logged_at_utc": ws.isoformat(),
    }


def _resolution(market_id: str, *, outcome: int = 1) -> dict:
    return {
        "market_id": market_id,
        "resolved_outcome": outcome,
        "resolution_source": "uma_oracle",
        "resolution_ts_ms": int(
            datetime(2026, 4, 23, 14, 10, tzinfo=timezone.utc).timestamp() * 1000
        ),
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_variant_compare_v02_only_present(monkeypatch, tmp_path: Path) -> None:
    """Only v0.2 has predictions → v02b.present == false, no metrics."""
    paths = _patch_compare_paths(monkeypatch, tmp_path)
    pred = _forward_pred("mid_v02_x")
    _write_jsonl(paths["axis2_pred"], [pred])
    _write_jsonl(paths["axis2_res"], [_resolution("mid_v02_x")])
    _write_jsonl(paths["axis2_src"], [_source_row("mid_v02_x")])
    # No v0.2b predictions file — confirm absence.
    assert not paths["axis2b_pred"].exists()
    body = TestClient(dashboard.app).get("/api/wave2_variant_compare").json()
    assert body["schema_version"] == "v1"
    v02 = body["v02"]
    v02b = body["v02b"]
    assert v02["variant"] == "axis2"
    assert v02["present"] is True
    assert v02["n_total"] == 1
    assert v02["n_resolved"] == 1
    assert v02["wins"] == 1
    assert v02["losses"] == 0
    # win_rate 1.0, with 1 trade resolved.
    assert v02["win_rate"] == 1.0
    # Status label must be one of the locked labels.
    assert v02["status_label"] in shadow_alpha_eval_v0_2.V02_STATUS_LABELS
    # v0.2b absent.
    assert v02b["variant"] == "axis2b"
    assert v02b["present"] is False
    # Metric keys MUST NOT be fabricated when absent.
    for forbidden in ("n_total", "n_resolved", "wins", "win_rate", "net_pnl"):
        assert forbidden not in v02b, (
            f"v02b absent but metric {forbidden!r} was returned"
        )


def test_variant_compare_both_present(monkeypatch, tmp_path: Path) -> None:
    """Both variants populated → both blocks return metric numbers."""
    paths = _patch_compare_paths(monkeypatch, tmp_path)
    # v0.2: 2 trades, 1 win 1 loss.
    _write_jsonl(paths["axis2_pred"], [
        _forward_pred("mid_v02_w"),
        _forward_pred("mid_v02_l"),
    ])
    _write_jsonl(paths["axis2_res"], [
        _resolution("mid_v02_w", outcome=1),
        _resolution("mid_v02_l", outcome=0),
    ])
    _write_jsonl(paths["axis2_src"], [
        _source_row("mid_v02_w"),
        _source_row("mid_v02_l"),
    ])
    # v0.2b: 1 trade, win.
    _write_jsonl(paths["axis2b_pred"], [_forward_pred("mid_v02b_w")])
    _write_jsonl(paths["axis2b_res"], [_resolution("mid_v02b_w", outcome=1)])
    # axis-2b reuses axis-2 source (same upstream stream); add the row.
    with paths["axis2_src"].open("a") as f:
        f.write(json.dumps(_source_row("mid_v02b_w"), sort_keys=True))
        f.write("\n")
    # Filter acceptance fixture: 1 accepted of 2 eligible (1 pre-cutoff
    # rejection so eligible = source_rows_seen - rows_rejected_pre_cutoff).
    paths["axis2b_runner_status"].write_text(json.dumps({
        "heartbeat_utc": datetime.now(timezone.utc).isoformat(),
        "state": "live_running",
        "rows_accepted": 1,
        "source_rows_seen": 3,
        "rows_rejected_pre_cutoff": 1,
        "filter": {
            "momentum_bps_threshold": 2.0,
            "entry_price_threshold": 0.6,
        },
    }))
    body = TestClient(dashboard.app).get("/api/wave2_variant_compare").json()
    v02 = body["v02"]
    v02b = body["v02b"]
    # v0.2 numbers.
    assert v02["present"] is True
    assert v02["n_resolved"] == 2
    assert v02["wins"] == 1
    assert v02["losses"] == 1
    assert v02["win_rate"] == 0.5
    # v0.2b numbers.
    assert v02b["present"] is True
    assert v02b["n_resolved"] == 1
    assert v02b["wins"] == 1
    assert v02b["losses"] == 0
    assert v02b["win_rate"] == 1.0
    # Filter acceptance rate: 1 / (3-1) = 0.5
    assert v02b["filter_acceptance_rate"] == 0.5
    # Both status labels valid.
    for blk in (v02, v02b):
        assert blk["status_label"] in shadow_alpha_eval_v0_2.V02_STATUS_LABELS


def test_variant_compare_invariant_error_on_v02b(
    monkeypatch, tmp_path: Path
) -> None:
    """v0.2 returns normally; v0.2b InvariantError surfaces as `error` key.

    Implementation note: the underlying axis-2b builder (frozen evaluator)
    catches InvariantError and returns status='ERROR' with error_message.
    The compare endpoint surfaces that as v02b.error and a status_label
    of 'ERROR' — without affecting the v0.2 baseline numbers.
    """
    paths = _patch_compare_paths(monkeypatch, tmp_path)
    # v0.2: 1 trade, win.
    _write_jsonl(paths["axis2_pred"], [_forward_pred("mid_v02_z")])
    _write_jsonl(paths["axis2_res"], [_resolution("mid_v02_z")])
    _write_jsonl(paths["axis2_src"], [_source_row("mid_v02_z")])
    # v0.2b has predictions so the NO_DATA short-circuit DOES NOT trigger.
    _write_jsonl(paths["axis2b_pred"], [_forward_pred("mid_v02b_q")])

    # Force the evaluator to raise InvariantError for any call. Both
    # axis-2 and axis-2b builders share the same evaluator, so we restore
    # it after the v0.2 call. Concretely: our builder calls
    # _build_shadow_alpha_axis2b_payload which calls
    # _run_unified_shadow_alpha_axis2b_eval, which we replace.
    real = dashboard._run_unified_shadow_alpha_axis2b_eval

    def _failing_v02b_eval() -> dict:
        # Mimic the InvariantError payload shape returned by the real
        # function.
        return {
            "status": "ERROR",
            "error_code": "InvariantError",
            "error_message": (
                "E9 row_provenance_whitelist: source_origin=replay"
            ),
            "last_invariant_error_utc": "2026-04-26T00:00:00+00:00",
            "notes": ["axis-2b evaluator refused the call"],
            "aggregate": shadow_alpha_eval_v0_2._zero_cohort_metrics(),
            "cohorts": {
                c: shadow_alpha_eval_v0_2._zero_cohort_metrics()
                for c in shadow_alpha_eval_v0_2.COHORTS
            },
            "contamination_summary": {
                "n_total_predictions": 0, "n_resolved": 0,
                "n_unresolved": 0, "n_true_forward": 0,
                "n_historical_reconstructed": 0,
                "n_ambiguous_post_close": 0, "n_ambiguous_unresolved": 0,
                "n_ambiguous_unknown_window": 0,
                "n_ambiguous_canceled": 0, "n_ambiguous_tie": 0,
                "share_true_forward": 0.0, "share_reconstructed": 0.0,
                "contamination_ok": True,
            },
            "invariants_ok": False,
            "invariants": {"failures": ["InvariantError"]},
            "constants": {
                "N_PRELIMINARY_FLOOR": (
                    shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
                ),
            },
        }

    monkeypatch.setattr(
        dashboard, "_run_unified_shadow_alpha_axis2b_eval", _failing_v02b_eval
    )
    body = TestClient(dashboard.app).get("/api/wave2_variant_compare").json()
    v02 = body["v02"]
    v02b = body["v02b"]
    # v0.2 baseline still computed.
    assert v02["present"] is True
    assert v02["n_resolved"] == 1
    assert v02["wins"] == 1
    # v0.2b surfaces an error message.
    assert v02b["present"] is True
    assert v02b["status_label"] == "ERROR"
    assert "error" in v02b
    assert "row_provenance_whitelist" in v02b["error"]
    assert v02b.get("error_code") == "InvariantError"
    # Restore is automatic via monkeypatch fixture.
    _ = real  # silence unused
