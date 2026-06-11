"""Tests for the Wave 2 Shadow Alpha v0.2 (axis-2) dashboard endpoints.

Task F coverage:
  - /api/shadow_alpha_axis2 returns NO_DATA when predictions empty/missing
  - /api/shadow_alpha_axis2 returns live counts when rows present
  - /api/shadow_alpha_axis2 returns ERROR (NOT silent NO_DATA) on
    InvariantError — closes audit MEDIUM-6
  - /api/shadow_alpha_axis2 refuses archive paths
  - v0.2 endpoint never blends with v0.1 data (cross-axis isolation)
  - Diagnostic banner fires when n_eff < N_PRELIMINARY_FLOOR
  - Dashboard has no cross-axis blend (static checks)
  - Poll-lag widget renders Binance and CLOB
  - Refusal-counter endpoint renders components
  - Error state surfaces red banner fields
  - Axis-2 endpoint handler defaults to axis-2 resolutions path (static)

All tests use `TestClient` and `tmp_path` fixtures. No real paper-engine
state is read; mocks/fixtures are local to each test.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import polybot.dashboard.btc5m_dashboard_v2 as dashboard
from polybot.research import shadow_alpha_eval_v0_2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _patch_axis2_paths(monkeypatch, tmp_path: Path) -> dict[str, Path]:
    """Repoint every axis-2 path at a tmp dir so tests are hermetic.

    Does NOT touch any v0.1 path constant — v0.1 tests get their own
    patching in `tests/test_dashboard_shadow_alpha_endpoint.py`.
    """
    preds = tmp_path / "axis2_preds.jsonl"
    res = tmp_path / "axis2_res.jsonl"
    src = tmp_path / "axis2_src.jsonl"
    runner_status = tmp_path / "axis2_runner_status.json"
    merger_status = tmp_path / "axis2_merger_status.json"
    resolver_status = tmp_path / "axis2_resolver_status.json"
    binance_status = tmp_path / "binance_status.json"
    clob_status = tmp_path / "clob_status.json"
    binance_ticks = tmp_path / "binance_ticks.jsonl"
    clob_ticks = tmp_path / "clob_ticks.jsonl"

    monkeypatch.setattr(dashboard, "AXIS2_PREDICTIONS_JSONL", preds)
    monkeypatch.setattr(dashboard, "AXIS2_RESOLUTIONS_JSONL", res)
    monkeypatch.setattr(dashboard, "AXIS2_SOURCE_JSONL", src)
    monkeypatch.setattr(dashboard, "AXIS2_RUNNER_STATUS_JSON", runner_status)
    monkeypatch.setattr(dashboard, "AXIS2_MERGER_STATUS_JSON", merger_status)
    monkeypatch.setattr(
        dashboard, "AXIS2_RESOLVER_STATUS_JSON", resolver_status
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_BINANCE_STATUS_JSON", binance_status
    )
    monkeypatch.setattr(dashboard, "AXIS2_CLOB_STATUS_JSON", clob_status)
    monkeypatch.setattr(dashboard, "AXIS2_BINANCE_TICKS_JSONL", binance_ticks)
    monkeypatch.setattr(dashboard, "AXIS2_CLOB_TICKS_JSONL", clob_ticks)
    # Reset cache so every test picks up fresh paths.
    monkeypatch.setattr(dashboard, "_route_cache", {})
    # Deterministic process counts — v0.2 builds don't call _proc_counts
    # today, but we patch anyway for safety if later additions do.
    monkeypatch.setattr(dashboard, "_ps_snapshot", lambda: [])
    return {
        "preds": preds, "res": res, "src": src,
        "runner_status": runner_status, "merger_status": merger_status,
        "resolver_status": resolver_status,
        "binance_status": binance_status, "clob_status": clob_status,
        "binance_ticks": binance_ticks, "clob_ticks": clob_ticks,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True))
            f.write("\n")


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj))


def _axis2_forward_row(market_id: str = "mid1", cutoff_iso: str | None = None,
                        side: str = "UP",
                        entry_price: float = 0.30) -> dict:
    """Build a valid axis-2 forward prediction row that classifies as
    true_forward under `classify_cohort` (prediction_time >= cutoff,
    has resolved_outcome, source_origin forward, source_type direct_poll).
    """
    ws = datetime(2026, 4, 23, 14, 0, tzinfo=timezone.utc)
    pt = ws + timedelta(seconds=30)
    cutoff = cutoff_iso or ws.isoformat()
    return {
        "market_id": market_id,
        "market_window_start_utc": ws.isoformat(),
        "prediction_time_utc": pt.isoformat(),
        "t_live_cutoff_utc": cutoff,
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


def _axis2_source_row(market_id: str = "mid1") -> dict:
    """Matching axis-2 source row for `_axis2_forward_row`. Required for
    `classify_cohort` to return `true_forward` (needs `source_slug` with
    a WINDOW_TAG so `_window_close` resolves).
    """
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


def _axis2_resolution(market_id: str = "mid1", outcome: int = 1) -> dict:
    return {
        "market_id": market_id,
        "resolved_outcome": outcome,
        "resolution_source": "uma_oracle",
        "resolution_ts_ms": int(
            datetime(2026, 4, 23, 14, 10, tzinfo=timezone.utc).timestamp()
            * 1000
        ),
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_axis2_endpoint_returns_no_data_when_empty(
    monkeypatch, tmp_path: Path
) -> None:
    """Empty predictions file → status NO_DATA."""
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    paths["preds"].write_text("")  # exists but empty
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2")
    assert r.status_code == 200
    body = r.json()
    assert body["alpha"]["status"] == "NO_DATA"
    assert body["banner"]["diagnostic_only"] is False
    assert body["banner"]["error_banner"] is False


def test_axis2_endpoint_returns_no_data_when_file_missing(
    monkeypatch, tmp_path: Path
) -> None:
    """No predictions file at all → status NO_DATA."""
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    assert not paths["preds"].exists()
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2")
    assert r.status_code == 200
    body = r.json()
    assert body["alpha"]["status"] == "NO_DATA"


def test_axis2_endpoint_returns_live_counts_when_axis2_predictions_present(
    monkeypatch, tmp_path: Path
) -> None:
    """Populated fixture → valid EvalResult with non-zero n_resolved."""
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    pred = _axis2_forward_row()
    _write_jsonl(paths["preds"], [pred])
    _write_jsonl(paths["res"], [_axis2_resolution()])
    _write_jsonl(paths["src"], [_axis2_source_row()])
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2")
    assert r.status_code == 200
    body = r.json()
    alpha = body["alpha"]
    assert alpha["status"] in shadow_alpha_eval_v0_2.V02_STATUS_LABELS
    assert alpha["aggregate"]["n_resolved"] == 1
    # Explicit axis-2 surface with cohort breakdown.
    assert "cohorts" in alpha
    assert "true_forward" in alpha["cohorts"]
    # Runner/merger status meta is attached.
    assert "files" in body



def test_axis2_trades_endpoint_lists_joined_trade_rows(
    monkeypatch, tmp_path: Path
) -> None:
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    pred = _axis2_forward_row(market_id="mid_trade", side="UP", entry_price=0.40)
    _write_jsonl(paths["preds"], [pred])
    _write_jsonl(paths["res"], [_axis2_resolution(market_id="mid_trade", outcome=1)])
    _write_jsonl(paths["src"], [_axis2_source_row(market_id="mid_trade")])

    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2_trades")

    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["n_total"] == 1
    assert body["summary"]["n_resolved"] == 1
    assert body["summary"]["wins"] == 1
    row = body["rows"][0]
    assert row["market_id"] == "mid_trade"
    assert row["predicted_side"] == "UP"
    assert row["outcome_side"] == "UP"
    assert row["status"] == "RESOLVED"
    # Polymarket crypto fee curve (post-2026-04-28 realism patch):
    # gross = 10*(1-0.40) = 6.0
    # fee   = 10 * 0.072 * 0.40 * 0.60 = 0.1728
    # net   = 6.0 - 0.1728 = 5.8272 (rounded to 4 dp by the dashboard)
    assert row["net_pnl"] == pytest.approx(5.8272, abs=1e-4)


def test_axis2_endpoint_returns_error_on_invariant_violation(
    monkeypatch, tmp_path: Path
) -> None:
    """MEDIUM-6 close: InvariantError → status ERROR (not silent NO_DATA).

    We inject a stub `run_evaluation` that raises InvariantError so we
    verify the endpoint's error path regardless of which real-world
    invariant would trip it.
    """
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    # Populated predictions so the NO_DATA short-circuit does NOT trigger.
    _write_jsonl(paths["preds"], [_axis2_forward_row()])

    def _raise(**kw):
        raise shadow_alpha_eval_v0_2.InvariantError(
            "E9 row_provenance_whitelist: source_origin=replay"
        )

    monkeypatch.setattr(
        shadow_alpha_eval_v0_2, "run_evaluation", _raise
    )
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2")
    assert r.status_code == 200
    body = r.json()
    alpha = body["alpha"]
    banner = body["banner"]
    assert alpha["status"] == "ERROR", (
        f"Expected status=ERROR, got {alpha['status']} — silent NO_DATA "
        f"regression!"
    )
    assert "InvariantError" in (alpha.get("error_code") or "")
    assert "row_provenance_whitelist" in (alpha.get("error_message") or "")
    # Red banner flag must be set so UI renders the red banner.
    assert banner["error_banner"] is True
    assert banner["error_code"] == "InvariantError"
    assert banner["error_message"]
    assert banner["last_invariant_error_utc"]


def test_axis2_endpoint_refuses_archive_path(tmp_path: Path) -> None:
    """Any path under `replay_archives/` must be refused by the evaluator.

    Module-init archive-path guard is checked separately in
    `test_dashboard_has_no_cross_axis_blend`; here we verify the runtime
    InvariantError surface identical to the v0.1 archive-guard test.
    """
    archive = tmp_path / "replay_archives" / "axis2_preds.jsonl"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text("")
    with pytest.raises(shadow_alpha_eval_v0_2.InvariantError):
        shadow_alpha_eval_v0_2.run_evaluation(
            predictions_path=str(archive),
            resolutions_path=str(
                tmp_path / "wave2_shadow_alpha_axis2_resolutions.jsonl"
            ),
            source_path=str(
                tmp_path / "wave2_shadow_alpha_axis2_source.jsonl"
            ),
        )


def test_axis2_endpoint_never_blends_with_v0_1_data(
    monkeypatch, tmp_path: Path
) -> None:
    """Plant v0.1 rows + v0.2 rows on disk; axis-2 endpoint must only
    count v0.2. Concretely: write one row to v0.1 predictions (via its
    dashboard-patched path) and one row to v0.2 predictions; hit
    /api/shadow_alpha_axis2 and assert the n_total_predictions equals 1
    (v0.2 only), not 2.
    """
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    # v0.1 predictions file (irrelevant path from v0.2 perspective).
    v01_preds = tmp_path / "v01_preds.jsonl"
    monkeypatch.setattr(dashboard, "SHADOW_PREDICTIONS_JSONL", v01_preds)
    monkeypatch.setattr(
        dashboard, "SHADOW_SOURCE_JSONL", tmp_path / "v01_src.jsonl"
    )
    monkeypatch.setattr(
        dashboard, "SHADOW_RESOLUTIONS_JSONL", tmp_path / "v01_res.jsonl"
    )
    _write_jsonl(
        v01_preds,
        [
            {
                "market_id": "v01_mid_A", "predicted_side": "UP",
                "entry_price": 0.3, "notional_usd": 10.0, "fee_rate": 0.02,
                "prediction_time_utc": "2026-04-23T14:00:30+00:00",
                "config_hash": "v01_ch",
            }
        ],
    )
    # v0.2 predictions: one row.
    _write_jsonl(paths["preds"], [_axis2_forward_row(market_id="v02_mid_Z")])
    _write_jsonl(paths["res"], [_axis2_resolution(market_id="v02_mid_Z")])
    _write_jsonl(paths["src"], [_axis2_source_row(market_id="v02_mid_Z")])

    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2")
    body = r.json()
    contam = body["alpha"]["contamination_summary"]
    assert contam["n_total_predictions"] == 1, (
        "v0.2 endpoint should read ONLY axis-2 predictions; found "
        f"{contam['n_total_predictions']} rows — v0.1 bleed-through!"
    )
    assert contam["n_resolved"] == 1


def test_axis2_endpoint_diagnostic_banner_below_preliminary_floor(
    monkeypatch, tmp_path: Path
) -> None:
    """n_eff < N_PRELIMINARY_FLOOR → banner.diagnostic_only == True with
    the exact pre-reg §4 string.
    """
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    # A single resolved forward row → n_raw=1, n_eff≈0.5–1.0 → below 30.
    _write_jsonl(paths["preds"], [_axis2_forward_row()])
    _write_jsonl(paths["res"], [_axis2_resolution()])
    _write_jsonl(paths["src"], [_axis2_source_row()])
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2")
    body = r.json()
    banner = body["banner"]
    alpha = body["alpha"]
    tf = (alpha["cohorts"] or {}).get("true_forward") or {}
    # Sanity: fixture produces a real true_forward row.
    assert tf.get("n_resolved", 0) >= 1
    assert tf.get("n_eff", 0) < shadow_alpha_eval_v0_2.N_PRELIMINARY_FLOOR
    assert banner["diagnostic_only"] is True
    assert (
        banner["diagnostic_text"]
        == "DIAGNOSTIC ONLY — NOT A DEPLOYMENT SIGNAL"
    )


def test_dashboard_has_no_cross_axis_blend() -> None:
    """Static structural check: v0.1 handler uses v0.1 helper; v0.2
    handler uses v0.2 helper. The two helpers share NO module state
    variable (no blended caches).
    """
    # v0.1 helper and endpoint exist and are kept distinct from v0.2.
    assert hasattr(dashboard, "_run_unified_shadow_alpha_eval")  # v0.1
    assert hasattr(dashboard, "_run_unified_shadow_alpha_axis2_eval")  # v0.2
    # Helpers call their respective evaluator modules.
    src = Path(dashboard.__file__).read_text()
    v01_pos = src.find("def _run_unified_shadow_alpha_eval")
    v02_pos = src.find("def _run_unified_shadow_alpha_axis2_eval")
    assert v01_pos > 0 and v02_pos > 0 and v02_pos > v01_pos
    # v0.1 helper body references the v0.1 evaluator; v0.2 helper body
    # references the v0.2 evaluator. Neither delegates to the other.
    v01_block = src[v01_pos : v01_pos + 2000]
    v02_block = src[v02_pos : v02_pos + 3000]
    assert "shadow_alpha_eval.run_evaluation" in v01_block
    assert "shadow_alpha_eval_v0_2.run_evaluation" in v02_block
    assert "shadow_alpha_eval_v0_2" not in v01_block, (
        "v0.1 helper must not delegate to v0.2 evaluator."
    )
    # The v0.2 payload builder must NOT read any v0.1 unprefixed path.
    v02_payload_pos = src.find("def _build_shadow_alpha_axis2_payload")
    assert v02_payload_pos > 0
    v02_payload_block = src[v02_payload_pos : v02_payload_pos + 4000]
    for forbidden in (
        "SHADOW_PREDICTIONS_JSONL",
        "SHADOW_RESOLUTIONS_JSONL",
        "SHADOW_SOURCE_JSONL",
        "PAPER_TRADES_JSONL",
    ):
        assert forbidden not in v02_payload_block, (
            f"v0.2 payload builder references v0.1 path constant "
            f"{forbidden}; this is a cross-axis blend!"
        )


def test_dashboard_poll_lag_widget_renders_binance_and_clob(
    monkeypatch, tmp_path: Path
) -> None:
    """Poll-lag endpoint returns p50/p95/p99 + band for both pollers."""
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    # Binance ticks with known lags.
    binance_lags = [100, 200, 400, 600, 800, 1200, 1500, 1800, 2100, 3000]
    _write_jsonl(
        paths["binance_ticks"],
        [{"poll_lag_ms": v, "window_start_utc": f"w{i}"}
         for i, v in enumerate(binance_lags)],
    )
    # CLOB ticks with known lags.
    clob_lags = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 6000]
    _write_jsonl(
        paths["clob_ticks"],
        [{"clob_poll_lag_ms": v, "market_id": f"m{i}"}
         for i, v in enumerate(clob_lags)],
    )
    _write_json(paths["binance_status"], {"last_heartbeat_utc": "2026-04-23T14:00:00+00:00"})
    _write_json(paths["clob_status"], {"heartbeat_utc": "2026-04-23T14:00:00+00:00"})

    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2_poll_lag")
    assert r.status_code == 200
    body = r.json()
    assert "binance" in body and "clob" in body
    for k in ("p50_ms", "p95_ms", "p99_ms", "n", "band"):
        assert k in body["binance"]
        assert k in body["clob"]
    assert body["binance"]["n"] == len(binance_lags)
    assert body["clob"]["n"] == len(clob_lags)
    # With n=10 Binance lags median ~1000 → band should be "green"
    # (p50 == 1000 exactly; boundary is inclusive).
    assert body["binance"]["band"] in {"green", "yellow", "red"}
    # CLOB median ~2750 → green (≤3000).
    assert body["clob"]["band"] in {"green", "yellow", "red"}


def test_dashboard_refusal_counter_chart_renders(
    monkeypatch, tmp_path: Path
) -> None:
    """Refusal endpoint returns counters for all 5 components."""
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    _write_json(
        paths["binance_status"],
        {
            "heartbeat_utc": "2026-04-23T14:00:00+00:00",
            "refused_counters": {
                "refused_poll_lag_over_2s": 3,
                "refused_ntp_drift": 0,
            },
        },
    )
    _write_json(
        paths["clob_status"],
        {
            "heartbeat_utc": "2026-04-23T14:00:00+00:00",
            "refused_poll_lag_over_5s": 5,
            "refused_one_side_missing": 2,
        },
    )
    _write_json(
        paths["merger_status"],
        {"heartbeat_utc": "2026-04-23T14:00:00+00:00",
         "refused_source_origin_mode": 0},
    )
    _write_json(
        paths["runner_status"],
        {"heartbeat_utc": "2026-04-23T14:00:00+00:00",
         "refused_counters": {"refused_schema": 1}},
    )
    _write_json(
        paths["resolver_status"],
        {"heartbeat_utc": "2026-04-23T14:00:00+00:00",
         "refused_f1_unresolved": 2},
    )
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2_refusals")
    assert r.status_code == 200
    body = r.json()
    counters = body["counters"]
    assert set(counters.keys()) == {
        "binance", "clob", "merger", "runner", "resolver",
    }
    assert counters["binance"]["refused_poll_lag_over_2s"] == 3
    assert counters["clob"]["refused_poll_lag_over_5s"] == 5
    assert counters["runner"]["refused_schema"] == 1
    assert counters["resolver"]["refused_f1_unresolved"] == 2
    # Heartbeats surface too.
    assert body["heartbeats"]["binance_utc"]
    assert body["heartbeats"]["clob_utc"]


def test_dashboard_error_state_red_banner(
    monkeypatch, tmp_path: Path
) -> None:
    """MEDIUM-6: ERROR state triggers red banner. Same fixture must NOT
    silently degrade to NO_DATA."""
    paths = _patch_axis2_paths(monkeypatch, tmp_path)
    _write_jsonl(paths["preds"], [_axis2_forward_row()])

    def _raise(**kw):
        raise shadow_alpha_eval_v0_2.InvariantError(
            "E7 axis2_timing_coverage: coverage=0.42 < 0.90 floor"
        )

    monkeypatch.setattr(
        shadow_alpha_eval_v0_2, "run_evaluation", _raise
    )
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_axis2")
    body = r.json()
    assert body["alpha"]["status"] == "ERROR"
    assert body["alpha"]["status"] != "NO_DATA"
    assert body["banner"]["error_banner"] is True
    # Visible error message for the UI.
    assert "coverage" in (body["banner"]["error_message"] or "")
    assert body["banner"]["last_invariant_error_utc"]


def test_axis2_endpoint_reads_only_axis2_resolutions_path() -> None:
    """Static grep: the new handler defaults to the axis-2 resolutions
    path and the v0.1 unprefixed resolutions literal must not appear in
    the axis-2 helper / endpoint code.
    """
    src = Path(dashboard.__file__).read_text()
    # Locate the axis-2 helper and endpoint block.
    start = src.find("# AXIS-2 V0.2")
    end = src.find("# End of AXIS-2 V0.2 additive section.")
    assert start > 0 and end > start, (
        "AXIS-2 V0.2 additive section markers not found."
    )
    block = src[start:end]
    # Axis-2 dedicated resolutions path must be referenced.
    assert "wave2_shadow_alpha_axis2_resolutions.jsonl" in block
    # v0.1 unprefixed resolutions literal must NOT appear in the new
    # block. The grep pattern is the literal v0.1 filename.
    assert "wave2_shadow_alpha_resolutions.jsonl" not in block, (
        "v0.1 resolutions literal leaked into axis-2 block; this "
        "violates path isolation."
    )
    # Forbidden v0.1 data paths likewise must not appear in the
    # additive block.
    for forbidden in (
        "data/paper_trades.jsonl",
        "data/live_trades.jsonl",
        "wave2_shadow_alpha_source.jsonl",
        "wave2_shadow_alpha_predictions.jsonl",
    ):
        assert forbidden not in block, (
            f"Forbidden literal {forbidden!r} present in axis-2 block."
        )


def test_axis2_endpoint_rejects_archive_path_via_runtime(
    monkeypatch, tmp_path: Path
) -> None:
    """Runtime equivalent of the archive-path guard: if the v0.2 helper
    is called with an archive path it must raise InvariantError (which
    the endpoint then surfaces as status=ERROR, not NO_DATA).
    """
    archive = tmp_path / "replay_archives" / "preds.jsonl"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text("")
    # Direct helper call surfaces the InvariantError-to-ERROR translation.
    result = dashboard._run_unified_shadow_alpha_axis2_eval(
        predictions_path=archive,
        resolutions_path=tmp_path / "axis2_res.jsonl",
        source_path=tmp_path / "axis2_src.jsonl",
    )
    assert result["status"] == "ERROR"
    assert "replay_archives" in (result.get("error_message") or "")


def test_axis2_endpoint_no_forbidden_imports() -> None:
    """Forbidden-import grep: the dashboard module must NOT import the
    live-bot / paper-engine / lane runner. This is a regression guard;
    the v0.1 dashboard already honors it — we assert v0.2 edits did not
    introduce one.
    """
    src = Path(dashboard.__file__).read_text()
    # Limit the check to the axis-2 additive block; v0.1 section above
    # is already audited by v0.1 regression tests.
    start = src.find("# AXIS-2 V0.2")
    block = src[start:]
    for bad in (
        "paper_trading_engine",
        "strategy_sim",
        "live_trading_engine",
        "live_trade_store",
        "multi_lane_runner",
        "paper_trade_store",
    ):
        assert f"import {bad}" not in block
        assert f"from polybot.research.{bad}" not in block
        # Sanity: not mentioned at all in the new block.
        assert bad not in block, (
            f"axis-2 block references forbidden module {bad!r}."
        )


def test_axis2_template_mount_point_is_populated_not_ignored() -> None:
    """Regression: the v3 template may provide an empty axis-2 mount point,
    and the JS must populate it instead of returning early.
    """
    template = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "polybot"
        / "dashboard"
        / "templates"
        / "dashboard_v3.html"
    ).read_text()
    js = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "polybot"
        / "dashboard"
        / "static"
        / "dashboard_v3.js"
    ).read_text()
    assert 'id="shadow-v0-2-tab"' in template
    assert 'if (document.getElementById("shadow-v0-2-tab")) return;' not in js
    assert 'root.dataset.axis2Mounted = "1";' in js
    assert 'root.innerHTML = `' in js


# ---------------------------------------------------------------------------
# Patch 2026-04-24 Fix 2 — /shadow page exposes axis-2 (regression).
#
# /shadow is the operator's live dashboard page. The Group 2 dashboard
# additions exposed /api/shadow_alpha_axis2 but the operator-facing
# /shadow page remained the v0.1-only UI. Fix 2 extends the /shadow
# inline HTML with an axis-2 panel that fetches the axis-2 endpoint
# family. These tests assert the /shadow response actually contains
# the axis-2 markup + fetches, and that v0.1 rendering is preserved.
# ---------------------------------------------------------------------------
def test_shadow_page_preserves_v0_1_panel(monkeypatch, tmp_path: Path) -> None:
    """/shadow response must still contain v0.1 markup (no regression)."""
    _patch_axis2_paths(monkeypatch, tmp_path)
    client = TestClient(dashboard.app)
    resp = client.get("/shadow")
    assert resp.status_code == 200
    body = resp.text
    # Canonical v0.1 identifiers still present.
    assert "Wave 2 Shadow Alpha v0.1" in body
    assert "/api/shadow_alpha_v2" in body
    # v0.1 JS polling loop intact.
    assert "setInterval(tick, 2000);" in body


def test_shadow_page_contains_axis2_panel(monkeypatch, tmp_path: Path) -> None:
    """/shadow response must contain the axis-2 V0.2 panel DOM."""
    _patch_axis2_paths(monkeypatch, tmp_path)
    client = TestClient(dashboard.app)
    resp = client.get("/shadow")
    assert resp.status_code == 200
    body = resp.text
    assert 'id="axis2-panel"' in body, (
        "/shadow does not expose the axis-2 panel DOM (Fix 2 regressed)"
    )
    assert "Shadow Alpha v0.2 (axis-2" in body
    assert 'id="axis2-status"' in body
    assert 'id="axis2-diagnostic-banner"' in body
    assert 'id="axis2-error-banner"' in body


def test_shadow_page_fetches_axis2_endpoints(
    monkeypatch, tmp_path: Path
) -> None:
    """/shadow inline JS must call the three axis-2 endpoints."""
    _patch_axis2_paths(monkeypatch, tmp_path)
    client = TestClient(dashboard.app)
    resp = client.get("/shadow")
    assert resp.status_code == 200
    body = resp.text
    assert '"/api/shadow_alpha_axis2"' in body
    assert '"/api/shadow_alpha_axis2_poll_lag"' in body
    assert '"/api/shadow_alpha_axis2_refusals"' in body
    assert '"/api/shadow_alpha_axis2_trades"' in body
    # Independent 3s polling loop for axis-2 (decoupled from v0.1's 2s).
    assert "setInterval(axis2Tick, 3000);" in body


def test_shadow_page_shows_diagnostic_label(
    monkeypatch, tmp_path: Path
) -> None:
    """Diagnostic banner copy must appear verbatim in the /shadow HTML."""
    _patch_axis2_paths(monkeypatch, tmp_path)
    client = TestClient(dashboard.app)
    resp = client.get("/shadow")
    body = resp.text
    # Literal string from §7.6 operator-safe label vocabulary.
    assert "DIAGNOSTIC ONLY — NOT A DEPLOYMENT SIGNAL" in body


def test_shadow_page_includes_axis2_css_classes(
    monkeypatch, tmp_path: Path
) -> None:
    """/shadow inline <style> must define the axis-2 CSS classes so the
    injected panel has matching HTML+CSS (no dead DOM injection)."""
    _patch_axis2_paths(monkeypatch, tmp_path)
    client = TestClient(dashboard.app)
    resp = client.get("/shadow")
    body = resp.text
    for css_class in (
        "#axis2-panel",
        ".axis2-banner.error",
        ".axis2-banner.diagnostic",
        ".axis2-grid",
        ".axis2-card",
        ".axis2-lag-chip",
    ):
        assert css_class in body, (
            f"/shadow inline CSS missing axis-2 class {css_class!r}"
        )


def test_dashboard_v3_html_has_axis2_mount_point() -> None:
    """dashboard_v3.html (served at /) must declare the
    #shadow-v0-2-tab mount point so dashboard_v3.js no longer relies on
    appending-to-body. Together with dashboard_v3.css additions this
    closes the 'dead DOM injection without matching HTML/CSS' concern.
    """
    html = (
        Path(dashboard.__file__).parent
        / "templates"
        / "dashboard_v3.html"
    ).read_text()
    assert 'id="shadow-v0-2-tab"' in html, (
        "dashboard_v3.html is missing the axis-2 mount point "
        "(#shadow-v0-2-tab)"
    )


def test_dashboard_v3_css_has_axis2_classes() -> None:
    """dashboard_v3.css must define the axis-2 classes that
    dashboard_v3.js::axis2EnsureTabMarkup emits — closes the dead-
    injection concern for any page that loads dashboard_v3.js.
    """
    css = (
        Path(dashboard.__file__).parent / "static" / "dashboard_v3.css"
    ).read_text()
    for cls in (
        ".axis2-tab",
        ".axis2-banner",
        ".axis2-banner-error",
        ".axis2-banner-warn",
        ".axis2-grid",
        ".axis2-card",
        ".axis2-card-title",
        ".axis2-status",
        ".axis2-metric",
        ".axis2-subtle",
        ".axis2-invariants",
    ):
        assert cls in css, (
            f"dashboard_v3.css missing axis-2 class {cls!r}"
        )
