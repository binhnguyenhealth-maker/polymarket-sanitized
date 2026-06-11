"""Tests for the Wave 2 Shadow Alpha v0.1 dashboard endpoints.

Covers:
  - /api/shadow_alpha returns HTTP 410 Gone (legacy endpoint retired)
  - /api/shadow_alpha_v2 returns the unified EvalResult
  - NO_DATA short-circuit when predictions file is missing or empty
  - Archive-path guard (M1) at the module-init level
  - Live-counts path when forward rows are present
  - Hardcoded status-file paths (Fix 3)
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import polybot.dashboard.btc5m_dashboard_v2 as dashboard


def _patch_shadow_paths(monkeypatch, tmp_path: Path) -> dict[str, Path]:
    """Repoint every shadow-alpha path at a tmp dir so tests are hermetic."""
    preds = tmp_path / "preds.jsonl"
    src = tmp_path / "src.jsonl"
    res = tmp_path / "res.jsonl"
    status = tmp_path / "status.json"
    src_status = tmp_path / "source_status.json"
    runner_log = tmp_path / "runner.log"
    src_log = tmp_path / "src.log"
    replay_note = tmp_path / "replay_note.md"
    paper_trades = tmp_path / "paper_trades.jsonl"
    monkeypatch.setattr(dashboard, "SHADOW_PREDICTIONS_JSONL", preds)
    monkeypatch.setattr(dashboard, "SHADOW_SOURCE_JSONL", src)
    monkeypatch.setattr(dashboard, "SHADOW_RESOLUTIONS_JSONL", res)
    monkeypatch.setattr(dashboard, "SHADOW_STATUS_JSON", status)
    monkeypatch.setattr(dashboard, "SHADOW_SOURCE_STATUS_JSON", src_status)
    monkeypatch.setattr(dashboard, "SHADOW_RUNNER_LOG", runner_log)
    monkeypatch.setattr(dashboard, "SHADOW_SOURCE_LOG", src_log)
    monkeypatch.setattr(dashboard, "SHADOW_REPLAY_NOTE", replay_note)
    monkeypatch.setattr(dashboard, "PAPER_TRADES_JSONL", paper_trades)
    monkeypatch.setattr(dashboard, "_route_cache", {})
    # Make process counts deterministic (no real bot running)
    monkeypatch.setattr(dashboard, "_ps_snapshot", lambda: [])
    return {
        "preds": preds, "src": src, "res": res, "status": status,
        "src_status": src_status, "runner_log": runner_log,
        "src_log": src_log, "replay_note": replay_note,
        "paper_trades": paper_trades,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True))
            f.write("\n")


def test_legacy_endpoint_returns_410(monkeypatch, tmp_path: Path) -> None:
    _patch_shadow_paths(monkeypatch, tmp_path)
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha")
    assert r.status_code == 410
    body = r.json()
    assert body["code"] == "HTTP_410_SHADOW_ALPHA_V1_RETIRED"
    assert body["redirect_to"] == "/api/shadow_alpha_v2"


def test_shadow_page_fetches_v2_not_retired_v1(
    monkeypatch, tmp_path: Path
) -> None:
    _patch_shadow_paths(monkeypatch, tmp_path)
    client = TestClient(dashboard.app)
    r = client.get("/shadow")
    assert r.status_code == 200
    html = r.text
    assert 'href="/api/shadow_alpha_v2"' in html
    assert 'fetch("/api/shadow_alpha_v2")' in html
    assert 'href="/api/shadow_alpha"' not in html
    assert 'fetch("/api/shadow_alpha")' not in html


def test_shadow_page_includes_axis2_panel_and_nested_payload_adapter(
    monkeypatch, tmp_path: Path
) -> None:
    _patch_shadow_paths(monkeypatch, tmp_path)
    client = TestClient(dashboard.app)
    r = client.get("/shadow")
    assert r.status_code == 200
    html = r.text
    assert 'id="axis2-panel"' in html
    assert 'href="/api/shadow_alpha_axis2"' in html
    assert 'fetch("/api/shadow_alpha_axis2")' in html
    # Regression: /shadow must adapt the nested axis-2 payload shape
    # (`{alpha, banner, ...}`), not read status/cohorts from the top level.
    assert 'const alpha2 = (ar && ar.alpha) || {};' in html
    assert 'const banner = (ar && ar.banner) || {};' in html
    assert 'const contam = alpha2.contamination_summary || {};' in html


def test_endpoint_returns_no_data_when_file_missing(
    monkeypatch, tmp_path: Path
) -> None:
    paths = _patch_shadow_paths(monkeypatch, tmp_path)
    # No files at all
    assert not paths["preds"].exists()
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_v2")
    assert r.status_code == 200
    body = r.json()
    alpha = body["alpha"]
    assert alpha["state"] == "NO_DATA"
    assert "no predictions" in alpha["message"]
    assert alpha["n_resolved"] == 0
    assert alpha["n_forward"] == 0
    assert alpha["last_update_utc"] is None
    assert "upstream_paper_trades_jsonl" in body["files"]


def test_endpoint_returns_no_data_when_file_empty(
    monkeypatch, tmp_path: Path
) -> None:
    paths = _patch_shadow_paths(monkeypatch, tmp_path)
    paths["preds"].write_text("")  # empty
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_v2")
    assert r.status_code == 200
    alpha = r.json()["alpha"]
    assert alpha["state"] == "NO_DATA"


def test_no_data_surfaces_stale_upstream_journal(
    monkeypatch, tmp_path: Path
) -> None:
    paths = _patch_shadow_paths(monkeypatch, tmp_path)
    paths["preds"].write_text("")
    paths["src"].write_text("")
    paths["paper_trades"].write_text('{"event_type":"create"}\n')
    stale = time.time() - 2 * 60 * 60
    os.utime(paths["paper_trades"], (stale, stale))

    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_v2")
    assert r.status_code == 200
    body = r.json()
    alerts = body["alerts"]
    assert alerts[0]["level"] == "red"
    assert alerts[0]["code"] == "UPSTREAM_JOURNAL_STALE"
    assert body["metrics"]["upstream_paper_trades_age_s"] >= 2 * 60 * 60 - 5
    assert body["files"]["upstream_paper_trades_jsonl"]["exists"] is True


def test_endpoint_returns_no_data_when_file_only_whitespace(
    monkeypatch, tmp_path: Path
) -> None:
    paths = _patch_shadow_paths(monkeypatch, tmp_path)
    paths["preds"].write_text("\n\n   \n")
    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_v2")
    assert r.status_code == 200
    alpha = r.json()["alpha"]
    assert alpha["state"] == "NO_DATA"


def test_endpoint_returns_live_counts_when_forward_rows_present(
    monkeypatch, tmp_path: Path
) -> None:
    paths = _patch_shadow_paths(monkeypatch, tmp_path)
    ws = datetime(2026, 4, 23, 12, 0, tzinfo=timezone.utc)
    pred_time = ws + timedelta(seconds=30)
    preds = [
        {
            "market_id": "mid1",
            "market_window_start_utc": ws.isoformat(),
            "prediction_time_utc": pred_time.isoformat(),
            "predicted_side": "UP",
            "entry_price": 0.30,
            "notional_usd": 10.0,
            "fee_rate": 0.02,
            "signal_name": "momentum_30s",
            "binance_mid_at_t": 100.0,
            "binance_mid_at_t_plus_30s": 100.5,
            "poly_ask_up_at_t_plus_30s": 0.55,
            "poly_ask_down_at_t_plus_30s": 0.45,
            "logged_at_utc": pred_time.isoformat(),
            "config_hash": "ch0",
        },
    ]
    srcs = [
        {
            "market_id": "mid1",
            "market_window_start_utc": ws.isoformat(),
            "source_slug": "btc-updown-5m-1",
            "source_asset": "btc",
            "source_type": "paper_trades_create",
            "source_created_at_utc": ws.isoformat(),
            "logged_at_utc": ws.isoformat(),
            "binance_mid_at_t": 100.0,
            "binance_mid_at_t_plus_30s": 100.5,
            "poly_ask_up_at_t_plus_30s": 0.55,
            "poly_ask_down_at_t_plus_30s": 0.45,
            "resolution_time_utc": None,
        },
    ]
    reses = [
        {
            "market_id": "mid1",
            "resolved_outcome": 1,
            "resolution_source": "uma_oracle",
            "resolution_ts_ms": int(
                (ws + timedelta(minutes=10)).timestamp() * 1000
            ),
        }
    ]
    _write_jsonl(paths["preds"], preds)
    _write_jsonl(paths["src"], srcs)
    _write_jsonl(paths["res"], reses)

    client = TestClient(dashboard.app)
    r = client.get("/api/shadow_alpha_v2")
    assert r.status_code == 200
    body = r.json()
    alpha = body["alpha"]
    # Unified EvalResult keys are present
    assert "aggregate" in alpha
    assert "cohorts" in alpha
    assert alpha["aggregate"]["n_resolved"] == 1
    # Preserve legacy projection for transitional UI widgets
    assert alpha["n_resolved"] == 1
    assert alpha["n_predictions_total"] == 1


def test_endpoint_refuses_archive_path(monkeypatch, tmp_path: Path) -> None:
    """Module-init guard: importing the dashboard with a predictions path
    under replay_archives/ must refuse.

    We can't easily re-run module init, but we can verify the guard code
    path by asserting it blocks a direct call to the unified evaluator
    with an archive path — which is the same InvariantError that the
    dashboard init hook raises (and that _run_unified_shadow_alpha_eval
    catches/wraps as NO_DATA).
    """
    from polybot.research import shadow_alpha_eval as eval_mod

    archive = tmp_path / "replay_archives" / "preds.jsonl"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text("")

    with pytest.raises(eval_mod.InvariantError):
        eval_mod.run_evaluation(
            predictions_path=str(archive),
            resolutions_path=str(tmp_path / "res.jsonl"),
            source_path=str(tmp_path / "src.jsonl"),
        )


def test_endpoint_hardcoded_to_correct_status_paths() -> None:
    """Fix 3 regression: dashboard must use
    data/wave2_shadow_alpha_status.json (runner) and
    data/wave2_shadow_alpha_source_status.json (producer) — NOT swapped.
    """
    assert dashboard.SHADOW_STATUS_JSON.name == "wave2_shadow_alpha_status.json"
    assert (
        dashboard.SHADOW_SOURCE_STATUS_JSON.name
        == "wave2_shadow_alpha_source_status.json"
    )
    # Predictions/source/resolutions are at the expected live paths
    assert dashboard.SHADOW_PREDICTIONS_JSONL.name == (
        "wave2_shadow_alpha_predictions.jsonl"
    )
    assert dashboard.SHADOW_RESOLUTIONS_JSONL.name == (
        "wave2_shadow_alpha_resolutions.jsonl"
    )
    assert dashboard.SHADOW_SOURCE_JSONL.name == (
        "wave2_shadow_alpha_source.jsonl"
    )


def test_dashboard_has_no_local_shadow_math() -> None:
    """Dashboard must delegate to the unified evaluator only. The former
    `_shadow_compute_rolling_consistency`, `_shadow_compute_max_drawdown`,
    and `_build_shadow_alpha_eval` helpers MUST be gone (C10 v2 §7.6).
    """
    for gone in (
        "_shadow_compute_rolling_consistency",
        "_shadow_compute_max_drawdown",
        "_build_shadow_alpha_eval",
    ):
        assert not hasattr(dashboard, gone), (
            f"{gone}() still present in dashboard module; it must be "
            f"deleted per C10 v2 §7.6."
        )
    # Unified delegation path MUST be present
    assert hasattr(dashboard, "_run_unified_shadow_alpha_eval")
    assert hasattr(dashboard, "shadow_alpha_eval")
