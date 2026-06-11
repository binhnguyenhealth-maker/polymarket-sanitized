from __future__ import annotations

import json
import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

import polybot.dashboard.btc5m_dashboard_v2 as dashboard


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload))


def test_ops_status_happy_path(tmp_path: Path, monkeypatch) -> None:
    status_path = tmp_path / "noncrypto_recorder_status.json"
    journal_path = tmp_path / "noncrypto_observations.jsonl"
    wave2_log_path = tmp_path / "wave2_live_recorder.log"

    _write_json(
        status_path,
        {
            "cycle": 42,
            "bucket_by": "poll_timestamp",
            "known_slug_count": 1938,
            "resolved_total": 1000,
            "live_resolved_total": 150,
            "backfill_resolved_total": 850,
            "resolved_by_day_live": {"2026-04-22": 150},
            "resolved_by_day_backfill": {"2026-04-22": 850},
            "resolution": {"polled": 50, "new_resolved": 1, "still_pending": 25},
        },
    )
    journal_path.write_text('{"ok":true}\n')
    wave2_log_path.write_text("alive\n")

    monkeypatch.setattr(dashboard, "NONCRYPTO_STATUS_JSON", status_path)
    monkeypatch.setattr(dashboard, "NONCRYPTO_JOURNAL_JSONL", journal_path)
    monkeypatch.setattr(dashboard, "WAVE2_RECORDER_LOG", wave2_log_path)
    monkeypatch.setattr(dashboard, "_route_cache", {})
    monkeypatch.setattr(
        dashboard,
        "_ops_monitor_state",
        {"last_seen_ms": None, "journal_size_bytes": None, "stalled_since_ms": None},
    )
    monkeypatch.setattr(
        dashboard,
        "_ps_snapshot",
        lambda: [
            (101, "/Library/.../Contents/MacOS/Python scripts/wave2_live_recorder.py"),
            (102, "/Library/.../Contents/MacOS/Python -m polybot research-capture --profile btc5m"),
            (103, "/Library/.../Contents/MacOS/Python -m polybot.dashboard.btc5m_dashboard_v2"),
        ],
    )

    client = TestClient(dashboard.app)
    r = client.get("/api/ops_status")
    assert r.status_code == 200
    p = r.json()

    assert p["mode"] == "wave2_observation_gate"
    assert p["services"]["wave2_live_recorder"]["running"] is True
    assert p["services"]["wave2_live_recorder"]["worker_count"] == 1
    assert p["gate"]["live_resolved_total"] == 150
    assert p["gate"]["resolved_by_day_live"]["2026-04-22"] == 150
    assert p["drift_flags"][0]["code"] == "NO_DRIFT_FLAGS"


def test_ops_status_flags_stale_bucket_and_multi_worker(
    tmp_path: Path, monkeypatch
) -> None:
    status_path = tmp_path / "noncrypto_recorder_status.json"
    journal_path = tmp_path / "noncrypto_observations.jsonl"
    wave2_log_path = tmp_path / "wave2_live_recorder.log"

    _write_json(
        status_path,
        {
            "cycle": 7,
            "bucket_by": "end_date",
            "resolved_total": 10,
            "live_resolved_total": 2,
            "backfill_resolved_total": 8,
            "resolved_by_day_live": {"2026-04-22": 2},
            "resolved_by_day_backfill": {"2026-04-22": 8},
            "resolution": {"polled": 1, "new_resolved": 0, "still_pending": 3},
        },
    )
    journal_path.write_text('{"ok":true}\n')
    wave2_log_path.write_text("alive\n")

    # Force stale status age (> 600s)
    stale_sec = 700
    now = time.time()
    os.utime(status_path, (now - stale_sec, now - stale_sec))

    monkeypatch.setattr(dashboard, "NONCRYPTO_STATUS_JSON", status_path)
    monkeypatch.setattr(dashboard, "NONCRYPTO_JOURNAL_JSONL", journal_path)
    monkeypatch.setattr(dashboard, "WAVE2_RECORDER_LOG", wave2_log_path)
    monkeypatch.setattr(dashboard, "_route_cache", {})
    monkeypatch.setattr(
        dashboard,
        "_ops_monitor_state",
        {"last_seen_ms": None, "journal_size_bytes": None, "stalled_since_ms": None},
    )
    monkeypatch.setattr(
        dashboard,
        "_ps_snapshot",
        lambda: [
            (201, "/Library/.../Contents/MacOS/Python scripts/wave2_live_recorder.py"),
            (202, "/Library/.../Contents/MacOS/Python scripts/wave2_live_recorder.py"),
            (203, "/Library/.../Contents/MacOS/Python -m polybot research-capture --profile btc5m"),
            (204, "/Library/.../Contents/MacOS/Python -m polybot.dashboard.btc5m_dashboard_v2"),
        ],
    )

    client = TestClient(dashboard.app)
    p = client.get("/api/ops_status").json()
    codes = {f["code"] for f in p["drift_flags"]}
    assert "WAVE2_MULTI_WORKER" in codes
    assert "STATUS_STALE" in codes
    assert "BUCKET_DRIFT" in codes
