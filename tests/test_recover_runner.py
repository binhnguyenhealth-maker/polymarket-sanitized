"""Tests for ``scripts/recover_runner.py``.

These tests use ``tmp_path`` and monkeypatch ``recover_runner.DATA_DIR``
and ``ARCHIVE_BASE`` so we never touch real filesystem state.
``_kill_running`` is also patched out (no real ``pkill`` invocations).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import recover_runner as rr  # noqa: E402


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """Redirect DATA_DIR / ARCHIVE_BASE into tmp_path and stub pkill."""
    data = tmp_path / "data"
    data.mkdir()
    archives = data / "pilot_archives"
    archives.mkdir()
    monkeypatch.setattr(rr, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rr, "DATA_DIR", data)
    monkeypatch.setattr(rr, "ARCHIVE_BASE", archives)
    monkeypatch.setattr(rr, "_kill_running",
                        lambda pattern, *, dry_run: f"  ⤳ stubbed pkill -f {pattern!r}")
    return {"root": tmp_path, "data": data, "archives": archives}


def _write_status(path: Path, state: str = "refused_ntp_drift"):
    path.write_text(json.dumps({"state": state, "heartbeat_utc": "2026-01-01T00:00:00+00:00"}))


def test_binance_poller_archives_status(staged):
    status = staged["data"] / "wave2_shadow_alpha_binance_status.json"
    _write_status(status)
    rc = rr.main(["binance_poller"])
    assert rc == 0
    assert not status.exists(), "active status file should be moved out"
    archived = list(staged["archives"].glob("runner_recovery_*_binance_poller/*.json"))
    assert len(archived) == 1
    assert archived[0].name == "wave2_shadow_alpha_binance_status.json"


def test_dry_run_touches_nothing(staged):
    status = staged["data"] / "wave2_shadow_alpha_clob_status.json"
    _write_status(status, state="refused_vpn_ip_drift")
    rc = rr.main(["clob_poller", "--dry-run"])
    assert rc == 0
    # File should still exist after dry-run.
    assert status.exists()
    assert status.read_text()  # not truncated
    # No archive directory created.
    assert not any(staged["archives"].iterdir())


def test_axis2_runner_dedupes_predictions(staged):
    pred = staged["data"] / "wave2_shadow_alpha_axis2_predictions.jsonl"
    rows = [
        {"market_id": 100, "x": 1},
        {"market_id": 200, "x": 2},
        {"market_id": 100, "x": 1.5},  # duplicate
        {"market_id": 300, "x": 3},
        {"market_id": 200, "x": 2.5},  # duplicate
    ]
    pred.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    status = staged["data"] / "wave2_shadow_alpha_axis2_status.json"
    _write_status(status, state="refused_duplicate_in_predictions_file")

    rc = rr.main(["axis2_runner"])
    assert rc == 0

    # Active predictions file should be deduped: 3 unique markets, first wins.
    out_lines = [json.loads(l) for l in pred.read_text().splitlines() if l.strip()]
    assert [r["market_id"] for r in out_lines] == [100, 200, 300]
    # First-occurrence-wins: x for 100 should be 1 (not 1.5), 200 should be 2 (not 2.5).
    by_mid = {r["market_id"]: r["x"] for r in out_lines}
    assert by_mid[100] == 1
    assert by_mid[200] == 2

    # Snapshot of dirty predictions + archived status both present.
    archive_subs = list(staged["archives"].glob("runner_recovery_*_axis2_runner"))
    assert len(archive_subs) == 1
    sub = archive_subs[0]
    snapshot = sub / "wave2_shadow_alpha_axis2_predictions.jsonl.dirty"
    assert snapshot.exists()
    assert (sub / "wave2_shadow_alpha_axis2_status.json").exists()


def test_axis2b_runner_cold_start_archives_all(staged):
    for name in ("status", "cursor"):
        p = staged["data"] / f"wave2_shadow_alpha_axis2b_{name}.json"
        p.write_text("{}")
    pred = staged["data"] / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    pred.write_text('{"market_id": 1}\n')

    rc = rr.main(["axis2b_runner"])
    assert rc == 0

    # All three active files moved.
    for name in ("status.json", "cursor.json", "predictions.jsonl"):
        assert not (staged["data"] / f"wave2_shadow_alpha_axis2b_{name}").exists()
    sub = next(staged["archives"].glob("runner_recovery_*_axis2b_runner"))
    archived_names = sorted(p.name for p in sub.iterdir())
    assert archived_names == [
        "wave2_shadow_alpha_axis2b_cursor.json",
        "wave2_shadow_alpha_axis2b_predictions.jsonl",
        "wave2_shadow_alpha_axis2b_status.json",
    ]


def test_unknown_runner_exits_with_error(staged, capsys):
    with pytest.raises(SystemExit) as exc_info:
        rr.main(["nonsense"])
    # argparse exits 2 for invalid choice.
    assert exc_info.value.code == 2


def test_dedupe_no_op_when_clean(staged):
    """Dedupe on a file with no duplicates should leave it untouched."""
    pred = staged["data"] / "wave2_shadow_alpha_axis2_predictions.jsonl"
    rows = [{"market_id": i, "x": i} for i in range(5)]
    original = "\n".join(json.dumps(r) for r in rows) + "\n"
    pred.write_text(original)
    status = staged["data"] / "wave2_shadow_alpha_axis2_status.json"
    _write_status(status)

    rc = rr.main(["axis2_runner"])
    assert rc == 0
    assert pred.read_text() == original
