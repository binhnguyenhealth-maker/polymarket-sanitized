from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_shadow_alpha_multilane_resolver as resolver  # noqa: E402


def test_resolver_supervisor_fans_out_lane_paths(tmp_path: Path, monkeypatch):
    out = tmp_path / "v03"
    out.mkdir()
    (out / "lane_registry.json").write_text(json.dumps({
        "lanes": [
            {"lane_id": "btc_down_entry_ge_056"},
            {"lane_id": "btc_up_aligned_ge_2_entry_ge_060"},
        ]
    }))
    calls: list[list[str]] = []

    class Proc:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **_kwargs):
        calls.append(list(cmd))
        return Proc()

    monkeypatch.setattr(resolver.subprocess, "run", fake_run)
    payload = resolver.run_once(out, python="/fake/python")

    assert payload["state"] == "ok"
    assert len(calls) == 2
    assert str(out / "btc_down_entry_ge_056_predictions.jsonl") in calls[0]
    assert str(out / "btc_down_entry_ge_056_resolutions.jsonl") in calls[0]
    assert str(out / "btc_up_aligned_ge_2_entry_ge_060_predictions.jsonl") in calls[1]
