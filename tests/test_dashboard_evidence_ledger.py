"""Tests for the operator-safe evidence ledger dashboard surface."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import polybot.dashboard.btc5m_dashboard_v2 as dashboard
from polybot.research.evidence_ledger import SnapshotMissingError


def _clear_cache(monkeypatch) -> None:
    monkeypatch.setattr(dashboard, "_route_cache", {})


def test_evidence_ledger_endpoint_surfaces_bucket_labels(monkeypatch) -> None:
    _clear_cache(monkeypatch)

    def fake_compute(*, snapshot_dir: Path, data_dir: Path, quarantine_manifest_path: Path):
        return {
            "snapshot_dir": str(snapshot_dir),
            "data_dir": str(data_dir),
            "manifest_used": str(quarantine_manifest_path),
            "clean_prefix_line_count": 142,
            "raw_mutation_observed": True,
            "raw_mutation_evidence": ["raw mutation confirmed"],
            "buckets": [
                {
                    "name": "clean_prefix_salvage_v02",
                    "alpha_label": "NO_DECISION_GRADE_ALPHA",
                    "final_status": "FAIL",
                    "n_resolved": 142,
                    "n_eff": 142.0,
                    "net_pnl": 79.0,
                    "win_rate": 0.5634,
                    "cs_lower": -13.4,
                    "cs_upper": 14.51,
                    "invariants_ok": False,
                    "warnings": ["Salvage from immutable snapshot, not current file."],
                }
            ],
        }

    monkeypatch.setattr(dashboard, "compute_evidence_buckets", fake_compute)
    body = TestClient(dashboard.app).get("/api/evidence_ledger").json()

    assert body["status"] == "OK"
    assert body["operator_message"] == "NO_DECISION_GRADE_ALPHA"
    assert body["decision_grade_alpha_present"] is False
    assert body["raw_mutation_observed"] is True
    assert body["buckets"][0]["name"] == "clean_prefix_salvage_v02"
    assert body["buckets"][0]["alpha_label"] == "NO_DECISION_GRADE_ALPHA"


def test_evidence_ledger_alias_matches_primary(monkeypatch) -> None:
    _clear_cache(monkeypatch)

    def fake_compute(**_kwargs):
        return {
            "snapshot_dir": "snap",
            "data_dir": "data",
            "manifest_used": "manifest",
            "clean_prefix_line_count": 142,
            "raw_mutation_observed": False,
            "raw_mutation_evidence": [],
            "buckets": [],
        }

    monkeypatch.setattr(dashboard, "compute_evidence_buckets", fake_compute)
    client = TestClient(dashboard.app)
    primary = client.get("/api/evidence_ledger").json()
    alias = client.get("/api/wave2_evidence_ledger").json()
    assert primary["operator_message"] == alias["operator_message"]
    assert primary["buckets"] == alias["buckets"]


def test_evidence_ledger_fails_closed_when_snapshot_missing(monkeypatch) -> None:
    _clear_cache(monkeypatch)

    def fake_compute(**_kwargs):
        raise SnapshotMissingError("snapshot missing")

    monkeypatch.setattr(dashboard, "compute_evidence_buckets", fake_compute)
    body = TestClient(dashboard.app).get("/api/evidence_ledger").json()

    assert body["status"] == "ERROR"
    assert body["error_code"] == "SnapshotMissingError"
    assert body["buckets"] == []
    assert "Do not use dashboard alpha numbers" in body["operator_message"]


def test_root_dashboard_contains_evidence_ledger_panel() -> None:
    html = TestClient(dashboard.app).get("/").text
    assert 'id="evidence-ledger"' in html
    assert 'id="evidence-ledger-body"' in html
    assert "/api/evidence_ledger" in (Path("src/polybot/dashboard/static/dashboard_v3.js").read_text())


def test_evidence_ledger_endpoint_includes_v02c_forward_observation_bucket(
    monkeypatch,
) -> None:
    """P1 (2026-04-29): the dashboard's /api/evidence_ledger response
    must surface a bucket named ``v02c_forward_observation`` so v0.2c
    can be reviewed through the official decision gate. The bucket's
    alpha_label must NEVER be DECISION_GRADE_ALPHA, even with
    profitable tiny-n metrics."""
    _clear_cache(monkeypatch)

    def fake_compute(*, snapshot_dir: Path, data_dir: Path,
                     quarantine_manifest_path: Path):
        return {
            "snapshot_dir": str(snapshot_dir),
            "data_dir": str(data_dir),
            "manifest_used": str(quarantine_manifest_path),
            "clean_prefix_line_count": 142,
            "raw_mutation_observed": False,
            "raw_mutation_evidence": [],
            "buckets": [
                {
                    "name": "v02c_forward_observation",
                    "alpha_label": "OBSERVATION_ONLY_ALPHA",
                    "final_status": "OBSERVATION_ONLY",
                    "n_resolved": 3,
                    "n_eff": 3.0,
                    "net_pnl": 1.05,
                    "win_rate": 1.0,
                    "cs_lower": -0.5,
                    "cs_upper": 2.0,
                    "invariants_ok": True,
                    "predictions_path": (
                        "data/wave2_shadow_alpha_axis2c_predictions.jsonl"
                    ),
                    "resolutions_path": (
                        "data/wave2_shadow_alpha_axis2c_resolutions.jsonl"
                    ),
                    "warnings": [
                        "v0.2c is a post-hoc DOWN-filtered variant; "
                        "paper-only observation."
                    ],
                },
            ],
        }

    monkeypatch.setattr(dashboard, "compute_evidence_buckets", fake_compute)
    body = TestClient(dashboard.app).get("/api/evidence_ledger").json()
    assert body["status"] == "OK"
    bucket_names = [b["name"] for b in body["buckets"]]
    assert "v02c_forward_observation" in bucket_names
    v02c = next(b for b in body["buckets"]
                if b["name"] == "v02c_forward_observation")
    assert v02c["alpha_label"] != "DECISION_GRADE_ALPHA"
    assert "axis2c" in v02c["predictions_path"]
    assert "axis2c" in v02c["resolutions_path"]
    # decision_grade_alpha_present must be False — observation-only bucket.
    assert body["decision_grade_alpha_present"] is False
    assert body["operator_message"] == "NO_DECISION_GRADE_ALPHA"
