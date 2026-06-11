"""Tests for /api/wave2_pipeline_health.

Covers the seven cases listed in
`Upload/claude_task_dashboard_health_panel_2026-04-26.md`:

  1. Happy path — all status JSONs fresh → every component green.
  2. Stale Binance poller → only that component is red.
  3. Contaminated state (state="blocked_invariant_X") → red regardless of HB.
  4. Missing v0.2b status JSON → no v0.2b component, v02b_present == false.
  5. Watchdog status JSON present → watchdog component appears.
  6. rows/hour calculation — fixture file with 12 rows in last hour returns 12.
  7. TTL cache — second call within 30 s does not rescan an unchanged file.

Tests use `tmp_path` + monkeypatch on the new path constants only. No real
data/ files are read or modified. All process probes are stubbed via
`_ps_snapshot`.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import polybot.dashboard.btc5m_dashboard_v2 as dashboard


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _patch_pipeline_paths(
    monkeypatch, tmp_path: Path
) -> dict[str, Path]:
    """Repoint every path constant the pipeline-health builder reads at
    `tmp_path`. Returns a dict of named Path objects for fixture writes.
    """
    paths = {
        "binance_status": tmp_path / "binance_status.json",
        "clob_status": tmp_path / "clob_status.json",
        "merger_status": tmp_path / "merger_status.json",
        "runner_status": tmp_path / "axis2_runner_status.json",
        "resolver_status": tmp_path / "axis2_resolver_status.json",
        "axis2_pred": tmp_path / "axis2_predictions.jsonl",
        "axis2_src": tmp_path / "axis2_source.jsonl",
        "axis2b_pred": tmp_path / "axis2b_predictions.jsonl",
        "axis2b_status": tmp_path / "axis2b_status.json",
        "axis2b_resolver_status": tmp_path / "axis2b_resolver_status.json",
        "axis2c_pred": tmp_path / "axis2c_predictions.jsonl",
        "axis2c_status": tmp_path / "axis2c_status.json",
        "axis2c_resolver_status": tmp_path / "axis2c_resolver_status.json",
        "watchdog_status": tmp_path / "watchdog_status.json",
    }
    monkeypatch.setattr(
        dashboard, "AXIS2_BINANCE_STATUS_JSON", paths["binance_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2B_RESOLVER_STATUS_JSON", paths["axis2b_resolver_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_CLOB_STATUS_JSON", paths["clob_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_MERGER_STATUS_JSON", paths["merger_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_RUNNER_STATUS_JSON", paths["runner_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_RESOLVER_STATUS_JSON", paths["resolver_status"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_PREDICTIONS_JSONL", paths["axis2_pred"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2_SOURCE_JSONL", paths["axis2_src"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2B_PREDICTIONS_JSONL", paths["axis2b_pred"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2B_RUNNER_STATUS_JSON", paths["axis2b_status"]
    )
    # v0.2c additions (2026-04-28): redirect axis2c path constants to
    # tmp so the dashboard's v02c-presence check (status JSON exists OR
    # process running) sees a clean slate rather than the production
    # axis2c files when v0.2c is launched on the developer's machine.
    monkeypatch.setattr(
        dashboard, "AXIS2C_PREDICTIONS_JSONL", paths["axis2c_pred"]
    )
    monkeypatch.setattr(
        dashboard, "AXIS2C_RUNNER_STATUS_JSON", paths["axis2c_status"]
    )
    monkeypatch.setattr(
        dashboard,
        "AXIS2C_RESOLVER_STATUS_JSON",
        paths["axis2c_resolver_status"],
    )
    monkeypatch.setattr(
        dashboard, "WATCHDOG_STATUS_JSON", paths["watchdog_status"]
    )
    # Reset the route cache on every test so TTL hits don't bleed across
    # runs — except the explicit TTL test reaches in directly.
    monkeypatch.setattr(dashboard, "_route_cache", {})
    # Default: report every component process as running so heartbeat
    # alone drives status. Tests that depend on process_running stub
    # this differently.
    monkeypatch.setattr(
        dashboard, "_ps_snapshot",
        lambda: [
            (1001, "wave2_axis2_binance_poller --foo"),
            (1002, "wave2_axis2_clob_poller --foo"),
            (1003, "wave2_axis2_merger --foo"),
            (1004, "wave2_shadow_alpha_axis2 --foo"),
            (1005, "wave2_axis2_resolver --foo"),
        ],
    )
    return paths


def _write_status(path: Path, *, hb: datetime, state: str = "running",
                   extra: dict | None = None) -> None:
    body = {"heartbeat_utc": _iso(hb), "state": state}
    if extra:
        body.update(extra)
    path.write_text(json.dumps(body))


def _seed_fresh_components(paths: dict[str, Path], now: datetime) -> None:
    """Write fresh, healthy heartbeat JSONs into every component path."""
    fresh = now - timedelta(seconds=10)
    _write_status(paths["binance_status"], hb=fresh, state="running")
    _write_status(paths["clob_status"], hb=fresh, state="running")
    _write_status(paths["merger_status"], hb=fresh, state="running")
    _write_status(paths["runner_status"], hb=fresh, state="live_running")
    _write_status(paths["resolver_status"], hb=fresh, state="ok")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_pipeline_health_happy_path_all_green(monkeypatch, tmp_path: Path) -> None:
    """All status JSONs present and fresh → every component is green."""
    paths = _patch_pipeline_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh_components(paths, now)
    # No v0.2b, no watchdog: those components must be omitted.
    client = TestClient(dashboard.app)
    r = client.get("/api/wave2_pipeline_health")
    assert r.status_code == 200
    body = r.json()
    assert body["schema_version"] == "v1"
    names = {c["name"] for c in body["components"]}
    # The 5 always-present components.
    assert names == {
        "binance_poller", "clob_poller", "axis2_merger",
        "axis2_runner", "axis2_resolver",
    }
    for c in body["components"]:
        assert c["status"] == "green", (
            f"{c['name']} expected green, got {c['status']} (state={c['state']}, "
            f"age={c['heartbeat_age_s']}, blocker={c['blocker']})"
        )
        assert c["blocker"] is None
    assert body["active_blocker"] == "All systems healthy"
    assert body["v02b_present"] is False
    assert body["watchdog_present"] is False


def test_pipeline_health_stale_binance_only_red(monkeypatch, tmp_path: Path) -> None:
    """A single stale Binance heartbeat flags only that component red."""
    paths = _patch_pipeline_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh_components(paths, now)
    # Override Binance to a 600 s stale heartbeat (well beyond yellow=300 s).
    stale = now - timedelta(seconds=600)
    _write_status(paths["binance_status"], hb=stale, state="running")
    client = TestClient(dashboard.app)
    body = client.get("/api/wave2_pipeline_health").json()
    by_name = {c["name"]: c for c in body["components"]}
    assert by_name["binance_poller"]["status"] == "red"
    assert by_name["binance_poller"]["blocker"]
    assert "Binance poller" in by_name["binance_poller"]["blocker"]
    # Other components remain green.
    for n in ("clob_poller", "axis2_merger", "axis2_runner", "axis2_resolver"):
        assert by_name[n]["status"] == "green", (
            f"{n} flipped color: status={by_name[n]['status']}"
        )
    # active_blocker reflects the Binance failure.
    assert "Binance poller" in body["active_blocker"]


def test_pipeline_health_contaminated_state_is_red(monkeypatch, tmp_path: Path) -> None:
    """state='blocked_invariant_X' → red regardless of fresh heartbeat."""
    paths = _patch_pipeline_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh_components(paths, now)
    fresh = now - timedelta(seconds=10)
    # Fresh heartbeat but contaminated state.
    _write_status(
        paths["runner_status"], hb=fresh,
        state="blocked_invariant_E9_row_provenance",
    )
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    by_name = {c["name"]: c for c in body["components"]}
    runner = by_name["axis2_runner"]
    assert runner["status"] == "red"
    assert runner["heartbeat_age_s"] is not None
    assert runner["heartbeat_age_s"] < dashboard.PIPELINE_HEALTH_RUNNER_GREEN_S
    assert "blocked_invariant" in (runner["blocker"] or "")


def test_pipeline_health_missing_v02b_status(monkeypatch, tmp_path: Path) -> None:
    """v0.2b status JSON absent → v02b_present=false and component omitted."""
    paths = _patch_pipeline_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh_components(paths, now)
    # Explicitly: no v0.2b status JSON, no v0.2b runner process.
    assert not paths["axis2b_status"].exists()
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    names = {c["name"] for c in body["components"]}
    assert "runner_v02b" not in names
    assert body["v02b_present"] is False
    assert body["data_flow"]["predictions_per_hour_v02b"] is None
    assert body["data_flow"]["last_prediction_age_s_v02b"] is None


def test_pipeline_health_watchdog_present(monkeypatch, tmp_path: Path) -> None:
    """Watchdog status JSON present → watchdog_present=true and component appears."""
    paths = _patch_pipeline_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh_components(paths, now)
    # Add a fresh watchdog status JSON.
    _write_status(
        paths["watchdog_status"],
        hb=now - timedelta(seconds=30),
        state="ok",
        extra={"last_action": "no-op"},
    )
    # Override ps_snapshot to include the watchdog process so it shows
    # process_running=True (and thus green when fresh).
    monkeypatch.setattr(
        dashboard, "_ps_snapshot",
        lambda: [
            (1001, "wave2_axis2_binance_poller --foo"),
            (1002, "wave2_axis2_clob_poller --foo"),
            (1003, "wave2_axis2_merger --foo"),
            (1004, "wave2_shadow_alpha_axis2 --foo"),
            (1005, "wave2_axis2_resolver --foo"),
            (1006, "wave2_shadow_alpha_watchdog --foo"),
        ],
    )
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    assert body["watchdog_present"] is True
    by_name = {c["name"]: c for c in body["components"]}
    assert "watchdog" in by_name
    wd = by_name["watchdog"]
    # Heartbeat is 30 s old → watchdog green threshold is 120 s.
    assert wd["status"] == "green"
    assert wd["state"] == "ok"


def test_pipeline_health_watchdog_status_present_but_process_down(
    monkeypatch, tmp_path: Path
) -> None:
    """Watchdog status JSON present but process not in ps → component
    surfaces (watchdog_present=true) and is red."""
    paths = _patch_pipeline_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh_components(paths, now)
    _write_status(
        paths["watchdog_status"],
        hb=now - timedelta(seconds=30),
        state="ok",
    )
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    assert body["watchdog_present"] is True
    by_name = {c["name"]: c for c in body["components"]}
    wd = by_name["watchdog"]
    # process_running is false because no watchdog process in the default
    # ps stub list.
    assert wd["process_running"] is False
    assert wd["status"] == "red"
    assert "Watchdog" in (wd["blocker"] or "")


def test_pipeline_health_rows_per_hour_math(monkeypatch, tmp_path: Path) -> None:
    """A fixture predictions JSONL with 12 rows in the last hour and 5
    older rows → source_rows_per_hour reported as 12."""
    paths = _patch_pipeline_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh_components(paths, now)
    # Recent rows: 12 within last hour (10 minutes ago).
    recent_iso = _iso(now - timedelta(minutes=10))
    old_iso = _iso(now - timedelta(hours=2))
    rows: list[dict] = []
    for i in range(5):
        rows.append({"market_id": f"old{i}", "logged_at_utc": old_iso})
    for i in range(12):
        rows.append({"market_id": f"new{i}", "logged_at_utc": recent_iso})
    with paths["axis2_src"].open("w") as f:
        for r in rows:
            f.write(json.dumps(r))
            f.write("\n")
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    df = body["data_flow"]
    assert df["source_rows_per_hour"] == 12.0, (
        f"expected 12 source rows/hour, got {df['source_rows_per_hour']}"
    )
    # last_source_row_age_s should be ~600 s (10 min).
    assert df["last_source_row_age_s"] is not None
    assert 0 < df["last_source_row_age_s"] < 7200


def test_pipeline_health_ttl_cache_skips_rescan(monkeypatch, tmp_path: Path) -> None:
    """Second call within TTL window returns cached payload — verified via
    a wrapped getmtime probe so we can assert the inner counter does not
    re-fire on the second hit.

    The dashboard caches the full payload at PIPELINE_HEALTH_PAYLOAD_TTL_S
    AND caches the rows-per-hour computation for PIPELINE_HEALTH_RPH_TTL_S.
    Either layer alone suffices to skip the inner read; we assert on the
    payload-level cache via an identity check.
    """
    paths = _patch_pipeline_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh_components(paths, now)
    # Seed source file so RPH path executes at least once.
    paths["axis2_src"].write_text(json.dumps({
        "market_id": "x", "logged_at_utc": _iso(now - timedelta(minutes=1))
    }) + "\n")

    # Patch _build_pipeline_health_payload to count how many times the
    # outer builder runs. With TTL caching the second client call should
    # NOT fire the builder again.
    counter = {"n": 0}
    real_builder = dashboard._build_pipeline_health_payload

    def _spy_builder() -> dict:
        counter["n"] += 1
        return real_builder()

    monkeypatch.setattr(
        dashboard, "_build_pipeline_health_payload", _spy_builder
    )
    # Fresh cache.
    monkeypatch.setattr(dashboard, "_route_cache", {})
    client = TestClient(dashboard.app)
    r1 = client.get("/api/wave2_pipeline_health")
    r2 = client.get("/api/wave2_pipeline_health")
    assert r1.status_code == 200 and r2.status_code == 200
    # Builder fires only once thanks to PIPELINE_HEALTH_PAYLOAD_TTL_S cache.
    assert counter["n"] == 1, (
        f"TTL cache regression: builder ran {counter['n']} times, expected 1"
    )
    # And the body is identical.
    assert r1.json()["now_ms"] == r2.json()["now_ms"]
