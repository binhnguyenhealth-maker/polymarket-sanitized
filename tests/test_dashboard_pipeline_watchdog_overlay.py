"""Tests for the watchdog overlay on `/api/wave2_pipeline_health`.

Patch surface owned by `Upload/claude_task_watchdog_dashboard_truth_fix_2026-04-28.md`.

Cases:
  1. Component status JSON healthy + watchdog `DUPLICATE_PROCESSES` alert
     → component status is red, blocker mentions watchdog, active_blocker
     no longer says "All systems healthy".
  2. Watchdog says `ORPHAN_DETECTED` → red, blocker mentions ORPHAN_DETECTED.
  3. Watchdog says `alert: true` with state we don't enumerate (e.g. a future
     RAW_MUTATION_CONFIRMED that we already added but want to verify alert
     alone forces red even on unrecognised state) → red.
  4. Watchdog status JSON missing entirely → existing health logic returns
     payload, no watchdog_state field, no crash, watchdog_overlay_applied=False.
  5. Watchdog status JSON malformed (not JSON) → no crash; overlay not applied.
  6. Component with no watchdog alert remains green based on heartbeat alone,
     and carries non-alert overlay fields when payload is parsed.
  7. Watchdog says state=HEALTHY for a component but `alert: false` → unchanged.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import polybot.dashboard.btc5m_dashboard_v2 as dashboard


# ---------------------------------------------------------------------------
# Fixtures (mirror test_dashboard_pipeline_health.py)
# ---------------------------------------------------------------------------

def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _patch_paths(monkeypatch, tmp_path: Path) -> dict[str, Path]:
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
    monkeypatch.setattr(dashboard, "AXIS2B_RESOLVER_STATUS_JSON", paths["axis2b_resolver_status"])
    monkeypatch.setattr(dashboard, "AXIS2_BINANCE_STATUS_JSON", paths["binance_status"])
    monkeypatch.setattr(dashboard, "AXIS2_CLOB_STATUS_JSON", paths["clob_status"])
    monkeypatch.setattr(dashboard, "AXIS2_MERGER_STATUS_JSON", paths["merger_status"])
    monkeypatch.setattr(dashboard, "AXIS2_RUNNER_STATUS_JSON", paths["runner_status"])
    monkeypatch.setattr(dashboard, "AXIS2_RESOLVER_STATUS_JSON", paths["resolver_status"])
    monkeypatch.setattr(dashboard, "AXIS2_PREDICTIONS_JSONL", paths["axis2_pred"])
    monkeypatch.setattr(dashboard, "AXIS2_SOURCE_JSONL", paths["axis2_src"])
    monkeypatch.setattr(dashboard, "AXIS2B_PREDICTIONS_JSONL", paths["axis2b_pred"])
    monkeypatch.setattr(dashboard, "AXIS2B_RUNNER_STATUS_JSON", paths["axis2b_status"])
    # v0.2c additions (2026-04-28): redirect axis2c paths to tmp.
    monkeypatch.setattr(dashboard, "AXIS2C_PREDICTIONS_JSONL", paths["axis2c_pred"])
    monkeypatch.setattr(dashboard, "AXIS2C_RUNNER_STATUS_JSON", paths["axis2c_status"])
    monkeypatch.setattr(dashboard, "AXIS2C_RESOLVER_STATUS_JSON", paths["axis2c_resolver_status"])
    monkeypatch.setattr(dashboard, "WATCHDOG_STATUS_JSON", paths["watchdog_status"])
    monkeypatch.setattr(dashboard, "_route_cache", {})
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


def _seed_fresh(paths: dict[str, Path], now: datetime) -> None:
    fresh = now - timedelta(seconds=10)
    for k, state in [
        ("binance_status", "running"),
        ("clob_status", "running"),
        ("merger_status", "running"),
        ("runner_status", "live_running"),
        ("resolver_status", "ok"),
    ]:
        paths[k].write_text(json.dumps({
            "heartbeat_utc": _iso(fresh),
            "state": state,
        }))


def _write_watchdog(
    path: Path,
    *,
    component: str,
    state: str,
    alert: bool,
    alert_reason: str | None = None,
    pattern_match_count: int | None = None,
    last_action: str | None = None,
    extra_components: dict[str, dict] | None = None,
) -> None:
    """Write a watchdog status JSON with the named component in the given
    overlay state.  Other components default to HEALTHY.
    """
    healthy_default = {
        "alert": False,
        "alert_reason": None,
        "state": "HEALTHY",
        "process_running": True,
        "pattern_match_count": 1,
        "last_action": None,
    }
    procs = {
        "binance_poller": dict(healthy_default),
        "clob_poller": dict(healthy_default),
        "axis2_merger": dict(healthy_default),
        "axis2_runner": dict(healthy_default),
        "axis2_resolver": dict(healthy_default),
        "axis2b_runner": dict(healthy_default),
    }
    procs[component] = {
        "alert": alert,
        "alert_reason": alert_reason,
        "state": state,
        "process_running": False if alert else True,
        "pattern_match_count": pattern_match_count,
        "last_action": last_action,
    }
    if extra_components:
        for name, override in extra_components.items():
            procs.setdefault(name, dict(healthy_default))
            procs[name].update(override)
    path.write_text(json.dumps({
        "schema_version": "v1",
        "heartbeat_utc": _iso(datetime.now(timezone.utc)),
        "processes": procs,
    }))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_overlay_duplicate_processes_forces_red(monkeypatch, tmp_path: Path) -> None:
    """Heartbeat fresh + state running, but watchdog reports
    ``DUPLICATE_PROCESSES`` → component must be red and active_blocker
    must mention the watchdog reason, not say "All systems healthy".
    """
    paths = _patch_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    _write_watchdog(
        paths["watchdog_status"],
        component="axis2_merger",
        state="DUPLICATE_PROCESSES",
        alert=True,
        alert_reason="process_count=4 matches pattern=...",
        pattern_match_count=4,
        last_action="skip_duplicate_processes",
    )

    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    by_name = {c["name"]: c for c in body["components"]}

    merger = by_name["axis2_merger"]
    assert merger["status"] == "red", merger
    assert merger["watchdog_state"] == "DUPLICATE_PROCESSES"
    assert merger["watchdog_alert"] is True
    assert merger["watchdog_pattern_match_count"] == 4
    assert merger["watchdog_last_action"] == "skip_duplicate_processes"
    assert "DUPLICATE_PROCESSES" in (merger["blocker"] or "")
    # Sibling components (whose watchdog overlay is HEALTHY) stay green.
    for n in ("binance_poller", "clob_poller", "axis2_runner", "axis2_resolver"):
        assert by_name[n]["status"] == "green", (n, by_name[n])
        assert by_name[n]["watchdog_state"] == "HEALTHY"
        assert by_name[n]["watchdog_alert"] is False

    # active_blocker MUST surface the watchdog finding.
    assert body["active_blocker"] != "All systems healthy"
    assert "DUPLICATE_PROCESSES" in body["active_blocker"]
    assert body["watchdog_overlay_applied"] is True


def test_overlay_orphan_detected_forces_red(monkeypatch, tmp_path: Path) -> None:
    """`ORPHAN_DETECTED` is in the hard-alert set."""
    paths = _patch_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    paths["axis2b_status"].write_text(json.dumps({
        "heartbeat_utc": _iso(now - timedelta(seconds=10)),
        "state": "live_running",
    }))
    _write_watchdog(
        paths["watchdog_status"],
        component="axis2b_runner",
        state="ORPHAN_DETECTED",
        alert=True,
        alert_reason="orphan_pattern_matches=1; screen session gone",
        pattern_match_count=1,
        last_action="skip_orphan_detected",
    )
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    by_name = {c["name"]: c for c in body["components"]}
    # Dashboard maps watchdog "axis2b_runner" → dashboard component "runner_v02b".
    v02b = by_name["runner_v02b"]
    assert v02b["status"] == "red"
    assert v02b["watchdog_state"] == "ORPHAN_DETECTED"
    assert "ORPHAN_DETECTED" in (v02b["blocker"] or "")
    assert "ORPHAN_DETECTED" in body["active_blocker"]


def test_overlay_alert_true_with_unfamiliar_state_still_red(monkeypatch, tmp_path: Path) -> None:
    """``alert=True`` alone is enough to force red even if we don't enumerate
    the state name in `_WATCHDOG_HARD_ALERT_STATES`.  Defensive: future
    watchdog verdicts shouldn't silently slip through.
    """
    paths = _patch_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    _write_watchdog(
        paths["watchdog_status"],
        component="binance_poller",
        state="FUTURE_NEW_VERDICT",
        alert=True,
        alert_reason="some new safety net fired",
    )
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    by_name = {c["name"]: c for c in body["components"]}
    assert by_name["binance_poller"]["status"] == "red"
    assert by_name["binance_poller"]["watchdog_state"] == "FUTURE_NEW_VERDICT"
    assert by_name["binance_poller"]["watchdog_alert"] is True
    assert "FUTURE_NEW_VERDICT" in body["active_blocker"]


def test_overlay_missing_watchdog_json_does_not_crash(monkeypatch, tmp_path: Path) -> None:
    """When the watchdog status JSON is absent, the existing health
    payload still returns; components do NOT carry watchdog_state fields;
    `watchdog_overlay_applied` is False.
    """
    paths = _patch_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    # Do NOT write paths["watchdog_status"].
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    assert body["watchdog_overlay_applied"] is False
    for c in body["components"]:
        assert "watchdog_state" not in c
        assert "watchdog_alert" not in c
    # Without overlay and with all heartbeats fresh, system is healthy.
    assert body["active_blocker"] == "All systems healthy"


def test_overlay_malformed_watchdog_json_does_not_crash(monkeypatch, tmp_path: Path) -> None:
    """Watchdog JSON is unparseable → treat as missing, no crash."""
    paths = _patch_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    paths["watchdog_status"].write_text("not even close to json {{{")
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    assert body["watchdog_overlay_applied"] is False
    for c in body["components"]:
        assert "watchdog_state" not in c


def test_overlay_no_alert_keeps_green(monkeypatch, tmp_path: Path) -> None:
    """Watchdog says HEALTHY for every component → status stays green
    based on heartbeat, but the overlay fields ARE present (operator
    can see watchdog agrees)."""
    paths = _patch_paths(monkeypatch, tmp_path)
    # The default ps_snapshot stub does not include the watchdog process,
    # so its component would default to red on process_running=False.  Add
    # a watchdog ps line so the watchdog component goes green based on its
    # own (fresh) status JSON heartbeat.  This isolates the test to the
    # five always-present components plus a healthy watchdog.
    monkeypatch.setattr(
        dashboard, "_ps_snapshot",
        lambda: [
            (1001, "wave2_axis2_binance_poller --foo"),
            (1002, "wave2_axis2_clob_poller --foo"),
            (1003, "wave2_axis2_merger --foo"),
            (1004, "wave2_shadow_alpha_axis2 --foo"),
            (1005, "wave2_axis2_resolver --foo"),
            (1099, "wave2_shadow_alpha_watchdog --foo"),
        ],
    )
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    _write_watchdog(
        paths["watchdog_status"],
        component="axis2_merger",
        state="HEALTHY",
        alert=False,
    )
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    by_name = {c["name"]: c for c in body["components"]}
    for n in (
        "binance_poller", "clob_poller", "axis2_merger",
        "axis2_runner", "axis2_resolver",
    ):
        c = by_name[n]
        assert c["status"] == "green", (n, c)
        assert c["watchdog_state"] == "HEALTHY"
        assert c["watchdog_alert"] is False
    assert body["active_blocker"] == "All systems healthy"
    assert body["watchdog_overlay_applied"] is True


def test_overlay_priority_over_heartbeat_yellow(monkeypatch, tmp_path: Path) -> None:
    """Heartbeat is mildly stale (would be yellow), watchdog says red →
    component is red and the blocker text mentions the watchdog reason,
    not the heartbeat age.
    """
    paths = _patch_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    # Bump runner heartbeat into yellow band (~ 200s old, between 60s green
    # and 600s red for the runner thresholds).
    paths["runner_status"].write_text(json.dumps({
        "heartbeat_utc": _iso(now - timedelta(seconds=200)),
        "state": "live_running",
    }))
    _write_watchdog(
        paths["watchdog_status"],
        component="axis2_runner",
        state="DUPLICATE_PROCESSES",
        alert=True,
        alert_reason="process_count=2 matches pattern=...",
        pattern_match_count=2,
    )
    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    by_name = {c["name"]: c for c in body["components"]}
    runner = by_name["axis2_runner"]
    assert runner["status"] == "red"
    assert "DUPLICATE_PROCESSES" in (runner["blocker"] or "")
    # Heartbeat-based "yellow" wording should NOT be the blocker.
    assert "yellow (age" not in (runner["blocker"] or "")


# ---------------------------------------------------------------------------
# disabled_monitors / paused-badge tests (P0-B 2026-04-28)
# ---------------------------------------------------------------------------


def _write_watchdog_with_disabled(
    path: Path, *, disabled: list[str]
) -> None:
    """Write a watchdog status JSON whose `disabled_monitors` field lists
    the given monitor names.  Every other monitor is HEALTHY.  Used to
    simulate the operator-paused state."""
    healthy_default = {
        "alert": False,
        "alert_reason": None,
        "state": "HEALTHY",
        "process_running": True,
        "pattern_match_count": 1,
        "last_action": None,
    }
    procs = {
        "binance_poller": dict(healthy_default),
        "clob_poller": dict(healthy_default),
        "axis2_merger": dict(healthy_default),
        "axis2_runner": dict(healthy_default),
        "axis2_resolver": dict(healthy_default),
    }
    path.write_text(json.dumps({
        "schema_version": "v1",
        "heartbeat_utc": _iso(datetime.now(timezone.utc)),
        "processes": procs,
        "disabled_monitors": disabled,
    }))


def test_disabled_monitors_surface_in_pipeline_health_payload(
    monkeypatch, tmp_path: Path
) -> None:
    """When the watchdog status JSON carries `disabled_monitors`, the
    pipeline-health payload must echo it at top-level so dashboard JS
    can render a paused indicator."""
    paths = _patch_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    _write_watchdog_with_disabled(
        paths["watchdog_status"], disabled=["axis2b_runner"]
    )

    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    assert body.get("disabled_monitors") == ["axis2b_runner"]


def test_paused_v02b_renders_as_gray_paused_component(
    monkeypatch, tmp_path: Path
) -> None:
    """When watchdog disables axis2b_runner AND the v0.2b status JSON is
    absent, the dashboard MUST render a v02b component with status=gray
    and state=paused (so the operator sees "paused" instead of just
    "missing").  Per handoff §5 P0-B: do not show red as if broken.

    Pre-fix behavior: v02b component was simply omitted (acceptable per
    spec, but worse UX than an explicit 'paused' badge)."""
    paths = _patch_paths(monkeypatch, tmp_path)
    # Include the watchdog process so the watchdog component itself does
    # not flap to red and dominate `active_blocker`.
    monkeypatch.setattr(
        dashboard, "_ps_snapshot",
        lambda: [
            (1001, "wave2_axis2_binance_poller --foo"),
            (1002, "wave2_axis2_clob_poller --foo"),
            (1003, "wave2_axis2_merger --foo"),
            (1004, "wave2_shadow_alpha_axis2 --foo"),
            (1005, "wave2_axis2_resolver --foo"),
            (1099, "wave2_shadow_alpha_watchdog --foo"),
        ],
    )
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    # NO axis2b status JSON file — but watchdog says it's disabled.
    assert not paths["axis2b_status"].exists()
    _write_watchdog_with_disabled(
        paths["watchdog_status"], disabled=["axis2b_runner"]
    )

    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    by_name = {c["name"]: c for c in body["components"]}
    assert "runner_v02b" in by_name, (
        "expected paused v0.2b badge component; got "
        f"{sorted(by_name)}"
    )
    v02b = by_name["runner_v02b"]
    assert v02b["status"] == "gray", (
        f"paused v0.2b should render gray, got {v02b['status']}"
    )
    assert v02b["state"] == "paused", (
        f"paused v0.2b state should be 'paused', got {v02b['state']}"
    )
    # active_blocker must NOT escalate to a red blocker for the paused
    # component.  All other components are healthy, so:
    assert body["active_blocker"] == "All systems healthy"


def test_disabled_v02b_does_not_force_red_when_status_present(
    monkeypatch, tmp_path: Path
) -> None:
    """If the v0.2b status JSON happens to exist (e.g., operator just
    paused, hasn't moved files yet), and watchdog says axis2b is
    disabled, the v02b component still appears — but it must NOT be
    rendered red.  Show its actual heartbeat-based status, suffixed
    with a `paused=true` flag the dashboard JS can use to overlay."""
    paths = _patch_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    # v0.2b status JSON present and fresh.
    paths["axis2b_status"].write_text(json.dumps({
        "heartbeat_utc": _iso(now - timedelta(seconds=10)),
        "state": "live_running",
    }))
    _write_watchdog_with_disabled(
        paths["watchdog_status"], disabled=["axis2b_runner"]
    )

    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    by_name = {c["name"]: c for c in body["components"]}
    assert "runner_v02b" in by_name
    v02b = by_name["runner_v02b"]
    # Must NOT be red — operator paused != broken.
    assert v02b["status"] != "red", (
        f"paused v0.2b must not be red; got status={v02b['status']} "
        f"state={v02b['state']}"
    )
    # Must carry a paused flag so dashboard JS can render a "PAUSED" badge.
    assert v02b.get("paused") is True


def test_no_disabled_monitors_means_no_paused_badge(
    monkeypatch, tmp_path: Path
) -> None:
    """If watchdog status JSON has no disabled_monitors (or empty), no
    paused v0.2b component is invented when status JSON is absent.
    This is the existing 'omit' behavior — preserved."""
    paths = _patch_paths(monkeypatch, tmp_path)
    now = datetime.now(timezone.utc)
    _seed_fresh(paths, now)
    _write_watchdog_with_disabled(paths["watchdog_status"], disabled=[])

    body = TestClient(dashboard.app).get("/api/wave2_pipeline_health").json()
    names = {c["name"] for c in body["components"]}
    assert "runner_v02b" not in names
    assert body.get("disabled_monitors") == []
