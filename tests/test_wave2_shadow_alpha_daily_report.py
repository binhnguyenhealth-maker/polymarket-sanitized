"""Tests for `scripts/wave2_shadow_alpha_daily_report.py`.

Coverage requirements (from
`Upload/claude_task_daily_alpha_report_2026-04-26.md`, "Tests" section):

  1. Happy path with v0.2 only
  2. Delta vs prior day
  3. No prior state — first run
  4. Both variants present
  5. InvariantError handling (exit code 3, error block in report)
  6. Idempotent — same-date reruns produce byte-identical output
     (modulo `Generated:` timestamp, which we mock to a constant)
  7. State history cap — 30 entries max
  8. Missing watchdog status — process-health falls back to per-component
  9. Dry-run — does not write anything

Each test runs against a `tmp_path` data root populated with synthetic
JSONL fixtures and a mocked `_now_utc()` so wall-clock has no effect.
No real `data/` files are read.

Total runtime budget: <10s.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

# Make the script importable. The script lives under `scripts/` (not a
# package), so we add it to sys.path explicitly here.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
sys.path.insert(0, str(_REPO_ROOT / "src"))

import wave2_shadow_alpha_daily_report as DR  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
T_LIVE_CUTOFF = "2026-04-24T09:58:16Z"
PREREG_BLOB = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
CONFIG_HASH = "fixtureconfig0001"
PRODUCER_HASH = "fixtureproducer01"


def _src_row(
    market_id: str,
    window_start_utc: str,
    *,
    slug_template: str = "btc-updown-5m-",
) -> dict:
    return {
        "market_id": market_id,
        "market_window_start_utc": window_start_utc,
        "source_slug": f"{slug_template}{market_id}",
        "source_origin": "forward",
        "source_type": "direct_poll",
        "source_committed_at_utc": window_start_utc,
        "logged_at_utc": window_start_utc,
    }


def _pred_row(
    market_id: str,
    window_start_utc: str,
    pred_time_utc: str,
    side: str,
    entry_price: float,
    *,
    config_hash: str = CONFIG_HASH,
    blob: str = PREREG_BLOB,
) -> dict:
    return {
        "market_id": market_id,
        "market_window_start_utc": window_start_utc,
        "prediction_time_utc": pred_time_utc,
        "predicted_side": side,
        "entry_price": entry_price,
        "fee_rate": 0.02,
        "notional_usd": 10.0,
        "source_slug": f"btc-updown-5m-{market_id}",
        "source_origin": "forward",
        "source_type": "direct_poll",
        "source_committed_at_utc": pred_time_utc,
        "config_hash": config_hash,
        "prereg_git_blob_sha": blob,
        "prereg_commit_sha": "00ff00ff00ff",
        "producer_config_hash": PRODUCER_HASH,
        "producer_version": "axis2-merger-0.2.0",
        "signal_inputs_hash": "sigfixture0001",
        "signal_name": "momentum_30s",
        "logged_at_utc": pred_time_utc,
        "t_live_cutoff_utc": T_LIVE_CUTOFF,
        "binance_poll_lag_ms_at_t": 200,
        "binance_poll_lag_ms_at_t_plus_30s": 250,
        "clob_poll_lag_ms_at_t_plus_30s": 800,
        "clob_source_up": "rest_book",
        "clob_source_down": "rest_book",
        "binance_mid_at_t": 70000.0,
        "binance_mid_at_t_plus_30s": 70100.0,
    }


def _res_row(
    market_id: str,
    outcome: int,
    resolution_utc: str,
    *,
    source: str = "binance_candle_close",
    window_close: str | None = None,
) -> dict:
    dt = datetime.fromisoformat(resolution_utc.replace("Z", "+00:00"))
    return {
        "market_id": market_id,
        "resolution_source": source,
        "resolution_ts_ms": int(dt.timestamp() * 1000),
        "resolution_ts_utc": resolution_utc,
        "resolved_outcome": outcome,
        "resolver_commit_sha": "fixturesha",
        "resolver_version": "0.2.0",
        "window_close_expected_utc": window_close or resolution_utc,
        "written_at_utc": resolution_utc,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _seed_axis2(
    data_dir: Path,
    *,
    window_minute_start: int = 30,
    n_resolved: int = 4,
    win_count: int | None = None,
) -> dict[str, Path]:
    """Seed axis-2 forward fixtures: `n_resolved` true_forward trades.

    Trades alternate UP/DOWN to keep PnL math simple. Wins/losses can be
    controlled via `win_count` (defaults to alternating).
    """
    src_path = data_dir / "wave2_shadow_alpha_axis2_source.jsonl"
    pred_path = data_dir / "wave2_shadow_alpha_axis2_predictions.jsonl"
    res_path = data_dir / "wave2_shadow_alpha_axis2_resolutions.jsonl"

    sources: list[dict] = []
    preds: list[dict] = []
    resols: list[dict] = []
    base_hour = 12
    base_day = "2026-04-26"
    for i in range(n_resolved):
        minute = window_minute_start + i * 5
        # Anchor the window inside `base_day` regardless of i.
        ws = f"{base_day}T{base_hour:02d}:{minute:02d}:00+00:00"
        wc = f"{base_day}T{base_hour:02d}:{minute + 5:02d}:00+00:00"
        pred_t = f"{base_day}T{base_hour:02d}:{minute:02d}:30+00:00"
        mid = f"f{i:04d}"
        side = "UP" if i % 2 == 0 else "DOWN"
        # Outcome depends on winning slot
        if win_count is None:
            outcome = 1 if (i % 2 == 0) else 0  # UP wins, DOWN wins -> alternating
        else:
            outcome = (1 if i < win_count else 0) if side == "UP" else (
                0 if i < win_count else 1
            )
        sources.append(_src_row(mid, ws))
        preds.append(_pred_row(mid, ws, pred_t, side, 0.5))
        resols.append(_res_row(mid, outcome, wc, window_close=wc))
    _write_jsonl(src_path, sources)
    _write_jsonl(pred_path, preds)
    _write_jsonl(res_path, resols)
    return {
        "source": src_path,
        "predictions": pred_path,
        "resolutions": res_path,
    }


def _seed_axis2b(
    data_dir: Path,
    *,
    n_resolved: int = 2,
) -> dict[str, Path]:
    """Seed axis-2b fixtures (predictions/resolutions only; the v0.2b
    runner shares the v0.2 source stream).
    """
    pred_path = data_dir / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    res_path = data_dir / "wave2_shadow_alpha_axis2b_resolutions.jsonl"
    src_path = data_dir / "wave2_shadow_alpha_axis2_source.jsonl"
    sources: list[dict] = []
    preds: list[dict] = []
    resols: list[dict] = []
    base_day = "2026-04-26"
    base_hour = 14
    for i in range(n_resolved):
        minute = 0 + i * 5
        ws = f"{base_day}T{base_hour:02d}:{minute:02d}:00+00:00"
        wc = f"{base_day}T{base_hour:02d}:{minute + 5:02d}:00+00:00"
        pred_t = f"{base_day}T{base_hour:02d}:{minute:02d}:30+00:00"
        mid = f"b{i:04d}"
        sources.append(_src_row(mid, ws))
        preds.append(_pred_row(mid, ws, pred_t, "UP", 0.5))
        resols.append(_res_row(mid, 1, wc, window_close=wc))
    # Append (don't overwrite) the source file if it already has axis2 rows.
    if src_path.exists():
        existing = src_path.read_text()
    else:
        existing = ""
    src_path.write_text(existing + "".join(json.dumps(r) + "\n" for r in sources))
    _write_jsonl(pred_path, preds)
    _write_jsonl(res_path, resols)
    return {
        "predictions": pred_path,
        "resolutions": res_path,
        "source": src_path,
    }


def _frozen_now() -> datetime:
    return datetime(2026, 4, 26, 18, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def freeze_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub `_now_utc()` so tests are deterministic."""
    monkeypatch.setattr(DR, "_now_utc", _frozen_now)


@pytest.fixture
def repointed_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Repoint VARIANT_PATHS at fixture files inside tmp_path."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    new_paths = {
        "axis2": (
            str(data_dir / "wave2_shadow_alpha_axis2_predictions.jsonl"),
            str(data_dir / "wave2_shadow_alpha_axis2_resolutions.jsonl"),
            str(data_dir / "wave2_shadow_alpha_axis2_source.jsonl"),
            "v0.2 baseline",
        ),
        "axis2b": (
            str(data_dir / "wave2_shadow_alpha_axis2b_predictions.jsonl"),
            str(data_dir / "wave2_shadow_alpha_axis2b_resolutions.jsonl"),
            str(data_dir / "wave2_shadow_alpha_axis2_source.jsonl"),
            "v0.2b conviction filter",
        ),
    }
    monkeypatch.setattr(DR, "VARIANT_PATHS", new_paths)
    # Repoint per-component status fallback list under tmp_path.
    new_components = [
        (name, str(data_dir / Path(p).name), s, t)
        for name, p, s, t in DR.COMPONENT_FALLBACK
    ]
    monkeypatch.setattr(DR, "COMPONENT_FALLBACK", new_components)
    return data_dir


def _run_main(
    tmp_path: Path,
    repointed_paths: Path,
    *,
    extra_args: list[str] | None = None,
    state_path: Path | None = None,
) -> tuple[int, Path, Path]:
    out_dir = tmp_path / "Upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    state = state_path or (tmp_path / "data" / "wave2_shadow_alpha_daily_state.json")
    watchdog = tmp_path / "data" / "wave2_shadow_alpha_watchdog_status.json"
    # Default drift report path is a tmp path that does NOT exist, so the
    # existing pre-hardening tests keep seeing "audit pending" unless they
    # explicitly override it.  Drift-verdict tests pass their own.
    default_drift = tmp_path / "drift_missing.md"
    args = [
        "--out-dir",
        str(out_dir),
        "--state-path",
        str(state),
        "--watchdog-status",
        str(watchdog),
        "--drift-report-path",
        str(default_drift),
    ]
    if extra_args:
        args.extend(extra_args)
    rc = DR.main(args)
    return rc, out_dir, state


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_happy_path_v02_only(tmp_path: Path, repointed_paths: Path) -> None:
    """1. Happy path with v0.2 only — produces report with expected metrics."""
    _seed_axis2(repointed_paths, n_resolved=3)
    rc, out_dir, _ = _run_main(tmp_path, repointed_paths)
    assert rc == 0
    report = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    assert "# Wave 2 Shadow Alpha — Daily Report 2026-04-26" in report
    assert "## 2. v0.2 baseline" in report
    assert "## 3. v0.2b conviction filter" in report
    assert "(no v0.2b data yet" in report
    assert "n total" in report
    assert "win rate" in report


def test_delta_vs_prior_day(tmp_path: Path, repointed_paths: Path) -> None:
    """2. Delta column shows correct +N when prior-day state exists."""
    _seed_axis2(repointed_paths, n_resolved=4)
    state_path = tmp_path / "data" / "wave2_shadow_alpha_daily_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    yest_snapshot = {
        "n_total": 1,
        "n_resolved": 1,
        "n_open": 0,
        "wins": 1,
        "losses": 0,
        "win_rate": 1.0,
        "net_pnl": 4.80,
        "avg_net_per_trade": 4.80,
        "max_drawdown": 0.0,
        "n_eff": 1.0,
        "true_forward_share": 1.0,
        "invariant_failures": 0,
        "status": "OBSERVATION_ONLY",
    }
    state_path.write_text(
        json.dumps(
            {
                "schema_version": "v1",
                "history": [{"date": "2026-04-25", "axis2": yest_snapshot, "axis2b": None}],
            }
        )
    )
    rc, out_dir, _ = _run_main(tmp_path, repointed_paths, state_path=state_path)
    assert rc == 0
    report = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    # Delta `+3` should appear (4 total today vs 1 yesterday).
    assert "| n total | 4 | 1 | +3 |" in report


def test_no_prior_state(tmp_path: Path, repointed_paths: Path) -> None:
    """3. First-ever run leaves delta column blank, state file gets one entry."""
    _seed_axis2(repointed_paths, n_resolved=2)
    rc, out_dir, state_path = _run_main(tmp_path, repointed_paths)
    assert rc == 0
    report = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    # Delta column is blank when no prior history exists.
    assert "| n total | 2 |  |  |" in report
    state = json.loads(state_path.read_text())
    assert len(state["history"]) == 1
    assert state["history"][0]["date"] == "2026-04-26"
    assert state["history"][0]["axis2"]["n_total"] == 2


def test_both_variants_present(tmp_path: Path, repointed_paths: Path) -> None:
    """4. Both variants — report shows both blocks with metrics."""
    _seed_axis2(repointed_paths, n_resolved=3)
    _seed_axis2b(repointed_paths, n_resolved=2)
    rc, out_dir, state_path = _run_main(tmp_path, repointed_paths)
    assert rc == 0
    report = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    assert "## 2. v0.2 baseline" in report
    assert "## 3. v0.2b conviction filter" in report
    assert "(no v0.2b data yet" not in report
    state = json.loads(state_path.read_text())
    today_entry = state["history"][0]
    assert today_entry["axis2"] is not None and today_entry["axis2"]["n_resolved"] == 3
    assert today_entry["axis2b"] is not None and today_entry["axis2b"]["n_resolved"] == 2


def test_invariant_error_handling(
    tmp_path: Path, repointed_paths: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5. InvariantError surfaces in the report and exits with code 3."""
    _seed_axis2(repointed_paths, n_resolved=1)

    from polybot.research.shadow_alpha_eval_v0_2 import InvariantError

    def raise_invariant(*_a: Any, **_k: Any) -> dict:
        raise InvariantError(
            "blocked_archive_path: predictions_path resolves under "
            "'replay_archives/'."
        )

    monkeypatch.setattr(
        "polybot.research.shadow_alpha_eval_v0_2.run_evaluation",
        raise_invariant,
    )
    rc, out_dir, _ = _run_main(tmp_path, repointed_paths)
    assert rc == 3
    report = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    assert "InvariantError" in report
    assert "blocked_archive_path" in report


def test_idempotent_same_day(tmp_path: Path, repointed_paths: Path) -> None:
    """6. Re-run on same day -> byte-identical output (Generated stamp is
    deterministic because `_now_utc` is frozen)."""
    _seed_axis2(repointed_paths, n_resolved=3)
    rc, out_dir, state_path = _run_main(tmp_path, repointed_paths)
    assert rc == 0
    first = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    state_first = state_path.read_text()
    rc2, _, _ = _run_main(tmp_path, repointed_paths)
    assert rc2 == 0
    second = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    state_second = state_path.read_text()
    assert first == second
    assert state_first == state_second


def test_state_history_cap(tmp_path: Path, repointed_paths: Path) -> None:
    """7. State history capped at 30 entries."""
    _seed_axis2(repointed_paths, n_resolved=2)
    state_path = tmp_path / "data" / "wave2_shadow_alpha_daily_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    # Pre-seed 30 days of fake history strictly before today.
    for d in range(30):
        date = f"2026-03-{d + 1:02d}"
        history.append(
            {
                "date": date,
                "axis2": {
                    "n_total": d,
                    "n_resolved": d,
                    "n_open": 0,
                    "wins": 0,
                    "losses": 0,
                    "win_rate": 0.0,
                    "net_pnl": 0.0,
                    "avg_net_per_trade": 0.0,
                    "max_drawdown": 0.0,
                    "n_eff": 0.0,
                    "true_forward_share": 0.0,
                    "invariant_failures": 0,
                    "status": "NO_DATA",
                },
                "axis2b": None,
            }
        )
    state_path.write_text(
        json.dumps({"schema_version": "v1", "history": history})
    )
    rc, _, _ = _run_main(tmp_path, repointed_paths, state_path=state_path)
    assert rc == 0
    new_state = json.loads(state_path.read_text())
    assert len(new_state["history"]) == 30
    assert new_state["history"][-1]["date"] == "2026-04-26"


def test_missing_watchdog_falls_back(
    tmp_path: Path, repointed_paths: Path
) -> None:
    """8. No watchdog status file -> per-component fallback table."""
    _seed_axis2(repointed_paths, n_resolved=2)
    # Seed a binance status file so the fallback path has something to render.
    binance_status = repointed_paths / "wave2_shadow_alpha_binance_status.json"
    binance_status.write_text(
        json.dumps(
            {
                "heartbeat_utc": "2026-04-26T17:55:00+00:00",
                "state": "running",
            }
        )
    )
    rc, out_dir, _ = _run_main(tmp_path, repointed_paths)
    assert rc == 0
    report = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    assert "Source: per-component status JSONs (watchdog status not present)." in report
    assert "binance_poller" in report


def test_dry_run_writes_nothing(
    tmp_path: Path,
    repointed_paths: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """9. --dry-run prints to stdout, writes no file."""
    _seed_axis2(repointed_paths, n_resolved=2)
    rc, out_dir, state_path = _run_main(
        tmp_path, repointed_paths, extra_args=["--dry-run"]
    )
    assert rc == 0
    assert not (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").exists()
    assert not state_path.exists()
    captured = capsys.readouterr()
    assert "# Wave 2 Shadow Alpha — Daily Report 2026-04-26" in captured.out


# ---------------------------------------------------------------------------
# Hardening tests — drift verdict integration (Finding C)
# ---------------------------------------------------------------------------


def _drift_report(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "drift.md"
    p.write_text(body)
    return p


def test_drift_verdict_missing_report_pending(tmp_path: Path, repointed_paths: Path) -> None:
    """No drift report file -> observed 'n/a (audit pending)', pass=None."""
    _seed_axis2(repointed_paths, n_resolved=2)
    missing = tmp_path / "no_such_drift_report.md"
    rc, out_dir, _ = _run_main(
        tmp_path,
        repointed_paths,
        extra_args=["--drift-report-path", str(missing)],
    )
    assert rc == 0
    body = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    assert "n/a (audit pending)" in body


def test_drift_verdict_no_drift_passes(tmp_path: Path, repointed_paths: Path) -> None:
    """NO_DRIFT_VARIANCE_LIKELY -> gate passes."""
    _seed_axis2(repointed_paths, n_resolved=2)
    drift = _drift_report(
        tmp_path,
        "# Drift Audit\n\nVerdict: **NO_DRIFT_VARIANCE_LIKELY**\n",
    )
    rc, out_dir, _ = _run_main(
        tmp_path,
        repointed_paths,
        extra_args=["--drift-report-path", str(drift)],
    )
    assert rc == 0
    body = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    # Gate row should now show the verdict, no longer "(audit pending)".
    assert "NO_DRIFT_VARIANCE_LIKELY" in body
    # Pass column for that row should be the unicode check used elsewhere.
    # Find the no-drift row line in the table and assert it ends in pass.
    no_drift_lines = [
        ln for ln in body.splitlines()
        if "no drift confirmed" in ln
    ]
    assert no_drift_lines, "expected no-drift gate row in report"
    assert "✓" in no_drift_lines[0] or "true" in no_drift_lines[0].lower()


def test_drift_verdict_drift_confirmed_fails(tmp_path: Path, repointed_paths: Path) -> None:
    """DRIFT_CONFIRMED_INVALIDATES_SAMPLE -> gate fails."""
    _seed_axis2(repointed_paths, n_resolved=2)
    drift = _drift_report(
        tmp_path,
        "# Drift Audit\n\nVerdict: **DRIFT_CONFIRMED_INVALIDATES_SAMPLE**\n",
    )
    rc, out_dir, _ = _run_main(
        tmp_path,
        repointed_paths,
        extra_args=["--drift-report-path", str(drift)],
    )
    assert rc == 0
    body = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    assert "DRIFT_CONFIRMED_INVALIDATES_SAMPLE" in body
    no_drift_lines = [
        ln for ln in body.splitlines()
        if "no drift confirmed" in ln
    ]
    assert no_drift_lines
    assert "✗" in no_drift_lines[0] or "false" in no_drift_lines[0].lower()


def test_drift_verdict_drift_possible_not_pass(tmp_path: Path, repointed_paths: Path) -> None:
    """DRIFT_POSSIBLE_NEEDS_FIX -> NOT pass (fail or unknown)."""
    _seed_axis2(repointed_paths, n_resolved=2)
    drift = _drift_report(
        tmp_path,
        "# Drift Audit\n\nVerdict: **DRIFT_POSSIBLE_NEEDS_FIX**\n",
    )
    rc, out_dir, _ = _run_main(
        tmp_path,
        repointed_paths,
        extra_args=["--drift-report-path", str(drift)],
    )
    assert rc == 0
    body = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    assert "DRIFT_POSSIBLE_NEEDS_FIX" in body
    no_drift_lines = [
        ln for ln in body.splitlines()
        if "no drift confirmed" in ln
    ]
    assert no_drift_lines
    # The pass column must NOT show ✓.  Either ✗ or "?" is acceptable.
    assert "✓" not in no_drift_lines[0]


def test_drift_verdict_multi_string_picks_most_severe(tmp_path: Path, repointed_paths: Path) -> None:
    """When several verdict strings appear, the most severe one wins."""
    _seed_axis2(repointed_paths, n_resolved=2)
    drift = _drift_report(
        tmp_path,
        "# Drift Audit\n\n"
        "Possible verdicts: NO_DRIFT_VARIANCE_LIKELY, "
        "DRIFT_POSSIBLE_NEEDS_FIX, "
        "DRIFT_CONFIRMED_INVALIDATES_SAMPLE.\n",
    )
    rc, out_dir, _ = _run_main(
        tmp_path,
        repointed_paths,
        extra_args=["--drift-report-path", str(drift)],
    )
    assert rc == 0
    body = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    no_drift_lines = [
        ln for ln in body.splitlines()
        if "no drift confirmed" in ln
    ]
    assert no_drift_lines
    # The CONFIRMED verdict outranks the others.
    assert "DRIFT_CONFIRMED_INVALIDATES_SAMPLE" in no_drift_lines[0]


def test_drift_verdict_unrecognised_pending(tmp_path: Path, repointed_paths: Path) -> None:
    """A drift report with no recognised verdict string -> pending."""
    _seed_axis2(repointed_paths, n_resolved=2)
    drift = _drift_report(tmp_path, "Just a memo, no verdict.\n")
    rc, out_dir, _ = _run_main(
        tmp_path,
        repointed_paths,
        extra_args=["--drift-report-path", str(drift)],
    )
    assert rc == 0
    body = (out_dir / "wave2_shadow_alpha_daily_2026-04-26.md").read_text()
    assert "no recognised verdict" in body
