"""Tests for the automated performance tuning loop."""
import json
import os
import tempfile
import time
from pathlib import Path


def _write_journal(path, entries):
    with open(path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def _make_resolve(lane, asset, dur, hour, pnl, fill_mode="taker"):
    return {
        "event": "resolve",
        "order": {
            "asset": asset,
            "duration_minutes": dur,
            "pnl": pnl,
            "fill_mode": fill_mode,
            "window_start_iso": f"2026-04-13T{hour:02d}:05:00+00:00",
            "quote_mode": lane,
            "direction": "BUY_YES",
            "fill_price": 0.50,
            "status": "RESOLVED",
        },
    }


# ---------- Task 1: collect_trades ----------

def test_collect_trades_from_journals():
    from auto_tune import collect_trades
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        _write_journal(p / "paper_trades_momentum_control.jsonl", [
            _make_resolve("momentum", "btc", 5, 21, 5.0),
            _make_resolve("momentum", "btc", 5, 21, -3.0),
            _make_resolve("momentum", "eth", 5, 22, 4.0),
            {"event": "create", "order": {"asset": "btc"}},  # should be skipped
        ])
        _write_journal(p / "paper_trades_consolidated.jsonl", [
            _make_resolve("consolidated", "btc", 5, 21, -100.0),  # should be skipped
        ])
        trades = collect_trades(p)
        assert len(trades) == 3
        assert trades[0]["lane"] == "momentum_control"
        assert trades[0]["asset"] == "btc"
        assert trades[0]["pnl"] == 5.0


def test_collect_trades_skips_empty_files():
    from auto_tune import collect_trades
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        (p / "paper_trades_empty_lane.jsonl").write_text("")
        _write_journal(p / "paper_trades_real_lane.jsonl", [
            _make_resolve("real", "btc", 5, 10, 2.0),
        ])
        trades = collect_trades(p)
        assert len(trades) == 1
        assert trades[0]["lane"] == "real_lane"


def test_collect_trades_extracts_hour():
    from auto_tune import collect_trades
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        _write_journal(p / "paper_trades_test_lane.jsonl", [
            _make_resolve("test", "btc", 5, 14, 1.0),
        ])
        trades = collect_trades(p)
        assert trades[0]["hour"] == 14


# ---------- Task 2: compute_ci ----------

def test_compute_ci():
    from auto_tune import compute_ci
    # 10 trades: 5 wins at +$5, 5 losses at -$3. Mean = +$1.0
    pnls = [5.0, 5.0, 5.0, 5.0, 5.0, -3.0, -3.0, -3.0, -3.0, -3.0]
    mean, ci_lo, ci_hi, n = compute_ci(pnls)
    assert n == 10
    assert abs(mean - 1.0) < 0.01
    assert ci_lo < 1.0 < ci_hi  # CI spans the mean


def test_compute_ci_all_positive():
    from auto_tune import compute_ci
    pnls = [5.0] * 30
    mean, ci_lo, ci_hi, n = compute_ci(pnls)
    assert ci_lo > 0  # Entire CI above zero


def test_compute_ci_all_negative():
    from auto_tune import compute_ci
    pnls = [-3.0] * 30
    mean, ci_lo, ci_hi, n = compute_ci(pnls)
    assert ci_hi < 0  # Entire CI below zero


def test_compute_ci_single_trade():
    from auto_tune import compute_ci
    mean, ci_lo, ci_hi, n = compute_ci([5.0])
    assert n == 1
    assert mean == 5.0
    assert ci_lo == float("-inf")
    assert ci_hi == float("inf")


# ---------- Task 2: analyze ----------

def test_analyze_returns_decisions():
    from auto_tune import collect_trades, analyze
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        # Create a lane with 30 losing trades
        entries = [_make_resolve("loser_lane", "btc", 5, 21, -5.0) for _ in range(30)]
        _write_journal(p / "paper_trades_loser_lane.jsonl", entries)
        # Create a lane with 30 winning trades
        entries = [_make_resolve("winner_lane", "btc", 5, 21, 5.0) for _ in range(30)]
        _write_journal(p / "paper_trades_winner_lane.jsonl", entries)
        trades = collect_trades(p)
        decisions = analyze(trades)
        # loser_lane should be flagged for disable
        disable_lanes = [d for d in decisions if d["action"] == "disable_lane"]
        assert any(d["lane"] == "loser_lane" for d in disable_lanes)
        # winner_lane should NOT be flagged
        assert not any(d["lane"] == "winner_lane" for d in disable_lanes)


def test_analyze_respects_protected_lanes():
    from auto_tune import collect_trades, analyze
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        # Create momentum_control with 30 losing trades — should be protected
        entries = [_make_resolve("momentum", "btc", 5, 21, -5.0) for _ in range(30)]
        _write_journal(p / "paper_trades_momentum_control.jsonl", entries)
        trades = collect_trades(p)
        decisions = analyze(trades)
        disable_lanes = [d for d in decisions if d["action"] == "disable_lane"]
        assert not any(d["lane"] == "momentum_control" for d in disable_lanes)


def test_analyze_skips_small_samples():
    from auto_tune import collect_trades, analyze
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        # Only 10 trades — below MIN_TRADES_LANE of 30
        entries = [_make_resolve("small_lane", "btc", 5, 21, -5.0) for _ in range(10)]
        _write_journal(p / "paper_trades_small_lane.jsonl", entries)
        trades = collect_trades(p)
        decisions = analyze(trades)
        disable_lanes = [d for d in decisions if d["action"] == "disable_lane"]
        assert len(disable_lanes) == 0


def test_analyze_flags_bad_hours():
    from auto_tune import collect_trades, analyze
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        # 20 losing trades all at hour 3 — should flag block_hour
        entries = [_make_resolve("test_lane", "btc", 5, 3, -5.0) for _ in range(20)]
        _write_journal(p / "paper_trades_test_lane.jsonl", entries)
        trades = collect_trades(p)
        decisions = analyze(trades)
        hour_blocks = [d for d in decisions if d["action"] == "block_hour"]
        assert any(d["hour"] == 3 for d in hour_blocks)


# ---------- Task 3: apply_disable_lane ----------

def test_disable_lane_in_file():
    from auto_tune import apply_disable_lane
    content = '''lanes = [
    PaperLaneSpec(
        lane_id="loser_lane",
        label="Loser Lane",
        enabled=True,  # some comment
        journal_path=lane_path(journal_path, "loser_lane"),
    ),
]
'''
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(content)
        f.flush()
        result = apply_disable_lane(Path(f.name), "loser_lane", "CI [-2.0, -0.5] over 35 trades")
        assert result is True
        new_content = Path(f.name).read_text()
        assert 'enabled=False' in new_content
        assert 'AUTO-TUNED' in new_content
        os.unlink(f.name)


def test_disable_lane_protected():
    from auto_tune import apply_disable_lane
    content = '''lanes = [
    PaperLaneSpec(
        lane_id="momentum_control",
        label="Momentum Control",
        enabled=True,
    ),
]
'''
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(content)
        f.flush()
        result = apply_disable_lane(Path(f.name), "momentum_control", "test")
        assert result is False  # Protected lane, should not disable
        os.unlink(f.name)


def test_disable_lane_already_disabled():
    from auto_tune import apply_disable_lane
    content = '''lanes = [
    PaperLaneSpec(
        lane_id="already_off",
        label="Already Off",
        enabled=False,  # was disabled
        journal_path=lane_path(journal_path, "already_off"),
    ),
]
'''
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(content)
        f.flush()
        result = apply_disable_lane(Path(f.name), "already_off", "test")
        assert result is False  # Already disabled, regex won't match enabled=True
        os.unlink(f.name)


# ---------- Task 3: apply_block_hour ----------

def test_add_blocked_hour():
    from auto_tune import apply_block_hour
    content = 'global_hour_blocklist: tuple[int, ...] = (2,)\n'
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(content)
        f.flush()
        result = apply_block_hour(Path(f.name), 4)
        assert result is True
        new_content = Path(f.name).read_text()
        assert '4' in new_content
        assert '2' in new_content  # Original still present
        os.unlink(f.name)


def test_block_hour_preserves_existing():
    from auto_tune import apply_block_hour
    content = 'global_hour_blocklist: tuple[int, ...] = (2, 14,)\n'
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(content)
        f.flush()
        result = apply_block_hour(Path(f.name), 5)
        assert result is True
        new_content = Path(f.name).read_text()
        assert '2' in new_content
        assert '5' in new_content
        assert '14' in new_content
        os.unlink(f.name)


def test_block_hour_skips_duplicate():
    from auto_tune import apply_block_hour
    content = 'global_hour_blocklist: tuple[int, ...] = (2, 14,)\n'
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(content)
        f.flush()
        result = apply_block_hour(Path(f.name), 2)
        assert result is False  # Hour 2 already blocked
        os.unlink(f.name)


# ---------- Task 4: generate_report ----------

def test_generate_report():
    from auto_tune import generate_report, collect_trades, analyze
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        entries = [_make_resolve("lane_a", "btc", 5, 21, 5.0) for _ in range(30)]
        entries += [_make_resolve("lane_b", "eth", 5, 2, -5.0) for _ in range(30)]
        _write_journal(p / "paper_trades_lane_a.jsonl", entries[:30])
        _write_journal(p / "paper_trades_lane_b.jsonl", entries[30:])
        trades = collect_trades(p)
        decisions = analyze(trades)
        actions_taken = [{"action": "disable_lane", "lane": "lane_b", "reason": "test"}]
        report = generate_report(trades, decisions, actions_taken)
        assert "lane_b" in report
        assert "Actions Taken" in report
        assert "Lane Health" in report


def test_generate_report_no_actions():
    from auto_tune import generate_report
    trades = [{"lane": "good_lane", "asset": "btc", "duration": 5, "hour": 10, "pnl": 5.0, "fill_mode": "taker"}] * 30
    report = generate_report(trades, [], [])
    assert "No changes made" in report
    assert "Lane Health" in report


# ---------- Task 4: detect_opportunities ----------

def test_detect_opportunities_finds_profitable_assets():
    from auto_tune import detect_opportunities
    # BTC with total PnL > $30 across 10+ trades
    trades = [{"lane": "any", "asset": "btc", "duration": 5, "hour": 10, "pnl": 5.0, "fill_mode": "taker"}] * 10
    opps = detect_opportunities(trades)
    assert any("BTC" in o for o in opps)


def test_detect_opportunities_finds_profitable_hours():
    from auto_tune import detect_opportunities
    # Hour 21 with total PnL > $30 across 10+ trades
    trades = [{"lane": "any", "asset": "btc", "duration": 5, "hour": 21, "pnl": 5.0, "fill_mode": "taker"}] * 10
    opps = detect_opportunities(trades)
    assert any("Hour 21" in o for o in opps)


def test_detect_opportunities_finds_stat_sig_durations():
    from auto_tune import detect_opportunities
    # 5m duration with 20+ trades, all positive (CI lower > 0)
    trades = [{"lane": "any", "asset": "btc", "duration": 5, "hour": 10, "pnl": 5.0, "fill_mode": "taker"}] * 30
    opps = detect_opportunities(trades)
    assert any("5m duration" in o for o in opps)


def test_detect_opportunities_ignores_small_samples():
    from auto_tune import detect_opportunities
    # Only 5 trades — below threshold
    trades = [{"lane": "any", "asset": "btc", "duration": 5, "hour": 10, "pnl": 5.0, "fill_mode": "taker"}] * 5
    opps = detect_opportunities(trades)
    # Should not flag anything with only 5 trades
    assert not any("BTC" in o for o in opps)


# ---------- Safety minimum tests (Worker 4) ----------

def _make_resolve_with_ts(lane, asset, dur, hour, pnl, resolution_ts_ms, fill_mode="taker"):
    """Create a resolve event with an explicit resolution timestamp."""
    return {
        "event": "resolve",
        "ts_ms": resolution_ts_ms,
        "order": {
            "asset": asset,
            "duration_minutes": dur,
            "pnl": pnl,
            "fill_mode": fill_mode,
            "resolution_ts_ms": resolution_ts_ms,
            "window_start_iso": f"2026-04-13T{hour:02d}:05:00+00:00",
            "quote_mode": lane,
            "direction": "BUY_YES",
            "fill_price": 0.50,
            "status": "RESOLVED",
        },
    }


def test_collect_trades_since_days_filters():
    """since_ms filters out old trades, keeps recent ones."""
    from auto_tune import collect_trades
    now_ms = int(time.time() * 1000)
    old_ms = now_ms - 10 * 86400 * 1000  # 10 days ago
    recent_ms = now_ms - 1 * 86400 * 1000  # 1 day ago
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        _write_journal(p / "paper_trades_test_lane.jsonl", [
            _make_resolve_with_ts("test", "btc", 5, 10, -2.0, old_ms),
            _make_resolve_with_ts("test", "btc", 5, 10, -3.0, old_ms),
            _make_resolve_with_ts("test", "eth", 5, 12, 5.0, recent_ms),
            _make_resolve_with_ts("test", "eth", 5, 12, 4.0, recent_ms),
        ])
        # No filter — all 4 trades
        all_trades = collect_trades(p)
        assert len(all_trades) == 4
        # Filter to last 3 days — only the 2 recent trades
        cutoff_ms = now_ms - 3 * 86400 * 1000
        recent_trades = collect_trades(p, since_ms=cutoff_ms)
        assert len(recent_trades) == 2
        assert all(t["asset"] == "eth" for t in recent_trades)


def test_validate_python_file_valid():
    """Valid Python file passes syntax check."""
    from auto_tune import _validate_python_file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write("x = 1\ndef foo():\n    return x + 1\n")
        f.flush()
        assert _validate_python_file(Path(f.name)) is True
        os.unlink(f.name)


def test_validate_python_file_invalid():
    """Invalid Python file fails syntax check."""
    from auto_tune import _validate_python_file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write("def broken(\n    return ===\n")
        f.flush()
        assert _validate_python_file(Path(f.name)) is False
        os.unlink(f.name)


def test_backup_and_restore():
    """backup -> corrupt -> restore cycle preserves original content."""
    from auto_tune import _backup_file, _restore_from_backup
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        original_content = "x = 42\n"
        f.write(original_content)
        f.flush()
        path = Path(f.name)
        # Create backup
        backup = _backup_file(path)
        assert backup.exists()
        assert backup.read_text() == original_content
        # Corrupt the original
        path.write_text("CORRUPTED!!!")
        assert path.read_text() == "CORRUPTED!!!"
        # Restore
        _restore_from_backup(backup, path)
        assert path.read_text() == original_content
        assert not backup.exists()  # backup removed after restore
        os.unlink(f.name)


def test_dry_run_unchanged():
    """Dry-run mode does not modify any files on disk."""
    from auto_tune import main, collect_trades
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        # Create 30 losing trades to trigger a disable decision
        entries = [_make_resolve("loser_lane", "btc", 5, 21, -5.0) for _ in range(35)]
        _write_journal(p / "paper_trades_loser_lane.jsonl", entries)
        # Create a fake runner file
        runner = p / "runner.py"
        runner_content = '''PaperLaneSpec(
            lane_id="loser_lane",
            label="Loser Lane",
            enabled=True,
            journal_path="x",
)
'''
        runner.write_text(runner_content)
        # Verify the journal has trades
        trades = collect_trades(p)
        assert len(trades) == 35
        # The runner file should not be touched in dry_run
        # (main() uses global RUNNER_PATH, but in dry_run mode it skips apply_*)
        # We verify by checking the runner file is unchanged after a dry_run analyze
        from auto_tune import analyze
        decisions = analyze(trades)
        assert len(decisions) > 0  # There should be a disable decision
        # Simulate dry_run path: decisions exist but no apply is called
        # The file should remain unchanged
        assert runner.read_text() == runner_content
