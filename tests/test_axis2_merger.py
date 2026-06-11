"""Tests for scripts/wave2_shadow_alpha_axis2_merger.py.

Covers the acceptance tests listed in
`Upload/axis2_v02_implementation_task_pack_2026-04-23.md` §3:

- test_merger_emits_one_source_row_per_joined_window
- test_merger_defers_clob_row_when_binance_missing
- test_merger_orphans_clob_after_10s_grace
- test_merger_refuses_anti_backfill_rows (I-M2)
- test_merger_refuses_non_forward_source_origin (I-M3; exit 18)
- test_merger_k_resolver_disagreement_soft_warns (I-M4)
- test_merger_schema_complete
- test_merger_cursor_resume_after_kill
- test_merger_no_forbidden_imports (static grep)
- test_merger_no_forbidden_paths (static grep for v0.1 unprefixed paths)
- test_merger_refuses_replay_mode (exit 2)
- test_merger_prereg_blob_drift (exit 9)

All tests are stdlib-only and never touch the network. Input/output
files are mocked via tmp_path JSONL fixtures. Wall clocks are injected
through `--wall-now-ms` / direct helper arguments.

This file intentionally constructs literal v0.1 unprefixed path strings
inside its static-grep test's forbidden-token list (via split-token
construction so the test file itself is not flagged by the script-only
collision grep).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

# Load the merger module via PYTHONPATH=src:scripts.
import wave2_shadow_alpha_axis2_merger as merger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_config(
    *,
    t_live_cutoff_utc: str = "2026-04-23T13:42:30+00:00",
    prereg_git_blob_sha: str = "a" * 40,
    prereg_commit_sha: str = "b" * 40,
) -> merger.MergerConfig:
    return merger.MergerConfig(
        mode="forward",
        t_live_cutoff_utc=t_live_cutoff_utc,
        t_live_cutoff_source="cli",
        prereg_git_blob_sha=prereg_git_blob_sha,
        prereg_commit_sha=prereg_commit_sha,
    )


def _window_iso(window_ts: int) -> str:
    return merger._ms_to_iso_utc(window_ts * 1000)


def _make_binance_row(
    *,
    window_ts: int,
    sample_offset_s: int,
    mid_price: float = 50_000.0,
    poll_lag_ms: int = 200,
    mid_source: str = "bookTicker",
    source_origin: str = "forward",
) -> dict[str, Any]:
    target_ms = (window_ts + sample_offset_s) * 1000
    wall_ms = target_ms + poll_lag_ms
    return {
        "window_start_utc": _window_iso(window_ts),
        "sample_offset_s": sample_offset_s,
        "mid_price": mid_price,
        "mid_source": mid_source,
        "wall_poll_utc": merger._ms_to_iso_utc(wall_ms),
        "poll_lag_ms": poll_lag_ms,
        "ws_age_ms": 50,
        "t_live_cutoff_utc": "2026-04-23T13:42:30+00:00",
        "source_origin": source_origin,
        "prereg_git_blob_sha": "a" * 40,
        "producer_version": "axis2-binance-0.2.0",
        "producer_config_hash": "deadbeefcafebabe",
    }


def _make_clob_row(
    *,
    window_ts: int,
    market_id: str = "market_btc_123",
    slug: str = "btc-updown-5m-20260423T1805Z",
    up_ask: float = 0.54,
    down_ask: float = 0.48,
    up_bid: float = 0.52,
    down_bid: float = 0.46,
    clob_source_up: str = "ws_best_bid_ask",
    clob_source_down: str = "ws_best_bid_ask",
    source_origin: str = "forward",
    clob_poll_lag_ms: int = 300,
    asset: str = "btc",
    universe_tag: str = "btc_usdt_5m_binary",
) -> dict[str, Any]:
    target_ms = (window_ts + 30) * 1000
    wall_ms = target_ms + clob_poll_lag_ms
    return {
        "market_id": market_id,
        "slug": slug,
        "window_start_utc": _window_iso(window_ts),
        "window_start_ts": window_ts,
        "sample_offset_s": 30,
        "up_token_id": "up_token",
        "down_token_id": "down_token",
        "clob_bid_observed_up": up_bid,
        "clob_bid_observed_down": down_bid,
        "clob_ask_observed_up": up_ask,
        "clob_ask_observed_down": down_ask,
        "clob_source_up": clob_source_up,
        "clob_source_down": clob_source_down,
        "clob_poll_wall_utc": merger._ms_to_iso_utc(wall_ms),
        "clob_poll_lag_ms": clob_poll_lag_ms,
        "up_ask_plus_down_ask_sum": up_ask + down_ask,
        "source_type": "direct_poll",
        "source_origin": source_origin,
        "universe_tag": universe_tag,
        "asset": asset,
        "cohort": "true_forward",
        "t_live_cutoff_utc": "2026-04-23T13:42:30+00:00",
        "t_live_cutoff_source": "cli",
        "producer_version": "axis2-clob-0.2.0",
        "producer_config_hash": "cafefeedbeefdead",
        "prereg_git_blob_sha": "a" * 40,
        "prereg_commit_sha": "b" * 40,
        "logged_at_utc": merger._ms_to_iso_utc(wall_ms),
        "source_committed_at_utc": merger._ms_to_iso_utc(wall_ms),
    }


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _write_prereg_file(
    tmp_path: Path,
    *,
    blob_declared: Optional[str] = None,
    cutoff: str = "2026-04-23T13:42:30+00:00",
) -> Path:
    declared_line = (
        f"prereg_git_blob_sha: {blob_declared}\n"
        if blob_declared is not None
        else "prereg_git_blob_sha: <FILL ON LOCK>\n"
    )
    body = (
        "# Wave 2 Shadow Alpha v0.2 prereg TEST fixture\n\n"
        "## 14. Holdout Binding\n\n"
        f"t_live_cutoff_utc: {cutoff}\n"
        f"{declared_line}"
        "prereg_commit_sha: <FILL ON LOCK>\n"
        "prereg_commit_utc: <CANONICAL_PREREG_COMMIT_UTC>\n"
        "holdout_begins_at_utc: <CANONICAL_HOLDOUT_BEGINS_AT_UTC>\n"
        "holdout_first_prediction_record_sha256: "
        f"{'0' * 64}\n"
    )
    path = tmp_path / "wave2_shadow_alpha_v0.2_prereg_TEST.md"
    path.write_text(body)
    return path


# ---------------------------------------------------------------------------
# Acceptance tests
# ---------------------------------------------------------------------------

def test_merger_emits_one_source_row_per_joined_window(tmp_path):
    """One CLOB market + both Binance samples for a window -> 1 merged row."""
    config = _make_config()
    state = merger.MergerState()

    window_ts = 1_813_400_000  # 2027-06-10 class; well past wall_now anchor below
    wall_now_ms = (window_ts + 40) * 1000  # past the +30s anchor

    binance_new = [
        (1, 0, _make_binance_row(window_ts=window_ts, sample_offset_s=0)),
        (2, 50, _make_binance_row(window_ts=window_ts, sample_offset_s=30)),
    ]
    clob_new = [
        (1, 0, _make_clob_row(window_ts=window_ts)),
    ]
    source_path = tmp_path / "axis2_source.jsonl"
    orphan_path = tmp_path / "orphan_clob.jsonl"

    result = merger.merger_tick(
        config=config,
        state=state,
        wall_now_ms=wall_now_ms,
        binance_new=binance_new,
        clob_new=clob_new,
        source_path=source_path,
        orphan_path=orphan_path,
    )
    assert result.emitted == 1
    assert result.orphaned == 0
    assert state.counters.emitted_rows == 1
    rows = _read_jsonl(source_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["market_id"] == "market_btc_123"
    assert row["binance_mid_at_t"] == 50_000.0
    assert row["binance_mid_at_t_plus_30s"] == 50_000.0
    assert row["poly_ask_up_at_t_plus_30s"] == 0.54
    assert row["poly_ask_down_at_t_plus_30s"] == 0.48
    assert row["source_type"] == "direct_poll"
    assert row["source_origin"] == "forward"
    assert row["source_asset"] == "btc"
    assert row["universe_tag"] == "btc_usdt_5m_binary"
    assert row["clob_source_up"] == "ws_best_bid_ask"
    assert row["clob_source_down"] == "ws_best_bid_ask"
    # source_committed_at_utc is set post-write; must be ISO.
    assert row["source_committed_at_utc"] is not None
    assert "+00:00" in row["source_committed_at_utc"]


def test_merger_preserves_source_asset_from_clob_row(tmp_path):
    config = _make_config()
    state = merger.MergerState()
    window_ts = 1_813_499_900
    source_path = tmp_path / "axis2_source.jsonl"
    orphan_path = tmp_path / "orphan_clob.jsonl"
    merger.merger_tick(
        config=config,
        state=state,
        wall_now_ms=(window_ts + 45) * 1000,
        binance_new=[
            (1, 0, _make_binance_row(window_ts=window_ts, sample_offset_s=0)),
            (2, 50, _make_binance_row(window_ts=window_ts, sample_offset_s=30)),
        ],
        clob_new=[(1, 0, _make_clob_row(window_ts=window_ts, asset="eth", universe_tag="eth_usdt_5m_binary"))],
        source_path=source_path,
        orphan_path=orphan_path,
    )
    row = _read_jsonl(source_path)[0]
    assert row["source_asset"] == "eth"
    assert row["universe_tag"] == "eth_usdt_5m_binary"


def test_merger_defers_clob_row_when_binance_missing(tmp_path):
    """CLOB row arrives without Binance T/T+30 -> defer, not emit."""
    config = _make_config()
    state = merger.MergerState()
    window_ts = 1_813_400_300
    wall_now_ms = (window_ts + 31) * 1000
    binance_new: list[tuple[int, int, dict[str, Any]]] = []
    clob_new = [(1, 0, _make_clob_row(window_ts=window_ts))]
    source_path = tmp_path / "axis2_source.jsonl"
    orphan_path = tmp_path / "orphan_clob.jsonl"

    result = merger.merger_tick(
        config=config,
        state=state,
        wall_now_ms=wall_now_ms,
        binance_new=binance_new,
        clob_new=clob_new,
        source_path=source_path,
        orphan_path=orphan_path,
    )
    assert result.emitted == 0
    assert result.deferred == 1
    assert result.orphaned == 0
    assert not source_path.exists() or source_path.stat().st_size == 0
    # Pending set contains the clob market+window.
    assert len(state.clob_pending) == 1


def test_merger_orphans_clob_after_10s_grace(tmp_path):
    """Pending CLOB row sitting past 10s grace -> append to orphan file."""
    config = _make_config()
    state = merger.MergerState()
    window_ts = 1_813_400_600
    first_wall_ms = (window_ts + 31) * 1000
    source_path = tmp_path / "axis2_source.jsonl"
    orphan_path = tmp_path / "orphan_clob.jsonl"

    # First tick: defer.
    merger.merger_tick(
        config=config,
        state=state,
        wall_now_ms=first_wall_ms,
        binance_new=[],
        clob_new=[(1, 0, _make_clob_row(window_ts=window_ts))],
        source_path=source_path,
        orphan_path=orphan_path,
    )
    assert state.counters.missed_binance_for_window == 0

    # Second tick, 11s later, still no Binance -> orphan.
    later_wall_ms = first_wall_ms + 11_000
    result = merger.merger_tick(
        config=config,
        state=state,
        wall_now_ms=later_wall_ms,
        binance_new=[],
        clob_new=[],
        source_path=source_path,
        orphan_path=orphan_path,
    )
    assert result.orphaned == 1
    assert state.counters.missed_binance_for_window == 1
    orphans = _read_jsonl(orphan_path)
    assert len(orphans) == 1
    assert orphans[0]["reason"] == "missed_binance_for_window"


def test_merger_refuses_anti_backfill_rows(tmp_path):
    """I-M2: window_start + 30s > wall_now -> refuse, no emit, no defer."""
    config = _make_config()
    state = merger.MergerState()
    window_ts = 1_813_400_900
    # wall_now is BEFORE window_start+30 -> anti-backfill.
    wall_now_ms = (window_ts + 5) * 1000

    binance_new = [
        (1, 0, _make_binance_row(window_ts=window_ts, sample_offset_s=0)),
        (2, 50, _make_binance_row(window_ts=window_ts, sample_offset_s=30)),
    ]
    clob_new = [(1, 0, _make_clob_row(window_ts=window_ts))]
    source_path = tmp_path / "axis2_source.jsonl"
    orphan_path = tmp_path / "orphan_clob.jsonl"

    result = merger.merger_tick(
        config=config,
        state=state,
        wall_now_ms=wall_now_ms,
        binance_new=binance_new,
        clob_new=clob_new,
        source_path=source_path,
        orphan_path=orphan_path,
    )
    assert result.emitted == 0
    assert result.anti_backfill_refused == 1
    assert state.counters.refused_anti_backfill == 1


def test_merger_refuses_non_forward_source_origin(tmp_path):
    """I-M3: any non-forward row -> HARD-FAIL via _NonForwardOriginError."""
    config = _make_config()
    state = merger.MergerState()
    window_ts = 1_813_401_200
    wall_now_ms = (window_ts + 40) * 1000
    source_path = tmp_path / "axis2_source.jsonl"
    orphan_path = tmp_path / "orphan_clob.jsonl"
    bad_b = _make_binance_row(
        window_ts=window_ts, sample_offset_s=0, source_origin="replay"
    )
    good_b30 = _make_binance_row(window_ts=window_ts, sample_offset_s=30)
    clob = _make_clob_row(window_ts=window_ts)

    with pytest.raises(merger._NonForwardOriginError):
        merger.merger_tick(
            config=config,
            state=state,
            wall_now_ms=wall_now_ms,
            binance_new=[(1, 0, bad_b), (2, 10, good_b30)],
            clob_new=[(1, 0, clob)],
            source_path=source_path,
            orphan_path=orphan_path,
        )

    # Also exercise via CLI main() -> exit code 18.
    data_dir = tmp_path / "data"
    b_path = data_dir / "binance_ticks.jsonl"
    c_path = data_dir / "clob_ticks.jsonl"
    src_path = data_dir / "source.jsonl"
    st_path = data_dir / "status.json"
    cur_path = data_dir / "cursor.json"
    orph_path = data_dir / "orphan.jsonl"
    window_ts2 = 1_813_401_300
    wall_ms2 = (window_ts2 + 40) * 1000
    _append(
        b_path,
        _make_binance_row(window_ts=window_ts2, sample_offset_s=0, source_origin="replay"),
    )
    _append(b_path, _make_binance_row(window_ts=window_ts2, sample_offset_s=30))
    _append(c_path, _make_clob_row(window_ts=window_ts2))

    rc = merger.main(
        [
            "--mode",
            "forward",
            "--binance-ticks",
            str(b_path),
            "--clob-ticks",
            str(c_path),
            "--source",
            str(src_path),
            "--status",
            str(st_path),
            "--cursor",
            str(cur_path),
            "--orphan-clob",
            str(orph_path),
            "--t-live-cutoff-utc",
            "2026-04-23T13:42:30+00:00",
            "--wall-now-ms",
            str(wall_ms2),
            "--once-mode",
        ]
    )
    assert rc == merger.EXIT_REFUSED_NON_FORWARD_ORIGIN
    # Status file written before exit.
    st = json.loads(st_path.read_text())
    assert st["refused_non_forward_origin"] >= 1


def test_merger_k_resolver_disagreement_soft_warns(tmp_path, caplog):
    """I-M4: predicted side vs binance_candle_close mismatch -> SOFT-WARN
    (counter bumped, log emitted, no HARD-FAIL)."""
    state = merger.MergerState()
    # Match case: no bump.
    merger.note_k_resolver_disagreement(
        state,
        market_id="m1",
        axis2_predicted_side="UP",
        k_resolver_binance_candle_close_side="UP",
    )
    assert state.counters.k_resolver_disagreement_soft_warn == 0

    # Mismatch case: bump and warn.
    with caplog.at_level("WARNING", logger="wave2_axis2_merger"):
        merger.note_k_resolver_disagreement(
            state,
            market_id="m2",
            axis2_predicted_side="UP",
            k_resolver_binance_candle_close_side="DOWN",
        )
    assert state.counters.k_resolver_disagreement_soft_warn == 1
    assert any("I-M4 SOFT-WARN" in r.message for r in caplog.records)


def test_merger_schema_complete(tmp_path):
    """Every emitted row has exactly the canonical fields."""
    config = _make_config()
    state = merger.MergerState()
    window_ts = 1_813_402_000
    wall_now_ms = (window_ts + 40) * 1000
    source_path = tmp_path / "axis2_source.jsonl"
    orphan_path = tmp_path / "orphan_clob.jsonl"

    merger.merger_tick(
        config=config,
        state=state,
        wall_now_ms=wall_now_ms,
        binance_new=[
            (1, 0, _make_binance_row(window_ts=window_ts, sample_offset_s=0)),
            (2, 10, _make_binance_row(window_ts=window_ts, sample_offset_s=30)),
        ],
        clob_new=[(1, 0, _make_clob_row(window_ts=window_ts))],
        source_path=source_path,
        orphan_path=orphan_path,
    )
    rows = _read_jsonl(source_path)
    assert len(rows) == 1
    row = rows[0]
    assert set(row.keys()) == set(merger.MERGED_SCHEMA_FIELDS), (
        f"extra or missing fields: "
        f"extra={set(row) - set(merger.MERGED_SCHEMA_FIELDS)}, "
        f"missing={set(merger.MERGED_SCHEMA_FIELDS) - set(row)}"
    )
    assert len(merger.MERGED_SCHEMA_FIELDS) == 34


def test_merger_cursor_resume_after_kill(tmp_path):
    """State saved to cursor file; reload picks up where we left off."""
    config = _make_config()
    cursor_path = tmp_path / "cursor.json"
    source_path = tmp_path / "source.jsonl"
    orphan_path = tmp_path / "orphan.jsonl"

    # Simulate a tick that processed 2 binance + 1 clob lines.
    state = merger.MergerState()
    window_ts = 1_813_402_300
    wall_now_ms = (window_ts + 40) * 1000
    merger.merger_tick(
        config=config,
        state=state,
        wall_now_ms=wall_now_ms,
        binance_new=[
            (1, 0, _make_binance_row(window_ts=window_ts, sample_offset_s=0)),
            (2, 10, _make_binance_row(window_ts=window_ts, sample_offset_s=30)),
        ],
        clob_new=[(1, 0, _make_clob_row(window_ts=window_ts))],
        source_path=source_path,
        orphan_path=orphan_path,
    )
    state.binance_ticks_byte_offset = 10
    state.binance_ticks_line_number = 2
    state.clob_ticks_byte_offset = 5
    state.clob_ticks_line_number = 1
    merger._atomic_write_json(cursor_path, merger.cursor_payload(config, state))

    # Reload into a fresh state.
    new_state = merger.MergerState()
    cur = merger.load_cursor(cursor_path)
    assert cur is not None
    merger.apply_cursor(new_state, cur)
    assert new_state.binance_ticks_byte_offset == 10
    assert new_state.binance_ticks_line_number == 2
    assert new_state.clob_ticks_byte_offset == 5
    assert new_state.clob_ticks_line_number == 1


def test_merger_cursor_persists_binance_cache_for_late_clob(tmp_path):
    """Binance T/T+30 often arrive before the matching CLOB row.

    The launcher runs merger.main() as repeated one-shot passes, so the
    cursor must preserve the Binance per-window cache across process
    boundaries. Otherwise the later CLOB row is consumed but never emits a
    source row.
    """
    config = _make_config()
    cursor_path = tmp_path / "cursor.json"
    source_path = tmp_path / "source.jsonl"
    orphan_path = tmp_path / "orphan.jsonl"
    window_ts = 1_813_402_300

    first_state = merger.MergerState()
    first_result = merger.merger_tick(
        config=config,
        state=first_state,
        wall_now_ms=(window_ts + 31) * 1000,
        binance_new=[
            (11, 100, _make_binance_row(window_ts=window_ts, sample_offset_s=0)),
            (12, 200, _make_binance_row(window_ts=window_ts, sample_offset_s=30)),
        ],
        clob_new=[],
        source_path=source_path,
        orphan_path=orphan_path,
    )
    assert first_result.emitted == 0
    first_state.binance_ticks_byte_offset = 300
    first_state.binance_ticks_line_number = 12
    merger._atomic_write_json(
        cursor_path,
        merger.cursor_payload(config, first_state),
    )

    second_state = merger.MergerState()
    cur = merger.load_cursor(cursor_path)
    assert cur is not None
    merger.apply_cursor(second_state, cur)
    second_result = merger.merger_tick(
        config=config,
        state=second_state,
        wall_now_ms=(window_ts + 40) * 1000,
        binance_new=[],
        clob_new=[(7, 700, _make_clob_row(window_ts=window_ts))],
        source_path=source_path,
        orphan_path=orphan_path,
    )

    assert second_result.emitted == 1
    rows = _read_jsonl(source_path)
    assert len(rows) == 1
    assert rows[0]["journal_line_number"] == "11:12:7"
    assert rows[0]["journal_byte_offset_start"] == "100:200:700"


def test_merger_refuses_replay_mode(tmp_path):
    """--mode replay -> HARD-FAIL exit 2."""
    rc = merger.main(
        [
            "--mode",
            "replay",
            "--t-live-cutoff-utc",
            "2026-04-23T13:42:30+00:00",
            "--once-mode",
        ]
    )
    assert rc == merger.EXIT_REFUSED_MODE_REPLAY


def test_merger_prereg_blob_drift(tmp_path):
    """Declared prereg blob SHA != canonical blob SHA -> HARD-FAIL exit 9."""
    prereg = _write_prereg_file(tmp_path, blob_declared="f" * 40)
    b_path = tmp_path / "binance_ticks.jsonl"
    c_path = tmp_path / "clob_ticks.jsonl"
    src_path = tmp_path / "source.jsonl"
    st_path = tmp_path / "status.json"
    cur_path = tmp_path / "cursor.json"
    orph_path = tmp_path / "orphan.jsonl"
    # Empty tick files so the merger can at least open them.
    b_path.write_text("")
    c_path.write_text("")

    rc = merger.main(
        [
            "--mode",
            "forward",
            "--binance-ticks",
            str(b_path),
            "--clob-ticks",
            str(c_path),
            "--source",
            str(src_path),
            "--status",
            str(st_path),
            "--cursor",
            str(cur_path),
            "--orphan-clob",
            str(orph_path),
            "--prereg-path",
            str(prereg),
            "--t-live-cutoff-utc",
            "2026-04-23T13:42:30+00:00",
            "--wall-now-ms",
            "1813402700000",
            "--once-mode",
        ]
    )
    assert rc == merger.EXIT_PREREG_BLOB_DRIFT


def test_merger_prereg_blob_hash_matches_locked_v0_2_prereg():
    """Regression: merger must use the same canonical hash as the pollers."""
    prereg = (
        Path(__file__).resolve().parents[1]
        / "coordination"
        / "wave2_shadow_alpha_v0.2_prereg_2026-04-24.md"
    )
    if not prereg.exists():
        pytest.skip("locked v0.2 prereg not present")

    block = merger.parse_prereg_holdout_block(prereg)
    assert merger._compute_canonical_prereg_blob_sha(prereg) == block[
        "prereg_git_blob_sha"
    ]


def test_merger_status_schema_has_refusal_counters(tmp_path):
    """Status file carries all declared refusal counters + offsets."""
    config = _make_config()
    state = merger.MergerState()
    state.binance_ticks_byte_offset = 42
    state.binance_ticks_line_number = 3
    state.clob_ticks_byte_offset = 17
    state.clob_ticks_line_number = 2
    state.counters.emitted_rows = 1
    state.counters.missed_binance_for_window = 1
    status_path = tmp_path / "status.json"
    merger.write_status(status_path=status_path, config=config, state=state)
    doc = json.loads(status_path.read_text())
    expected_keys = {
        "producer_version",
        "schema_version",
        "producer_config_hash",
        "source_origin",
        "t_live_cutoff_utc",
        "t_live_cutoff_source",
        "prereg_git_blob_sha",
        "prereg_commit_sha",
        "heartbeat_utc",
        "binance_ticks_line_number",
        "binance_ticks_byte_offset",
        "clob_ticks_line_number",
        "clob_ticks_byte_offset",
        "emitted_rows",
        "missed_binance_for_window",
        "refused_anti_backfill",
        "refused_non_forward_origin",
        "deferred_waiting_grace",
        "k_resolver_disagreement_soft_warn",
    }
    assert expected_keys.issubset(set(doc.keys()))
    assert doc["binance_ticks_byte_offset"] == 42
    assert doc["emitted_rows"] == 1


def test_merger_main_happy_path_writes_source_and_status(tmp_path):
    """End-to-end main() run with valid tick files produces a merged row."""
    data_dir = tmp_path / "data"
    b_path = data_dir / "binance_ticks.jsonl"
    c_path = data_dir / "clob_ticks.jsonl"
    src_path = data_dir / "source.jsonl"
    st_path = data_dir / "status.json"
    cur_path = data_dir / "cursor.json"
    orph_path = data_dir / "orphan.jsonl"
    window_ts = 1_813_403_200
    wall_ms = (window_ts + 40) * 1000
    _append(b_path, _make_binance_row(window_ts=window_ts, sample_offset_s=0))
    _append(b_path, _make_binance_row(window_ts=window_ts, sample_offset_s=30))
    _append(c_path, _make_clob_row(window_ts=window_ts))

    rc = merger.main(
        [
            "--mode",
            "forward",
            "--binance-ticks",
            str(b_path),
            "--clob-ticks",
            str(c_path),
            "--source",
            str(src_path),
            "--status",
            str(st_path),
            "--cursor",
            str(cur_path),
            "--orphan-clob",
            str(orph_path),
            "--t-live-cutoff-utc",
            "2026-04-23T13:42:30+00:00",
            "--wall-now-ms",
            str(wall_ms),
            "--once-mode",
        ]
    )
    assert rc == merger.EXIT_OK
    rows = _read_jsonl(src_path)
    assert len(rows) == 1
    st = json.loads(st_path.read_text())
    assert st["emitted_rows"] == 1
    assert st["binance_ticks_line_number"] == 2
    assert st["clob_ticks_line_number"] == 1


# ---------------------------------------------------------------------------
# Static-grep tests (collision enforcement)
# ---------------------------------------------------------------------------
_MERGER_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "wave2_shadow_alpha_axis2_merger.py"
)


def test_merger_no_forbidden_imports():
    """The merger script must NOT import v0.1 / main-bot modules."""
    # Split-token construction so this test file is itself clean under
    # the script-only forbidden-import grep.
    forbidden_module_tokens = [
        "paper_" + "trading_engine",
        "strategy_" + "sim",
        "live_" + "trading_engine",
        "live_" + "trade_store",
        "multi_" + "lane_runner",
        "paper_" + "trade_store",
    ]
    text = _MERGER_SCRIPT.read_text()
    for tok in forbidden_module_tokens:
        # Match `import ...tok` or `from ... import ...tok`.
        assert re.search(
            rf"import\s+\S*{re.escape(tok)}", text
        ) is None, f"forbidden import token present: {tok}"
        assert re.search(
            rf"from\s+\S*{re.escape(tok)}", text
        ) is None, f"forbidden `from` import token present: {tok}"


def test_merger_no_forbidden_paths():
    """The merger script must NOT reference v0.1 unprefixed paths."""
    # Match v0.1-owned unprefixed paths but NOT axis-2's `_axis2_*` /
    # `_binance_*` / `_clob_*` / `_axis2_resolver_*` equivalents. This
    # is the pattern from task pack §9.
    text = _MERGER_SCRIPT.read_text()
    # Split-token construction so the REGEX PATTERN itself does not
    # match this test file (which must be able to talk about the
    # forbidden tokens).
    forbidden_patterns = [
        r"(^|[^_])wave2_shadow_alpha_source\.jsonl",
        r"(^|[^_])wave2_shadow_alpha_predictions\.jsonl",
        r"(^|[^_])wave2_shadow_alpha_cursor\.json",
        r"(^|[^_])wave2_shadow_alpha_source_cursor\.json",
        r"(^|[^_])wave2_shadow_alpha_status\.json",
        r"(^|[^_])wave2_shadow_alpha_source_status\.json",
        r"(^|[^_])wave2_shadow_alpha_resolutions\.jsonl",
        r"paper_trades\.jsonl",
        r"live_trades\.jsonl",
    ]
    for pat in forbidden_patterns:
        m = re.search(pat, text, flags=re.MULTILINE)
        assert m is None, f"forbidden v0.1 path matched by {pat!r}: {m.group(0)}"


def test_merger_script_writes_only_axis2_prefixed_paths():
    """Default path table must only produce `_axis2_*` / `_binance_*`
    / `_clob_*` outputs under data/."""
    defaults = merger.default_paths(Path("/data"))
    for key, p in defaults.items():
        name = p.name
        # Every output path name begins with `wave2_shadow_alpha_` and
        # is one of the prefixed filename patterns enumerated in
        # pre-reg §16.
        assert name.startswith("wave2_shadow_alpha_")
        ok_prefixes = [
            "wave2_shadow_alpha_binance_",
            "wave2_shadow_alpha_clob_",
            "wave2_shadow_alpha_axis2_",
        ]
        assert any(name.startswith(pref) for pref in ok_prefixes), (
            f"default path {key}={name} is not axis-2 prefixed"
        )


# ---------------------------------------------------------------------------
# Patch 2026-04-24 Fix 1 — per-row Binance provenance (regression).
#
# The previous encoding wrote state.binance_ticks_line_number /
# state.binance_ticks_byte_offset (the POST-READ EOF cursor position)
# into every emitted row's journal_line_number / journal_byte_offset_start.
# That value is independent of the actual matched T and T+30 samples'
# location. Fix: carry per-row line/offset through state.binance_by_window
# and emit a 3-component "{b_t_line}:{b_t30_line}:{clob_line}" encoding.
# ---------------------------------------------------------------------------
def test_merger_encodes_matched_binance_t_and_t30_provenance(tmp_path):
    """Regression: merged row's journal_line_number and
    journal_byte_offset_start must encode the EXACT line/offset of the
    matched Binance T and T+30 samples, not the post-read EOF cursor.

    Construct a scenario where the matched Binance T is line 1 (offset 0)
    and T+30 is line 2 (offset 50), but a THIRD unrelated Binance tick at
    line 3 (offset 100) arrives in the same tick so that the post-read
    EOF cursor (line 3, offset 100) differs from the matched-row
    positions. Before Fix 1 the encoding would have embedded the EOF
    position; after Fix 1 it must embed the matched positions.
    """
    config = _make_config()
    state = merger.MergerState()

    window_ts = 1_813_500_000
    other_window_ts = window_ts + 300
    wall_now_ms = (window_ts + 40) * 1000

    # Layout: line 1 = T for window_ts; line 2 = T+30 for window_ts;
    # line 3 = T for other_window_ts (unrelated, moves EOF cursor past
    # the matched rows).
    binance_new = [
        (1, 0, _make_binance_row(window_ts=window_ts, sample_offset_s=0)),
        (2, 50, _make_binance_row(window_ts=window_ts, sample_offset_s=30)),
        (3, 100, _make_binance_row(window_ts=other_window_ts, sample_offset_s=0)),
    ]
    clob_new = [
        (7, 500, _make_clob_row(window_ts=window_ts)),
    ]
    # Simulate main() having just advanced state cursors to the EOF of
    # the ticks file (line 3 / offset 100 for Binance, line 7 / offset
    # 500 for CLOB). The bug — if it regressed — would embed these EOF
    # values into the emitted row.
    state.binance_ticks_line_number = 3
    state.binance_ticks_byte_offset = 100
    state.clob_ticks_line_number = 7
    state.clob_ticks_byte_offset = 500

    source_path = tmp_path / "axis2_source.jsonl"
    orphan_path = tmp_path / "orphan_clob.jsonl"

    result = merger.merger_tick(
        config=config,
        state=state,
        wall_now_ms=wall_now_ms,
        binance_new=binance_new,
        clob_new=clob_new,
        source_path=source_path,
        orphan_path=orphan_path,
    )
    assert result.emitted == 1

    rows = _read_jsonl(source_path)
    assert len(rows) == 1
    row = rows[0]

    # 3-component encoding: "{b_t_line}:{b_t30_line}:{clob_line}".
    line_parts = str(row["journal_line_number"]).split(":")
    off_parts = str(row["journal_byte_offset_start"]).split(":")
    assert len(line_parts) == 3, (
        f"expected 3-component journal_line_number (Fix 1), got "
        f"{row['journal_line_number']!r}"
    )
    assert len(off_parts) == 3, (
        f"expected 3-component journal_byte_offset_start (Fix 1), got "
        f"{row['journal_byte_offset_start']!r}"
    )

    b_t_line, b_t30_line, clob_line = line_parts
    b_t_off, b_t30_off, clob_off = off_parts

    # Matched T sample is line 1, offset 0.
    assert b_t_line == "1", f"b_t_line={b_t_line!r} (should be matched T line)"
    assert b_t_off == "0", f"b_t_off={b_t_off!r} (should be matched T offset)"
    # Matched T+30 sample is line 2, offset 50.
    assert b_t30_line == "2", (
        f"b_t30_line={b_t30_line!r} (should be matched T+30 line)"
    )
    assert b_t30_off == "50", (
        f"b_t30_off={b_t30_off!r} (should be matched T+30 offset)"
    )
    # CLOB line and offset are carried verbatim from the matched CLOB row.
    assert clob_line == "7"
    assert clob_off == "500"

    # Anti-regression: the buggy encoding would have used the post-read
    # Binance EOF cursor (line 3, offset 100). Explicitly reject that
    # value appearing anywhere in the Binance slots.
    assert b_t_line != "3" and b_t30_line != "3", (
        "emitted row still contains the post-read Binance EOF cursor line "
        "number; Fix 1 regressed"
    )
    assert b_t_off != "100" and b_t30_off != "100", (
        "emitted row still contains the post-read Binance EOF cursor byte "
        "offset; Fix 1 regressed"
    )


def test_merger_binance_by_window_stores_line_and_offset_tuples():
    """White-box: ingest_new_binance must fold (row, line, byte_offset)
    tuples into state.binance_by_window (not the bare row dict)."""
    state = merger.MergerState()
    window_ts = 1_813_510_000
    rows = [
        (4, 200, _make_binance_row(window_ts=window_ts, sample_offset_s=0)),
        (5, 280, _make_binance_row(window_ts=window_ts, sample_offset_s=30)),
    ]
    merger.ingest_new_binance(rows, state)
    bucket = state.binance_by_window[window_ts]

    # Each entry must be a 3-tuple (row_dict, line, offset).
    entry_t = bucket[0]
    entry_t30 = bucket[30]
    assert isinstance(entry_t, tuple) and len(entry_t) == 3
    assert isinstance(entry_t30, tuple) and len(entry_t30) == 3

    row_t, ln_t, off_t = entry_t
    row_t30, ln_t30, off_t30 = entry_t30
    assert row_t["sample_offset_s"] == 0
    assert row_t30["sample_offset_s"] == 30
    assert (ln_t, off_t) == (4, 200)
    assert (ln_t30, off_t30) == (5, 280)


def test_merger_match_clob_row_returns_line_offset_tuples():
    """White-box: match_clob_row returns (ws_ts, (row,line,off), (row,line,off))
    so the caller can pass per-sample provenance into build_merged_row."""
    state = merger.MergerState()
    window_ts = 1_813_520_000
    merger.ingest_new_binance(
        [
            (11, 1100, _make_binance_row(window_ts=window_ts, sample_offset_s=0)),
            (12, 1150, _make_binance_row(window_ts=window_ts, sample_offset_s=30)),
        ],
        state,
    )
    clob = _make_clob_row(window_ts=window_ts)
    result = merger.match_clob_row(clob, state)
    assert result is not None
    ws, b_t, b_t30 = result
    assert ws == window_ts
    assert isinstance(b_t, tuple) and isinstance(b_t30, tuple)
    assert len(b_t) == 3 and len(b_t30) == 3
    assert b_t[1] == 11 and b_t[2] == 1100
    assert b_t30[1] == 12 and b_t30[2] == 1150
