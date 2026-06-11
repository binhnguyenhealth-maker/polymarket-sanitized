"""Tests for scripts/wave2_shadow_alpha_source_producer.py (axis-1 rewrite).

Covers the producer bucket of C10 v2 §9.2:
- P1 through P8 hard-fail invariants
- universe filter
- forward `source_origin` stamping
- cursor restart-safety
- refused counter monotonicity

All tests are stdlib-only. No polybot imports; the producer script is
loaded via PYTHONPATH=src:scripts which pytest picks up via the repo
pattern.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

import pytest

import wave2_shadow_alpha_source_producer as producer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _iso_utc(ms: int) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(
        ms / 1000.0, tz=dt.timezone.utc
    ).isoformat()


def _make_create_event(
    *,
    market_id: str,
    created_at_ms: int,
    window_start_iso: str,
    slug: str = "crypto-btc-updown-5m-2026-04-22T19:00:00Z-up",
    asset: str = "btc",
    duration_minutes: int = 5,
    px_open: float = 64000.0,
    px_at_entry: float = 64010.0,
    poly_ask_at_create: float = 0.55,
    poly_bid_at_create: float = 0.45,
    direction: str = "BUY_YES",
    resolution_ts_ms: Optional[int] = None,
) -> dict[str, Any]:
    order = {
        "order_id": market_id,
        "window_start_iso": window_start_iso,
        "created_at_ms": created_at_ms,
        "px_open": px_open,
        "px_at_entry": px_at_entry,
        "poly_ask_at_create": poly_ask_at_create,
        "poly_bid_at_create": poly_bid_at_create,
        "direction": direction,
        "slug": slug,
        "asset": asset,
        "duration_minutes": duration_minutes,
        "resolution_ts_ms": resolution_ts_ms
        if resolution_ts_ms is not None
        else created_at_ms + 5 * 60 * 1000,
    }
    return {"event": "create", "order": order}


def _write_journal(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ev in events:
            f.write(json.dumps(ev, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def _write_prereg(
    path: Path,
    *,
    cutoff_iso: Optional[str],
    blob_sha: Optional[str] = None,
    commit_sha: Optional[str] = None,
    include_section_14: bool = True,
    override_blob_sha: bool = True,
) -> None:
    """Write a pre-reg file with §14 Holdout Binding block.

    If `override_blob_sha=True` and `blob_sha is None`, the blob SHA is
    computed from the written file (two-commit lock simulation): we
    write once, compute the blob SHA, then rewrite with that SHA in §14.
    """
    text = _build_prereg_text(
        cutoff_iso=cutoff_iso,
        blob_sha=blob_sha or "",
        commit_sha=commit_sha or "",
        include_section_14=include_section_14,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if override_blob_sha and blob_sha is None and include_section_14:
        # Compute blob SHA of the written (pre-reg blob sha field blank)
        # file and rewrite. The rewrite changes the file content, so this
        # is a *fake* tamper-evident setup; for drift tests the test
        # author passes an explicit `blob_sha` instead.
        actual = producer._compute_git_blob_sha(path)
        text = _build_prereg_text(
            cutoff_iso=cutoff_iso,
            blob_sha=actual,
            commit_sha=commit_sha or "",
            include_section_14=include_section_14,
        )
        path.write_text(text)
        # Re-fixing the SHA after rewrite is still drift; for the default
        # "happy path" we accept that the SHA no longer matches the file.
        # Tests that need matching blob SHA use `_write_prereg_locked`.


def _build_prereg_text(
    *,
    cutoff_iso: str | None,
    blob_sha: str,
    commit_sha: str,
    include_section_14: bool,
) -> str:
    parts = [
        "# Pre-reg (test fixture)\n",
        "\n",
        "## 0. Lock Metadata\n",
        "Locked: 2026-04-23T00:00:00+00:00\n",
        "\n",
        "## 11. Signal\n",
        "momentum_30s (frozen)\n",
        "\n",
    ]
    if include_section_14:
        parts.append("## 14. Holdout Binding\n")
        if cutoff_iso:
            parts.append(f"t_live_cutoff_utc: {cutoff_iso}\n")
        if blob_sha:
            parts.append(f"prereg_git_blob_sha: {blob_sha}\n")
        if commit_sha:
            parts.append(f"prereg_commit_sha: {commit_sha}\n")
        parts.append("\n")
    return "".join(parts)


def _write_prereg_with_wrong_blob(
    path: Path,
    *,
    cutoff_iso: str,
    commit_sha: str = "a" * 40,
) -> str:
    """Write a pre-reg §14 block that claims a deliberately wrong
    `prereg_git_blob_sha` so the producer's P3 check refuses on drift.

    Returns the wrong SHA written into §14. The on-disk blob SHA (what
    the producer computes via canonical prereg hashing) will differ
    from this value, tripping P3.
    """
    wrong = "0" * 40
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _build_prereg_text(
            cutoff_iso=cutoff_iso,
            blob_sha=wrong,
            commit_sha=commit_sha,
            include_section_14=True,
        )
    )
    return wrong


def _invoke_once(
    tmp_path: Path,
    *,
    mode: str = "forward",
    cutoff_cli: Optional[str] = None,
    cutoff_env: Optional[str] = None,
    prereg_path: Optional[Path] = None,
    events: Optional[list[dict[str, Any]]] = None,
    allow_fresh_start: bool = False,
    cursor_payload: Optional[dict[str, Any]] = None,
    source_seed: Optional[list[dict[str, Any]]] = None,
) -> tuple[int, dict[str, Path]]:
    paths = producer.default_paths_for_mode(mode, tmp_path)
    journal_path = tmp_path / "paper_trades.jsonl"
    if events is not None:
        _write_journal(journal_path, events)
    else:
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        journal_path.touch()
    if cursor_payload is not None:
        paths["cursor"].parent.mkdir(parents=True, exist_ok=True)
        paths["cursor"].write_text(json.dumps(cursor_payload))
    if source_seed is not None:
        paths["source"].parent.mkdir(parents=True, exist_ok=True)
        with paths["source"].open("w") as f:
            for row in source_seed:
                f.write(json.dumps(row, sort_keys=True) + "\n")
    rc = producer.run_once(
        mode=mode,
        journal_path=journal_path,
        source_path=paths["source"],
        status_path=paths["status"],
        cursor_path=paths["cursor"],
        filtered_path=paths["filtered"],
        forward_rejects_path=paths["forward_rejects"],
        cutoff_cli=cutoff_cli,
        cutoff_env=cutoff_env,
        prereg_path=prereg_path,
        allow_fresh_start=allow_fresh_start,
    )
    paths["journal"] = journal_path
    return rc, paths


# ---------------------------------------------------------------------------
# Deterministic utility tests
# ---------------------------------------------------------------------------
def test_producer_config_hash_is_stable_16_hex():
    h1 = producer._producer_config_hash()
    h2 = producer._producer_config_hash()
    assert h1 == h2
    assert len(h1) == 16
    int(h1, 16)  # hex


def test_compute_git_blob_sha_matches_python_formula(tmp_path):
    """Verify our pure-python blob SHA formula matches git's definition
    without requiring a git repo."""
    content = b"hello world\n"
    p = tmp_path / "x.txt"
    p.write_bytes(content)
    expected = hashlib.sha1(
        b"blob " + str(len(content)).encode() + b"\x00" + content
    ).hexdigest()
    assert producer._compute_git_blob_sha(p) == expected
    assert len(expected) == 40


# ---------------------------------------------------------------------------
# P1 — refused_no_cutoff
# ---------------------------------------------------------------------------
def test_producer_refuses_on_no_cutoff(tmp_path):
    rc, paths = _invoke_once(tmp_path, events=[], cutoff_cli=None, cutoff_env=None)
    assert rc == producer.EXIT_REFUSED
    status = json.loads(paths["status"].read_text())
    assert status["state"] == "refused_no_cutoff"
    # No source rows written.
    assert not paths["source"].exists() or paths["source"].stat().st_size == 0


# ---------------------------------------------------------------------------
# P2 — refused_cutoff_conflict
# ---------------------------------------------------------------------------
def test_producer_refuses_on_cutoff_conflict(tmp_path):
    cli = "2026-04-22T00:00:00+00:00"
    env = "2026-04-21T00:00:00+00:00"  # different
    rc, paths = _invoke_once(
        tmp_path, events=[], cutoff_cli=cli, cutoff_env=env
    )
    assert rc == producer.EXIT_REFUSED
    status = json.loads(paths["status"].read_text())
    assert status["state"] == "refused_cutoff_conflict"


# ---------------------------------------------------------------------------
# P3 — refused_prereg_blob_mismatch
# ---------------------------------------------------------------------------
def test_producer_refuses_on_prereg_blob_drift(tmp_path):
    cutoff = "2026-04-22T00:00:00+00:00"
    prereg = tmp_path / "prereg.md"
    # Write a pre-reg whose §14 claims a wrong blob SHA.
    _write_prereg_with_wrong_blob(prereg, cutoff_iso=cutoff)
    rc, paths = _invoke_once(
        tmp_path,
        events=[],
        cutoff_cli=cutoff,
        prereg_path=prereg,
    )
    assert rc == producer.EXIT_REFUSED
    status = json.loads(paths["status"].read_text())
    assert status["state"] == "refused_prereg_blob_mismatch"


def test_producer_prereg_blob_sha_canonicalizes_lock_metadata(tmp_path):
    cutoff = "2026-04-22T00:00:00+00:00"
    prereg = tmp_path / "prereg.md"
    prereg.write_text(
        _build_prereg_text(
            cutoff_iso=cutoff,
            blob_sha="<FILL ON LOCK>",
            commit_sha="<FILL ON LOCK COMMIT>",
            include_section_14=True,
        )
        + "prereg_commit_utc: <FILL ON LOCK COMMIT>\n"
        + "holdout_begins_at_utc: <FILL ON LAUNCH>\n"
        + "holdout_first_prediction_record_sha256: <FILL ON LAUNCH>\n"
    )
    digest = producer._compute_canonical_prereg_blob_sha(prereg)
    prereg.write_text(
        _build_prereg_text(
            cutoff_iso=cutoff,
            blob_sha=digest,
            commit_sha="b" * 40,
            include_section_14=True,
        )
        + "prereg_commit_utc: 2026-04-23T12:34:56+00:00\n"
        + "holdout_begins_at_utc: 2026-04-23T12:35:30+00:00\n"
        + f"holdout_first_prediction_record_sha256: {'c' * 64}\n"
    )
    assert producer._compute_canonical_prereg_blob_sha(prereg) == digest


def test_producer_stamps_both_blob_and_commit_sha(tmp_path):
    """Rows carry BOTH the drift blob SHA (computed from disk) and the
    provenance commit SHA (read from pre-reg §14) per Fix 2.

    When the pre-reg §14 block supplies a `prereg_commit_sha` but no
    `prereg_git_blob_sha`, the producer is not in drift-check mode: it
    computes and stamps the actual on-disk blob SHA.
    """
    cutoff_ms = 1_745_000_000_000
    cutoff = _iso_utc(cutoff_ms)
    prereg = tmp_path / "prereg.md"
    commit_sha = "b" * 40
    # Write a §14 that declares commit SHA but leaves blob SHA blank.
    # No claimed blob means the producer stamps the canonical on-disk
    # blob onto every source row without enforcing drift.
    text = _build_prereg_text(
        cutoff_iso=cutoff,
        blob_sha="",
        commit_sha=commit_sha,
        include_section_14=True,
    )
    prereg.write_text(text)
    disk_blob = producer._compute_canonical_prereg_blob_sha(prereg)

    # Post-cutoff create.
    ev = _make_create_event(
        market_id="M1",
        created_at_ms=cutoff_ms + 1000,
        window_start_iso=_iso_utc(cutoff_ms + 1000),
    )
    rc, paths = _invoke_once(
        tmp_path,
        events=[ev],
        cutoff_cli=cutoff,
        prereg_path=prereg,
    )
    assert rc == producer.EXIT_OK, _read_status(paths)
    rows = _read_jsonl(paths["source"])
    assert len(rows) == 1
    row = rows[0]
    assert row["prereg_git_blob_sha"] == disk_blob
    assert row["prereg_commit_sha"] == commit_sha
    assert len(row["prereg_git_blob_sha"]) == 40
    assert len(row["prereg_commit_sha"]) == 40


def test_producer_refuses_archive_path_symlink(tmp_path):
    cutoff = "2026-04-22T00:00:00+00:00"
    paths = producer.default_paths_for_mode("forward", tmp_path)
    journal = tmp_path / "paper_trades.jsonl"
    journal.touch()
    archive = tmp_path / "data" / "replay_archives"
    archive.mkdir(parents=True)
    archived_source = archive / "source.jsonl"
    source_link = tmp_path / "source_link.jsonl"
    source_link.symlink_to(archived_source)

    rc = producer.run_once(
        mode="forward",
        journal_path=journal,
        source_path=source_link,
        status_path=paths["status"],
        cursor_path=paths["cursor"],
        filtered_path=paths["filtered"],
        forward_rejects_path=paths["forward_rejects"],
        cutoff_cli=cutoff,
        cutoff_env=None,
        prereg_path=None,
        allow_fresh_start=False,
    )
    assert rc == producer.EXIT_REFUSED
    status = json.loads(paths["status"].read_text())
    assert status["state"] == "refused_archive_path"


def _read_status(paths: dict[str, Path]) -> dict[str, Any]:
    return json.loads(paths["status"].read_text())


# ---------------------------------------------------------------------------
# P4 — refused_journal_missing
# ---------------------------------------------------------------------------
def test_producer_refuses_on_missing_journal(tmp_path):
    cutoff = "2026-04-22T00:00:00+00:00"
    paths = producer.default_paths_for_mode("forward", tmp_path)
    # Do not create the journal file.
    rc = producer.run_once(
        mode="forward",
        journal_path=tmp_path / "does_not_exist.jsonl",
        source_path=paths["source"],
        status_path=paths["status"],
        cursor_path=paths["cursor"],
        filtered_path=paths["filtered"],
        forward_rejects_path=paths["forward_rejects"],
        cutoff_cli=cutoff,
        cutoff_env=None,
        prereg_path=None,
        allow_fresh_start=False,
    )
    assert rc == producer.EXIT_REFUSED
    status = json.loads(paths["status"].read_text())
    assert status["state"] == "refused_journal_missing"


# ---------------------------------------------------------------------------
# P5 — refused_cursor_out_of_range
# ---------------------------------------------------------------------------
def test_producer_refuses_on_cursor_out_of_range(tmp_path):
    cutoff_ms = 1_745_000_000_000
    cutoff = _iso_utc(cutoff_ms)
    ev = _make_create_event(
        market_id="M1",
        created_at_ms=cutoff_ms + 1000,
        window_start_iso=_iso_utc(cutoff_ms + 1000),
    )
    # Cursor beyond the end of the journal.
    cursor_payload = {
        "journal_path": str(tmp_path / "paper_trades.jsonl"),
        "cursor_bytes": 10_000_000,  # way beyond any 1-event file
        "journal_size_at_write": 0,
        "journal_sha256_head_4kb": "",
        "last_written_market_id": None,
        "last_written_at_utc": None,
        "producer_version": producer.PRODUCER_VERSION,
        "producer_config_hash": producer._producer_config_hash(),
    }
    rc, paths = _invoke_once(
        tmp_path,
        events=[ev],
        cutoff_cli=cutoff,
        cursor_payload=cursor_payload,
    )
    assert rc == producer.EXIT_REFUSED
    status = json.loads(paths["status"].read_text())
    assert status["state"] == "refused_cursor_out_of_range"


# ---------------------------------------------------------------------------
# P6 — refused_journal_identity_changed
# ---------------------------------------------------------------------------
def test_producer_refuses_on_journal_rotation(tmp_path):
    cutoff_ms = 1_745_000_000_000
    cutoff = _iso_utc(cutoff_ms)
    ev = _make_create_event(
        market_id="M1",
        created_at_ms=cutoff_ms + 1000,
        window_start_iso=_iso_utc(cutoff_ms + 1000),
    )
    journal_path = tmp_path / "paper_trades.jsonl"
    _write_journal(journal_path, [ev])
    # Cursor records a head-4KB hash that does NOT match the current file.
    cursor_payload = {
        "journal_path": str(journal_path),
        "cursor_bytes": 0,
        "journal_size_at_write": journal_path.stat().st_size,
        "journal_sha256_head_4kb": hashlib.sha256(b"totally different").hexdigest(),
        "last_written_market_id": None,
        "last_written_at_utc": None,
        "producer_version": producer.PRODUCER_VERSION,
        "producer_config_hash": producer._producer_config_hash(),
    }
    paths = producer.default_paths_for_mode("forward", tmp_path)
    paths["cursor"].parent.mkdir(parents=True, exist_ok=True)
    paths["cursor"].write_text(json.dumps(cursor_payload))
    rc = producer.run_once(
        mode="forward",
        journal_path=journal_path,
        source_path=paths["source"],
        status_path=paths["status"],
        cursor_path=paths["cursor"],
        filtered_path=paths["filtered"],
        forward_rejects_path=paths["forward_rejects"],
        cutoff_cli=cutoff,
        cutoff_env=None,
        prereg_path=None,
        allow_fresh_start=False,
    )
    assert rc == producer.EXIT_REFUSED
    status = json.loads(paths["status"].read_text())
    assert status["state"] == "refused_journal_identity_changed"


# ---------------------------------------------------------------------------
# P7 — refused_mode_mixing
# ---------------------------------------------------------------------------
def test_producer_refuses_on_mode_mixing(tmp_path):
    cutoff_ms = 1_745_000_000_000
    cutoff = _iso_utc(cutoff_ms)
    ev = _make_create_event(
        market_id="M1",
        created_at_ms=cutoff_ms + 1000,
        window_start_iso=_iso_utc(cutoff_ms + 1000),
    )
    # Seed the forward source file with a row whose source_origin=="replay".
    replay_row = {
        "market_id": "OLD",
        "source_origin": "replay",
    }
    rc, paths = _invoke_once(
        tmp_path,
        mode="forward",
        events=[ev],
        cutoff_cli=cutoff,
        source_seed=[replay_row],
        # Missing cursor + non-empty output would normally trip P5;
        # pass allow_fresh_start so we isolate the P7 failure mode.
        allow_fresh_start=True,
    )
    assert rc == producer.EXIT_REFUSED
    status = json.loads(paths["status"].read_text())
    assert status["state"] == "refused_mode_mixing"


# ---------------------------------------------------------------------------
# P8 + universe + core behavior
# ---------------------------------------------------------------------------
def test_producer_rejects_pre_cutoff_row(tmp_path):
    cutoff_ms = 1_745_000_000_000
    cutoff = _iso_utc(cutoff_ms)
    pre = _make_create_event(
        market_id="PRE",
        created_at_ms=cutoff_ms - 1000,
        window_start_iso=_iso_utc(cutoff_ms - 1000),
    )
    post = _make_create_event(
        market_id="POST",
        created_at_ms=cutoff_ms + 1000,
        window_start_iso=_iso_utc(cutoff_ms + 1000),
    )
    rc, paths = _invoke_once(
        tmp_path,
        events=[pre, post],
        cutoff_cli=cutoff,
    )
    assert rc == producer.EXIT_OK, _read_status(paths)
    rows = _read_jsonl(paths["source"])
    assert [r["market_id"] for r in rows] == ["POST"]
    status = _read_status(paths)
    assert status["rejected_pre_cutoff"] == 1
    # The pre-cutoff row is written to the forward-rejects audit file.
    rejects = _read_jsonl(paths["forward_rejects"])
    assert len(rejects) == 1
    assert rejects[0]["market_id"] == "PRE"
    assert rejects[0]["cutoff_reject_reason"] == "pre_cutoff"


def test_producer_enforces_btc_5m_universe(tmp_path):
    cutoff_ms = 1_745_000_000_000
    cutoff = _iso_utc(cutoff_ms)
    ws = _iso_utc(cutoff_ms + 1000)
    evs = [
        _make_create_event(
            market_id="BTC_5M",
            created_at_ms=cutoff_ms + 1000,
            window_start_iso=ws,
            slug="crypto-btc-updown-5m-x",
            asset="btc",
            duration_minutes=5,
        ),
        _make_create_event(
            market_id="ETH_5M",
            created_at_ms=cutoff_ms + 2000,
            window_start_iso=ws,
            slug="crypto-eth-updown-5m-x",
            asset="eth",
            duration_minutes=5,
        ),
        _make_create_event(
            market_id="BTC_15M",
            created_at_ms=cutoff_ms + 3000,
            window_start_iso=ws,
            slug="crypto-btc-updown-15m-x",
            asset="btc",
            duration_minutes=15,
        ),
        _make_create_event(
            market_id="BTC_DAILY",
            created_at_ms=cutoff_ms + 4000,
            window_start_iso=ws,
            slug="crypto-btc-daily-x",
            asset="btc",
            duration_minutes=1440,
        ),
    ]
    rc, paths = _invoke_once(
        tmp_path, events=evs, cutoff_cli=cutoff
    )
    assert rc == producer.EXIT_OK
    rows = _read_jsonl(paths["source"])
    assert [r["market_id"] for r in rows] == ["BTC_5M"]
    # Non-matches go to the filtered audit file.
    filtered = _read_jsonl(paths["filtered"])
    ids = {r["market_id"] for r in filtered}
    assert ids == {"ETH_5M", "BTC_15M", "BTC_DAILY"}
    # Reject reasons are populated.
    for r in filtered:
        assert r["filter_reject_reason"] in {
            "asset_mismatch",
            "window_mismatch",
            "duration_mismatch",
            "multi_reason",
        }
    status = _read_status(paths)
    assert status["rejected_universe"] == 3


def test_producer_writes_source_origin_forward(tmp_path):
    cutoff_ms = 1_745_000_000_000
    cutoff = _iso_utc(cutoff_ms)
    evs = [
        _make_create_event(
            market_id=f"M{i}",
            created_at_ms=cutoff_ms + 1000 * (i + 1),
            window_start_iso=_iso_utc(cutoff_ms + 1000 * (i + 1)),
        )
        for i in range(3)
    ]
    rc, paths = _invoke_once(tmp_path, events=evs, cutoff_cli=cutoff)
    assert rc == producer.EXIT_OK
    rows = _read_jsonl(paths["source"])
    assert len(rows) == 3
    for r in rows:
        assert r["source_origin"] == "forward"


def test_producer_cursor_survives_restart(tmp_path):
    """Two events in the journal; run once, then mutate cursor to mid-stream
    and run again — the already-consumed row must not be re-emitted."""
    cutoff_ms = 1_745_000_000_000
    cutoff = _iso_utc(cutoff_ms)
    first = _make_create_event(
        market_id="FIRST",
        created_at_ms=cutoff_ms + 1000,
        window_start_iso=_iso_utc(cutoff_ms + 1000),
    )
    second = _make_create_event(
        market_id="SECOND",
        created_at_ms=cutoff_ms + 2000,
        window_start_iso=_iso_utc(cutoff_ms + 2000),
    )
    rc, paths = _invoke_once(
        tmp_path,
        events=[first, second],
        cutoff_cli=cutoff,
    )
    assert rc == producer.EXIT_OK
    rows_1 = _read_jsonl(paths["source"])
    assert [r["market_id"] for r in rows_1] == ["FIRST", "SECOND"]

    # Restart without touching any file (cursor already persisted). The
    # second run must NOT re-emit anything because cursor is at EOF and
    # no new lines have been appended.
    rc2 = producer.run_once(
        mode="forward",
        journal_path=paths["journal"],
        source_path=paths["source"],
        status_path=paths["status"],
        cursor_path=paths["cursor"],
        filtered_path=paths["filtered"],
        forward_rejects_path=paths["forward_rejects"],
        cutoff_cli=cutoff,
        cutoff_env=None,
        prereg_path=None,
        allow_fresh_start=False,
    )
    assert rc2 == producer.EXIT_OK
    rows_2 = _read_jsonl(paths["source"])
    assert rows_2 == rows_1  # no duplicates appended
    # Cursor should be at EOF.
    cursor = json.loads(paths["cursor"].read_text())
    filesize = paths["journal"].stat().st_size
    assert cursor["cursor_bytes"] == filesize


def test_producer_refused_count_monotonic(tmp_path):
    """Pre-cutoff and universe refusals increase across ticks, never
    decrease."""
    cutoff_ms = 1_745_000_000_000
    cutoff = _iso_utc(cutoff_ms)
    # First tick: one pre-cutoff and one universe-reject.
    pre = _make_create_event(
        market_id="PRE",
        created_at_ms=cutoff_ms - 1000,
        window_start_iso=_iso_utc(cutoff_ms - 1000),
    )
    eth = _make_create_event(
        market_id="ETH",
        created_at_ms=cutoff_ms + 1000,
        window_start_iso=_iso_utc(cutoff_ms + 1000),
        slug="crypto-eth-updown-5m-x",
        asset="eth",
    )
    rc, paths = _invoke_once(
        tmp_path, events=[pre, eth], cutoff_cli=cutoff
    )
    assert rc == producer.EXIT_OK
    s1 = _read_status(paths)
    assert s1["rejected_pre_cutoff"] == 1
    assert s1["rejected_universe"] == 1

    # Append more rows to the journal.
    more_pre = _make_create_event(
        market_id="PRE2",
        created_at_ms=cutoff_ms - 500,
        window_start_iso=_iso_utc(cutoff_ms - 500),
    )
    with paths["journal"].open("a") as f:
        f.write(json.dumps(more_pre, sort_keys=True) + "\n")

    # Second tick.
    rc2 = producer.run_once(
        mode="forward",
        journal_path=paths["journal"],
        source_path=paths["source"],
        status_path=paths["status"],
        cursor_path=paths["cursor"],
        filtered_path=paths["filtered"],
        forward_rejects_path=paths["forward_rejects"],
        cutoff_cli=cutoff,
        cutoff_env=None,
        prereg_path=None,
        allow_fresh_start=False,
    )
    assert rc2 == producer.EXIT_OK
    s2 = _read_status(paths)
    # Each tick's status is a fresh counter snapshot over the LINES that
    # tick scanned. For monotonicity we check that the cumulative reject
    # audit files grew (not shrunk).
    pre_rejects = _read_jsonl(paths["forward_rejects"])
    assert len(pre_rejects) == 2  # PRE from tick 1 + PRE2 from tick 2
    filtered = _read_jsonl(paths["filtered"])
    assert len(filtered) == 1  # ETH from tick 1
    # And that the latest tick's status reflects non-negative counts.
    assert s2["rejected_pre_cutoff"] >= 0
    assert s2["rejected_universe"] >= 0


# ---------------------------------------------------------------------------
# resolve_cutoff unit coverage (pure function, exercised via _invoke_once
# tests already but worth isolating).
# ---------------------------------------------------------------------------
def test_resolve_cutoff_all_agree_ok():
    cli = "2026-04-22T00:00:00+00:00"
    iso, src = producer.resolve_cutoff(cli, cli, cli)
    assert iso == cli
    assert src == "cli"


def test_resolve_cutoff_env_only_ok():
    env = "2026-04-22T00:00:00+00:00"
    iso, src = producer.resolve_cutoff(None, env, None)
    assert iso == env
    assert src == "env"


def test_resolve_cutoff_prereg_only_ok():
    p = "2026-04-22T00:00:00+00:00"
    iso, src = producer.resolve_cutoff(None, None, p)
    assert iso == p
    assert src == "prereg"


def test_resolve_cutoff_conflict_raises():
    with pytest.raises(producer.CutoffResolutionError) as exc:
        producer.resolve_cutoff(
            "2026-04-22T00:00:00+00:00",
            "2026-04-21T00:00:00+00:00",
            None,
        )
    assert exc.value.status == "refused_cutoff_conflict"


def test_resolve_cutoff_missing_raises():
    with pytest.raises(producer.CutoffResolutionError) as exc:
        producer.resolve_cutoff(None, None, None)
    assert exc.value.status == "refused_no_cutoff"


def test_resolve_cutoff_malformed_raises():
    with pytest.raises(producer.CutoffResolutionError) as exc:
        producer.resolve_cutoff("not a date", None, None)
    assert exc.value.status == "refused_cutoff_malformed"


# ---------------------------------------------------------------------------
# Universe classifier unit tests
# ---------------------------------------------------------------------------
def test_classify_universe_accepts_btc_5m():
    order = {
        "asset": "btc",
        "slug": "crypto-btc-updown-5m-x",
        "duration_minutes": 5,
    }
    assert producer.classify_universe_reject(order) is None


def test_classify_universe_rejects_eth():
    order = {
        "asset": "eth",
        "slug": "crypto-eth-updown-5m-x",
        "duration_minutes": 5,
    }
    assert producer.classify_universe_reject(order) == "asset_mismatch"


def test_classify_universe_rejects_daily():
    order = {
        "asset": "btc",
        "slug": "crypto-btc-daily-x",
        "duration_minutes": 1440,
    }
    # Two failures: slug AND duration. Should return multi_reason.
    assert producer.classify_universe_reject(order) == "multi_reason"


def test_classify_universe_rejects_missing_duration():
    order = {
        "asset": "btc",
        "slug": "crypto-btc-updown-5m-x",
    }
    assert (
        producer.classify_universe_reject(order) == "duration_mismatch"
    )
