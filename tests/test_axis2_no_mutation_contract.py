"""Tests for the axis-2 no-mutation contract (Stage 3 / P0-C, 2026-04-28).

Specification: ``Upload/claude_axis2_no_mutation_contract_spec_2026-04-28.md``

This file defines the mechanical guarantees that prevent the production
JSONL files (``data/wave2_shadow_alpha_axis2*.jsonl``) from being silently
rewritten / deduped / truncated.  The contracts under test here:

C1  — append-only mode discipline (mode is ``"a"`` / ``"ab"`` only)
C2  — single-writer ``fcntl.flock(LOCK_EX | LOCK_NB)`` per JSONL
C7  — defense in depth on top of the watchdog ``process_pattern``
C8  — resolver refuses to write to its own predictions path

Also under test: a unique-temp atomic write helper promoted from the
Stage 2 resolver fix (``_atomic_write_json``) so all four producers
share the same race-free implementation.

All tests use ``tmp_path``; no production JSONL is read or modified.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

# Module under test (will be created in this stage).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wave2_shadow_alpha_no_mutation_guard as G  # noqa: E402


# ---------------------------------------------------------------------------
# Exit codes (numeric, distinct so the watchdog can classify)
# ---------------------------------------------------------------------------


def test_exit_codes_are_distinct_and_nonzero() -> None:
    """The contract publishes three distinct exit codes for the watchdog
    to discriminate between collision, prefix mutation, and path
    invariant violations."""
    assert G.EXIT_DUPLICATE_WRITER != 0
    assert G.EXIT_RAW_MUTATION != 0
    assert G.EXIT_PATH_INVARIANT != 0
    assert len({
        G.EXIT_DUPLICATE_WRITER,
        G.EXIT_RAW_MUTATION,
        G.EXIT_PATH_INVARIANT,
    }) == 3


# ---------------------------------------------------------------------------
# C2 — single-writer fcntl.flock
# ---------------------------------------------------------------------------


def test_acquire_writer_lock_returns_open_handle(tmp_path: Path) -> None:
    """``acquire_writer_lock`` must return an open file object whose FD
    holds an exclusive non-blocking lock on the target.  The handle
    must be kept alive by the caller for the lifetime of the process
    (releasing the FD releases the lock)."""
    target = tmp_path / "predictions.jsonl"
    target.write_text("")  # empty append-only file

    handle = G.acquire_writer_lock(target)
    try:
        assert hasattr(handle, "fileno")
        # Verify the lock is held by attempting a second non-blocking
        # acquire on a NEW file handle for the same path — should fail.
        import fcntl
        second = open(target, "ab")  # noqa: SIM115 — closed in finally
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            second.close()
    finally:
        handle.close()


def test_second_writer_raises_duplicate_writer_error(tmp_path: Path) -> None:
    """Two callers in the same process trying to acquire the same JSONL
    lock must result in the second raising ``DuplicateWriterError``
    (a ``SystemExit`` with code ``EXIT_DUPLICATE_WRITER`` so the
    watchdog can classify it)."""
    target = tmp_path / "predictions.jsonl"
    target.write_text("")

    first = G.acquire_writer_lock(target)
    try:
        with pytest.raises(SystemExit) as info:
            G.acquire_writer_lock(target)
        assert info.value.code == G.EXIT_DUPLICATE_WRITER
    finally:
        first.close()


def test_lock_is_released_when_handle_closed(tmp_path: Path) -> None:
    """Closing the lock handle must release the lock so that a
    subsequent acquirer succeeds (i.e., a clean shutdown frees the
    lock)."""
    target = tmp_path / "predictions.jsonl"
    target.write_text("")

    h1 = G.acquire_writer_lock(target)
    h1.close()
    h2 = G.acquire_writer_lock(target)
    h2.close()


# ---------------------------------------------------------------------------
# C2 / append-only growth check
# ---------------------------------------------------------------------------


def test_snapshot_jsonl_records_size_sha_line_count(tmp_path: Path) -> None:
    target = tmp_path / "predictions.jsonl"
    target.write_text("a\nb\nc\n")

    snap = G.snapshot_jsonl(target)
    assert snap["size_bytes"] == 6
    assert snap["line_count"] == 3
    assert isinstance(snap["sha256"], str) and len(snap["sha256"]) == 64


def test_verify_append_only_passes_on_pure_growth(tmp_path: Path) -> None:
    """Appending bytes to the end (no prefix change) must pass."""
    target = tmp_path / "predictions.jsonl"
    target.write_text("line1\nline2\n")
    snap = G.snapshot_jsonl(target)

    with target.open("ab") as f:
        f.write(b"line3\n")

    # Should NOT raise.
    G.verify_append_only(target, snap)


def test_verify_append_only_refuses_on_size_regression(tmp_path: Path) -> None:
    """Shrinking the file (truncate) is the v0.2b mutation signature
    (snapshot=23, current=3).  Must raise ``RawMutationError``."""
    target = tmp_path / "predictions.jsonl"
    target.write_text("line1\nline2\nline3\n")
    snap = G.snapshot_jsonl(target)
    target.write_text("line1\n")  # shrink

    with pytest.raises(G.RawMutationError, match="(?i)size.*regress|shrunk"):
        G.verify_append_only(target, snap)


def test_verify_append_only_refuses_on_prefix_mutation(tmp_path: Path) -> None:
    """In-place dedup that keeps row count identical but rewrites the
    bytes is the v0.2 mutation signature (snapshot SHA-256 of first N
    bytes differs from current's first N bytes).  Must raise."""
    target = tmp_path / "predictions.jsonl"
    target.write_text("line1\nline2\nline3\n")
    snap = G.snapshot_jsonl(target)
    # Same length, different content in the prefix.
    target.write_text("LINE1\nline2\nline3\n")

    with pytest.raises(G.RawMutationError, match="(?i)prefix.*mismatch|in-place"):
        G.verify_append_only(target, snap)


def test_verify_append_only_passes_on_unchanged_file(tmp_path: Path) -> None:
    target = tmp_path / "predictions.jsonl"
    target.write_text("a\nb\n")
    snap = G.snapshot_jsonl(target)
    G.verify_append_only(target, snap)


def test_verify_append_only_passes_on_empty_baseline(tmp_path: Path) -> None:
    """A producer that starts with an empty file and then appends is
    the normal cold-start case.  Must succeed."""
    target = tmp_path / "predictions.jsonl"
    target.touch()  # empty
    snap = G.snapshot_jsonl(target)
    target.write_text("first row\n")
    G.verify_append_only(target, snap)


# ---------------------------------------------------------------------------
# Refusal-state status JSON
# ---------------------------------------------------------------------------


def test_mark_refused_raw_mutation_writes_state(tmp_path: Path) -> None:
    """When a producer refuses to start because the file mutated under
    it, it must publish ``state="refused_raw_mutation"`` in its status
    JSON so the watchdog and dashboard can see the refusal."""
    status = tmp_path / "status.json"
    G.mark_refused_raw_mutation(
        status, reason="prefix sha mismatch on predictions.jsonl"
    )
    body = json.loads(status.read_text())
    assert body["state"] == "refused_raw_mutation"
    assert "prefix sha" in body["reason"]
    assert "heartbeat_utc" in body


# ---------------------------------------------------------------------------
# Atomic JSON write — unique temp filenames (Stage 2 fix promoted)
# ---------------------------------------------------------------------------


def test_atomic_write_json_uses_unique_temp_filenames(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "cursor.json"
    seen: list[str] = []
    real_replace = G.os.replace

    def spy(src, dst):
        seen.append(str(src))
        return real_replace(src, dst)

    monkeypatch.setattr(G.os, "replace", spy)
    G.atomic_write_json(target, {"i": 1})
    G.atomic_write_json(target, {"i": 2})
    assert len(seen) == 2 and seen[0] != seen[1]


def test_atomic_write_json_concurrent_no_filenotfound(tmp_path: Path) -> None:
    target = tmp_path / "cursor.json"
    errors: list[Exception] = []
    barrier = threading.Barrier(20)

    def writer(i: int) -> None:
        try:
            barrier.wait(timeout=5)
            for _ in range(8):
                G.atomic_write_json(target, {"writer": i})
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    summary = ", ".join(f"{type(e).__name__}: {e}" for e in errors[:3])
    assert errors == [], f"concurrent atomic_write_json raised {len(errors)}: {summary}"


def test_atomic_write_json_no_orphan_tmp_after_success(tmp_path: Path) -> None:
    target = tmp_path / "cursor.json"
    for i in range(20):
        G.atomic_write_json(target, {"i": i})
    leftover = sorted(p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp"))
    assert leftover == []


# ---------------------------------------------------------------------------
# Append-only mode discipline (C1) — AST grep across producers
# ---------------------------------------------------------------------------


_PRODUCER_SCRIPTS = (
    "scripts/wave2_shadow_alpha_v0.py",
    "scripts/wave2_shadow_alpha_axis2b_runner.py",
    "scripts/wave2_shadow_alpha_axis2_merger.py",
    "scripts/wave2_shadow_alpha_resolver.py",
)

_CANONICAL_JSONL_BASENAMES = (
    "wave2_shadow_alpha_axis2_source.jsonl",
    "wave2_shadow_alpha_axis2_predictions.jsonl",
    "wave2_shadow_alpha_axis2_resolutions.jsonl",
    "wave2_shadow_alpha_axis2b_predictions.jsonl",
    "wave2_shadow_alpha_axis2b_resolutions.jsonl",
)


def test_no_producer_opens_canonical_jsonl_in_write_mode() -> None:
    """C1: every producer opens the five canonical JSONLs only in
    ``"a"`` or ``"ab"`` mode.  ``"w"``, ``"r+"``, ``"w+"``, ``"wb"``,
    ``"a+"`` are forbidden when the path resolves to one of the
    canonical JSONL basenames.

    This is a static AST-style scan: we look for ``open(<path>, <mode>)``
    or ``Path.open(<mode>)`` where mode is forbidden AND the lexical
    context within the same line / immediately preceding lines mentions
    a canonical JSONL basename.  Status / cursor JSON tmp writes that
    happen to use ``"w"`` are allowed (they go through
    ``_atomic_write_json`` against ``*.tmp`` paths).
    """
    import re

    repo_root = Path(__file__).resolve().parent.parent
    forbidden_modes = ("w", "r+", "w+", "wb", "a+")
    mode_alt = "|".join(re.escape(m) for m in forbidden_modes)
    pattern = re.compile(rf"open\(\s*[^,)]+\s*,\s*[\"']({mode_alt})[\"']")

    canonical_re = re.compile(
        r"wave2_shadow_alpha_(axis2_(source|predictions|resolutions)|"
        r"axis2b_(predictions|resolutions))\.jsonl"
    )

    violations: list[tuple[str, int, str]] = []
    for rel in _PRODUCER_SCRIPTS:
        text = (repo_root / rel).read_text()
        lines = text.splitlines()
        for lineno, line in enumerate(lines, 1):
            if not pattern.search(line):
                continue
            # Look in a 3-line window around the open() for a canonical
            # JSONL basename reference.  Conservative — false positives
            # are tolerable, false negatives are the failure mode.
            window_start = max(0, lineno - 4)
            window = "\n".join(lines[window_start:lineno + 1])
            if canonical_re.search(window):
                violations.append((rel, lineno, line.strip()))

    assert violations == [], (
        "Producers MUST NOT open canonical JSONLs in a write mode that "
        "could truncate.  Use 'a' / 'ab' (append) or atomic_write_json "
        "(for status / cursor JSON only).  Violations:\n"
        + "\n".join(f"  {p}:{ln}  {s}" for p, ln, s in violations)
    )


# ---------------------------------------------------------------------------
# C8 — resolver path invariant
# ---------------------------------------------------------------------------


def test_resolver_refuses_predictions_path_as_resolutions_target(
    tmp_path: Path,
) -> None:
    """The resolver MUST refuse to start if its ``--resolutions`` arg
    equals its ``--predictions`` arg (or any other JSONL).  This
    prevents a future copy-paste bug from rewriting predictions."""
    repo_root = Path(__file__).resolve().parent.parent
    resolver = repo_root / "scripts" / "wave2_shadow_alpha_resolver.py"

    pred = tmp_path / "data" / "wave2_shadow_alpha_axis2_predictions.jsonl"
    pred.parent.mkdir(parents=True, exist_ok=True)
    pred.write_text("")

    out = subprocess.run(
        [
            sys.executable,
            str(resolver),
            "--mode",
            "forward",
            "--predictions",
            str(pred),
            "--resolutions",
            str(pred),  # same path = invariant violation
            "--status",
            str(tmp_path / "status.json"),
            "--cursor",
            str(tmp_path / "cursor.json"),
            "--resolver-commit-sha",
            "deadbee",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        env={
            **os.environ,
            "PYTHONPATH": f"{repo_root}/src:{repo_root}/scripts",
        },
    )
    assert out.returncode != 0, (
        f"resolver did not refuse same predictions/resolutions path; "
        f"stdout={out.stdout!r} stderr={out.stderr!r}"
    )
    assert "EXIT_PATH_INVARIANT" in (out.stdout + out.stderr) or (
        "predictions" in (out.stdout + out.stderr).lower()
    ), (
        "resolver refused but did not report EXIT_PATH_INVARIANT or any "
        "diagnostic about the predictions path; stderr=" + out.stderr
    )


# ---------------------------------------------------------------------------
# Status / cursor atomic writes still work after the contract lands
# ---------------------------------------------------------------------------


def test_status_and_cursor_atomic_writes_still_pass_through(
    tmp_path: Path,
) -> None:
    """C2 must NOT block status / cursor JSON writes — those use
    ``atomic_write_json`` (rename via ``os.replace``), not append, and
    are not subject to the writer-lock contract."""
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    G.atomic_write_json(status, {"state": "running"})
    G.atomic_write_json(cursor, {"line": 1})
    assert json.loads(status.read_text())["state"] == "running"
    assert json.loads(cursor.read_text())["line"] == 1


# ===========================================================================
# Stage 3b 2026-04-28 — Codex review findings 1 and 2 (open from Stage 3a)
# ===========================================================================
#
# Finding 1 (P1): Stage 3a snapshot_jsonl / verify_append_only helpers were
# present but never wired into producer writer paths.  Stage 3b wires them
# into all four producers' main() + run_live / run_once paths so an
# in-place edit, truncate, or external dedupe is caught with
# EXIT_RAW_MUTATION = 71 + state="refused_raw_mutation".
#
# Finding 2 (P1): Stage 3a guard imports were wrapped in
# ``try/except ImportError: continue without protection`` — silent
# fall-through to legacy unprotected mode.  Stage 3b makes the guard
# import REQUIRED — producers refuse to start with EXIT_NO_MUTATION_GUARD_MISSING
# = 73 + state="refused_no_mutation_guard_missing" if the guard module
# cannot be imported.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Finding 1 — exit code is published and distinct
# ---------------------------------------------------------------------------


def test_exit_no_mutation_guard_missing_is_distinct() -> None:
    """The Stage 3b exit code must be distinct from the existing
    no-mutation exit codes so the watchdog can classify the refusal
    as 'guard missing' (operator setup bug) rather than 'guard fired'
    (real mutation event)."""
    assert G.EXIT_NO_MUTATION_GUARD_MISSING != 0
    assert len({
        G.EXIT_DUPLICATE_WRITER,
        G.EXIT_RAW_MUTATION,
        G.EXIT_PATH_INVARIANT,
        G.EXIT_NO_MUTATION_GUARD_MISSING,
    }) == 4


# ---------------------------------------------------------------------------
# Finding 1 — every producer wires snapshot_jsonl + verify_append_only
# (static AST grep across all four)
# ---------------------------------------------------------------------------


_PRODUCER_MAP = {
    "v0": "scripts/wave2_shadow_alpha_v0.py",
    "axis2b_runner": "scripts/wave2_shadow_alpha_axis2b_runner.py",
    "merger": "scripts/wave2_shadow_alpha_axis2_merger.py",
    "resolver": "scripts/wave2_shadow_alpha_resolver.py",
}


@pytest.mark.parametrize("producer,rel", list(_PRODUCER_MAP.items()))
def test_producer_calls_snapshot_jsonl(producer: str, rel: str) -> None:
    """Each producer MUST call ``snapshot_jsonl`` somewhere in its
    main() startup path so the no-mutation contract has a baseline to
    compare against.  Pure-text grep is sufficient — wiring tests
    elsewhere prove the call is on the live path."""
    repo_root = Path(__file__).resolve().parent.parent
    src = (repo_root / rel).read_text()
    assert "snapshot_jsonl" in src, (
        f"{producer}: {rel} does not call snapshot_jsonl; the no-mutation "
        f"contract has no baseline to verify against"
    )


@pytest.mark.parametrize("producer,rel", list(_PRODUCER_MAP.items()))
def test_producer_calls_verify_append_only(producer: str, rel: str) -> None:
    """Each producer MUST call ``verify_append_only`` somewhere in its
    write path so a shrink / prefix mutation is caught at runtime.
    Pure-text grep is sufficient — wiring tests elsewhere prove the
    call is on the live path."""
    repo_root = Path(__file__).resolve().parent.parent
    src = (repo_root / rel).read_text()
    assert "verify_append_only" in src, (
        f"{producer}: {rel} does not call verify_append_only; the "
        f"no-mutation contract is helper-only, not enforced"
    )


@pytest.mark.parametrize("producer,rel", list(_PRODUCER_MAP.items()))
def test_producer_publishes_refused_raw_mutation(
    producer: str, rel: str,
) -> None:
    """Each producer MUST publish ``state="refused_raw_mutation"`` to
    its status JSON when the no-mutation guard fires.  Static grep
    catches misspellings (a pure exit-code-71 with the wrong state
    name would not surface to the dashboard's watchdog overlay)."""
    repo_root = Path(__file__).resolve().parent.parent
    src = (repo_root / rel).read_text()
    assert "refused_raw_mutation" in src, (
        f"{producer}: {rel} does not publish state=refused_raw_mutation; "
        f"the dashboard's watchdog overlay cannot classify the refusal"
    )


# ---------------------------------------------------------------------------
# Finding 1 — runtime tests: run_live / run_once exits 71 on RawMutationError
# ---------------------------------------------------------------------------


def test_v0_run_live_returns_exit_raw_mutation_on_predictions_truncation(
    tmp_path: Path, monkeypatch
) -> None:
    """End-to-end verify: pre-fill predictions JSONL, snapshot it, then
    truncate the file (simulating external mutation), drive run_live one
    iteration, and prove it returns EXIT_RAW_MUTATION + writes
    ``state="refused_raw_mutation"`` to status JSON."""
    import wave2_shadow_alpha_v0 as v0  # noqa: WPS433

    pred = tmp_path / "predictions.jsonl"
    pred.write_text(
        json.dumps({"market_id": "OLD_BTC", "predicted_side": "UP"}) + "\n"
    )

    snap = G.snapshot_jsonl(pred)
    # Externally truncate the file (this is the v0.2 27-Apr orphan-race
    # signature: 166 → fewer lines after dedup).
    pred.write_text("")

    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    src = tmp_path / "source.jsonl"
    src.write_text("")

    cfg = v0.LiveRunConfig(
        source_path=str(src),
        predictions_path=str(pred),
        status_path=str(status),
        cursor_path=str(cursor),
        prereg_path="",
        t_live_cutoff_utc="2026-04-22T00:00:00+00:00",
        prereg_git_blob_sha="0" * 40,
        prereg_commit_sha=None,
        poll_interval_s=0.01,
        heartbeat_interval_s=60.0,
        max_runtime_s=0.1,
        warmup_timeout_s=10.0,
        warmup_min_events=0,
        predictions_snapshot=snap,
    )

    rc = v0.run_live(cfg)
    assert rc == G.EXIT_RAW_MUTATION, (
        f"v0.run_live should refuse with EXIT_RAW_MUTATION on truncation; "
        f"got rc={rc}"
    )
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_raw_mutation", (
        f"status JSON must publish state=refused_raw_mutation; got {body!r}"
    )


def test_axis2b_runner_run_live_returns_exit_raw_mutation_on_truncation(
    tmp_path: Path,
) -> None:
    """End-to-end verify: same pattern as v0 above but for axis2b_runner.
    The v0.2b 27-Apr 23-row truncation signature is the original
    motivation."""
    import wave2_shadow_alpha_axis2b_runner as r  # noqa: WPS433

    pred = tmp_path / "axis2b_predictions.jsonl"
    pred.write_text(
        json.dumps({"market_id": "OLD", "variant": "axis2b"}) + "\n"
    )

    snap = G.snapshot_jsonl(pred)
    pred.write_text("")  # truncate

    status = tmp_path / "axis2b_status.json"
    cursor = tmp_path / "axis2b_cursor.json"
    src = tmp_path / "source.jsonl"
    src.write_text("")

    cfg = r.LiveRunConfig(
        source_path=str(src),
        predictions_path=str(pred),
        status_path=str(status),
        cursor_path=str(cursor),
        t_live_cutoff_utc="2026-04-26T00:00:00+00:00",
        poll_interval_s=0.01,
        heartbeat_interval_s=60.0,
        max_runtime_s=0.1,
        predictions_snapshot=snap,
    )

    rc = r.run_live(cfg)
    assert rc == G.EXIT_RAW_MUTATION, (
        f"axis2b_runner.run_live should refuse with EXIT_RAW_MUTATION on "
        f"truncation; got rc={rc}"
    )
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_raw_mutation", (
        f"status JSON must publish state=refused_raw_mutation; got {body!r}"
    )


def test_resolver_run_once_returns_exit_raw_mutation_on_resolutions_truncation(
    tmp_path: Path,
) -> None:
    """End-to-end verify: pre-fill resolutions JSONL, snapshot, truncate,
    then drive run_once with a stub fetcher.  Proves the resolver checks
    the snapshot AT THE START of run_once (i.e., before any read of
    predictions).  EXIT_RAW_MUTATION + state="refused_raw_mutation"."""
    import wave2_shadow_alpha_resolver as resolver  # noqa: WPS433

    pred = tmp_path / "axis2_predictions.jsonl"
    pred.write_text("")  # empty predictions = no-op pass otherwise
    res = tmp_path / "axis2_resolutions.jsonl"
    res.write_text(
        json.dumps({"market_id": "X", "resolved_outcome": 1}) + "\n"
    )
    snap = G.snapshot_jsonl(res)
    res.write_text("")  # truncate

    status = tmp_path / "resolver_status.json"
    cursor = tmp_path / "resolver_cursor.json"

    paths = resolver.ResolverPaths(
        predictions=pred,
        resolutions=res,
        status=status,
        cursor=cursor,
    )

    rc = resolver.run_once(
        mode="forward",
        paths=paths,
        adapter=_StubAdapter(),
        binance_kline_fetcher=lambda *a, **kw: [],
        clob_book_fetcher=None,
        now_ms=0,
        resolver_commit_sha="testsha",
        resolutions_snapshot=snap,
    )
    assert rc == G.EXIT_RAW_MUTATION, (
        f"resolver.run_once should refuse with EXIT_RAW_MUTATION on "
        f"resolutions truncation; got rc={rc}"
    )
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_raw_mutation"


def test_v0_run_live_returns_exit_raw_mutation_on_prefix_mutation(
    tmp_path: Path,
) -> None:
    """Same length, different bytes — the v0.2 27-Apr in-place dedup
    signature.  v0.run_live must refuse with EXIT_RAW_MUTATION."""
    import wave2_shadow_alpha_v0 as v0  # noqa: WPS433

    pred = tmp_path / "predictions.jsonl"
    pred.write_text(
        json.dumps({"market_id": "OLD_BTC"}) + "\n"
    )
    snap = G.snapshot_jsonl(pred)
    # Same length, different content (prefix mutation)
    pred.write_bytes(b"X" * len(pred.read_bytes()))

    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    src = tmp_path / "source.jsonl"
    src.write_text("")

    cfg = v0.LiveRunConfig(
        source_path=str(src),
        predictions_path=str(pred),
        status_path=str(status),
        cursor_path=str(cursor),
        prereg_path="",
        t_live_cutoff_utc="2026-04-22T00:00:00+00:00",
        prereg_git_blob_sha="0" * 40,
        prereg_commit_sha=None,
        poll_interval_s=0.01,
        heartbeat_interval_s=60.0,
        max_runtime_s=0.1,
        warmup_timeout_s=10.0,
        warmup_min_events=0,
        predictions_snapshot=snap,
    )
    rc = v0.run_live(cfg)
    assert rc == G.EXIT_RAW_MUTATION
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_raw_mutation"


def test_v0_run_live_passes_when_predictions_unchanged_or_grown(
    tmp_path: Path,
) -> None:
    """Sanity check: when the predictions file has only grown (or stayed
    the same), run_live must NOT refuse.  Empty source means the loop
    times out via max_runtime_s and returns 0."""
    import wave2_shadow_alpha_v0 as v0  # noqa: WPS433

    pred = tmp_path / "predictions.jsonl"
    pred.write_text("")  # empty baseline
    snap = G.snapshot_jsonl(pred)

    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    src = tmp_path / "source.jsonl"
    src.write_text("")

    cfg = v0.LiveRunConfig(
        source_path=str(src),
        predictions_path=str(pred),
        status_path=str(status),
        cursor_path=str(cursor),
        prereg_path="",
        t_live_cutoff_utc="2026-04-22T00:00:00+00:00",
        prereg_git_blob_sha="0" * 40,
        prereg_commit_sha=None,
        poll_interval_s=0.01,
        heartbeat_interval_s=60.0,
        max_runtime_s=0.1,
        warmup_timeout_s=10.0,
        warmup_min_events=0,
        predictions_snapshot=snap,
    )
    rc = v0.run_live(cfg)
    assert rc == 0, f"unmutated run should return 0; got {rc}"


# ---------------------------------------------------------------------------
# Finding 1 — merger refuses with EXIT_RAW_MUTATION on source.jsonl mutation
# ---------------------------------------------------------------------------


def test_merger_main_returns_exit_raw_mutation_on_source_truncation(
    tmp_path: Path, monkeypatch
) -> None:
    """The merger's main() snapshots source.jsonl after acquiring the
    flock.  If the file mutates between snapshot and merger_tick, main
    refuses with EXIT_RAW_MUTATION + state=refused_raw_mutation in the
    status JSON.

    Test approach: monkeypatch ``snapshot_jsonl`` to capture a stale
    snapshot before the file is truncated, then run main().
    """
    import wave2_shadow_alpha_axis2_merger as merger  # noqa: WPS433

    binance_ticks = tmp_path / "binance_ticks.jsonl"
    clob_ticks = tmp_path / "clob_ticks.jsonl"
    source = tmp_path / "source.jsonl"
    status = tmp_path / "merger_status.json"
    cursor = tmp_path / "merger_cursor.json"
    orphan = tmp_path / "orphan_clob.jsonl"

    binance_ticks.write_text("")
    clob_ticks.write_text("")
    # Pre-fill source so we have a baseline non-empty file.
    source.write_text(
        json.dumps({"market_id": "OLD", "source_origin": "forward"}) + "\n"
    )
    truncated_after_snap: dict = {"done": False}

    real_snapshot = G.snapshot_jsonl

    def stale_snapshot(path):
        """Snapshot BEFORE the test's truncation, then truncate so the
        verify_append_only call in main sees a regression."""
        snap = real_snapshot(path)
        if not truncated_after_snap["done"] and Path(path).name == source.name:
            # Truncate to simulate external mutation between snap and verify
            Path(path).write_text("")
            truncated_after_snap["done"] = True
        return snap

    monkeypatch.setattr(merger, "_import_no_mutation_guard", lambda: G)
    # Patch the snapshot helper inside the guard module so the stale-snap
    # closure runs.
    monkeypatch.setattr(G, "snapshot_jsonl", stale_snapshot)

    rc = merger.main([
        "--mode", "forward",
        "--binance-ticks", str(binance_ticks),
        "--clob-ticks", str(clob_ticks),
        "--source", str(source),
        "--status", str(status),
        "--cursor", str(cursor),
        "--orphan-clob", str(orphan),
        "--t-live-cutoff-utc", "2026-04-24T09:58:16Z",
        "--once-mode",
    ])
    assert rc == G.EXIT_RAW_MUTATION, (
        f"merger.main should refuse with EXIT_RAW_MUTATION on source "
        f"truncation; got rc={rc}"
    )
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_raw_mutation", (
        f"status JSON must publish state=refused_raw_mutation; got {body!r}"
    )


# ---------------------------------------------------------------------------
# Finding 2 — guard import failure refuses with refused_no_mutation_guard_missing
# ---------------------------------------------------------------------------


def _force_guard_import_failure(monkeypatch, producer_module) -> None:
    """Force ``producer_module._import_no_mutation_guard`` to return
    ``None`` so we exercise the fail-closed branch without touching the
    actual guard module on disk."""
    monkeypatch.setattr(
        producer_module, "_import_no_mutation_guard", lambda: None
    )


def test_v0_main_refuses_when_no_mutation_guard_missing(
    tmp_path: Path, monkeypatch
) -> None:
    """v0.py main() must refuse with EXIT_NO_MUTATION_GUARD_MISSING if
    the guard cannot be imported — silent fall-through to legacy
    unprotected mode is the failure mode this closes."""
    import wave2_shadow_alpha_v0 as v0  # noqa: WPS433

    pred = tmp_path / "predictions.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    src = tmp_path / "source.jsonl"
    src.write_text("")
    pred.write_text("")
    prereg = tmp_path / "prereg.md"
    prereg.write_text(_minimal_v0_prereg("2026-04-22T00:00:00Z"))

    _force_guard_import_failure(monkeypatch, v0)

    # Use the real prereg blob hash so we don't fail on §14 drift before
    # the guard check runs.
    actual_blob = v0.compute_prereg_blob_sha(str(prereg))
    prereg.write_text(_minimal_v0_prereg(
        "2026-04-22T00:00:00Z", blob_sha=actual_blob
    ))

    rc = v0.main([
        "--section-j-override-confirmed",
        "--prereg-path", str(prereg),
        "--source", str(src),
        "--predictions-path", str(pred),
        "--status-path", str(status),
        "--cursor-path", str(cursor),
        "--warmup-timeout-s", "10",
        "--warmup-min-events", "0",
        "--poll-interval-s", "0.01",
    ])
    assert rc == G.EXIT_NO_MUTATION_GUARD_MISSING, (
        f"v0.main should refuse with EXIT_NO_MUTATION_GUARD_MISSING; "
        f"got rc={rc}"
    )
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_no_mutation_guard_missing", (
        f"status JSON must publish state=refused_no_mutation_guard_missing; "
        f"got {body!r}"
    )


def test_axis2b_runner_main_refuses_when_no_mutation_guard_missing(
    tmp_path: Path, monkeypatch
) -> None:
    """axis2b_runner.py main() must refuse with
    EXIT_NO_MUTATION_GUARD_MISSING if the guard cannot be imported."""
    import wave2_shadow_alpha_axis2b_runner as r  # noqa: WPS433

    src = tmp_path / "source.jsonl"
    src.write_text("")
    pred = tmp_path / "axis2b_predictions.jsonl"
    pred.write_text("")
    status = tmp_path / "axis2b_status.json"
    cursor = tmp_path / "axis2b_cursor.json"

    _force_guard_import_failure(monkeypatch, r)

    rc = r.main([
        "--paper-shadow-confirmed",
        "--source", str(src),
        "--predictions-path", str(pred),
        "--status-path", str(status),
        "--cursor-path", str(cursor),
        "--t-live-cutoff-utc", "2026-04-26T00:00:00Z",
        "--max-runtime-s", "0.1",
    ])
    assert rc == G.EXIT_NO_MUTATION_GUARD_MISSING, (
        f"axis2b_runner.main should refuse with EXIT_NO_MUTATION_GUARD_MISSING; "
        f"got rc={rc}"
    )
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_no_mutation_guard_missing"


def test_merger_main_refuses_when_no_mutation_guard_missing(
    tmp_path: Path, monkeypatch
) -> None:
    """merger.py main() must refuse with EXIT_NO_MUTATION_GUARD_MISSING
    if the guard cannot be imported."""
    import wave2_shadow_alpha_axis2_merger as merger  # noqa: WPS433

    binance_ticks = tmp_path / "binance_ticks.jsonl"
    clob_ticks = tmp_path / "clob_ticks.jsonl"
    source = tmp_path / "source.jsonl"
    status = tmp_path / "merger_status.json"
    cursor = tmp_path / "merger_cursor.json"
    orphan = tmp_path / "orphan_clob.jsonl"
    binance_ticks.write_text("")
    clob_ticks.write_text("")

    _force_guard_import_failure(monkeypatch, merger)

    rc = merger.main([
        "--mode", "forward",
        "--binance-ticks", str(binance_ticks),
        "--clob-ticks", str(clob_ticks),
        "--source", str(source),
        "--status", str(status),
        "--cursor", str(cursor),
        "--orphan-clob", str(orphan),
        "--t-live-cutoff-utc", "2026-04-24T09:58:16Z",
        "--once-mode",
    ])
    assert rc == merger.EXIT_NO_MUTATION_GUARD_MISSING, (
        f"merger.main should refuse with EXIT_NO_MUTATION_GUARD_MISSING; "
        f"got rc={rc}"
    )
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_no_mutation_guard_missing"


def test_resolver_main_refuses_when_no_mutation_guard_missing(
    tmp_path: Path, monkeypatch
) -> None:
    """resolver.py main() must refuse with EXIT_NO_MUTATION_GUARD_MISSING
    if the guard cannot be imported."""
    import wave2_shadow_alpha_resolver as resolver  # noqa: WPS433

    pred = tmp_path / "axis2_predictions.jsonl"
    res = tmp_path / "axis2_resolutions.jsonl"
    status = tmp_path / "resolver_status.json"
    cursor = tmp_path / "resolver_cursor.json"
    pred.write_text("")
    res.write_text("")

    _force_guard_import_failure(monkeypatch, resolver)

    rc = resolver.main([
        "--mode", "forward",
        "--predictions", str(pred),
        "--resolutions", str(res),
        "--status", str(status),
        "--cursor", str(cursor),
        "--resolver-commit-sha", "testsha",
    ])
    assert rc == resolver.EXIT_NO_MUTATION_GUARD_MISSING, (
        f"resolver.main should refuse with EXIT_NO_MUTATION_GUARD_MISSING; "
        f"got rc={rc}"
    )
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_no_mutation_guard_missing"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _minimal_v0_prereg(cutoff: str, blob_sha: str | None = None) -> str:
    """Return the smallest pre-reg markdown that v0.py main() will
    accept past §J / §14 parsing.  Used by the guard-import-failure
    test so it doesn't fall through other gate failures first."""
    blob_field = blob_sha or "0" * 40
    return f"""# Test pre-reg

## 13. Section J Override

OVERRIDE GRANTED

Granted by: tester
Granted at (UTC): 2026-04-22T01:00:00+00:00
Scope: paper-only
Rationale: stage 3b test
Stop condition: kill switch
Launch at t_live_cutoff_utc: {cutoff}

## 14. Holdout Cutoff

t_live_cutoff_utc: {cutoff}
prereg_git_blob_sha: {blob_field}
prereg_commit_sha: {'1' * 40}
prereg_file_path: prereg.md
"""


class _StubAdapter:
    """Minimal UmaAdapter stub for run_once tests where the resolver
    refuses BEFORE any UMA call."""
    def resolve_via_uma(self, *a, **kw):  # noqa: D401, ARG002
        from polybot.research.uma_adapter import UmaResolution, UmaStatus
        return UmaResolution(status=UmaStatus.UNKNOWN, raw=None)


# ===========================================================================
# Stage 3c 2026-04-28 — persisted snapshot chain (Codex finding 6/7)
# ===========================================================================
#
# Stage 3a/3b protected the JSONL files DURING the producer's lifetime.
# Stage 3c persists a sidecar snapshot manifest so that an OFFLINE
# mutation (truncate, dedup, in-place edit while the producer is
# stopped) is detected at the next startup — not silently accepted as
# the new baseline.
#
# 13 test scenarios per the task spec.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Scenario 1: sidecar path is deterministic and lives under
# data/evidence_snapshots/ (or test root equivalent)
# ---------------------------------------------------------------------------


def test_snapshot_sidecar_path_is_deterministic_under_evidence_snapshots(
    tmp_path: Path,
) -> None:
    pred = tmp_path / "data" / "wave2_shadow_alpha_axis2_predictions.jsonl"
    pred.parent.mkdir(parents=True, exist_ok=True)
    pred.write_text("")
    sidecar = G.snapshot_sidecar_path(pred, root=tmp_path)
    assert (
        sidecar
        == tmp_path
        / "data"
        / "evidence_snapshots"
        / "wave2_shadow_alpha_axis2_predictions.jsonl.snapshot.json"
    ), f"sidecar path not deterministic: {sidecar}"
    # Two calls return the same path.
    assert G.snapshot_sidecar_path(pred, root=tmp_path) == sidecar


# ---------------------------------------------------------------------------
# Scenario 2: writing a sidecar records correct fields
# ---------------------------------------------------------------------------


def test_write_persisted_snapshot_records_correct_fields(
    tmp_path: Path,
) -> None:
    pred = tmp_path / "data" / "predictions.jsonl"
    pred.parent.mkdir(parents=True, exist_ok=True)
    pred.write_text("row1\nrow2\nrow3\n")  # 15 bytes, 3 lines

    payload = G.write_persisted_snapshot(
        pred,
        producer="axis2_runner",
        reason="startup_accept",
        root=tmp_path,
    )
    assert payload["schema_version"] == "v1"
    assert payload["path"] == str(pred)
    assert payload["size_bytes"] == 15
    assert payload["line_count"] == 3
    assert isinstance(payload["sha256"], str) and len(payload["sha256"]) == 64
    assert payload["producer"] == "axis2_runner"
    assert payload["reason"] == "startup_accept"
    assert "written_at_utc" in payload

    # And the on-disk sidecar matches.
    sidecar = G.snapshot_sidecar_path(pred, root=tmp_path)
    body = json.loads(sidecar.read_text())
    assert body == payload


# ---------------------------------------------------------------------------
# Scenario 3: startup verification passes when current matches sidecar
# ---------------------------------------------------------------------------


def test_verify_against_persisted_snapshot_passes_on_match(
    tmp_path: Path,
) -> None:
    pred = tmp_path / "p.jsonl"
    pred.write_text("a\nb\n")
    G.write_persisted_snapshot(pred, producer="t", reason="startup_accept", root=tmp_path)
    verdict = G.verify_against_persisted_snapshot(pred, root=tmp_path)
    assert verdict["verdict"] == "match"
    assert verdict["snapshot"]["size_bytes"] == 4


# ---------------------------------------------------------------------------
# Scenario 4: startup verification passes on append-only growth past sidecar
# ---------------------------------------------------------------------------


def test_verify_against_persisted_snapshot_passes_on_grown(
    tmp_path: Path,
) -> None:
    pred = tmp_path / "p.jsonl"
    pred.write_text("a\nb\n")
    G.write_persisted_snapshot(pred, producer="t", reason="startup_accept", root=tmp_path)
    # Legitimate offline append (e.g. operator's previous run wrote
    # rows after the last sidecar checkpoint and exited).
    with pred.open("a") as f:
        f.write("c\n")
    verdict = G.verify_against_persisted_snapshot(pred, root=tmp_path)
    assert verdict["verdict"] == "grown"
    assert verdict["snapshot"]["size_bytes"] == 4
    assert verdict["current_size_bytes"] == 6


# ---------------------------------------------------------------------------
# Scenario 5: startup verification fails when file shrank offline
# ---------------------------------------------------------------------------


def test_verify_against_persisted_snapshot_refuses_offline_shrink(
    tmp_path: Path,
) -> None:
    pred = tmp_path / "p.jsonl"
    pred.write_text("line1\nline2\nline3\n")
    G.write_persisted_snapshot(pred, producer="t", reason="startup_accept", root=tmp_path)
    # Simulate offline truncation (the v0.2b 27-Apr 23 → 0 signature).
    pred.write_text("line1\n")
    with pytest.raises(G.RawMutationError, match=r"(?i)size.*regress|shrunk"):
        G.verify_against_persisted_snapshot(pred, root=tmp_path)


# ---------------------------------------------------------------------------
# Scenario 6: startup verification fails on offline prefix mutation
# ---------------------------------------------------------------------------


def test_verify_against_persisted_snapshot_refuses_offline_prefix_mutation(
    tmp_path: Path,
) -> None:
    pred = tmp_path / "p.jsonl"
    pred.write_text("LINE1\nLINE2\n")
    G.write_persisted_snapshot(pred, producer="t", reason="startup_accept", root=tmp_path)
    # Same length, different bytes (the v0.2 27-Apr in-place dedup signature).
    pred.write_bytes(b"XXXXX\nXXXXX\n")
    with pytest.raises(G.RawMutationError, match=r"(?i)prefix.*mismatch|in-place"):
        G.verify_against_persisted_snapshot(pred, root=tmp_path)


# ---------------------------------------------------------------------------
# Scenario 7: startup verification fails on malformed sidecar
# ---------------------------------------------------------------------------


def test_verify_against_persisted_snapshot_refuses_malformed_sidecar(
    tmp_path: Path,
) -> None:
    pred = tmp_path / "p.jsonl"
    pred.write_text("row\n")
    G.write_persisted_snapshot(pred, producer="t", reason="startup_accept", root=tmp_path)
    sidecar = G.snapshot_sidecar_path(pred, root=tmp_path)
    sidecar.write_text("not valid json{{{")
    with pytest.raises(G.RawMutationError, match=r"(?i)not valid json|sidecar"):
        G.verify_against_persisted_snapshot(pred, root=tmp_path)


def test_verify_against_persisted_snapshot_refuses_missing_required_field(
    tmp_path: Path,
) -> None:
    """Missing required field in sidecar → fail closed."""
    pred = tmp_path / "p.jsonl"
    pred.write_text("row\n")
    sidecar = G.snapshot_sidecar_path(pred, root=tmp_path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    # Missing sha256 field.
    sidecar.write_text(json.dumps({
        "schema_version": "v1",
        "path": str(pred),
        "size_bytes": 4,
        "line_count": 1,
    }))
    with pytest.raises(G.RawMutationError, match=r"(?i)missing.*field|sha256"):
        G.verify_against_persisted_snapshot(pred, root=tmp_path)


# ---------------------------------------------------------------------------
# Scenario 8: startup verification fails on sidecar path mismatch
# ---------------------------------------------------------------------------


def test_verify_against_persisted_snapshot_refuses_path_mismatch(
    tmp_path: Path,
) -> None:
    """Sidecar's `path` field disagrees with current file's basename
    → fail closed.  Defense against operator pointing two producers
    at one sidecar."""
    pred = tmp_path / "axis2_predictions.jsonl"
    pred.write_text("row\n")
    sidecar = G.snapshot_sidecar_path(pred, root=tmp_path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    # Sidecar claims to be for a different file basename.
    sidecar.write_text(json.dumps({
        "schema_version": "v1",
        "path": str(tmp_path / "WRONG_FILE.jsonl"),
        "size_bytes": 4,
        "line_count": 1,
        "sha256": "0" * 64,
    }))
    with pytest.raises(G.RawMutationError, match=r"(?i)path mismatch"):
        G.verify_against_persisted_snapshot(pred, root=tmp_path)


def test_verify_against_persisted_snapshot_refuses_same_basename_different_dir(
    tmp_path: Path,
) -> None:
    """Stage 3c-fix 2026-04-28 (Codex P2): a sidecar whose recorded
    ``path`` has the SAME basename but a DIFFERENT directory must be
    refused.  Previously ``_path_matches`` accepted basename matches
    (``other/same.jsonl`` would have been accepted for
    ``actual/same.jsonl``).  Canonical resolved-path comparison
    closes that hole."""
    other_dir = tmp_path / "other"
    actual_dir = tmp_path / "actual"
    other_dir.mkdir()
    actual_dir.mkdir()

    other_file = other_dir / "same.jsonl"
    actual_file = actual_dir / "same.jsonl"
    other_file.write_text("row\n")
    actual_file.write_text("row\n")

    # Write the sidecar that BELONGS to actual_file (so basename matches),
    # but record other_file in the sidecar's path field.
    sidecar = G.snapshot_sidecar_path(actual_file, root=tmp_path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps({
        "schema_version": "v1",
        "path": str(other_file),  # different absolute path
        "size_bytes": 4,
        "line_count": 1,
        "sha256": G.snapshot_jsonl(actual_file)["sha256"],
    }))
    with pytest.raises(G.RawMutationError, match=r"(?i)path mismatch"):
        G.verify_against_persisted_snapshot(actual_file, root=tmp_path)


# ---------------------------------------------------------------------------
# Scenarios 9-12: each producer refuses with EXIT_RAW_MUTATION when
# offline shrink is detected by sidecar
# ---------------------------------------------------------------------------


def test_v0_main_refuses_with_exit_raw_mutation_on_offline_shrink(
    tmp_path: Path, monkeypatch
) -> None:
    """Pre-write predictions + sidecar (simulating prior run); shrink
    the predictions while offline; run v0.main and expect
    EXIT_RAW_MUTATION + state=refused_raw_mutation."""
    import wave2_shadow_alpha_v0 as v0  # noqa: WPS433

    pred = tmp_path / "predictions.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    src = tmp_path / "source.jsonl"
    src.write_text("")
    pred.write_text(
        json.dumps({"market_id": "OLD"}) + "\n"
        + json.dumps({"market_id": "NEW"}) + "\n"
    )

    # Patch the guard's _resolve_root so the sidecar lives under
    # tmp_path, not the production data/ directory.
    monkeypatch.setattr(G, "_resolve_root", lambda root: tmp_path if root is None else Path(root))
    G.write_persisted_snapshot(pred, producer="axis2_runner", reason="startup_accept")

    # Offline truncation: file shrinks below sidecar's size_bytes.
    pred.write_text("")

    prereg = tmp_path / "prereg.md"
    prereg.write_text(_minimal_v0_prereg("2026-04-22T00:00:00Z"))
    actual_blob = v0.compute_prereg_blob_sha(str(prereg))
    prereg.write_text(_minimal_v0_prereg("2026-04-22T00:00:00Z", blob_sha=actual_blob))

    rc = v0.main([
        "--section-j-override-confirmed",
        "--prereg-path", str(prereg),
        "--source", str(src),
        "--predictions-path", str(pred),
        "--status-path", str(status),
        "--cursor-path", str(cursor),
        "--warmup-timeout-s", "10",
        "--warmup-min-events", "0",
        "--poll-interval-s", "0.01",
    ])
    assert rc == G.EXIT_RAW_MUTATION, (
        f"v0.main should refuse with EXIT_RAW_MUTATION on offline "
        f"shrink; got rc={rc}"
    )
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_raw_mutation"
    # Reason mentions the offline mutation.
    assert "offline" in body.get("error", ""), (
        f"status JSON should mention 'offline'; got error="
        f"{body.get('error')!r}"
    )


def test_axis2b_runner_main_refuses_with_exit_raw_mutation_on_offline_shrink(
    tmp_path: Path, monkeypatch
) -> None:
    import wave2_shadow_alpha_axis2b_runner as r  # noqa: WPS433

    pred = tmp_path / "axis2b_predictions.jsonl"
    status = tmp_path / "axis2b_status.json"
    cursor = tmp_path / "axis2b_cursor.json"
    src = tmp_path / "source.jsonl"
    src.write_text("")
    pred.write_text(json.dumps({"market_id": "OLD", "variant": "axis2b"}) + "\n")

    monkeypatch.setattr(G, "_resolve_root", lambda root: tmp_path if root is None else Path(root))
    G.write_persisted_snapshot(pred, producer="axis2b_runner", reason="startup_accept")

    pred.write_text("")  # offline truncate

    rc = r.main([
        "--paper-shadow-confirmed",
        "--source", str(src),
        "--predictions-path", str(pred),
        "--status-path", str(status),
        "--cursor-path", str(cursor),
        "--t-live-cutoff-utc", "2026-04-26T00:00:00Z",
        "--max-runtime-s", "0.1",
    ])
    assert rc == G.EXIT_RAW_MUTATION
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_raw_mutation"
    assert "offline" in body.get("error", "")


def test_merger_main_refuses_with_exit_raw_mutation_on_offline_shrink(
    tmp_path: Path, monkeypatch
) -> None:
    import wave2_shadow_alpha_axis2_merger as merger  # noqa: WPS433

    binance_ticks = tmp_path / "binance_ticks.jsonl"
    clob_ticks = tmp_path / "clob_ticks.jsonl"
    source = tmp_path / "source.jsonl"
    status = tmp_path / "merger_status.json"
    cursor = tmp_path / "merger_cursor.json"
    orphan = tmp_path / "orphan_clob.jsonl"

    binance_ticks.write_text("")
    clob_ticks.write_text("")
    source.write_text(
        json.dumps({"market_id": "OLD", "source_origin": "forward"}) + "\n"
    )

    monkeypatch.setattr(G, "_resolve_root", lambda root: tmp_path if root is None else Path(root))
    G.write_persisted_snapshot(source, producer="axis2_merger", reason="startup_accept")

    source.write_text("")  # offline truncation

    rc = merger.main([
        "--mode", "forward",
        "--binance-ticks", str(binance_ticks),
        "--clob-ticks", str(clob_ticks),
        "--source", str(source),
        "--status", str(status),
        "--cursor", str(cursor),
        "--orphan-clob", str(orphan),
        "--t-live-cutoff-utc", "2026-04-24T09:58:16Z",
        "--once-mode",
    ])
    assert rc == merger.EXIT_RAW_MUTATION
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_raw_mutation"
    assert "offline" in body.get("error", "")


def test_resolver_main_refuses_with_exit_raw_mutation_on_offline_shrink(
    tmp_path: Path, monkeypatch
) -> None:
    import wave2_shadow_alpha_resolver as resolver  # noqa: WPS433

    pred = tmp_path / "axis2_predictions.jsonl"
    res = tmp_path / "axis2_resolutions.jsonl"
    status = tmp_path / "resolver_status.json"
    cursor = tmp_path / "resolver_cursor.json"

    pred.write_text("")
    res.write_text(
        json.dumps({"market_id": "X", "resolved_outcome": 1}) + "\n"
    )

    monkeypatch.setattr(G, "_resolve_root", lambda root: tmp_path if root is None else Path(root))
    G.write_persisted_snapshot(res, producer="axis2_resolver", reason="startup_accept")

    res.write_text("")  # offline truncate

    rc = resolver.main([
        "--mode", "forward",
        "--predictions", str(pred),
        "--resolutions", str(res),
        "--status", str(status),
        "--cursor", str(cursor),
        "--resolver-commit-sha", "smoketest",
    ])
    assert rc == resolver.EXIT_RAW_MUTATION
    body = json.loads(status.read_text())
    assert body.get("state") == "refused_raw_mutation"
    assert "offline" in body.get("message", "") or "offline" in body.get("error", "")


# ---------------------------------------------------------------------------
# Scenario 13: successful append updates persisted sidecar
# ---------------------------------------------------------------------------


def test_v0_main_refreshes_persisted_sidecar_on_startup_accept(
    tmp_path: Path, monkeypatch
) -> None:
    """A clean v0.main run (no mutation, no source events to process)
    must write/refresh the persisted sidecar at startup so the next
    run has a baseline.  This is the bootstrap path AND the
    refresh-after-no-op path."""
    import wave2_shadow_alpha_v0 as v0  # noqa: WPS433

    pred = tmp_path / "predictions.jsonl"
    status = tmp_path / "status.json"
    cursor = tmp_path / "cursor.json"
    src = tmp_path / "source.jsonl"
    src.write_text("")
    pred.write_text("")  # bootstrap baseline

    monkeypatch.setattr(G, "_resolve_root", lambda root: tmp_path if root is None else Path(root))

    prereg = tmp_path / "prereg.md"
    prereg.write_text(_minimal_v0_prereg("2026-04-22T00:00:00Z"))
    actual_blob = v0.compute_prereg_blob_sha(str(prereg))
    prereg.write_text(_minimal_v0_prereg("2026-04-22T00:00:00Z", blob_sha=actual_blob))

    sidecar = G.snapshot_sidecar_path(pred)
    assert not sidecar.exists(), "sidecar should not exist before run"

    rc = v0.main([
        "--section-j-override-confirmed",
        "--prereg-path", str(prereg),
        "--source", str(src),
        "--predictions-path", str(pred),
        "--status-path", str(status),
        "--cursor-path", str(cursor),
        "--warmup-timeout-s", "1",
        "--warmup-min-events", "0",
        "--poll-interval-s", "0.01",
        "--max-runtime-s", "0.1",
    ])
    # Either 0 (clean exit) or 7 (warmup timeout) is acceptable here —
    # the point is that the sidecar was written before any termination.
    assert rc in (0, 7), f"unexpected rc={rc}"
    assert sidecar.exists(), "sidecar must be written at startup_accept"
    body = json.loads(sidecar.read_text())
    assert body["producer"] == "axis2_runner"
    assert body["reason"] in ("startup_accept", "post_append_checkpoint")
    assert body["sha256"] == G.snapshot_jsonl(pred)["sha256"]
