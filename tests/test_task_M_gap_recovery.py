"""Tests for scripts/task_M_gap_recovery.py.

Coverage:
  - Log parser extracts (family, side, chunk_idx, chunks_total) tuples
    from a fixture that mimics the real logs/task_M_recon.log format.
  - The parser picks the LATEST Task 6 run — earlier runs with different
    chunk sizes are ignored.
  - Non-timeout errors are ignored.
  - Idempotency: running twice with the same state file does not
    re-fetch. Already-recovered keys are skipped.
  - Chunk subdivision logic: the (family, side, chunk_idx) triple maps
    to the correct slice of sorted(set(tokens)).
  - A synthetic gql mock confirms end-to-end recovery calls
    fetch_side_chunk once per sub-chunk and writes state after each
    failed chunk completes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Test infrastructure — ensure scripts/ and src/ are on the path.
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts"))

import task_M_gap_recovery as tmg  # noqa: E402


# ── Fixtures ─────────────────────────────────────────────────────────────────

LOG_FIXTURE = """\
Window: [2026-03-19, 2026-04-19) = [1773878400, 1776556800)
[gamma-cache] loaded 100,000 events from data/backtest_v2/gamma_events_tags.json
[top-n-cap] top 200/family: 9,734 -> 996 markets

[universe] markets classified: 996
  CU: 200 markets / 400 unique tokens

[goldsky] family=CU tokens=400 chunks=20
  [CU makerAssetId chunk 1/20] page 1 error: TransportQueryError: {'message': 'Failed to get entities from store: canceling statement due to statement timeout'}
  [CU makerAssetId chunk 1/20] got 0 events (running dedup total 0)
  [CU makerAssetId chunk 2/20] got 26,605 events (running dedup total 26,605)
Window: [2026-03-19, 2026-04-19) = [1773878400, 1776556800)
[gamma-cache] loaded 100,000 events from data/backtest_v2/gamma_events_tags.json
[top-n-cap] top 200/family: 9,734 -> 996 markets

[universe] markets classified: 996

[goldsky] family=CU tokens=400 chunks=80
  [CU makerAssetId chunk 1/80] got 9,419 events (running dedup total 9,419)
  [CU makerAssetId chunk 7/80] got 6,035 events (running dedup total 62,248)
  [CU makerAssetId chunk 32/80] page 1 error: TransportQueryError: {'message': 'Failed to get entities from store: canceling statement due to statement timeout, query = /* ... */'}
  [CU makerAssetId chunk 32/80] got 0 events (running dedup total 180,080)
  [CU makerAssetId chunk 33/80] page 1 error: TransportQueryError: {'message': 'Failed to get entities from store: canceling statement due to statement timeout'}
  [CU makerAssetId chunk 33/80] got 0 events (running dedup total 180,080)
  [CU takerAssetId chunk 5/80] page 1 error: TransportQueryError: {'message': 'Failed to get entities from store: canceling statement due to statement timeout'}
  [CU takerAssetId chunk 5/80] got 0 events (running dedup total 519,457)

[goldsky] family=EL tokens=400 chunks=80
  [EL makerAssetId chunk 12/80] page 1 error: TransportQueryError: {'message': 'Failed to get entities from store: canceling statement due to statement timeout'}
  [EL makerAssetId chunk 12/80] got 0 events (running dedup total 0)
  [EL makerAssetId chunk 13/80] page 1 error: HTTPError: 502 Bad Gateway
  [EL makerAssetId chunk 13/80] got 0 events (running dedup total 0)
"""


# ── Log-parser tests ─────────────────────────────────────────────────────────

def test_parse_log_extracts_current_run_only():
    """Only failures under the LAST header should be returned.

    The fixture has two `[goldsky] family=CU ... chunks=20` / `chunks=80`
    headers. The chunks=20 run has one failure; we should ignore it.
    """
    failures = tmg.parse_log(LOG_FIXTURE)
    keys = {f.key() for f in failures}
    assert "CU:makerAssetId:1:20" not in keys, (
        "The stale chunks=20 run's failures must NOT be picked up"
    )
    # Expected current-run failures: CU maker 32/80, CU maker 33/80,
    # CU taker 5/80, EL maker 12/80. (EL maker 13 is a non-timeout error.)
    assert keys == {
        "CU:makerAssetId:32:80",
        "CU:makerAssetId:33:80",
        "CU:takerAssetId:5:80",
        "EL:makerAssetId:12:80",
    }


def test_parse_log_ignores_non_timeout_errors():
    """A 502 Bad Gateway with no 'canceling'/'timeout' in the message
    should NOT be treated as a recoverable gap."""
    failures = tmg.parse_log(LOG_FIXTURE)
    # EL makerAssetId chunk 13 was a 502 — must be absent
    assert not any(
        f.family == "EL" and f.side == "makerAssetId" and f.chunk_idx == 13
        for f in failures
    )


def test_parse_log_handles_multi_family_headers():
    """Inside the current run we have both CU and EL headers; failures
    under each must pick up the right chunks_total for their family."""
    failures = tmg.parse_log(LOG_FIXTURE)
    by_family = {f.family: f for f in failures}
    assert by_family["CU"].chunks_total == 80
    assert by_family["EL"].chunks_total == 80


def test_parse_log_empty_input():
    assert tmg.parse_log("") == []
    assert tmg.parse_log("no header here at all\n") == []


def test_is_timeout_error():
    assert tmg._is_timeout_error("canceling statement due to statement timeout")
    assert tmg._is_timeout_error("Failed to get entities from store")
    assert tmg._is_timeout_error("query timeout exceeded")
    assert not tmg._is_timeout_error("502 Bad Gateway")
    assert not tmg._is_timeout_error("connection refused")


# ── Subdivision logic tests ──────────────────────────────────────────────────

def test_subdivide_chunk_matches_task6_slicing():
    """Given a reconstructed tokens list and a Task 6 chunk_tokens=5,
    the subdivision must return the *same* 5 tokens that Task 6 put in
    that chunk — not a different 5.
    """
    # 13 distinct tokens, chunk_tokens=5 → chunks of [5, 5, 3]
    tokens_by_family = {"CU": [f"T{i:02d}" for i in range(13)]}
    fc = tmg.FailedChunk(
        family="CU", side="makerAssetId", chunk_idx=2, chunks_total=3,
    )
    got = tmg.subdivide_chunk(tokens_by_family, fc, task6_chunk_tokens=5)
    # Expected: sorted(set(tokens))[5:10]
    assert got == ["T05", "T06", "T07", "T08", "T09"]


def test_subdivide_chunk_mismatch_raises():
    """If the universe changed since the log was written, the total
    chunk count won't match and we refuse to guess."""
    tokens_by_family = {"CU": [f"T{i:02d}" for i in range(13)]}
    # Pretend the log said there were 100 chunks when reconstruction
    # gives 3 — clearly a different universe.
    fc = tmg.FailedChunk(
        family="CU", side="makerAssetId", chunk_idx=1, chunks_total=100,
    )
    with pytest.raises(RuntimeError, match="chunk-count mismatch"):
        tmg.subdivide_chunk(tokens_by_family, fc, task6_chunk_tokens=5)


def test_subdivide_chunk_out_of_range_raises():
    tokens_by_family = {"CU": [f"T{i:02d}" for i in range(10)]}
    fc = tmg.FailedChunk(
        family="CU", side="makerAssetId", chunk_idx=99, chunks_total=2,
    )
    with pytest.raises(RuntimeError):
        tmg.subdivide_chunk(tokens_by_family, fc, task6_chunk_tokens=5)


# ── Idempotency / state tests ────────────────────────────────────────────────

def test_load_state_returns_empty_on_missing_file(tmp_path):
    assert tmg.load_state(tmp_path / "nope.json") == {"recovered": {}}


def test_load_state_tolerates_malformed_json(tmp_path):
    p = tmp_path / "state.json"
    p.write_text("{not valid json}")
    assert tmg.load_state(p) == {"recovered": {}}


def test_save_and_load_state_round_trip(tmp_path):
    p = tmp_path / "state.json"
    state = {"recovered": {"CU:makerAssetId:32:80": {"at": "2026-04-19T00:00Z"}}}
    tmg.save_state(p, state)
    got = tmg.load_state(p)
    assert got["recovered"]["CU:makerAssetId:32:80"]["at"] == "2026-04-19T00:00Z"


def _make_recover_harness(tmp_path, *, log_text=LOG_FIXTURE,
                          state_content=None):
    """Create a temp harness: log file, state file, gamma cache,
    markets csv, and patched reconstruct that returns a known universe.
    Returns (kwargs, fake_client_calls) for tmg.recover()."""
    log_path = tmp_path / "recon.log"
    log_path.write_text(log_text)
    state_path = tmp_path / "_recovery_state.json"
    if state_content is not None:
        state_path.write_text(json.dumps(state_content))

    # Markets CSV / Gamma cache exist but won't be touched in dry-run
    (tmp_path / "markets.csv").write_text("market_slug\n")
    (tmp_path / "gamma.json").write_text("{}")

    return {
        "log_path": log_path,
        "out_root": tmp_path / "out",
        "state_path": state_path,
        "markets_csv": tmp_path / "markets.csv",
        "gamma_cache": tmp_path / "gamma.json",
        "chunk_tokens": 1,
        "delay_s": 0.0,
        "dry_run": True,
        "task6_chunk_tokens": 5,
        "top_n_per_family": 200,
        "since": "2026-03-19",
        "until": "2026-04-19",
        "now_iso": "20260419T000000Z",
    }


def test_dry_run_parses_and_plans_without_network(tmp_path, monkeypatch):
    kwargs = _make_recover_harness(tmp_path)
    # Patch reconstruct_tokens_by_family to avoid needing real markets.csv
    captured = {}

    def fake_reconstruct(markets_csv, gamma_cache, *, top_n_per_family, families):
        captured["families"] = set(families)
        # Return enough tokens to satisfy CU needs chunk_idx up to 33 at
        # chunk_tokens=5 → need at least 33*5 = 165 tokens, and EL needs
        # chunks_total=80 at chunk_tokens=5 → need 80*5 = 400 tokens to
        # reconstruct cleanly. We give exactly 400 per family.
        return {fam: [f"{fam}T{i:03d}" for i in range(400)] for fam in families}

    monkeypatch.setattr(tmg, "reconstruct_tokens_by_family", fake_reconstruct)

    summary = tmg.recover(**kwargs)
    assert summary["parsed_failures"] == 4
    assert summary["planned_refetches"] == 4
    assert summary["dry_run"] is True
    assert captured["families"] == {"CU", "EL"}
    # Each failed chunk had 5 tokens; 4 chunks × 5 tokens = 20
    assert summary["tokens_subdivided"] == 4 * 5


def test_idempotency_skips_already_recovered(tmp_path, monkeypatch):
    # Pre-seed state with 3 of the 4 current-run failures
    state_content = {
        "recovered": {
            "CU:makerAssetId:32:80": {"at": "earlier"},
            "CU:makerAssetId:33:80": {"at": "earlier"},
            "CU:takerAssetId:5:80": {"at": "earlier"},
        }
    }
    kwargs = _make_recover_harness(tmp_path, state_content=state_content)

    def fake_reconstruct(markets_csv, gamma_cache, *, top_n_per_family, families):
        return {fam: [f"{fam}T{i:03d}" for i in range(400)] for fam in families}

    monkeypatch.setattr(tmg, "reconstruct_tokens_by_family", fake_reconstruct)

    summary = tmg.recover(**kwargs)
    assert summary["parsed_failures"] == 4
    assert summary["skipped_idempotent"] == 3
    # Only the EL failure should remain on the plan
    assert summary["planned_refetches"] == 1
    assert summary["per_family_counts"] == {"EL": 1}


def test_idempotency_second_run_is_noop(tmp_path, monkeypatch):
    """After a real recovery succeeds, re-running with the same log
    should plan zero new fetches. We simulate this by running wet,
    mocked, then re-running dry."""
    kwargs = _make_recover_harness(tmp_path)
    # Remove dry_run flag for the first run; we'll inject fake client.
    kwargs = dict(kwargs)
    kwargs["dry_run"] = False

    def fake_reconstruct(markets_csv, gamma_cache, *, top_n_per_family, families):
        return {fam: [f"{fam}T{i:03d}" for i in range(400)] for fam in families}

    monkeypatch.setattr(tmg, "reconstruct_tokens_by_family", fake_reconstruct)

    # Patch the real "wet" branch deps so no pandas / Gamma IO runs.
    import pandas as pd
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: pd.DataFrame({
        "market_slug": [], "volume": [],
    }))
    # build_noncrypto_universe runs on an empty df → empty by_slug
    monkeypatch.setattr(tmg, "build_noncrypto_universe",
                        lambda markets, tags, *, include_unclassified=False: ({}, {}))
    monkeypatch.setattr(tmg, "cap_top_n_per_family",
                        lambda by_slug, vol, top_n: by_slug)
    monkeypatch.setattr(tmg, "rebuild_token_map", lambda by_slug: {})

    # Mock fetch_side_chunk to return one event per call — we don't care
    # about content, only that recovery state is written.
    call_log = []

    def fake_fetch(client, field, tokens, since_ts, until_ts, label):
        call_log.append((field, tuple(tokens), label))
        return []   # empty → no rows to write, which is fine

    # Also mock out the parquet writer (no rows to write anyway)
    # and the client factory (must not hit the network).
    summary = tmg.recover(
        **kwargs,
        client_factory=lambda: MagicMock(),
        fetch_side_chunk_fn=fake_fetch,
    )
    assert summary["parsed_failures"] == 4
    assert summary["planned_refetches"] == 4
    # Each failed chunk held 5 tokens; chunk_tokens=1 → 5 sub-requests each.
    assert len(call_log) == 4 * 5

    # Second run now — idempotent skip
    kwargs2 = dict(kwargs)
    kwargs2["dry_run"] = True
    summary2 = tmg.recover(**kwargs2)
    assert summary2["parsed_failures"] == 4
    assert summary2["skipped_idempotent"] == 4
    assert summary2["planned_refetches"] == 0


# ── End-to-end synthetic gql mock ────────────────────────────────────────────

def test_synthetic_gql_mock_confirms_subdivision(tmp_path, monkeypatch):
    """A wet run with a mocked client should hit fetch_side_chunk once
    per sub-chunk, and each sub-chunk must contain exactly `chunk_tokens`
    tokens (or the remainder for the final one)."""
    kwargs = dict(_make_recover_harness(tmp_path))
    kwargs["dry_run"] = False
    # Make it easy: chunk_tokens=2 so each failed chunk of 5 tokens
    # becomes [2, 2, 1] sub-chunks.
    kwargs["chunk_tokens"] = 2

    def fake_reconstruct(markets_csv, gamma_cache, *, top_n_per_family, families):
        return {fam: [f"{fam}T{i:03d}" for i in range(400)] for fam in families}

    monkeypatch.setattr(tmg, "reconstruct_tokens_by_family", fake_reconstruct)
    # Stub the wet-branch dependencies so we don't touch pandas or Gamma
    import pandas as pd
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: pd.DataFrame({
        "market_slug": [], "volume": [],
    }))
    monkeypatch.setattr(tmg, "build_noncrypto_universe",
                        lambda markets, tags, *, include_unclassified=False: ({}, {}))
    monkeypatch.setattr(tmg, "cap_top_n_per_family",
                        lambda by_slug, vol, top_n: by_slug)
    monkeypatch.setattr(tmg, "rebuild_token_map", lambda by_slug: {})

    subcalls = []

    def fake_fetch(client, field, tokens, since_ts, until_ts, label):
        subcalls.append(list(tokens))
        return []

    summary = tmg.recover(
        **kwargs,
        client_factory=lambda: MagicMock(),
        fetch_side_chunk_fn=fake_fetch,
    )

    # 4 failed chunks × 3 sub-chunks each (2+2+1) = 12 calls
    assert len(subcalls) == 4 * 3
    # Each sub-chunk must be a subset of the *original* failed chunk's
    # tokens. Check shapes: sub-chunks of 5 tokens at chunk_tokens=2
    # must be sizes [2, 2, 1] repeated 4 times.
    sizes = [len(s) for s in subcalls]
    assert sizes == [2, 2, 1] * 4

    # State file must be present and contain one key per failed chunk.
    state = tmg.load_state(kwargs["state_path"])
    assert len(state["recovered"]) == 4
    for key in [
        "CU:makerAssetId:32:80",
        "CU:makerAssetId:33:80",
        "CU:takerAssetId:5:80",
        "EL:makerAssetId:12:80",
    ]:
        assert key in state["recovered"]


def test_failed_chunk_key_is_stable():
    """The idempotency key must encode all four dimensions so that a
    rerun with a different chunk_tokens (producing a different
    chunks_total) won't collide with old state."""
    a = tmg.FailedChunk("CU", "makerAssetId", 32, 80)
    b = tmg.FailedChunk("CU", "makerAssetId", 32, 20)
    assert a.key() != b.key()
    assert a.key() == "CU:makerAssetId:32:80"
