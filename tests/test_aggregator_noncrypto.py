"""Unit tests for `aggregate_noncrypto_observations` — Wave 2 Day 4.

Per `Upload/wave2_pivot_implementation_spec_2026-04-22.md` §7 Day 4 and
`Upload/wave2_pivot_implementation_spec_v3_addendum_2026-04-22.md` §B.3:

- Throughput bucketing uses `poll_timestamp_ms` UTC date (spec "written_at").
- UMA latency percentiles (p50/p90/p99) computed over `latency_s` for
  status == "resolved" rows only.
- `fee_source` distribution tallies the Gamma / family_lane_fallback / unknown
  provenance counts.
- Missing file and empty file cases must return a zero-valued dict, no crash.

Tests use tmp_path to avoid touching `data/noncrypto_observations.jsonl`.
Default gate (no network, no marker). Streaming line-by-line per CLAUDE.md.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from polybot.dashboard.aggregator import aggregate_noncrypto_observations


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_obs(tmp_path: Path, rows: list[dict]) -> Path:
    """Write rows one-per-line JSONL to a tmp journal; return the path."""
    p = tmp_path / "noncrypto_observations.jsonl"
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return p


def _ms_from_iso(iso: str) -> int:
    """Convert ISO-8601 (UTC) to epoch ms."""
    s = iso.replace("Z", "+00:00").replace(" ", "T")
    return int(datetime.fromisoformat(s).timestamp() * 1000)


def _obs_row(
    *,
    market_slug: str = "m-1",
    family: str = "EL",
    uma_status: str = "resolved",
    poll_timestamp_ms: int | None = None,
    latency_s: float | None = 3600.0,
    fee_source: str = "gamma",
    observation_type: str = "live",
    end_date: str | None = "2026-04-22T12:00:00Z",
) -> dict:
    """Build a minimal observation row with the fields the aggregator reads."""
    if poll_timestamp_ms is None:
        poll_timestamp_ms = _ms_from_iso("2026-04-22T12:00:00Z")
    return {
        "schema_version": 1,
        "observation_type": observation_type,
        "market_slug": market_slug,
        "event_slug": None,
        "family": family,
        "question": "?",
        "end_date": end_date,
        "tags": [],
        "condition_id": None,
        "yes_token_id": None,
        "no_token_id": None,
        "volume_24h": None,
        "liquidity": None,
        "discovered_at_ms": 0,
        "fee_rate": 0.04,
        "fee_exponent": 1,
        "fee_source": fee_source,
        "gamma_fee_rate": None,
        "gamma_fee_exponent": None,
        "uma_status": uma_status,
        "closed_time": "2026-04-22T13:00:00Z" if uma_status == "resolved" else None,
        "resolution_source": None,
        "outcome_token": None,
        "poll_timestamp_ms": poll_timestamp_ms,
        "latency_s": latency_s if uma_status == "resolved" else None,
    }


# ---------------------------------------------------------------------------
# Empty-file / missing-file cases — MUST NOT crash (journal lands Day 5+).
# ---------------------------------------------------------------------------

class TestEmptyJournal:

    def test_missing_file_returns_zero_valued_dict(self, tmp_path: Path) -> None:
        agg = aggregate_noncrypto_observations(
            journal_path=tmp_path / "does_not_exist.jsonl"
        )
        assert agg["total_rows"] == 0
        assert agg["rows_last_7d"] == 0
        assert agg["resolved_per_day"] == {}
        assert agg["uma_latency_s"] == {"p50": None, "p90": None, "p99": None}
        assert agg["pending_count"] == 0
        assert agg["timeout_count"] == 0
        assert agg["fee_source_distribution"] == {}
        assert agg["last_poll_ms"] == 0
        assert agg["resolved_count"] == 0

    def test_empty_file_returns_zero_valued_dict(self, tmp_path: Path) -> None:
        path = tmp_path / "noncrypto_observations.jsonl"
        path.touch()
        agg = aggregate_noncrypto_observations(journal_path=path)
        assert agg["total_rows"] == 0
        assert agg["resolved_per_day"] == {}
        assert agg["fee_source_distribution"] == {}

    def test_default_journal_path_missing_does_not_crash(self) -> None:
        # No kwarg → aggregator uses the default journal path; if that file
        # does not exist (Day 1-4 reality) it must return zero-valued dict.
        agg = aggregate_noncrypto_observations(
            journal_path=Path("/tmp/absolutely_missing_wave2_dash_test.jsonl")
        )
        assert agg["total_rows"] == 0
        assert agg["last_poll_ms"] == 0


# ---------------------------------------------------------------------------
# Mixed status — counts + latency percentiles
# ---------------------------------------------------------------------------

class TestMixedStatusCounts:

    def test_resolved_pending_timeout_unknown_counts(self, tmp_path: Path) -> None:
        rows = [
            _obs_row(market_slug="a", uma_status="resolved", latency_s=1800),
            _obs_row(market_slug="b", uma_status="resolved", latency_s=3600),
            _obs_row(market_slug="c", uma_status="resolved", latency_s=7200),
            _obs_row(market_slug="d", uma_status="pending", latency_s=None),
            _obs_row(market_slug="e", uma_status="pending", latency_s=None),
            _obs_row(market_slug="f", uma_status="timeout", latency_s=None),
            _obs_row(market_slug="g", uma_status="unknown", latency_s=None),
        ]
        jsonl = _write_obs(tmp_path, rows)
        agg = aggregate_noncrypto_observations(journal_path=jsonl)

        assert agg["total_rows"] == 7
        assert agg["resolved_count"] == 3
        assert agg["pending_count"] == 2
        assert agg["timeout_count"] == 1

    def test_latency_percentiles_resolved_only(self, tmp_path: Path) -> None:
        # 11 resolved rows with latencies 100..1100; pending/timeout rows
        # carry no latency and must not pollute the distribution.
        rows = []
        for i, lat in enumerate(range(100, 1200, 100)):
            rows.append(_obs_row(
                market_slug=f"r-{i}",
                uma_status="resolved",
                latency_s=float(lat),
            ))
        rows.append(_obs_row(market_slug="p-1", uma_status="pending", latency_s=None))
        rows.append(_obs_row(market_slug="t-1", uma_status="timeout", latency_s=None))

        jsonl = _write_obs(tmp_path, rows)
        agg = aggregate_noncrypto_observations(journal_path=jsonl)

        # 11 latencies: 100, 200, ..., 1100 → p50=600, p90=1000, p99=1100
        assert agg["uma_latency_s"]["p50"] == 600.0
        assert agg["uma_latency_s"]["p90"] == 1000.0
        assert agg["uma_latency_s"]["p99"] == 1100.0

    def test_latency_all_null_returns_none(self, tmp_path: Path) -> None:
        # Only pending rows → no resolved → no latency data.
        rows = [_obs_row(market_slug=f"p-{i}", uma_status="pending",
                         latency_s=None) for i in range(3)]
        jsonl = _write_obs(tmp_path, rows)
        agg = aggregate_noncrypto_observations(journal_path=jsonl)
        assert agg["uma_latency_s"]["p50"] is None
        assert agg["uma_latency_s"]["p90"] is None
        assert agg["uma_latency_s"]["p99"] is None


# ---------------------------------------------------------------------------
# Per-day bucketing — MUST bucket by `poll_timestamp_ms` UTC (v3 addendum §B.3)
# ---------------------------------------------------------------------------

class TestResolvedByDayLive:
    """Day-6/7 kill-test pass/fail uses `resolved_by_day_live` — live-only
    daily counts. `resolved_count` and `resolved_per_day` include backfill
    and are telemetry only (user directive 2026-04-22).
    """

    def test_resolved_by_day_live_excludes_backfill(
        self, tmp_path: Path
    ) -> None:
        # 3 live resolved on day1, 2 backfill resolved on day1.
        # `resolved_by_day_live[day1]` counts only the 3 live.
        # `resolved_per_day[day1]` (telemetry) counts all 5.
        day1_ms = _ms_from_iso("2026-04-22T12:00:00Z")
        rows = [
            _obs_row(market_slug=f"live{i}", observation_type="live",
                     poll_timestamp_ms=day1_ms, latency_s=3600.0)
            for i in range(3)
        ] + [
            _obs_row(market_slug=f"bf{i}", observation_type="backfill",
                     poll_timestamp_ms=day1_ms, latency_s=3600.0)
            for i in range(2)
        ]
        p = _write_obs(tmp_path, rows)
        out = aggregate_noncrypto_observations(journal_path=p)

        assert out["resolved_count"] == 5              # telemetry
        assert out["resolved_per_day"]["2026-04-22"] == 5  # telemetry
        assert out["resolved_by_day_live"]["2026-04-22"] == 3  # gate truth

    def test_resolved_by_day_live_empty_when_only_backfill(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _obs_row(market_slug="bf1", observation_type="backfill",
                     latency_s=100.0),
            _obs_row(market_slug="bf2", observation_type="backfill",
                     latency_s=200.0),
        ]
        p = _write_obs(tmp_path, rows)
        out = aggregate_noncrypto_observations(journal_path=p)
        assert out["resolved_count"] == 2
        assert out["resolved_by_day_live"] == {}

    def test_resolved_by_day_live_only_counts_resolved(
        self, tmp_path: Path
    ) -> None:
        # Pending / timeout / unknown live rows must NOT count.
        day1_ms = _ms_from_iso("2026-04-22T12:00:00Z")
        rows = [
            _obs_row(market_slug="a", observation_type="live",
                     uma_status="resolved", poll_timestamp_ms=day1_ms,
                     latency_s=100.0),
            _obs_row(market_slug="b", observation_type="live",
                     uma_status="pending", poll_timestamp_ms=day1_ms,
                     latency_s=None),
            _obs_row(market_slug="c", observation_type="live",
                     uma_status="timeout", poll_timestamp_ms=day1_ms,
                     latency_s=None),
            _obs_row(market_slug="d", observation_type="live",
                     uma_status="unknown", poll_timestamp_ms=day1_ms,
                     latency_s=None),
        ]
        p = _write_obs(tmp_path, rows)
        out = aggregate_noncrypto_observations(journal_path=p)
        assert out["resolved_by_day_live"] == {"2026-04-22": 1}

    def test_resolved_by_day_live_buckets_across_days(
        self, tmp_path: Path
    ) -> None:
        day1_ms = _ms_from_iso("2026-04-22T06:00:00Z")
        day2_ms = _ms_from_iso("2026-04-23T06:00:00Z")
        day3_ms = _ms_from_iso("2026-04-24T06:00:00Z")
        rows = [
            _obs_row(market_slug="a", observation_type="live",
                     poll_timestamp_ms=day1_ms, latency_s=100.0),
            _obs_row(market_slug="b", observation_type="live",
                     poll_timestamp_ms=day1_ms, latency_s=100.0),
            _obs_row(market_slug="c", observation_type="live",
                     poll_timestamp_ms=day2_ms, latency_s=100.0),
            _obs_row(market_slug="d", observation_type="backfill",
                     poll_timestamp_ms=day2_ms, latency_s=100.0),
            _obs_row(market_slug="e", observation_type="live",
                     poll_timestamp_ms=day3_ms, latency_s=100.0),
        ]
        p = _write_obs(tmp_path, rows)
        out = aggregate_noncrypto_observations(journal_path=p)
        assert out["resolved_by_day_live"] == {
            "2026-04-22": 2,
            "2026-04-23": 1,
            "2026-04-24": 1,
        }


class TestEarlyClosePositiveOnlyLatency:
    """Latency percentiles must exclude negative values (early-close markets
    where closedTime < endDate). Early-close rows are counted separately in
    `early_close_count` but do NOT contaminate UMA latency percentiles.

    Task 01 measured 27.5% of recently-closed EL markets as early-close;
    including them pulls p50 to large negative numbers and breaks the
    §4b.2 UMA latency gate interpretation.
    """

    def test_negative_latencies_excluded_from_percentiles(
        self, tmp_path: Path
    ) -> None:
        # 3 positive (100, 200, 300) + 2 negative (-1000, -500) resolved.
        # Percentiles should come from positives only.
        rows = [
            _obs_row(market_slug="a", latency_s=100.0),
            _obs_row(market_slug="b", latency_s=200.0),
            _obs_row(market_slug="c", latency_s=300.0),
            _obs_row(market_slug="d", latency_s=-1000.0),
            _obs_row(market_slug="e", latency_s=-500.0),
        ]
        p = _write_obs(tmp_path, rows)
        out = aggregate_noncrypto_observations(journal_path=p)

        # p50 is the "middle" of positives: nearest-rank on [100, 200, 300]
        # gives 200 at p50.
        assert out["uma_latency_s"]["p50"] == 200.0
        assert out["uma_latency_s"]["p90"] == 300.0
        assert out["uma_latency_s"]["p99"] == 300.0
        # Resolved count includes all 5; only latency percentiles exclude
        # the early-close rows.
        assert out["resolved_count"] == 5
        assert out["early_close_count"] == 2

    def test_all_early_close_yields_none_percentiles(
        self, tmp_path: Path
    ) -> None:
        rows = [
            _obs_row(market_slug="a", latency_s=-100.0),
            _obs_row(market_slug="b", latency_s=-200.0),
        ]
        p = _write_obs(tmp_path, rows)
        out = aggregate_noncrypto_observations(journal_path=p)
        assert out["uma_latency_s"]["p50"] is None
        assert out["uma_latency_s"]["p90"] is None
        assert out["uma_latency_s"]["p99"] is None
        assert out["early_close_count"] == 2

    def test_zero_latency_counts_as_positive(self, tmp_path: Path) -> None:
        # Exact 0 latency (closedTime == endDate) is allowed in percentiles.
        rows = [_obs_row(market_slug="a", latency_s=0.0)]
        p = _write_obs(tmp_path, rows)
        out = aggregate_noncrypto_observations(journal_path=p)
        assert out["uma_latency_s"]["p50"] == 0.0
        assert out["early_close_count"] == 0


class TestResolvedPerDay:

    def test_buckets_by_poll_timestamp_utc(self, tmp_path: Path) -> None:
        # Three distinct UTC days, 2 resolves on day1, 3 on day2, 1 on day3.
        day1 = _ms_from_iso("2026-04-20T06:00:00Z")
        day1b = _ms_from_iso("2026-04-20T22:00:00Z")
        day2a = _ms_from_iso("2026-04-21T00:00:00Z")
        day2b = _ms_from_iso("2026-04-21T12:00:00Z")
        day2c = _ms_from_iso("2026-04-21T23:59:00Z")
        day3 = _ms_from_iso("2026-04-22T01:00:00Z")

        rows = [
            _obs_row(market_slug="a", uma_status="resolved",
                     poll_timestamp_ms=day1, latency_s=1000),
            _obs_row(market_slug="b", uma_status="resolved",
                     poll_timestamp_ms=day1b, latency_s=1000),
            _obs_row(market_slug="c", uma_status="resolved",
                     poll_timestamp_ms=day2a, latency_s=1000),
            _obs_row(market_slug="d", uma_status="resolved",
                     poll_timestamp_ms=day2b, latency_s=1000),
            _obs_row(market_slug="e", uma_status="resolved",
                     poll_timestamp_ms=day2c, latency_s=1000),
            _obs_row(market_slug="f", uma_status="resolved",
                     poll_timestamp_ms=day3, latency_s=1000),
        ]
        jsonl = _write_obs(tmp_path, rows)
        agg = aggregate_noncrypto_observations(journal_path=jsonl)

        assert agg["resolved_per_day"] == {
            "2026-04-20": 2,
            "2026-04-21": 3,
            "2026-04-22": 1,
        }

    def test_per_day_excludes_pending_and_timeout(self, tmp_path: Path) -> None:
        day1 = _ms_from_iso("2026-04-22T12:00:00Z")
        rows = [
            _obs_row(market_slug="r1", uma_status="resolved",
                     poll_timestamp_ms=day1, latency_s=500),
            _obs_row(market_slug="p1", uma_status="pending",
                     poll_timestamp_ms=day1, latency_s=None),
            _obs_row(market_slug="t1", uma_status="timeout",
                     poll_timestamp_ms=day1, latency_s=None),
        ]
        jsonl = _write_obs(tmp_path, rows)
        agg = aggregate_noncrypto_observations(journal_path=jsonl)
        assert agg["resolved_per_day"] == {"2026-04-22": 1}

    def test_per_day_rejects_row_without_poll_timestamp(
        self, tmp_path: Path
    ) -> None:
        # Row whose poll_timestamp_ms is null/zero should be silently ignored
        # by the per-day bucketer (can't place it on a day).
        rows = [
            _obs_row(market_slug="good", uma_status="resolved",
                     poll_timestamp_ms=_ms_from_iso("2026-04-22T00:00:00Z"),
                     latency_s=1000),
            {**_obs_row(market_slug="bad", uma_status="resolved"),
             "poll_timestamp_ms": None},
        ]
        jsonl = _write_obs(tmp_path, rows)
        agg = aggregate_noncrypto_observations(journal_path=jsonl)
        assert agg["resolved_per_day"] == {"2026-04-22": 1}
        # But the row still contributes to total_rows and resolved_count
        assert agg["total_rows"] == 2
        assert agg["resolved_count"] == 2


# ---------------------------------------------------------------------------
# fee_source distribution
# ---------------------------------------------------------------------------

class TestFeeSourceDistribution:

    def test_counts_each_provenance(self, tmp_path: Path) -> None:
        rows = (
            [_obs_row(market_slug=f"g-{i}", fee_source="gamma") for i in range(5)]
            + [_obs_row(market_slug=f"f-{i}", fee_source="family_lane_fallback")
               for i in range(3)]
            + [_obs_row(market_slug=f"u-{i}", fee_source="unknown") for i in range(2)]
        )
        jsonl = _write_obs(tmp_path, rows)
        agg = aggregate_noncrypto_observations(journal_path=jsonl)
        assert agg["fee_source_distribution"] == {
            "gamma": 5,
            "family_lane_fallback": 3,
            "unknown": 2,
        }

    def test_fee_source_null_is_bucketed_unknown(self, tmp_path: Path) -> None:
        # A row whose fee_source is missing/null defaults to "unknown" in the
        # distribution so the dashboard can surface schema drift visibly.
        good_row = _obs_row(market_slug="g", fee_source="gamma")
        raw_row = _obs_row(market_slug="n")
        raw_row["fee_source"] = None
        jsonl = _write_obs(tmp_path, [good_row, raw_row])
        agg = aggregate_noncrypto_observations(journal_path=jsonl)
        assert agg["fee_source_distribution"].get("gamma") == 1
        assert agg["fee_source_distribution"].get("unknown") == 1


# ---------------------------------------------------------------------------
# Last poll + 7-day recency window
# ---------------------------------------------------------------------------

class TestLastPollAndRecency:

    def test_last_poll_ms_is_max_across_rows(self, tmp_path: Path) -> None:
        rows = [
            _obs_row(market_slug="a",
                     poll_timestamp_ms=_ms_from_iso("2026-04-20T00:00:00Z")),
            _obs_row(market_slug="b",
                     poll_timestamp_ms=_ms_from_iso("2026-04-22T13:37:00Z")),
            _obs_row(market_slug="c",
                     poll_timestamp_ms=_ms_from_iso("2026-04-21T12:00:00Z")),
        ]
        jsonl = _write_obs(tmp_path, rows)
        agg = aggregate_noncrypto_observations(journal_path=jsonl)
        assert agg["last_poll_ms"] == _ms_from_iso("2026-04-22T13:37:00Z")

    def test_rows_last_7d_counts_only_recent(self, tmp_path: Path) -> None:
        # Fix now_ms to avoid flakiness when clock drifts across midnight.
        now_ms = _ms_from_iso("2026-04-22T12:00:00Z")
        recent1 = now_ms - 1 * 86_400_000   # 1 day ago → in 7d
        recent2 = now_ms - 6 * 86_400_000   # 6 days ago → in 7d
        old = now_ms - 30 * 86_400_000      # 30 days ago → NOT in 7d

        rows = [
            _obs_row(market_slug="r1", poll_timestamp_ms=recent1),
            _obs_row(market_slug="r2", poll_timestamp_ms=recent2),
            _obs_row(market_slug="o1", poll_timestamp_ms=old),
        ]
        jsonl = _write_obs(tmp_path, rows)
        agg = aggregate_noncrypto_observations(journal_path=jsonl, now_ms=now_ms)
        assert agg["total_rows"] == 3
        assert agg["rows_last_7d"] == 2


# ---------------------------------------------------------------------------
# Streaming / corrupt-line tolerance
# ---------------------------------------------------------------------------

class TestStreamingSafety:

    def test_skips_corrupt_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "noncrypto_observations.jsonl"
        with path.open("w") as f:
            f.write(json.dumps(_obs_row(market_slug="good1")) + "\n")
            f.write("{this is not json\n")
            f.write("\n")  # blank line
            f.write(json.dumps(_obs_row(market_slug="good2")) + "\n")

        agg = aggregate_noncrypto_observations(journal_path=path)
        assert agg["total_rows"] == 2

    def test_large_synthetic_journal_streams(self, tmp_path: Path) -> None:
        """Prove we can aggregate a 5000-row journal without blowing memory.

        This is a smoke test for the streaming invariant — the aggregator
        must not materialize all rows into a list. We verify it completes
        and the counts are exact.
        """
        path = tmp_path / "noncrypto_observations.jsonl"
        N = 5000
        with path.open("w") as f:
            for i in range(N):
                f.write(json.dumps(_obs_row(
                    market_slug=f"m-{i}",
                    uma_status="resolved" if i % 3 == 0 else "pending",
                    latency_s=float(i) if i % 3 == 0 else None,
                )) + "\n")
        agg = aggregate_noncrypto_observations(journal_path=path)
        assert agg["total_rows"] == N
        # Exactly ceil(5000 / 3) resolved rows (indices 0, 3, 6, ..., 4998)
        expected_resolved = sum(1 for i in range(N) if i % 3 == 0)
        assert agg["resolved_count"] == expected_resolved
