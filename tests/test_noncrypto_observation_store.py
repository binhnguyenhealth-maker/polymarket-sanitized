"""Unit tests for `polybot.research.noncrypto_observation_store` — Tier 1.

Per Wave 2 spec §8b: verifies JSONL schema + idempotent writes. Default gate,
no network. Uses a tmp_path journal so tests are isolated.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from polybot.research.noncrypto_observation_store import (
    SCHEMA_VERSION,
    NoncryptoMarketMeta,
    NoncryptoObservationStore,
    _build_observation_row,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_meta(**overrides) -> NoncryptoMarketMeta:
    defaults = dict(
        market_slug="macron-out-in-2025-834",
        event_slug="macron-out-in-2025",
        family="EL",
        question="Macron out in 2025?",
        end_date="2025-12-31T12:00:00Z",
        tags=("politics", "france"),
        condition_id="0xabc",
        yes_token_id="tok-yes",
        no_token_id="tok-no",
        volume_24h=10_000.0,
        liquidity=5_000.0,
        fee_rate=0.04,
        fee_exponent=1,
        fee_source="family_lane_fallback",
        gamma_fee_rate=None,
        gamma_fee_exponent=None,
        discovered_at_ms=1_800_000_000_000,
    )
    defaults.update(overrides)
    return NoncryptoMarketMeta(**defaults)


def _day_start_ms(iso_day: str) -> int:
    """Return epoch-ms for YYYY-MM-DD 00:00:00Z."""
    from datetime import datetime, timezone as _tz
    return int(
        datetime.strptime(iso_day, "%Y-%m-%d")
        .replace(tzinfo=_tz.utc).timestamp() * 1000
    )


def _sample_resolution(
    *,
    status: str = "resolved",
    closed_time: str | None = "2026-01-01T00:00:00Z",
    poll_ms: int = 1_800_000_100_000,
    latency_s: float | None = 43_200.0,
) -> dict:
    return {
        "market_slug": "macron-out-in-2025-834",
        "status": status,
        "closed_time": closed_time,
        "end_date": "2025-12-31T12:00:00Z",
        "resolution_source": "0xdef",
        "outcome_token": None,
        "poll_timestamp_ms": poll_ms,
        "latency_s": latency_s,
    }


# ---------------------------------------------------------------------------
# Row builder — schema completeness
# ---------------------------------------------------------------------------

class TestBuildObservationRow:

    def test_all_required_keys_present(self) -> None:
        row = _build_observation_row(_sample_meta(), _sample_resolution())
        required = {
            "schema_version", "observation_type",
            "market_slug", "event_slug", "family", "question", "end_date",
            "tags", "condition_id", "yes_token_id", "no_token_id",
            "volume_24h", "liquidity", "discovered_at_ms",
            "fee_rate", "fee_exponent", "fee_source",
            "gamma_fee_rate", "gamma_fee_exponent",
            "uma_status", "closed_time", "resolution_source",
            "outcome_token", "poll_timestamp_ms", "latency_s",
        }
        missing = required - set(row.keys())
        assert not missing, f"Missing keys in observation row: {missing}"

    def test_observation_type_defaults_to_live(self) -> None:
        row = _build_observation_row(_sample_meta(), _sample_resolution())
        assert row["observation_type"] == "live"

    def test_observation_type_backfill_passed_through(self) -> None:
        row = _build_observation_row(
            _sample_meta(), _sample_resolution(),
            observation_type="backfill",
        )
        assert row["observation_type"] == "backfill"

    def test_schema_version_is_one(self) -> None:
        row = _build_observation_row(_sample_meta(), _sample_resolution())
        assert row["schema_version"] == SCHEMA_VERSION == 1

    def test_uma_status_renamed_to_avoid_collision(self) -> None:
        # Meta dataclass has no "status" field, but UMA resolution does;
        # the row flattens them with the UMA status under a distinct key.
        row = _build_observation_row(_sample_meta(), _sample_resolution())
        assert "uma_status" in row
        assert "status" not in row  # prevents ambiguity in downstream SQL

    def test_tags_preserved_as_list(self) -> None:
        row = _build_observation_row(
            _sample_meta(tags=("a", "b", "c")), _sample_resolution()
        )
        assert row["tags"] == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# NoncryptoObservationStore.record_observation — append semantics
# ---------------------------------------------------------------------------

class TestRecordObservation:

    def test_single_write_roundtrips_through_file(self, tmp_path: Path) -> None:
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        written = store.record_observation(_sample_meta(), _sample_resolution())

        rows = store.read_all()
        assert len(rows) == 1
        assert rows[0]["market_slug"] == "macron-out-in-2025-834"
        assert rows[0] == written

    def test_multiple_writes_append_not_overwrite(self, tmp_path: Path) -> None:
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        store.record_observation(_sample_meta(), _sample_resolution(poll_ms=1_000))
        store.record_observation(_sample_meta(), _sample_resolution(poll_ms=2_000))
        store.record_observation(_sample_meta(), _sample_resolution(poll_ms=3_000))

        rows = store.read_all()
        assert len(rows) == 3
        # Order preserved in the journal
        assert [r["poll_timestamp_ms"] for r in rows] == [1_000, 2_000, 3_000]

    def test_row_is_valid_json(self, tmp_path: Path) -> None:
        # No binary-level corruption: each line parses cleanly.
        path = tmp_path / "obs.jsonl"
        store = NoncryptoObservationStore(path)
        store.record_observation(_sample_meta(), _sample_resolution())
        store.record_observation(_sample_meta(), _sample_resolution(status="pending"))

        lines = path.read_text().splitlines()
        assert len(lines) == 2
        for line in lines:
            parsed = json.loads(line)
            assert "market_slug" in parsed
            assert "uma_status" in parsed

    def test_returns_row_for_caller_inspection(self, tmp_path: Path) -> None:
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        row = store.record_observation(_sample_meta(), _sample_resolution())
        assert row["uma_status"] == "resolved"
        assert row["family"] == "EL"
        assert row["fee_rate"] == 0.04

    def test_creates_parent_directory(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "nest" / "obs.jsonl"
        assert not nested.parent.exists()
        NoncryptoObservationStore(nested)
        assert nested.parent.exists()

    def test_journal_path_property(self, tmp_path: Path) -> None:
        path = tmp_path / "my.jsonl"
        store = NoncryptoObservationStore(path)
        assert store.journal_path == path


# ---------------------------------------------------------------------------
# Read-side dedup + aggregations
# ---------------------------------------------------------------------------

class TestLatestPerMarket:

    def test_empty_journal_returns_empty_dict(self, tmp_path: Path) -> None:
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        assert store.latest_per_market() == {}

    def test_keeps_highest_poll_timestamp_per_slug(self, tmp_path: Path) -> None:
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        store.record_observation(
            _sample_meta(market_slug="slug-a"),
            _sample_resolution(status="pending", poll_ms=1_000),
        )
        store.record_observation(
            _sample_meta(market_slug="slug-a"),
            _sample_resolution(status="resolved", poll_ms=2_000),
        )
        store.record_observation(
            _sample_meta(market_slug="slug-b"),
            _sample_resolution(status="pending", poll_ms=1_500),
        )

        latest = store.latest_per_market()
        assert set(latest.keys()) == {"slug-a", "slug-b"}
        assert latest["slug-a"]["uma_status"] == "resolved"
        assert latest["slug-a"]["poll_timestamp_ms"] == 2_000
        assert latest["slug-b"]["uma_status"] == "pending"

    def test_skips_corrupt_lines_with_warning(
        self, tmp_path: Path, caplog
    ) -> None:
        path = tmp_path / "obs.jsonl"
        store = NoncryptoObservationStore(path)
        store.record_observation(_sample_meta(), _sample_resolution())
        # Inject a corrupt line between good rows
        with open(path, "a") as f:
            f.write("{not valid json\n")
        store.record_observation(
            _sample_meta(market_slug="other"), _sample_resolution()
        )

        rows = store.read_all()
        assert len(rows) == 2
        slugs = {r["market_slug"] for r in rows}
        assert slugs == {"macron-out-in-2025-834", "other"}


class TestFamilyCounts:

    def test_counts_distinct_markets_per_family(self, tmp_path: Path) -> None:
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        store.record_observation(
            _sample_meta(market_slug="el-1", family="EL"),
            _sample_resolution(poll_ms=1_000),
        )
        # Duplicate poll of el-1 (latest wins → still 1 EL)
        store.record_observation(
            _sample_meta(market_slug="el-1", family="EL"),
            _sample_resolution(poll_ms=2_000),
        )
        store.record_observation(
            _sample_meta(market_slug="el-2", family="EL"),
            _sample_resolution(poll_ms=1_500),
        )
        store.record_observation(
            _sample_meta(market_slug="ne-1", family="NE"),
            _sample_resolution(poll_ms=1_100),
        )

        assert store.family_counts() == {"EL": 2, "NE": 1}


class TestResolvedPerDay:

    def test_groups_by_end_date_utc_day_when_opted_in(self, tmp_path: Path) -> None:
        """Explicit `bucket_by="end_date"` groups by end_date UTC day.
        This is the LEGACY behavior (pre-§B.3 lock); kept as diagnostic.
        """
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        store.record_observation(
            _sample_meta(market_slug="a", end_date="2026-04-22T12:00:00Z"),
            _sample_resolution(status="resolved", poll_ms=1),
        )
        store.record_observation(
            _sample_meta(market_slug="b", end_date="2026-04-22T23:59:59Z"),
            _sample_resolution(status="resolved", poll_ms=1),
        )
        store.record_observation(
            _sample_meta(market_slug="c", end_date="2026-04-23T00:00:00Z"),
            _sample_resolution(status="resolved", poll_ms=1),
        )
        # Non-resolved: excluded
        store.record_observation(
            _sample_meta(market_slug="d", end_date="2026-04-22T12:00:00Z"),
            _sample_resolution(status="pending", poll_ms=1, closed_time=None),
        )

        assert store.resolved_per_day(bucket_by="end_date") == {
            "2026-04-22": 2, "2026-04-23": 1,
        }

    def test_handles_space_separator_timestamp_in_end_date_mode(
        self, tmp_path: Path,
    ) -> None:
        # Gamma has been observed to emit "2026-01-01 09:08:43+00";
        # first 10 chars still identify the day correctly.
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        store.record_observation(
            _sample_meta(market_slug="a", end_date="2026-01-01 09:08:43+00"),
            _sample_resolution(status="resolved", poll_ms=1),
        )
        assert store.resolved_per_day(bucket_by="end_date") == {"2026-01-01": 1}

    def test_missing_end_date_is_skipped_in_end_date_mode(
        self, tmp_path: Path,
    ) -> None:
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        store.record_observation(
            _sample_meta(market_slug="a", end_date=None),
            _sample_resolution(status="resolved", poll_ms=1),
        )
        assert store.resolved_per_day(bucket_by="end_date") == {}

    def test_filter_by_observation_type(self, tmp_path: Path) -> None:
        """Smoke test: type filter works; buckets land on expected days
        under default (`poll_timestamp`) semantics.

        Poll timestamps chosen so that each row falls on a different
        UTC day — so buckets match 1:1 with observation_type filtering.
        """
        day_22_start = _day_start_ms("2026-04-22")
        day_23_start = _day_start_ms("2026-04-23")
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        store.record_observation(
            _sample_meta(market_slug="a", end_date="2026-04-22T00:00:00Z"),
            _sample_resolution(status="resolved", poll_ms=day_22_start + 3600_000),
            observation_type="live",
        )
        store.record_observation(
            _sample_meta(market_slug="b", end_date="2026-04-22T00:00:00Z"),
            _sample_resolution(status="resolved", poll_ms=day_22_start + 7200_000),
            observation_type="backfill",
        )
        store.record_observation(
            _sample_meta(market_slug="c", end_date="2026-04-23T00:00:00Z"),
            _sample_resolution(status="resolved", poll_ms=day_23_start + 3600_000),
            observation_type="backfill",
        )

        # Default (both types counted) — per §4b.1
        assert store.resolved_per_day() == {"2026-04-22": 2, "2026-04-23": 1}
        # Live-only — per §4b.2 UMA latency needs forward observations
        assert store.resolved_per_day(observation_type="live") == {"2026-04-22": 1}
        # Backfill-only
        assert store.resolved_per_day(observation_type="backfill") == {
            "2026-04-22": 1, "2026-04-23": 1,
        }

    # --- §B.3 addendum LOCK: written_at bucketing ---

    def test_default_bucket_is_poll_timestamp_not_end_date(
        self, tmp_path: Path,
    ) -> None:
        """§B.3 addendum LOCK: default bucket is `poll_timestamp_ms` UTC day
        (= "written_at"), NOT `end_date`. Prior default was end_date — that
        was non-compliant with the spec and is fixed here.

        Construct a market with endDate FAR in the past but written_at in
        the near term (the Day-5 backfill scenario). Default bucketing must
        put it in the written_at day, not end_date day.
        """
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        # endDate = 2024-06-01 (far past), written_at = 2026-04-22 (Day 5)
        written_at_ms = _day_start_ms("2026-04-22") + 3600_000  # 2026-04-22T01:00:00Z
        store.record_observation(
            _sample_meta(market_slug="old", end_date="2024-06-01T00:00:00Z"),
            _sample_resolution(
                status="resolved",
                poll_ms=written_at_ms,
                closed_time="2024-06-01T12:00:00Z",
            ),
            observation_type="backfill",
        )

        # Default MUST bucket by poll_timestamp (written_at), so key is
        # 2026-04-22 not 2024-06-01. If this test fails, we regressed to
        # end_date bucketing which is banned by addendum §B.3.
        assert store.resolved_per_day() == {"2026-04-22": 1}

        # Explicit opt-in to end_date bucketing still works (for diagnostics).
        assert store.resolved_per_day(bucket_by="end_date") == {"2024-06-01": 1}

    def test_dual_type_market_counts_once_per_type_per_day(
        self, tmp_path: Path,
    ) -> None:
        """Regression: a market that appears in BOTH backfill AND live rows
        must be counted correctly by every resolved_per_day view.

        The prior implementation used latest_per_market() which kept only
        the most recent row; filtering by observation_type then hid any
        market whose latest was not that type. Now: each row is evaluated
        independently and deduped by (bucket_day, market_slug) per type.
        """
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        day_5 = _day_start_ms("2026-04-22") + 3600_000
        day_6 = _day_start_ms("2026-04-23") + 3600_000

        # Same slug, two rows: backfill on Day 5, live re-poll on Day 6
        store.record_observation(
            _sample_meta(market_slug="dual"),
            _sample_resolution(status="resolved", poll_ms=day_5),
            observation_type="backfill",
        )
        store.record_observation(
            _sample_meta(market_slug="dual"),
            _sample_resolution(status="resolved", poll_ms=day_6),
            observation_type="live",
        )

        # Default: counted once per (day, slug) — so appears on BOTH days
        assert store.resolved_per_day() == {"2026-04-22": 1, "2026-04-23": 1}
        # Backfill-only: present on its day (not hidden by later live row)
        assert store.resolved_per_day(observation_type="backfill") == {
            "2026-04-22": 1,
        }
        # Live-only: present on live day
        assert store.resolved_per_day(observation_type="live") == {
            "2026-04-23": 1,
        }

    def test_dual_type_market_on_same_day_dedups_to_one_per_type(
        self, tmp_path: Path,
    ) -> None:
        """When backfill + live rows land on the same written_at day for
        the same slug, each type counts ONE per-type, total is ONE
        distinct-market count (not two)."""
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        base = _day_start_ms("2026-04-22") + 3600_000
        store.record_observation(
            _sample_meta(market_slug="same-day-dual"),
            _sample_resolution(status="resolved", poll_ms=base),
            observation_type="backfill",
        )
        store.record_observation(
            _sample_meta(market_slug="same-day-dual"),
            _sample_resolution(status="resolved", poll_ms=base + 7200_000),
            observation_type="live",
        )
        assert store.resolved_per_day() == {"2026-04-22": 1}  # distinct slugs
        assert store.resolved_per_day(observation_type="backfill") == {"2026-04-22": 1}
        assert store.resolved_per_day(observation_type="live") == {"2026-04-22": 1}

    def test_many_repolls_of_same_slug_on_same_day_count_once(
        self, tmp_path: Path,
    ) -> None:
        """A market re-polled multiple times on the same written_at day
        counts ONCE in that day's bucket — dedup is by market_slug, not
        by row. Prevents inflation when the resolution cycle re-polls
        the same market multiple times within a day."""
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        base = _day_start_ms("2026-04-22") + 3600_000
        for offset_h in (0, 2, 4, 6):
            store.record_observation(
                _sample_meta(market_slug="repolled"),
                _sample_resolution(
                    status="resolved", poll_ms=base + offset_h * 3600_000,
                ),
                observation_type="live",
            )
        # Four rows, all resolved, all same slug, same day → count = 1
        assert store.resolved_per_day() == {"2026-04-22": 1}
        assert store.resolved_per_day(observation_type="live") == {"2026-04-22": 1}

    def test_bucket_by_end_date_still_supported_for_diagnostics(
        self, tmp_path: Path,
    ) -> None:
        """Explicit end_date bucketing available for ad-hoc analysis.
        Not spec-aligned for the Day-7 gate, but useful diagnostically."""
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        store.record_observation(
            _sample_meta(market_slug="x", end_date="2025-12-31T12:00:00Z"),
            _sample_resolution(
                status="resolved",
                poll_ms=_day_start_ms("2026-04-22") + 3600_000,
            ),
            observation_type="backfill",
        )
        assert store.resolved_per_day(bucket_by="end_date") == {"2025-12-31": 1}
        assert store.resolved_per_day(bucket_by="poll_timestamp") == {"2026-04-22": 1}

    def test_unknown_bucket_by_raises(self, tmp_path: Path) -> None:
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        with pytest.raises(ValueError, match="bucket_by"):
            store.resolved_per_day(bucket_by="nonsense")  # type: ignore[arg-type]

    def test_missing_poll_timestamp_skipped_under_default(
        self, tmp_path: Path,
    ) -> None:
        """Rows without a valid poll_timestamp_ms are silently skipped
        (should never happen in practice, defensive)."""
        store = NoncryptoObservationStore(tmp_path / "obs.jsonl")
        # Hand-craft a corrupt-ish row missing poll_timestamp_ms
        path = tmp_path / "obs.jsonl"
        import json
        with open(path, "a") as f:
            f.write(json.dumps({
                "schema_version": 1,
                "observation_type": "live",
                "market_slug": "ghost",
                "uma_status": "resolved",
                "end_date": "2026-04-22T00:00:00Z",
                # poll_timestamp_ms intentionally missing
            }) + "\n")
        assert store.resolved_per_day() == {}  # skipped under written_at
        # But end_date bucketing still finds it
        assert store.resolved_per_day(bucket_by="end_date") == {"2026-04-22": 1}


class TestIterRowsStreaming:

    def test_iter_rows_on_missing_file_is_empty(self, tmp_path: Path) -> None:
        store = NoncryptoObservationStore(tmp_path / "never_written.jsonl")
        assert list(store.iter_rows()) == []

    def test_iter_rows_skips_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "obs.jsonl"
        store = NoncryptoObservationStore(path)
        store.record_observation(_sample_meta(), _sample_resolution())
        with open(path, "a") as f:
            f.write("\n\n  \n")
        store.record_observation(
            _sample_meta(market_slug="b"), _sample_resolution()
        )
        rows = list(store.iter_rows())
        assert len(rows) == 2
