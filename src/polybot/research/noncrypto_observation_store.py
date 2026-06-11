"""Wave 2 Day-3 deliverable — write-only JSONL journal for non-crypto observations.

Per `Upload/wave2_pivot_implementation_spec_2026-04-22.md` §3c + §4a + §7 Day 3.

Responsibilities:
- Append a row to `data/noncrypto_observations.jsonl` for every polling instant
  of every discovered non-crypto market.
- Each row is a flat dict: market metadata at discovery + current UMA resolution
  state at poll time.
- Observation-only — NO positions, NO fills, NO PnL, NO state machine.

Idempotency model: append-only. Each call to `record_observation()` writes a
new row. Readers deduplicate by `(market_slug, poll_timestamp_ms)` — keeping
the LATEST poll per market is a read-time concern, not a writer concern.

Schema (flat dict; all keys always present; nullable fields use `null`):

    {
      "schema_version": 1,

      # Observation mode (§7 Day 5)
      "observation_type": "live" | "backfill",

      # Market metadata (captured at discovery — stable across polls)
      "market_slug": str,
      "event_slug": str | null,
      "family": "EL" | "NE" | ...,        # from classify_market()
      "question": str,
      "end_date": ISO str | null,
      "tags": list[str],
      "condition_id": str | null,
      "yes_token_id": str | null,
      "no_token_id": str | null,
      "volume_24h": float | null,
      "liquidity": float | null,
      "discovered_at_ms": int,

      # Fee capture (§6d)
      "fee_rate": float,                   # resolved by get_market_fee_params
      "fee_exponent": int,
      "fee_source": "gamma"                # explicit Gamma feeRate present
                    | "family_lane_fallback"  # family→lane default used
                    | "unknown",           # neither yielded a value
      "gamma_fee_rate": float | null,      # raw Gamma feeRate (None if absent)
      "gamma_fee_exponent": int | null,

      # UMA resolution state at this poll (from UmaResolution.to_dict)
      "uma_status": "resolved" | "pending" | "disputed" | "timeout"
                    | "not_yet_ended" | "unknown",
      "closed_time": ISO str | null,
      "resolution_source": str | null,     # Gamma resolvedBy (metadata)
      "outcome_token": str | null,
      "poll_timestamp_ms": int,
      "latency_s": float | null,           # endDate → closedTime (resolved only)
    }

See `tests/test_noncrypto_observation_store.py` for default-gate unit tests
exercising idempotency, schema completeness, and family-filtered reads.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

logger = logging.getLogger(__name__)


SCHEMA_VERSION = 1
DEFAULT_JOURNAL_PATH = Path("data/noncrypto_observations.jsonl")


@dataclass(frozen=True)
class NoncryptoMarketMeta:
    """Market metadata captured at discovery time.

    All fee fields are captured per §6d. `fee_source` disambiguates the three
    possible provenance states — "gamma" (explicit Gamma-populated), "family_lane_fallback"
    (derived from family→lane mapping), "unknown" (neither yielded a value).
    """
    market_slug: str
    event_slug: str | None
    family: str                          # classify_market() output: "EL", "NE", ...
    question: str
    end_date: str | None                 # ISO string; null if Gamma did not populate
    tags: tuple[str, ...]                # tuple for immutability

    # Polymarket token / condition info (useful for future Wave 3 pre-reg)
    condition_id: str | None = None
    yes_token_id: str | None = None
    no_token_id: str | None = None

    # Volume / liquidity at discovery (Gamma-populated; may be None on thin markets)
    volume_24h: float | None = None
    liquidity: float | None = None

    # Fee capture (§6d) — resolved by _build_fee_raw + get_market_fee_params
    fee_rate: float = 0.0
    fee_exponent: int = 0
    fee_source: str = "unknown"          # "gamma" | "family_lane_fallback" | "unknown"
    gamma_fee_rate: float | None = None  # raw Gamma feeRate (pre-fallback)
    gamma_fee_exponent: int | None = None

    # Wall-clock at discovery (caller provides — unit tests freeze it)
    discovered_at_ms: int = 0


def _build_observation_row(
    meta: NoncryptoMarketMeta,
    uma_resolution: dict[str, Any],
    *,
    observation_type: str = "live",
) -> dict[str, Any]:
    """Merge market metadata + UMA resolution dict into a flat JSONL row.

    `uma_resolution` is the output of `UmaResolution.to_dict()` (see
    `polybot.research.uma_adapter`). We flatten its keys into the row alongside
    the meta fields, so readers can deserialize a single row without joining.

    We accept a plain dict (not a `UmaResolution` instance) to keep this
    module decoupled from `uma_adapter` for testing — callers pass the dict
    directly or via `resolution.to_dict()`.

    `observation_type` is "backfill" for the Day-5 historical pass and "live"
    for the forward observation loop. Day-7 §4b.1 counts both toward the
    throughput numerator; §4b.2 (UMA latency distribution) uses live-only.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "observation_type": observation_type,
        # Market metadata
        "market_slug": meta.market_slug,
        "event_slug": meta.event_slug,
        "family": meta.family,
        "question": meta.question,
        "end_date": meta.end_date,
        "tags": list(meta.tags),
        "condition_id": meta.condition_id,
        "yes_token_id": meta.yes_token_id,
        "no_token_id": meta.no_token_id,
        "volume_24h": meta.volume_24h,
        "liquidity": meta.liquidity,
        "discovered_at_ms": meta.discovered_at_ms,
        # Fee capture
        "fee_rate": meta.fee_rate,
        "fee_exponent": meta.fee_exponent,
        "fee_source": meta.fee_source,
        "gamma_fee_rate": meta.gamma_fee_rate,
        "gamma_fee_exponent": meta.gamma_fee_exponent,
        # UMA resolution state — renamed status→uma_status to avoid collision
        "uma_status": uma_resolution.get("status"),
        "closed_time": uma_resolution.get("closed_time"),
        "resolution_source": uma_resolution.get("resolution_source"),
        "outcome_token": uma_resolution.get("outcome_token"),
        "poll_timestamp_ms": uma_resolution.get("poll_timestamp_ms"),
        "latency_s": uma_resolution.get("latency_s"),
    }


class NoncryptoObservationStore:
    """Append-only JSONL journal for non-crypto observation rows.

    Write-only at the writer's perspective — the store never modifies or
    deletes existing rows. Readers (Day-7 kill test, Wave 3 pre-reg) handle
    dedup.

    Thread-safety: the `record_observation()` path opens + writes + flushes
    + fsyncs in a single call. On POSIX, file append is atomic up to
    PIPE_BUF, but JSONL rows can exceed that. Callers that run multiple
    recorder processes MUST serialize writes externally (e.g. one writer
    per process, merge downstream). For Wave 2 the recorder is single-
    process, so no external lock is needed.
    """

    def __init__(self, journal_path: Path | str = DEFAULT_JOURNAL_PATH) -> None:
        self._journal_path = Path(journal_path)
        self._journal_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def journal_path(self) -> Path:
        return self._journal_path

    def record_observation(
        self,
        market_meta: NoncryptoMarketMeta,
        uma_resolution: dict[str, Any],
        *,
        observation_type: str = "live",
    ) -> dict[str, Any]:
        """Append one observation row to the journal.

        Returns the row as a dict (caller may want to inspect it for
        logging, dashboard push, etc.).

        The row is the flat merge of `market_meta` (as dict) and
        `uma_resolution` (UmaResolution.to_dict output). No dedup — every
        call appends a new row.

        `observation_type` defaults to "live"; pass "backfill" from the
        Day-5 historical replay path (per spec §7 Day 5).
        """
        row = _build_observation_row(
            market_meta, uma_resolution, observation_type=observation_type,
        )
        try:
            with open(self._journal_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError as exc:
            # Do NOT raise — observation-only path should not propagate
            # disk errors into the discovery/polling loop. Log loud and
            # continue; the kill test will fail naturally if rows are
            # missing.
            logger.error(
                "Failed to append observation for %s (status=%s): %s",
                market_meta.market_slug, uma_resolution.get("status"), exc,
            )
        return row

    def read_all(self) -> list[dict[str, Any]]:
        """Read every row from the journal.

        Default-gate tests use this to assert schema / idempotency. Large
        production journals (hundreds of thousands of rows) should stream
        via `iter_rows()` to avoid RAM pressure — see CLAUDE.md "Large File
        Safety".
        """
        return list(self.iter_rows())

    def iter_rows(self) -> Iterable[dict[str, Any]]:
        """Stream rows one at a time. Skips corrupt lines with a warning."""
        if not self._journal_path.exists():
            return
        with open(self._journal_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    yield json.loads(stripped)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Skipping corrupt line in %s: %s",
                        self._journal_path, exc,
                    )
                    continue

    def latest_per_market(self) -> dict[str, dict[str, Any]]:
        """Read-side dedup: return {market_slug: latest_row_by_poll_ts}.

        "Latest" = highest `poll_timestamp_ms`. Non-`resolved` rows are
        kept if they are the latest observation (a market may be observed
        as `pending` and never reach `resolved` within Wave 2's 7-day
        window).
        """
        out: dict[str, dict[str, Any]] = {}
        for row in self.iter_rows():
            slug = row.get("market_slug")
            if not slug:
                continue
            prev = out.get(slug)
            if prev is None or (
                (row.get("poll_timestamp_ms") or 0) >= (prev.get("poll_timestamp_ms") or 0)
            ):
                out[slug] = row
        return out

    def family_counts(self) -> dict[str, int]:
        """Distinct-market count per family (for Day-7 throughput audits)."""
        latest = self.latest_per_market()
        counts: dict[str, int] = {}
        for row in latest.values():
            fam = row.get("family") or "unclassified"
            counts[fam] = counts.get(fam, 0) + 1
        return counts

    def resolved_per_day(
        self,
        *,
        observation_type: str | None = None,
        bucket_by: Literal["poll_timestamp", "end_date"] = "poll_timestamp",
    ) -> dict[str, int]:
        """Count of distinct resolved markets per UTC day.

        Default bucket: `poll_timestamp_ms` UTC day (= `written_at` under
        `Upload/wave2_pivot_implementation_spec_v3_addendum_2026-04-22.md`
        §B.3 LOCK). Prior implementation defaulted to `end_date` bucketing,
        which Task 04 §2a shows is non-compliant: Day-5 historical backfill
        rows carry the market's scheduled `end_date` (e.g. 2025-12-31) even
        though they were written on Day 5 — bucketing by `end_date` would
        scatter a single Day-5 workload across the political calendar.

        Dedup model: per (day, market_slug, observation_type-filter) — a
        market with multiple resolved rows on the same day counts ONCE in
        that day's bucket. This matches the spec's intent that each market
        contributes once to daily throughput regardless of re-poll count.

        `observation_type` filter: None counts every type together; "live"
        or "backfill" restricts. A dual-type market (same slug in both
        backfill + live rows) counts in its "live" day under `"live"`, its
        "backfill" day under `"backfill"`, and in both days' buckets under
        the default (type=None). This is spec-consistent with §4b.1 (both
        count) and §4b.2 (live-only for latency).

        `bucket_by="end_date"` is kept as an explicit opt-in for ad-hoc
        diagnostics — NOT the Day-7 gate. Callers that need gate semantics
        must accept the default.

        Raises `ValueError` if `bucket_by` is an unknown literal — avoids
        silent-wrong-bucket bugs at distance.
        """
        if bucket_by not in ("poll_timestamp", "end_date"):
            raise ValueError(
                f"Unknown bucket_by={bucket_by!r}; "
                "expected 'poll_timestamp' or 'end_date'"
            )

        seen: dict[str, set[str]] = {}  # day_key -> {market_slug, ...}
        for row in self.iter_rows():
            if row.get("uma_status") != "resolved":
                continue
            if observation_type is not None and row.get("observation_type") != observation_type:
                continue
            slug = row.get("market_slug")
            if not slug:
                continue

            if bucket_by == "poll_timestamp":
                ms = row.get("poll_timestamp_ms")
                if not isinstance(ms, (int, float)):
                    continue
                try:
                    day = datetime.fromtimestamp(
                        ms / 1000.0, tz=timezone.utc
                    ).strftime("%Y-%m-%d")
                except (OSError, ValueError, OverflowError):
                    continue
            else:  # "end_date"
                ed = row.get("end_date")
                if not isinstance(ed, str) or len(ed) < 10:
                    continue
                day = ed[:10]

            seen.setdefault(day, set()).add(slug)
        return {day: len(slugs) for day, slugs in seen.items()}
