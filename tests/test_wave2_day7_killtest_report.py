"""Unit tests for `scripts/wave2_day7_killtest_report.py` — Tier 1 default gate.

Exercises the gate-evaluation logic against synthetic journal rows +
status snapshots. No live recorder, no network. Uses tmp_path for journal.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

# scripts is on sys.path via tests/conftest.py
from wave2_day7_killtest_report import (
    CriterionResult,
    DAILY_RESOLVED_FLOOR,
    LATENCY_INTEGRITY_MIN_N,
    compute_report_data,
    evaluate_gate,
    family_verdict,
    load_status_snapshot,
    render_report,
)


def _write_status(tmp_path: Path, **overrides) -> Path:
    base = {
        "ts": "2026-04-29T00:00:00+00:00",
        "cycle": 100,
        "known_slug_count": 2000,
        "discovery": {},
        "resolution": {},
        "bucket_by": "poll_timestamp",
        "bucket_spec_ref": (
            "Upload/wave2_pivot_implementation_spec_v3_addendum_"
            "2026-04-22.md §B.3"
        ),
        "resolved_by_day": {"2026-04-28": 40, "2026-04-29": 35},
        "resolved_by_day_live": {"2026-04-28": 40, "2026-04-29": 35},
        "resolved_by_day_backfill": {"2026-04-22": 800},
        "resolved_total": 875,
        "live_resolved_total": 75,
        "backfill_resolved_total": 800,
    }
    base.update(overrides)
    path = tmp_path / "status.json"
    path.write_text(json.dumps(base))
    return path


def _write_journal(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "obs.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


# ---------------------------------------------------------------------------
# load_status_snapshot — strict input validation
# ---------------------------------------------------------------------------

class TestLoadStatusSnapshot:

    def test_loads_valid_snapshot(self, tmp_path: Path) -> None:
        p = _write_status(tmp_path)
        data = load_status_snapshot(p)
        assert data["bucket_by"] == "poll_timestamp"

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_status_snapshot(tmp_path / "nonexistent.json")

    def test_wrong_bucket_by_rejected(self, tmp_path: Path) -> None:
        """§B.3 LOCK is enforced — a status snapshot that used end_date
        bucketing must NOT be silently published as a gate artifact."""
        p = _write_status(tmp_path, bucket_by="end_date")
        with pytest.raises(ValueError, match=r"\§B\.3|bucket_by"):
            load_status_snapshot(p)

    def test_malformed_json_rejected(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.json"
        p.write_text("{not valid json")
        with pytest.raises(ValueError, match="[Mm]alformed"):
            load_status_snapshot(p)


# ---------------------------------------------------------------------------
# evaluate_gate — each §4b/§4c criterion
# ---------------------------------------------------------------------------

def _make_data(
    tmp_path: Path, *,
    status_overrides: dict | None = None,
    journal_rows: list[dict] | None = None,
    day6: str = "2026-04-28",
    day7: str = "2026-04-29",
):
    status_path = _write_status(tmp_path, **(status_overrides or {}))
    journal_path = _write_journal(tmp_path, journal_rows or [])
    return compute_report_data(
        journal_path=journal_path,
        status_path=status_path,
        day6=day6,
        day7=day7,
    )


class TestCriterion4b1Throughput:
    """§4b.1: both Day 6 and Day 7 live counts ≥ 30."""

    def test_both_days_meet_floor_passes(self, tmp_path: Path) -> None:
        data = _make_data(tmp_path)  # default: 40/35 live
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.1" in x.label)
        assert c.status == "PASS"

    def test_one_day_below_floor_fails(self, tmp_path: Path) -> None:
        data = _make_data(tmp_path, status_overrides={
            "resolved_by_day_live": {"2026-04-28": 40, "2026-04-29": 20},
        })
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.1" in x.label)
        assert c.status == "FAIL"

    def test_backfill_does_not_rescue_day7(self, tmp_path: Path) -> None:
        """§4b.1 under §B.3 LOCK: backfill is Day-5 cumulative credit,
        does NOT help the Day-6/Day-7 per-day gate."""
        data = _make_data(tmp_path, status_overrides={
            "resolved_by_day_live": {"2026-04-28": 40, "2026-04-29": 10},
            "resolved_by_day_backfill": {"2026-04-22": 10_000},
        })
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.1" in x.label)
        # Must FAIL despite massive backfill
        assert c.status == "FAIL"

    def test_missing_day_reads_as_zero(self, tmp_path: Path) -> None:
        data = _make_data(tmp_path, status_overrides={
            "resolved_by_day_live": {"2026-04-28": 40},  # day7 absent
        })
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.1" in x.label)
        assert c.status == "FAIL"
        assert "Day 7=0" in c.observed


class TestCriterion4b2ResolutionIntegrity:

    def test_insufficient_n_returns_na(self, tmp_path: Path) -> None:
        rows = [
            {
                "uma_status": "resolved", "observation_type": "live",
                "latency_s": 3600, "fee_source": "gamma",
                "market_slug": f"m{i}", "family": "EL",
            }
            for i in range(5)  # < MIN_N
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.2" in x.label)
        assert c.status == "N_A"

    def test_n_above_floor_all_within_48h_passes(self, tmp_path: Path) -> None:
        rows = [
            {
                "uma_status": "resolved", "observation_type": "live",
                "latency_s": 3600, "fee_source": "gamma",
                "market_slug": f"m{i}", "family": "EL",
            }
            for i in range(LATENCY_INTEGRITY_MIN_N + 5)
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.2" in x.label)
        assert c.status == "PASS"

    def test_negative_latency_counted_by_absolute_value(
        self, tmp_path: Path,
    ) -> None:
        """Polymarket closes markets early — legitimate negative latency.
        Gate counts |latency| within threshold."""
        rows = [
            {
                "uma_status": "resolved", "observation_type": "backfill",
                # -3h (closed 3h before endDate) — should count as within 48h
                "latency_s": -3 * 3600, "fee_source": "family_lane_fallback",
                "market_slug": f"m{i}", "family": "EL",
            }
            for i in range(LATENCY_INTEGRITY_MIN_N + 5)
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.2" in x.label)
        assert c.status == "PASS"


class TestCriterion4b3FeeCapture:

    def test_all_gamma_or_fallback_passes(self, tmp_path: Path) -> None:
        rows = [
            {"fee_source": "gamma", "uma_status": "resolved",
             "market_slug": f"m{i}", "family": "EL"}
            for i in range(50)
        ] + [
            {"fee_source": "family_lane_fallback", "uma_status": "resolved",
             "market_slug": f"n{i}", "family": "EL"}
            for i in range(50)
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.3" in x.label)
        assert c.status == "PASS"
        assert "100.0%" in c.observed

    def test_over_5pct_unknown_fails(self, tmp_path: Path) -> None:
        rows = [
            {"fee_source": "unknown", "uma_status": "resolved",
             "market_slug": f"u{i}", "family": "EL"}
            for i in range(10)
        ] + [
            {"fee_source": "gamma", "uma_status": "resolved",
             "market_slug": f"g{i}", "family": "EL"}
            for i in range(50)  # 10/60 = ~17% unknown
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.3" in x.label)
        assert c.status == "FAIL"


class TestCriterion4b4Classifier:

    def test_all_el_passes(self, tmp_path: Path) -> None:
        rows = [
            {"family": "EL", "fee_source": "family_lane_fallback",
             "uma_status": "resolved", "market_slug": f"m{i}"}
            for i in range(50)
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.4" in x.label)
        assert c.status == "PASS"

    def test_mostly_non_el_fails(self, tmp_path: Path) -> None:
        rows = [
            {"family": "EL", "fee_source": "family_lane_fallback",
             "uma_status": "resolved", "market_slug": f"e{i}"}
            for i in range(30)
        ] + [
            {"family": "SP", "fee_source": "family_lane_fallback",
             "uma_status": "resolved", "market_slug": f"s{i}"}
            for i in range(20)  # 30/50 = 60% EL < 95%
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4b.4" in x.label)
        assert c.status == "FAIL"


class TestCriterion4c2LatencyBlocker:

    def test_no_rows_returns_na(self, tmp_path: Path) -> None:
        data = _make_data(tmp_path, journal_rows=[])
        out = evaluate_gate(data)
        c = next(x for x in out if "§4c.2" in x.label)
        assert c.status == "N_A"

    def test_many_pending_fails(self, tmp_path: Path) -> None:
        # 50% pending — exceeds 30% fail threshold
        rows = [
            {"uma_status": "pending", "observation_type": "live",
             "fee_source": "family_lane_fallback",
             "market_slug": f"p{i}", "family": "EL"}
            for i in range(50)
        ] + [
            {"uma_status": "resolved", "observation_type": "live",
             "latency_s": 3600, "fee_source": "family_lane_fallback",
             "market_slug": f"r{i}", "family": "EL"}
            for i in range(50)
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4c.2" in x.label)
        assert c.status == "FAIL"

    def test_pending_then_resolved_for_same_slug_counts_as_resolved(
        self, tmp_path: Path,
    ) -> None:
        """A market that appears in the journal as pending and later as
        resolved (same slug, multiple rows — normal live re-poll pattern)
        counts as resolved, NOT as a latency failure. Resolved precedence
        prevents §4c.2 from punishing legitimate live transitions."""
        rows = []
        for i in range(50):
            # Initial pending row
            rows.append({
                "uma_status": "pending", "observation_type": "live",
                "fee_source": "family_lane_fallback",
                "market_slug": f"m{i}", "family": "EL",
            })
            # Later resolved row for same slug
            rows.append({
                "uma_status": "resolved", "observation_type": "live",
                "latency_s": 3600, "fee_source": "family_lane_fallback",
                "market_slug": f"m{i}", "family": "EL",
            })
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4c.2" in x.label)
        # 0% failure: all 50 distinct markets are resolved
        assert c.status == "PASS"
        assert "0.0%" in c.observed

    def test_backfill_rows_do_not_inflate_denominator(
        self, tmp_path: Path,
    ) -> None:
        """Spec scope: §4c.2 is LIVE only; backfill rows (pre-observation-
        window by construction) must not contribute to fail-rate math."""
        rows = [
            # All backfill — should be invisible to §4c.2
            {"uma_status": "pending", "observation_type": "backfill",
             "fee_source": "family_lane_fallback",
             "market_slug": f"b{i}", "family": "EL"}
            for i in range(100)
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        out = evaluate_gate(data)
        c = next(x for x in out if "§4c.2" in x.label)
        # No live rows → denominator 0 → N_A (not FAIL)
        assert c.status == "N_A"

    def test_pre_window_stale_gamma_markets_excluded(
        self, tmp_path: Path,
    ) -> None:
        """Gamma sometimes keeps `closed=false` on markets whose endDate
        was months ago. Discovery picks them up; UmaAdapter classifies
        them TIMEOUT immediately. Spec §4c.2 ("endDate passed WITHIN the
        observation window") explicitly excludes these — they are
        stale-Gamma artifacts, not forward-window latency failures.

        Before this fix, the dry-run at Day 5 showed 84.5% of live markets
        as §4c.2 failures (most were pre-window timeouts). With in-window
        scoping, stale-Gamma markets do NOT trigger FALLBACK."""
        # Observation window bootstrapped at 2026-04-22T00:00:00Z = 1776816000000 ms
        window_start_ms = 1_776_816_000_000

        # 50 markets with endDate BEFORE window start — stale Gamma,
        # should be EXCLUDED from §4c.2
        pre_window_rows = [
            {
                "uma_status": "timeout", "observation_type": "live",
                "fee_source": "family_lane_fallback",
                "market_slug": f"stale{i}", "family": "EL",
                "discovered_at_ms": window_start_ms + i,
                "end_date": "2023-01-01T00:00:00Z",  # 3 years before window
            }
            for i in range(50)
        ]
        # 10 markets with endDate AFTER window start, still pending —
        # these SHOULD count toward §4c.2 denominator
        in_window_rows = [
            {
                "uma_status": "pending", "observation_type": "live",
                "fee_source": "family_lane_fallback",
                "market_slug": f"window{i}", "family": "EL",
                "discovered_at_ms": window_start_ms + 100,
                "end_date": "2026-04-25T00:00:00Z",  # within window
            }
            for i in range(10)
        ]
        # 90 markets with endDate after window start, RESOLVED
        resolved_in_window = [
            {
                "uma_status": "resolved", "observation_type": "live",
                "latency_s": 3600, "fee_source": "family_lane_fallback",
                "market_slug": f"ok{i}", "family": "EL",
                "discovered_at_ms": window_start_ms + 100,
                "end_date": "2026-04-25T00:00:00Z",
            }
            for i in range(90)
        ]
        data = _make_data(
            tmp_path, journal_rows=pre_window_rows + in_window_rows + resolved_in_window,
        )
        out = evaluate_gate(data)
        c = next(x for x in out if "§4c.2" in x.label)
        # In-window fail rate = 10 pending / 100 in-window = 10% → PASS
        assert c.status == "PASS"
        # And the diagnostic suffix notes pre-window exclusions
        assert "excluded as pre-window stale-Gamma: 50" in c.observed


# ---------------------------------------------------------------------------
# family_verdict — end-to-end
# ---------------------------------------------------------------------------

class TestFamilyVerdict:

    def test_all_pass_or_na_yields_stay_el(self) -> None:
        out = [
            CriterionResult(label=f"c{i}", threshold="x", observed="y",
                             status="PASS" if i % 2 == 0 else "N_A")
            for i in range(6)
        ]
        assert family_verdict(out) == "STAY_EL"

    def test_any_fail_yields_fallback_ne(self) -> None:
        out = [
            CriterionResult(label="c1", threshold="x", observed="y", status="PASS"),
            CriterionResult(label="c2", threshold="x", observed="y", status="FAIL"),
            CriterionResult(label="c3", threshold="x", observed="y", status="PASS"),
        ]
        assert family_verdict(out) == "FALLBACK_NE"


# ---------------------------------------------------------------------------
# render_report — format check
# ---------------------------------------------------------------------------

class TestRenderReport:

    def test_includes_required_sections(self, tmp_path: Path) -> None:
        data = _make_data(tmp_path, journal_rows=[
            {"uma_status": "resolved", "observation_type": "live",
             "latency_s": 7200, "fee_source": "family_lane_fallback",
             "family": "EL", "market_slug": "x"},
        ])
        criteria = evaluate_gate(data)
        verdict = family_verdict(criteria)
        md = render_report(data, criteria, verdict)
        # Sections
        assert "# Wave 2 Day-7 Kill-Test Report — EL" in md
        assert "## §4b / §4c criteria" in md
        assert "## Family verdict" in md
        assert "## Snapshot details" in md
        assert "## Journal diagnostics" in md
        assert "## Interpretation lock" in md
        # Verdict present
        assert f"`{verdict}`" in md

    def test_cites_interpretation_lock_explicitly(self, tmp_path: Path) -> None:
        """The Codex-approved ruling MUST appear in the report body —
        auditors should be able to trace 'why is §4b.1 live-only?' to a
        specific, permanent citation."""
        data = _make_data(tmp_path)
        criteria = evaluate_gate(data)
        md = render_report(data, criteria, family_verdict(criteria))
        assert "resolved_by_day_live" in md
        assert "written_at" in md
        assert "Codex-approved" in md


# ---------------------------------------------------------------------------
# end-to-end smoke (uses the same fixture data the rest of the suite uses)
# ---------------------------------------------------------------------------

class TestEndToEnd:

    def test_happy_path_produces_stay_el_verdict(self, tmp_path: Path) -> None:
        # Synthetic "clean EL" run: 40/day Day 6 live, 35/day Day 7 live,
        # 100 resolved rows all family=EL + fee_source=gamma
        rows = [
            {
                "uma_status": "resolved", "observation_type": "live",
                "latency_s": 3600, "fee_source": "family_lane_fallback",
                "market_slug": f"el-{i}", "family": "EL",
            }
            for i in range(100)
        ]
        data = _make_data(tmp_path, journal_rows=rows)
        criteria = evaluate_gate(data)
        verdict = family_verdict(criteria)
        assert verdict == "STAY_EL"
        # 4b.5 is N_A (operator manual); all others should be PASS
        assert all(c.status in ("PASS", "N_A") for c in criteria)

    def test_low_day7_produces_fallback(self, tmp_path: Path) -> None:
        rows = [
            {
                "uma_status": "resolved", "observation_type": "live",
                "latency_s": 3600, "fee_source": "family_lane_fallback",
                "market_slug": f"el-{i}", "family": "EL",
            }
            for i in range(100)
        ]
        data = _make_data(
            tmp_path,
            journal_rows=rows,
            status_overrides={
                "resolved_by_day_live": {
                    "2026-04-28": 40,
                    "2026-04-29": 5,  # below floor
                },
            },
        )
        criteria = evaluate_gate(data)
        assert family_verdict(criteria) == "FALLBACK_NE"
