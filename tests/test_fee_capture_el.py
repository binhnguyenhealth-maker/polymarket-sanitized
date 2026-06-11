"""Unit tests for §6d fee capture in non-crypto discovery — Tier 1 default.

Per Wave 2 spec §6d.iii and `coordination/wave2_fee_semantics_patch_spec_2026-04-22.md`:

`get_market_fee_params()` emits `fee_source` directly as its third return
value. The observation path unpacks the three-tuple instead of computing
provenance at the call site.

Three fee provenance states:

- "gamma": Gamma populated `feeRate` explicitly (including feeRate=0)
- "family_lane_fallback": Gamma omitted it, family→lane yielded a fee
- "unknown": neither yielded a value → Day-7 kill-test failure

Day-7 kill test §4b.3: ≥ 95% of resolved observations MUST have
`fee_source != "unknown"`. These tests lock the provenance logic so that
gate is meaningful.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from polybot.research.noncrypto_discovery import (
    _build_fee_raw,
    build_market_meta,
)


FIXTURES_DIR = Path(__file__).parent / "fixtures" / "gamma_responses"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text())


# ---------------------------------------------------------------------------
# _build_fee_raw — primary shape
# ---------------------------------------------------------------------------

class TestBuildFeeRaw:

    def test_gamma_fee_rate_passes_through(self) -> None:
        raw = _build_fee_raw({"feeRate": 0.04, "feeExponent": 1}, "EL")
        assert raw["feeRate"] == 0.04
        assert raw["feeExponent"] == 1
        assert raw["lane"] == "event"  # family-lane also populated

    def test_explicit_zero_fee_rate_preserved(self) -> None:
        # Geopolitics: feeRate=0 explicit must NOT be dropped
        raw = _build_fee_raw({"feeRate": 0, "feeExponent": 1}, "EL")
        assert "feeRate" in raw
        assert raw["feeRate"] == 0

    def test_gamma_omits_fee_rate_then_only_lane(self) -> None:
        raw = _build_fee_raw({}, "EL")
        assert "feeRate" not in raw  # do not fabricate a value
        assert raw["lane"] == "event"

    def test_family_el_maps_to_event_lane(self) -> None:
        assert _build_fee_raw({}, "EL")["lane"] == "event"

    def test_family_ne_maps_to_event_lane(self) -> None:
        assert _build_fee_raw({}, "NE")["lane"] == "event"

    def test_unknown_family_still_gets_event_default(self) -> None:
        # Defensive: unknown family defaults to "event" rather than None
        raw = _build_fee_raw({}, "SP")  # SP deferred; shouldn't crash
        assert raw["lane"] == "event"

    def test_fee_exponent_only_set_when_gamma_provides(self) -> None:
        raw_with = _build_fee_raw({"feeRate": 0.04, "feeExponent": 2}, "EL")
        assert raw_with["feeExponent"] == 2
        raw_without = _build_fee_raw({"feeRate": 0.04}, "EL")
        assert "feeExponent" not in raw_without


# ---------------------------------------------------------------------------
# build_market_meta — end-to-end fee capture (the integration point)
# ---------------------------------------------------------------------------

class TestBuildMarketMetaFeeCapture:
    """T-G series from `wave2_fee_semantics_patch_spec_2026-04-22.md` §5.4."""

    def test_G_01_gamma_populated_preserves_gamma_values(self) -> None:
        """T-G-01: Standard event with explicit non-zero feeRate preserved."""
        gm = {
            "slug": "test", "question": "q?", "endDate": "2026-06-30T12:00:00Z",
            "feeRate": 0.03, "feeExponent": 1,
        }
        meta = build_market_meta(gm, "EL", discovered_at_ms=1000)
        assert meta.fee_rate == 0.03
        assert meta.fee_exponent == 1
        assert meta.fee_source == "gamma"
        assert meta.gamma_fee_rate == 0.03
        assert meta.gamma_fee_exponent == 1

    def test_G_02_critical_gamma_explicit_zero_preserved_end_to_end(self) -> None:
        """T-G-02: The WAVE 2 CRITICAL case. Geopolitics `feeRate=0` from
        Gamma must NOT be clobbered to 0.04 by the lane fallback. After the
        patch, the meta row has fee_rate=0.0 (explicit preserved), not 0.04
        (lane fallback). fee_source='gamma' and fee_rate==0.0 must both hold
        together — the bug fix ensures they stop decoupling."""
        gm = {
            "slug": "geo-test", "question": "q?",
            "endDate": "2026-06-30T12:00:00Z",
            "feeRate": 0, "feeExponent": 1,
        }
        meta = build_market_meta(gm, "EL", discovered_at_ms=1000)
        assert meta.fee_rate == 0.0
        assert meta.fee_exponent == 1
        assert meta.fee_source == "gamma"
        assert meta.gamma_fee_rate == 0.0

    def test_G_02b_critical_zero_from_fixture_file(self) -> None:
        """T-G-02b: Same invariant, exercised against the actual committed
        fixture `el_market_explicit_zero_fee.json` (Day-1 captured)."""
        gm = _load_fixture("el_market_explicit_zero_fee")
        meta = build_market_meta(gm, "EL", discovered_at_ms=1000)
        assert meta.fee_rate == 0.0
        assert meta.fee_exponent == 1
        assert meta.fee_source == "gamma"

    def test_G_03_gamma_absent_falls_back_to_event_lane(self) -> None:
        """T-G-03: Gamma omits feeRate → EL family→lane maps to event →
        EVENT_FEE_RATE (0.04) via fee_source='family_lane_fallback'."""
        gm = {
            "slug": "test", "question": "q?",
            "endDate": "2026-06-30T12:00:00Z",
        }
        meta = build_market_meta(gm, "EL", discovered_at_ms=1000)
        assert meta.fee_source == "family_lane_fallback"
        assert meta.fee_rate == pytest.approx(0.04, abs=1e-9)
        assert meta.fee_exponent == 1
        assert meta.gamma_fee_rate is None
        assert meta.gamma_fee_exponent is None

    def test_G_04_ne_family_also_falls_back_to_event_lane(self) -> None:
        """T-G-04: NE family shares the event lane mapping per §6d.i. If
        Wave 2 fallback activates NE primary, fee capture must still work."""
        gm = {
            "slug": "ne-test", "question": "q?",
            "endDate": "2026-06-30T12:00:00Z",
        }
        meta = build_market_meta(gm, "NE", discovered_at_ms=1000)
        assert meta.fee_source == "family_lane_fallback"
        assert meta.fee_rate == pytest.approx(0.04, abs=1e-9)
        assert meta.fee_exponent == 1

    def test_G_05_zero_fee_fixture_never_surfaces_as_unknown(self) -> None:
        """T-G-05: Regression lock. The explicit-zero fixture MUST NEVER
        come out as fee_source='unknown' (which would mean the observation
        pipeline lost Gamma's explicit signal and the Day-7 kill test
        would fail on this market). Guards against regressions in
        `_build_fee_raw` or the helper patch."""
        gm = _load_fixture("el_market_explicit_zero_fee")
        meta = build_market_meta(gm, "EL", discovered_at_ms=1000)
        assert meta.fee_source != "unknown"
        assert meta.fee_source == "gamma"


# ---------------------------------------------------------------------------
# Regression: Day-7 gate §4b.3 — ≥ 95% captured (no "unknown")
# ---------------------------------------------------------------------------

class TestKillTestRegression:

    def test_typical_el_market_never_produces_unknown(self) -> None:
        # Representative EL market shapes from Day-1 verification.
        for shape in [
            {"slug": "a", "question": "", "endDate": "2026-06-30Z"},
            {"slug": "b", "question": "", "endDate": "2026-06-30Z", "feeRate": 0.04},
            {"slug": "c", "question": "", "endDate": "2026-06-30Z", "feeRate": 0.03},
        ]:
            meta = build_market_meta(shape, "EL", discovered_at_ms=1000)
            assert meta.fee_source in ("gamma", "family_lane_fallback")
            # Kill-test requires non-null fee_rate; family_lane_fallback yields 0.04
            if meta.fee_source == "family_lane_fallback":
                assert meta.fee_rate > 0.0
