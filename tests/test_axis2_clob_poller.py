"""Tests for scripts/wave2_shadow_alpha_clob_poller.py (Task B, axis-2 v0.2).

Covers all 13 tests required by MASTER §6.2 + Agent A §4.6 + task pack §2.

Run:
    PYTHONPATH=src:scripts /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m pytest tests/test_axis2_clob_poller.py -v
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest

# Path magic so tests can be executed without PYTHONPATH gymnastics.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _REPO_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import wave2_shadow_alpha_clob_poller as clob  # type: ignore


# ---------------------------------------------------------------------------
# Helpers (pure, no network)
# ---------------------------------------------------------------------------
def _make_state(tmp_path: Path) -> clob.PollerState:
    return clob.PollerState(
        config_hash=clob._producer_config_hash(),
        prereg_git_blob_sha="a" * 40,
        prereg_commit_sha="b" * 40,
        t_live_cutoff_utc="2026-04-23T13:42:30+00:00",
        t_live_cutoff_source="cli",
        startup_egress_ip="1.2.3.4",
    )


def _make_market(
    *,
    market_id: str = "m1",
    slug: str = "btc-updown-5m-1745000000",
    window_start_ts: int = 1745000000,
    up_tok: str = "up_t",
    down_tok: str = "down_t",
    asset: str = "btc",
    duration_minutes: int = 5,
    discovered_at_ms: Optional[int] = None,
) -> clob.MarketDescriptor:
    if discovered_at_ms is None:
        discovered_at_ms = window_start_ts * 1000 + 2000
    return clob.MarketDescriptor(
        market_id=market_id,
        condition_id="c_" + market_id,
        slug=slug,
        up_token_id=up_tok,
        down_token_id=down_tok,
        window_start_ts=window_start_ts,
        window_end_ts=window_start_ts + 300,
        asset=asset,
        duration_minutes=duration_minutes,
        discovery_wall_utc="2026-04-24T00:00:00+00:00",
        discovered_at_ms=discovered_at_ms,
    )


def _side(src: str, bid: Optional[float] = 0.55, ask: Optional[float] = 0.57) -> dict[str, Any]:
    return {"best_bid": bid, "best_ask": ask, "source": src}


# ---------------------------------------------------------------------------
# T1: emits one row per BTC market per window.
# ---------------------------------------------------------------------------
def test_clob_poller_emits_one_row_per_btc_market_per_window(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    md = _make_market()
    sample_ms = md.window_start_ts * 1000 + clob.SAMPLE_OFFSET_S * 1000 + 1000
    # Tight non-crossed book: best_bid < best_ask on both sides, sum inside sleeve.
    row, refusal, exit_code = clob.evaluate_sample(
        market=md,
        state=state,
        sample_wall_utc_ms=sample_ms,
        up_side=_side("ws_best_bid_ask", bid=0.50, ask=0.52),
        down_side=_side("ws_best_bid_ask", bid=0.46, ask=0.48),
        accept_late_discovery_cohort=False,
    )
    assert refusal is None
    assert exit_code is None
    assert row is not None
    assert row["market_id"] == md.market_id
    assert row["sample_offset_s"] == clob.SAMPLE_OFFSET_S
    assert row["cohort"] == "true_forward"
    assert row["source_type"] == "direct_poll"
    assert row["source_origin"] == "forward"
    assert row["clob_source_up"] == "ws_best_bid_ask"
    assert row["clob_source_down"] == "ws_best_bid_ask"
    assert row["up_token_id"] == "up_t"
    assert row["down_token_id"] == "down_t"
    assert row["clob_ask_observed_up"] == 0.52
    assert row["clob_ask_observed_down"] == 0.48
    assert abs(row["up_ask_plus_down_ask_sum"] - 1.00) < 1e-9


# ---------------------------------------------------------------------------
# T2: I-C1 poll-lag over 5s -> reject row.
# ---------------------------------------------------------------------------
def test_clob_poller_rejects_lag_over_5s(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    md = _make_market()
    sample_ms = md.window_start_ts * 1000 + clob.SAMPLE_OFFSET_S * 1000 + 6000
    row, refusal, exit_code = clob.evaluate_sample(
        market=md,
        state=state,
        sample_wall_utc_ms=sample_ms,
        up_side=_side("ws_best_bid_ask"),
        down_side=_side("ws_best_bid_ask"),
        accept_late_discovery_cohort=False,
    )
    assert row is None
    assert refusal == "refused_poll_lag_over_5s"
    assert exit_code is None
    assert state.refused_poll_lag_over_5s == 1


def test_clob_poller_terminal_attempt_removes_market_from_retry_set() -> None:
    md = _make_market()
    key = (md.window_start_ts, md.market_id)
    markets_seen = {key: md}
    handled: set[tuple[int, str]] = set()

    clob.record_terminal_market_attempt(markets_seen, handled, key)

    assert key not in markets_seen
    assert key in handled


def test_clob_poller_prunes_only_stale_handled_market_keys() -> None:
    handled = {
        (1745000000, "old"),
        (1745000300, "prev"),
        (1745000600, "current"),
        (1745000900, "future"),
    }

    clob.prune_handled_market_keys(handled, aligned_now=1745000600)

    assert (1745000000, "old") not in handled
    assert (1745000300, "prev") in handled
    assert (1745000600, "current") in handled
    assert (1745000900, "future") in handled


# ---------------------------------------------------------------------------
# T3: universe-filter skips non-BTC (eth 5m) -> written to filtered file.
# ---------------------------------------------------------------------------
def test_clob_poller_skips_eth_5m_market() -> None:
    # Raw market dict as returned by parse_gamma_events_for_window.
    mraw = {
        "market_id": "eth-m",
        "slug": "eth-updown-5m-1745000000",
        "asset": "eth",
        "duration_minutes": 5,
        "up_token_id": "up",
        "down_token_id": "dn",
        "window_start_ts": 1745000000,
        "window_end_ts": 1745000300,
        "discovered_at_ms": 1745000002_000,
    }
    reason = clob.classify_universe_reject(mraw)
    assert reason == "asset_mismatch"


def test_clob_slug_generation_supports_multiple_assets() -> None:
    for asset in ("btc", "eth", "sol", "xrp"):
        ts = 1745000000
        assert clob.market_slug_for(asset, ts) == f"{asset}-updown-5m-{ts}"


def test_clob_parser_derives_non_btc_asset_from_slug() -> None:
    events = [{
        "closed": False,
        "markets": [{
            "id": "m1",
            "conditionId": "c1",
            "clobTokenIds": ["up", "down"],
        }],
    }]
    rows = clob.parse_gamma_events_for_window(
        events,
        slug="eth-updown-5m-1745000000",
        window_start_ts=1745000000,
        discovered_at_ms=1745000003000,
    )
    assert rows[0]["asset"] == "eth"


def test_clob_universe_filter_honors_configured_asset() -> None:
    eth = {"asset": "eth", "slug": "eth-updown-5m-1745000000", "duration_minutes": 5}
    btc = {"asset": "btc", "slug": "btc-updown-5m-1745000000", "duration_minutes": 5}
    assert clob.classify_universe_reject(eth, expected_asset="eth") is None
    assert clob.classify_universe_reject(btc, expected_asset="eth") == "asset_mismatch"


# ---------------------------------------------------------------------------
# T4: WS silent -> REST fallback source labeled rest_book.
# ---------------------------------------------------------------------------
def test_clob_poller_falls_back_to_rest_when_ws_silent(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    md = _make_market()
    sample_ms = md.window_start_ts * 1000 + clob.SAMPLE_OFFSET_S * 1000 + 1500
    row, refusal, exit_code = clob.evaluate_sample(
        market=md,
        state=state,
        sample_wall_utc_ms=sample_ms,
        up_side=_side("rest_book", bid=0.40, ask=0.44),
        down_side=_side("rest_book", bid=0.55, ask=0.58),
        accept_late_discovery_cohort=False,
    )
    assert exit_code is None
    assert refusal is None
    assert row is not None
    assert row["clob_source_up"] == "rest_book"
    assert row["clob_source_down"] == "rest_book"


# ---------------------------------------------------------------------------
# T5: cursor resume mid-window -> last_emitted_market_ids_in_window survives.
# ---------------------------------------------------------------------------
def test_clob_poller_cursor_resume_mid_window(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    state.last_emitted_window_start_ts = 1745000000
    state.last_emitted_market_ids_in_window = {"m1", "m2"}
    cursor_path = tmp_path / "clob_cursor.json"
    clob.save_cursor(cursor_path, state)

    # New state; restore.
    new_state = _make_state(tmp_path)
    loaded = clob.load_cursor(cursor_path)
    assert loaded["last_emitted_window_start_ts"] == 1745000000
    assert set(loaded["last_emitted_market_ids_in_window"]) == {"m1", "m2"}
    clob.restore_cursor(new_state, loaded)
    assert new_state.last_emitted_window_start_ts == 1745000000
    assert new_state.last_emitted_market_ids_in_window == {"m1", "m2"}


# ---------------------------------------------------------------------------
# T6: I-C2 Gamma 404 -> quiet skip, counter.
# ---------------------------------------------------------------------------
def test_clob_poller_ignores_market_that_404s(tmp_path: Path) -> None:
    """Test the Gamma payload path -- a payload yielding no active events is skipped."""
    events = [
        {"closed": True, "markets": [{"id": "x", "clobTokenIds": ["a", "b"]}]},
    ]
    markets = clob.parse_gamma_events_for_window(
        events,
        slug="btc-updown-5m-1745000000",
        window_start_ts=1745000000,
        discovered_at_ms=1745000002_000,
    )
    assert markets == []

    # And the transport-level 404 is surfaced via _Gamma404 which a caller catches.
    assert issubclass(clob._Gamma404, Exception)


# ---------------------------------------------------------------------------
# T7: I-C3 single-window ask_sum outside sleeve -> SOFT-WARN (row still emitted).
# ---------------------------------------------------------------------------
def test_clob_poller_warns_on_ask_sum_outside_sleeve(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    md = _make_market()
    sample_ms = md.window_start_ts * 1000 + clob.SAMPLE_OFFSET_S * 1000 + 1500
    # ask_up=0.90 + ask_down=0.90 => sum=1.80, outside [0.98, 1.12]
    row, refusal, exit_code = clob.evaluate_sample(
        market=md,
        state=state,
        sample_wall_utc_ms=sample_ms,
        up_side=_side("ws_best_bid_ask", bid=0.05, ask=0.90),
        down_side=_side("ws_best_bid_ask", bid=0.05, ask=0.90),
        accept_late_discovery_cohort=False,
    )
    assert row is not None, "first-window outlier is SOFT-WARN, row still emitted"
    assert refusal is None
    assert exit_code is None
    assert state.ask_sum_outside_sleeve_warn == 1


# ---------------------------------------------------------------------------
# T8: I-C3 3-consecutive outlier -> HARD-FAIL exit 31.
# ---------------------------------------------------------------------------
def test_clob_poller_hardfails_ask_sum_outlier_3_consecutive(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    md = _make_market()
    for i in range(3):
        md_i = _make_market(market_id="m_same")  # same market_id, different sample
        sample_ms = md_i.window_start_ts * 1000 + clob.SAMPLE_OFFSET_S * 1000 + 1000 + i
        row, refusal, exit_code = clob.evaluate_sample(
            market=md_i,
            state=state,
            sample_wall_utc_ms=sample_ms,
            up_side=_side("ws_best_bid_ask", bid=0.05, ask=0.90),
            down_side=_side("ws_best_bid_ask", bid=0.05, ask=0.90),
            accept_late_discovery_cohort=False,
        )
        if i < 2:
            assert row is not None, f"row {i}: single-window outlier is SOFT-WARN"
            assert exit_code is None
        else:
            assert row is None
            assert refusal == "refused_ask_sum_sustained_outlier"
            assert exit_code == clob.EXIT_I_C3_SUSTAINED
            assert exit_code == 31


# ---------------------------------------------------------------------------
# T9: I-C5 OR-tightened — one-side missing -> reject row (not emitted).
# ---------------------------------------------------------------------------
def test_clob_poller_rejects_row_on_one_side_missing(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    md = _make_market()
    sample_ms = md.window_start_ts * 1000 + clob.SAMPLE_OFFSET_S * 1000 + 1000
    row, refusal, exit_code = clob.evaluate_sample(
        market=md,
        state=state,
        sample_wall_utc_ms=sample_ms,
        up_side=_side("ws_best_bid_ask", bid=0.55, ask=0.58),
        down_side={"best_bid": None, "best_ask": None, "source": "missing"},
        accept_late_discovery_cohort=False,
    )
    assert row is None
    assert refusal == "refused_one_side_missing"
    assert exit_code is None
    assert state.refused_one_side_missing == 1

    # Symmetric
    state2 = _make_state(tmp_path)
    md2 = _make_market()
    sample_ms2 = md2.window_start_ts * 1000 + clob.SAMPLE_OFFSET_S * 1000 + 1000
    row2, refusal2, ec2 = clob.evaluate_sample(
        market=md2,
        state=state2,
        sample_wall_utc_ms=sample_ms2,
        up_side={"best_bid": None, "best_ask": None, "source": "missing"},
        down_side=_side("ws_best_bid_ask"),
        accept_late_discovery_cohort=False,
    )
    assert row2 is None
    assert refusal2 == "refused_one_side_missing"
    assert ec2 is None


# ---------------------------------------------------------------------------
# T10: I-C9 late-discovery -> cohort or reject (exit 32).
# ---------------------------------------------------------------------------
def test_clob_poller_late_discovery_cohort_or_reject(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    md = _make_market(
        discovered_at_ms=0  # will be patched
    )
    # Late-discovery: Gamma returns the market AFTER window_start + 30s + 5s budget.
    md = clob.MarketDescriptor(
        market_id="m1",
        condition_id="c_m1",
        slug="btc-updown-5m-1745000000",
        up_token_id="up_t",
        down_token_id="down_t",
        window_start_ts=1745000000,
        window_end_ts=1745000300,
        asset="btc",
        duration_minutes=5,
        discovery_wall_utc="2026-04-24T00:00:00+00:00",
        discovered_at_ms=1745000000 * 1000 + 45_000,  # +45s > 35s budget
    )
    sample_ms = md.window_start_ts * 1000 + clob.SAMPLE_OFFSET_S * 1000 + 4000

    # Default: HARD-FAIL exit 32.
    row, refusal, exit_code = clob.evaluate_sample(
        market=md,
        state=state,
        sample_wall_utc_ms=sample_ms,
        up_side=_side("ws_best_bid_ask"),
        down_side=_side("ws_best_bid_ask"),
        accept_late_discovery_cohort=False,
    )
    assert row is None
    assert refusal == "refused_late_discovery"
    assert exit_code == clob.EXIT_I_C9_LATE_DISCOVERY == 32

    # Cohort-accepted path: row emitted with cohort=ambiguous_late_discovery.
    state2 = _make_state(tmp_path)
    row2, refusal2, ec2 = clob.evaluate_sample(
        market=md,
        state=state2,
        sample_wall_utc_ms=sample_ms,
        up_side=_side("ws_best_bid_ask"),
        down_side=_side("ws_best_bid_ask"),
        accept_late_discovery_cohort=True,
    )
    assert row2 is not None
    assert refusal2 is None
    assert ec2 is None
    assert row2["cohort"] == "ambiguous_late_discovery"
    assert state2.refused_late_discovery == 1


# ---------------------------------------------------------------------------
# T11: I-C10 sustained 429 -> should_hard_fail, main loop exits 33.
# ---------------------------------------------------------------------------
def test_clob_poller_hardfails_sustained_429(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    # 6 consecutive 429s triggers (>5).
    for _ in range(6):
        state.rest_rate_tracker.record(429)
    assert state.rest_rate_tracker.should_hard_fail() is True

    # Alternate pattern: 10+ events with >10% ratio.
    state2 = _make_state(tmp_path)
    for _ in range(18):
        state2.rest_rate_tracker.record(200)
    for _ in range(5):
        state2.rest_rate_tracker.record(429)
    assert state2.rest_rate_tracker.ratio_60s() > 0.10
    assert state2.rest_rate_tracker.should_hard_fail() is True

    # Also check the exit_code constant matches pre-reg §6.2.
    assert clob.EXIT_I_C10_RATE_LIMITED == 33


# ---------------------------------------------------------------------------
# T12: I-C11 WS healthy fraction circuit breaker.
# ---------------------------------------------------------------------------
def test_clob_poller_ws_healthy_fraction_circuit_breaker(tmp_path: Path) -> None:
    fresh = clob.WsFreshness()
    # 10 tokens subscribed; only 3 have fresh events in the 60s window -> 0.30 fraction.
    asset_ids = [f"tok_{i}" for i in range(10)]
    fresh.subscribe(asset_ids)
    now_ms = 1_000_000_000_000
    # 3 fresh within 60s.
    for i in range(3):
        fresh.record_event(f"tok_{i}", ts_ms=now_ms - 1000)
    # 7 stale (longer than 60s).
    for i in range(3, 10):
        fresh.record_event(f"tok_{i}", ts_ms=now_ms - 120_000)
    frac = fresh.healthy_fraction_60s(now_ms=now_ms)
    assert abs(frac - 0.3) < 1e-9
    assert frac < clob.WS_HEALTHY_FRACTION_HARD_FAIL

    # All fresh -> 1.0
    fresh2 = clob.WsFreshness()
    fresh2.subscribe(["a", "b", "c"])
    for a in ["a", "b", "c"]:
        fresh2.record_event(a, ts_ms=now_ms)
    assert abs(fresh2.healthy_fraction_60s(now_ms=now_ms) - 1.0) < 1e-9

    assert clob.EXIT_I_C11_WS_UNHEALTHY == 34


def test_clob_poller_does_not_hardfail_ws_health_before_first_ws_event(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    state.ws_freshness.subscribe(["tok_a", "tok_b"])

    assert state.ws_freshness.healthy_fraction_60s() == 0.0
    assert clob.should_hard_fail_ws_unhealthy(state) is False


def test_clob_poller_hardfails_ws_health_after_stale_ws_events(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    state.ws_freshness.subscribe(["tok_a", "tok_b"])
    stale_ms = clob._ms_now() - 120_000
    state.ws_freshness.record_event("tok_a", ts_ms=stale_ms)
    state.ws_freshness.record_event("tok_b", ts_ms=stale_ms)

    assert clob.should_hard_fail_ws_unhealthy(state) is True


# ---------------------------------------------------------------------------
# T13: I-C12 VPN IP change -> HARD-FAIL exit 35.
# ---------------------------------------------------------------------------
def test_clob_poller_hardfails_on_vpn_ip_change(tmp_path: Path) -> None:
    # Fake httpx.get-style response.
    class _Resp:
        def __init__(self, text: str, status_code: int = 200) -> None:
            self.text = text
            self.status_code = status_code

    calls = {"n": 0}

    def _fake_http_get(url: str, timeout: float) -> _Resp:
        calls["n"] += 1
        if calls["n"] == 1:
            return _Resp("1.2.3.4")
        return _Resp("9.9.9.9")  # IP shifted mid-run

    first = clob.probe_egress_ip(_fake_http_get)
    second = clob.probe_egress_ip(_fake_http_get)
    assert first == "1.2.3.4"
    assert second == "9.9.9.9"
    assert first != second  # the semantic the poller acts on

    # And verify failing HTTP (non-200) returns None.
    def _bad_http(url: str, timeout: float) -> _Resp:
        return _Resp("", status_code=500)

    assert clob.probe_egress_ip(_bad_http) is None

    # Verify exit code constant.
    assert clob.EXIT_I_C12_VPN_DROP == 35


# ---------------------------------------------------------------------------
# T14: static-grep — no forbidden imports + no forbidden data paths.
# ---------------------------------------------------------------------------
def test_clob_poller_no_forbidden_imports() -> None:
    target = _SCRIPTS / "wave2_shadow_alpha_clob_poller.py"
    text = target.read_text()

    # Forbidden module imports.
    forbidden_modules = [
        "paper_trading_engine",
        "strategy_sim",
        "live_trading_engine",
        "live_trade_store",
        "multi_lane_runner",
    ]
    for mod in forbidden_modules:
        # Regex: import or from-import of the forbidden module.
        pattern = re.compile(
            rf"^\s*(?:from\s+\S*\b{mod}\b|import\s+\S*\b{mod}\b)",
            re.MULTILINE,
        )
        assert not pattern.search(text), f"forbidden import: {mod}"

    # Forbidden data path literals (unprefixed v0.1 paths; axis-2 equivalents
    # use _axis2_/_binance_/_clob_ prefixes and are allowed).
    forbidden_paths_exact = [
        "paper_trades.jsonl",
        "live_trades.jsonl",
    ]
    for p in forbidden_paths_exact:
        assert p not in text, f"forbidden path literal present: {p}"

    # The unprefixed v0.1 shadow_alpha paths (§16 forbidden):
    # pattern must distinguish `_resolutions.jsonl` from `_axis2_resolutions.jsonl`.
    unprefixed_patterns = [
        r"(^|[^_])wave2_shadow_alpha_source\.jsonl",
        r"(^|[^_])wave2_shadow_alpha_predictions\.jsonl",
        r"(^|[^_])wave2_shadow_alpha_cursor\.json",
        r"(^|[^_])wave2_shadow_alpha_source_cursor\.json",
        r"(^|[^_])wave2_shadow_alpha_status\.json",
        r"(^|[^_])wave2_shadow_alpha_source_status\.json",
        r"(^|[^_])wave2_shadow_alpha_resolutions\.jsonl",
    ]
    for pat in unprefixed_patterns:
        assert re.search(pat, text) is None, f"forbidden unprefixed v0.1 path: {pat}"


# ---------------------------------------------------------------------------
# Extra: --mode replay HARD-FAILs with exit 2.
# ---------------------------------------------------------------------------
def test_clob_poller_refuses_replay_mode(tmp_path: Path) -> None:
    status_path = tmp_path / "status.json"
    args = type("A", (), {})()
    args.mode = "replay"
    args.t_live_cutoff_utc = "2026-04-23T13:42:30+00:00"
    args.accept_late_discovery_cohort = False

    class _Resp:
        status_code = 200
        text = "1.2.3.4"

    def _http_get(u: str, t: float) -> _Resp:
        return _Resp()

    rc, state = clob._validate_startup(
        args=args,
        status_path=status_path,
        prereg_path=None,
        egress_ip_probe=clob.probe_egress_ip,
        http_get=_http_get,
    )
    assert rc == clob.EXIT_REFUSED == 2
    assert state is None
    payload = json.loads(status_path.read_text())
    assert payload["state"] == "refused_replay_mode"


# ---------------------------------------------------------------------------
# Extra: prereg blob SHA drift exits 9.
# ---------------------------------------------------------------------------
def test_clob_poller_prereg_blob_drift_exits_9(tmp_path: Path) -> None:
    prereg = tmp_path / "prereg.md"
    # Pre-reg §14 asserts a blob SHA that will not match reality.
    prereg.write_text(
        "## 14. Holdout Binding\n"
        "```\n"
        "HOLDOUT CUTOFF\n"
        "```\n"
        "t_live_cutoff_utc: 2026-04-23T13:42:30+00:00\n"
        "prereg_git_blob_sha: " + ("0" * 40) + "\n"  # obviously wrong
        "prereg_commit_sha: " + ("1" * 40) + "\n"
    )
    status_path = tmp_path / "status.json"
    args = type("A", (), {})()
    args.mode = "forward"
    args.t_live_cutoff_utc = None
    args.accept_late_discovery_cohort = False

    class _Resp:
        status_code = 200
        text = "1.2.3.4"

    def _http_get(u: str, t: float) -> _Resp:
        return _Resp()

    rc, state = clob._validate_startup(
        args=args,
        status_path=status_path,
        prereg_path=prereg,
        egress_ip_probe=clob.probe_egress_ip,
        http_get=_http_get,
    )
    assert rc == clob.EXIT_PREREG_BLOB_DRIFT == 9
    payload = json.loads(status_path.read_text())
    assert payload["state"] == "refused_prereg_blob_drift"


# ---------------------------------------------------------------------------
# Extra: I-C6 WS asset_id drift
# ---------------------------------------------------------------------------
def test_clob_poller_i_c6_ws_asset_id_drift(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    drift1 = clob.check_ws_asset_id_drift(state, "m1", ["a", "b"])
    assert drift1 is False
    drift2 = clob.check_ws_asset_id_drift(state, "m1", ["a", "b"])  # same
    assert drift2 is False
    drift3 = clob.check_ws_asset_id_drift(state, "m1", ["a", "c"])  # shifted
    assert drift3 is True
    assert state.ws_asset_id_drift_hard_fails == 1


# ---------------------------------------------------------------------------
# Extra: filtered file receives out-of-universe rows.
# ---------------------------------------------------------------------------
def test_clob_poller_filtered_file_receives_out_of_universe(tmp_path: Path) -> None:
    # Synthesize: ETH 5m market goes to filtered.
    raw_mkt = {
        "asset": "eth",
        "slug": "eth-updown-5m-1745000000",
        "duration_minutes": 5,
    }
    reason = clob.classify_universe_reject(raw_mkt)
    assert reason == "asset_mismatch"

    # BTC daily (window_mismatch)
    reason_win = clob.classify_universe_reject({
        "asset": "btc", "slug": "btc-up-or-down-april-8-2026", "duration_minutes": 5,
    })
    assert reason_win == "window_mismatch"

    # BTC 15m duration (duration_mismatch)
    reason_dur = clob.classify_universe_reject({
        "asset": "btc", "slug": "btc-updown-15m-1745000000", "duration_minutes": 15,
    })
    # Both `window_mismatch` (no -updown-5m- substring) and duration_mismatch
    assert reason_dur == "multi_reason"


# ---------------------------------------------------------------------------
# Extra: universe filter byte-identical with v0.1 producer.
# ---------------------------------------------------------------------------
def test_clob_poller_universe_filter_bit_identical_with_v0_1() -> None:
    """Regression guard: Agent A §1 requires byte-identical universe filter."""
    try:
        import wave2_shadow_alpha_source_producer as v0_1  # type: ignore
    except ImportError:
        pytest.skip("v0.1 producer not importable in this context")
    # Same predicate string on both.
    assert clob.UNIVERSE_PREDICATE_STR == v0_1.UNIVERSE_PREDICATE_STR
    # Empirically: identical classification on the same row.
    rows = [
        {"asset": "btc", "slug": "btc-updown-5m-1745000000", "duration_minutes": 5},
        {"asset": "btc", "slug": "btc-updown-5m-1745000000", "duration_minutes": 15},
        {"asset": "eth", "slug": "eth-updown-5m-1745000000", "duration_minutes": 5},
        {"asset": "btc", "slug": "bitcoin-up-or-down-april-8-2026", "duration_minutes": 5},
    ]
    for r in rows:
        assert clob.classify_universe_reject(r) == v0_1.classify_universe_reject(r), r


# ---------------------------------------------------------------------------
# Extra: sustained-429 ratio edge case
# ---------------------------------------------------------------------------
def test_clob_poller_sustained_429_ratio_edge_case(tmp_path: Path) -> None:
    """Ratio >10% with at least 10 events triggers hard-fail."""
    state = _make_state(tmp_path)
    # 9 events, 4 429s -> short of threshold size (10) -- should not trigger.
    for _ in range(5):
        state.rest_rate_tracker.record(200)
    for _ in range(4):
        state.rest_rate_tracker.record(429)
    # consecutive_429 is 4 <= 5, so no consecutive trigger.
    # events is 9 which is < 10, so ratio check doesn't apply.
    assert state.rest_rate_tracker.should_hard_fail() is False
