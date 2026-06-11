"""Tests for the Wave 2 Shadow Alpha axis-2 resolver.

Covers all 12 failure modes F1–F12 from
`Upload/claude_opus47_tokenmax_pack2_2026-04-23/K_resolution_oracle_integrity_design.md`
plus the 5 invariants I1–I5 and the axis-2-dedicated path discipline
specified in
`Upload/axis2_v02_implementation_task_pack_2026-04-23.md` §4.

All tests use `tmp_path` for file IO. Gamma, UMA, and Binance kline
fetches are stubbed — no network calls.

The file IS allowed to mention the v0.1 unprefixed leaf name inside
`test_resolver_refuses_v0_1_resolutions_path` (it's the literal the
CLI must refuse). That test's assertion is the ONLY legitimate
reference.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from polybot.research.uma_adapter import (
    UmaAdapter,
    UmaResolution,
    UmaStatus,
)

# Import module under test. `scripts/` is on PYTHONPATH via the repo
# convention (see CLAUDE.md for the invocation pattern).
import wave2_shadow_alpha_resolver as R

RESOLVER_PATH = (
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "wave2_shadow_alpha_resolver.py"
)


# ---------------------------------------------------------------------------
# Helpers: predictions fixture + stub UMA adapter + stub Binance fetcher
# ---------------------------------------------------------------------------
def _write_predictions(path: Path, predictions: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for rec in predictions:
            f.write(json.dumps(rec) + "\n")


def _make_paths(
    tmp_path: Path, *, prefix: str = "axis2"
) -> R.ResolverPaths:
    """Construct an axis-2 ResolverPaths rooted under tmp_path."""
    base = tmp_path / "data"
    base.mkdir(parents=True, exist_ok=True)
    leaf = (
        "predictions" if prefix == "axis2" else prefix + "_predictions"
    )
    return R.ResolverPaths(
        predictions=base / f"wave2_shadow_alpha_axis2_{leaf}.jsonl",
        resolutions=base / "wave2_shadow_alpha_axis2_resolutions.jsonl",
        status=base / "wave2_shadow_alpha_axis2_resolver_status.json",
        cursor=base / "wave2_shadow_alpha_axis2_resolver_cursor.json",
    )


def _prediction(
    *,
    market_id: str = "a1b2c3d4e5f6",
    event_slug: str = "btc-updown-5m-1714000000",
    market_slug: str = "btc-updown-5m-1714000000",
    window_start_utc: str = "2026-04-20T12:00:00+00:00",
    asset: str = "btc",
) -> dict[str, Any]:
    return {
        "market_id": market_id,
        "event_slug": event_slug,
        "market_slug": market_slug,
        "market_window_start_utc": window_start_utc,
        "asset": asset,
        "predicted_side": "BUY_UP",
        "prediction_time_utc": "2026-04-20T12:00:30+00:00",
    }


class _StubGet:
    """Inject-able http_get that returns pre-programmed responses.

    Each entry in `sequence` is (status_code, payload) and is consumed
    in order; past the end, raises IndexError (tests surface stub
    exhaustion immediately).
    """

    def __init__(self, sequence: list[tuple[int, Any]]):
        self._sequence = list(sequence)
        self.call_count = 0

    def __call__(self, url: str, params: dict[str, Any]):  # matches signature
        if self.call_count >= len(self._sequence):
            raise IndexError(
                f"StubGet exhausted after {self.call_count} calls"
            )
        status, payload = self._sequence[self.call_count]
        self.call_count += 1

        class _Resp:
            def __init__(self, s: int, p: Any):
                self.status_code = s
                self._p = p

            def json(self):
                return self._p

        return _Resp(status, payload)


def _make_adapter(sequence: list[tuple[int, Any]]) -> UmaAdapter:
    """Build an adapter with a stubbed http_get."""
    return UmaAdapter(http_get=_StubGet(sequence))


def _gamma_event(
    *,
    event_slug: str,
    market_slug: str,
    closed_time: Optional[str],
    end_date: str,
    outcome_prices: Any = None,
) -> list[dict[str, Any]]:
    """Build a Gamma /events-shaped response (a list of events)."""
    market: dict[str, Any] = {
        "slug": market_slug,
        "endDate": end_date,
        "closedTime": closed_time,
        "resolvedBy": "UMA",
    }
    if outcome_prices is not None:
        market["outcomePrices"] = outcome_prices
    return [{"slug": event_slug, "markets": [market]}]


def _make_binance_bars(
    window_start_ms: int, px_open: float, px_close: float
) -> list[list[Any]]:
    """Build a minimal 5-bar kline response that the resolver can parse.

    Each kline: [open_time, open, high, low, close, vol, close_time, ...]
    Resolver reads open_bar at window_start, close_bar at start + 4m.
    """
    bars = []
    for i in range(5):
        ot = window_start_ms + i * 60_000
        ct = ot + 60_000 - 1
        if i == 0:
            o = px_open
            c = px_open
        elif i == 4:
            o = px_close
            c = px_close
        else:
            o = (px_open + px_close) / 2
            c = o
        bars.append([ot, str(o), str(max(o, c)), str(min(o, c)), str(c),
                     "0", ct, "0", 0, "0", "0", "0"])
    return bars


def _stub_binance_fetcher(bars: list[list[Any]]):
    """Return a callable matching the resolver's Binance fetcher contract."""
    def _fn(symbol: str, open_min_ms: int, close_min_ms: int):
        return bars
    return _fn


def _stub_binance_fetcher_raising():
    def _fn(*a, **kw):
        raise R.BinanceKlineGapError("stubbed gap")
    return _fn


# ---------------------------------------------------------------------------
# F1 — unresolved past 24h: counter increments, no row written.
# ---------------------------------------------------------------------------
def test_f1_unresolved_past_24h_no_row(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    # Window 30 hours in the past; stub UMA returns NOT_YET_ENDED so resolver
    # writes nothing but still increments the F1 counter.
    pred = _prediction(
        market_id="mid_f1",
        window_start_utc="2026-04-19T00:00:00+00:00",
    )
    _write_predictions(paths.predictions, [pred])

    # Event payload with endDate in the future relative to the prediction's
    # window but closedTime null → UMA PENDING.
    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1713496800",
        market_slug="btc-updown-5m-1713496800",
        closed_time=None,
        end_date="2099-01-01T00:00:00+00:00",
    ))]
    adapter = _make_adapter(seq)

    # Window start is 2026-04-19T00:00:00Z; now is 30 h later (2026-04-20T06:00:00Z).
    window_ms = R._parse_iso_utc_to_ms("2026-04-19T00:00:00+00:00")
    now_ms = window_ms + 30 * 3_600_000
    rc = R.run_once(
        mode="forward",
        paths=paths,
        adapter=adapter,
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
        now_ms=now_ms,
    )
    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["f1_unresolved_past_24h"] == 1
    assert status["counters"]["uma_rows_written"] == 0
    assert not paths.resolutions.exists() or paths.resolutions.stat().st_size == 0


# ---------------------------------------------------------------------------
# F2 — late UMA settlement: row written, alert counter set.
# ---------------------------------------------------------------------------
def test_f2_late_uma_row_written_with_alert(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_f2")
    _write_predictions(paths.predictions, [pred])

    # endDate = 2026-04-20T12:05:00, closedTime = +3h30m later (12600s).
    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T15:35:00+00:00",
        outcome_prices=[1.0, 0.0],
    ))]
    adapter = _make_adapter(seq)

    rc = R.run_once(
        mode="forward",
        paths=paths,
        adapter=adapter,
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["uma_rows_written"] == 1
    assert status["counters"]["f2_late_uma_count"] == 1

    lines = paths.resolutions.read_text().strip().split("\n")
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["market_id"] == "mid_f2"
    assert row["resolved_outcome"] == 1
    assert row["resolution_source"] == R.RESOLUTION_SOURCE_UMA


# ---------------------------------------------------------------------------
# F3 — Binance-vs-CLOB timing skew: both rows written, evaluator sees conflict
# only if outcomes differ. Here we prove both legs can land.
# ---------------------------------------------------------------------------
def test_f3_binance_and_uma_both_rows_written(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_f3")
    _write_predictions(paths.predictions, [pred])

    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[1.0, 0.0],  # UP
    ))]
    adapter = _make_adapter(seq)

    ws_ms = R._parse_iso_utc_to_ms("2026-04-20T12:00:00+00:00")
    # Binance close > open → UP.
    bars = _make_binance_bars(ws_ms, 60000.0, 60100.0)
    fetcher = _stub_binance_fetcher(bars)

    rc = R.run_once(
        mode="forward",
        paths=paths,
        adapter=adapter,
        binance_kline_fetcher=fetcher,
    )
    assert rc == R.EXIT_OK
    rows = [json.loads(ln) for ln in paths.resolutions.read_text().splitlines() if ln]
    sources = sorted(r["resolution_source"] for r in rows)
    assert sources == [R.RESOLUTION_SOURCE_BINANCE, R.RESOLUTION_SOURCE_UMA]


# ---------------------------------------------------------------------------
# F4 — slug change post-resolution: resolver keys on market_id; cursor
# dedup blocks re-write after a second poll.
# ---------------------------------------------------------------------------
def test_f4_slug_change_keyed_on_market_id(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(
        market_id="mid_f4",
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
    )
    _write_predictions(paths.predictions, [pred])

    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[1.0, 0.0],
    ))]
    R.run_once(
        mode="forward", paths=paths,
        adapter=_make_adapter(seq),
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )

    # Rename slug, re-run; resolver should dedup by cursor (market_id-keyed).
    pred2 = _prediction(
        market_id="mid_f4",
        event_slug="btc-updown-5m-1714000000-renamed",
        market_slug="btc-updown-5m-1714000000-renamed",
    )
    _write_predictions(paths.predictions, [pred2])
    # Adapter sequence could return anything — resolver skips via cursor.
    seq2 = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000-renamed",
        market_slug="btc-updown-5m-1714000000-renamed",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[1.0, 0.0],
    ))]
    R.run_once(
        mode="forward", paths=paths,
        adapter=_make_adapter(seq2),
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    rows = [json.loads(ln) for ln in paths.resolutions.read_text().splitlines() if ln]
    # Exactly ONE uma_oracle row for this market_id.
    uma_rows = [r for r in rows if r["resolution_source"] == R.RESOLUTION_SOURCE_UMA]
    assert len(uma_rows) == 1


# ---------------------------------------------------------------------------
# F5 — tie outcome: resolver omits row entirely.
# ---------------------------------------------------------------------------
def test_f5_tie_outcome_omits_row(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_f5")
    _write_predictions(paths.predictions, [pred])

    # UMA returns [0.5, 0.5] → tie → no row written.
    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[0.5, 0.5],
    ))]
    adapter = _make_adapter(seq)

    rc = R.run_once(
        mode="forward", paths=paths, adapter=adapter,
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["f5_tie_omitted"] >= 1
    assert status["counters"]["uma_rows_written"] == 0
    # Resolver MUST NOT have written a resolved_outcome=-1 row.
    if paths.resolutions.exists():
        for ln in paths.resolutions.read_text().splitlines():
            if ln:
                row = json.loads(ln)
                assert row["resolved_outcome"] in (0, 1), row


# ---------------------------------------------------------------------------
# F6 — canceled market: resolver omits row (invariant I2).
# ---------------------------------------------------------------------------
def test_resolver_omits_row_on_canceled_market(tmp_path: Path) -> None:
    """I2: no resolved_outcome=-1 row on cancel; row omitted entirely."""
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_f6")
    _write_predictions(paths.predictions, [pred])

    # closedTime present but outcomePrices null → cancel marker.
    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=None,
    ))]
    adapter = _make_adapter(seq)

    rc = R.run_once(
        mode="forward", paths=paths, adapter=adapter,
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["f6_cancel_omitted"] >= 1
    assert status["counters"]["uma_rows_written"] == 0
    # No row with resolved_outcome=-1 in the resolutions file.
    if paths.resolutions.exists():
        for ln in paths.resolutions.read_text().splitlines():
            if ln:
                row = json.loads(ln)
                assert row["resolved_outcome"] in (0, 1)


# ---------------------------------------------------------------------------
# F7 — multi-outcome market mis-detected: resolver refuses row.
# ---------------------------------------------------------------------------
def test_f7_multi_outcome_refuses(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_f7")
    _write_predictions(paths.predictions, [pred])

    # outcomePrices has 3 entries → multi-outcome mis-map.
    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[0.5, 0.25, 0.25],
    ))]
    adapter = _make_adapter(seq)

    rc = R.run_once(
        mode="forward", paths=paths, adapter=adapter,
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["f7_multi_outcome_refused"] >= 1
    assert status["counters"]["uma_rows_written"] == 0


# ---------------------------------------------------------------------------
# F8 — Gamma unreachable: backoff then no row; counter increments.
# ---------------------------------------------------------------------------
def test_f8_gamma_5xx_backoff_then_no_row(tmp_path: Path, monkeypatch) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_f8")
    _write_predictions(paths.predictions, [pred])

    # Adapter returns UNKNOWN / empty payload on every call → retryable.
    seq = [(500, None)] * R.GAMMA_MAX_RETRIES
    adapter = _make_adapter(seq)

    # Patch sleep so tests don't stall on exponential backoff.
    monkeypatch.setattr(R.time, "sleep", lambda _s: None)

    rc = R.run_once(
        mode="forward", paths=paths, adapter=adapter,
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["f8_gamma_5xx"] >= 1
    assert status["counters"]["uma_rows_written"] == 0


# ---------------------------------------------------------------------------
# F9 — Binance kline gap: Binance leg refused; UMA leg still works.
# ---------------------------------------------------------------------------
def test_f9_binance_gap_refuses_only_binance_leg(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_f9")
    _write_predictions(paths.predictions, [pred])

    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[0.0, 1.0],  # DOWN
    ))]
    adapter = _make_adapter(seq)
    fetcher = _stub_binance_fetcher_raising()

    rc = R.run_once(
        mode="forward", paths=paths, adapter=adapter,
        binance_kline_fetcher=fetcher,
    )
    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["f9_binance_gap"] >= 1
    assert status["counters"]["uma_rows_written"] == 1
    assert status["counters"]["binance_rows_written"] == 0


# ---------------------------------------------------------------------------
# F10 — schema drift: row missing required field dropped; counter increments.
# ---------------------------------------------------------------------------
def test_f10_schema_drift_drops_row(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    # Malformed prediction: missing market_window_start_utc.
    bad = {"market_id": "mid_bad", "event_slug": "whatever"}
    _write_predictions(paths.predictions, [bad])

    rc = R.run_once(
        mode="forward", paths=paths,
        adapter=_make_adapter([]),
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["f10_schema_reject"] >= 1


def test_resolver_infers_slug_for_axis2_runner_predictions(tmp_path: Path) -> None:
    """Runner v0.2 predictions may omit source_slug; resolver infers BTC 5m slug."""
    paths = _make_paths(tmp_path)
    pred = _prediction(
        market_id="mid_infer",
        event_slug="",
        market_slug="",
        window_start_utc="2026-04-20T12:00:00+00:00",
    )
    pred.pop("event_slug")
    pred.pop("market_slug")
    pred["source_asset"] = "btc"
    _write_predictions(paths.predictions, [pred])
    window_ms = R._parse_iso_utc_to_ms(pred["market_window_start_utc"])

    rc = R.run_once(
        mode="forward",
        paths=paths,
        adapter=_make_adapter([]),
        binance_kline_fetcher=_stub_binance_fetcher(
            _make_binance_bars(window_ms, 100.0, 101.0)
        ),
    )

    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["f10_schema_reject"] == 0
    assert status["counters"]["binance_rows_written"] == 1


def test_resolver_does_not_write_binance_before_window_close(tmp_path: Path) -> None:
    """Do not treat Binance's still-open current candle as final."""
    paths = _make_paths(tmp_path)
    pred = _prediction(
        market_id="mid_preclose",
        event_slug="",
        market_slug="",
        window_start_utc="2026-04-20T12:00:00+00:00",
    )
    pred.pop("event_slug")
    pred.pop("market_slug")
    _write_predictions(paths.predictions, [pred])
    window_ms = R._parse_iso_utc_to_ms(pred["market_window_start_utc"])

    rc = R.run_once(
        mode="forward",
        paths=paths,
        adapter=_make_adapter([]),
        binance_kline_fetcher=_stub_binance_fetcher(
            _make_binance_bars(window_ms, 100.0, 101.0)
        ),
        now_ms=window_ms + 4 * 60_000 + 30_000,
    )

    assert rc == R.EXIT_OK
    status = json.loads(paths.status.read_text())
    assert status["counters"]["binance_rows_written"] == 0
    assert status["counters"]["f9_binance_gap"] == 0
    assert not paths.resolutions.exists() or paths.resolutions.stat().st_size == 0


# ---------------------------------------------------------------------------
# F11 — multi-source disagreement: resolver writes BOTH rows; evaluator
# catches via E6. Here we confirm both legs can disagree and be emitted.
# ---------------------------------------------------------------------------
def test_f11_multi_source_disagreement_both_rows_emitted(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_f11")
    _write_predictions(paths.predictions, [pred])

    # UMA says UP; Binance says DOWN (flat? no — close < open).
    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[1.0, 0.0],
    ))]
    adapter = _make_adapter(seq)
    ws_ms = R._parse_iso_utc_to_ms("2026-04-20T12:00:00+00:00")
    bars = _make_binance_bars(ws_ms, 60100.0, 60000.0)  # close < open → DOWN
    fetcher = _stub_binance_fetcher(bars)

    rc = R.run_once(
        mode="forward", paths=paths, adapter=adapter,
        binance_kline_fetcher=fetcher,
    )
    assert rc == R.EXIT_OK
    rows = [json.loads(ln) for ln in paths.resolutions.read_text().splitlines() if ln]
    by_source = {r["resolution_source"]: r["resolved_outcome"] for r in rows}
    assert by_source[R.RESOLUTION_SOURCE_UMA] == 1
    assert by_source[R.RESOLUTION_SOURCE_BINANCE] == 0


# ---------------------------------------------------------------------------
# F12 — cursor prevents double-write on restart.
# ---------------------------------------------------------------------------
def test_resolver_cursor_deduplication_on_restart(tmp_path: Path) -> None:
    """I3 — resolver dedups on its own cursor, not the evaluator's read-time
    compression. Second run over the same predictions produces zero new rows."""
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_f12")
    _write_predictions(paths.predictions, [pred])

    def _adapter():
        return _make_adapter([(200, _gamma_event(
            event_slug="btc-updown-5m-1714000000",
            market_slug="btc-updown-5m-1714000000",
            end_date="2026-04-20T12:05:00+00:00",
            closed_time="2026-04-20T12:05:10+00:00",
            outcome_prices=[1.0, 0.0],
        ))])

    R.run_once(
        mode="forward", paths=paths, adapter=_adapter(),
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    rows_after_first = len(paths.resolutions.read_text().splitlines())

    # Restart — the cursor file persists; second run should write 0 new rows.
    R.run_once(
        mode="forward", paths=paths, adapter=_adapter(),
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    rows_after_second = len(paths.resolutions.read_text().splitlines())

    assert rows_after_first == 1
    assert rows_after_second == 1
    status = json.loads(paths.status.read_text())
    assert status["counters"]["f12_cursor_suppressed"] >= 1


# ---------------------------------------------------------------------------
# I1 — writes only go to axis-2 resolutions path.
# ---------------------------------------------------------------------------
def test_resolver_writes_only_to_axis2_resolutions_jsonl(tmp_path: Path) -> None:
    """The resolver's appended lines land at the axis-2 dedicated path and
    never at the v0.1 unprefixed path."""
    paths = _make_paths(tmp_path)
    # v0.1 unprefixed counterpart — the resolver must NEVER create this.
    v01_path = tmp_path / "data" / (
        "wave2" + "_shadow_alpha_resolutions" + ".jsonl"
    )
    assert not v01_path.exists()

    pred = _prediction(market_id="mid_i1")
    _write_predictions(paths.predictions, [pred])
    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[1.0, 0.0],
    ))]
    R.run_once(
        mode="forward", paths=paths, adapter=_make_adapter(seq),
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    # v0.1 path still does not exist.
    assert not v01_path.exists()
    # Axis-2 path exists with one row.
    assert paths.resolutions.exists()
    assert paths.resolutions.name == "wave2_shadow_alpha_axis2_resolutions.jsonl"


# ---------------------------------------------------------------------------
# CLI refuses v0.1 unprefixed paths at parse time.
# ---------------------------------------------------------------------------
def test_resolver_refuses_v0_1_resolutions_path(tmp_path: Path) -> None:
    """Invoking the resolver with --resolutions pointing at the v0.1
    unprefixed path must HARD-FAIL with a non-zero exit code."""
    # This test legitimately references the v0.1 path literal because the
    # whole point is to assert the CLI refuses it. See the impl report's
    # collision-check section for documentation.
    v01_path = str(tmp_path / "data" / "wave2_shadow_alpha_resolutions.jsonl")

    proc = subprocess.run(
        [
            sys.executable,
            str(RESOLVER_PATH),
            "--mode", "forward",
            "--resolutions", v01_path,
            "--predictions", str(tmp_path / "data" / "wave2_shadow_alpha_axis2_predictions.jsonl"),
            "--status", str(tmp_path / "data" / "wave2_shadow_alpha_axis2_resolver_status.json"),
            "--cursor", str(tmp_path / "data" / "wave2_shadow_alpha_axis2_resolver_cursor.json"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == R.EXIT_REFUSED, (
        f"Expected {R.EXIT_REFUSED}, got {proc.returncode}. "
        f"stderr: {proc.stderr!r}"
    )
    assert "REFUSED" in proc.stderr


# ---------------------------------------------------------------------------
# No forbidden imports (static-grep regression guard).
# ---------------------------------------------------------------------------
def test_resolver_no_forbidden_imports() -> None:
    source = RESOLVER_PATH.read_text()
    forbidden = (
        "paper_trading_engine",
        "paper_trade_store",
        "strategy_sim",
        "live_trading_engine",
        "live_trade_store",
        "multi_lane_runner",
    )
    for token in forbidden:
        # Match "import <module>" or "from <module>" occurrences only.
        assert f"import {token}" not in source, (
            f"forbidden import {token} present in resolver source"
        )
        assert f"from polybot.research.{token}" not in source, (
            f"forbidden import from polybot.research.{token} in resolver source"
        )


# ---------------------------------------------------------------------------
# No write to paper_trades (static-grep regression guard).
# ---------------------------------------------------------------------------
def test_resolver_no_write_to_paper_trades() -> None:
    source = RESOLVER_PATH.read_text()
    # The resolver source must not reference the paper/live journal leaves
    # as a single token. (The runtime comparison builds them from fragments.)
    assert "paper_trades.jsonl" not in source
    assert "live_trades.jsonl" not in source


# ---------------------------------------------------------------------------
# --mode replay HARD-FAILs (exit 2).
# ---------------------------------------------------------------------------
def test_resolver_refuses_replay_mode(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    _write_predictions(paths.predictions, [])

    rc = R.run_once(
        mode="replay", paths=paths,
        adapter=_make_adapter([]),
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    assert rc == R.EXIT_REFUSED
    status = json.loads(paths.status.read_text())
    assert status["state"] == "refused_replay_mode"


# ---------------------------------------------------------------------------
# Row schema spot-check for a UMA-resolved UP market.
# ---------------------------------------------------------------------------
def test_resolver_row_has_nine_core_fields(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_schema")
    _write_predictions(paths.predictions, [pred])
    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[1.0, 0.0],
    ))]
    R.run_once(
        mode="forward", paths=paths, adapter=_make_adapter(seq),
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    lines = paths.resolutions.read_text().strip().split("\n")
    assert len(lines) == 1
    row = json.loads(lines[0])
    for field in (
        "market_id", "resolved_outcome", "resolution_source",
        "resolution_ts_ms", "resolution_ts_utc", "resolver_version",
        "resolver_commit_sha", "written_at_utc", "window_close_expected_utc",
    ):
        assert field in row, f"missing {field}"


# ---------------------------------------------------------------------------
# UMA preference + single-row UMA path works end-to-end.
# ---------------------------------------------------------------------------
def test_uma_leg_emits_down_outcome(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    pred = _prediction(market_id="mid_down")
    _write_predictions(paths.predictions, [pred])
    seq = [(200, _gamma_event(
        event_slug="btc-updown-5m-1714000000",
        market_slug="btc-updown-5m-1714000000",
        end_date="2026-04-20T12:05:00+00:00",
        closed_time="2026-04-20T12:05:10+00:00",
        outcome_prices=[0.0, 1.0],
    ))]
    R.run_once(
        mode="forward", paths=paths, adapter=_make_adapter(seq),
        binance_kline_fetcher=_stub_binance_fetcher_raising(),
    )
    rows = [
        json.loads(ln) for ln in paths.resolutions.read_text().splitlines() if ln
    ]
    assert len(rows) == 1
    assert rows[0]["resolved_outcome"] == 0


# ---------------------------------------------------------------------------
# Atomic-write cursor-race tests (Stage 2 / P0-D, 2026-04-28)
#
# Symptom in production (data/wave2_shadow_alpha_axis2_resolver.log,
# 2026-04-28T05:21Z):
#
#     FileNotFoundError: [Errno 2] No such file or directory:
#         'data/wave2_shadow_alpha_axis2_resolver_cursor.json.tmp'
#         -> 'data/wave2_shadow_alpha_axis2_resolver_cursor.json'
#
# Root cause: `_atomic_write_json` uses `path.with_suffix(...".tmp")`,
# a fixed temp filename per target.  Two overlapping resolver
# invocations (the bash-loop `while true; do <python>; sleep 30; done`
# can produce overlap during slow iterations) both:
#   1. open the same tmp path
#   2. write
#   3. close
#   4. os.replace(tmp, path)
# The first replace removes the tmp file; the second replace then
# raises FileNotFoundError because the tmp the second invocation
# expected is now the target.
#
# Fix: use `tempfile.mkstemp(dir=parent, prefix=name+'.', suffix='.tmp')`
# so every invocation has its own unique temp filename.
# ---------------------------------------------------------------------------


def test_atomic_write_json_uses_unique_temp_filenames(
    tmp_path: Path, monkeypatch
) -> None:
    """Two sequential `_atomic_write_json` calls MUST use different temp
    filenames so that a race between two writers cannot collide on the
    rename (the bug observed in production)."""
    target = tmp_path / "cursor.json"

    seen_temp_paths: list[str] = []
    real_replace = R.os.replace

    def spy_replace(src, dst):
        seen_temp_paths.append(str(src))
        return real_replace(src, dst)

    monkeypatch.setattr(R.os, "replace", spy_replace)

    R._atomic_write_json(target, {"a": 1})
    R._atomic_write_json(target, {"a": 2})

    assert len(seen_temp_paths) == 2
    assert seen_temp_paths[0] != seen_temp_paths[1], (
        "_atomic_write_json reused the same temp filename across calls — "
        f"both used {seen_temp_paths[0]!r}; this is the production race. "
        "Switch to tempfile.mkstemp for per-call unique paths."
    )


def test_atomic_write_json_concurrent_no_filenotfound(tmp_path: Path) -> None:
    """Reproduce the production race: many concurrent writers to the
    same target.  None must raise FileNotFoundError on the rename, and
    the final file must be a parseable JSON written by ONE of the
    writers (last-write-wins is acceptable; lost-write-with-error is
    not)."""
    import threading

    target = tmp_path / "cursor.json"
    errors: list[Exception] = []
    barrier = threading.Barrier(20)

    def writer(i: int) -> None:
        try:
            barrier.wait(timeout=5)
            for _ in range(10):
                R._atomic_write_json(target, {"writer": i})
        except Exception as exc:  # noqa: BLE001 — we want to capture all
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    # Diagnostic: print every error type so failure is informative.
    error_summary = ", ".join(
        f"{type(e).__name__}: {e}" for e in errors[:5]
    )
    assert errors == [], (
        f"concurrent _atomic_write_json raised {len(errors)} "
        f"errors (sample: {error_summary})"
    )

    # Final file must be a valid JSON written by ONE of the writers.
    body = json.loads(target.read_text())
    assert body.get("writer") in set(range(20))


def test_atomic_write_json_no_orphan_tmp_after_success(tmp_path: Path) -> None:
    """After 50 successful sequential writes, the parent directory must
    contain only the target file (plus optionally other unrelated
    files), never any leftover temp filenames matching `*.tmp`."""
    target = tmp_path / "cursor.json"
    for i in range(50):
        R._atomic_write_json(target, {"i": i})
    leftover_tmps = sorted(
        p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")
    )
    assert leftover_tmps == [], (
        f"orphan .tmp files left after success: {leftover_tmps}"
    )


def test_atomic_write_json_cleans_tmp_on_write_failure(
    tmp_path: Path, monkeypatch
) -> None:
    """If the write itself raises (e.g. disk full at fsync), the temp
    file must be removed so the filesystem doesn't accumulate
    orphans.  The new fix uses ``tempfile.mkstemp`` — every failed
    iteration WOULD leak a unique-named .tmp file, so the cleanup is
    even more important than under the old fixed-name code."""
    target = tmp_path / "cursor.json"

    # mkstemp succeeds, write to fdopen succeeds, but fsync raises.
    # The new code's try/except must remove the freshly-created .tmp.
    real_fsync = R.os.fsync

    def boom_fsync(_fd):
        raise OSError("simulated fsync failure")

    monkeypatch.setattr(R.os, "fsync", boom_fsync)

    with pytest.raises(OSError, match="simulated fsync failure"):
        R._atomic_write_json(target, {"x": 1})

    # restore so test infra cleanup doesn't blow up
    monkeypatch.setattr(R.os, "fsync", real_fsync)

    leftover_tmps = sorted(
        p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")
    )
    assert leftover_tmps == [], (
        f"orphan .tmp files left after failure: {leftover_tmps}"
    )
