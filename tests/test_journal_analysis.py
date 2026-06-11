from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_journal.py"


def _open_record(
    market_id: str,
    *,
    action: str = "BUY_YES",
    size_usd: float = 10.0,
    entry_price: float = 0.5,
    timestamp: str = "2026-03-19T08:00:00Z",
) -> dict[str, object]:
    return {
        "event": "open",
        "market_id": market_id,
        "action": action,
        "size_usd": size_usd,
        "entry_price": entry_price,
        "timestamp": timestamp,
    }


def _close_record(
    market_id: str,
    *,
    action: str = "BUY_YES",
    size_usd: float = 10.0,
    entry_price: float = 0.5,
    exit_price: float = 0.55,
    pnl: float | None = None,
    timestamp: str = "2026-03-19T08:15:00Z",
) -> dict[str, object]:
    payload: dict[str, object] = {
        "event": "close",
        "market_id": market_id,
        "action": action,
        "size_usd": size_usd,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "timestamp": timestamp,
    }
    if pnl is not None:
        payload["pnl"] = pnl
    return payload


def _write_lines(path: Path, lines: list[dict[str, object] | str]) -> None:
    serialized: list[str] = []
    for line in lines:
        if isinstance(line, str):
            serialized.append(line)
        else:
            serialized.append(json.dumps(line))
    path.write_text("\n".join(serialized), encoding="utf-8")


def _run_script(
    tmp_path: Path,
    journal_lines: list[dict[str, object] | str],
    *,
    log_lines: list[dict[str, object] | str] | None = None,
):
    journal_path = tmp_path / "positions.jsonl"
    _write_lines(journal_path, journal_lines)

    log_path = tmp_path / "polybot.log"
    if log_lines is None:
        log_path.write_text("", encoding="utf-8")
    else:
        _write_lines(log_path, log_lines)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--journal",
            str(journal_path),
            "--log-file",
            str(log_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    output_path = tmp_path / "results" / "journal_analysis.json"
    return result, output_path


def test_empty_journal(tmp_path: Path) -> None:
    result, output_path = _run_script(tmp_path, [])

    assert result.returncode == 1
    assert "No data found" in result.stdout
    assert not output_path.exists()


def test_single_round_trip(tmp_path: Path) -> None:
    result, output_path = _run_script(
        tmp_path,
        [
            _open_record("market-1", timestamp="2026-03-19T08:00:00Z"),
            _close_record("market-1", exit_price=0.55, timestamp="2026-03-19T08:15:00Z"),
        ],
    )

    assert result.returncode == 0
    analysis = json.loads(output_path.read_text(encoding="utf-8"))
    assert analysis["summary"]["realized_pnl"] == pytest.approx(1.0)
    assert analysis["summary"]["average_hold_minutes"] == pytest.approx(15.0)
    assert analysis["summary"]["win_rate"] == pytest.approx(1.0)


def test_multiple_markets(tmp_path: Path) -> None:
    result, output_path = _run_script(
        tmp_path,
        [
            _open_record("market-a", timestamp="2026-03-19T08:00:00Z"),
            _close_record("market-a", pnl=1.2, timestamp="2026-03-19T08:05:00Z"),
            _open_record("market-b", timestamp="2026-03-19T09:00:00Z"),
            _close_record("market-b", pnl=-0.4, timestamp="2026-03-19T09:12:00Z"),
            _open_record("market-c", timestamp="2026-03-19T10:00:00Z"),
            _close_record("market-c", pnl=0.8, timestamp="2026-03-19T10:20:00Z"),
        ],
    )

    assert result.returncode == 0
    analysis = json.loads(output_path.read_text(encoding="utf-8"))
    markets = {row["market_id"]: row for row in analysis["per_market"]}
    assert set(markets) == {"market-a", "market-b", "market-c"}
    assert markets["market-b"]["total_pnl"] == pytest.approx(-0.4)


def test_unmatched_open(tmp_path: Path) -> None:
    result, output_path = _run_script(
        tmp_path,
        [_open_record("market-open", timestamp="2026-03-19T08:00:00Z")],
    )

    assert result.returncode == 0
    analysis = json.loads(output_path.read_text(encoding="utf-8"))
    assert analysis["summary"]["open_trades"] == 1
    assert len(analysis["open_positions"]) == 1
    assert analysis["open_positions"][0]["market_id"] == "market-open"


def test_malformed_lines_skipped(tmp_path: Path) -> None:
    result, output_path = _run_script(
        tmp_path,
        [
            _open_record("market-1", timestamp="2026-03-19T08:00:00Z"),
            "{not-json",
            _close_record("market-1", pnl=0.5, timestamp="2026-03-19T08:10:00Z"),
        ],
    )

    assert result.returncode == 0
    assert "skipping malformed JSON" in result.stderr
    analysis = json.loads(output_path.read_text(encoding="utf-8"))
    assert analysis["counts"]["malformed_lines"] == 1
    assert analysis["summary"]["closed_trades"] == 1


def test_json_output_written(tmp_path: Path) -> None:
    result, output_path = _run_script(
        tmp_path,
        [
            _open_record("market-1", timestamp="2026-03-19T08:00:00Z"),
            _close_record("market-1", pnl=0.5, timestamp="2026-03-19T08:10:00Z"),
        ],
        log_lines=[
            {"event": "v2_quote_posted"},
            {"event": "maker_v2_quote_posted"},
            {"event": "v2_fill_detected"},
            {"event": "maker_v2_quote_cancelled"},
        ],
    )

    assert result.returncode == 0
    analysis = json.loads(output_path.read_text(encoding="utf-8"))
    assert {"summary", "per_market", "open_positions", "fill_metrics"} <= set(analysis)
    assert analysis["fill_metrics"]["quotes_posted"] == 2
    assert analysis["fill_metrics"]["fills_detected"] == 1
    assert analysis["fill_metrics"]["fill_rate"] == pytest.approx(0.5)
    assert analysis["fill_metrics"]["cancel_rate"] == pytest.approx(0.5)


def test_max_drawdown(tmp_path: Path) -> None:
    result, output_path = _run_script(
        tmp_path,
        [
            _open_record("m1", timestamp="2026-03-19T08:00:00Z"),
            _close_record("m1", pnl=1.0, timestamp="2026-03-19T08:05:00Z"),
            _open_record("m2", timestamp="2026-03-19T09:00:00Z"),
            _close_record("m2", pnl=-0.6, timestamp="2026-03-19T09:05:00Z"),
            _open_record("m3", timestamp="2026-03-19T10:00:00Z"),
            _close_record("m3", pnl=-1.0, timestamp="2026-03-19T10:05:00Z"),
            _open_record("m4", timestamp="2026-03-19T11:00:00Z"),
            _close_record("m4", pnl=0.6, timestamp="2026-03-19T11:05:00Z"),
        ],
    )

    assert result.returncode == 0
    analysis = json.loads(output_path.read_text(encoding="utf-8"))
    assert analysis["summary"]["max_drawdown"] == pytest.approx(1.6)


def test_sharpe_ratio(tmp_path: Path) -> None:
    daily_pnls = [1.0, -0.5, 1.5, -0.25]
    journal_lines: list[dict[str, object]] = []
    for index, pnl in enumerate(daily_pnls, start=1):
        day = f"2026-03-{18 + index:02d}"
        market_id = f"market-{index}"
        journal_lines.append(_open_record(market_id, timestamp=f"{day}T08:00:00Z"))
        journal_lines.append(_close_record(market_id, pnl=pnl, timestamp=f"{day}T08:30:00Z"))

    result, output_path = _run_script(tmp_path, journal_lines)

    assert result.returncode == 0
    analysis = json.loads(output_path.read_text(encoding="utf-8"))
    expected = (statistics.mean(daily_pnls) / statistics.stdev(daily_pnls)) * math.sqrt(365)
    assert analysis["summary"]["sharpe_ratio"] == pytest.approx(expected, rel=1e-6)
