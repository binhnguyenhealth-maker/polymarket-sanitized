import json
from pathlib import Path
import pytest
from polybot.dashboard.aggregator import (
    aggregate_performance,
    aggregate_health,
    aggregate_live,
    aggregate_tripwires,
)


def _write_jsonl(tmp_path: Path, events: list[dict]) -> Path:
    p = tmp_path / "paper_trades.jsonl"
    with p.open("w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    return p


def _order(order_id="o1", slug="btc-updown-5m-1", asset="btc",
           created_at_ms=1_000_000, fill_ts_ms=None, resolution_ts_ms=None,
           fill_price=0.5, pnl=None, pnl_per_share=None,
           status="PENDING", fill_mode="taker", oca_group_id=None,
           size_shares=10.0, signal_edge=0.2, duration_minutes=5,
           direction="BUY_YES"):
    return {
        "order_id": order_id, "slug": slug, "asset": asset,
        "created_at_ms": created_at_ms, "fill_ts_ms": fill_ts_ms,
        "resolution_ts_ms": resolution_ts_ms, "fill_price": fill_price,
        "pnl": pnl, "pnl_per_share": pnl_per_share, "status": status,
        "fill_mode": fill_mode, "oca_group_id": oca_group_id,
        "size_shares": size_shares, "signal_edge": signal_edge,
        "duration_minutes": duration_minutes, "direction": direction,
    }


def test_performance_single_aggregator_no_double_counting(tmp_path):
    events = [
        {"event": "create", "order": _order(order_id="o1", pnl=None)},
        {"event": "fill",   "order": _order(order_id="o1", fill_ts_ms=1_100_000, status="FILLED")},
        {"event": "resolve","order": _order(order_id="o1", resolution_ts_ms=1_200_000,
                                             status="RESOLVED", pnl=5.0, pnl_per_share=0.5)},
    ]
    jsonl = _write_jsonl(tmp_path, events)
    perf = aggregate_performance(jsonl, window_start_ms=0, window_end_ms=2_000_000)
    assert perf["today_pnl"] == 5.0
    assert perf["today_resolved_n"] == 1
    assert perf["today_wins"] == 1
    assert sum(a["pnl"] for a in perf["per_asset"]) == perf["today_pnl"]


def test_performance_dedupes_trade_tape_by_slug(tmp_path):
    events = [
        {"event": "resolve", "order": _order(order_id=f"o{i}", slug="btc-updown-5m-1",
            resolution_ts_ms=1_000_000 + i, pnl=5.2, pnl_per_share=0.52, status="RESOLVED")}
        for i in range(9)
    ]
    jsonl = _write_jsonl(tmp_path, events)
    perf = aggregate_performance(jsonl, window_start_ms=0, window_end_ms=2_000_000)
    assert len(perf["trade_tape"]) == 1
    assert perf["trade_tape"][0]["slug"] == "btc-updown-5m-1"


def test_performance_per_asset_matches_top_line(tmp_path):
    events = [
        {"event": "resolve", "order": _order(order_id="a1", slug="bnb-updown-5m-1", asset="bnb",
            resolution_ts_ms=1_100_000, pnl=4.0, pnl_per_share=0.40, status="RESOLVED")},
        {"event": "resolve", "order": _order(order_id="a2", slug="bnb-updown-5m-2", asset="bnb",
            resolution_ts_ms=1_200_000, pnl=-3.0, pnl_per_share=-0.30, status="RESOLVED")},
        {"event": "resolve", "order": _order(order_id="a3", slug="btc-updown-5m-1", asset="btc",
            resolution_ts_ms=1_300_000, pnl=2.0, pnl_per_share=0.20, status="RESOLVED")},
    ]
    jsonl = _write_jsonl(tmp_path, events)
    perf = aggregate_performance(jsonl, window_start_ms=0, window_end_ms=2_000_000)
    bnb = next(a for a in perf["per_asset"] if a["asset"] == "bnb")
    btc = next(a for a in perf["per_asset"] if a["asset"] == "btc")
    assert bnb["n"] == 2
    assert btc["n"] == 1
    assert bnb["n"] + btc["n"] == perf["today_resolved_n"]
    assert abs(bnb["pnl"] + btc["pnl"] - perf["today_pnl"]) < 1e-9


def test_performance_oca_cohort_separate_from_total(tmp_path):
    events = [
        {"event": "resolve", "order": _order(order_id="t1", slug="btc-updown-5m-1",
            resolution_ts_ms=1_100_000, pnl=3.0, pnl_per_share=0.30, status="RESOLVED",
            fill_mode="taker", oca_group_id=None)},
        {"event": "resolve", "order": _order(order_id="o1", slug="btc-updown-5m-2",
            resolution_ts_ms=1_200_000, pnl=2.0, pnl_per_share=0.20, status="RESOLVED",
            fill_mode="maker", oca_group_id="btc-updown-5m-2__early")},
    ]
    jsonl = _write_jsonl(tmp_path, events)
    perf = aggregate_performance(jsonl, window_start_ms=0, window_end_ms=2_000_000)
    assert perf["today_pnl"] == 5.0
    assert perf["oca_pnl"] == 2.0
    assert perf["oca_resolved_n"] == 1


def test_performance_handles_missing_file(tmp_path):
    perf = aggregate_performance(tmp_path / "nope.jsonl", window_start_ms=0, window_end_ms=1)
    assert perf["today_pnl"] == 0.0
    assert perf["today_resolved_n"] == 0
    assert perf["per_asset"] == []
    assert perf["trade_tape"] == []


def test_health_process_count(tmp_path):
    def fake_pgrep(pattern: str) -> int:
        return {"research-capture": 5, "btc5m_dashboard": 5}.get(pattern, 0)
    h = aggregate_health(jsonl_path=tmp_path/"none.jsonl",
                         recorder_log=tmp_path/"none.log",
                         now_ms=1_000_000, pgrep_fn=fake_pgrep)
    assert h["recorder_procs"] == 5
    assert h["dashboard_procs"] == 5
    assert h["last_fill_age_s"] is None


def test_health_last_fill_age(tmp_path):
    events = [
        {"event": "fill", "order": _order(order_id="o1", fill_ts_ms=1_000_000, status="FILLED")},
    ]
    jsonl = _write_jsonl(tmp_path, events)
    h = aggregate_health(jsonl_path=jsonl, recorder_log=tmp_path/"none.log",
                         now_ms=1_030_000, pgrep_fn=lambda _p: 0)
    assert h["last_fill_age_s"] == 30.0


def test_tripwire_oca_fires_when_live_disagrees_with_audit(tmp_path):
    """The OCA audit said +$0.106/share [+$0.034, +$0.177]. If live is -$0.01/share
    with a tight CI that excludes +$0.034, the tripwire must fire."""
    events = []
    for i in range(100):
        events.append({"event": "resolve", "order": _order(
            order_id=f"o{i}", slug=f"btc-updown-5m-{i}",
            resolution_ts_ms=1_000_000 + i,
            pnl=-0.1 if i % 2 == 0 else 0.08,
            pnl_per_share=-0.01 if i % 2 == 0 else 0.008,
            status="RESOLVED", fill_mode="oca_early_limit",
            oca_group_id=f"btc-updown-5m-{i}__early",
        )})
    jsonl = _write_jsonl(tmp_path, events)

    tw = aggregate_tripwires(
        jsonl_path=jsonl,
        predictions=[{
            "name": "OCA audit",
            "cohort": "oca",
            "predicted_mean_per_share": 0.106,
            "predicted_ci": [0.034, 0.177],
            "min_n": 50,
        }],
        window_start_ms=0, window_end_ms=2_000_000,
    )
    assert len(tw) == 1
    assert tw[0]["fired"] is True
    assert tw[0]["live_n"] == 100
    assert tw[0]["overlap"] is False


def test_tripwire_does_not_fire_below_min_n(tmp_path):
    events = [{"event":"resolve","order":_order(order_id=f"o{i}", slug=f"s-{i}",
        resolution_ts_ms=1_000_000+i, pnl=-0.1, pnl_per_share=-0.01,
        status="RESOLVED", fill_mode="oca_early_limit",
        oca_group_id=f"s-{i}__early")} for i in range(20)]
    jsonl = _write_jsonl(tmp_path, events)

    tw = aggregate_tripwires(
        jsonl_path=jsonl,
        predictions=[{"name":"OCA","cohort":"oca","predicted_mean_per_share":0.106,
                      "predicted_ci":[0.034,0.177], "min_n":50}],
        window_start_ms=0, window_end_ms=2_000_000,
    )
    assert tw[0]["fired"] is False
    assert tw[0]["reason"] == "n_below_threshold"


def test_tripwire_does_not_fire_when_live_CI_overlaps(tmp_path):
    events = [{"event":"resolve","order":_order(order_id=f"o{i}", slug=f"s-{i}",
        resolution_ts_ms=1_000_000+i, pnl=1.0, pnl_per_share=0.10,
        status="RESOLVED", fill_mode="oca_early_limit",
        oca_group_id=f"s-{i}__early")} for i in range(80)]
    jsonl = _write_jsonl(tmp_path, events)

    tw = aggregate_tripwires(
        jsonl_path=jsonl,
        predictions=[{"name":"OCA","cohort":"oca","predicted_mean_per_share":0.106,
                      "predicted_ci":[0.034,0.177], "min_n":50}],
        window_start_ms=0, window_end_ms=2_000_000,
    )
    assert tw[0]["fired"] is False
    assert tw[0]["overlap"] is True
