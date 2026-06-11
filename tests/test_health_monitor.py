"""Tests for the real-time health monitor (scripts/health_monitor.py)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

# Ensure scripts directory is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from health_monitor import HealthMonitor  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_event(
    event_type: str,
    *,
    severity: str = "info",
    event_time: datetime | None = None,
    **kwargs,
) -> str:
    """Build a JSON log line matching the bot's format."""
    if event_time is None:
        event_time = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
    payload = {
        "event_type": event_type,
        "event_time_utc": event_time.isoformat(),
        "severity": severity,
        "level": severity,
        "run_id": "test-run",
        "mode": "live",
        "market_id": kwargs.get("market_id"),
        "condition_id": None,
        "strategy_name": None,
        "correlation_id": "test-corr",
    }
    payload.update(kwargs)
    return json.dumps(payload)


def _fixed_clock(dt: datetime):
    """Return a callable that always returns *dt*."""
    return lambda: dt


# ---------------------------------------------------------------------------
# 1. Heartbeat alert
# ---------------------------------------------------------------------------

class TestHeartbeatAlert:
    def test_no_events_for_3_minutes_triggers_alert(self):
        """No log events for 3 min -> heartbeat alert fires."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        t_check = t0 + timedelta(minutes=3)

        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))
        # Feed one event so last_event_time is set
        monitor.process_line(_make_event("run_started", event_time=t0))
        assert monitor.last_event_time is not None

        # Advance clock to 3 minutes later
        monitor._now_fn = _fixed_clock(t_check)
        alerts = monitor.check_alerts()

        assert any("HEARTBEAT" in a for a in alerts), f"Expected heartbeat alert, got {alerts}"

    def test_recent_event_no_heartbeat_alert(self):
        """Log event within 2 min -> no heartbeat alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        t_check = t0 + timedelta(seconds=60)

        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))
        monitor.process_line(_make_event("run_started", event_time=t0))

        monitor._now_fn = _fixed_clock(t_check)
        alerts = monitor.check_alerts()
        assert not any("HEARTBEAT" in a for a in alerts)


# ---------------------------------------------------------------------------
# 2. Fill rate alert
# ---------------------------------------------------------------------------

class TestFillRateAlert:
    def test_600_quotes_0_fills_triggers_alert(self):
        """600 quotes posted, 0 fills -> fill rate alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        for i in range(600):
            monitor.process_line(_make_event(
                "maker_v2_quote_posted",
                event_time=t0 + timedelta(seconds=i),
                market_id="540817",
                order_id=f"0x{i:064x}",
                side="BUY",
                price=0.50,
                size_shares=5.0,
            ))

        assert monitor.quotes_posted == 600
        assert monitor.fills == 0

        alerts = monitor.check_alerts()
        assert any("FILL_RATE" in a for a in alerts), f"Expected fill_rate alert, got {alerts}"

    def test_with_fills_no_alert(self):
        """Quotes + fills -> no fill rate alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        for i in range(600):
            monitor.process_line(_make_event(
                "maker_v2_quote_posted",
                event_time=t0,
                market_id="540817",
                order_id=f"0x{i:064x}",
                side="BUY",
                price=0.50,
                size_shares=5.0,
            ))

        # Add some fills
        for i in range(5):
            monitor.process_line(_make_event(
                "maker_v2_fill",
                event_time=t0,
                market_id="540817",
            ))

        assert monitor.fills == 5
        alerts = monitor.check_alerts()
        assert not any("FILL_RATE" in a for a in alerts)


# ---------------------------------------------------------------------------
# 3. Cancel rate alert
# ---------------------------------------------------------------------------

class TestCancelRateAlert:
    def test_95_percent_cancel_rate_triggers_alert(self):
        """95% cancel rate over 200 quotes -> alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        # 200 quotes posted
        for i in range(200):
            monitor.process_line(_make_event(
                "maker_v2_quote_posted",
                event_time=t0,
                market_id="540817",
                order_id=f"0x{i:064x}",
                side="BUY",
                price=0.50,
                size_shares=5.0,
            ))

        # 190 cancelled (95%)
        for i in range(190):
            monitor.process_line(_make_event(
                "maker_v2_quote_cancelled",
                event_time=t0,
                market_id="540817",
                order_id=f"0x{i:064x}",
                side="BUY",
                price=0.50,
                size_shares=5.0,
            ))

        assert monitor.quotes_cancelled == 190
        alerts = monitor.check_alerts()
        assert any("CANCEL_RATE" in a for a in alerts), f"Expected cancel_rate alert, got {alerts}"

    def test_low_cancel_rate_no_alert(self):
        """50% cancel rate -> no alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        for i in range(200):
            monitor.process_line(_make_event(
                "maker_v2_quote_posted",
                event_time=t0,
                market_id="540817",
                order_id=f"0x{i:064x}",
                side="BUY",
                price=0.50,
                size_shares=5.0,
            ))
        for i in range(100):
            monitor.process_line(_make_event(
                "maker_v2_quote_cancelled",
                event_time=t0,
                market_id="540817",
                order_id=f"0x{i:064x}",
                side="BUY",
                price=0.50,
                size_shares=5.0,
            ))

        alerts = monitor.check_alerts()
        assert not any("CANCEL_RATE" in a for a in alerts)


# ---------------------------------------------------------------------------
# 4. Error spike alert
# ---------------------------------------------------------------------------

class TestErrorSpikeAlert:
    def test_10_errors_in_30s_triggers_alert(self):
        """10 errors in 30 seconds -> error spike alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        for i in range(10):
            monitor.process_line(_make_event(
                "api_error",
                severity="error",
                event_time=t0 + timedelta(seconds=i * 3),
                error="Connection refused",
            ))

        # Check at t0 + 30s (all 10 errors within last minute)
        monitor._now_fn = _fixed_clock(t0 + timedelta(seconds=30))
        alerts = monitor.check_alerts()
        assert any("ERROR_SPIKE" in a for a in alerts), f"Expected error_spike alert, got {alerts}"

    def test_few_errors_no_alert(self):
        """3 errors in 1 minute -> no alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        for i in range(3):
            monitor.process_line(_make_event(
                "api_error",
                severity="error",
                event_time=t0 + timedelta(seconds=i * 10),
            ))

        monitor._now_fn = _fixed_clock(t0 + timedelta(seconds=30))
        alerts = monitor.check_alerts()
        assert not any("ERROR_SPIKE" in a for a in alerts)


# ---------------------------------------------------------------------------
# 5. Risk alert
# ---------------------------------------------------------------------------

class TestRiskAlert:
    def test_hard_stop_triggers_alert(self):
        """Risk status HARD_STOP -> risk alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "risk_gate",
            event_time=t0,
            status="HARD_STOP",
            reason="daily_loss_limit",
            allowed=False,
        ))

        assert monitor.risk_status == "HARD_STOP"
        alerts = monitor.check_alerts()
        assert any("RISK" in a and "HARD_STOP" in a for a in alerts)

    def test_flatten_only_triggers_alert(self):
        """Risk status FLATTEN_ONLY -> risk alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "risk_gate",
            event_time=t0,
            status="flatten_only",
            reason="position_limit",
            allowed=False,
        ))

        assert monitor.risk_status == "FLATTEN_ONLY"
        alerts = monitor.check_alerts()
        assert any("RISK" in a for a in alerts)

    def test_normal_risk_no_alert(self):
        """Risk status normal -> no alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "risk_gate",
            event_time=t0,
            status="normal",
            reason="ok",
            allowed=True,
        ))

        assert monitor.risk_status == "NORMAL"
        alerts = monitor.check_alerts()
        assert not any("RISK" in a and "HARD_STOP" in a for a in alerts)


# ---------------------------------------------------------------------------
# 6. PnL alert
# ---------------------------------------------------------------------------

class TestPnlAlert:
    def test_pnl_minus_7_triggers_alert(self):
        """Cumulative PnL of -$7 -> PnL alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        # Simulate several losing position closes
        for i in range(7):
            monitor.process_line(_make_event(
                "position_close",
                event_time=t0 + timedelta(minutes=i),
                market_id=f"market_{i}",
                pnl=-1.0,
            ))

        assert monitor.cumulative_pnl == pytest.approx(-7.0)
        alerts = monitor.check_alerts()
        assert any("PNL" in a for a in alerts), f"Expected PnL alert, got {alerts}"

    def test_positive_pnl_no_alert(self):
        """Positive PnL -> no alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "position_close",
            event_time=t0,
            market_id="market_1",
            pnl=2.5,
        ))

        assert monitor.cumulative_pnl == pytest.approx(2.5)
        alerts = monitor.check_alerts()
        assert not any("PNL" in a for a in alerts)


# ---------------------------------------------------------------------------
# 7. Geoblock alert
# ---------------------------------------------------------------------------

class TestGeoblockAlert:
    def test_403_in_logs_triggers_geoblock_alert(self):
        """403 geoblock in event -> geoblock alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "momentum_fade_order_failed",
            severity="warning",
            event_time=t0,
            market_id="569373",
            action="buy_yes",
            error=(
                "PolyApiException[status_code=403, error_message="
                "{'error': 'Trading restricted in your region, please refer "
                "to available regions - https://docs.polymarket.com/developers/CLOB/geoblock'}]"
            ),
        ))

        assert monitor.geoblock_detected is True
        alerts = monitor.check_alerts()
        assert any("GEOBLOCK" in a for a in alerts), f"Expected geoblock alert, got {alerts}"

    def test_no_403_no_geoblock_alert(self):
        """Normal operations -> no geoblock alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event("run_started", event_time=t0))

        assert monitor.geoblock_detected is False
        alerts = monitor.check_alerts()
        assert not any("GEOBLOCK" in a for a in alerts)


# ---------------------------------------------------------------------------
# 8. Position age alert
# ---------------------------------------------------------------------------

class TestPositionAgeAlert:
    def test_position_held_90_minutes_triggers_alert(self):
        """Position held for 90 min -> stale position alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "position_open",
            event_time=t0,
            market_id="540817",
        ))

        assert "540817" in monitor.positions

        # Advance clock 90 minutes
        monitor._now_fn = _fixed_clock(t0 + timedelta(minutes=90))
        alerts = monitor.check_alerts()
        assert any("POSITION_AGE" in a and "540817" in a for a in alerts), (
            f"Expected position_age alert, got {alerts}"
        )

    def test_position_closed_removes_from_tracking(self):
        """Position closed -> removed from tracking, no stale alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "position_open",
            event_time=t0,
            market_id="540817",
        ))
        monitor.process_line(_make_event(
            "position_close",
            event_time=t0 + timedelta(minutes=10),
            market_id="540817",
            pnl=0.5,
        ))

        assert "540817" not in monitor.positions

        # Even after 90 min, no stale position alert
        monitor._now_fn = _fixed_clock(t0 + timedelta(minutes=90))
        alerts = monitor.check_alerts()
        assert not any("POSITION_AGE" in a and "540817" in a for a in alerts)

    def test_fresh_position_no_alert(self):
        """Position held for 10 min -> no alert."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "position_open",
            event_time=t0,
            market_id="540817",
        ))

        monitor._now_fn = _fixed_clock(t0 + timedelta(minutes=10))
        alerts = monitor.check_alerts()
        assert not any("POSITION_AGE" in a for a in alerts)


# ---------------------------------------------------------------------------
# 9. Alert cooldown
# ---------------------------------------------------------------------------

class TestAlertCooldown:
    def test_same_alert_not_sent_twice_within_5_min(self):
        """Same alert type should not be sent twice within cooldown."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor(
            "dummy.jsonl",
            telegram_token="",  # no actual Telegram
            telegram_chat_id="",
            now_fn=_fixed_clock(t0),
        )

        # Trigger a PnL alert
        monitor.cumulative_pnl = -7.0

        alerts = monitor.check_alerts()
        sent_first = monitor.send_alerts(alerts)
        assert len(sent_first) > 0
        assert any("PNL" in a for a in sent_first)

        # Try again immediately -- should be rate-limited
        sent_second = monitor.send_alerts(alerts)
        pnl_alerts_second = [a for a in sent_second if "PNL" in a]
        assert len(pnl_alerts_second) == 0, "PnL alert should be rate-limited"

        # Advance past cooldown (6 minutes)
        monitor._now_fn = _fixed_clock(t0 + timedelta(minutes=6))
        sent_third = monitor.send_alerts(monitor.check_alerts())
        assert any("PNL" in a for a in sent_third), "PnL alert should fire again after cooldown"

    def test_different_alert_types_not_blocked(self):
        """Different alert types should not block each other."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor(
            "dummy.jsonl",
            telegram_token="",
            telegram_chat_id="",
            now_fn=_fixed_clock(t0),
        )

        # Set up both PnL and geoblock alerts
        monitor.cumulative_pnl = -7.0
        monitor.geoblock_detected = True

        alerts = monitor.check_alerts()
        sent = monitor.send_alerts(alerts)

        # Both should be sent
        assert any("PNL" in a for a in sent)
        assert any("GEOBLOCK" in a for a in sent)


# ---------------------------------------------------------------------------
# 10. Normal operation - no alerts
# ---------------------------------------------------------------------------

class TestNormalOperationNoAlerts:
    def test_healthy_metrics_no_alerts(self):
        """Healthy bot operation should produce no alerts."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        # Simulate healthy operation:
        # - Recent events (heartbeat OK)
        # - Some quotes and fills (fill rate OK)
        # - Low cancel rate
        # - No errors
        # - Normal risk status
        # - Positive PnL
        # - No geoblock
        # - No stale positions

        for i in range(50):
            monitor.process_line(_make_event(
                "maker_v2_quote_posted",
                event_time=t0 + timedelta(seconds=i * 30),
                market_id="540817",
                order_id=f"0x{i:064x}",
                side="BUY",
                price=0.50,
                size_shares=5.0,
            ))

        # 5 fills
        for i in range(5):
            monitor.process_line(_make_event(
                "maker_v2_fill",
                event_time=t0 + timedelta(minutes=i * 5),
                market_id="540817",
            ))

        # 10 cancels (20% cancel rate)
        for i in range(10):
            monitor.process_line(_make_event(
                "maker_v2_quote_cancelled",
                event_time=t0 + timedelta(minutes=i),
                market_id="540817",
                order_id=f"0xcancel{i:060x}",
                side="BUY",
                price=0.50,
                size_shares=5.0,
            ))

        # One closed position with positive PnL
        monitor.process_line(_make_event(
            "position_open",
            event_time=t0,
            market_id="540817",
        ))
        monitor.process_line(_make_event(
            "position_close",
            event_time=t0 + timedelta(minutes=15),
            market_id="540817",
            pnl=1.25,
        ))

        # Feed a recent heartbeat event so last_event_time is fresh
        recent_time = t0 + timedelta(minutes=25)
        monitor.process_line(_make_event(
            "maker_timer_quoted",
            event_time=recent_time,
            market_id="540817",
            reason="no_resting_quotes",
            action="requote",
            bid=0.50,
            ask=0.52,
            orders_posted=0,
        ))

        # Check 30s after the last event (well within 2min heartbeat window)
        monitor._now_fn = _fixed_clock(recent_time + timedelta(seconds=30))
        alerts = monitor.check_alerts()

        assert alerts == [], f"Expected no alerts for healthy operation, got {alerts}"


# ---------------------------------------------------------------------------
# Extra coverage: process_line edge cases
# ---------------------------------------------------------------------------

class TestProcessLine:
    def test_empty_line_ignored(self):
        """Empty lines should be silently ignored."""
        monitor = HealthMonitor("dummy.jsonl")
        monitor.process_line("")
        monitor.process_line("   ")
        assert monitor.lines_processed == 0

    def test_http_log_line_updates_heartbeat(self):
        """Non-JSON HTTP log lines should still update last_event_time."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(
            'HTTP Request: GET https://clob.polymarket.com/ "HTTP/2 200 OK"'
        )
        assert monitor.last_event_time is not None
        assert monitor.lines_processed == 1

    def test_invalid_json_treated_as_raw(self):
        """Malformed JSON should not crash, treated as raw line."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line("{broken json without closing")
        assert monitor.lines_processed == 1

    def test_maker_timer_quoted_counts_as_quote(self):
        """maker_timer_quoted events should be counted as quotes."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "maker_timer_quoted",
            event_time=t0,
            market_id="597967",
            reason="no_resting_quotes",
            action="place",
            bid=0.43,
            ask=0.45,
            orders_posted=0,
        ))

        assert monitor.quotes_posted == 1

    def test_position_close_tracks_pnl(self):
        """position_close with pnl field should update cumulative PnL."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))

        monitor.process_line(_make_event(
            "position_close",
            event_time=t0,
            market_id="test",
            pnl=-2.5,
        ))
        monitor.process_line(_make_event(
            "position_close",
            event_time=t0,
            market_id="test2",
            pnl=1.0,
        ))

        assert monitor.cumulative_pnl == pytest.approx(-1.5)


class TestDashboard:
    def test_print_dashboard_no_crash(self, capsys):
        """print_dashboard should not crash even with no data."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))
        monitor.print_dashboard()
        captured = capsys.readouterr()
        assert "Polybot Health Monitor" in captured.out
        assert "No active alerts" in captured.out

    def test_print_dashboard_with_alerts(self, capsys):
        """print_dashboard should show active alerts."""
        t0 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        monitor = HealthMonitor("dummy.jsonl", now_fn=_fixed_clock(t0))
        monitor.cumulative_pnl = -10.0
        monitor.geoblock_detected = True
        monitor.print_dashboard()
        captured = capsys.readouterr()
        assert "ACTIVE ALERTS" in captured.out
        assert "PNL" in captured.out
        assert "GEOBLOCK" in captured.out
