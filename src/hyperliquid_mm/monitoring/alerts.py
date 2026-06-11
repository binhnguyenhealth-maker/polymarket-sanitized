from __future__ import annotations


class AlertSink:
    def emit(self, message: str) -> None:
        print(f"ALERT {message}")
