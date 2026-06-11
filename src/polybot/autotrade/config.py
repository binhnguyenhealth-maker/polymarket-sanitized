"""Configuration for the read-only autotrade scanner.

Phase A is intentionally isolated from ``polybot.config.Settings`` because it
does not participate in the existing Polymarket paper/live trading runtime.
The object here only covers read-only Lighter scans and cannot enable trading.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


class ReadOnlyConfigError(RuntimeError):
    """Raised when read-only scanner configuration is missing or unsafe."""


def _split_symbols(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    if raw is None:
        return ("BTC", "ETH", "SOL")
    if isinstance(raw, str):
        parts = raw.split(",")
    else:
        parts = list(raw)
    symbols = tuple(part.strip().upper() for part in parts if part and part.strip())
    if not symbols:
        raise ReadOnlyConfigError("at least one symbol is required")
    return symbols


@dataclass(frozen=True, slots=True)
class AutotradeConfig:
    venue: str = "lighter"
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL")
    data_dir: Path = Path("data/autotrade")
    lighter_account_index: int | None = None
    lighter_read_only_token: str | None = None
    lighter_base_url: str | None = None
    request_timeout_s: float = 15.0

    @classmethod
    def from_env(
        cls,
        *,
        venue: str = "lighter",
        symbols: str | Sequence[str] | None = None,
        data_dir: str | Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> "AutotradeConfig":
        source = env if env is not None else os.environ
        raw_account_index = source.get("LIGHTER_ACCOUNT_INDEX")
        account_index = int(raw_account_index) if raw_account_index not in (None, "") else None
        resolved_data_dir = Path(data_dir or source.get("AUTOTRADE_DATA_DIR", "data/autotrade"))
        return cls(
            venue=venue.lower(),
            symbols=_split_symbols(symbols or source.get("AUTOTRADE_SYMBOLS")),
            data_dir=resolved_data_dir,
            lighter_account_index=account_index,
            lighter_read_only_token=source.get("LIGHTER_READ_ONLY_TOKEN") or None,
            lighter_base_url=source.get("LIGHTER_BASE_URL") or None,
            request_timeout_s=float(source.get("AUTOTRADE_REQUEST_TIMEOUT_S", "15")),
        )

    @property
    def auth_present(self) -> bool:
        return bool(self.lighter_read_only_token and self.lighter_account_index is not None)

    def require_lighter_readonly(self) -> None:
        if self.venue != "lighter":
            raise ReadOnlyConfigError(f"unsupported venue for Phase A: {self.venue}")
        if not self.lighter_read_only_token:
            raise ReadOnlyConfigError("missing LIGHTER_READ_ONLY_TOKEN for read-only Lighter scan")
        if self.lighter_account_index is None:
            raise ReadOnlyConfigError("missing LIGHTER_ACCOUNT_INDEX for read-only Lighter scan")
        if self.request_timeout_s <= 0:
            raise ReadOnlyConfigError("AUTOTRADE_REQUEST_TIMEOUT_S must be positive")
