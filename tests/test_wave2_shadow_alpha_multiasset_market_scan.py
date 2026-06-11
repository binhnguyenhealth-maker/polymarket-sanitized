from __future__ import annotations

import json
import os
import time
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_shadow_alpha_multiasset_market_scan as scan  # noqa: E402


def test_scan_asset_uses_live_source_when_gamma_scan_misses(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps(
            {
                "source_asset": "btc",
                "source_slug": "btc-updown-5m-1745000000",
            }
        )
        + "\n"
    )

    def fetch_json(_url: str, _params: dict) -> list:
        return []

    row = scan._scan_asset(
        {"asset": "btc", "symbol": "BTCUSDT", "universe_tag": "btc_usdt_5m_binary"},
        fetch_json=fetch_json,
        source_path=source,
    )

    assert row["launch_status"] == "LAUNCH_NOW"
    assert row["live_source_rows_found"] == 1
    assert row["block_reason"] == "GAMMA_SCAN_EMPTY_BUT_LIVE_SOURCE_ACTIVE"
    assert row["sample_slugs"] == ["btc-updown-5m-1745000000"]


def test_scan_asset_keeps_wrong_asset_source_blocked(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps(
            {
                "source_asset": "btc",
                "source_slug": "btc-updown-5m-1745000000",
            }
        )
        + "\n"
    )

    def fetch_json(_url: str, _params: dict) -> list:
        return []

    row = scan._scan_asset(
        {"asset": "eth", "symbol": "ETHUSDT", "universe_tag": "eth_usdt_5m_binary"},
        fetch_json=fetch_json,
        source_path=source,
    )

    assert row["launch_status"] == "BLOCK_NO_MARKETS"
    assert row["live_source_rows_found"] == 0


def test_scan_asset_finds_gamma_slug_market(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(scan.time, "time", lambda: 1745000000.0)

    def fetch_json(_url: str, params: dict) -> list:
        if params.get("slug") == "eth-updown-5m-1745000100":
            return [
                {
                    "closed": False,
                    "slug": "eth-updown-5m-1745000100",
                    "markets": [
                        {
                            "id": "m1",
                            "slug": "eth-updown-5m-1745000100",
                            "closed": False,
                        }
                    ],
                }
            ]
        return []

    row = scan._scan_asset(
        {"asset": "eth", "symbol": "ETHUSDT", "universe_tag": "eth_usdt_5m_binary"},
        fetch_json=fetch_json,
        source_path=tmp_path / "missing.jsonl",
    )

    assert row["launch_status"] == "LAUNCH_NOW"
    assert row["gamma_slug_markets_found"] == 1
    assert row["sample_slugs"] == ["eth-updown-5m-1745000100"]


def test_stale_source_does_not_unblock(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps(
            {
                "source_asset": "btc",
                "source_slug": "btc-updown-5m-1745000000",
            }
        )
        + "\n"
    )
    old = time.time() - scan.SOURCE_FRESH_MAX_AGE_S - 60
    os.utime(source, (old, old))

    assert scan._scan_live_source("btc", source) == (0, [])
