from __future__ import annotations

from pathlib import Path

import pytest

from polybot.autotrade.config import AutotradeConfig, ReadOnlyConfigError


def test_readonly_config_requires_lighter_token_and_account() -> None:
    config = AutotradeConfig.from_env(env={})

    with pytest.raises(ReadOnlyConfigError, match="LIGHTER_READ_ONLY_TOKEN"):
        config.require_lighter_readonly()


def test_readonly_config_reads_env_without_private_key(tmp_path: Path) -> None:
    config = AutotradeConfig.from_env(
        symbols="btc, eth",
        data_dir=tmp_path / "auto",
        env={
            "LIGHTER_READ_ONLY_TOKEN": "read-token",
            "LIGHTER_ACCOUNT_INDEX": "7",
            "LIGHTER_API_PRIVATE_KEY": "must-not-be-read",
            "LIGHTER_BASE_URL": "https://example.invalid",
            "AUTOTRADE_REQUEST_TIMEOUT_S": "3.5",
        },
    )

    assert config.venue == "lighter"
    assert config.symbols == ("BTC", "ETH")
    assert config.data_dir == tmp_path / "auto"
    assert config.lighter_account_index == 7
    assert config.lighter_read_only_token == "read-token"
    assert config.lighter_base_url == "https://example.invalid"
    assert config.request_timeout_s == 3.5
    assert not hasattr(config, "lighter_api_private_key")
    config.require_lighter_readonly()


def test_readonly_config_rejects_empty_symbols() -> None:
    with pytest.raises(ReadOnlyConfigError, match="at least one symbol"):
        AutotradeConfig.from_env(symbols=" , ", env={})
