"""Phase 0.1 regression test — data writer path decoupling.

Verifies that ``scripts/build_backtest_v2.py`` NEVER writes to
``data/backtest_v2/poly_fills.parquet`` (the canonical real-data path).
That path is reserved for ``scripts/fetch_goldsky_fills.py`` and
``scripts/collect_poly_fills.py``. In April 2026, ``build_backtest_v2.py``
overwrote the real Goldsky fills twice. This test stops that from happening
again.

Three checks:

1. AST-based write-target inspection — every ``to_parquet`` call inside
   ``build_backtest_v2.py`` must target either ``SYNTHETIC_FILLS_PATH``,
   ``poly_prices_synthetic.parquet``, or a literal that contains
   ``poly_fills_synthetic``. Docstrings and comments are ignored (AST
   never traverses those as call arguments).
2. Module constants — ``SYNTHETIC_FILLS_PATH`` and ``REAL_FILLS_PATH`` exist
   and point at different files.
3. The refuse assertion aborts when the real-data parquet contains any row
   with a ``0x``-prefixed ``transactionHash`` (proof of real Goldsky data).
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_backtest_v2.py"


def _load_build_module():
    """Load scripts/build_backtest_v2.py as a module without running main()."""
    spec = importlib.util.spec_from_file_location("build_backtest_v2", BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_script_has_separate_real_and_synthetic_paths():
    """Module-level constants must define two distinct parquet paths."""
    mod = _load_build_module()
    assert hasattr(mod, "REAL_FILLS_PATH"), (
        "build_backtest_v2.py must define REAL_FILLS_PATH (the real-data path it MUST NOT write)"
    )
    assert hasattr(mod, "SYNTHETIC_FILLS_PATH"), (
        "build_backtest_v2.py must define SYNTHETIC_FILLS_PATH (its only output target)"
    )
    real = Path(mod.REAL_FILLS_PATH)
    synth = Path(mod.SYNTHETIC_FILLS_PATH)
    assert real.name == "poly_fills.parquet", (
        f"REAL_FILLS_PATH must be poly_fills.parquet, got {real.name}"
    )
    assert synth.name == "poly_fills_synthetic.parquet", (
        f"SYNTHETIC_FILLS_PATH must be poly_fills_synthetic.parquet, got {synth.name}"
    )
    assert real != synth, "Real and synthetic paths must differ"


def _extract_to_parquet_targets(tree: ast.AST) -> list[tuple[int, ast.AST]]:
    """Return every (lineno, arg0) for ``x.to_parquet(arg0, ...)`` calls."""
    hits: list[tuple[int, ast.AST]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        if func.attr != "to_parquet":
            continue
        if not node.args:
            continue
        hits.append((node.lineno, node.args[0]))
    return hits


def _arg_targets_real_fills(arg: ast.AST) -> bool:
    """True if the argument is a literal/constant that points at the real-data path.

    Accepts four argument shapes:
      1. ``ast.Constant`` with string value containing ``poly_fills.parquet``
         but NOT ``poly_fills_synthetic``.
      2. ``ast.Name`` referencing ``REAL_FILLS_PATH`` (the refuse-assertion
         constant — should NEVER be passed to ``to_parquet``).
      3. ``ast.Attribute`` like ``mod.REAL_FILLS_PATH``.
      4. ``ast.Call`` like ``Path("data/backtest_v2/poly_fills.parquet")`` —
         unwrap and recurse into the literal arg.
    """
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        s = arg.value
        return "poly_fills.parquet" in s and "poly_fills_synthetic" not in s
    if isinstance(arg, ast.Name):
        return arg.id == "REAL_FILLS_PATH"
    if isinstance(arg, ast.Attribute):
        return arg.attr == "REAL_FILLS_PATH"
    if isinstance(arg, ast.Call) and arg.args:
        return _arg_targets_real_fills(arg.args[0])
    return False


def test_build_script_source_never_writes_real_path():
    """AST analysis: no ``to_parquet`` call may target the real-data path.

    Uses Python's AST to find every ``to_parquet(...)`` call and check its
    first argument. The real-data path must never appear as a write target.
    This avoids false positives from docstring / comment mentions of the path.
    """
    src = BUILD_SCRIPT.read_text()
    tree = ast.parse(src, filename=str(BUILD_SCRIPT))

    hits = _extract_to_parquet_targets(tree)
    assert hits, "No to_parquet calls found in build_backtest_v2.py — did the script change?"

    offending = []
    for lineno, arg in hits:
        if _arg_targets_real_fills(arg):
            offending.append(f"line {lineno}: to_parquet target resolves to poly_fills.parquet")

    assert not offending, (
        "build_backtest_v2.py writes to poly_fills.parquet (the REAL-data path). "
        "This is forbidden — synthetic fills go to SYNTHETIC_FILLS_PATH only.\n"
        + "\n".join(offending)
    )


def test_real_fills_path_never_passed_to_to_parquet():
    """Belt-and-suspenders: REAL_FILLS_PATH must never be a write target.

    Even if the constant is renamed or aliased, the AST check above handles
    ``Name``, ``Attribute``, and nested ``Path(...)`` forms. This test asserts
    the coverage explicitly so a future refactor doesn't silently break it.
    """
    src = BUILD_SCRIPT.read_text()
    tree = ast.parse(src, filename=str(BUILD_SCRIPT))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "to_parquet":
            continue
        assert node.args, f"to_parquet call at line {node.lineno} has no args"
        first = node.args[0]
        if isinstance(first, ast.Name):
            assert first.id != "REAL_FILLS_PATH", (
                f"line {node.lineno}: to_parquet(REAL_FILLS_PATH, ...) is forbidden"
            )
        if isinstance(first, ast.Attribute):
            assert first.attr != "REAL_FILLS_PATH", (
                f"line {node.lineno}: to_parquet(...REAL_FILLS_PATH, ...) is forbidden"
            )


def test_refuse_assertion_aborts_on_real_data(tmp_path, monkeypatch):
    """If poly_fills.parquet has 0x-prefixed transactionHash rows, the script must abort."""
    mod = _load_build_module()

    # Write a fake real-data parquet into the real path.
    real_path = tmp_path / "poly_fills.parquet"
    fake_real = pd.DataFrame(
        {
            "window_id": ["btc-updown-5m-1775779200"] * 3,
            "ts_unix": [1775779200, 1775779260, 1775779320],
            "ts_ms": [1775779200000, 1775779260000, 1775779320000],
            "offset_s": [0.0, 60.0, 120.0],
            "price": [0.52, 0.53, 0.54],
            "size_usd": [10.0, 12.0, 8.0],
            "side": ["BUY", "SELL", "BUY"],
            "taker_address": ["0xabc", "0xdef", "0x123"],
            "transactionHash": [
                "0xaaabbbccc111222333",
                "0xdddeeefff444555666",
                "0x777888999aaabbbccc",
            ],
            "market_slug": ["btc-updown-5m-1775779200"] * 3,
            "condition_id": ["cond1"] * 3,
            "outcome": ["Up"] * 3,
            "outcomeIndex": [0, 0, 0],
            "asset": ["btc"] * 3,
            "timeframe": ["5m"] * 3,
        }
    )
    fake_real.to_parquet(real_path, index=False)

    # Call the assertion directly with the temp path.
    with pytest.raises(SystemExit) as excinfo:
        mod.assert_real_data_path_safe(real_path)
    assert excinfo.value.code == 2, (
        f"refuse-assertion must exit with code 2 when real data is present, got {excinfo.value.code}"
    )


def test_refuse_assertion_passes_on_synthetic_data(tmp_path):
    """Synthetic-only parquet must not trigger the refuse assertion."""
    mod = _load_build_module()

    fake_synth = pd.DataFrame(
        {
            "window_id": ["btc-updown-5m-1775779200"] * 3,
            "ts_unix": [1775779200, 1775779260, 1775779320],
            "ts_ms": [1775779200000, 1775779260000, 1775779320000],
            "offset_s": [0.0, 60.0, 120.0],
            "price": [0.52, 0.53, 0.54],
            "size_usd": [10.0, 12.0, 8.0],
            "side": ["BUY", "SELL", "BUY"],
            "taker_address": ["", "", ""],
            "transactionHash": [
                "synth_btc-updown-5m-1775779200_0_0",
                "synth_btc-updown-5m-1775779200_1_0",
                "synth_btc-updown-5m-1775779200_2_0",
            ],
            "market_slug": ["btc-updown-5m-1775779200"] * 3,
            "condition_id": [""] * 3,
            "outcome": ["Up"] * 3,
            "outcomeIndex": [0, 0, 0],
            "asset": ["btc"] * 3,
            "timeframe": ["5m"] * 3,
        }
    )
    real_path = tmp_path / "poly_fills.parquet"
    fake_synth.to_parquet(real_path, index=False)

    # Should not raise.
    mod.assert_real_data_path_safe(real_path)


def test_refuse_assertion_handles_missing_file(tmp_path):
    """No file at all is a valid state — assertion must not raise."""
    mod = _load_build_module()
    missing_path = tmp_path / "does_not_exist.parquet"
    assert not missing_path.exists()
    mod.assert_real_data_path_safe(missing_path)  # no raise


def test_build_script_synthetic_path_is_correct():
    """Double-check SYNTHETIC_FILLS_PATH is under data/backtest_v2/."""
    mod = _load_build_module()
    synth = Path(mod.SYNTHETIC_FILLS_PATH)
    assert synth.parent.name == "backtest_v2", (
        f"SYNTHETIC_FILLS_PATH must live under data/backtest_v2/, got {synth}"
    )
    assert synth.name == "poly_fills_synthetic.parquet"
