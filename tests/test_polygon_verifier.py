"""Alias for :mod:`test_polygon_rpc_verify_goldsky`.

The T2 audit spec (``coordination/codex_T2_polyfills_second_source_2026-04-19.md``)
asked for ``tests/test_polygon_verifier.py`` covering the two regressions in
``scripts/polygon_rpc_verify_goldsky.py``:

1. Both the legacy (``0x4bfb...982e``) and neg-risk (``0xc5d5...f80a``)
   CTF exchange contracts are recognized.
2. A synthetic price-mismatch row produces a readable diagnostic payload
   without ``KeyError`` (the old ``rpc_price`` vs ``nearest_rpc_price``
   storage/reader split).

Comprehensive coverage already lives in
``tests/test_polygon_rpc_verify_goldsky.py`` (matches the module name
convention). Rather than duplicate test logic, this module re-exports
the relevant cases so running either path finds them.
"""
from __future__ import annotations

import sys
from pathlib import Path

# ``tests`` is not a package in this repo, so sibling imports must go via
# the ``tests/`` directory on ``sys.path``.
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_polygon_rpc_verify_goldsky import (  # noqa: E402, F401
    test_extract_orderfilled_logs_accepts_both_in_same_tx,
    test_extract_orderfilled_logs_accepts_legacy_exchange,
    test_extract_orderfilled_logs_accepts_neg_risk_exchange,
    test_extract_orderfilled_logs_extracts_taker_from_topic3,
    test_extract_orderfilled_logs_rejects_other_contracts,
    test_run_cross_check_does_not_crash_on_price_mismatch,
    test_wilson_ci_bounds,
)
