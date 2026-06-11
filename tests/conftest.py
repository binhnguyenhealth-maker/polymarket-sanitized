"""Pytest fixtures + path setup shared across the suite.

Codex F1 fix: `scripts/strategy_lab.py` is imported as a top-level module by
`tests/test_audit_regressions.py` (and likely future tests). It lives in
`scripts/` which is not on the default Python path. Add it here so
`pytest tests` can collect the suite without ImportError.

`src/` is already covered by `pyproject.toml [tool.setuptools.packages.find]`
+ editable install; we add it defensively in case the suite is run without
`pip install -e .`.

Phase 1C 2026-04-29 — sidecar pollution containment
---------------------------------------------------
`scripts/wave2_shadow_alpha_no_mutation_guard.snapshot_sidecar_path` resolves
sidecar paths via `_resolve_root(None) = <repo>/scripts/..`. Tests that
construct JSONLs directly under `tmp_path` (e.g. `tmp_path / "wave2_…jsonl"`
without a `data/` parent) consequently land their sidecars under the
production tree at `data/evidence_snapshots/`, overwriting the live runner's
sidecar. The historical `_polluted_by_tests/` archive in that directory
proves this happened on 2026-04-28.

The autouse `_isolate_evidence_sidecars` fixture re-anchors `_resolve_root`
to the per-test `tmp_path` so a stray `runner.run_live(cfg)` cannot
clobber production sidecars regardless of how the test fixture lays out
its files.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
for _p in ("src", "scripts"):
    _path = str(_REPO / _p)
    if _path not in sys.path:
        sys.path.insert(0, _path)


@pytest.fixture(autouse=True)
def _isolate_evidence_sidecars(monkeypatch, tmp_path):
    """Re-anchor `_resolve_root` to tmp_path for every test.

    With the default resolver, a sidecar for `tmp_path/wave2_X.jsonl`
    lands at `<repo>/data/evidence_snapshots/wave2_X.jsonl.snapshot.json`
    — the production sidecar — because the auto-detect branch only
    triggers when the protected file's parent is named `data/`. Tests
    that put files directly under `tmp_path` slip past the auto-detect
    and pollute production.

    This fixture patches `_resolve_root` so any sidecar resolved with
    `root=None` lands under `tmp_path/data/evidence_snapshots/`. Tests
    that explicitly pass `root=` are unaffected. The behaviour for
    `tmp_path/data/<leaf>` layouts is also unaffected (that branch
    bypasses `_resolve_root` entirely and uses `parent.parent`).
    """
    try:
        import wave2_shadow_alpha_no_mutation_guard as guard
    except ImportError:
        # If the guard is not importable (e.g. tests run with a
        # restricted PYTHONPATH), there is nothing to isolate.
        return

    def _isolated_resolve_root(root):
        if root is not None:
            return Path(root)
        return tmp_path

    monkeypatch.setattr(guard, "_resolve_root", _isolated_resolve_root)
