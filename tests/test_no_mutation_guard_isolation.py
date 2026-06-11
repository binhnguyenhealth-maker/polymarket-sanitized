"""Regression tests for the test-suite sidecar-pollution containment.

The Wave 2 no-mutation guard resolves sidecar paths via
`_resolve_root(root)`. With `root=None` and a protected file whose
parent is not literally named `data/`, the function returns the repo
root, which means tests that construct JSONLs at `tmp_path / leaf`
(common pre-2026-04-29 layout) overwrite production sidecars under
`<repo>/data/evidence_snapshots/`.

`tests/conftest.py` ships an autouse fixture that monkey-patches
`_resolve_root` to anchor sidecars under the per-test `tmp_path`. These
tests assert that:

1. With the autouse fixture active, sidecar resolution from a bare
   `tmp_path/<leaf>` layout lands inside `tmp_path` (never the production
   tree).
2. The legitimate `tmp_path/data/<leaf>` layout still resolves through
   the `parent.parent` auto-detect branch (defence in depth).
3. Calling `write_persisted_snapshot` from a bare-tmp_path test does
   not change any production sidecar SHA-256.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import wave2_shadow_alpha_no_mutation_guard as guard


_REPO_ROOT = Path(__file__).resolve().parent.parent
_PROD_SIDECAR_DIR = _REPO_ROOT / "data" / "evidence_snapshots"


def _capture_prod_sidecar_shas() -> dict[str, str]:
    """Snapshot SHA-256 of every active production sidecar.

    Excludes the `_polluted_by_tests/` quarantine subtree.
    """
    if not _PROD_SIDECAR_DIR.is_dir():
        return {}
    out: dict[str, str] = {}
    for entry in _PROD_SIDECAR_DIR.iterdir():
        if entry.is_dir():
            continue
        if not entry.name.endswith(".snapshot.json"):
            continue
        out[entry.name] = hashlib.sha256(entry.read_bytes()).hexdigest()
    return out


def test_bare_tmp_path_sidecar_resolves_inside_tmp(tmp_path: Path) -> None:
    """A bare `tmp_path/<leaf>` layout must resolve its sidecar inside
    `tmp_path` and never under the real `data/evidence_snapshots/`.
    """
    bare = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    sidecar = guard.snapshot_sidecar_path(bare)

    assert str(sidecar.resolve()).startswith(str(tmp_path.resolve())), (
        f"bare-tmp_path sidecar resolved to {sidecar!s}; expected to "
        f"be under {tmp_path!s}. The autouse fixture in tests/conftest.py "
        f"is not active or does not cover this code path."
    )
    prod_data = (_REPO_ROOT / "data").resolve()
    assert not str(sidecar.resolve()).startswith(str(prod_data)), (
        f"bare-tmp_path sidecar resolved INTO production data tree at "
        f"{sidecar!s}; pollution containment is broken."
    )


def test_data_layout_sidecar_uses_grandparent(tmp_path: Path) -> None:
    """The `tmp_path/data/<leaf>` layout already triggers the
    `parent.parent` auto-detect branch; the autouse fixture must not
    regress that behaviour.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pred = data_dir / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    sidecar = guard.snapshot_sidecar_path(pred)

    expected = (
        tmp_path
        / "data"
        / "evidence_snapshots"
        / "wave2_shadow_alpha_axis2b_predictions.jsonl.snapshot.json"
    )
    assert sidecar.resolve() == expected.resolve()


def test_write_persisted_snapshot_does_not_touch_production(
    tmp_path: Path,
) -> None:
    """End-to-end: writing a sidecar from a bare-tmp_path layout must
    leave every active production sidecar SHA-256 unchanged.
    """
    before = _capture_prod_sidecar_shas()

    bare = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    bare.write_text("")  # empty JSONL is fine; snapshot_jsonl handles it

    payload = guard.write_persisted_snapshot(
        bare, producer="test_isolation", reason="regression_check"
    )
    written_sidecar = guard.snapshot_sidecar_path(bare)
    assert written_sidecar.exists()
    assert payload["producer"] == "test_isolation"

    after = _capture_prod_sidecar_shas()

    # Every sidecar that existed before the test must still have the
    # same SHA-256 after the test. New sidecars appearing in production
    # would also be a violation.
    diff = {
        name: (before.get(name), after.get(name))
        for name in set(before) | set(after)
        if before.get(name) != after.get(name)
    }
    assert diff == {}, (
        f"production sidecar(s) mutated by a test using bare tmp_path "
        f"layout; pollution containment is broken. Diff: {diff!r}"
    )


def test_explicit_root_argument_still_wins(tmp_path: Path) -> None:
    """An explicit `root=` argument must be honoured even when the
    autouse fixture is patching `_resolve_root`.
    """
    bare = tmp_path / "wave2_shadow_alpha_axis2b_predictions.jsonl"
    explicit_root = tmp_path / "alt_root"
    explicit_root.mkdir()

    sidecar = guard.snapshot_sidecar_path(bare, root=explicit_root)
    expected = (
        explicit_root
        / "data"
        / "evidence_snapshots"
        / "wave2_shadow_alpha_axis2b_predictions.jsonl.snapshot.json"
    )
    assert sidecar.resolve() == expected.resolve()
