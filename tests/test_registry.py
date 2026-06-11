"""Phase 0.2 unit tests — scripts/registry.py experiment registry.

Covers:
1. ``hash_input`` is stable (deterministic) for identical files.
2. ``hash_input`` differs for files with different contents.
3. ``hash_input`` returns ``missing`` for nonexistent paths.
4. ``register()`` writes a valid JSON manifest with the expected schema.
5. ``register()`` supports both list[str] and dict[str, str] inputs.
6. ``register()`` preserves the ``backfilled`` flag.
7. Streaming reads don't blow up on large (mocked) files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import registry  # noqa: E402


# ── hash_input ──────────────────────────────────────────────────────


def test_hash_input_is_stable(tmp_path):
    """Identical files must produce identical hashes."""
    p = tmp_path / "a.bin"
    p.write_bytes(b"hello world" * 1000)
    h1 = registry.hash_input(p)
    h2 = registry.hash_input(p)
    assert h1 == h2
    assert h1.startswith("sha256:")
    assert len(h1) == len("sha256:") + 64  # hex sha256 is 64 chars


def test_hash_input_detects_changes(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"version-1")
    h1 = registry.hash_input(p)
    p.write_bytes(b"version-2")
    h2 = registry.hash_input(p)
    assert h1 != h2


def test_hash_input_missing_file(tmp_path):
    missing = tmp_path / "does-not-exist"
    assert registry.hash_input(missing) == "missing"


def test_hash_input_directory(tmp_path):
    """A directory is not a file — must not crash, must return a sentinel."""
    d = tmp_path / "subdir"
    d.mkdir()
    result = registry.hash_input(d)
    assert result.startswith("not-a-file:")


def test_hash_input_streams_large_file(tmp_path):
    """Streaming avoids OOM on multi-GB inputs. Check with a 10 MB file."""
    p = tmp_path / "big.bin"
    chunk = b"x" * (1 << 20)  # 1 MB
    with open(p, "wb") as f:
        for _ in range(10):
            f.write(chunk)
    assert p.stat().st_size == 10 * (1 << 20)
    h = registry.hash_input(p)
    assert h.startswith("sha256:")


# ── register() ──────────────────────────────────────────────────────


def test_register_writes_manifest_with_list_inputs(tmp_path):
    result = tmp_path / "results" / "fake_result.md"
    result.parent.mkdir()
    result.write_text("# fake\n")

    input_a = tmp_path / "data" / "a.parquet"
    input_a.parent.mkdir()
    input_a.write_bytes(b"fake parquet a")
    input_b = tmp_path / "data" / "b.parquet"
    input_b.write_bytes(b"fake parquet b")

    script = tmp_path / "scripts" / "fake_script.py"
    script.parent.mkdir()
    script.write_text("# fake script\n")

    reg_dir = tmp_path / "registry"
    manifest_path = registry.register(
        result_path=str(result),
        inputs=[str(input_a), str(input_b)],
        script=str(script),
        config={"knob": 42},
        registry_dir=reg_dir,
    )
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text())

    assert data["result_file"] == str(result)
    assert data["script"] == str(script)
    assert data["registry_version"] == registry.REGISTRY_VERSION
    assert data["backfilled"] is False
    assert data["config"] == {"knob": 42}
    assert str(input_a) in data["inputs"]
    assert str(input_b) in data["inputs"]
    assert data["inputs"][str(input_a)].startswith("sha256:")
    assert data["inputs"][str(input_b)].startswith("sha256:")
    # Different file contents → different hashes
    assert data["inputs"][str(input_a)] != data["inputs"][str(input_b)]
    assert "generated_at" in data
    assert data["generated_at"].endswith("Z")  # ISO UTC


def test_register_writes_manifest_with_dict_inputs(tmp_path):
    result = tmp_path / "results" / "fake_result.md"
    result.parent.mkdir()
    result.write_text("# fake\n")

    input_a = tmp_path / "data" / "a.parquet"
    input_a.parent.mkdir()
    input_a.write_bytes(b"fake parquet a")

    script = tmp_path / "scripts" / "fake_script.py"
    script.parent.mkdir()
    script.write_text("# fake\n")

    reg_dir = tmp_path / "registry"
    manifest_path = registry.register(
        result_path=str(result),
        inputs={"poly_fills": str(input_a)},
        script=str(script),
        registry_dir=reg_dir,
    )
    data = json.loads(manifest_path.read_text())
    assert "poly_fills" in data["inputs"]
    assert data["inputs"]["poly_fills"].startswith("sha256:")


def test_register_backfill_flag(tmp_path):
    result = tmp_path / "results" / "old_result.md"
    result.parent.mkdir()
    result.write_text("# old\n")
    script = tmp_path / "scripts" / "old_script.py"
    script.parent.mkdir()
    script.write_text("# old\n")

    reg_dir = tmp_path / "registry"
    manifest_path = registry.register(
        result_path=str(result),
        inputs=[],
        script=str(script),
        backfilled=True,
        registry_dir=reg_dir,
    )
    data = json.loads(manifest_path.read_text())
    assert data["backfilled"] is True


def test_register_missing_input_recorded_as_missing(tmp_path):
    """If an input file doesn't exist, the manifest records ``missing``."""
    result = tmp_path / "r.md"
    result.write_text("r")
    script = tmp_path / "s.py"
    script.write_text("s")
    fake_input = tmp_path / "does-not-exist.parquet"

    reg_dir = tmp_path / "registry"
    manifest_path = registry.register(
        result_path=str(result),
        inputs=[str(fake_input)],
        script=str(script),
        registry_dir=reg_dir,
    )
    data = json.loads(manifest_path.read_text())
    assert data["inputs"][str(fake_input)] == "missing"


def test_manifest_filename_is_stable_shape():
    """Filename derivation must yield a predictable shape (used by backfill script)."""
    name = registry._manifest_filename("results/phase5_data_extension.md")
    assert name.startswith("phase5_data_extension_")
    assert name.endswith(".json")
    # Expected structure: <stem>_YYYYMMDDTHHMMSSZ.json
    parts = name.removesuffix(".json").split("_")
    stamp = parts[-1]
    assert len(stamp) == len("20260415T214200Z")
    assert stamp.endswith("Z")
    assert "T" in stamp


def test_parse_config_arg_json_parsing():
    out = registry._parse_config_arg(
        ["knob=42", 'name="alpha"', "list=[1,2,3]", "flag=true", "bare_string=hello"]
    )
    assert out["knob"] == 42
    assert out["name"] == "alpha"
    assert out["list"] == [1, 2, 3]
    assert out["flag"] is True
    # Non-JSON falls back to string
    assert out["bare_string"] == "hello"


def test_parse_config_arg_rejects_missing_equals():
    with pytest.raises(SystemExit):
        registry._parse_config_arg(["no_equals_here"])


def test_git_sha_returns_tuple():
    """Should return (sha, dirty) tuple even if git isn't available."""
    sha, dirty = registry._git_sha()
    assert isinstance(sha, str)
    assert isinstance(dirty, bool)
