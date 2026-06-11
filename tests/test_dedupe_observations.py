from __future__ import annotations

import json
from pathlib import Path

from dedupe_observations import dedupe_observations


def test_dedupe_observations_drops_conflicting_windows_by_default(tmp_path: Path) -> None:
    input_path = tmp_path / "observations.jsonl"
    output_path = tmp_path / "deduped.jsonl"
    _write_rows(
        input_path,
        [
            {"window_id": "w1", "resolution": "UP", "value": 1},
            {"window_id": "w2", "resolution": "DOWN", "value": 2},
            {"window_id": "w1", "resolution": "UP", "value": 3},
            {"window_id": "w2", "resolution": "UP", "value": 4},
            {"window_id": "w3", "value": 5},
        ],
    )

    stats = dedupe_observations(input_path, output_path)
    rows = _read_rows(output_path)

    assert rows == [
        {"window_id": "w1", "resolution": "UP", "value": 3},
        {"window_id": "w3", "value": 5},
    ]
    assert stats == {
        "total_rows": 5,
        "unique_windows": 3,
        "duplicates_removed": 2,
        "conflicting_resolutions": 1,
        "conflicting_windows_dropped": 1,
        "output_rows": 2,
    }


def test_dedupe_observations_can_keep_conflicts_when_requested(tmp_path: Path) -> None:
    input_path = tmp_path / "observations.jsonl"
    output_path = tmp_path / "deduped.jsonl"
    _write_rows(
        input_path,
        [
            {"window_id": "w1", "resolution": "UP", "value": 1},
            {"window_id": "w2", "resolution": "DOWN", "value": 2},
            {"window_id": "w2", "resolution": "UP", "value": 3},
        ],
    )

    stats = dedupe_observations(input_path, output_path, drop_conflicts=False)
    rows = _read_rows(output_path)

    assert rows == [
        {"window_id": "w1", "resolution": "UP", "value": 1},
        {"window_id": "w2", "resolution": "UP", "value": 3},
    ]
    assert stats == {
        "total_rows": 3,
        "unique_windows": 2,
        "duplicates_removed": 1,
        "conflicting_resolutions": 1,
        "conflicting_windows_dropped": 0,
        "output_rows": 2,
    }


def test_dedupe_observations_writes_conflict_report(tmp_path: Path) -> None:
    input_path = tmp_path / "observations.jsonl"
    output_path = tmp_path / "deduped.jsonl"
    conflicts_path = tmp_path / "conflicts.jsonl"
    _write_rows(
        input_path,
        [
            {"window_id": "w1", "resolution": "UP", "value": 1},
            {"window_id": "w1", "resolution": "DOWN", "value": 2},
            {"window_id": "w2", "resolution": "UP", "value": 3},
        ],
    )

    dedupe_observations(
        input_path,
        output_path,
        conflicts_output=conflicts_path,
    )

    assert _read_rows(conflicts_path) == [
        {"window_id": "w1", "row_count": 2, "resolutions": ["DOWN", "UP"]},
    ]


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _read_rows(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
