from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict


class ReplayEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    channel: str
    data: Any


def iter_replay_events(path: str | Path) -> Iterator[ReplayEvent]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield ReplayEvent.model_validate(json.loads(line))
