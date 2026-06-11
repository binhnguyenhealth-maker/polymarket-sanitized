"""Adaptive voter weight manager for CandleSniper ensemble.

Tracks per-voter directional accuracy on a rolling window and
dynamically adjusts weights. Gated behind ADAPTIVE_WEIGHTS_ENABLED
environment variable (defaults to False).

Ported from Ketmani WeightManager pattern:
  - Auto-disable: WR < 30% over 30 trades -> weight = 0.0
  - Cut:          WR < 40% over 20 trades -> weight *= 0.5
  - Boost:        WR > 55% over 20 trades -> weight *= 1.2
  - Renormalize:  All weights sum to 1.0 after adjustments
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

# Direction-neutral voters: they do not predict UP vs DOWN directly.
# They are "correct" whenever the trade wins, regardless of score sign.
DIRECTION_NEUTRAL_VOTERS = frozenset({
    "autocorr",
    "hurst",
    "entropy",
    "poly_activity",
    "vpin",
    "spread_velocity",
    "deribit_dvol",
    "liq_proximity",
    "mempool",
})

# Minimum trades for any adjustment (prevents noise on tiny samples)
MIN_TRADES_FOR_CUT = 20
MIN_TRADES_FOR_DISABLE = 30

# Thresholds
WR_DISABLE_THRESHOLD = 0.30
WR_CUT_THRESHOLD = 0.40
WR_BOOST_THRESHOLD = 0.55

# Multipliers
CUT_MULTIPLIER = 0.5
BOOST_MULTIPLIER = 1.2

# Rolling window size
ROLLING_WINDOW = 30


def adaptive_weights_enabled() -> bool:
    """Check if adaptive weights feature flag is on."""
    return os.environ.get("ADAPTIVE_WEIGHTS_ENABLED", "").lower() in ("1", "true", "yes")


@dataclass
class VoterStats:
    """Per-voter accuracy tracking."""
    name: str
    total_votes: int = 0
    votes_correct: int = 0
    last_30_results: list[bool] = field(default_factory=list)
    is_enabled: bool = True

    @property
    def win_rate(self) -> float:
        if self.total_votes == 0:
            return 0.0
        return self.votes_correct / self.total_votes

    @property
    def recent_win_rate(self) -> float:
        recent = self.last_30_results[-ROLLING_WINDOW:]
        if not recent:
            return 0.0
        return sum(recent) / len(recent)

    def record_outcome(self, correct: bool) -> None:
        self.total_votes += 1
        if correct:
            self.votes_correct += 1
        self.last_30_results.append(correct)
        # Keep window bounded — trim immediately at 30, not at 60
        if len(self.last_30_results) > ROLLING_WINDOW:
            self.last_30_results = self.last_30_results[-ROLLING_WINDOW:]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "total_votes": self.total_votes,
            "votes_correct": self.votes_correct,
            "last_30_results": self.last_30_results[-ROLLING_WINDOW:],
            "is_enabled": self.is_enabled,
        }

    @classmethod
    def from_dict(cls, d: dict) -> VoterStats:
        return cls(
            name=d["name"],
            total_votes=d.get("total_votes", 0),
            votes_correct=d.get("votes_correct", 0),
            last_30_results=d.get("last_30_results", []),
            is_enabled=d.get("is_enabled", True),
        )


class VoterWeightManager:
    """Adaptive voter weight manager.

    Tracks per-voter directional accuracy and adjusts weights:
    - Auto-disable: WR < 30% over 30 trades -> weight = 0.0
    - Cut: WR < 40% over 20 trades -> weight *= 0.5
    - Boost: WR > 55% over 20 trades -> weight *= 1.2
    - Renormalize: All weights sum to 1.0 after adjustments
    """

    def __init__(self) -> None:
        self._stats: dict[str, VoterStats] = {}
        # Pending votes keyed by slug: {slug: {voter_name: (score, direction)}}
        self._pending_votes: dict[str, dict[str, tuple[float, str]]] = {}
        self._resolutions_since_save: int = 0

    def _ensure_voter(self, name: str) -> VoterStats:
        if name not in self._stats:
            self._stats[name] = VoterStats(name=name)
        return self._stats[name]

    def register_votes_for_slug(
        self, slug: str, votes: dict[str, tuple[float, str]]
    ) -> None:
        """Store voter scores for a slug so we can check them at resolution.

        Args:
            slug: Trade slug identifier.
            votes: {voter_name: (score, trade_direction)}
                   e.g. {"momentum": (0.85, "BUY_YES"), "range_position": (0.6, "BUY_YES")}
        """
        self._pending_votes[slug] = dict(votes)

    def register_outcome(
        self, slug: str, resolution: str,
        votes: dict[str, tuple[float, str]] | None = None,
    ) -> None:
        """After a trade resolves (UP/DOWN), update voter stats.

        Args:
            slug: Trade slug to look up pending votes.
            resolution: "UP" or "DOWN".
            votes: Optional override; if None, uses stored pending votes for slug.
        """
        if resolution not in ("UP", "DOWN"):
            return

        if votes is None:
            votes = self._pending_votes.pop(slug, None)
        else:
            self._pending_votes.pop(slug, None)

        if not votes:
            return

        for voter_name, (score, direction) in votes.items():
            stats = self._ensure_voter(voter_name)

            if voter_name in DIRECTION_NEUTRAL_VOTERS:
                trade_won = _direction_matches_resolution(direction, resolution)
                correct = trade_won
            else:
                # Directional voter: positive score + direction matching resolution
                correct = (score > 0) and _direction_matches_resolution(
                    direction, resolution
                )

            stats.record_outcome(correct)

        self._resolutions_since_save += 1

    def get_dynamic_weights(self, base_weights: dict[str, float]) -> dict[str, float]:
        """Return adjusted weights based on rolling performance.

        Args:
            base_weights: Static weights from CandleSniperConfig.

        Returns:
            Adjusted weights, renormalized to sum to 1.0.
        """
        adjusted = dict(base_weights)

        for name, stats in self._stats.items():
            if name not in adjusted:
                continue
            recent = stats.last_30_results

            # Auto-disable: WR < 30% over 30 trades
            if len(recent) >= MIN_TRADES_FOR_DISABLE:
                wr_30 = sum(recent[-ROLLING_WINDOW:]) / min(len(recent), ROLLING_WINDOW)
                if wr_30 < WR_DISABLE_THRESHOLD:
                    adjusted[name] = 0.0
                    stats.is_enabled = False
                    continue

            # Performance scaling on 20-trade window
            if len(recent) >= MIN_TRADES_FOR_CUT:
                wr_20 = sum(recent[-MIN_TRADES_FOR_CUT:]) / MIN_TRADES_FOR_CUT
                if wr_20 > WR_BOOST_THRESHOLD:
                    adjusted[name] *= BOOST_MULTIPLIER
                elif wr_20 < WR_CUT_THRESHOLD:
                    adjusted[name] *= CUT_MULTIPLIER

        # Renormalize to sum = 1.0
        total = sum(adjusted.values())
        if total > 0:
            for k in adjusted:
                adjusted[k] /= total

        return adjusted

    @property
    def should_save(self) -> bool:
        """True if enough resolutions have occurred to warrant a save."""
        return self._resolutions_since_save >= 10

    def mark_saved(self) -> None:
        self._resolutions_since_save = 0

    def save_state(self, path: Path) -> None:
        """Persist stats to JSON for restart recovery."""
        data = {
            "voters": {name: s.to_dict() for name, s in self._stats.items()},
            "pending_slugs": len(self._pending_votes),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.rename(path)
        self.mark_saved()

    def load_state(self, path: Path) -> None:
        """Load stats from JSON."""
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return
        voters = data.get("voters", {})
        for name, vdata in voters.items():
            self._stats[name] = VoterStats.from_dict(vdata)

    def get_summary(self) -> dict[str, dict]:
        """Return voter stats for dashboard display."""
        result = {}
        for name, stats in sorted(self._stats.items()):
            recent = stats.last_30_results[-ROLLING_WINDOW:]
            result[name] = {
                "total_votes": stats.total_votes,
                "votes_correct": stats.votes_correct,
                "win_rate": round(stats.win_rate, 4),
                "recent_win_rate": round(
                    sum(recent) / len(recent) if recent else 0.0, 4
                ),
                "recent_sample": len(recent),
                "is_enabled": stats.is_enabled,
            }
        return result


def _direction_matches_resolution(direction: str, resolution: str) -> bool:
    """Check if a trade direction agrees with the resolution."""
    if resolution == "UP":
        return direction == "BUY_YES"
    elif resolution == "DOWN":
        return direction == "BUY_NO"
    return False
