"""Tests for the OCA A/B assignment helper.

The helper is used by ``PaperTradingEngine.on_discovery`` to gate whether
a given window slug enters the OCA treatment arm or the taker control arm
under a randomized A/B trial configuration.
"""
from __future__ import annotations

from polybot.research.paper_trading_engine import _oca_ab_assignment


def test_ab_at_100_always_treatment() -> None:
    """Default behavior: ab_pct=100 means every slug is in OCA arm."""
    for slug in ("btc-updown-5m-1", "eth-updown-5m-2", "sol-updown-15m-3"):
        assert _oca_ab_assignment(slug, 100.0) is True
    # Boundary: slightly above 100 still treats everyone
    assert _oca_ab_assignment("any-slug", 100.1) is True


def test_ab_at_0_never_treatment() -> None:
    """ab_pct=0 means every slug is in control arm (pure taker)."""
    for slug in ("btc-updown-5m-1", "eth-updown-5m-2", "sol-updown-15m-3"):
        assert _oca_ab_assignment(slug, 0.0) is False
    assert _oca_ab_assignment("any-slug", -0.1) is False


def test_ab_is_deterministic_per_slug() -> None:
    """Same (slug, ab_pct) always returns the same assignment — critical for
    all lanes to agree on the treatment arm and for audits to reproduce."""
    slug = "btc-updown-5m-1776360600"
    for pct in (25.0, 33.3, 50.0, 75.0):
        a = _oca_ab_assignment(slug, pct)
        b = _oca_ab_assignment(slug, pct)
        c = _oca_ab_assignment(slug, pct)
        assert a == b == c, f"non-deterministic at ab_pct={pct}"


def test_ab_approximates_target_percentage() -> None:
    """Across many slugs, treatment arm share approximates ab_pct.

    We use the real slug format so the distribution looks like production.
    Tolerance is generous (±3 percentage points) since md5 hash buckets
    aren't perfectly uniform on small samples.
    """
    assets = ["btc", "eth", "sol", "bnb", "doge", "xrp"]
    durations = [5, 15, 60]
    slugs = [
        f"{asset}-updown-{dm}m-{ts}"
        for asset in assets
        for dm in durations
        for ts in range(1_776_000_000, 1_776_090_000, 300)  # 300 windows
    ]
    # ~5400 slugs
    for target in (25.0, 50.0, 75.0):
        in_treatment = sum(1 for s in slugs if _oca_ab_assignment(s, target))
        actual_pct = in_treatment / len(slugs) * 100
        assert abs(actual_pct - target) < 3.0, (
            f"target={target}, actual={actual_pct:.2f}, n={len(slugs)}"
        )


def test_ab_independent_of_ab_pct_monotonic() -> None:
    """A slug in treatment at ab_pct=X must also be in treatment at ab_pct=Y for Y>X.

    This is important for interpretability: raising the treatment fraction
    should never kick a slug OUT of treatment. Enables safe fraction tuning.
    """
    slugs = [
        f"asset-updown-5m-{ts}" for ts in range(1_776_000_000, 1_776_003_000, 300)
    ]
    for slug in slugs:
        # Find the lowest ab_pct at which this slug is in treatment.
        # Monotonicity: if in treatment at pct=P, should also be at pct=P+epsilon.
        pcts = [10.0, 25.0, 50.0, 75.0, 90.0, 100.0]
        assignments = [_oca_ab_assignment(slug, p) for p in pcts]
        # Assignments should be non-decreasing (False→True allowed, True→False not)
        for i in range(1, len(assignments)):
            if assignments[i - 1] is True:
                assert assignments[i] is True, (
                    f"slug={slug}: non-monotonic at {pcts[i - 1]}→{pcts[i]}: "
                    f"{assignments[i - 1]}→{assignments[i]}"
                )
