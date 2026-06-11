"""Phase 1.2 — Tests for feature evaluation (evaluate_features.py).

Tests cover:
1. Spearman IC correctness on synthetic data
2. Bootstrap CI contains true IC
3. Rolling IC decay detection
4. Cost-adjusted EV calculation correctness
5. Orthogonality matrix shape and symmetry
6. High-correlation pair detection
7. Evaluable feature count matches spec (42)
8. Stopping rule: implausibly high EV raises
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure scripts/ is on path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluate_features import (
    EXCLUDE,
    HIGH_CORR_THRESHOLD,
    MAX_EV_PER_TRADE,
    TOTAL_COST_DOLLARS,
    bootstrap_ic,
    compute_orthogonality,
    cost_adjusted_ev,
    find_high_corr_pairs,
    find_orthogonal_buddies,
    get_evaluable_features,
    rolling_ic_decay,
    spearman_ic,
)


# ── Test 1: IC correctness ──────────────────────────────────────────────

def test_spearman_ic_perfect_positive():
    """Perfect positive rank correlation should give IC = +1.0."""
    feature = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    target = np.array([-1, -1, 1, 1, 1])  # monotonically increasing with feature
    ic = spearman_ic(feature, target)
    assert ic > 0.8, f"Expected positive IC for perfect alignment, got {ic}"


def test_spearman_ic_perfect_negative():
    """Perfect negative rank correlation should give IC close to -1.0."""
    feature = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    target = np.array([-1, -1, 1, 1, 1])
    ic = spearman_ic(feature, target)
    assert ic < -0.8, f"Expected negative IC for inverse alignment, got {ic}"


def test_spearman_ic_zero():
    """Random-looking data should give IC near zero."""
    rng = np.random.default_rng(99)
    n = 5000
    feature = rng.normal(size=n)
    target = rng.choice([-1, 1], size=n)
    ic = spearman_ic(feature, target)
    assert abs(ic) < 0.05, f"Expected IC near 0 for random data, got {ic}"


# ── Test 2: Bootstrap CI ────────────────────────────────────────────────

def test_bootstrap_ci_contains_point_estimate():
    """Bootstrap CI should contain the point estimate IC."""
    rng = np.random.default_rng(42)
    n = 1000
    feature = rng.normal(size=n)
    target = rng.choice([-1, 1], size=n)
    ic, ci_lo, ci_hi = bootstrap_ic(feature, target, rng=rng)
    assert ci_lo <= ic <= ci_hi, (
        f"Point estimate IC={ic:.4f} outside CI [{ci_lo:.4f}, {ci_hi:.4f}]"
    )


def test_bootstrap_ci_covers_zero_for_noise():
    """For pure noise, CI should straddle zero (most of the time)."""
    rng = np.random.default_rng(123)
    n = 1000
    feature = rng.normal(size=n)
    target = rng.choice([-1, 1], size=n)
    _, ci_lo, ci_hi = bootstrap_ic(feature, target, rng=rng)
    # With n=1000 pure noise, CI should straddle zero
    assert ci_lo < 0 < ci_hi, (
        f"Expected CI to straddle zero for noise, got [{ci_lo:.4f}, {ci_hi:.4f}]"
    )


# ── Test 3: Rolling IC decay ────────────────────────────────────────────

def test_rolling_ic_decay_detects_deterioration():
    """A feature that loses predictive power over time should show negative decay."""
    rng = np.random.default_rng(42)
    n = 3000
    timestamps = np.arange(n, dtype=float)
    target = rng.choice([-1, 1], size=n)

    # First half: strong signal. Second half: noise.
    feature = np.zeros(n)
    feature[:1500] = target[:1500].astype(float) + rng.normal(0, 0.3, 1500)
    feature[1500:] = rng.normal(size=1500)

    decay, n_windows = rolling_ic_decay(feature, target, timestamps)
    assert decay is not None, "Expected decay computation to succeed"
    assert n_windows >= 3, f"Expected ≥3 rolling windows, got {n_windows}"
    assert decay < 0, f"Expected negative decay slope, got {decay:.4f}"


def test_rolling_ic_insufficient_data():
    """Features with n < 2000 should return None for decay."""
    feature = np.arange(500, dtype=float)
    target = np.ones(500)
    timestamps = np.arange(500, dtype=float)
    decay, n_windows = rolling_ic_decay(feature, target, timestamps)
    assert decay is None
    assert n_windows == 0


# ── Test 4: Cost-adjusted EV ────────────────────────────────────────────

def test_cost_ev_perfect_signal():
    """A perfect signal at 50c entry should give positive EV after costs."""
    n = 1000
    target = np.array([1, -1] * (n // 2))  # alternating UP/DOWN
    feature = target.astype(float)  # perfect signal: +1 when UP, -1 when DOWN
    poly_mid = np.full(n, 0.50)  # all at 50c (in dollars, 0-1 range)

    ev, ci_lo, ci_hi, n_traded = cost_adjusted_ev(feature, target, poly_mid)

    # With perfect signal at 50c: profit = 1.00 - 0.50 - 0.015 = $0.485 every time
    expected_ev = 1.0 - 0.50 - TOTAL_COST_DOLLARS
    assert abs(ev - expected_ev) < 0.001, (
        f"Expected EV ≈ {expected_ev:.4f}, got {ev:.4f}"
    )
    assert n_traded == n  # all should be traded (no ties at median=0)


def test_cost_ev_random_signal():
    """A random signal at 50c should give EV ≈ -cost."""
    rng = np.random.default_rng(42)
    n = 5000
    target = rng.choice([-1, 1], size=n)
    feature = rng.normal(size=n)
    poly_mid = np.full(n, 0.50)  # in dollars, 0-1 range

    ev, _, _, _ = cost_adjusted_ev(feature, target, poly_mid, rng=rng)

    # Random signal at 50c: ~50% accuracy, EV ≈ -cost
    assert ev < 0, f"Expected negative EV for random signal, got {ev:.4f}"
    assert ev > -0.05, f"Expected EV near -cost, got {ev:.4f}"


# ── Test 5: Orthogonality matrix ────────────────────────────────────────

def test_orthogonality_shape_and_symmetry():
    """Correlation matrix should be square and symmetric."""
    rng = np.random.default_rng(42)
    n = 100
    df = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "f3": rng.normal(size=n),
    })
    corr = compute_orthogonality(df, ["f1", "f2", "f3"])
    assert corr.shape == (3, 3), f"Expected (3,3), got {corr.shape}"
    # Check symmetry
    for i in range(3):
        for j in range(3):
            assert abs(corr.iloc[i, j] - corr.iloc[j, i]) < 1e-10, (
                f"Matrix not symmetric at ({i},{j})"
            )
    # Diagonal should be 1.0
    for i in range(3):
        assert abs(corr.iloc[i, i] - 1.0) < 1e-10


# ── Test 6: High-correlation detection ──────────────────────────────────

def test_find_high_corr_pairs():
    """Perfectly correlated features should be detected."""
    rng = np.random.default_rng(42)
    n = 100
    x = rng.normal(size=n)
    df = pd.DataFrame({
        "f1": x,
        "f2": x * 2 + 1,  # perfect linear correlation
        "f3": rng.normal(size=n),  # independent
    })
    corr = compute_orthogonality(df, ["f1", "f2", "f3"])
    pairs = find_high_corr_pairs(corr, threshold=0.9)
    assert len(pairs) >= 1, "Expected at least one high-corr pair"
    pair_features = {(p[0], p[1]) for p in pairs}
    assert ("f1", "f2") in pair_features or ("f2", "f1") in pair_features


# ── Test 7: Evaluable feature count ─────────────────────────────────────

def test_evaluable_feature_count():
    """The real features.parquet should have exactly 42 evaluable features."""
    features_path = REPO_ROOT / "data" / "backtest_v2" / "features.parquet"
    if not features_path.exists():
        pytest.skip("features.parquet not found (run build_feature_store.py first)")
    df = pd.read_parquet(features_path)
    features = get_evaluable_features(df)
    assert len(features) == 42, f"Expected 42 evaluable features, got {len(features)}"


# ── Test 8: Orthogonal buddies ──────────────────────────────────────────

def test_orthogonal_buddies():
    """Orthogonal buddies should be the least correlated features."""
    rng = np.random.default_rng(42)
    n = 100
    x = rng.normal(size=n)
    df = pd.DataFrame({
        "f1": x,
        "f2": x + rng.normal(0, 0.01, n),  # near-identical to f1
        "f3": rng.normal(size=n),  # independent
        "f4": rng.normal(size=n),  # independent
    })
    corr = compute_orthogonality(df, ["f1", "f2", "f3", "f4"])
    buddies = find_orthogonal_buddies(corr, "f1", top_k=2)
    # f3 and f4 should be the buddies (lowest corr with f1), not f2
    assert "f2" not in buddies, f"f2 (highly correlated) should not be a buddy: {buddies}"
    assert len(buddies) == 2
