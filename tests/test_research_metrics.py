import numpy as np
import pandas as pd
import pytest
from polybot.metrics.research import ResearchMetrics, MetricResult


def _toy_trades(n=200, seed=42, pnl_mean=0.05, pnl_sd=0.5, ic=0.1):
    """Build a DataFrame that satisfies the canonical schema."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    # Add controlled correlation between signal and pnl
    noise = rng.normal(size=n) * pnl_sd
    pnl = pnl_mean + ic * signal * pnl_sd + noise * np.sqrt(1 - ic**2)
    return pd.DataFrame({
        "ts": np.arange(n) * 60_000,
        "asset": ["btc"] * n,
        "duration_minutes": [5] * n,
        "side": ["BUY_YES"] * n,
        "size_shares": [10.0] * n,
        "mid_at_decision": [0.5] * n,
        "fill_price": [0.5] * n,
        "fill_ts": np.arange(n) * 60_000,
        "size_filled": [10.0] * n,
        "fee": [0.05] * n,
        "gross_pnl": pnl + 0.05,
        "pnl_usd": pnl,
        "mid_after_30s": [0.50] * n,
        "mid_at_close": [0.52] * n,
        "signal_strength": signal,
        "hour_of_day": (np.arange(n) % 24).astype(int),
        "vol_regime": ["med"] * n,
    })


def test_schema_missing_column_raises():
    df = _toy_trades().drop(columns=["signal_strength"])
    with pytest.raises(ValueError, match="missing required column"):
        ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=1)


def test_expectancy_matches_mean():
    df = _toy_trades(n=500, pnl_mean=0.08)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    r = rm.expectancy()
    assert isinstance(r, MetricResult)
    assert abs(r.value - df["pnl_usd"].mean()) < 1e-9
    assert r.ci95[0] < r.value < r.ci95[1]
    assert r.n == 500


def test_cost_adjusted_matches_net_minus_gross():
    df = _toy_trades(n=300)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    r = rm.cost_adjusted_expectancy()
    # gross - fee = pnl_usd, so cost-adjusted EV = mean(pnl_usd) here
    assert abs(r.value - df["pnl_usd"].mean()) < 1e-9


def test_pearson_ic_detects_signal():
    df = _toy_trades(n=1000, ic=0.15, seed=1)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    r = rm.pearson_ic()
    assert r.value > 0.05
    assert r.ci95[0] > 0  # CI excludes zero for this signal strength


def test_pearson_ic_no_signal():
    df = _toy_trades(n=1000, ic=0.0, seed=2)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    r = rm.pearson_ic()
    # With ic=0, CI should cross zero
    assert r.ci95[0] < 0 < r.ci95[1]


def test_rank_ic_robust_to_outlier():
    df = _toy_trades(n=500, ic=0.0, seed=3)
    # inject one huge outlier that inflates Pearson IC
    df.loc[0, "pnl_usd"] = 100.0
    df.loc[0, "signal_strength"] = 10.0
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    pic = rm.pearson_ic().value
    ric = rm.rank_ic().value
    # Pearson gets inflated by the outlier; rank IC stays near zero
    assert abs(pic) > abs(ric) + 0.02


def test_sharpe_sortino_relationship():
    df = _toy_trades(n=300, pnl_mean=0.05, pnl_sd=0.3)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=3)
    sh = rm.sharpe_ratio().value
    so = rm.sortino_ratio().value
    # Sortino >= Sharpe for roughly symmetric positive-mean returns
    assert so >= sh - 0.1


def test_deflated_sharpe_penalizes_multiple_trials():
    df = _toy_trades(n=500, pnl_mean=0.03, pnl_sd=0.4, seed=7)
    rm_1trial = ResearchMetrics(df, n_trials=1, trial_sr_var=0.1, days_covered=5)
    rm_100trials = ResearchMetrics(df, n_trials=100, trial_sr_var=0.1, days_covered=5)
    dsr_1 = rm_1trial.deflated_sharpe().value
    dsr_100 = rm_100trials.deflated_sharpe().value
    assert dsr_1 > dsr_100  # more trials = more skepticism


def test_profit_factor_positive_strategy():
    df = _toy_trades(n=500, pnl_mean=0.10, pnl_sd=0.4, seed=11)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    pf = rm.profit_factor().value
    assert pf > 1.0


def test_drawdown_stats_nonpositive():
    df = _toy_trades(n=500, pnl_mean=-0.05, seed=13)  # losing strategy
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    dd = rm.drawdown_stats()
    assert dd.value <= 0  # max_drawdown is non-positive


def test_rolling_expectancy_detects_decay():
    n = 400
    rng = np.random.default_rng(17)
    signal = rng.normal(size=n)
    # First half mean +0.2, second half mean -0.2 (clear decay)
    pnl = np.concatenate([rng.normal(0.2, 0.3, n//2), rng.normal(-0.2, 0.3, n//2)])
    df = pd.DataFrame({
        "ts": np.arange(n) * 60_000,
        "asset": ["btc"]*n, "duration_minutes":[5]*n, "side":["BUY_YES"]*n,
        "size_shares":[10.0]*n, "mid_at_decision":[0.5]*n, "fill_price":[0.5]*n,
        "fill_ts": np.arange(n)*60_000, "size_filled":[10.0]*n, "fee":[0.05]*n,
        "gross_pnl": pnl+0.05, "pnl_usd": pnl,
        "mid_after_30s":[0.5]*n, "mid_at_close":[0.52]*n,
        "signal_strength": signal,
        "hour_of_day": (np.arange(n)%24).astype(int), "vol_regime":["med"]*n,
    })
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=4)
    buckets = rm.rolling_expectancy(bucket_size=100)
    assert len(buckets.extra["per_bucket"]) == 4
    assert buckets.extra["per_bucket"][0] > buckets.extra["per_bucket"][3]


def test_red_flags_fires_on_wr_ev_contradiction():
    n = 200
    rng = np.random.default_rng(19)
    # 60% WR but negative EV — classic win-rate-trap
    wins = rng.uniform(0.1, 0.2, int(n*0.6))
    losses = -rng.uniform(1.0, 2.0, n - len(wins))
    pnl = np.concatenate([wins, losses])
    rng.shuffle(pnl)
    df = pd.DataFrame({
        "ts": np.arange(n) * 60_000,
        "asset": ["btc"]*n, "duration_minutes":[5]*n, "side":["BUY_YES"]*n,
        "size_shares":[10.0]*n, "mid_at_decision":[0.5]*n, "fill_price":[0.5]*n,
        "fill_ts": np.arange(n)*60_000, "size_filled":[10.0]*n, "fee":[0.05]*n,
        "gross_pnl": pnl+0.05, "pnl_usd": pnl,
        "mid_after_30s":[0.5]*n, "mid_at_close":[0.52]*n,
        "signal_strength": rng.normal(size=n),
        "hour_of_day": (np.arange(n)%24).astype(int), "vol_regime":["med"]*n,
    })
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    flags = rm.red_flags()
    assert any("WR > 50% but EV < 0" in f for f in flags)


# ---------------------------------------------------------------------
# Regression tests added 2026-04-19 for Codex T3 audit fixes
# (bogus p-value claim, NaN handling, adverse-selection sign/message,
# coverage gaps on individual flags).
# ---------------------------------------------------------------------


def _df_with_regimes(n_per_regime, regime_names, pnl_means, pnl_sd=0.1, seed=0):
    """Build a trades DataFrame with multiple named regimes.

    One regime can be given a much higher mean to trigger the
    best-regime multiple-testing flag; the rest share a common mean.
    """
    rng = np.random.default_rng(seed)
    blocks = []
    total = sum(n_per_regime)
    offset = 0
    for name, k, mu in zip(regime_names, n_per_regime, pnl_means):
        pnl = rng.normal(mu, pnl_sd, k)
        sig = rng.normal(size=k)
        blocks.append(pd.DataFrame({
            "ts": (np.arange(k) + offset) * 60_000,
            "asset": ["btc"] * k,
            "duration_minutes": [5] * k,
            "side": ["BUY_YES"] * k,
            "size_shares": [10.0] * k,
            "mid_at_decision": [0.5] * k,
            "fill_price": [0.5] * k,
            "fill_ts": (np.arange(k) + offset) * 60_000,
            "size_filled": [10.0] * k,
            "fee": [0.05] * k,
            "gross_pnl": pnl + 0.05,
            "pnl_usd": pnl,
            "mid_after_30s": [0.5] * k,
            "mid_at_close": [0.52] * k,
            "signal_strength": sig,
            "hour_of_day": ((np.arange(k) + offset) % 24).astype(int),
            "vol_regime": [name] * k,
        }))
        offset += k
    df = pd.concat(blocks, ignore_index=True)
    assert len(df) == total
    return df


# -------- Fix 1: best-regime p-value branch --------


def test_red_flags_best_regime_fires_bonferroni_p_significant():
    """An outlier regime with a clearly significant mean should fire
    the Bonferroni-corrected p<0.05 branch (>10 regimes tested)."""
    # 11 regimes, 10 centered at 0, 1 centered at +1.0 with tight sd
    # so Bonferroni-corrected p is << 0.05.
    names = [f"r{i}" for i in range(11)]
    ns = [50] * 11
    means = [0.0] * 10 + [1.0]
    df = _df_with_regimes(ns, names, means, pnl_sd=0.1, seed=101)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    flags = rm.red_flags()
    matching = [f for f in flags if "Best-regime Bonferroni p < 0.05" in f]
    assert matching, f"expected Bonferroni flag; got: {flags}"
    msg = matching[0]
    # Message reports the actual stats
    assert "n_regimes=11" in msg
    assert "bonf_p=" in msg
    assert "best='r10'" in msg


def test_red_flags_best_regime_does_not_fire_when_not_significant():
    """11 regimes with noisy means but no true effect → corrected
    p should not clear 0.05; no Bonferroni flag fires."""
    names = [f"r{i}" for i in range(11)]
    ns = [40] * 11
    # All regimes same mean; only sampling noise distinguishes them.
    means = [0.0] * 11
    df = _df_with_regimes(ns, names, means, pnl_sd=0.3, seed=202)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    flags = rm.red_flags()
    assert not any("Best-regime Bonferroni" in f for f in flags)
    # And the buggy wording is never emitted anymore.
    assert not any("Best-regime p < 0.05" in f for f in flags)


def test_red_flags_best_regime_skipped_when_n_regimes_le_10():
    """Fewer than 11 regimes → no Bonferroni flag regardless of stats."""
    names = [f"r{i}" for i in range(5)]
    ns = [100] * 5
    means = [0.0, 0.0, 0.0, 0.0, 1.0]  # strong outlier, but only 5 regimes
    df = _df_with_regimes(ns, names, means, pnl_sd=0.1, seed=303)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=5)
    flags = rm.red_flags()
    assert not any("Best-regime" in f for f in flags)


# -------- Fix 2: NaN handling / insufficient-data short-circuit --------


def test_red_flags_all_nan_pnl_returns_insufficient_data():
    """All-NaN pnl → single insufficient-data flag, no adverse-selection
    or DSR noise flags."""
    df = _toy_trades(n=200)
    df["pnl_usd"] = np.nan
    df["gross_pnl"] = np.nan
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    # Capture warnings to ensure no RuntimeWarning surfaces.
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as w:
        _warnings.simplefilter("always")
        flags = rm.red_flags()
    runtime_warnings = [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert not runtime_warnings, (
        f"unexpected RuntimeWarning(s): {[str(x.message) for x in runtime_warnings]}"
    )
    assert len(flags) == 1
    assert "insufficient data" in flags[0]
    assert "n_effective=0" in flags[0]
    # Pathological behaviors we want to NOT see (per Codex §2):
    assert not any("Adverse selection" in f for f in flags)
    assert not any("DSR" in f for f in flags)


def test_red_flags_all_nan_signal_does_not_fire_dsr_or_advsel():
    """All-NaN signal but valid pnl → DSR / adverse-selection must not
    fire from contaminated correlations on a degenerate signal column."""
    df = _toy_trades(n=200, pnl_mean=0.05, pnl_sd=0.3, seed=404)
    df["signal_strength"] = np.nan
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as w:
        _warnings.simplefilter("always")
        flags = rm.red_flags()
    runtime_warnings = [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert not runtime_warnings, (
        f"unexpected RuntimeWarning(s): {[str(x.message) for x in runtime_warnings]}"
    )
    # Pearson/Rank IC are NaN on all-NaN signal, so IC-based flags skip.
    assert not any("IC > 0.05 but PnL < 0" in f for f in flags)
    assert not any("Rank IC < 0.02" in f for f in flags)
    assert not any("Pearson IC high, Rank IC low" in f for f in flags)


def test_red_flags_tiny_effective_n_emits_insufficient_sample():
    """Mixed NaN leaving effective n < 10 → insufficient-data flag only;
    no DSR / adverse-selection flags even if surviving rows look extreme."""
    df = _toy_trades(n=200, pnl_mean=0.05, pnl_sd=0.3, seed=505)
    # Keep only 5 non-NaN rows, all strong wins (would look like a bug).
    keep = 5
    df.loc[keep:, "pnl_usd"] = np.nan
    df.loc[:keep - 1, "pnl_usd"] = [0.5, 0.5, 0.5, 0.5, 0.5]
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as w:
        _warnings.simplefilter("always")
        flags = rm.red_flags()
    runtime_warnings = [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert not runtime_warnings, (
        f"unexpected RuntimeWarning(s): {[str(x.message) for x in runtime_warnings]}"
    )
    assert len(flags) == 1
    assert "insufficient data" in flags[0]
    assert "n_effective=5" in flags[0]
    assert not any("DSR" in f for f in flags)
    assert not any("Adverse selection" in f for f in flags)
    assert not any("Accuracy > 97%" in f for f in flags)


def test_red_flags_mixed_nan_above_threshold_evaluates_cleanly():
    """Above-threshold effective n → flags evaluate normally on the
    NaN-filtered subset and downstream metrics don't see NaN rows."""
    df = _toy_trades(n=200, pnl_mean=-0.20, pnl_sd=0.1, seed=606)
    # Make the first 50 rows NaN; remaining 150 define the "real" sample.
    df.loc[:49, "pnl_usd"] = np.nan
    df.loc[:49, "gross_pnl"] = np.nan
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as w:
        _warnings.simplefilter("always")
        flags = rm.red_flags()
    runtime_warnings = [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert not runtime_warnings
    # n_effective=150, well above threshold: no insufficient-data flag.
    assert not any("insufficient data" in f for f in flags)


# -------- Fix 3: adverse-selection sign/message --------


def test_red_flags_adverse_selection_message_matches_sign_convention():
    """Adverse selection should fire when mid_after_30s - fill is
    negative by >0.5c; the message must reflect that sign convention."""
    n = 200
    rng = np.random.default_rng(707)
    df = _toy_trades(n=n, seed=707)
    # Create genuine adverse selection: mid drops 1c after every fill.
    df["fill_price"] = 0.50
    df["mid_after_30s"] = 0.49  # delta = -0.01 (1c adverse)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    flags = rm.red_flags()
    advsel_flags = [f for f in flags if "Adverse selection" in f]
    assert advsel_flags, f"expected adverse-selection flag; got: {flags}"
    msg = advsel_flags[0]
    # Message must clearly label the sign and magnitude without the
    # old misleading "> 0.5c" wording on a negative-valued trigger.
    assert "Adverse selection >0.5c against fill" in msg
    assert "mid_after_30s - fill" in msg
    assert "picked off" in msg


def test_red_flags_adverse_selection_does_not_fire_on_favorable_fill():
    """When mid moves favorably after fills, adverse-selection must
    NOT fire (sign convention: positive = favorable)."""
    df = _toy_trades(n=200, seed=808)
    df["fill_price"] = 0.50
    df["mid_after_30s"] = 0.51  # delta = +0.01 (favorable)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    flags = rm.red_flags()
    assert not any("Adverse selection" in f for f in flags)


# -------- Per-flag coverage gaps flagged by Codex --------


def test_red_flags_fires_on_ic_positive_but_pnl_negative():
    """IC > 0.05 with EV < 0 → execution/cost flag."""
    n = 400
    rng = np.random.default_rng(909)
    signal = rng.normal(size=n)
    # Strong positive correlation between signal and pnl, but offset
    # so overall EV is negative (execution/cost burden).
    pnl = 0.3 * signal - 0.20
    df = pd.DataFrame({
        "ts": np.arange(n) * 60_000,
        "asset": ["btc"] * n, "duration_minutes": [5] * n,
        "side": ["BUY_YES"] * n, "size_shares": [10.0] * n,
        "mid_at_decision": [0.5] * n, "fill_price": [0.5] * n,
        "fill_ts": np.arange(n) * 60_000, "size_filled": [10.0] * n,
        "fee": [0.05] * n, "gross_pnl": pnl + 0.05, "pnl_usd": pnl,
        "mid_after_30s": [0.5] * n, "mid_at_close": [0.52] * n,
        "signal_strength": signal,
        "hour_of_day": (np.arange(n) % 24).astype(int),
        "vol_regime": ["med"] * n,
    })
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    flags = rm.red_flags()
    assert any("IC > 0.05 but PnL < 0" in f for f in flags)


def test_red_flags_fires_on_rank_ic_too_low():
    """With a deliberately unranked signal, Rank IC < 0.02 must fire."""
    n = 500
    # Seed 3030 gives |rank_ic| ~ 0.012 — well under the 0.02 tripwire.
    rng = np.random.default_rng(3030)
    signal = rng.normal(size=n)
    pnl = rng.normal(0.0, 0.3, n)  # no relationship at all
    df = pd.DataFrame({
        "ts": np.arange(n) * 60_000,
        "asset": ["btc"] * n, "duration_minutes": [5] * n,
        "side": ["BUY_YES"] * n, "size_shares": [10.0] * n,
        "mid_at_decision": [0.5] * n, "fill_price": [0.5] * n,
        "fill_ts": np.arange(n) * 60_000, "size_filled": [10.0] * n,
        "fee": [0.05] * n, "gross_pnl": pnl + 0.05, "pnl_usd": pnl,
        "mid_after_30s": [0.5] * n, "mid_at_close": [0.52] * n,
        "signal_strength": signal,
        "hour_of_day": (np.arange(n) % 24).astype(int),
        "vol_regime": ["med"] * n,
    })
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    flags = rm.red_flags()
    assert any("Rank IC < 0.02" in f for f in flags)


def test_red_flags_fires_on_ins_oos_sharpe_gap():
    """Caller-supplied IS>2, OOS<1 → overfit flag."""
    df = _toy_trades(n=200, pnl_mean=0.01, pnl_sd=0.3, seed=1111)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=2)
    flags = rm.red_flags(ins_sharpe=2.5, oos_sharpe=0.5)
    assert any("In-sample Sharpe > 2, OOS Sharpe < 1" in f for f in flags)


def test_red_flags_accuracy_gt_97_on_small_n_fires():
    """Small n (<100) with accuracy >97% is the "always a bug" sentinel."""
    n = 50  # tiny
    rng = np.random.default_rng(1212)
    # Nearly-all-wins but small non-zero variance so deflated_sharpe's
    # downstream skew/kurt calls don't hit catastrophic-cancellation
    # warnings (unrelated to the fixes under test).
    pnl = np.clip(rng.normal(0.10, 0.02, n), 0.01, None)
    df = pd.DataFrame({
        "ts": np.arange(n) * 60_000,
        "asset": ["btc"] * n, "duration_minutes": [5] * n,
        "side": ["BUY_YES"] * n, "size_shares": [10.0] * n,
        "mid_at_decision": [0.5] * n, "fill_price": [0.5] * n,
        "fill_ts": np.arange(n) * 60_000, "size_filled": [10.0] * n,
        "fee": [0.05] * n, "gross_pnl": pnl + 0.05, "pnl_usd": pnl,
        "mid_after_30s": [0.5] * n, "mid_at_close": [0.52] * n,
        "signal_strength": rng.normal(size=n),
        "hour_of_day": (np.arange(n) % 24).astype(int),
        "vol_regime": ["med"] * n,
    })
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=1)
    flags = rm.red_flags()
    assert any("Accuracy > 97% in <100 trades" in f for f in flags)


def test_red_flags_max_dd_exceeds_2x_total_profit_fires():
    """Construct a PnL path where max DD > 2× total profit."""
    n = 100
    # Strong drawdown early, small net profit at end.
    pnl = np.concatenate([
        np.full(30, -0.5),     # -15 early drawdown
        np.full(70, 0.1),      # +7 recovery → total = -8? flip it:
    ])
    # Rework: want total > 0, |max_dd| > 2 * total.
    # Start +5, then -10 (DD=-10), then finish at +3 total.
    pnl = np.concatenate([
        np.full(10, 0.5),      # +5
        np.full(20, -0.5),     # -10 → equity hits -5, DD peak from +5 = -10
        np.full(70, 0.1143),   # +8, final total ~ +3
    ])
    # final total = 5 - 10 + 8 = 3; max_dd = -10; |DD| / total = 10/3 > 2
    df = pd.DataFrame({
        "ts": np.arange(n) * 60_000,
        "asset": ["btc"] * n, "duration_minutes": [5] * n,
        "side": ["BUY_YES"] * n, "size_shares": [10.0] * n,
        "mid_at_decision": [0.5] * n, "fill_price": [0.5] * n,
        "fill_ts": np.arange(n) * 60_000, "size_filled": [10.0] * n,
        "fee": [0.05] * n, "gross_pnl": pnl + 0.05, "pnl_usd": pnl,
        "mid_after_30s": [0.5] * n, "mid_at_close": [0.52] * n,
        "signal_strength": np.arange(n, dtype=float),
        "hour_of_day": (np.arange(n) % 24).astype(int),
        "vol_regime": ["med"] * n,
    })
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=1)
    flags = rm.red_flags()
    assert any("Max DD > 2" in f for f in flags)


def test_red_flags_empty_dataframe_returns_no_flags():
    """Pre-existing behavior: empty input returns empty list. Must not
    regress to the new insufficient-data flag."""
    df = _toy_trades(n=0)
    rm = ResearchMetrics(df, n_trials=1, trial_sr_var=0.0, days_covered=1)
    flags = rm.red_flags()
    assert flags == []
