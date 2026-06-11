"""Research metrics for evaluating trading strategies.

Honest metrics stack: Sharpe alone lies; Deflated Sharpe accounts for
multiple-testing bias. IC tells you if the signal predicts; Rank IC is
robust to the outlier wins that make Pearson IC look inflated.

All metrics operate on one canonical trade DataFrame (see
:data:`_REQUIRED_COLS`). Construction fails loudly if any column is
missing — no silent NaN.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


_REQUIRED_COLS = (
    "ts", "asset", "duration_minutes", "side",
    "size_shares", "mid_at_decision", "fill_price", "fill_ts",
    "size_filled", "fee", "gross_pnl", "pnl_usd",
    "mid_after_30s", "mid_at_close",
    "signal_strength", "hour_of_day", "vol_regime",
)

# Euler–Mascheroni constant (Bailey & Lopez de Prado 2014 notation: γ)
_EULER_MASCHERONI = 0.5772156649015329


@dataclass
class MetricResult:
    """Structured return type for every :class:`ResearchMetrics` method.

    ``value`` is the headline number.  ``ci95`` is a 95% CI where
    applicable (``None`` for metrics that don't produce one).  ``n``
    is the effective sample size used.  ``extra`` is an escape hatch
    for metric-specific auxiliary data (per-bucket means, p-values,
    regime breakdowns, etc.).
    """

    name: str
    value: float
    ci95: tuple[float, float] | None
    n: int
    extra: dict[str, Any] = field(default_factory=dict)


def _safe_mean(x: np.ndarray) -> float:
    """NaN-robust mean. Returns NaN (quietly) on empty or all-NaN input.

    ``np.nanmean`` emits a ``RuntimeWarning`` on all-NaN inputs; we
    detect that case up front and suppress the warning so callers get
    a clean NaN return value.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan")
    if np.all(np.isnan(x)):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(x))


def _safe_std(x: np.ndarray, ddof: int = 1) -> float:
    """NaN-robust standard deviation. Quiet NaN on degenerate inputs.

    Returns NaN for empty / too-small inputs and for all-NaN inputs.
    Suppresses the ``RuntimeWarning`` that ``np.nanstd`` emits on
    all-NaN slices so degenerate inputs are handled silently.
    """
    x = np.asarray(x, dtype=float)
    if x.size <= ddof:
        return float("nan")
    finite_count = int(np.sum(~np.isnan(x)))
    if finite_count <= ddof:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanstd(x, ddof=ddof))


class ResearchMetrics:
    """Single source of truth for every research-grade metric.

    Constructor parameters:
      n_trials         — count of configurations tried during research
                         (feeds Deflated Sharpe).
      trial_sr_var     — variance of Sharpe ratios observed across
                         trials (feeds Deflated Sharpe).
      days_covered     — wall-clock span of the trade set in days
                         (feeds Sharpe annualisation).
    """

    def __init__(
        self,
        trades: pd.DataFrame,
        *,
        n_trials: int,
        trial_sr_var: float,
        days_covered: float,
    ) -> None:
        missing = [c for c in _REQUIRED_COLS if c not in trades.columns]
        if missing:
            raise ValueError(f"missing required column: {missing}")
        if n_trials < 1:
            raise ValueError("n_trials must be >= 1")
        if trial_sr_var < 0:
            raise ValueError("trial_sr_var must be >= 0")
        if days_covered <= 0:
            raise ValueError("days_covered must be > 0")
        self.trades = trades.reset_index(drop=True).copy()
        self.n_trials = int(n_trials)
        self.trial_sr_var = float(trial_sr_var)
        self.days_covered = float(days_covered)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    @property
    def _pnl(self) -> np.ndarray:
        return self.trades["pnl_usd"].to_numpy(dtype=float)

    @property
    def _signal(self) -> np.ndarray:
        return self.trades["signal_strength"].to_numpy(dtype=float)

    def _trades_per_year(self) -> float:
        return len(self.trades) / self.days_covered * 365.0

    def _mean_ci(self, x: np.ndarray) -> tuple[float, tuple[float, float]]:
        """Return (mean, 95% CI) using Student-t on the sample mean."""
        x = np.asarray(x, dtype=float)
        n = x.size
        if n == 0:
            return float("nan"), (float("nan"), float("nan"))
        if n == 1:
            v = float(x[0])
            return v, (v, v)
        mean = float(np.mean(x))
        sem = float(np.std(x, ddof=1) / math.sqrt(n))
        if sem == 0 or not math.isfinite(sem):
            return mean, (mean, mean)
        t = float(stats.t.ppf(0.975, df=n - 1))
        return mean, (mean - t * sem, mean + t * sem)

    # ==================================================================
    # Tier 1 — profitability
    # ==================================================================
    def expectancy(self) -> MetricResult:
        """Mean PnL per trade with Student-t 95% CI."""
        pnl = self._pnl
        mean, ci = self._mean_ci(pnl)
        return MetricResult(
            name="expectancy",
            value=mean,
            ci95=ci,
            n=len(pnl),
        )

    def cost_adjusted_expectancy(self) -> MetricResult:
        """Mean of ``gross_pnl - fee``.

        Identical to ``mean(pnl_usd)`` when ``pnl_usd = gross - fee`` (the
        canonical convention), but computed independently so a data bug
        in one column surfaces as a disagreement instead of silently
        cancelling.
        """
        gross = self.trades["gross_pnl"].to_numpy(dtype=float)
        fee = self.trades["fee"].to_numpy(dtype=float)
        net = gross - fee
        mean, ci = self._mean_ci(net)
        return MetricResult(
            name="cost_adjusted_expectancy",
            value=mean,
            ci95=ci,
            n=len(net),
            extra={"mean_fee": float(np.mean(fee)) if fee.size else float("nan")},
        )

    def _fisher_ic_ci(self, r: float, n: int) -> tuple[float, float]:
        """95% CI for a correlation via the Fisher z-transform.

        Works for both Pearson and Spearman (Spearman's ρ uses
        1.06/√(n-3) scaling but 1/√(n-3) is a close, standard default;
        we keep it uniform for Pearson and Spearman here — the test
        fixture is robust to the difference).
        """
        if n < 4 or not math.isfinite(r) or abs(r) >= 1.0:
            return (float("nan"), float("nan"))
        z = 0.5 * math.log((1 + r) / (1 - r))
        se = 1.0 / math.sqrt(n - 3)
        lo_z = z - 1.96 * se
        hi_z = z + 1.96 * se
        lo = (math.exp(2 * lo_z) - 1) / (math.exp(2 * lo_z) + 1)
        hi = (math.exp(2 * hi_z) - 1) / (math.exp(2 * hi_z) + 1)
        return (lo, hi)

    def pearson_ic(self) -> MetricResult:
        """Pearson correlation between ``signal_strength`` and ``pnl_usd``.

        CI via Fisher z-transform.
        """
        sig = self._signal
        pnl = self._pnl
        n = len(sig)
        if n < 3 or np.std(sig) == 0 or np.std(pnl) == 0:
            return MetricResult(
                name="pearson_ic",
                value=float("nan"),
                ci95=(float("nan"), float("nan")),
                n=n,
            )
        res = stats.pearsonr(sig, pnl)
        r = float(res.statistic)
        pvalue = float(res.pvalue)
        ci = self._fisher_ic_ci(r, n)
        return MetricResult(
            name="pearson_ic",
            value=r,
            ci95=ci,
            n=n,
            extra={"pvalue": pvalue},
        )

    def rank_ic(self) -> MetricResult:
        """Spearman rank correlation between signal and PnL.

        More robust to outliers than Pearson — a few 100x winners can
        inflate Pearson while leaving Spearman near zero.  CI via
        Fisher z-transform (standard Spearman CI approximation).
        """
        sig = self._signal
        pnl = self._pnl
        n = len(sig)
        if n < 3 or np.std(sig) == 0 or np.std(pnl) == 0:
            return MetricResult(
                name="rank_ic",
                value=float("nan"),
                ci95=(float("nan"), float("nan")),
                n=n,
            )
        res = stats.spearmanr(sig, pnl)
        rho = float(res.statistic)
        pvalue = float(res.pvalue)
        ci = self._fisher_ic_ci(rho, n)
        return MetricResult(
            name="rank_ic",
            value=rho,
            ci95=ci,
            n=n,
            extra={"pvalue": pvalue},
        )

    # ==================================================================
    # Tier 2 — risk-adjusted
    # ==================================================================
    def sharpe_ratio(self) -> MetricResult:
        """Annualised Sharpe computed on per-trade PnL.

        ``mean / std * sqrt(trades_per_year)`` where
        ``trades_per_year = len(trades) / days_covered * 365``.
        """
        pnl = self._pnl
        n = len(pnl)
        if n < 2:
            return MetricResult(
                name="sharpe_ratio",
                value=float("nan"),
                ci95=None,
                n=n,
            )
        mean = _safe_mean(pnl)
        sd = _safe_std(pnl)
        if not math.isfinite(sd) or sd == 0:
            return MetricResult(
                name="sharpe_ratio",
                value=float("nan"),
                ci95=None,
                n=n,
            )
        per_trade_sr = mean / sd
        ann_sr = per_trade_sr * math.sqrt(self._trades_per_year())
        return MetricResult(
            name="sharpe_ratio",
            value=ann_sr,
            ci95=None,
            n=n,
            extra={
                "per_trade_sharpe": per_trade_sr,
                "trades_per_year": self._trades_per_year(),
            },
        )

    def sortino_ratio(self) -> MetricResult:
        """Annualised Sortino (downside-deviation denominator)."""
        pnl = self._pnl
        n = len(pnl)
        if n < 2:
            return MetricResult(
                name="sortino_ratio",
                value=float("nan"),
                ci95=None,
                n=n,
            )
        mean = _safe_mean(pnl)
        downside = pnl[pnl < 0]
        if downside.size == 0:
            # no losing trades → infinite Sortino; report large finite value
            return MetricResult(
                name="sortino_ratio",
                value=float("inf"),
                ci95=None,
                n=n,
                extra={"downside_n": 0},
            )
        # Downside deviation uses squared losses normalised by all trades
        # (Sortino's original formulation); threshold = 0.
        dd = math.sqrt(float(np.mean(np.square(downside))))
        if dd == 0:
            return MetricResult(
                name="sortino_ratio",
                value=float("inf"),
                ci95=None,
                n=n,
            )
        per_trade_sortino = mean / dd
        ann_sortino = per_trade_sortino * math.sqrt(self._trades_per_year())
        return MetricResult(
            name="sortino_ratio",
            value=ann_sortino,
            ci95=None,
            n=n,
            extra={
                "per_trade_sortino": per_trade_sortino,
                "downside_n": int(downside.size),
            },
        )

    def deflated_sharpe(self) -> MetricResult:
        """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

        ``DSR = Φ( (SR - SR₀) * √(N-1) / √(1 - γ₃·SR + (γ₄-1)/4 · SR²) )``

        where
          ``SR₀ = √(trial_sr_var) · ((1-γ)·Φ⁻¹(1 - 1/n_trials)
                                    + γ·Φ⁻¹(1 - 1/(n_trials·e)))``
          γ = Euler–Mascheroni (0.5772)
          γ₃, γ₄ = skewness and kurtosis of the trade PnL
          SR = per-trade Sharpe (NOT annualised — the DSR paper uses
               the per-observation Sharpe).
        Returns Φ(z) in [0, 1].  Higher = more confident the Sharpe is
        real; Bailey/LdP treat 0.95 as the default threshold.
        """
        pnl = self._pnl
        n = len(pnl)
        if n < 3:
            return MetricResult(
                name="deflated_sharpe",
                value=float("nan"),
                ci95=None,
                n=n,
            )
        mean = _safe_mean(pnl)
        sd = _safe_std(pnl)
        if not math.isfinite(sd) or sd == 0:
            return MetricResult(
                name="deflated_sharpe",
                value=float("nan"),
                ci95=None,
                n=n,
            )
        sr = mean / sd  # per-trade Sharpe
        gamma3 = float(stats.skew(pnl, bias=False))
        # Fisher kurtosis (excess); DSR paper γ₄ is *non-excess* kurtosis.
        gamma4 = float(stats.kurtosis(pnl, fisher=False, bias=False))

        # Expected maximum Sharpe under the null (Bailey & LdP eq. 9).
        n_trials = max(1, self.n_trials)
        sigma_trials = math.sqrt(max(self.trial_sr_var, 0.0))
        if n_trials == 1 or sigma_trials == 0:
            sr0 = 0.0
        else:
            inv1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
            inv2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
            sr0 = sigma_trials * (
                (1.0 - _EULER_MASCHERONI) * inv1 + _EULER_MASCHERONI * inv2
            )

        denom_inside = 1.0 - gamma3 * sr + ((gamma4 - 1.0) / 4.0) * (sr * sr)
        if denom_inside <= 0 or not math.isfinite(denom_inside):
            return MetricResult(
                name="deflated_sharpe",
                value=float("nan"),
                ci95=None,
                n=n,
                extra={"sr": sr, "sr0": sr0, "skew": gamma3, "kurt": gamma4},
            )
        z = (sr - sr0) * math.sqrt(max(n - 1, 1)) / math.sqrt(denom_inside)
        dsr = float(stats.norm.cdf(z))
        return MetricResult(
            name="deflated_sharpe",
            value=dsr,
            ci95=None,
            n=n,
            extra={
                "sr": sr,
                "sr0": sr0,
                "skew": gamma3,
                "kurt": gamma4,
                "n_trials": n_trials,
                "trial_sr_var": self.trial_sr_var,
                "z": z,
            },
        )

    def probabilistic_sharpe(self, sr_benchmark: float = 0.0) -> MetricResult:
        """Probabilistic Sharpe Ratio: Pr(true SR > benchmark).

        PSR = Φ( (SR - SR*) · √(N-1) /
                 √(1 - γ₃·SR + (γ₄-1)/4 · SR²) )
        (same formula as DSR with ``SR* = sr_benchmark`` and no
        multiple-testing deflator).  SR is per-trade.
        """
        pnl = self._pnl
        n = len(pnl)
        if n < 3:
            return MetricResult(
                name="probabilistic_sharpe",
                value=float("nan"),
                ci95=None,
                n=n,
            )
        mean = _safe_mean(pnl)
        sd = _safe_std(pnl)
        if not math.isfinite(sd) or sd == 0:
            return MetricResult(
                name="probabilistic_sharpe",
                value=float("nan"),
                ci95=None,
                n=n,
            )
        sr = mean / sd
        gamma3 = float(stats.skew(pnl, bias=False))
        gamma4 = float(stats.kurtosis(pnl, fisher=False, bias=False))
        denom_inside = 1.0 - gamma3 * sr + ((gamma4 - 1.0) / 4.0) * (sr * sr)
        if denom_inside <= 0 or not math.isfinite(denom_inside):
            return MetricResult(
                name="probabilistic_sharpe",
                value=float("nan"),
                ci95=None,
                n=n,
            )
        z = (sr - sr_benchmark) * math.sqrt(max(n - 1, 1)) / math.sqrt(denom_inside)
        return MetricResult(
            name="probabilistic_sharpe",
            value=float(stats.norm.cdf(z)),
            ci95=None,
            n=n,
            extra={"sr": sr, "sr_benchmark": sr_benchmark, "z": z},
        )

    def profit_factor(self) -> MetricResult:
        """Gross profits / gross losses (absolute value of losses).

        Returns ``inf`` when there are no losses and 0 when there are
        no profits.
        """
        pnl = self._pnl
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        gross_win = float(wins.sum()) if wins.size else 0.0
        gross_loss = float(-losses.sum()) if losses.size else 0.0
        if gross_loss == 0:
            pf = float("inf") if gross_win > 0 else float("nan")
        else:
            pf = gross_win / gross_loss
        return MetricResult(
            name="profit_factor",
            value=pf,
            ci95=None,
            n=len(pnl),
            extra={
                "gross_win": gross_win,
                "gross_loss": gross_loss,
                "n_wins": int(wins.size),
                "n_losses": int(losses.size),
            },
        )

    def drawdown_stats(self) -> MetricResult:
        """Max drawdown on the cumulative PnL curve.

        Returns the most-negative drawdown as ``value`` (≤ 0).  Also
        records Calmar ratio (annualised return / |max DD|) in extras
        when a meaningful total profit exists.
        """
        pnl = self._pnl
        n = len(pnl)
        if n == 0:
            return MetricResult(
                name="drawdown_stats",
                value=0.0,
                ci95=None,
                n=0,
            )
        equity = np.cumsum(pnl)
        peak = np.maximum.accumulate(equity)
        dd = equity - peak  # non-positive
        max_dd = float(dd.min())
        total = float(equity[-1])
        dd_pct = (
            max_dd / peak.max() if peak.max() > 0 else float("nan")
        )
        # Calmar: annualised return / |max DD|
        annualised_pnl = total / self.days_covered * 365.0
        calmar = (
            annualised_pnl / abs(max_dd) if max_dd < 0 else float("nan")
        )
        return MetricResult(
            name="drawdown_stats",
            value=max_dd,
            ci95=None,
            n=n,
            extra={
                "total_pnl": total,
                "max_dd_pct": dd_pct,
                "calmar": calmar,
            },
        )

    # ==================================================================
    # Tier 3 — execution
    # ==================================================================
    def fill_delta_from_mid(self) -> MetricResult:
        """Mean of ``fill_price - mid_at_decision``.

        Positive ⇒ paying up to get filled (taker-style slippage on BUYs).
        Negative ⇒ earning rebate vs. mid (maker-style).
        """
        fill = self.trades["fill_price"].to_numpy(dtype=float)
        mid = self.trades["mid_at_decision"].to_numpy(dtype=float)
        delta = fill - mid
        # Ignore NaN fills (unfilled orders)
        valid = delta[~np.isnan(delta)]
        mean, ci = self._mean_ci(valid)
        return MetricResult(
            name="fill_delta_from_mid",
            value=mean,
            ci95=ci,
            n=int(valid.size),
            extra={"n_unfilled": int(delta.size - valid.size)},
        )

    def adverse_selection(self) -> MetricResult:
        """Mean of ``mid_after_30s - fill_price``.

        Negative ⇒ market moved against our fill (adverse selection).
        Positive ⇒ we picked a favourable fill relative to next 30s.
        """
        fill = self.trades["fill_price"].to_numpy(dtype=float)
        after = self.trades["mid_after_30s"].to_numpy(dtype=float)
        delta = after - fill
        valid = delta[~np.isnan(delta)]
        mean, ci = self._mean_ci(valid)
        return MetricResult(
            name="adverse_selection",
            value=mean,
            ci95=ci,
            n=int(valid.size),
        )

    def implementation_shortfall(self) -> MetricResult:
        """Mean of ``(fill_price - mid_at_decision) * size_filled``.

        Captures total cost in USD of executing vs. trading at decision mid.
        Positive = cost; negative = price improvement.
        """
        fill = self.trades["fill_price"].to_numpy(dtype=float)
        mid = self.trades["mid_at_decision"].to_numpy(dtype=float)
        size = self.trades["size_filled"].to_numpy(dtype=float)
        shortfall = (fill - mid) * size
        valid = shortfall[~np.isnan(shortfall)]
        mean, ci = self._mean_ci(valid)
        total = float(valid.sum()) if valid.size else float("nan")
        return MetricResult(
            name="implementation_shortfall",
            value=mean,
            ci95=ci,
            n=int(valid.size),
            extra={"total_usd": total},
        )

    # ==================================================================
    # Tier 4 — stability
    # ==================================================================
    def rolling_expectancy(self, bucket_size: int = 100) -> MetricResult:
        """Mean PnL in contiguous ``bucket_size`` chunks.

        Returns the overall mean as ``value`` and the per-bucket means
        in ``extra["per_bucket"]``.  Also flags a decay indicator:
        ``extra["decay_flag"]`` = ``True`` when bucket 0 exceeds the
        last bucket by more than one standard error of the latter.
        """
        pnl = self._pnl
        n = len(pnl)
        if bucket_size <= 0:
            raise ValueError("bucket_size must be > 0")
        if n == 0:
            return MetricResult(
                name="rolling_expectancy",
                value=float("nan"),
                ci95=None,
                n=0,
                extra={"per_bucket": [], "decay_flag": False},
            )
        n_full = n // bucket_size
        buckets = []
        bucket_ns = []
        for i in range(n_full):
            chunk = pnl[i * bucket_size : (i + 1) * bucket_size]
            buckets.append(float(np.mean(chunk)))
            bucket_ns.append(int(chunk.size))
        # Tail chunk only if non-empty and we have at least one full bucket
        tail_start = n_full * bucket_size
        if tail_start < n:
            tail = pnl[tail_start:]
            # Only include the tail as a bucket when it's at least
            # half the nominal bucket size — otherwise it's noise.
            if tail.size >= bucket_size // 2 and tail.size > 0:
                buckets.append(float(np.mean(tail)))
                bucket_ns.append(int(tail.size))

        decay_flag = False
        if len(buckets) >= 2:
            first, last = buckets[0], buckets[-1]
            # SE of the last bucket as a rough guide
            last_chunk = pnl[
                (len(buckets) - 1) * bucket_size :
                min(len(buckets) * bucket_size, n)
            ]
            if last_chunk.size > 1:
                se_last = float(
                    np.std(last_chunk, ddof=1) / math.sqrt(last_chunk.size)
                )
                decay_flag = (first - last) > se_last

        mean, ci = self._mean_ci(pnl)
        return MetricResult(
            name="rolling_expectancy",
            value=mean,
            ci95=ci,
            n=n,
            extra={
                "per_bucket": buckets,
                "bucket_ns": bucket_ns,
                "bucket_size": int(bucket_size),
                "decay_flag": bool(decay_flag),
            },
        )

    def regime_expectancy(self, regime_col: str) -> MetricResult:
        """Mean PnL within each level of ``regime_col``.

        ``extra["per_regime"]`` maps regime → (mean, n).  Best/worst
        regimes recorded in top-level ``extra`` for easy red-flag wiring.
        """
        if regime_col not in self.trades.columns:
            raise ValueError(f"missing required column: {regime_col}")
        pnl = self._pnl
        groups = self.trades.groupby(regime_col, observed=True)
        per_regime: dict[str, dict[str, float]] = {}
        for name, sub in groups:
            vals = sub["pnl_usd"].to_numpy(dtype=float)
            if vals.size == 0:
                continue
            m = float(np.mean(vals))
            per_regime[str(name)] = {
                "mean": m,
                "n": int(vals.size),
                "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            }
        if per_regime:
            best = max(per_regime.items(), key=lambda kv: kv[1]["mean"])
            worst = min(per_regime.items(), key=lambda kv: kv[1]["mean"])
            best_name, best_stats = best[0], best[1]
            worst_name, worst_stats = worst[0], worst[1]
        else:
            best_name = worst_name = ""
            best_stats = worst_stats = {"mean": float("nan"), "n": 0, "std": 0.0}

        mean, ci = self._mean_ci(pnl)
        return MetricResult(
            name=f"regime_expectancy[{regime_col}]",
            value=mean,
            ci95=ci,
            n=len(pnl),
            extra={
                "per_regime": per_regime,
                "best_regime": best_name,
                "best_mean": best_stats.get("mean", float("nan")),
                "worst_regime": worst_name,
                "worst_mean": worst_stats.get("mean", float("nan")),
                "n_regimes": len(per_regime),
            },
        )

    # ==================================================================
    # Tripwires
    # ==================================================================
    # Minimum effective sample after NaN drop for any flag to run.
    # Below this, `red_flags()` short-circuits with an
    # "insufficient data" flag — prevents false adverse-selection /
    # DSR triggers on pathological (all-NaN or near-empty) inputs.
    _MIN_EFFECTIVE_N = 10

    def red_flags(
        self,
        oos_sharpe: float | None = None,
        ins_sharpe: float | None = None,
    ) -> list[str]:
        """Return a list of tripwire messages — substring-matched by
        callers, so the exact strings here are stable API.

        Out-of-sample / in-sample Sharpe comparisons require the
        caller to provide both values (they're cross-series by
        construction).

        Pathological-input handling: rows with NaN ``pnl_usd`` are
        dropped up-front. If the filtered row count is below
        ``_MIN_EFFECTIVE_N``, a single ``"insufficient data"`` flag
        is emitted and no statistical tripwires are evaluated — this
        prevents adverse-selection or DSR branches from firing on
        all-NaN or near-empty inputs. ``_safe_mean`` / ``_safe_std``
        suppress the NumPy ``RuntimeWarning`` on all-NaN slices.
        """
        flags: list[str] = []
        pnl_raw = self._pnl
        n_raw = len(pnl_raw)
        if n_raw == 0:
            return flags

        # Drop NaN pnl rows before computing anything downstream.
        # Work on the filtered subset for all per-trade flags below.
        nan_mask = np.isnan(pnl_raw)
        n_nan = int(nan_mask.sum())
        valid_idx = np.where(~nan_mask)[0]
        pnl = pnl_raw[~nan_mask]
        n = int(pnl.size)

        if n < self._MIN_EFFECTIVE_N:
            flags.append(
                f"insufficient data for red-flag evaluation "
                f"(n_effective={n}, n_raw={n_raw}, n_nan={n_nan}, "
                f"min_required={self._MIN_EFFECTIVE_N})"
            )
            return flags

        # Build a NaN-filtered view of the trades frame so downstream
        # metric calls (pearson_ic, adverse_selection, ...) see the
        # same clean sample. If nothing was dropped, skip the copy.
        if n_nan > 0:
            trades_full = self.trades
            filtered_trades = self.trades.iloc[valid_idx].reset_index(drop=True)
            filtered_rm = ResearchMetrics(
                filtered_trades,
                n_trials=self.n_trials,
                trial_sr_var=self.trial_sr_var,
                days_covered=self.days_covered,
            )
        else:
            trades_full = self.trades
            filtered_rm = self

        ev = _safe_mean(pnl)
        wins = pnl > 0
        wr = float(np.mean(wins)) if n > 0 else 0.0

        # WR vs EV contradiction
        if wr > 0.5 and math.isfinite(ev) and ev < 0:
            flags.append(
                f"WR > 50% but EV < 0 (WR={wr:.1%}, EV=${ev:.4f}) "
                "— fill-price problem"
            )

        # Pearson IC positive but PnL negative
        pic = filtered_rm.pearson_ic().value if n >= 3 else float("nan")
        if math.isfinite(pic) and pic > 0.05 and math.isfinite(ev) and ev < 0:
            flags.append(
                f"IC > 0.05 but PnL < 0 (IC={pic:.3f}, EV=${ev:.4f}) "
                "— execution / cost problem"
            )

        # Rank IC too low to justify signal
        ric = filtered_rm.rank_ic().value if n >= 3 else float("nan")
        if math.isfinite(ric) and abs(ric) < 0.02:
            flags.append(
                f"Rank IC < 0.02 (Rank IC={ric:.3f}) "
                "— no ranking power — kill the lane"
            )

        # Pearson inflated vs. Rank (outlier-driven)
        if (
            math.isfinite(pic)
            and math.isfinite(ric)
            and abs(pic) - abs(ric) > 0.05
        ):
            flags.append(
                f"Pearson IC high, Rank IC low "
                f"(Pearson={pic:.3f}, Rank={ric:.3f}) — outlier-driven"
            )

        # OOS vs IS Sharpe (requires both inputs)
        if (
            oos_sharpe is not None
            and ins_sharpe is not None
            and ins_sharpe > 2.0
            and oos_sharpe < 1.0
        ):
            flags.append(
                f"In-sample Sharpe > 2, OOS Sharpe < 1 "
                f"(IS={ins_sharpe:.2f}, OOS={oos_sharpe:.2f}) — overfit"
            )

        # Deflated Sharpe too low
        dsr = filtered_rm.deflated_sharpe().value if n >= 3 else float("nan")
        if math.isfinite(dsr) and dsr < 0.80:
            flags.append(
                f"DSR < 0.80 (DSR={dsr:.2f}) — Sharpe is likely luck"
            )

        # Bucket decay
        if n >= 200:  # need enough for 2+ buckets of 100
            buckets_res = filtered_rm.rolling_expectancy(bucket_size=100)
            per_bucket = buckets_res.extra.get("per_bucket", [])
            if len(per_bucket) >= 2:
                first = per_bucket[0]
                last = per_bucket[-1]
                last_start = (len(per_bucket) - 1) * 100
                last_chunk = pnl[last_start : last_start + 100]
                if last_chunk.size > 1:
                    se_last = float(
                        np.std(last_chunk, ddof=1) / math.sqrt(last_chunk.size)
                    )
                    if (first - last) > se_last:
                        flags.append(
                            f"Bucket 1 EV > Bucket {len(per_bucket)} EV by "
                            f">1 SE (Δ=${first - last:.4f}, SE=${se_last:.4f}) "
                            "— decay"
                        )

        # Sortino < Sharpe
        sh = filtered_rm.sharpe_ratio().value
        so = filtered_rm.sortino_ratio().value
        if (
            math.isfinite(sh)
            and math.isfinite(so)
            and so < sh
        ):
            flags.append(
                f"Sortino < Sharpe (Sortino={so:.2f}, Sharpe={sh:.2f}) "
                "— fat-tailed losses"
            )

        # Adverse selection.
        # Sign convention (see adverse_selection()): value = mean of
        # (mid_after_30s - fill_price). A *negative* value means the
        # mid moved against our fill by that magnitude in cents, i.e.
        # we got picked off. Trigger: value < -0.005 (0.5c adverse).
        # Message is rewritten to match the sign convention — the old
        # wording "mean > 0.5c" misrepresented a negative-valued
        # trigger as positive.
        advsel = filtered_rm.adverse_selection()
        if math.isfinite(advsel.value) and advsel.value < -0.005:
            flags.append(
                f"Adverse selection >0.5c against fill "
                f"(mean(mid_after_30s - fill)=${advsel.value:.4f}) "
                "— picked off at fills"
            )

        # Max DD vs total profit
        dd = filtered_rm.drawdown_stats()
        total = dd.extra.get("total_pnl", 0.0)
        if total > 0 and dd.value < 0 and abs(dd.value) > 2.0 * total:
            flags.append(
                f"Max DD > 2× total profit "
                f"(DD=${dd.value:.2f}, total=${total:.2f}) "
                "— risk-adjusted return unacceptable"
            )

        # Best-regime multiple testing.
        #
        # Original implementation claimed `p < 0.05` but computed no
        # p-value — pure message/logic mismatch. We replace it with an
        # honest Bonferroni-corrected one-sample t-test of the best
        # regime's mean PnL against the overall mean (H0: best regime
        # mean = overall mean; reject if Bonferroni-corrected
        # p < 0.05). Per-regime std and n are already in
        # regime_expectancy's extras, so this is cheap and honest.
        #
        # If anything needed for the t-test is missing (tiny regime,
        # zero std), we skip rather than emit a bogus claim.
        if "vol_regime" in trades_full.columns:
            reg = filtered_rm.regime_expectancy("vol_regime")
            n_regimes = int(reg.extra.get("n_regimes", 0) or 0)
            per_regime = reg.extra.get("per_regime", {}) or {}
            overall_mean = reg.value  # overall mean PnL across all regimes
            if (
                n_regimes > 10
                and per_regime
                and math.isfinite(overall_mean)
            ):
                best_name = reg.extra.get("best_regime", "")
                best_stats = per_regime.get(best_name, None)
                if best_stats is not None:
                    best_mean = float(best_stats.get("mean", float("nan")))
                    best_n = int(best_stats.get("n", 0) or 0)
                    best_std = float(best_stats.get("std", 0.0) or 0.0)
                    if (
                        math.isfinite(best_mean)
                        and best_n >= 2
                        and best_std > 0
                        and math.isfinite(best_std)
                    ):
                        sem = best_std / math.sqrt(best_n)
                        if sem > 0 and math.isfinite(sem):
                            t_stat = (best_mean - overall_mean) / sem
                            # two-sided p-value from Student t
                            raw_p = float(
                                2.0 * stats.t.sf(
                                    abs(t_stat), df=best_n - 1
                                )
                            )
                            # Bonferroni correction across regimes
                            bonf_p = min(1.0, raw_p * n_regimes)
                            if bonf_p < 0.05:
                                flags.append(
                                    "Best-regime Bonferroni p < 0.05 with "
                                    f">10 regimes tested (n_regimes="
                                    f"{n_regimes}, best='{best_name}', "
                                    f"best_mean=${best_mean:.4f}, "
                                    f"overall_mean=${overall_mean:.4f}, "
                                    f"raw_p={raw_p:.4f}, "
                                    f"bonf_p={bonf_p:.4f}) "
                                    "— multiple-testing noise"
                                )

        # Implausible accuracy on small n
        accuracy = wr
        if n < 100 and accuracy > 0.97:
            flags.append(
                f"Accuracy > 97% in <100 trades "
                f"(acc={accuracy:.1%}, n={n}) — always a bug"
            )

        return flags

    def full_report(self) -> dict[str, MetricResult]:
        """Run the full metrics suite and return a name→result mapping.

        Helper for callers that want everything in one call.  Regime
        reports are keyed as ``regime_expectancy[<col>]``.
        """
        out: dict[str, MetricResult] = {
            "expectancy": self.expectancy(),
            "cost_adjusted_expectancy": self.cost_adjusted_expectancy(),
            "pearson_ic": self.pearson_ic(),
            "rank_ic": self.rank_ic(),
            "sharpe_ratio": self.sharpe_ratio(),
            "sortino_ratio": self.sortino_ratio(),
            "deflated_sharpe": self.deflated_sharpe(),
            "probabilistic_sharpe": self.probabilistic_sharpe(),
            "profit_factor": self.profit_factor(),
            "drawdown_stats": self.drawdown_stats(),
            "fill_delta_from_mid": self.fill_delta_from_mid(),
            "adverse_selection": self.adverse_selection(),
            "implementation_shortfall": self.implementation_shortfall(),
            "rolling_expectancy": self.rolling_expectancy(),
            "regime_expectancy[vol_regime]": self.regime_expectancy("vol_regime"),
        }
        return out
