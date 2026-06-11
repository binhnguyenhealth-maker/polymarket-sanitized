"""Research-grade metrics package.

Exposes :class:`ResearchMetrics` and :class:`MetricResult` for use by
research scripts (E1, E2, E3, etc.). This package is the single source
of truth for Sharpe, IC, Deflated Sharpe, and related evaluation math.
"""
from polybot.metrics.research import MetricResult, ResearchMetrics

__all__ = ["MetricResult", "ResearchMetrics"]
