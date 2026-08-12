# Polymarket Research Automation

Public code-review snapshot of a research-first Polymarket trading bot for
studying market data, simulating paper strategies, recording append-only
evidence, and reviewing research in operational dashboards.

## What Is Implemented

- Polymarket market-data adapters for CLOB WebSocket events and Gamma/UMA
  research workflows.
- Market discovery, five-minute-window recording, paper fills, position sizing,
  fee modeling, and multi-lane strategy evaluation.
- Append-only JSONL journals, state checkpoints, evidence-tier reporting, and
  explicit confidence/decision-grade ceilings.
- FastAPI, Streamlit, and browser dashboards for research metrics, pipeline
  health, paper outcomes, and evidence review.
- Tests for feed normalization, paper-trading behavior, risk gates, market
  classification, dashboards, and audit invariants.

## Safety Boundary

This repository is portfolio and research code, not a live trading release.
Paper and observation workflows are the intended review surface. The public
snapshot excludes private runbooks, generated results, wallet material, local
credentials, and deployment configuration. Although some configuration types
and client dependencies for safety-gated live execution remain visible for code
review, do not treat this repository as production execution software or as an
autonomous live-trading system.

No profitability, production use, customer adoption, or affiliation with
Polymarket is claimed.

## Inspect and Validate

Python 3.11 or later is required.

```bash
python3 -m pip install -e .
PYTHONPATH=src python3 -m pytest \
  tests/test_ws_adapter.py \
  tests/test_paper_trading_engine.py \
  tests/test_evidence_ledger.py
```

Run the repository's broader default test gate with:

```bash
make test
```

The public snapshot does not expose a single turnkey Polymarket runner. The
focused tests above are the reproducible entry point for inspecting the market
adapter, paper engine, and evidence ledger without live credentials.

## Repository Map

| Path | Purpose |
| --- | --- |
| `src/polybot/adapters/` | Polymarket market-event ingestion and normalization |
| `src/polybot/research/` | Discovery, recording, paper simulation, strategy lanes, and evidence evaluation |
| `src/polybot/dashboard/` | FastAPI, Streamlit, HTML, CSS, and JavaScript research views |
| `src/polybot/autotrade/` | Isolated read-only Lighter scanner with append-only scan ledgers |
| `src/hyperliquid_mm/` | Separate Hyperliquid paper market-making prototype |
| `tests/` | Unit, regression, adversarial, dashboard, and opt-in integration coverage |

## Research and Operating Rigor

- Paper orders and scan events use append-only journals; mutable state is kept
  separately as a checkpoint.
- Evidence reporting separates contaminated, hypothesis-only, observation-only,
  and eligible decision-grade buckets instead of blending them.
- Research gates cover fees, spread/depth, stale feeds, data provenance,
  confidence, resolution sources, kill switches, and no-mutation contracts.
- Integration tests that call live APIs are explicitly marked and excluded from
  the default `pytest` gate.

## Separate Hyperliquid Paper Component

The repository also contains a distinct Hyperliquid paper market-making
prototype. It is not presented as Polymarket functionality. The public snapshot
does not include every module referenced by its top-level runner or focused
tests; treat that directory as code-review context rather than a runnable demo.

## Technology

Python, asyncio, WebSockets, HTTPX/aiohttp, pandas, NumPy, SciPy, SQLite,
FastAPI, Uvicorn, Streamlit, Plotly, pytest, Polymarket CLOB tooling, and UMA
resolution data.

See [`PUBLIC_SNAPSHOT.md`](PUBLIC_SNAPSHOT.md) for the publication boundary.
