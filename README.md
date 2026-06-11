# Prediction Market Research Toolkit Sanitized Snapshot

This public snapshot preserves the research and paper-simulation structure of a
prediction-market analytics project while excluding private runbooks, generated
results, live execution configuration, wallet tracking, and local credentials.

The code is intended as portfolio context for agentic research operations. It is
not a live trading release.

## Included Scope

- Python package structure for research workflows.
- Paper-mode simulation and analytics components.
- Tests and fixtures that do not require private credentials.
- Public-facing project metadata.

## Excluded Scope

- `.env` files, wallet material, and account keys.
- Live execution docs and deployment scripts.
- Generated results, uploaded analysis packs, and private coordination notes.
- Local logs, screenshots, databases, and datasets.

## Original Project Theme

Research-first paper market-making prototype for public market data. It can
simulate decisions and log paper outcomes, while live order placement remains
outside this sanitized snapshot.

## Safety Defaults

- Default mode is `paper`.
- No private keys belong in this repo.
- Live configuration and signing paths are intentionally excluded.
- This snapshot should be treated as research code only.

## Setup

```bash
python3 -m pip install -e .
```

Run paper mode:

```bash
python main.py --mode paper --symbols BTC ETH
```

If your shell does not provide `python`, use:

```bash
python3 main.py --mode paper --symbols BTC ETH
```

For a short smoke run:

```bash
python3 main.py --mode paper --symbols BTC ETH --max-events 20
```

Paper decisions and fills are logged to:

```text
data/hyperliquid_mm/paper.sqlite3
```

## Implemented MVP Components

- Async Hyperliquid WebSocket client for `l2Book`, `trades`, `allMids`, and
  `activeAssetCtx`.
- Local book, mid, spread, depth, imbalance, trade-flow, volatility, funding,
  open-interest, and inventory state.
- Rule-based Avellaneda-Stoikov-inspired quote generation.
- Paper fill simulation from trade-through and crossed-book events.
- Risk engine with stale data, spread, depth, inventory, loss, drawdown,
  order-rate, cancel-rate, and kill-switch checks.
- SQLite logging for every quote decision and paper fill.
- Replay/backtest stubs that consume JSONL event shapes.

## References

- Hyperliquid WebSocket docs: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket
- Hyperliquid subscription docs: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/subscriptions
- Hyperliquid exchange endpoint docs: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/exchange-endpoint
