# Gamma API fixtures — Wave 2 §8d

Captured from live Gamma API via `Upload/analysis_wave2/day1_verify_el_v2.py`
on 2026-04-22.

Files:
- `el_market_resolved.json` — real resolved EL market (closedTime populated)
- `el_market_pending.json` — real open EL market (closedTime null, endDate future)
- `el_market_future.json` — real future EL market (endDate in 2026)
- `el_market_explicit_zero_fee.json` — synthesized (modified from resolved) to
  test explicit-zero-fee handling in `_build_fee_raw()` / `get_market_fee_params()`
- `el_market_no_fee_field.json` — synthesized (feeRate field omitted) to
  test family_lane_fallback path

These are Gamma payload SHAPE only — some optional fields (tokens, volume,
spread) are omitted from the minimal fixture to keep them small.
