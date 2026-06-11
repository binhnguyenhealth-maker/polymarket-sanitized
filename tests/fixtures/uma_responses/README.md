# UMA adapter fixtures — Wave 2 §8d

Populated on Day 2 after `UmaAdapter` is implemented. Integration tests
(Tier 2, opt-in) capture real Gamma `/events?slug=<slug>` responses for
known-state markets; unit tests (Tier 1, default gate) replay those
captures against the adapter.

Planned files (captured on Day 2):
- `resolved_el_01.json`      — proposer settled, no dispute
- `resolved_el_02.json`      — resolved after dispute  
- `pending_01.json`          — endDate passed, closedTime still null (<48h)
- `disputed_01.json`         — in dispute window (rare)
- `timeout_01.json`          — >48h unresolved
