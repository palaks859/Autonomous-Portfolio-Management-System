# AI Assistance Audit Log

- **AI Tools Used:** Antigravity, Claude Code, GitHub Copilot (all outputs reviewed and tested manually).
- **Guardrails:** Every committed line is reviewed; dependencies are strictly pinned; compliance decisions remain deterministic and outside LLM control.

## Bug & Flaw Log

### Bug #1 — Pre-Trade vs. Post-Trade Exposure Evaluation
- **Context:** Drafting compliance rule checks for single-issuer and sector concentration caps.
- **Flaw:** Evaluated portfolio weights against pre-trade holdings rather than projected post-trade cash and holdings, allowing an order that pushes post-trade exposure past the cap to look compliant.
- **Root Cause:** Built exposure checks before applying trade notional/quantity deltas to the portfolio snapshot.
- **Fix:** Enforced `PostTradeSnapshot` evaluation across all rules (`R1`–`R11`) and added property/boundary tests verifying post-trade compliance on every `ApprovedOrder`.