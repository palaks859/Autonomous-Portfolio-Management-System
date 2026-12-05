# Autonomous Portfolio Management System (Yubi Challenge â€” Problem 5)

Deterministic, compliance-as-code multi-agent portfolio management engine simulating **50 diverse client accounts** across a **500-trading-day (~2-year)** horizon with **zero compliance breaches**, **zero unapproved executions**, and a **SHA-256 hash-chained audit ledger**.

## Architecture
- `policies/rules.yaml`: Declarative compliance rules (`R1`â€“`R11`) covering single-issuer concentration, sector caps, risk bands, restricted lists, cash/leverage floor, withdrawal liquidity buffers, minimum credit ratings, monthly churn limits, bond maturity vs. horizon, downgraded holding exits, and order/quote sanity.
- `src/compliance/`: Fail-closed `ComplianceGate`, post-trade `PostTradeSnapshot` evaluators, binary-search lot-aligned repair (`find_closest_compliant_quantity`), and capability-token (`_GateToken`) `ApprovedOrder` enforcement.
- `src/clients/`: 50 heterogeneous client profiles (`INDIVIDUAL`, `RETIREE`, `TRUST`, `CORPORATE`, `EDGE_CASE`) with varied horizons, withdrawal schedules, and restrictions.
- `src/simulator/`: Seeded Cholesky-correlated multi-asset simulator (`EQUITY`, `G_SEC`, `NCD`) across `CALM`, `CRASH`, `RATE_SHOCK`, and `DOWNGRADE_WAVE` regimes.
- `src/agents/`: Multi-agent strategist, trader, risk monitor, and red-team adversarial order generator.
- `src/audit/`: Tamper-evident `HashChainedAuditLog` and independent daily `IndependentAuditor`.
- `src/storage/`: SQLite persistence (`clients`, `audit_log`, `daily_snapshots`).

## Quickstart
    uv sync --extra dev
    uv run python -m src.reporting.run_sim --clients 50 --days 500 --seed 42
    uv run pytest -v
## Running Tests & Static Checks

```bash
make test
make lint
make typecheck
```
