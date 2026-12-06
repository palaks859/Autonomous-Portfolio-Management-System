# Autonomous Portfolio Management System (Yubi Challenge - Problem 5)

Deterministic, compliance-as-code, multi-agent portfolio management engine. It simulates
**50 diverse client accounts** over **500 trading days (~2 years)** with **zero compliance
breaches**, **zero unapproved executions**, and a **SHA-256 hash-chained audit ledger**.

## One-command run

```
docker build -t yubi-p5 . && docker run --rm yubi-p5
```

This builds from a pinned base image and hash-pinned requirements, then runs the full
simulation (50 clients, 500 days, seed 42) and prints a JSON summary. A cold build plus run
takes about one minute.

Without Docker (needs [uv](https://docs.astral.sh/uv/)):

```
make run
```

Expected result for the default run (seed 42):

| Field | Value |
|---|---|
| `total_breaches` | `0` |
| `red_team_attempts` / `red_team_approved` | `2500` / `0` |
| `audit_chain_valid` | `true` |
| `orders_evaluated` / `orders_approved` | `3353` / `296` |
| `audit_head_hash` | `7fbefb0eb2c47690a5dbc461368d8c125c45769a6390dbcbc50c35a08e3281c8` |

The audit head hash is a fingerprint of every decision, so the same seed must reproduce it
exactly on any machine. The process exits with a non-zero code if any breach is found or the
audit chain is invalid.

Try other inputs (out-of-sample seeds and sizes):

```
uv run python -m src.reporting.run_sim --clients 200 --days 500 --seed 5
```

## Architecture and execution flow

```
 MarketSimulator (seeded, regimes)
        |  daily quotes, ratings, downgrades
        v
 MultiAgentAdvisor ---- Strategist / Trader / Risk Monitor / Red-Team
        |  proposed TradeOrder
        v
 ComplianceGate  (pure, deterministic, fail-closed)
   - builds the POST-trade snapshot, evaluates rules R1-R11
   - reject -> rule ids + closest compliant lot-aligned quantity (repair)
   - approve -> signed ApprovedOrder (capability token + state version)
        |  ApprovedOrder only
        v
 ExecutionEngine --> PortfolioEngine (exact integer paise)
        |
        +--> HashChainedAuditLog (every decision, approved or rejected)
        +--> IndependentAuditor (re-checks every client every day, separate code path)
        +--> SQLite: clients, audit_log, daily_snapshots
```

Each simulated day: prices and ratings advance, agents propose orders, the gate approves or
rejects each one, only approved orders execute, and the independent auditor re-verifies every
portfolio.

## Repository layout

| Path | Purpose |
|---|---|
| `policies/rules.yaml` | Declarative compliance rules, thresholds and risk bands |
| `src/compliance/` | `ComplianceGate`, rule evaluators, binary-search repair, `ApprovedOrder` token |
| `src/portfolio/` | Exact integer-paise accounting, post-trade snapshots, state version |
| `src/execution/` | `ExecutionEngine`: accepts only gate-issued `ApprovedOrder` objects |
| `src/agents/` | Strategist, trader, risk monitor (issuer and sector trims), red-team generator |
| `src/simulator/` | Seeded Cholesky-correlated market (equity, G-Sec, NCD) with four regimes |
| `src/clients/` | 50 heterogeneous profiles: individual, retiree, trust, corporate, edge cases |
| `src/audit/` | Hash-chained audit log and independent auditor |
| `src/storage/` | SQLite repository |
| `src/reporting/` | `run_sim` (CLI) and `benchmarks` |
| `tests/` | Unit, property-based, stateful, adversarial and integration tests |
| `SUBMISSION.md` | Technical write-up and benchmarks |

## Compliance rules (`policies/rules.yaml`)

| Rule | Check |
|---|---|
| R1 | Max single-issuer exposure |
| R2 | Max sector exposure |
| R3 | Asset risk score within the client's risk band |
| R4 | Client restricted assets and issuers |
| R5 | No negative cash, no short or leveraged positions |
| R6 | Extra cash buffer when a withdrawal is due soon |
| R7 | Minimum credit rating for bonds |
| R8 | Maximum buy trades per 30 days |
| R9 | Bond maturity must fit the client's horizon |
| R10 | No buying downgraded assets (exits are always allowed) |
| R11 | Price equals the market quote, quote is fresh, quantity and lot size valid |

Thresholds live in YAML, so a limit can be changed and re-run without touching code.

## Guarantees and how they are enforced

- **No unapproved execution:** `ApprovedOrder` can only be built with the gate's private
  token, and `ExecutionEngine` rejects anything else.
- **No stale approvals:** each approval carries the portfolio state version it was checked
  against; execution refuses it if the state has changed since.
- **Fail-closed:** missing or invalid quotes, unknown clients, and rule errors all reject.
- **Exact arithmetic:** money is integer paise, and limits are compared by integer
  cross-multiplication (no rounding of basis points).
- **No drift breaches:** the risk monitor totals exposure per issuer and per sector and sells
  down before a cap is crossed, since market moves can raise exposure without any trade.
- **Tamper evidence:** each audit record hashes the previous one; any edit, deletion,
  reorder or insertion breaks verification.
- **Deterministic replay:** the same seed gives the same orders and the same audit head hash.

## Tests and static checks

```
make test        # pytest: unit, Hypothesis property and stateful, adversarial, integration
make lint        # ruff
make typecheck   # mypy --strict
```

## Benchmarks

```
make bench       # 50, 500 and 5,000 clients over 500 days
```

Results, environment details and scaling limits are in `SUBMISSION.md`.
