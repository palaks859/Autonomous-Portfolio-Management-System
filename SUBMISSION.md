# Problem 5 - Autonomous Portfolio Management System
- **Candidate Name:** Palak Soni
- **Institution & Roll Identifier:** VIT Bhopal | 23BCE11763
- **GitHub Repository Link:** [https://github.com/palaks859/autonomous-portfolio-management-system](https://github.com/palaks859/autonomous-portfolio-management-system)
- **Target Commit Hash:** 

## 1. Problem Definition
Engineer a multi-agent system performing continuous asset management across 50 distinct client accounts over a simulated two-year horizon (~500 trading days) with zero compliance breaches or unsuitable trades, handling regime shifts (calm, crash, rate shocks, credit downgrades), out-of-sample inputs, and adversarial orders.

## 2. Solution Approach with Use Case
Each client account has a profile specifying risk band, time horizon, liquidity/withdrawal needs, restricted assets/issuers, and concentration or turnover caps. In each simulated day: (1) market prices and bond ratings advance under a seeded regime model; (2) portfolios value holdings and cash in exact integer paise; (3) Strategist, Trader, and Risk Monitor agents propose rebalancing or risk-reduction trades; (4) `ComplianceGate` checks projected post-trade state against YAML-defined rules (`R1`ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“`R11`), rejecting violations with rule IDs and computing the closest compliant lot-aligned quantity when repairable; (5) only `ApprovedOrder` objects reach `ExecutionEngine`, recording hash-chained audit entries and passing an independent daily auditor check. Trade-off: deterministic rules + strict gate over autonomous LLM trading guarantees verifiable invariants and repeatable runs.

## 3. User Interface Design
The core engine runs headlessly via a single command in under 1 second (`0.96s`). The CLI outputs structured JSON summarizing fleet-wide breaches (`0`), red-team blocked attempts (`2,500/2,500`), SHA-256 audit head hash, latency percentiles, and mean portfolio return (`3.53%`), backed by queryable SQLite tables (`clients`, `audit_log`, `daily_snapshots`) for per-client holdings, rule violation feeds, and historical replay.

## 4. System Architecture & Technical Approach
Built in Python 3.12 with Pydantic v2, integer paise / `Decimal` money math, NumPy/Pandas market simulation (Cholesky-correlated returns across `CALM`, `CRASH`, `RATE_SHOCK`, and `DOWNGRADE_WAVE` regimes and corporate NCD/G-Sec/equity instruments), SQLite repository storage with `SHA-256` hash-chained `audit_log`, and capability-token (`_GateToken`) `ApprovedOrder` construction restricted to `ComplianceGate`.

## 5. Invariants, Concurrency & Edge Conditions
Core invariants: zero compliance breaches or unsuitable trades, zero unapproved executions, fail-closed rejection on missing/corrupt inputs or rule errors, deterministic seed replay, and independent daily audit agreement. Tested via boundary unit tests, Hypothesis property & `RuleBasedStateMachine` stateful tests, red-team adversarial orders (split orders, stale prices, restricted/downgraded assets, negative cash, tampering), gate-bypass tests, and deterministic seed-replay verification.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Intel64 Family 6 Model 154 Stepping 3, Windows 11, Python 3.12.16, seed `42`, `500` trading days:
- **50 Clients (Baseline):** `0.9646s` wall time (`518.36` days/sec), `3,353` orders evaluated (`7,742.2` orders/sec), gate latency `p50=35.8us` / `p95=533.96us` / `p99=823.56us`, `2,500/2,500` red-team attacks blocked, `3.53%` mean return, `0` breaches, valid SHA-256 chain.
- **500 Clients (10x):** `8.8777s` wall time (`56.32` days/sec), `33,234` orders evaluated (`7,958.5` orders/sec), gate latency `p50=34.4us` / `p95=477.3us` / `p99=770.2us`, `25,000/25,000` red-team blocked, `0` breaches.
- **5,000 Clients (100x):** `86.8758s` wall time (`5.76` days/sec), `333,449` orders evaluated (`8,295.5` orders/sec), gate latency `p50=34.4us` / `p95=476.2us` / `p99=751.1us`, `250,000/250,000` red-team blocked, `0` breaches.

## 7. Trade-Off Analysis & Scalability Limits
SQLite + single-process simulation avoids external service setup and completes 50 clients x 500 days in `0.96s` (`<180s` limit). At 100x scale (`5,000` clients), single-process simulation loop and SQLite commit serialization become the primary wall-time contributors (`86.88s`); remediate via client-sharded worker pools, vectorized pre-screening, and PostgreSQL behind the repository layer.

## 8. AI Assistance Audit Log
Used Antigravity, Claude Code, and GitHub Copilot with manual review and pinned dependencies. Diagnosed and fixed two AI-generated flaws: (1) pre-trade-only exposure evaluation that risked post-trade limit breaches (fixed by enforcing `PostTradeSnapshot` across `R1`ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“`R11`), and (2) `R8` monthly trade caps blocking risk-reducing `SELL` trims on edge-case clients (fixed by exempting `Side.SELL` exits/trims and verifying with `IndependentAuditor`).