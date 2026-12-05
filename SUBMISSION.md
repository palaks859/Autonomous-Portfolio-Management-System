# Problem 5 - Autonomous Portfolio Management System
- **Candidate Name:** Palak Soni
- **Institution & Roll Identifier:** VIT Bhopal | 23BCE11763
- **GitHub Repository Link:** https://github.com/palaks859/Autonomous-Portfolio-Management-System
- **Target Commit Hash:** the final commit SHA on main, as given in the submission form

## 1. Problem Definition
Engineer a multi-agent system performing continuous asset management across 50 distinct client accounts over a simulated two-year horizon (~500 trading days) with zero compliance breaches or unsuitable trades, handling regime shifts (calm, crash, rate shocks, credit downgrades), out-of-sample inputs, and adversarial orders.

## 2. Solution Approach with Use Case
Each client account has a profile specifying risk band, time horizon, liquidity/withdrawal needs, restricted assets/issuers, and concentration or turnover caps. In each simulated day: (1) market prices and bond ratings advance under a seeded regime model; (2) portfolios value holdings and cash in exact integer paise; (3) Strategist, Trader, and Risk Monitor agents propose rebalancing or risk-reduction trades; (4) ``ComplianceGate`` checks projected post-trade state against YAML-defined rules (``R1``-``R11``), rejecting violations with rule IDs and computing the closest compliant lot-aligned quantity when repairable; (5) only ``ApprovedOrder`` objects reach ``ExecutionEngine``, recording hash-chained audit entries and passing an independent daily auditor check. Trade-off: deterministic rules + strict gate over autonomous LLM trading guarantees verifiable invariants and repeatable runs.

## 3. User Interface Design
The core engine runs headlessly via a single command in ~0.86 seconds. The CLI outputs structured JSON summarizing fleet-wide breaches (``0``), red-team blocked attempts (``2,500/2,500``), SHA-256 audit head hash, latency percentiles, and mean portfolio return (``3.53%``), backed by queryable SQLite tables (``clients``, ``audit_log``, ``daily_snapshots``) for per-client holdings, rule violation feeds, and historical replay.

## 4. System Architecture & Technical Approach
Built in Python 3.12 with Pydantic v2, exact integer paise cross-multiplication math, NumPy/Pandas market simulation (Cholesky-correlated returns across ``CALM``, ``CRASH``, ``RATE_SHOCK``, and ``DOWNGRADE_WAVE`` regimes and corporate NCD/G-Sec/equity instruments), SQLite repository storage with ``SHA-256`` hash-chained ``audit_log``, and capability-token (``_GateToken``) ``ApprovedOrder`` construction restricted to ``ComplianceGate``.

## 5. Invariants, Concurrency & Edge Conditions
Core invariants: zero compliance breaches or unsuitable trades, zero unapproved executions, fail-closed rejection on missing/corrupt inputs or rule errors, deterministic seed replay, and independent daily audit agreement. ``R11`` rejects orders priced off the live market quote, ``ApprovedOrder`` carries a ``state_version`` stamp so stale approvals fail closed at execution against concurrent state mutations, and exposure checks use exact integer cross-multiplication (``val * 10,000 > cap_bps * nav``). Tested via boundary unit tests, Hypothesis property & ``RuleBasedStateMachine`` stateful tests, red-team adversarial orders (split orders, price spoofing, double-sell TOCTOU, stale prices, tampering), and deterministic seed-replay verification.

## 6. Empirical Benchmarks & Performance Metrics
Environment: ``Windows-11-10.0.26300-SP0`` (``Intel64 Family 6 Model 154 Stepping 3, GenuineIntel``), Python ``3.12.16``, seed ``42``, ``500`` trading days:
- **50 Clients (Baseline):** ``0.857s`` wall time (``583.4`` days/sec), ``3,353`` orders evaluated (``9122.2`` orders/sec), gate latency ``p50=31.1us`` / ``p95=413.68us`` / ``p99=632.02us``, ``2,500/2,500`` red-team attacks blocked, ``3.53%`` mean return, ``0`` breaches, valid SHA-256 chain.
- **500 Clients (10x):** ``7.9077s`` wall time (``63.23`` days/sec), ``33,234`` orders evaluated (``8630.9`` orders/sec), gate latency ``p50=31.2us`` / ``p95=426.73us`` / ``p99=716.94us``, ``25,000/25,000`` red-team blocked, ``0`` breaches.
- **5,000 Clients (100x):** ``78.2387s`` wall time (``6.39`` days/sec), ``333,449`` orders evaluated (``9250.6`` orders/sec), gate latency ``p50=30.5us`` / ``p95=415.8us`` / ``p99=664.95us``, ``250,000/250,000`` red-team blocked, ``0`` breaches.

## 7. Trade-Off Analysis & Scalability Limits
SQLite + single-process simulation avoids external service setup and completes 50 clients x 500 days in ``0.86s`` (``<180s`` limit). At 100x scale (``5,000`` clients), single-process simulation loop and SQLite commit serialization become the primary wall-time contributors (``78.24s``); remediate via client-sharded worker pools, vectorized pre-screening, and PostgreSQL behind the repository layer.

## 8. AI Assistance Audit Log
Used Claude, Gemini, Antigravity, and GitHub Copilot with manual review and pinned dependencies. Diagnosed and fixed four AI-generated flaws: (1) pre-trade-only exposure evaluation that risked post-trade limit breaches (fixed by enforcing ``PostTradeSnapshot`` across ``R1``-``R11``), (2) ``R8`` monthly trade caps blocking risk-reducing ``SELL`` trims on edge-case clients (fixed by exempting ``Side.SELL`` exits/trims), (3) an unauthenticated ``_GateToken`` class in AI-generated code caught during independent review (fixed by requiring a module-private ``_ISSUER_SECRET`` minted only by ``ComplianceGate``), and (4) the risk monitor checking individual assets against the issuer cap instead of totaling exposure per issuer and sector, so market drift could push combined exposure over the cap (found by testing many seeds, fixed by aggregating per issuer and sector before trimming).
