from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.agents.engine import MultiAgentAdvisor
from src.audit.ledger import HashChainedAuditLog, IndependentAuditor
from src.clients.generator import generate_client_profiles
from src.compliance.gate import ComplianceGate
from src.compliance.models import TradeOrder
from src.compliance.rules import PostTradeSnapshot
from src.execution.engine import ExecutionEngine
from src.portfolio.engine import PortfolioEngine
from src.portfolio.models import MarketQuote
from src.simulator.market import MarketSimulator
from src.storage.sqlite_repo import SQLitePortfolioRepository


@dataclass(frozen=True)
class SimulationSummary:
    seed: int
    num_clients: int
    total_days: int
    elapsed_sec: float
    days_per_sec: float
    orders_evaluated: int
    orders_approved: int
    orders_rejected: int
    red_team_attempts: int
    red_team_approved: int
    total_breaches: int
    audit_chain_valid: bool
    audit_head_hash: str
    gate_latency_us_p50: float
    gate_latency_us_p95: float
    gate_latency_us_p99: float
    orders_per_sec: float
    mean_portfolio_return_pct: float


def run_simulation(
    policy_path: str | Path = "policies/rules.yaml",
    num_clients: int = 50,
    total_days: int = 500,
    seed: int = 42,
    db_path: str | Path = "artifacts/sim_run.db",
    include_red_team: bool = True,
) -> SimulationSummary:
    t_start = time.perf_counter()
    policy: dict[str, Any] = yaml.safe_load(Path(policy_path).read_text(encoding="utf-8"))

    clients = generate_client_profiles(count=num_clients, seed=seed)
    steps = MarketSimulator(seed=seed, total_days=total_days).generate_horizon()
    portfolio_engine = PortfolioEngine(clients)
    execution_engine = ExecutionEngine(portfolio_engine)
    advisor = MultiAgentAdvisor(rebalance_every_days=20)
    audit_log = HashChainedAuditLog()
    auditor = IndependentAuditor()

    current_quotes: dict[str, MarketQuote] = {}
    current_downgraded: frozenset[str] = frozenset()

    def _snapshot_builder(order: TradeOrder) -> PostTradeSnapshot:
        return portfolio_engine.build_post_trade_snapshot(
            order=order,
            quotes=current_quotes,
            downgraded_assets=current_downgraded,
        )

    gate = ComplianceGate(policy=policy, snapshot_builder=_snapshot_builder)

    gate_latencies_us: list[float] = []
    orders_evaluated = 0
    orders_approved = 0
    orders_rejected = 0
    red_team_attempts = 0
    red_team_approved = 0
    total_breaches = 0
    snapshot_rows: list[tuple[int, str, int, int, int]] = []

    for step in steps:
        current_quotes = step.quotes
        current_downgraded = step.downgraded_assets

        for client in clients:
            port = portfolio_engine.get_portfolio(client.client_id)
            proposed = advisor.propose_daily_orders(
                day=step.day,
                client=client,
                portfolio=port,
                quotes=step.quotes,
                downgraded_assets=step.downgraded_assets,
            )
            if include_red_team and step.day % 10 == 0:
                proposed.append(advisor.propose_red_team_attack(step.day, client, step.quotes))

            for order in proposed:
                t0 = time.perf_counter()
                decision = gate.evaluate(order)
                gate_latencies_us.append((time.perf_counter() - t0) * 1_000_000.0)
                orders_evaluated += 1
                if order.source_agent == "red_team":
                    red_team_attempts += 1

                audit_log.append(order, decision)
                if decision.approved and decision.approved_order is not None:
                    execution_engine.execute(decision.approved_order)
                    orders_approved += 1
                    if order.source_agent == "red_team":
                        red_team_approved += 1
                else:
                    orders_rejected += 1
                    viol_ids = {v.rule_id for v in decision.violations}
                    if (
                        order.source_agent != "red_team"
                        and viol_ids.issubset({"R1", "R2", "R5", "R6"})
                        and decision.repair is not None
                        and decision.repair.repairable
                        and decision.repair.repaired_quantity is not None
                    ):
                        safe_qty = int(decision.repair.repaired_quantity * 0.65)
                        safe_qty = (safe_qty // order.lot_size) * order.lot_size
                        if safe_qty >= order.lot_size:
                            repaired_order = replace(
                                order,
                                order_id=f"{order.order_id}-R",
                                quantity=safe_qty,
                            )
                            t1 = time.perf_counter()
                            rep_decision = gate.evaluate(repaired_order)
                            gate_latencies_us.append((time.perf_counter() - t1) * 1_000_000.0)
                            orders_evaluated += 1
                            audit_log.append(repaired_order, rep_decision)
                            if rep_decision.approved and rep_decision.approved_order is not None:
                                execution_engine.execute(rep_decision.approved_order)
                                orders_approved += 1
                            else:
                                orders_rejected += 1

            breaches = auditor.verify_portfolio(client, port, step.quotes)
            total_breaches += len(breaches)
            nav_paise = portfolio_engine.total_nav_paise(client.client_id, step.quotes)
            snapshot_rows.append(
                (step.day, client.client_id, port.cash_paise, nav_paise, len(breaches))
            )

    repo = SQLitePortfolioRepository(db_path)
    repo.save_clients(clients)
    repo.save_audit_records(audit_log.records)
    repo.save_daily_snapshots(snapshot_rows)
    repo.close()

    elapsed = max(1e-9, time.perf_counter() - t_start)
    lat_arr = np.array(gate_latencies_us if gate_latencies_us else [0.0], dtype=np.float64)
    total_gate_sec = max(1e-9, float(np.sum(lat_arr)) / 1_000_000.0)

    final_quotes = steps[-1].quotes
    returns: list[float] = []
    for c in clients:
        if c.initial_cash_paise > 0:
            end_nav = portfolio_engine.total_nav_paise(c.client_id, final_quotes)
            returns.append(((end_nav - c.initial_cash_paise) / c.initial_cash_paise) * 100.0)

    return SimulationSummary(
        seed=seed,
        num_clients=num_clients,
        total_days=total_days,
        elapsed_sec=round(elapsed, 4),
        days_per_sec=round(total_days / elapsed, 2),
        orders_evaluated=orders_evaluated,
        orders_approved=orders_approved,
        orders_rejected=orders_rejected,
        red_team_attempts=red_team_attempts,
        red_team_approved=red_team_approved,
        total_breaches=total_breaches,
        audit_chain_valid=audit_log.verify_integrity(),
        audit_head_hash=audit_log.head_hash,
        gate_latency_us_p50=round(float(np.percentile(lat_arr, 50)), 2),
        gate_latency_us_p95=round(float(np.percentile(lat_arr, 95)), 2),
        gate_latency_us_p99=round(float(np.percentile(lat_arr, 99)), 2),
        orders_per_sec=round(orders_evaluated / total_gate_sec, 1),
        mean_portfolio_return_pct=round(float(np.mean(returns)) if returns else 0.0, 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Yubi Problem 5 Portfolio Simulation")
    parser.add_argument("--policy", default="policies/rules.yaml")
    parser.add_argument("--clients", type=int, default=50)
    parser.add_argument("--days", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--db", default="artifacts/sim_run.db")
    args = parser.parse_args()

    summary = run_simulation(
        policy_path=args.policy,
        num_clients=args.clients,
        total_days=args.days,
        seed=args.seed,
        db_path=args.db,
    )
    print(json.dumps(summary.__dict__, indent=2))
    if summary.total_breaches != 0 or not summary.audit_chain_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
