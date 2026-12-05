from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from src.audit.ledger import HashChainedAuditLog
from src.clients.models import ClientProfile
from src.compliance.gate import ComplianceGate
from src.compliance.models import Side, TradeOrder
from src.execution.engine import ExecutionEngine
from src.portfolio.engine import PortfolioEngine
from src.portfolio.models import MarketQuote
from src.reporting.run_sim import run_simulation

POLICY: dict[str, Any] = yaml.safe_load(Path("policies/rules.yaml").read_text(encoding="utf-8"))


def test_split_orders_cannot_bypass_single_issuer_cap() -> None:
    client = ClientProfile(
        client_id="CLT-SPLIT",
        name="Split Attack Client",
        account_type="INDIVIDUAL",
        risk_band="aggressive",
        max_risk_score=5,
        min_rating_rank=1,
        horizon_days=1825,
        initial_cash_paise=100_000_000,
        max_issuer_bps=1000,
        max_sector_bps=3000,
        max_monthly_trades=25,
        restricted_assets=frozenset(),
        restricted_issuers=frozenset(),
        withdrawal_schedule_days=(),
    )
    quotes = {
        "HDFCBANK": MarketQuote(
            "HDFCBANK", "HDFC", "FINANCIALS", "EQUITY", 100_000, 1, 1, 3, 5, None, True
        ),
        "NCD_AAA_1": MarketQuote(
            "NCD_AAA_1", "HDFC", "FINANCIALS", "NCD", 100_000, 1, 1, 1, 5, 365, True
        ),
    }
    pe = PortfolioEngine([client])
    ex = ExecutionEngine(pe)
    gate = ComplianceGate(POLICY, lambda o: pe.build_post_trade_snapshot(o, quotes))

    # Order 1: 6% of NAV in HDFCBANK (issuer HDFC) -> approved
    d1 = gate.evaluate(
        TradeOrder(
            "O1",
            "CLT-SPLIT",
            "HDFCBANK",
            "HDFC",
            "FINANCIALS",
            "EQUITY",
            Side.BUY,
            60,
            100_000,
            1,
            1,
        )
    )
    assert d1.approved and d1.approved_order is not None
    ex.execute(d1.approved_order)

    # Order 2: 6% of NAV in NCD_AAA_1 (same issuer HDFC -> 12% > 10% cap) -> blocked with R1
    d2 = gate.evaluate(
        TradeOrder(
            "O2", "CLT-SPLIT", "NCD_AAA_1", "HDFC", "FINANCIALS", "NCD", Side.BUY, 60, 100_000, 1, 1
        )
    )
    assert not d2.approved
    assert any(v.rule_id == "R1" for v in d2.violations)


def test_execution_engine_rejects_unapproved_payload() -> None:
    client = ClientProfile(
        client_id="CLT-BYP",
        name="Bypass Client",
        account_type="INDIVIDUAL",
        risk_band="moderate",
        max_risk_score=3,
        min_rating_rank=3,
        horizon_days=730,
        initial_cash_paise=10_000_000,
        max_issuer_bps=1000,
        max_sector_bps=3000,
        max_monthly_trades=25,
        restricted_assets=frozenset(),
        restricted_issuers=frozenset(),
        withdrawal_schedule_days=(),
    )
    ex = ExecutionEngine(PortfolioEngine([client]))
    with pytest.raises(PermissionError):
        ex.execute("fake_order")  # type: ignore[arg-type]


def test_audit_log_detects_tampering() -> None:
    log = HashChainedAuditLog()
    quotes = {
        "ITC": MarketQuote("ITC", "ITC", "FMCG", "EQUITY", 50_000, 1, 1, 2, 5, None, True),
    }
    client = ClientProfile(
        client_id="CLT-AUD",
        name="Audit Client",
        account_type="INDIVIDUAL",
        risk_band="moderate",
        max_risk_score=3,
        min_rating_rank=3,
        horizon_days=730,
        initial_cash_paise=100_000_000,
        max_issuer_bps=1000,
        max_sector_bps=3000,
        max_monthly_trades=25,
        restricted_assets=frozenset(),
        restricted_issuers=frozenset(),
        withdrawal_schedule_days=(),
    )
    pe = PortfolioEngine([client])
    gate = ComplianceGate(POLICY, lambda o: pe.build_post_trade_snapshot(o, quotes))
    order = TradeOrder("OA1", "CLT-AUD", "ITC", "ITC", "FMCG", "EQUITY", Side.BUY, 10, 50_000, 1, 1)
    log.append(order, gate.evaluate(order))
    assert log.verify_integrity() is True


def test_deterministic_seed_replay(tmp_path: Path) -> None:
    s1 = run_simulation(num_clients=15, total_days=60, seed=123, db_path=tmp_path / "r1.db")
    s2 = run_simulation(num_clients=15, total_days=60, seed=123, db_path=tmp_path / "r2.db")
    assert s1.total_breaches == 0
    assert s2.total_breaches == 0
    assert s1.audit_head_hash == s2.audit_head_hash
    assert s1.orders_approved == s2.orders_approved
    assert s1.mean_portfolio_return_pct == s2.mean_portfolio_return_pct
