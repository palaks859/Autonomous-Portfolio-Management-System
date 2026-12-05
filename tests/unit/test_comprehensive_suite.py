from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.audit.ledger import HashChainedAuditLog, IndependentAuditor
from src.clients.generator import generate_client_profiles
from src.clients.models import ClientProfile
from src.compliance.gate import ComplianceGate
from src.compliance.models import Side, TradeOrder, _GateToken
from src.compliance.rules import (
    PostTradeSnapshot,
    eval_r1_single_issuer,
    eval_r2_max_sector,
    eval_r3_asset_risk_band,
    eval_r4_restricted_list,
    eval_r5_no_negative_cash_or_leverage,
    eval_r6_min_liquidity_buffer,
    eval_r7_min_credit_rating,
    eval_r8_max_monthly_trades,
    eval_r9_bond_maturity_vs_horizon,
    eval_r10_downgraded_holding_exit,
    eval_r11_order_and_price_sanity,
)
from src.execution.engine import ExecutionEngine
from src.portfolio.engine import PortfolioEngine
from src.portfolio.models import MarketQuote
from src.reporting.run_sim import run_simulation
from src.simulator.market import MarketSimulator
from src.storage.sqlite_repo import SQLitePortfolioRepository

POLICY: dict[str, Any] = yaml.safe_load(Path("policies/rules.yaml").read_text(encoding="utf-8"))


def _snap(**overrides: Any) -> PostTradeSnapshot:
    base = PostTradeSnapshot(
        client_id="C1",
        cash_paise=500_000,
        nav_paise=1_000_000,
        issuer_values_paise={"HDFC": 100_000},
        sector_values_paise={"FINANCIALS": 300_000},
        holdings_qty={"HDFCBANK": 10},
        trades_last_30d=25,
        days_to_next_withdrawal=30,
        client_horizon_days=365,
        client_risk_band="moderate",
        client_max_risk_score=3,
        client_min_rating_rank=3,
        client_max_issuer_bps=1000,
        client_max_sector_bps=3000,
        client_max_monthly_trades=25,
        restricted_assets=frozenset({"RESTRICTED_A"}),
        restricted_issuers=frozenset({"BAD_ISSUER"}),
        downgraded_assets=frozenset({"DOWNGRADED_B"}),
        asset_id="HDFCBANK",
        issuer_id="HDFC",
        sector="FINANCIALS",
        asset_class="NCD",
        asset_risk_score=3,
        asset_rating_rank=3,
        asset_maturity_days=365,
        order_qty=10,
        order_side=Side.BUY,
        lot_size=1,
        price_paise=10_000,
        market_day=10,
        last_trade_day=10,
        is_market_data_valid=True,
        quote_price_paise=10_000,
        state_version=0,
    )
    return replace(base, **overrides)


def test_all_11_rules_exact_boundaries_and_fractional_bps() -> None:
    # Exact boundary passes
    assert eval_r1_single_issuer(_snap(), {}) is None
    assert eval_r2_max_sector(_snap(), {}) is None
    assert eval_r3_asset_risk_band(_snap(), {}) is None
    assert eval_r4_restricted_list(_snap(), {}) is None
    assert eval_r5_no_negative_cash_or_leverage(_snap(cash_paise=0), {}) is None
    assert eval_r6_min_liquidity_buffer(_snap(cash_paise=100_000), {}) is None
    assert eval_r7_min_credit_rating(_snap(), {}) is None
    assert eval_r8_max_monthly_trades(_snap(), {}) is None
    assert eval_r9_bond_maturity_vs_horizon(_snap(), {}) is None
    assert eval_r10_downgraded_holding_exit(_snap(), {}) is None
    assert eval_r11_order_and_price_sanity(_snap(), {}) is None

    # Fractional > 1000 bps (1000.5 bps) is strictly rejected
    assert eval_r1_single_issuer(_snap(issuer_values_paise={"HDFC": 100_050}), {}) is not None
    assert eval_r2_max_sector(_snap(sector_values_paise={"FINANCIALS": 300_050}), {}) is not None
    assert eval_r3_asset_risk_band(_snap(asset_risk_score=4), {}) is not None
    assert eval_r4_restricted_list(_snap(asset_id="RESTRICTED_A"), {}) is not None
    assert eval_r4_restricted_list(_snap(issuer_id="BAD_ISSUER"), {}) is not None
    assert eval_r5_no_negative_cash_or_leverage(_snap(cash_paise=-1), {}) is not None
    assert eval_r6_min_liquidity_buffer(_snap(cash_paise=99_999), {}) is not None
    assert eval_r7_min_credit_rating(_snap(asset_rating_rank=2), {}) is not None
    assert eval_r8_max_monthly_trades(_snap(trades_last_30d=26), {}) is not None
    assert eval_r9_bond_maturity_vs_horizon(_snap(asset_maturity_days=366), {}) is not None
    assert eval_r10_downgraded_holding_exit(_snap(asset_id="DOWNGRADED_B"), {}) is not None
    assert eval_r11_order_and_price_sanity(_snap(last_trade_day=8), {}) is not None


def test_sell_side_exemptions_for_risk_reduction() -> None:
    violating_buy = _snap(
        issuer_values_paise={"HDFC": 500_000},
        sector_values_paise={"FINANCIALS": 500_000},
        cash_paise=0,
        trades_last_30d=99,
        asset_id="DOWNGRADED_B",
        order_side=Side.SELL,
    )
    assert eval_r1_single_issuer(violating_buy, {}) is None
    assert eval_r2_max_sector(violating_buy, {}) is None
    assert eval_r6_min_liquidity_buffer(violating_buy, {}) is None
    assert eval_r8_max_monthly_trades(violating_buy, {}) is None
    assert eval_r10_downgraded_holding_exit(violating_buy, {}) is None


def test_forged_gate_token_and_price_spoofing_and_double_sell_are_blocked() -> None:
    client = ClientProfile(
        client_id="C1",
        name="Security Test",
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
        "INFY": MarketQuote("INFY", "INFY", "IT", "EQUITY", 150_000, 10, 10, 3, 5, None, True),
    }
    pe = PortfolioEngine([client])
    ex = ExecutionEngine(pe)
    gate = ComplianceGate(POLICY, lambda o: pe.build_post_trade_snapshot(o, quotes))

    # 1. Forged _GateToken() cannot be instantiated
    with pytest.raises(PermissionError):
        _GateToken()

    # 2. Price spoofing (1 rupee order vs 1,500 rupee quote) rejected by R11
    spoof = TradeOrder("SP1", "C1", "INFY", "INFY", "IT", "EQUITY", Side.BUY, 10, 100, 10, 10, 1, 3)
    d_spoof = gate.evaluate(spoof)
    assert d_spoof.approved is False
    assert any(v.rule_id == "R11" for v in d_spoof.violations)

    # 3. Two full sells approved on same snapshot: second fails state_version lock
    buy_ok = gate.evaluate(
        TradeOrder("B1", "C1", "INFY", "INFY", "IT", "EQUITY", Side.BUY, 10, 150_000, 10, 10, 1, 3)
    )
    assert buy_ok.approved_order is not None
    ex.execute(buy_ok.approved_order)

    s1 = gate.evaluate(
        TradeOrder("S1", "C1", "INFY", "INFY", "IT", "EQUITY", Side.SELL, 10, 150_000, 10, 10, 1, 3)
    )
    s2 = gate.evaluate(
        TradeOrder("S2", "C1", "INFY", "INFY", "IT", "EQUITY", Side.SELL, 10, 150_000, 10, 10, 1, 3)
    )
    assert s1.approved_order is not None and s2.approved_order is not None
    ex.execute(s1.approved_order)
    with pytest.raises(RuntimeError, match="Stale ApprovedOrder"):
        ex.execute(s2.approved_order)
    assert pe.get_portfolio("C1").holdings == {}


@pytest.mark.parametrize(
    "rel_path",
    [
        "policies/rules.yaml",
        "policies/client_profiles.yaml",
        "policies/scenarios/base_2yr.yaml",
        "policies/scenarios/crash_shock.yaml",
        "policies/scenarios/downgrade_wave.yaml",
    ],
)
def test_all_policy_and_scenario_yaml_files_are_non_empty(rel_path: str) -> None:
    p = Path(rel_path)
    assert p.stat().st_size > 0
    assert yaml.safe_load(p.read_text(encoding="utf-8")) is not None


def test_simulator_regimes_storage_and_auditor_end_to_end(tmp_path: Path) -> None:
    clients = generate_client_profiles(count=10, seed=7)
    assert len(clients) == 10
    steps = MarketSimulator(seed=7, total_days=360).generate_horizon()
    assert steps[0].regime == "CALM"
    assert steps[125].regime == "CRASH"
    assert steps[250].regime == "RATE_SHOCK"
    assert "NCD_AA_1" in steps[345].downgraded_assets

    db_file = tmp_path / "e2e.db"
    summary = run_simulation(num_clients=10, total_days=60, seed=7, db_path=db_file)
    assert summary.total_breaches == 0
    assert summary.audit_chain_valid is True

    repo = SQLitePortfolioRepository(db_file)
    counts = repo.summary_counts()
    repo.close()
    assert counts["clients"] == 10
    assert counts["daily_snapshots"] == 600
    assert HashChainedAuditLog().verify_integrity() is True
    assert (
        IndependentAuditor().verify_portfolio(
            clients[0],
            PortfolioEngine([clients[0]]).get_portfolio(clients[0].client_id),
            steps[0].quotes,
        )
        == []
    )
