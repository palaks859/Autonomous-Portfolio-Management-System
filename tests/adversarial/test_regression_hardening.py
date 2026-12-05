"""Regression tests for the hardening in 73ae64f: token minting, quote pricing, stale approvals."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from src.audit.ledger import IndependentAuditor
from src.clients.models import ClientProfile
from src.compliance.gate import ComplianceGate
from src.compliance.models import ApprovedOrder, Side, TradeOrder, _GateToken
from src.compliance.rules import PostTradeSnapshot, eval_r1_single_issuer, eval_r2_max_sector
from src.execution.engine import ExecutionEngine
from src.portfolio.engine import PortfolioEngine
from src.portfolio.models import MarketQuote

POLICY: dict[str, Any] = yaml.safe_load(Path("policies/rules.yaml").read_text(encoding="utf-8"))

CLIENT = ClientProfile(
    client_id="C1",
    name="Test",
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
QUOTES = {
    "INFY": MarketQuote("INFY", "INFY", "IT", "EQUITY", 150_000, 10, 10, 3, 5, None, True),
    "ITC": MarketQuote("ITC", "ITC", "FMCG", "EQUITY", 50_000, 10, 10, 2, 5, None, True),
}


def order(
    qty: int,
    price: int = 150_000,
    oid: str = "O1",
    side: Side = Side.BUY,
    client: str = "C1",
    asset: str = "INFY",
) -> TradeOrder:
    q = QUOTES[asset]
    return TradeOrder(
        oid,
        client,
        asset,
        q.issuer_id,
        q.sector,
        "EQUITY",
        side,
        qty,
        price,
        10,
        10,
        1,
        q.risk_score,
    )


def rig(
    clients: list[ClientProfile] | None = None,
) -> tuple[PortfolioEngine, ExecutionEngine, ComplianceGate]:
    pe = PortfolioEngine(clients or [CLIENT])
    gate = ComplianceGate(POLICY, lambda o: pe.build_post_trade_snapshot(o, QUOTES))
    return pe, ExecutionEngine(pe), gate


def run(gate: ComplianceGate, ex: ExecutionEngine, o: TradeOrder) -> bool:
    d = gate.evaluate(o)
    if d.approved_order is None:
        return False
    ex.execute(d.approved_order)
    return True


# ---------------------------------------------------------------- token cannot be minted freely


@pytest.mark.parametrize("secret", [None, object(), "secret", 0])
def test_gate_token_cannot_be_constructed_without_the_issuer_secret(secret: Any) -> None:
    with pytest.raises(PermissionError):
        _GateToken(secret)


def test_gate_token_default_constructor_is_blocked() -> None:
    with pytest.raises(PermissionError):
        _GateToken()


def test_gate_issued_orders_carry_an_authentic_token() -> None:
    _, _, gate = rig()
    approved = gate.evaluate(order(10)).approved_order
    assert approved is not None and approved._token.is_authentic()


def test_a_hand_built_approved_order_never_reaches_the_portfolio() -> None:
    pe, ex, _ = rig()
    for token in (object(), None, "token", _GateToken):
        with pytest.raises(PermissionError):
            ApprovedOrder(order(1), 0, 0, "x", _token=token)  # type: ignore[arg-type]
    assert pe.get_portfolio("C1").holdings == {} and ex.executed_count == 0


# ---------------------------------------------------------------- order price must equal the quote


def test_order_priced_far_below_the_quote_is_rejected_by_r11() -> None:
    _, _, gate = rig()
    d = gate.evaluate(order(60, price=100))  # 1 rupee vs a 1,500 rupee quote
    assert d.approved is False and any(v.rule_id == "R11" for v in d.violations)


@pytest.mark.parametrize("price", [149_999, 150_001, 75_000, 300_000, 1_500_000])
def test_any_price_other_than_the_quote_is_rejected(price: int) -> None:
    _, _, gate = rig()
    d = gate.evaluate(order(10, price=price))
    assert d.approved is False and any(v.rule_id == "R11" for v in d.violations)


def test_the_exact_quote_price_is_accepted() -> None:
    _, _, gate = rig()
    assert gate.evaluate(order(10, price=150_000)).approved is True


def test_selling_at_an_inflated_price_cannot_manufacture_cash() -> None:
    pe, ex, gate = rig()
    assert run(gate, ex, order(10, oid="B"))
    cash_before = pe.get_portfolio("C1").cash_paise
    assert not run(gate, ex, order(10, price=1_500_000, oid="S", side=Side.SELL))
    assert pe.get_portfolio("C1").cash_paise == cash_before


@settings(max_examples=80, deadline=None)
@given(factor=st.floats(0.01, 3.0), qty=st.integers(1, 60), side=st.sampled_from(list(Side)))
def test_executing_orders_never_changes_nav_at_market_prices(
    factor: float, qty: int, side: Side
) -> None:
    pe, ex, gate = rig()
    run(gate, ex, order(30, oid="seed"))  # give the client something to sell
    nav_before = pe.total_nav_paise("C1", QUOTES)
    run(gate, ex, order(qty, price=max(100, int(150_000 * factor)), oid="X", side=side))
    assert pe.total_nav_paise("C1", QUOTES) == nav_before


# ---------------------------------------------------------------- stale approvals


def test_a_second_approval_on_the_same_state_is_refused_at_execution() -> None:
    pe, ex, gate = rig()
    assert run(gate, ex, order(10, oid="B"))
    sell_a = gate.evaluate(order(10, oid="SA", side=Side.SELL)).approved_order
    sell_b = gate.evaluate(order(10, oid="SB", side=Side.SELL)).approved_order
    assert sell_a is not None and sell_b is not None
    ex.execute(sell_a)
    with pytest.raises(RuntimeError, match="Stale"):
        ex.execute(sell_b)
    assert pe.get_portfolio("C1").holdings == {}
    assert IndependentAuditor().verify_portfolio(CLIENT, pe.get_portfolio("C1"), QUOTES) == []


def test_state_version_advances_once_per_executed_order_only() -> None:
    pe, ex, gate = rig()
    assert pe.state_version == 0
    gate.evaluate(order(10))
    gate.evaluate(order(10_000, oid="big"))  # rejected
    assert pe.state_version == 0
    assert run(gate, ex, order(10, oid="B1"))
    assert pe.state_version == 1
    assert not run(gate, ex, order(10_000, oid="big2"))
    assert pe.state_version == 1


def test_approval_records_the_state_version_it_was_checked_against() -> None:
    pe, ex, gate = rig()
    first = gate.evaluate(order(5, oid="A")).approved_order
    assert first is not None and first.source_state_version == 0
    ex.execute(first)
    second = gate.evaluate(order(5, oid="B")).approved_order
    assert second is not None and second.source_state_version == 1


def test_reevaluating_after_a_state_change_yields_a_fresh_valid_approval() -> None:
    _, ex, gate = rig()
    stale = gate.evaluate(order(5, oid="A")).approved_order
    assert stale is not None
    assert run(gate, ex, order(5, oid="B"))
    with pytest.raises(RuntimeError):
        ex.execute(stale)
    fresh = gate.evaluate(order(5, oid="A2")).approved_order
    assert fresh is not None
    ex.execute(fresh)


def test_any_executed_trade_invalidates_every_outstanding_approval() -> None:
    # The version counter is global (conservative): approvals for other clients go stale too.
    other = replace(CLIENT, client_id="C2")
    pe, ex, gate = rig([CLIENT, other])
    a = gate.evaluate(order(5, oid="A", client="C1")).approved_order
    b = gate.evaluate(order(5, oid="B", client="C2")).approved_order
    assert a is not None and b is not None
    ex.execute(a)
    with pytest.raises(RuntimeError):
        ex.execute(b)
    assert pe.get_portfolio("C2").holdings == {}


def test_a_stale_approval_leaves_the_portfolio_untouched() -> None:
    pe, ex, gate = rig()
    stale = gate.evaluate(order(5, oid="A")).approved_order
    assert stale is not None
    assert run(gate, ex, order(7, oid="B"))
    snapshot = (pe.get_portfolio("C1").cash_paise, dict(pe.get_portfolio("C1").holdings))
    count = ex.executed_count
    with pytest.raises(RuntimeError):
        ex.execute(stale)
    assert (pe.get_portfolio("C1").cash_paise, pe.get_portfolio("C1").holdings) == snapshot
    assert ex.executed_count == count


# ---------------------------------------------------------------- exact (integer) basis points


def snap(**overrides: Any) -> PostTradeSnapshot:
    base = PostTradeSnapshot(
        client_id="C1",
        cash_paise=0,
        nav_paise=1_000_000,
        issuer_values_paise={"INFY": 100_000},
        sector_values_paise={"IT": 300_000},
        holdings_qty={"INFY": 1},
        trades_last_30d=1,
        days_to_next_withdrawal=None,
        client_horizon_days=1825,
        client_risk_band="aggressive",
        client_max_risk_score=5,
        client_min_rating_rank=1,
        client_max_issuer_bps=1000,
        client_max_sector_bps=3000,
        client_max_monthly_trades=25,
        restricted_assets=frozenset(),
        restricted_issuers=frozenset(),
        downgraded_assets=frozenset(),
        asset_id="INFY",
        issuer_id="INFY",
        sector="IT",
        asset_class="EQUITY",
        asset_risk_score=3,
        asset_rating_rank=5,
        asset_maturity_days=None,
        order_qty=1,
        order_side=Side.BUY,
        lot_size=1,
        price_paise=100_000,
        market_day=10,
        last_trade_day=10,
        is_market_data_valid=True,
    )
    return replace(base, **overrides)


@pytest.mark.parametrize(
    ("value", "violates"), [(100_000, False), (100_001, True), (100_050, True), (99_999, False)]
)
def test_r1_is_exact_to_a_single_paisa(value: int, violates: bool) -> None:
    result = eval_r1_single_issuer(snap(issuer_values_paise={"INFY": value}), {})
    assert (result is not None) is violates


@pytest.mark.parametrize(("value", "violates"), [(300_000, False), (300_001, True)])
def test_r2_is_exact_to_a_single_paisa(value: int, violates: bool) -> None:
    result = eval_r2_max_sector(snap(sector_values_paise={"IT": value}), {})
    assert (result is not None) is violates


def test_independent_auditor_flags_a_fractional_basis_point_breach() -> None:
    from src.portfolio.models import ClientPortfolio

    quotes = {
        "INFY": MarketQuote("INFY", "INFY", "IT", "EQUITY", 100_050, 10, 10, 3, 5, None, True)
    }
    pf = ClientPortfolio("C1", 8_999_500, {"INFY": 10})  # issuer = 1,000,500 of 10,000,000
    breaches = IndependentAuditor().verify_portfolio(CLIENT, pf, quotes)
    assert any("issuer" in b for b in breaches)


# ---------------------------------------------------------------- policy files


@pytest.mark.parametrize(
    "name",
    [
        "rules.yaml",
        "client_profiles.yaml",
        "scenarios/base_2yr.yaml",
        "scenarios/crash_shock.yaml",
        "scenarios/downgrade_wave.yaml",
    ],
)
def test_policy_files_exist_and_are_non_empty_yaml(name: str) -> None:
    text = (Path("policies") / name).read_text(encoding="utf-8")
    assert text.strip() and yaml.safe_load(text) is not None
