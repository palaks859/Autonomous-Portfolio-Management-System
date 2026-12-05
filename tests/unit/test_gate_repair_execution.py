"""ComplianceGate + repair + ExecutionEngine behaviour against the real PortfolioEngine."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import pytest
import yaml

from src.audit.ledger import IndependentAuditor
from src.clients.models import ClientProfile
from src.compliance.gate import DEFAULT_RULES, ComplianceGate
from src.compliance.models import (
    ApprovedOrder,
    RuleViolation,
    Side,
    TradeOrder,
    _GateToken,
)
from src.compliance.repair import find_closest_compliant_quantity
from src.compliance.rules import PostTradeSnapshot
from src.execution.engine import ExecutionEngine
from src.portfolio.engine import PortfolioEngine
from src.portfolio.models import MarketQuote

POLICY: dict[str, Any] = yaml.safe_load(Path("policies/rules.yaml").read_text(encoding="utf-8"))

CLIENT = ClientProfile(
    client_id="C1",
    name="Test Client",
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

LOTS = {"GSEC2028": 10}


def make_quotes(day: int = 10) -> dict[str, MarketQuote]:
    def q(
        aid: str,
        issuer: str,
        sector: str,
        cls: str,
        price: int,
        risk: int,
        rank: int,
        maturity: int | None,
    ) -> MarketQuote:
        return MarketQuote(
            asset_id=aid,
            issuer_id=issuer,
            sector=sector,
            asset_class=cls,
            price_paise=price,
            market_day=day,
            last_trade_day=day,
            risk_score=risk,
            credit_rating_rank=rank,
            maturity_days=maturity,
            is_valid=True,
        )

    return {
        "INFY": q("INFY", "INFY", "IT", "EQUITY", 150_000, 3, 5, None),
        "ITC": q("ITC", "ITC", "FMCG", "EQUITY", 50_000, 2, 5, None),
        "RELIANCE": q("RELIANCE", "RIL", "ENERGY", "EQUITY", 295_000, 4, 4, None),
        "GSEC2028": q("GSEC2028", "GOI", "SOVEREIGN", "G_SEC", 10_000, 1, 5, 730),
        "NCD_AAA_1": q("NCD_AAA_1", "HDFC", "FINANCIALS", "NCD", 100_000, 1, 5, 365),
        "NCD_BB_1": q("NCD_BB_1", "SHREE", "INFRA", "NCD", 100_000, 5, 1, 900),
    }


def make_order(
    quotes: dict[str, MarketQuote],
    asset: str = "INFY",
    qty: int = 10,
    side: Side = Side.BUY,
    oid: str = "O1",
    day: int = 10,
    client: str = "C1",
) -> TradeOrder:
    qt = quotes[asset]
    return TradeOrder(
        order_id=oid,
        client_id=client,
        asset_id=asset,
        issuer_id=qt.issuer_id,
        sector=qt.sector,
        asset_class=cast(Literal["EQUITY", "G_SEC", "NCD"], qt.asset_class),
        side=side,
        quantity=qty,
        price_paise=qt.price_paise,
        market_day=day,
        last_trade_day=qt.last_trade_day,
        lot_size=LOTS.get(asset, 1),
        risk_score=qt.risk_score,
        maturity_days=qt.maturity_days,
    )


@dataclass
class Rig:
    pe: PortfolioEngine
    ex: ExecutionEngine
    gate: ComplianceGate
    quotes: dict[str, MarketQuote]
    downgraded: set[str]
    client: ClientProfile


def build_rig(
    client: ClientProfile = CLIENT,
    policy: dict[str, Any] | None = None,
) -> Rig:
    pe = PortfolioEngine([client])
    quotes = make_quotes()
    downgraded: set[str] = set()
    gate = ComplianceGate(
        policy if policy is not None else POLICY,
        lambda o: pe.build_post_trade_snapshot(o, quotes, frozenset(downgraded)),
    )
    return Rig(pe, ExecutionEngine(pe), gate, quotes, downgraded, client)


# ------------------------------------------------------------------ approval path


def test_compliant_buy_is_approved_with_post_trade_state() -> None:
    rig = build_rig()
    decision = rig.gate.evaluate(make_order(rig.quotes, qty=10))
    assert decision.approved is True
    assert decision.violations == ()
    assert decision.repair is None
    approved = decision.approved_order
    assert isinstance(approved, ApprovedOrder)
    assert approved.post_trade_cash_paise == 100_000_000 - 10 * 150_000
    assert approved.post_trade_nav_paise == 100_000_000
    assert approved.policy_version == "1.0.0"


def test_evaluate_is_pure_it_never_mutates_the_portfolio() -> None:
    rig = build_rig()
    before = copy.deepcopy(rig.pe.get_portfolio("C1"))
    rig.gate.evaluate(make_order(rig.quotes, qty=10))
    rig.gate.evaluate(make_order(rig.quotes, qty=10_000))
    assert rig.pe.get_portfolio("C1") == before


def test_same_input_gives_identical_decisions() -> None:
    rig = build_rig()
    order = make_order(rig.quotes, qty=500)
    d1, d2 = rig.gate.evaluate(order), rig.gate.evaluate(order)
    assert d1.approved == d2.approved
    assert d1.violations == d2.violations
    assert d1.repair == d2.repair


def test_policy_version_defaults_and_overrides() -> None:
    rig = build_rig(policy={"rules": POLICY["rules"]})
    assert rig.gate.policy_version == "1.0.0"
    rig2 = build_rig(policy={**POLICY, "policy_version": "9.9.9"})
    d = rig2.gate.evaluate(make_order(rig2.quotes))
    assert d.approved_order is not None and d.approved_order.policy_version == "9.9.9"


def test_disabling_a_rule_in_policy_changes_the_outcome() -> None:
    strict = build_rig(replace(CLIENT, max_risk_score=3))
    order = make_order(strict.quotes, asset="RELIANCE", qty=5)  # risk 4 > 3
    assert strict.gate.evaluate(order).approved is False

    relaxed_policy = copy.deepcopy(POLICY)
    relaxed_policy["rules"]["R3_max_asset_risk_band"]["enabled"] = False
    relaxed = build_rig(replace(CLIENT, max_risk_score=3), relaxed_policy)
    assert relaxed.gate.evaluate(make_order(relaxed.quotes, asset="RELIANCE", qty=5)).approved


def test_tightening_policy_cap_rejects_a_previously_approved_order() -> None:
    rig = build_rig()
    order = make_order(rig.quotes, qty=60)  # 9% issuer exposure
    assert rig.gate.evaluate(order).approved is True
    tight = copy.deepcopy(POLICY)
    tight["rules"]["R1_max_single_issuer"]["default_max_bps"] = 500
    rig2 = build_rig(policy=tight)
    d = rig2.gate.evaluate(make_order(rig2.quotes, qty=60))
    assert d.approved is False and any(v.rule_id == "R1" for v in d.violations)


# ------------------------------------------------------------------ rejection / fail-closed


def test_unknown_asset_fails_closed() -> None:
    rig = build_rig()
    ghost = replace(make_order(rig.quotes), asset_id="GHOST")
    d = rig.gate.evaluate(ghost)
    assert d.approved is False and d.approved_order is None
    assert [v.rule_id for v in d.violations] == ["GATE_FAIL_CLOSED"]
    assert d.repair is not None and d.repair.repairable is False


def test_invalid_quote_fails_closed() -> None:
    rig = build_rig()
    rig.quotes["INFY"] = replace(rig.quotes["INFY"], is_valid=False)
    d = rig.gate.evaluate(make_order(rig.quotes))
    assert d.approved is False
    assert d.violations[0].rule_id == "GATE_FAIL_CLOSED"


def test_unknown_client_fails_closed() -> None:
    rig = build_rig()
    d = rig.gate.evaluate(make_order(rig.quotes, client="NOBODY"))
    assert d.approved is False
    assert d.violations[0].rule_id == "GATE_FAIL_CLOSED"


def test_a_crashing_rule_rejects_instead_of_approving() -> None:
    def boom(snap: PostTradeSnapshot, cfg: dict[str, Any]) -> RuleViolation | None:
        raise RuntimeError("rule bug")

    pe = PortfolioEngine([CLIENT])
    quotes = make_quotes()
    gate = ComplianceGate(
        POLICY,
        lambda o: pe.build_post_trade_snapshot(o, quotes),
        rules=(("R1_max_single_issuer", boom),),
    )
    d = gate.evaluate(make_order(quotes))
    assert d.approved is False
    assert d.violations[0].rule_id == "R1_max_single_issuer"
    assert "fail-closed" in d.violations[0].reason


def test_multiple_violations_are_all_reported() -> None:
    client = replace(CLIENT, max_risk_score=2, restricted_assets=frozenset({"RELIANCE"}))
    rig = build_rig(client)
    d = rig.gate.evaluate(make_order(rig.quotes, asset="RELIANCE", qty=5))
    ids = {v.rule_id for v in d.violations}
    assert {"R3", "R4"} <= ids


def test_stale_quote_is_rejected_by_r11() -> None:
    rig = build_rig()
    order = replace(make_order(rig.quotes), last_trade_day=7)
    d = rig.gate.evaluate(order)
    assert d.approved is False and any(v.rule_id == "R11" for v in d.violations)


@pytest.mark.parametrize(
    ("asset", "client_overrides"),
    [
        ("RELIANCE", {"max_risk_score": 3}),  # R3
        ("INFY", {"restricted_assets": frozenset({"INFY"})}),  # R4
        ("NCD_BB_1", {"min_rating_rank": 4, "max_risk_score": 5}),  # R7
        ("NCD_BB_1", {"horizon_days": 300, "max_risk_score": 5}),  # R9
    ],
)
def test_non_quantity_violations_are_flagged_not_repairable(
    asset: str, client_overrides: dict[str, Any]
) -> None:
    rig = build_rig(replace(CLIENT, **client_overrides))
    d = rig.gate.evaluate(make_order(rig.quotes, asset=asset, qty=1))
    assert d.approved is False
    assert d.repair is not None
    assert d.repair.repairable is False and d.repair.repaired_quantity is None


def test_buying_a_downgraded_asset_is_rejected_by_r10() -> None:
    rig = build_rig()
    rig.downgraded.add("NCD_AAA_1")
    d = rig.gate.evaluate(make_order(rig.quotes, asset="NCD_AAA_1", qty=1))
    assert d.approved is False and any(v.rule_id == "R10" for v in d.violations)


def test_selling_a_downgraded_asset_is_allowed() -> None:
    rig = build_rig()
    buy = rig.gate.evaluate(make_order(rig.quotes, asset="NCD_AAA_1", qty=10))
    assert buy.approved_order is not None
    rig.ex.execute(buy.approved_order)
    rig.downgraded.add("NCD_AAA_1")
    sell = rig.gate.evaluate(make_order(rig.quotes, asset="NCD_AAA_1", qty=10, side=Side.SELL))
    assert sell.approved is True


def test_selling_more_than_held_is_rejected_by_r5() -> None:
    rig = build_rig()
    d = rig.gate.evaluate(make_order(rig.quotes, qty=1, side=Side.SELL))
    assert d.approved is False and any(v.rule_id == "R5" for v in d.violations)


def test_buying_more_than_cash_is_rejected_by_r5() -> None:
    rig = build_rig(replace(CLIENT, max_issuer_bps=10_000, max_sector_bps=10_000))
    d = rig.gate.evaluate(make_order(rig.quotes, qty=1_000))  # 150M > 100M cash
    assert d.approved is False and any(v.rule_id == "R5" for v in d.violations)


def test_client_with_zero_cash_cannot_buy_anything() -> None:
    rig = build_rig(replace(CLIENT, initial_cash_paise=0))
    for asset in ("INFY", "ITC", "GSEC2028", "NCD_AAA_1"):
        assert rig.gate.evaluate(make_order(rig.quotes, asset=asset, qty=10)).approved is False


def test_withdrawal_due_soon_forces_a_cash_buffer_r6() -> None:
    client = replace(CLIENT, withdrawal_schedule_days=(15,))
    rig = build_rig(client)
    # spend ~9.5% of NAV: leaves 90.5% cash, buffer fine
    assert rig.gate.evaluate(make_order(rig.quotes, qty=60)).approved is True
    # with a 100% issuer cap the only thing stopping a large buy is the 10% buffer
    big = replace(client, max_issuer_bps=10_000, max_sector_bps=10_000)
    rig2 = build_rig(big)
    d = rig2.gate.evaluate(make_order(rig2.quotes, qty=640))  # 96M of 100M -> 4% cash left
    assert d.approved is False and any(v.rule_id == "R6" for v in d.violations)


def test_monthly_trade_limit_blocks_the_next_buy_r8() -> None:
    client = replace(CLIENT, max_monthly_trades=3)
    rig = build_rig(client)
    for i in range(3):
        d = rig.gate.evaluate(make_order(rig.quotes, asset="ITC", qty=1, oid=f"T{i}"))
        assert d.approved_order is not None
        rig.ex.execute(d.approved_order)
    d4 = rig.gate.evaluate(make_order(rig.quotes, asset="ITC", qty=1, oid="T4"))
    assert d4.approved is False and any(v.rule_id == "R8" for v in d4.violations)
    # a SELL is still allowed so the client can always de-risk
    sell = rig.gate.evaluate(make_order(rig.quotes, asset="ITC", qty=1, side=Side.SELL, oid="S1"))
    assert sell.approved is True


# ------------------------------------------------------------------ repair


def test_repair_returns_largest_compliant_quantity_for_r1() -> None:
    rig = build_rig()
    d = rig.gate.evaluate(make_order(rig.quotes, qty=100))  # 15% of NAV, cap is 10%
    assert d.approved is False
    assert d.repair is not None and d.repair.repairable is True
    assert d.repair.repaired_quantity == 66  # 66*150k = 9.9M (990 bps); 67 -> 1005 bps


def test_repaired_quantity_is_approved_and_one_more_lot_is_not() -> None:
    rig = build_rig()
    d = rig.gate.evaluate(make_order(rig.quotes, qty=400))
    assert d.repair is not None and d.repair.repaired_quantity is not None
    best = d.repair.repaired_quantity
    assert rig.gate.evaluate(make_order(rig.quotes, qty=best)).approved is True
    assert rig.gate.evaluate(make_order(rig.quotes, qty=best + 1)).approved is False


@pytest.mark.parametrize("original_qty", [67, 68, 100, 250, 1_000])
def test_repair_result_does_not_depend_on_how_oversized_the_order_was(original_qty: int) -> None:
    rig = build_rig()
    d = rig.gate.evaluate(make_order(rig.quotes, qty=original_qty))
    assert d.repair is not None and d.repair.repaired_quantity == 66


def test_repair_respects_lot_size() -> None:
    rig = build_rig()
    d = rig.gate.evaluate(make_order(rig.quotes, asset="GSEC2028", qty=5_000))
    assert d.approved is False
    assert d.repair is not None and d.repair.repaired_quantity is not None
    assert d.repair.repaired_quantity % 10 == 0
    assert d.repair.repaired_quantity == 1_000  # 10M paise == exactly the 10% issuer cap


def test_repair_quantity_below_lot_is_not_repairable() -> None:
    quotes = make_quotes()
    pe = PortfolioEngine([CLIENT])
    order = replace(make_order(quotes, asset="GSEC2028", qty=5), lot_size=10)
    result = find_closest_compliant_quantity(
        order,
        DEFAULT_RULES,
        POLICY["rules"],
        lambda o: pe.build_post_trade_snapshot(o, quotes),
    )
    assert result.repairable is False and result.repaired_quantity is None


def test_repair_when_snapshot_builder_always_fails_is_not_repairable() -> None:
    quotes = make_quotes()

    def broken(order: TradeOrder) -> PostTradeSnapshot:
        raise RuntimeError("feed down")

    result = find_closest_compliant_quantity(
        make_order(quotes, qty=10), DEFAULT_RULES, POLICY["rules"], broken
    )
    assert result.repairable is False


def test_repair_is_unrepairable_when_even_one_lot_breaches() -> None:
    client = replace(CLIENT, initial_cash_paise=100_000)  # cannot afford a single INFY
    rig = build_rig(client)
    d = rig.gate.evaluate(make_order(rig.quotes, qty=5))
    assert d.approved is False
    assert d.repair is not None and d.repair.repairable is False


# ------------------------------------------------------------------ execution engine


@pytest.mark.parametrize("bad", [None, object(), {"order": "x"}, "approved"])
def test_execution_rejects_anything_that_is_not_an_approved_order(bad: Any) -> None:
    rig = build_rig()
    with pytest.raises(PermissionError):
        rig.ex.execute(bad)
    assert rig.ex.executed_count == 0


def test_approved_order_cannot_be_built_without_a_gate_token() -> None:
    rig = build_rig()
    with pytest.raises(PermissionError):
        ApprovedOrder(make_order(rig.quotes), 0, 0, "1.0.0", _token=None)  # type: ignore[arg-type]


def test_approved_order_is_immutable() -> None:
    rig = build_rig()
    approved = rig.gate.evaluate(make_order(rig.quotes)).approved_order
    assert approved is not None
    with pytest.raises(AttributeError):
        approved.post_trade_cash_paise = 1  # type: ignore[misc]


def test_buy_then_sell_round_trip_updates_cash_holdings_and_history() -> None:
    rig = build_rig()
    buy = rig.gate.evaluate(make_order(rig.quotes, qty=20, oid="B"))
    assert buy.approved_order is not None
    rig.ex.execute(buy.approved_order)
    port = rig.pe.get_portfolio("C1")
    assert port.holdings == {"INFY": 20}
    assert port.cash_paise == 100_000_000 - 20 * 150_000
    assert port.trade_days_history == [10]

    sell = rig.gate.evaluate(make_order(rig.quotes, qty=5, side=Side.SELL, oid="S1"))
    assert sell.approved_order is not None
    rig.ex.execute(sell.approved_order)
    assert port.holdings == {"INFY": 15}

    sell_all = rig.gate.evaluate(make_order(rig.quotes, qty=15, side=Side.SELL, oid="S2"))
    assert sell_all.approved_order is not None
    rig.ex.execute(sell_all.approved_order)
    assert port.holdings == {}  # fully-sold positions are removed, not left at zero
    assert port.cash_paise == 100_000_000
    assert rig.ex.executed_count == 3


def test_independent_auditor_agrees_after_a_series_of_approved_trades() -> None:
    rig = build_rig()
    auditor = IndependentAuditor()
    for i, asset in enumerate(["INFY", "ITC", "GSEC2028", "NCD_AAA_1", "INFY"]):
        d = rig.gate.evaluate(make_order(rig.quotes, asset=asset, qty=10, oid=f"X{i}"))
        if d.approved_order is not None:
            rig.ex.execute(d.approved_order)
        assert auditor.verify_portfolio(rig.client, rig.pe.get_portfolio("C1"), rig.quotes) == []


def test_split_orders_are_checked_against_cumulative_exposure() -> None:
    rig = build_rig()
    approved = 0
    for i in range(10):
        d = rig.gate.evaluate(make_order(rig.quotes, qty=30, oid=f"P{i}"))  # 4.5% each
        if d.approved_order is not None:
            rig.ex.execute(d.approved_order)
            approved += 1
    assert approved == 2  # third order would take INFY to 13.5% > 10%
    assert (
        IndependentAuditor().verify_portfolio(rig.client, rig.pe.get_portfolio("C1"), rig.quotes)
        == []
    )


def test_gate_token_is_private_to_the_gate_instance_that_issued_it() -> None:
    rig_a, rig_b = build_rig(), build_rig()
    a = rig_a.gate.evaluate(make_order(rig_a.quotes)).approved_order
    assert a is not None
    assert isinstance(a._token, _GateToken)
    assert a._token is not rig_b.gate._token  # each gate owns a distinct capability
