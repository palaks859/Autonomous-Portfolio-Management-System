from __future__ import annotations

from collections.abc import Callable

import pytest

from src.compliance.gate import ComplianceGate
from src.compliance.models import ApprovedOrder, GateDecision, Side, TradeOrder, _GateToken
from src.compliance.rules import PostTradeSnapshot


def _base_policy() -> dict[str, object]:
    return {
        "policy_version": "1.0.0",
        "rules": {
            "R1_max_single_issuer": {"enabled": True, "default_max_bps": 1000},
            "R2_max_sector_exposure": {"enabled": True, "default_max_bps": 3000},
            "R3_max_asset_risk_band": {"enabled": True},
            "R4_restricted_list": {"enabled": True},
            "R5_no_negative_cash_or_leverage": {"enabled": True},
            "R6_min_liquidity_buffer": {
                "enabled": True,
                "upcoming_withdrawal_window_days": 30,
                "extra_buffer_bps": 1000,
            },
            "R7_min_credit_rating": {"enabled": True},
            "R8_max_monthly_trades": {"enabled": True, "default_max_trades_per_30d": 25},
            "R9_bond_maturity_vs_horizon": {
                "enabled": True,
                "max_maturity_to_horizon_ratio": "1.0",
            },
            "R10_downgraded_holding_exit": {"enabled": True, "allow_reduce_or_exit_only": True},
            "R11_order_and_price_sanity": {
                "enabled": True,
                "max_stale_days": 1,
                "min_price_paise": 100,
            },
        },
    }


def _make_order(qty: int = 10, price_paise: int = 100_000, side: Side = Side.BUY) -> TradeOrder:
    return TradeOrder(
        order_id="ORD-1",
        client_id="CLT-1",
        asset_id="HDFCBANK",
        issuer_id="HDFC",
        sector="FINANCIALS",
        asset_class="EQUITY",
        side=side,
        quantity=qty,
        price_paise=price_paise,
        market_day=10,
        last_trade_day=10,
        lot_size=1,
        risk_score=2,
        credit_rating="AAA",
        maturity_days=None,
    )


def _snapshot_builder_factory(
    *,
    nav_paise: int = 1_000_000_000,
    initial_cash_paise: int = 500_000_000,
    force_fail: bool = False,
) -> Callable[[TradeOrder], PostTradeSnapshot]:
    def _build(order: TradeOrder) -> PostTradeSnapshot:
        if force_fail:
            raise RuntimeError("corrupt market feed")
        notional = order.quantity * order.price_paise
        cash_after = (
            initial_cash_paise - notional
            if order.side == Side.BUY
            else initial_cash_paise + notional
        )
        issuer_val = notional if order.side == Side.BUY else 0
        return PostTradeSnapshot(
            client_id=order.client_id,
            cash_paise=cash_after,
            nav_paise=nav_paise,
            issuer_values_paise={order.issuer_id: issuer_val},
            sector_values_paise={order.sector: issuer_val},
            holdings_qty={order.asset_id: order.quantity if order.side == Side.BUY else 0},
            trades_last_30d=1,
            days_to_next_withdrawal=None,
            client_horizon_days=1825,
            client_risk_band="moderate",
            client_max_risk_score=3,
            client_min_rating_rank=3,
            client_max_issuer_bps=1000,
            client_max_sector_bps=3000,
            client_max_monthly_trades=25,
            restricted_assets=frozenset(),
            restricted_issuers=frozenset(),
            downgraded_assets=frozenset(),
            asset_id=order.asset_id,
            issuer_id=order.issuer_id,
            sector=order.sector,
            asset_class=order.asset_class,
            asset_risk_score=order.risk_score,
            asset_rating_rank=5,
            asset_maturity_days=order.maturity_days,
            order_qty=order.quantity,
            order_side=order.side,
            lot_size=order.lot_size,
            price_paise=order.price_paise,
            market_day=order.market_day,
            last_trade_day=order.last_trade_day,
            is_market_data_valid=True,
        )

    return _build


def test_direct_approved_order_construction_is_blocked() -> None:
    order = _make_order()
    with pytest.raises(PermissionError):
        ApprovedOrder(
            order=order,
            post_trade_nav_paise=1_000_000,
            post_trade_cash_paise=500_000,
            policy_version="1.0.0",
            _token=object(),  # type: ignore[arg-type]
        )


def test_compliant_order_produces_approved_order() -> None:
    gate = ComplianceGate(_base_policy(), _snapshot_builder_factory())
    decision: GateDecision = gate.evaluate(_make_order(qty=50, price_paise=100_000))
    assert decision.approved is True
    assert decision.violations == ()
    assert isinstance(decision.approved_order, ApprovedOrder)
    assert isinstance(decision.approved_order._token, _GateToken)


def test_r1_breach_rejects_and_suggests_repair() -> None:
    gate = ComplianceGate(_base_policy(), _snapshot_builder_factory())
    decision = gate.evaluate(_make_order(qty=1500, price_paise=100_000))
    assert decision.approved is False
    assert decision.approved_order is None
    assert any(v.rule_id == "R1" for v in decision.violations)
    assert decision.repair is not None
    assert decision.repair.repairable is True
    assert decision.repair.repaired_quantity is not None
    assert decision.repair.repaired_quantity <= 1000


def test_fail_closed_on_snapshot_error() -> None:
    gate = ComplianceGate(_base_policy(), _snapshot_builder_factory(force_fail=True))
    decision = gate.evaluate(_make_order())
    assert decision.approved is False
    assert decision.approved_order is None
    assert any(v.rule_id == "GATE_FAIL_CLOSED" for v in decision.violations)
