from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from src.audit.ledger import IndependentAuditor
from src.clients.models import ClientProfile
from src.compliance.gate import ComplianceGate
from src.compliance.models import Side, TradeOrder
from src.execution.engine import ExecutionEngine
from src.portfolio.engine import PortfolioEngine
from src.portfolio.models import MarketQuote

POLICY: dict[str, Any] = yaml.safe_load(Path("policies/rules.yaml").read_text(encoding="utf-8"))


def _sample_quotes(day: int = 10) -> dict[str, MarketQuote]:
    return {
        "HDFCBANK": MarketQuote(
            "HDFCBANK", "HDFC", "FINANCIALS", "EQUITY", 150_000, day, day, 3, 5, None, True
        ),
        "GSEC2028": MarketQuote(
            "GSEC2028", "GOI", "SOVEREIGN", "G_SEC", 10_000, day, day, 1, 5, 365, True
        ),
        "NCD_BB_1": MarketQuote(
            "NCD_BB_1", "SHREE", "INFRA", "NCD", 100_000, day, day, 5, 1, 900, True
        ),
    }


def _sample_client() -> ClientProfile:
    return ClientProfile(
        client_id="CLT-PROP",
        name="Property Test Client",
        account_type="RETIREE",
        risk_band="moderate",
        max_risk_score=3,
        min_rating_rank=3,
        horizon_days=730,
        initial_cash_paise=100_000_000,
        max_issuer_bps=1000,
        max_sector_bps=3000,
        max_monthly_trades=20,
        restricted_assets=frozenset({"NCD_BB_1"}),
        restricted_issuers=frozenset(),
        withdrawal_schedule_days=(25,),
    )


@settings(max_examples=100)
@given(
    asset_id=st.sampled_from(["HDFCBANK", "GSEC2028", "NCD_BB_1"]),
    side=st.sampled_from([Side.BUY, Side.SELL]),
    qty=st.integers(min_value=-5, max_value=2000),
    price_paise=st.integers(min_value=0, max_value=300_000),
    stale_offset=st.integers(min_value=0, max_value=5),
)
def test_any_approved_order_preserves_zero_breaches(
    asset_id: str,
    side: Side,
    qty: int,
    price_paise: int,
    stale_offset: int,
) -> None:
    client = _sample_client()
    quotes = _sample_quotes(day=10)
    pe = PortfolioEngine([client])
    ex = ExecutionEngine(pe)
    aud = IndependentAuditor()
    gate = ComplianceGate(POLICY, lambda o: pe.build_post_trade_snapshot(o, quotes))

    q = quotes[asset_id]
    order = TradeOrder(
        order_id="PROP-1",
        client_id=client.client_id,
        asset_id=asset_id,
        issuer_id=q.issuer_id,
        sector=q.sector,
        asset_class=q.asset_class,  # type: ignore[arg-type]
        side=side,
        quantity=qty,
        price_paise=price_paise,
        market_day=10,
        last_trade_day=10 - stale_offset,
        lot_size=10 if asset_id == "GSEC2028" else 1,
        risk_score=q.risk_score,
        maturity_days=q.maturity_days,
    )
    decision = gate.evaluate(order)
    if decision.approved and decision.approved_order is not None:
        ex.execute(decision.approved_order)
        assert aud.verify_portfolio(client, pe.get_portfolio(client.client_id), quotes) == []


class PortfolioComplianceMachine(RuleBasedStateMachine):
    @initialize()
    def init_state(self) -> None:
        self.client = _sample_client()
        self.day = 1
        self.quotes = _sample_quotes(self.day)
        self.pe = PortfolioEngine([self.client])
        self.ex = ExecutionEngine(self.pe)
        self.aud = IndependentAuditor()
        self.gate = ComplianceGate(
            POLICY, lambda o: self.pe.build_post_trade_snapshot(o, self.quotes)
        )
        self.seq = 0

    @rule(
        asset_id=st.sampled_from(["HDFCBANK", "GSEC2028", "NCD_BB_1"]),
        side=st.sampled_from([Side.BUY, Side.SELL]),
        qty=st.integers(min_value=1, max_value=500),
    )
    def submit_order(self, asset_id: str, side: Side, qty: int) -> None:
        self.seq += 1
        q = self.quotes[asset_id]
        order = TradeOrder(
            order_id=f"SM-{self.seq}",
            client_id=self.client.client_id,
            asset_id=asset_id,
            issuer_id=q.issuer_id,
            sector=q.sector,
            asset_class=q.asset_class,  # type: ignore[arg-type]
            side=side,
            quantity=qty,
            price_paise=q.price_paise,
            market_day=self.day,
            last_trade_day=self.day,
            lot_size=10 if asset_id == "GSEC2028" else 1,
            risk_score=q.risk_score,
            maturity_days=q.maturity_days,
        )
        decision = self.gate.evaluate(order)
        if decision.approved and decision.approved_order is not None:
            self.ex.execute(decision.approved_order)

    @invariant()
    def portfolio_always_compliant(self) -> None:
        port = self.pe.get_portfolio(self.client.client_id)
        assert port.cash_paise >= 0
        assert self.aud.verify_portfolio(self.client, port, self.quotes) == []


TestPortfolioStateMachine = PortfolioComplianceMachine.TestCase
