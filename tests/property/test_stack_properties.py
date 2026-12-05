"""Property-based tests that exercise the full gate -> execution -> auditor stack."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from src.audit.ledger import HashChainedAuditLog, IndependentAuditor
from src.clients.generator import generate_client_profiles
from src.clients.models import ClientProfile
from src.compliance.gate import ComplianceGate
from src.compliance.models import GateDecision, RuleViolation, Side, TradeOrder
from src.execution.engine import ExecutionEngine
from src.portfolio.engine import PortfolioEngine
from src.portfolio.models import MarketQuote
from src.simulator.market import MarketSimulator

POLICY: dict[str, Any] = yaml.safe_load(Path("policies/rules.yaml").read_text(encoding="utf-8"))
FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])

ASSETS = ["HDFCBANK", "INFY", "RELIANCE", "ITC", "GSEC2028", "NCD_AAA_1", "NCD_AA_1", "NCD_BB_1"]


def quotes_for_day(day: int) -> dict[str, MarketQuote]:
    return MarketSimulator(seed=3, total_days=max(day, 1)).generate_horizon()[day - 1].quotes


QUOTES = quotes_for_day(50)


def order_for(
    client_id: str, asset: str, side: Side, qty: int, oid: str, day: int = 50
) -> TradeOrder:
    q = QUOTES[asset]
    return TradeOrder(
        order_id=oid,
        client_id=client_id,
        asset_id=asset,
        issuer_id=q.issuer_id,
        sector=q.sector,
        asset_class=cast(Literal["EQUITY", "G_SEC", "NCD"], q.asset_class),
        side=side,
        quantity=qty,
        price_paise=q.price_paise,
        market_day=day,
        last_trade_day=q.last_trade_day,
        lot_size=10 if asset == "GSEC2028" else 1,
        risk_score=q.risk_score,
        maturity_days=q.maturity_days,
    )


def build(client: ClientProfile) -> tuple[PortfolioEngine, ExecutionEngine, ComplianceGate]:
    pe = PortfolioEngine([client])
    gate = ComplianceGate(POLICY, lambda o: pe.build_post_trade_snapshot(o, QUOTES))
    return pe, ExecutionEngine(pe), gate


client_strategy = st.builds(
    lambda i, n: generate_client_profiles(n, seed=i)[-1],
    st.integers(0, 10_000),
    st.integers(1, 40),
)

order_strategy = st.tuples(
    st.sampled_from(ASSETS),
    st.sampled_from([Side.BUY, Side.SELL]),
    st.integers(1, 5_000),
)


@FAST
@given(client=client_strategy, ops=st.lists(order_strategy, min_size=1, max_size=40))
def test_auditor_is_clean_after_every_approved_order_for_any_client(
    client: ClientProfile, ops: list[tuple[str, Side, int]]
) -> None:
    pe, ex, gate = build(client)
    auditor = IndependentAuditor()
    for i, (asset, side, qty) in enumerate(ops):
        lot = 10 if asset == "GSEC2028" else 1
        d = gate.evaluate(order_for(client.client_id, asset, side, qty * lot, f"P{i}"))
        if d.approved_order is not None:
            ex.execute(d.approved_order)
        assert auditor.verify_portfolio(client, pe.get_portfolio(client.client_id), QUOTES) == []
        assert pe.get_portfolio(client.client_id).cash_paise >= 0


@FAST
@given(client=client_strategy, asset=st.sampled_from(ASSETS), qty=st.integers(1, 100_000))
def test_a_repaired_quantity_is_always_approved_and_never_larger_than_requested(
    client: ClientProfile, asset: str, qty: int
) -> None:
    _, _, gate = build(client)
    lot = 10 if asset == "GSEC2028" else 1
    d = gate.evaluate(order_for(client.client_id, asset, Side.BUY, qty * lot, "R"))
    if d.approved or d.repair is None or not d.repair.repairable:
        return
    best = d.repair.repaired_quantity
    assert best is not None and 0 < best <= qty * lot and best % lot == 0
    assert gate.evaluate(order_for(client.client_id, asset, Side.BUY, best, "R2")).approved


@FAST
@given(client=client_strategy, asset=st.sampled_from(ASSETS), qty=st.integers(1, 100_000))
def test_repair_is_maximal_one_more_lot_is_rejected_when_the_order_was_cut(
    client: ClientProfile, asset: str, qty: int
) -> None:
    _, _, gate = build(client)
    lot = 10 if asset == "GSEC2028" else 1
    d = gate.evaluate(order_for(client.client_id, asset, Side.BUY, qty * lot, "R"))
    if d.approved or d.repair is None or not d.repair.repairable:
        return
    best = d.repair.repaired_quantity
    assert best is not None
    if best + lot <= qty * lot:
        assert not gate.evaluate(
            order_for(client.client_id, asset, Side.BUY, best + lot, "R3")
        ).approved


@FAST
@given(client=client_strategy, asset=st.sampled_from(ASSETS), qty=st.integers(1, 5_000))
def test_gate_decision_is_deterministic_and_side_effect_free(
    client: ClientProfile, asset: str, qty: int
) -> None:
    pe, _, gate = build(client)
    o = order_for(client.client_id, asset, Side.BUY, qty, "D")
    before = (
        pe.get_portfolio(client.client_id).cash_paise,
        dict(pe.get_portfolio(client.client_id).holdings),
    )
    d1, d2 = gate.evaluate(o), gate.evaluate(o)
    after = (
        pe.get_portfolio(client.client_id).cash_paise,
        dict(pe.get_portfolio(client.client_id).holdings),
    )
    assert (d1.approved, d1.violations, d1.repair) == (d2.approved, d2.violations, d2.repair)
    assert before == after


@FAST
@given(client=client_strategy, asset=st.sampled_from(ASSETS), qty=st.integers(1, 5_000))
def test_approved_decisions_never_carry_violations_and_rejections_always_do(
    client: ClientProfile, asset: str, qty: int
) -> None:
    _, _, gate = build(client)
    d = gate.evaluate(order_for(client.client_id, asset, Side.BUY, qty, "V"))
    assert (d.approved and d.violations == () and d.approved_order is not None) or (
        not d.approved and len(d.violations) > 0 and d.approved_order is None
    )


@FAST
@given(
    client=client_strategy,
    asset=st.sampled_from(ASSETS),
    qty=st.integers(1, 1_000),
    price_factor=st.floats(0.0, 0.5),
)
def test_prices_below_the_floor_are_never_approved(
    client: ClientProfile, asset: str, qty: int, price_factor: float
) -> None:
    _, _, gate = build(client)
    base = order_for(client.client_id, asset, Side.BUY, qty, "F")
    cheap = replace(base, price_paise=min(99, int(base.price_paise * price_factor)))
    assert gate.evaluate(cheap).approved is False


@FAST
@given(
    client=client_strategy,
    asset=st.sampled_from(ASSETS),
    qty=st.integers(1, 1_000),
    age=st.integers(2, 400),
)
def test_stale_quotes_are_never_approved(
    client: ClientProfile, asset: str, qty: int, age: int
) -> None:
    _, _, gate = build(client)
    base = order_for(client.client_id, asset, Side.BUY, qty, "S")
    assert gate.evaluate(replace(base, last_trade_day=base.market_day - age)).approved is False


@FAST
@given(client=client_strategy, asset=st.sampled_from(ASSETS), qty=st.integers(1, 1_000))
def test_orders_for_restricted_assets_are_never_approved(
    client: ClientProfile, asset: str, qty: int
) -> None:
    restricted = replace(client, restricted_assets=frozenset({asset}))
    _, _, gate = build(restricted)
    assert gate.evaluate(order_for(client.client_id, asset, Side.BUY, qty, "X")).approved is False


@FAST
@given(
    st.lists(
        st.tuples(st.booleans(), st.lists(st.sampled_from(["R1", "R2", "R5"]), max_size=3)),
        min_size=1,
        max_size=30,
    ),
    st.data(),
)
def test_any_single_field_tamper_of_any_record_breaks_the_chain(
    entries: list[tuple[bool, list[str]]], data: st.DataObject
) -> None:
    log = HashChainedAuditLog()
    for i, (ok, rules) in enumerate(entries):
        log.append(
            order_for("CLT-001", "INFY", Side.BUY, 1, f"A{i}", day=i + 1),
            GateDecision(ok, None, tuple(RuleViolation(r, "x") for r in rules), None),
        )
    assert log.verify_integrity()
    idx = data.draw(st.integers(0, len(entries) - 1))
    rec = log._records[idx]
    field = data.draw(st.sampled_from(["order_id", "client_id", "market_day", "approved", "seq"]))
    new: Any
    if field == "approved":
        new = not rec.approved
    elif field in ("market_day", "seq"):
        new = getattr(rec, field) + 1
    else:
        new = getattr(rec, field) + "!"
    log._records[idx] = replace(rec, **{field: new})
    assert not log.verify_integrity()


@FAST
@given(seed=st.integers(0, 50_000), days=st.integers(1, 60))
def test_simulator_is_deterministic_for_any_seed(seed: int, days: int) -> None:
    a = MarketSimulator(seed=seed, total_days=days).generate_horizon()
    b = MarketSimulator(seed=seed, total_days=days).generate_horizon()
    assert [s.quotes for s in a] == [s.quotes for s in b]


@FAST
@given(count=st.integers(1, 120), seed=st.integers(0, 10_000))
def test_generated_profiles_are_always_valid(count: int, seed: int) -> None:
    clients = generate_client_profiles(count, seed)
    assert len(clients) == count == len({c.client_id for c in clients})
    assert all(c.initial_cash_paise >= 0 and c.max_issuer_bps > 0 for c in clients)


class MultiClientMachine(RuleBasedStateMachine):
    """Random interleaving of orders across several clients; auditor must stay clean for all."""

    def __init__(self) -> None:
        super().__init__()
        self.clients = generate_client_profiles(6, seed=99)
        self.pe = PortfolioEngine(self.clients)
        self.ex = ExecutionEngine(self.pe)
        self.gate = ComplianceGate(POLICY, lambda o: self.pe.build_post_trade_snapshot(o, QUOTES))
        self.auditor = IndependentAuditor()
        self.counter = 0

    @initialize()
    def start(self) -> None:
        self.counter = 0

    @rule(
        idx=st.integers(0, 5),
        asset=st.sampled_from(ASSETS),
        side=st.sampled_from([Side.BUY, Side.SELL]),
        qty=st.integers(1, 3_000),
    )
    def trade(self, idx: int, asset: str, side: Side, qty: int) -> None:
        self.counter += 1
        lot = 10 if asset == "GSEC2028" else 1
        d = self.gate.evaluate(
            order_for(self.clients[idx].client_id, asset, side, qty * lot, f"M{self.counter}")
        )
        if d.approved_order is not None:
            self.ex.execute(d.approved_order)

    @invariant()
    def no_client_is_ever_in_breach(self) -> None:
        for c in self.clients:
            assert (
                self.auditor.verify_portfolio(c, self.pe.get_portfolio(c.client_id), QUOTES) == []
            )


MultiClientMachine.TestCase.settings = settings(
    max_examples=40, stateful_step_count=40, deadline=None
)
TestMultiClientMachine = MultiClientMachine.TestCase
