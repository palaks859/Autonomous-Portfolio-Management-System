"""PortfolioEngine accounting, HashChainedAuditLog tamper detection, IndependentAuditor checks."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.audit.ledger import AuditRecord, HashChainedAuditLog, IndependentAuditor
from src.clients.models import ClientProfile
from src.compliance.models import (
    _ISSUER_SECRET,
    ApprovedOrder,
    GateDecision,
    RepairSuggestion,
    RuleViolation,
    Side,
    TradeOrder,
    _GateToken,
)
from src.portfolio.engine import PortfolioEngine
from src.portfolio.models import ClientPortfolio, MarketQuote

CLIENT = ClientProfile(
    client_id="C1",
    name="Test",
    account_type="RETIREE",
    risk_band="moderate",
    max_risk_score=3,
    min_rating_rank=3,
    horizon_days=730,
    initial_cash_paise=10_000_000,
    max_issuer_bps=1000,
    max_sector_bps=3000,
    max_monthly_trades=25,
    restricted_assets=frozenset({"BAD"}),
    restricted_issuers=frozenset({"BADCO"}),
    withdrawal_schedule_days=(20, 100),
)


def quote(
    aid: str = "INFY",
    issuer: str = "INFY",
    sector: str = "IT",
    price: int = 100_000,
    risk: int = 3,
    valid: bool = True,
    cls: str = "EQUITY",
) -> MarketQuote:
    return MarketQuote(aid, issuer, sector, cls, price, 10, 10, risk, 5, None, valid)


def order(
    aid: str = "INFY",
    qty: int = 10,
    side: Side = Side.BUY,
    day: int = 10,
    oid: str = "O1",
    price: int = 100_000,
) -> TradeOrder:
    return TradeOrder(
        order_id=oid,
        client_id="C1",
        asset_id=aid,
        issuer_id="INFY",
        sector="IT",
        asset_class="EQUITY",
        side=side,
        quantity=qty,
        price_paise=price,
        market_day=day,
        last_trade_day=day,
        risk_score=3,
    )


def approved(o: TradeOrder, version: int = 0) -> ApprovedOrder:
    token = _GateToken(_ISSUER_SECRET)
    return ApprovedOrder(o, 0, 0, "1.0.0", _token=token, source_state_version=version)


# ---------------------------------------------------------------- PortfolioEngine


def test_initial_state_is_cash_only() -> None:
    pe = PortfolioEngine([CLIENT])
    p = pe.get_portfolio("C1")
    assert p.cash_paise == 10_000_000 and p.holdings == {} and p.trade_days_history == []
    assert pe.total_nav_paise("C1", {}) == 10_000_000


def test_unknown_client_raises_key_error() -> None:
    with pytest.raises(KeyError):
        PortfolioEngine([CLIENT]).get_portfolio("NOPE")


def test_nav_is_cash_plus_marked_to_market_holdings() -> None:
    pe = PortfolioEngine([CLIENT])
    pe.apply_approved_order(approved(order(qty=10)))
    assert pe.total_nav_paise("C1", {"INFY": quote(price=100_000)}) == 10_000_000
    assert pe.total_nav_paise("C1", {"INFY": quote(price=120_000)}) == 10_200_000
    assert pe.total_nav_paise("C1", {"INFY": quote(price=80_000)}) == 9_800_000


def test_snapshot_buy_and_sell_math() -> None:
    pe = PortfolioEngine([CLIENT])
    qs = {"INFY": quote()}
    s = pe.build_post_trade_snapshot(order(qty=10), qs)
    assert s.cash_paise == 10_000_000 - 1_000_000
    assert s.nav_paise == 10_000_000
    assert s.holdings_qty == {"INFY": 10}
    assert s.issuer_values_paise == {"INFY": 1_000_000}
    assert s.sector_values_paise == {"IT": 1_000_000}
    assert s.trades_last_30d == 1

    pe.apply_approved_order(approved(order(qty=10)))
    s2 = pe.build_post_trade_snapshot(order(qty=4, side=Side.SELL, oid="O2"), qs)
    assert s2.cash_paise == 9_000_000 + 400_000
    assert s2.holdings_qty == {"INFY": 6}


def test_snapshot_never_mutates_live_state() -> None:
    pe = PortfolioEngine([CLIENT])
    qs = {"INFY": quote()}
    pe.apply_approved_order(approved(order(qty=5)))
    before = (pe.get_portfolio("C1").cash_paise, dict(pe.get_portfolio("C1").holdings))
    for _ in range(3):
        pe.build_post_trade_snapshot(order(qty=100, oid="X"), qs)
        pe.build_post_trade_snapshot(order(qty=1, side=Side.SELL, oid="Y"), qs)
    assert (pe.get_portfolio("C1").cash_paise, pe.get_portfolio("C1").holdings) == before


def test_snapshot_raises_on_missing_or_invalid_quote() -> None:
    pe = PortfolioEngine([CLIENT])
    with pytest.raises(ValueError):
        pe.build_post_trade_snapshot(order(), {})
    with pytest.raises(ValueError):
        pe.build_post_trade_snapshot(order(), {"INFY": quote(valid=False)})


def test_snapshot_raises_when_a_held_asset_has_no_quote() -> None:
    pe = PortfolioEngine([CLIENT])
    pe.apply_approved_order(approved(order(aid="INFY", qty=5)))
    with pytest.raises(ValueError):
        pe.build_post_trade_snapshot(order(aid="ITC", oid="O2"), {"ITC": quote(aid="ITC")})


@pytest.mark.parametrize(("history_day", "expected"), [(10, 2), (40, 2), (9, 1), (0, 1)])
def test_trade_count_window_is_thirty_days_inclusive(history_day: int, expected: int) -> None:
    pe = PortfolioEngine([CLIENT])
    pe.get_portfolio("C1").trade_days_history.append(history_day)
    s = pe.build_post_trade_snapshot(order(day=40), {"INFY": quote()})
    assert s.trades_last_30d == expected  # prior trades inside the window, plus this one


@pytest.mark.parametrize(("day", "expected"), [(1, 19), (20, 0), (21, 79), (100, 0), (101, None)])
def test_days_to_next_withdrawal(day: int, expected: int | None) -> None:
    pe = PortfolioEngine([CLIENT])
    s = pe.build_post_trade_snapshot(order(day=day), {"INFY": quote()})
    assert s.days_to_next_withdrawal == expected


def test_snapshot_copies_client_constraints() -> None:
    s = PortfolioEngine([CLIENT]).build_post_trade_snapshot(order(), {"INFY": quote()})
    assert s.client_max_risk_score == 3 and s.client_min_rating_rank == 3
    assert s.client_max_issuer_bps == 1000 and s.client_max_sector_bps == 3000
    assert s.restricted_assets == frozenset({"BAD"})
    assert s.restricted_issuers == frozenset({"BADCO"})


def test_apply_order_keeps_integer_paise_exact() -> None:
    pe = PortfolioEngine([CLIENT])
    pe.apply_approved_order(approved(order(qty=3, price=33_333)))
    p = pe.get_portfolio("C1")
    assert isinstance(p.cash_paise, int) and p.cash_paise == 10_000_000 - 3 * 33_333


# ---------------------------------------------------------------- HashChainedAuditLog


def decision(ok: bool, rules: tuple[str, ...] = (), repaired: int | None = None) -> GateDecision:
    return GateDecision(
        approved=ok,
        approved_order=None,
        violations=tuple(RuleViolation(r, "x") for r in rules),
        repair=None if repaired is None else RepairSuggestion(True, repaired, "r"),
    )


def make_log(n: int = 5) -> HashChainedAuditLog:
    log = HashChainedAuditLog()
    for i in range(n):
        ok = i % 2 == 0
        log.append(
            order(oid=f"O{i}", day=i + 1),
            decision(ok, () if ok else ("R1", "R2"), None if ok else 7),
        )
    return log


def test_empty_log_is_valid_and_head_is_genesis() -> None:
    log = HashChainedAuditLog()
    assert log.verify_integrity() is True
    assert log.head_hash == HashChainedAuditLog.GENESIS_HASH == "0" * 64
    assert log.records == ()


def test_records_are_chained_and_sequenced() -> None:
    log = make_log(4)
    recs = log.records
    assert [r.seq for r in recs] == [1, 2, 3, 4]
    assert recs[0].prev_hash == HashChainedAuditLog.GENESIS_HASH
    for prev, cur in zip(recs, recs[1:], strict=False):
        assert cur.prev_hash == prev.entry_hash
    assert log.head_hash == recs[-1].entry_hash
    assert len({r.entry_hash for r in recs}) == 4
    assert log.verify_integrity() is True


def test_same_inputs_give_the_same_head_hash() -> None:
    assert make_log(6).head_hash == make_log(6).head_hash


def test_a_different_order_gives_a_different_head_hash() -> None:
    a, b = HashChainedAuditLog(), HashChainedAuditLog()
    a.append(order(oid="A"), decision(True))
    a.append(order(oid="B"), decision(False, ("R1",)))
    b.append(order(oid="B"), decision(False, ("R1",)))
    b.append(order(oid="A"), decision(True))
    assert a.head_hash != b.head_hash


def test_record_captures_decision_details() -> None:
    log = HashChainedAuditLog()
    rec = log.append(order(oid="Z"), decision(False, ("R1", "R5"), repaired=12))
    assert rec.approved is False
    assert rec.violations == ("R1", "R5") and rec.repaired_quantity == 12
    assert rec.order_id == "Z" and rec.client_id == "C1" and rec.source_agent == "trader"


TAMPERS: list[tuple[str, dict[str, Any]]] = [
    ("approved", {"approved": False}),
    ("violations", {"violations": ("R9",)}),
    ("repaired", {"repaired_quantity": 999}),
    ("order_id", {"order_id": "FORGED"}),
    ("client_id", {"client_id": "OTHER"}),
    ("market_day", {"market_day": 9_999}),
    ("source_agent", {"source_agent": "red_team"}),
    ("seq", {"seq": 42}),
    ("prev_hash", {"prev_hash": "f" * 64}),
    ("entry_hash", {"entry_hash": "f" * 64}),
]


@pytest.mark.parametrize(("name", "changes"), TAMPERS, ids=[t[0] for t in TAMPERS])
@pytest.mark.parametrize("index", [0, 2, 4])
def test_modifying_any_field_of_any_record_is_detected(
    name: str, changes: dict[str, Any], index: int
) -> None:
    log = make_log(5)
    log._records[index] = replace(log._records[index], **changes)
    assert log.verify_integrity() is False


def test_deleting_a_middle_record_is_detected() -> None:
    log = make_log(5)
    del log._records[2]
    assert log.verify_integrity() is False


def test_reordering_records_is_detected() -> None:
    log = make_log(5)
    log._records[1], log._records[2] = log._records[2], log._records[1]
    assert log.verify_integrity() is False


def test_inserting_a_forged_record_is_detected() -> None:
    log = make_log(4)
    fake: AuditRecord = replace(log._records[1], order_id="INSERTED")
    log._records.insert(2, fake)
    assert log.verify_integrity() is False


def test_truncating_the_tail_is_only_detectable_against_a_published_head_hash() -> None:
    log = make_log(5)
    published_head = log.head_hash
    del log._records[-2:]
    assert log.verify_integrity() is True  # a shorter chain is still internally consistent
    assert log.head_hash != published_head  # ...but the anchored head exposes the cut


# ---------------------------------------------------------------- IndependentAuditor


def audit(
    holdings: dict[str, int], cash: int, quotes: dict[str, MarketQuote], c: ClientProfile = CLIENT
) -> list[str]:
    return IndependentAuditor().verify_portfolio(c, ClientPortfolio("C1", cash, holdings), quotes)


def test_auditor_passes_a_compliant_portfolio() -> None:
    qs = {"INFY": quote(), "ITC": quote("ITC", "ITC", "FMCG", 50_000, 2)}
    assert audit({"INFY": 10, "ITC": 20}, 8_000_000, qs) == []


def test_auditor_passes_cash_only_and_zero_quantity_positions() -> None:
    assert audit({}, 10_000_000, {}) == []
    assert audit({"INFY": 0}, 10_000_000, {"INFY": quote()}) == []


def test_auditor_flags_negative_cash() -> None:
    assert any("negative cash" in b for b in audit({}, -1, {}))


def test_auditor_flags_negative_holding() -> None:
    assert any("negative holding" in b for b in audit({"INFY": -3}, 1_000_000, {"INFY": quote()}))


def test_auditor_flags_restricted_asset_and_restricted_issuer() -> None:
    qs = {"BAD": quote("BAD", "OKCO", "X", 1_000), "OK": quote("OK", "BADCO", "Y", 1_000)}
    breaches = audit({"BAD": 1, "OK": 1}, 10_000_000, qs)
    assert sum("restricted holding" in b for b in breaches) == 2


def test_auditor_flags_risk_score_above_client_limit() -> None:
    assert any("risk" in b for b in audit({"INFY": 1}, 10_000_000, {"INFY": quote(risk=4)}))


def test_auditor_flags_issuer_concentration_using_its_own_arithmetic() -> None:
    qs = {"INFY": quote(price=100_000)}
    assert audit({"INFY": 10}, 9_000_000, qs) == []  # exactly 1000 bps
    assert any("issuer" in b for b in audit({"INFY": 12}, 8_800_000, qs))  # 1200 bps


def test_auditor_flags_sector_concentration() -> None:
    qs = {
        "A": quote("A", "I1", "IT", 100_000),
        "B": quote("B", "I2", "IT", 100_000),
        "C": quote("C", "I3", "IT", 100_000),
        "D": quote("D", "I4", "IT", 100_000),
    }
    holdings = {"A": 9, "B": 9, "C": 9, "D": 9}  # four issuers at ~9% each = 36% in one sector
    breaches = audit(holdings, 6_400_000, qs)
    assert any("sector" in b for b in breaches)
    assert not any("issuer" in b for b in breaches)


def test_auditor_reports_every_breach_not_just_the_first() -> None:
    qs = {"BAD": quote("BAD", "BADCO", "IT", 500_000, risk=5)}
    breaches = audit({"BAD": 100}, -5, qs)
    assert len(breaches) >= 4  # negative cash, restricted, risk, issuer (and sector)


def test_auditor_handles_zero_nav_without_dividing_by_zero() -> None:
    assert audit({}, 0, {}) == []
