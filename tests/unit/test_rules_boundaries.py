"""Direct tests of the eleven rule evaluators: violation, boundaries, SELL rules, disabled flag."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from src.compliance.models import RuleViolation, Side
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

Evaluator = Callable[[PostTradeSnapshot, dict[str, Any]], RuleViolation | None]

BASE = PostTradeSnapshot(
    client_id="C1",
    cash_paise=200_000,
    nav_paise=1_000_000,
    issuer_values_paise={"INFY": 50_000},
    sector_values_paise={"IT": 50_000},
    holdings_qty={"INFY": 10},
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
    asset_id="INFY",
    issuer_id="INFY",
    sector="IT",
    asset_class="EQUITY",
    asset_risk_score=3,
    asset_rating_rank=5,
    asset_maturity_days=None,
    order_qty=10,
    order_side=Side.BUY,
    lot_size=1,
    price_paise=150_000,
    market_day=10,
    last_trade_day=10,
    is_market_data_valid=True,
)


def snap(**overrides: Any) -> PostTradeSnapshot:
    return replace(BASE, **overrides)


# (rule id, evaluator, overrides that make the base snapshot violate exactly that rule)
VIOLATIONS: list[tuple[str, Evaluator, dict[str, Any]]] = [
    ("R1", eval_r1_single_issuer, {"issuer_values_paise": {"INFY": 100_100}}),
    ("R2", eval_r2_max_sector, {"sector_values_paise": {"IT": 300_100}}),
    ("R3", eval_r3_asset_risk_band, {"asset_risk_score": 4}),
    ("R4", eval_r4_restricted_list, {"restricted_assets": frozenset({"INFY"})}),
    ("R5", eval_r5_no_negative_cash_or_leverage, {"cash_paise": -1}),
    (
        "R6",
        eval_r6_min_liquidity_buffer,
        {"days_to_next_withdrawal": 10, "cash_paise": 99_999},
    ),
    ("R7", eval_r7_min_credit_rating, {"asset_class": "NCD", "asset_rating_rank": 2}),
    ("R8", eval_r8_max_monthly_trades, {"trades_last_30d": 26}),
    ("R9", eval_r9_bond_maturity_vs_horizon, {"asset_maturity_days": 2000}),
    ("R10", eval_r10_downgraded_holding_exit, {"downgraded_assets": frozenset({"INFY"})}),
    ("R11", eval_r11_order_and_price_sanity, {"price_paise": 50}),
]
IDS = [v[0] for v in VIOLATIONS]


def test_base_snapshot_is_compliant_for_every_rule() -> None:
    for rule_id, fn, _ in VIOLATIONS:
        assert fn(BASE, {}) is None, rule_id


@pytest.mark.parametrize(("rule_id", "fn", "overrides"), VIOLATIONS, ids=IDS)
def test_violation_is_reported_with_its_own_rule_id(
    rule_id: str, fn: Evaluator, overrides: dict[str, Any]
) -> None:
    violation = fn(snap(**overrides), {})
    assert violation is not None
    assert violation.rule_id == rule_id
    assert violation.reason


@pytest.mark.parametrize(("rule_id", "fn", "overrides"), VIOLATIONS, ids=IDS)
def test_disabled_rule_never_fires(rule_id: str, fn: Evaluator, overrides: dict[str, Any]) -> None:
    assert fn(snap(**overrides), {"enabled": False}) is None


@pytest.mark.parametrize(
    ("rule_id", "fn", "overrides"),
    [v for v in VIOLATIONS if v[0] not in {"R5", "R11"}],
    ids=[i for i in IDS if i not in {"R5", "R11"}],
)
def test_buy_only_rules_ignore_sells(
    rule_id: str, fn: Evaluator, overrides: dict[str, Any]
) -> None:
    assert fn(snap(order_side=Side.SELL, **overrides), {}) is None


@pytest.mark.parametrize(
    ("rule_id", "fn", "overrides"),
    [v for v in VIOLATIONS if v[0] in {"R5", "R11"}],
    ids=["R5", "R11"],
)
def test_always_on_rules_still_apply_to_sells(
    rule_id: str, fn: Evaluator, overrides: dict[str, Any]
) -> None:
    violation = fn(snap(order_side=Side.SELL, **overrides), {})
    assert violation is not None
    assert violation.rule_id == rule_id


# ---------------------------------------------------------------- R1 / R2 boundaries


def test_r1_exactly_at_cap_passes_and_just_over_fails() -> None:
    assert eval_r1_single_issuer(snap(issuer_values_paise={"INFY": 100_000}), {}) is None
    assert eval_r1_single_issuer(snap(issuer_values_paise={"INFY": 100_100}), {}) is not None


def test_r1_uses_the_tighter_of_client_cap_and_policy_cap() -> None:
    # client cap 500 bps is tighter than the policy default of 1000 bps
    s = snap(client_max_issuer_bps=500, issuer_values_paise={"INFY": 60_000})
    assert eval_r1_single_issuer(s, {}) is not None
    # policy cap 500 bps is tighter than the client cap of 1000 bps
    s2 = snap(issuer_values_paise={"INFY": 60_000})
    assert eval_r1_single_issuer(s2, {"default_max_bps": 500}) is not None
    # loosening the policy alone cannot loosen the client cap
    s3 = snap(client_max_issuer_bps=500, issuer_values_paise={"INFY": 60_000})
    assert eval_r1_single_issuer(s3, {"default_max_bps": 9000}) is not None


def test_r1_checks_every_issuer_not_just_the_traded_one() -> None:
    s = snap(issuer_values_paise={"INFY": 10_000, "HDFC": 200_000})
    violation = eval_r1_single_issuer(s, {})
    assert violation is not None and "HDFC" in violation.reason


def test_r1_zero_or_negative_nav_is_treated_as_full_concentration() -> None:
    assert eval_r1_single_issuer(snap(nav_paise=0), {}) is not None
    assert eval_r1_single_issuer(snap(nav_paise=-5), {}) is not None


def test_r2_boundary_and_tighter_cap_selection() -> None:
    assert eval_r2_max_sector(snap(sector_values_paise={"IT": 300_000}), {}) is None
    assert eval_r2_max_sector(snap(sector_values_paise={"IT": 300_100}), {}) is not None
    tight = snap(client_max_sector_bps=1000, sector_values_paise={"IT": 150_000})
    assert eval_r2_max_sector(tight, {}) is not None
    assert eval_r2_max_sector(tight, {"default_max_bps": 9000}) is not None


# ---------------------------------------------------------------- R3 / R4 / R5


def test_r3_equal_risk_is_allowed() -> None:
    assert eval_r3_asset_risk_band(snap(asset_risk_score=3), {}) is None


def test_r4_blocks_restricted_asset_and_restricted_issuer_but_not_others() -> None:
    assert eval_r4_restricted_list(snap(restricted_issuers=frozenset({"INFY"})), {}) is not None
    assert eval_r4_restricted_list(snap(restricted_assets=frozenset({"ITC"})), {}) is None


def test_r5_zero_cash_is_allowed_and_negative_holding_is_not() -> None:
    assert eval_r5_no_negative_cash_or_leverage(snap(cash_paise=0), {}) is None
    s = snap(holdings_qty={"INFY": -1})
    assert eval_r5_no_negative_cash_or_leverage(s, {}) is not None


# ---------------------------------------------------------------- R6 liquidity buffer


def test_r6_buffer_boundary_is_inclusive() -> None:
    near = {"days_to_next_withdrawal": 10}
    assert eval_r6_min_liquidity_buffer(snap(cash_paise=100_000, **near), {}) is None
    assert eval_r6_min_liquidity_buffer(snap(cash_paise=99_999, **near), {}) is not None


def test_r6_window_edges() -> None:
    low_cash = {"cash_paise": 0}
    assert (
        eval_r6_min_liquidity_buffer(snap(days_to_next_withdrawal=30, **low_cash), {}) is not None
    )
    assert eval_r6_min_liquidity_buffer(snap(days_to_next_withdrawal=31, **low_cash), {}) is None
    assert eval_r6_min_liquidity_buffer(snap(days_to_next_withdrawal=None, **low_cash), {}) is None
    assert eval_r6_min_liquidity_buffer(snap(days_to_next_withdrawal=0, **low_cash), {}) is not None


def test_r6_policy_parameters_are_honoured() -> None:
    cfg = {"upcoming_withdrawal_window_days": 5, "extra_buffer_bps": 5000}
    s = snap(days_to_next_withdrawal=10, cash_paise=0)
    assert eval_r6_min_liquidity_buffer(s, cfg) is None  # outside the 5-day window
    s2 = snap(days_to_next_withdrawal=3, cash_paise=400_000)
    assert eval_r6_min_liquidity_buffer(s2, cfg) is not None  # 40% < required 50%


# ---------------------------------------------------------------- R7 / R8 / R9 / R10


def test_r7_only_applies_to_ncds_and_equal_rank_passes() -> None:
    assert eval_r7_min_credit_rating(snap(asset_class="NCD", asset_rating_rank=3), {}) is None
    assert eval_r7_min_credit_rating(snap(asset_class="EQUITY", asset_rating_rank=0), {}) is None
    assert eval_r7_min_credit_rating(snap(asset_class="G_SEC", asset_rating_rank=0), {}) is None


def test_r8_boundaries_and_tighter_cap() -> None:
    assert eval_r8_max_monthly_trades(snap(trades_last_30d=25), {}) is None
    assert eval_r8_max_monthly_trades(snap(trades_last_30d=26), {}) is not None
    s = snap(client_max_monthly_trades=3, trades_last_30d=4)
    assert eval_r8_max_monthly_trades(s, {}) is not None
    assert eval_r8_max_monthly_trades(s, {"default_max_trades_per_30d": 100}) is not None
    s2 = snap(trades_last_30d=11)
    assert eval_r8_max_monthly_trades(s2, {"default_max_trades_per_30d": 10}) is not None


def test_r9_boundaries_and_ratio() -> None:
    assert eval_r9_bond_maturity_vs_horizon(snap(asset_maturity_days=1825), {}) is None
    assert eval_r9_bond_maturity_vs_horizon(snap(asset_maturity_days=1826), {}) is not None
    half = {"max_maturity_to_horizon_ratio": "0.5"}
    assert eval_r9_bond_maturity_vs_horizon(snap(asset_maturity_days=913), half) is not None
    assert eval_r9_bond_maturity_vs_horizon(snap(asset_maturity_days=912), half) is None
    assert eval_r9_bond_maturity_vs_horizon(snap(asset_maturity_days=None), {}) is None


def test_r10_blocks_buying_downgraded_assets_only() -> None:
    assert eval_r10_downgraded_holding_exit(snap(downgraded_assets=frozenset({"ITC"})), {}) is None
    sell = snap(downgraded_assets=frozenset({"INFY"}), order_side=Side.SELL)
    assert eval_r10_downgraded_holding_exit(sell, {}) is None  # exits are always allowed


# ---------------------------------------------------------------- R11 sanity


@pytest.mark.parametrize(
    ("overrides", "ok"),
    [
        ({"price_paise": 100}, True),
        ({"price_paise": 99}, False),
        ({"price_paise": 0}, False),
        ({"price_paise": -100}, False),
        ({"is_market_data_valid": False}, False),
        ({"market_day": 11, "last_trade_day": 10}, True),
        ({"market_day": 12, "last_trade_day": 10}, False),
        ({"order_qty": 0}, False),
        ({"order_qty": -5}, False),
        ({"lot_size": 0}, False),
        ({"lot_size": -1}, False),
        ({"lot_size": 10, "order_qty": 25}, False),
        ({"lot_size": 10, "order_qty": 30}, True),
    ],
)
def test_r11_table(overrides: dict[str, Any], ok: bool) -> None:
    violation = eval_r11_order_and_price_sanity(snap(**overrides), {})
    assert (violation is None) is ok


def test_r11_policy_parameters_are_honoured() -> None:
    cfg = {"min_price_paise": 1_000, "max_stale_days": 3}
    assert eval_r11_order_and_price_sanity(snap(price_paise=999), cfg) is not None
    assert eval_r11_order_and_price_sanity(snap(market_day=13, last_trade_day=10), cfg) is None
    assert eval_r11_order_and_price_sanity(snap(market_day=14, last_trade_day=10), cfg) is not None
