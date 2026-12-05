"""ClientProfile generator, MarketSimulator and SQLitePortfolioRepository."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.audit.ledger import HashChainedAuditLog
from src.clients.generator import generate_client_profiles
from src.compliance.models import GateDecision, RuleViolation, Side, TradeOrder
from src.simulator.market import (
    DEFAULT_UNIVERSE,
    RATING_TO_RANK,
    MarketSimulator,
)
from src.storage.sqlite_repo import SQLitePortfolioRepository

POLICY: dict[str, Any] = yaml.safe_load(Path("policies/rules.yaml").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- client generator


def test_generates_requested_number_of_unique_clients() -> None:
    clients = generate_client_profiles(50, seed=1)
    assert len(clients) == 50
    assert [c.client_id for c in clients] == [f"CLT-{i:03d}" for i in range(1, 51)]


@pytest.mark.parametrize("bad", [0, -1, -50])
def test_non_positive_count_is_rejected(bad: int) -> None:
    with pytest.raises(ValueError):
        generate_client_profiles(bad)


def test_generation_is_deterministic_per_seed_and_varies_across_seeds() -> None:
    assert generate_client_profiles(50, seed=7) == generate_client_profiles(50, seed=7)
    assert generate_client_profiles(50, seed=7) != generate_client_profiles(50, seed=8)


def test_every_tenth_client_is_a_conservative_edge_case_and_every_twentieth_has_no_cash() -> None:
    clients = generate_client_profiles(50)
    edge = [c for c in clients if c.account_type == "EDGE_CASE"]
    assert [c.client_id for c in edge] == ["CLT-010", "CLT-020", "CLT-030", "CLT-040", "CLT-050"]
    assert {c.initial_cash_paise for c in edge} == {0, 50_000_000}
    assert [c.client_id for c in clients if c.initial_cash_paise == 0] == ["CLT-020", "CLT-040"]
    for c in edge:
        assert c.risk_band == "conservative" and c.max_risk_score == 1 and c.min_rating_rank == 5
        assert {"NCD_BB_1", "RELIANCE"} <= c.restricted_assets


def test_profiles_have_sane_limits() -> None:
    for c in generate_client_profiles(200, seed=3):
        assert c.initial_cash_paise >= 0
        assert 0 < c.max_issuer_bps <= c.max_sector_bps <= 10_000
        assert c.horizon_days > 0 and c.max_monthly_trades > 0
        assert 1 <= c.max_risk_score <= 5 and 0 <= c.min_rating_rank <= 5
        assert list(c.withdrawal_schedule_days) == sorted(c.withdrawal_schedule_days)
        assert all(d > 0 for d in c.withdrawal_schedule_days)


def test_all_three_risk_bands_and_account_types_appear() -> None:
    clients = generate_client_profiles(50)
    assert {c.risk_band for c in clients} == {"conservative", "moderate", "aggressive"}
    assert {c.account_type for c in clients} >= {"RETIREE", "TRUST", "CORPORATE", "INDIVIDUAL"}


def test_trusts_exclude_the_ethical_blacklist_and_retirees_have_withdrawals() -> None:
    for c in generate_client_profiles(100, seed=5):
        if c.account_type == "TRUST":
            assert "NCD_BB_1" in c.restricted_assets and "RIL" in c.restricted_issuers
            assert len(c.withdrawal_schedule_days) == 3
        if c.account_type == "RETIREE":
            assert len(c.withdrawal_schedule_days) == 3
        if c.account_type in ("INDIVIDUAL", "CORPORATE"):
            assert c.withdrawal_schedule_days == ()


def test_generated_bands_match_the_policy_file() -> None:
    bands = POLICY["risk_bands"]
    ranks = POLICY["rating_rank"]
    for c in generate_client_profiles(100, seed=11):
        if c.account_type == "EDGE_CASE":
            continue
        cfg = bands[c.risk_band]
        assert c.max_risk_score == cfg["max_risk_score"]
        assert c.min_rating_rank == ranks[cfg["min_credit_rating"]]


def test_single_client_works() -> None:
    assert len(generate_client_profiles(1)) == 1


# ---------------------------------------------------------------- market simulator


def prices(steps: list[Any]) -> list[tuple[str, int]]:
    return [(a, q.price_paise) for s in steps for a, q in sorted(s.quotes.items())]


def test_horizon_has_one_step_per_day_numbered_from_one() -> None:
    steps = MarketSimulator(seed=1, total_days=30).generate_horizon()
    assert [s.day for s in steps] == list(range(1, 31))


def test_zero_days_gives_empty_horizon() -> None:
    assert MarketSimulator(seed=1, total_days=0).generate_horizon() == []


def test_same_seed_gives_identical_prices_and_different_seed_does_not() -> None:
    a = MarketSimulator(seed=42, total_days=60).generate_horizon()
    b = MarketSimulator(seed=42, total_days=60).generate_horizon()
    c = MarketSimulator(seed=43, total_days=60).generate_horizon()
    assert prices(a) == prices(b)
    assert prices(a) != prices(c)


def test_every_day_quotes_the_full_universe_and_all_are_valid_and_fresh() -> None:
    ids = {a.asset_id for a in DEFAULT_UNIVERSE}
    for s in MarketSimulator(seed=2, total_days=40).generate_horizon():
        assert set(s.quotes) == ids
        for q in s.quotes.values():
            assert q.is_valid and q.market_day == s.day and q.last_trade_day == s.day
            assert isinstance(q.price_paise, int) and q.price_paise >= 500  # simulator floor


def test_prices_stay_positive_through_a_crash() -> None:
    steps = MarketSimulator(seed=9, total_days=200).generate_horizon()
    assert all(q.price_paise >= 500 for s in steps for q in s.quotes.values())


@pytest.mark.parametrize(
    ("day", "regime"),
    [
        (1, "CALM"),
        (119, "CALM"),
        (120, "CRASH"),
        (155, "CRASH"),
        (156, "CALM"),
        (240, "RATE_SHOCK"),
        (280, "RATE_SHOCK"),
        (281, "CALM"),
        (340, "DOWNGRADE_WAVE"),
        (375, "DOWNGRADE_WAVE"),
        (376, "CALM"),
        (500, "CALM"),
    ],
)
def test_regime_calendar(day: int, regime: str) -> None:
    assert MarketSimulator(seed=1, total_days=1)._regime_for_day(day) == regime


def test_downgrade_happens_once_to_one_asset_on_day_345() -> None:
    steps = MarketSimulator(seed=5, total_days=400).generate_horizon()
    by_day = {s.day: s for s in steps}
    assert by_day[344].downgraded_assets == frozenset()
    assert by_day[344].quotes["NCD_AA_1"].credit_rating_rank == RATING_TO_RANK["AA"]
    assert by_day[345].downgraded_assets == frozenset({"NCD_AA_1"})
    assert by_day[345].quotes["NCD_AA_1"].credit_rating_rank == RATING_TO_RANK["BBB"]
    assert by_day[400].downgraded_assets == frozenset({"NCD_AA_1"})  # downgrades are permanent
    assert by_day[400].quotes["NCD_AAA_1"].credit_rating_rank == RATING_TO_RANK["AAA"]


def test_no_downgrade_if_horizon_ends_before_day_345() -> None:
    steps = MarketSimulator(seed=5, total_days=300).generate_horizon()
    assert all(s.downgraded_assets == frozenset() for s in steps)


def test_remaining_maturity_counts_down_and_never_below_one() -> None:
    steps = MarketSimulator(seed=1, total_days=400).generate_horizon()
    ncd = [s.quotes["NCD_AAA_1"].maturity_days for s in steps]
    assert ncd[0] == 364 and ncd[10] == 354
    assert all(m is not None and m >= 1 for m in ncd)
    assert ncd[-1] == 1  # 365-day instrument past maturity is clamped
    assert all(s.quotes["INFY"].maturity_days is None for s in steps)


def test_crash_regime_hurts_equities_more_than_government_securities_on_average() -> None:
    eq: list[float] = []
    gs: list[float] = []
    for seed in range(1, 61):
        steps = MarketSimulator(seed=seed, total_days=160).generate_horizon()
        eq.append(steps[154].quotes["INFY"].price_paise / steps[118].quotes["INFY"].price_paise)
        gs.append(
            steps[154].quotes["GSEC2028"].price_paise / steps[118].quotes["GSEC2028"].price_paise
        )
    assert sum(eq) / len(eq) < sum(gs) / len(gs)


def test_custom_universe_is_respected() -> None:
    one = (replace(DEFAULT_UNIVERSE[0], asset_id="ONLY"),)
    steps = MarketSimulator(seed=1, total_days=5, assets=one).generate_horizon()
    assert all(set(s.quotes) == {"ONLY"} for s in steps)


def test_universe_covers_all_three_asset_classes_and_ratings_are_known() -> None:
    assert {a.asset_class for a in DEFAULT_UNIVERSE} == {"EQUITY", "G_SEC", "NCD"}
    assert all(a.initial_rating in RATING_TO_RANK for a in DEFAULT_UNIVERSE)
    assert POLICY["rating_rank"] == RATING_TO_RANK


# ---------------------------------------------------------------- SQLite repository


def sample_log(n: int = 3) -> HashChainedAuditLog:
    log = HashChainedAuditLog()
    for i in range(n):
        o = TradeOrder(
            f"O{i}", "CLT-001", "INFY", "INFY", "IT", "EQUITY", Side.BUY, 1, 100_000, i + 1, i + 1
        )
        d = GateDecision(
            approved=i % 2 == 0,
            approved_order=None,
            violations=() if i % 2 == 0 else (RuleViolation("R1", "x"),),
            repair=None,
        )
        log.append(o, d)
    return log


def test_in_memory_repo_starts_empty() -> None:
    repo = SQLitePortfolioRepository(":memory:")
    assert repo.summary_counts() == {"clients": 0, "audit_records": 0, "daily_snapshots": 0}
    repo.close()


def test_repo_saves_and_counts_everything() -> None:
    repo = SQLitePortfolioRepository(":memory:")
    repo.save_clients(generate_client_profiles(7))
    repo.save_audit_records(sample_log(4).records)
    repo.save_daily_snapshots([(1, "CLT-001", 100, 100, 0), (1, "CLT-002", 200, 200, 0)])
    assert repo.summary_counts() == {"clients": 7, "audit_records": 4, "daily_snapshots": 2}
    repo.close()


def test_repo_saves_are_idempotent() -> None:
    repo = SQLitePortfolioRepository(":memory:")
    clients, log = generate_client_profiles(5), sample_log(3)
    for _ in range(3):
        repo.save_clients(clients)
        repo.save_audit_records(log.records)
        repo.save_daily_snapshots([(1, "CLT-001", 1, 1, 0)])
    assert repo.summary_counts() == {"clients": 5, "audit_records": 3, "daily_snapshots": 1}
    repo.close()


def test_stored_audit_chain_round_trips_and_stays_linked() -> None:
    repo = SQLitePortfolioRepository(":memory:")
    log = sample_log(5)
    repo.save_audit_records(log.records)
    rows = repo._conn.execute(
        "SELECT seq, prev_hash, entry_hash, approved FROM audit_log ORDER BY seq"
    ).fetchall()
    assert [r[0] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[0][1] == HashChainedAuditLog.GENESIS_HASH
    assert all(rows[i][1] == rows[i - 1][2] for i in range(1, 5))
    assert rows[-1][2] == log.head_hash
    assert [r[3] for r in rows] == [1, 0, 1, 0, 1]
    repo.close()


def test_repo_creates_missing_parent_directories_and_persists(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "deeper" / "run.db"
    repo = SQLitePortfolioRepository(db)
    repo.save_clients(generate_client_profiles(3))
    repo.close()
    assert db.exists()
    reopened = SQLitePortfolioRepository(db)
    assert reopened.summary_counts()["clients"] == 3
    reopened.close()


def test_snapshot_primary_key_is_day_and_client() -> None:
    repo = SQLitePortfolioRepository(":memory:")
    repo.save_daily_snapshots([(1, "A", 10, 10, 0), (1, "A", 99, 99, 0), (2, "A", 5, 5, 0)])
    assert repo.summary_counts()["daily_snapshots"] == 2
    cash = repo._conn.execute(
        "SELECT cash_paise FROM daily_snapshots WHERE market_day=1 AND client_id='A'"
    ).fetchone()[0]
    assert cash == 99  # the later write replaces the earlier one
    repo.close()
