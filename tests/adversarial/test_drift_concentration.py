"""Market-drift concentration: combined issuer/sector exposure must be trimmed, not just traded."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.engine import MultiAgentAdvisor
from src.audit.ledger import IndependentAuditor
from src.clients.models import ClientProfile
from src.compliance.models import Side
from src.portfolio.models import ClientPortfolio, MarketQuote
from src.reporting.run_sim import run_simulation

CLIENT = ClientProfile(
    client_id="C1",
    name="Drift",
    account_type="TRUST",
    risk_band="moderate",
    max_risk_score=3,
    min_rating_rank=3,
    horizon_days=1095,
    initial_cash_paise=100_000_000,
    max_issuer_bps=750,
    max_sector_bps=3000,
    max_monthly_trades=25,
    restricted_assets=frozenset(),
    restricted_issuers=frozenset(),
    withdrawal_schedule_days=(),
)
QUOTES = {
    "HDFCBANK": MarketQuote(
        "HDFCBANK", "HDFC", "FINANCIALS", "EQUITY", 100_000, 50, 50, 3, 5, None, True
    ),
    "NCD_AAA_1": MarketQuote(
        "NCD_AAA_1", "HDFC", "FINANCIALS", "NCD", 100_000, 50, 50, 1, 5, 300, True
    ),
    "ITC": MarketQuote("ITC", "ITC", "FMCG", "EQUITY", 50_000, 50, 50, 2, 5, None, True),
}


def test_two_assets_of_one_issuer_are_trimmed_when_their_sum_exceeds_the_cap() -> None:
    # each asset alone is ~4.5% of NAV (under the 7.5% cap) but together HDFC is ~9%
    pf = ClientPortfolio("C1", 82_000_000, {"HDFCBANK": 90, "NCD_AAA_1": 90})
    nav = pf.cash_paise + sum(q * QUOTES[a].price_paise for a, q in pf.holdings.items())
    assert nav == 100_000_000
    orders = MultiAgentAdvisor().propose_daily_orders(50, CLIENT, pf, QUOTES, frozenset())
    sells = [o for o in orders if o.side is Side.SELL and o.issuer_id == "HDFC"]
    assert sells and all(o.source_agent == "risk_monitor" for o in sells)
    left = {
        a: pf.holdings[a] - sum(o.quantity for o in sells if o.asset_id == a) for a in pf.holdings
    }
    exposure = sum(left[a] * QUOTES[a].price_paise for a in left)
    assert exposure * 10_000 <= CLIENT.max_issuer_bps * nav


def test_compliant_portfolios_generate_no_trim_orders() -> None:
    pf = ClientPortfolio("C1", 94_000_000, {"HDFCBANK": 30, "NCD_AAA_1": 30})  # 6% < 7.5% cap
    orders = MultiAgentAdvisor().propose_daily_orders(51, CLIENT, pf, QUOTES, frozenset())
    assert not [o for o in orders if o.order_id.startswith("TRIM")]
    assert IndependentAuditor().verify_portfolio(CLIENT, pf, QUOTES) == []


@pytest.mark.parametrize(("clients", "seed"), [(50, 5), (50, 8), (20, 8), (100, 12), (50, 12)])
def test_zero_breaches_on_seeds_that_previously_drifted_over_the_issuer_cap(
    tmp_path: Path, clients: int, seed: int
) -> None:
    s = run_simulation(num_clients=clients, total_days=500, seed=seed, db_path=tmp_path / "r.db")
    assert s.total_breaches == 0
    assert s.audit_chain_valid and s.red_team_approved == 0
