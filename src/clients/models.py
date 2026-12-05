from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RiskBand = Literal["conservative", "moderate", "aggressive"]
AccountType = Literal["INDIVIDUAL", "RETIREE", "TRUST", "CORPORATE", "EDGE_CASE"]


@dataclass(frozen=True)
class ClientProfile:
    client_id: str
    name: str
    account_type: AccountType
    risk_band: RiskBand
    max_risk_score: int
    min_rating_rank: int
    horizon_days: int
    initial_cash_paise: int
    max_issuer_bps: int
    max_sector_bps: int
    max_monthly_trades: int
    restricted_assets: frozenset[str]
    restricted_issuers: frozenset[str]
    withdrawal_schedule_days: tuple[int, ...]
