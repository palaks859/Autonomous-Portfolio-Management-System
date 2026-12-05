from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ClientPortfolio:
    client_id: str
    cash_paise: int
    holdings: dict[str, int] = field(default_factory=dict)
    trade_days_history: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class MarketQuote:
    asset_id: str
    issuer_id: str
    sector: str
    asset_class: str
    price_paise: int
    market_day: int
    last_trade_day: int
    risk_score: int
    credit_rating_rank: int
    maturity_days: int | None
    is_valid: bool = True
