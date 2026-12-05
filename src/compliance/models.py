from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

_ISSUER_SECRET = object()


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class TradeOrder:
    order_id: str
    client_id: str
    asset_id: str
    issuer_id: str
    sector: str
    asset_class: Literal["EQUITY", "G_SEC", "NCD"]
    side: Side
    quantity: int
    price_paise: int
    market_day: int
    last_trade_day: int
    lot_size: int = 1
    risk_score: int = 1
    credit_rating: str = "AAA"
    maturity_days: int | None = None
    source_agent: str = "trader"


@dataclass(frozen=True)
class RuleViolation:
    rule_id: str
    reason: str


@dataclass(frozen=True)
class RepairSuggestion:
    repairable: bool
    repaired_quantity: int | None
    rationale: str


class _GateToken:
    """Private capability token restricted to ComplianceGate."""

    def __init__(self, secret: object | None = None) -> None:
        if secret is not _ISSUER_SECRET:
            raise PermissionError("_GateToken can only be minted by ComplianceGate")
        self._secret = secret

    def is_authentic(self) -> bool:
        return self._secret is _ISSUER_SECRET


@dataclass(frozen=True)
class ApprovedOrder:
    order: TradeOrder
    post_trade_nav_paise: int
    post_trade_cash_paise: int
    policy_version: str
    _token: _GateToken
    source_state_version: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self._token, _GateToken) or not self._token.is_authentic():
            raise PermissionError("ApprovedOrder can only be created by ComplianceGate")


@dataclass(frozen=True)
class GateDecision:
    approved: bool
    approved_order: ApprovedOrder | None
    violations: tuple[RuleViolation, ...]
    repair: RepairSuggestion | None
