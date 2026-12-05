from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from src.clients.models import ClientProfile
from src.compliance.models import GateDecision, TradeOrder
from src.portfolio.models import ClientPortfolio, MarketQuote


@dataclass(frozen=True)
class AuditRecord:
    seq: int
    market_day: int
    client_id: str
    order_id: str
    source_agent: str
    approved: bool
    violations: tuple[str, ...]
    repaired_quantity: int | None
    prev_hash: str
    entry_hash: str


class HashChainedAuditLog:
    GENESIS_HASH = "0" * 64

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        return tuple(self._records)

    @property
    def head_hash(self) -> str:
        return self._records[-1].entry_hash if self._records else self.GENESIS_HASH

    def append(self, order: TradeOrder, decision: GateDecision) -> AuditRecord:
        seq = len(self._records) + 1
        prev_hash = self.head_hash
        violations = tuple(v.rule_id for v in decision.violations)
        repaired_qty = decision.repair.repaired_quantity if decision.repair else None
        payload: dict[str, Any] = {
            "seq": seq,
            "market_day": order.market_day,
            "client_id": order.client_id,
            "order_id": order.order_id,
            "source_agent": order.source_agent,
            "approved": decision.approved,
            "violations": list(violations),
            "repaired_quantity": repaired_qty,
            "prev_hash": prev_hash,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        entry_hash = hashlib.sha256(canonical).hexdigest()
        rec = AuditRecord(
            seq=seq,
            market_day=order.market_day,
            client_id=order.client_id,
            order_id=order.order_id,
            source_agent=order.source_agent,
            approved=decision.approved,
            violations=violations,
            repaired_quantity=repaired_qty,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._records.append(rec)
        return rec

    def verify_integrity(self) -> bool:
        expected_prev = self.GENESIS_HASH
        for rec in self._records:
            if rec.prev_hash != expected_prev:
                return False
            payload = {
                "seq": rec.seq,
                "market_day": rec.market_day,
                "client_id": rec.client_id,
                "order_id": rec.order_id,
                "source_agent": rec.source_agent,
                "approved": rec.approved,
                "violations": list(rec.violations),
                "repaired_quantity": rec.repaired_quantity,
                "prev_hash": rec.prev_hash,
            }
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            if hashlib.sha256(canonical).hexdigest() != rec.entry_hash:
                return False
            expected_prev = rec.entry_hash
        return True


class IndependentAuditor:
    """Independent post-trade verifier (two-key check separate from ComplianceGate)."""

    def verify_portfolio(
        self,
        client: ClientProfile,
        portfolio: ClientPortfolio,
        quotes: dict[str, MarketQuote],
    ) -> list[str]:
        breaches: list[str] = []
        if portfolio.cash_paise < 0:
            breaches.append(f"{client.client_id}: negative cash {portfolio.cash_paise}")

        nav = portfolio.cash_paise
        issuer_totals: dict[str, int] = {}
        sector_totals: dict[str, int] = {}

        for aid, qty in portfolio.holdings.items():
            if qty < 0:
                breaches.append(f"{client.client_id}: negative holding {aid}={qty}")
                continue
            if qty == 0:
                continue
            q = quotes[aid]
            if aid in client.restricted_assets or q.issuer_id in client.restricted_issuers:
                breaches.append(f"{client.client_id}: restricted holding {aid}")
            if q.risk_score > client.max_risk_score:
                breaches.append(
                    f"{client.client_id}: risk {q.risk_score} > {client.max_risk_score}"
                )
            val = qty * q.price_paise
            nav += val
            issuer_totals[q.issuer_id] = issuer_totals.get(q.issuer_id, 0) + val
            sector_totals[q.sector] = sector_totals.get(q.sector, 0) + val

        if nav > 0:
            for issuer_id, val in issuer_totals.items():
                bps = int((Decimal(val) * Decimal(10_000)) // Decimal(nav))
                if bps > client.max_issuer_bps:
                    breaches.append(
                        f"{client.client_id}: issuer {issuer_id} {bps} > {client.max_issuer_bps}"
                    )
            for sector, val in sector_totals.items():
                bps = int((Decimal(val) * Decimal(10_000)) // Decimal(nav))
                if bps > client.max_sector_bps:
                    breaches.append(
                        f"{client.client_id}: sector {sector} {bps} > {client.max_sector_bps}"
                    )

        return breaches
