from __future__ import annotations

from src.compliance.models import ApprovedOrder, _GateToken
from src.portfolio.engine import PortfolioEngine


class ExecutionEngine:
    def __init__(self, portfolio_engine: PortfolioEngine) -> None:
        self._portfolio_engine = portfolio_engine
        self.executed_count = 0

    def execute(self, approved_order: ApprovedOrder) -> None:
        if (
            not isinstance(approved_order, ApprovedOrder)
            or not isinstance(approved_order._token, _GateToken)
            or not approved_order._token.is_authentic()
        ):
            raise PermissionError("ExecutionEngine requires a valid gate-issued ApprovedOrder")
        self._portfolio_engine.apply_approved_order(approved_order)
        self.executed_count += 1
