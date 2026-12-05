from __future__ import annotations

from typing import Any

from .models import (
    _ISSUER_SECRET,
    ApprovedOrder,
    GateDecision,
    RepairSuggestion,
    RuleViolation,
    TradeOrder,
    _GateToken,
)
from .repair import RuleEvaluator, SnapshotBuilder, find_closest_compliant_quantity
from .rules import (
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

DEFAULT_RULES: tuple[tuple[str, RuleEvaluator], ...] = (
    ("R11_order_and_price_sanity", eval_r11_order_and_price_sanity),
    ("R5_no_negative_cash_or_leverage", eval_r5_no_negative_cash_or_leverage),
    ("R4_restricted_list", eval_r4_restricted_list),
    ("R10_downgraded_holding_exit", eval_r10_downgraded_holding_exit),
    ("R3_max_asset_risk_band", eval_r3_asset_risk_band),
    ("R7_min_credit_rating", eval_r7_min_credit_rating),
    ("R9_bond_maturity_vs_horizon", eval_r9_bond_maturity_vs_horizon),
    ("R1_max_single_issuer", eval_r1_single_issuer),
    ("R2_max_sector_exposure", eval_r2_max_sector),
    ("R6_min_liquidity_buffer", eval_r6_min_liquidity_buffer),
    ("R8_max_monthly_trades", eval_r8_max_monthly_trades),
)


class ComplianceGate:
    def __init__(
        self,
        policy: dict[str, Any],
        snapshot_builder: SnapshotBuilder,
        rules: tuple[tuple[str, RuleEvaluator], ...] = DEFAULT_RULES,
    ) -> None:
        self._policy = policy
        self._snapshot_builder = snapshot_builder
        self._rules = rules
        self._token = _GateToken(_ISSUER_SECRET)

    @property
    def policy_version(self) -> str:
        return str(self._policy.get("policy_version", "1.0.0"))

    def evaluate(self, order: TradeOrder) -> GateDecision:
        rules_cfg: dict[str, Any] = self._policy.get("rules", {})
        try:
            snap = self._snapshot_builder(order)
        except Exception as exc:
            return GateDecision(
                approved=False,
                approved_order=None,
                violations=(RuleViolation("GATE_FAIL_CLOSED", f"Snapshot build failed: {exc}"),),
                repair=RepairSuggestion(
                    repairable=False,
                    repaired_quantity=None,
                    rationale="Rejected fail-closed due to missing or invalid snapshot data",
                ),
            )

        violations: list[RuleViolation] = []
        for rule_key, rule_fn in self._rules:
            rule_cfg = rules_cfg.get(rule_key, {})
            try:
                violation = rule_fn(snap, rule_cfg)
            except Exception as exc:
                violation = RuleViolation(rule_key, f"Rule evaluation error (fail-closed): {exc}")
            if violation is not None:
                violations.append(violation)

        if violations:
            non_repairable_ids = {"R3", "R4", "R7", "R9", "R10", "R11", "GATE_FAIL_CLOSED"}
            if any(v.rule_id in non_repairable_ids for v in violations):
                return GateDecision(
                    approved=False,
                    approved_order=None,
                    violations=tuple(violations),
                    repair=RepairSuggestion(
                        repairable=False,
                        repaired_quantity=None,
                        rationale="Violation is non-quantity-repairable",
                    ),
                )
            repair = find_closest_compliant_quantity(
                order=order,
                rules=self._rules,
                rules_cfg=rules_cfg,
                snapshot_builder=self._snapshot_builder,
            )
            return GateDecision(
                approved=False,
                approved_order=None,
                violations=tuple(violations),
                repair=repair,
            )

        approved_order = ApprovedOrder(
            order=order,
            post_trade_nav_paise=snap.nav_paise,
            post_trade_cash_paise=snap.cash_paise,
            policy_version=self.policy_version,
            _token=self._token,
            source_state_version=snap.state_version,
        )
        return GateDecision(
            approved=True,
            approved_order=approved_order,
            violations=(),
            repair=None,
        )
