from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from .models import RepairSuggestion, RuleViolation, TradeOrder
from .rules import PostTradeSnapshot

RuleEvaluator = Callable[[PostTradeSnapshot, dict[str, Any]], RuleViolation | None]
SnapshotBuilder = Callable[[TradeOrder], PostTradeSnapshot]


def find_closest_compliant_quantity(
    order: TradeOrder,
    rules: Sequence[tuple[str, RuleEvaluator]],
    rules_cfg: dict[str, Any],
    snapshot_builder: SnapshotBuilder,
) -> RepairSuggestion:
    lot = max(1, order.lot_size)
    max_lots = max(0, order.quantity // lot)
    if max_lots == 0:
        return RepairSuggestion(
            repairable=False,
            repaired_quantity=None,
            rationale="Order quantity is smaller than lot_size",
        )

    lo, hi = 1, max_lots
    best_qty: int | None = None

    while lo <= hi:
        mid = (lo + hi) // 2
        candidate_qty = mid * lot
        candidate_order = replace(order, quantity=candidate_qty)
        try:
            snap = snapshot_builder(candidate_order)
        except Exception:
            hi = mid - 1
            continue

        ok = True
        for rule_key, rule_fn in rules:
            try:
                if rule_fn(snap, rules_cfg.get(rule_key, {})) is not None:
                    ok = False
                    break
            except Exception:
                ok = False
                break

        if ok:
            best_qty = candidate_qty
            lo = mid + 1
        else:
            hi = mid - 1

    if best_qty is not None and best_qty > 0:
        return RepairSuggestion(
            repairable=True,
            repaired_quantity=best_qty,
            rationale=f"Largest lot-aligned compliant quantity: {best_qty}",
        )

    return RepairSuggestion(
        repairable=False,
        repaired_quantity=None,
        rationale="No positive lot-aligned quantity satisfies all compliance rules",
    )
