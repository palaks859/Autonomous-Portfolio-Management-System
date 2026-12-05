from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .models import RuleViolation, Side


@dataclass(frozen=True)
class PostTradeSnapshot:
    client_id: str
    cash_paise: int
    nav_paise: int
    issuer_values_paise: dict[str, int]
    sector_values_paise: dict[str, int]
    holdings_qty: dict[str, int]
    trades_last_30d: int
    days_to_next_withdrawal: int | None
    client_horizon_days: int
    client_risk_band: str
    client_max_risk_score: int
    client_min_rating_rank: int
    client_max_issuer_bps: int
    client_max_sector_bps: int
    client_max_monthly_trades: int
    restricted_assets: frozenset[str]
    restricted_issuers: frozenset[str]
    downgraded_assets: frozenset[str]
    asset_id: str
    issuer_id: str
    sector: str
    asset_class: str
    asset_risk_score: int
    asset_rating_rank: int
    asset_maturity_days: int | None
    order_qty: int
    order_side: Side
    lot_size: int
    price_paise: int
    market_day: int
    last_trade_day: int
    is_market_data_valid: bool
    quote_price_paise: int | None = None
    state_version: int = 0


def _exceeds_bps(part_paise: int, total_paise: int, cap_bps: int) -> bool:
    if total_paise <= 0:
        return part_paise > 0
    return part_paise * 10_000 > cap_bps * total_paise


def eval_r1_single_issuer(snap: PostTradeSnapshot, cfg: dict[str, Any]) -> RuleViolation | None:
    if not cfg.get("enabled", True) or snap.order_side == Side.SELL:
        return None
    cap_bps = min(snap.client_max_issuer_bps, int(cfg.get("default_max_bps", 1000)))
    for issuer_id, issuer_val in snap.issuer_values_paise.items():
        if _exceeds_bps(issuer_val, snap.nav_paise, cap_bps):
            return RuleViolation("R1", f"Issuer {issuer_id} exceeds max {cap_bps} bps")
    return None


def eval_r2_max_sector(snap: PostTradeSnapshot, cfg: dict[str, Any]) -> RuleViolation | None:
    if not cfg.get("enabled", True) or snap.order_side == Side.SELL:
        return None
    cap_bps = min(snap.client_max_sector_bps, int(cfg.get("default_max_bps", 3000)))
    for sector, sector_val in snap.sector_values_paise.items():
        if _exceeds_bps(sector_val, snap.nav_paise, cap_bps):
            return RuleViolation("R2", f"Sector {sector} exceeds max {cap_bps} bps")
    return None


def eval_r3_asset_risk_band(snap: PostTradeSnapshot, cfg: dict[str, Any]) -> RuleViolation | None:
    if not cfg.get("enabled", True):
        return None
    if snap.order_side == Side.BUY and snap.asset_risk_score > snap.client_max_risk_score:
        return RuleViolation(
            "R3",
            f"Asset risk {snap.asset_risk_score} exceeds client max {snap.client_max_risk_score}",
        )
    return None


def eval_r4_restricted_list(snap: PostTradeSnapshot, cfg: dict[str, Any]) -> RuleViolation | None:
    if not cfg.get("enabled", True):
        return None
    if snap.order_side == Side.BUY:
        if snap.asset_id in snap.restricted_assets:
            return RuleViolation("R4", f"Asset {snap.asset_id} is on client restricted list")
        if snap.issuer_id in snap.restricted_issuers:
            return RuleViolation("R4", f"Issuer {snap.issuer_id} is on client restricted list")
    return None


def eval_r5_no_negative_cash_or_leverage(
    snap: PostTradeSnapshot, cfg: dict[str, Any]
) -> RuleViolation | None:
    if not cfg.get("enabled", True):
        return None
    if snap.cash_paise < 0:
        return RuleViolation("R5", f"Negative post-trade cash: {snap.cash_paise} paise")
    if any(qty < 0 for qty in snap.holdings_qty.values()):
        return RuleViolation("R5", "Negative post-trade holding quantity (short/leverage)")
    return None


def eval_r6_min_liquidity_buffer(
    snap: PostTradeSnapshot, cfg: dict[str, Any]
) -> RuleViolation | None:
    if not cfg.get("enabled", True) or snap.order_side == Side.SELL:
        return None
    window_days = int(cfg.get("upcoming_withdrawal_window_days", 30))
    extra_bps = int(cfg.get("extra_buffer_bps", 1000))
    required_bps = (
        extra_bps
        if (
            snap.days_to_next_withdrawal is not None and snap.days_to_next_withdrawal <= window_days
        )
        else 0
    )
    if required_bps > 0 and snap.cash_paise * 10_000 < required_bps * snap.nav_paise:
        return RuleViolation(
            "R6",
            f"Cash buffer below {required_bps} bps for withdrawal in "
            f"{snap.days_to_next_withdrawal}d",
        )
    return None


def eval_r7_min_credit_rating(snap: PostTradeSnapshot, cfg: dict[str, Any]) -> RuleViolation | None:
    if not cfg.get("enabled", True):
        return None
    if snap.order_side == Side.BUY and snap.asset_class == "NCD":
        if snap.asset_rating_rank < snap.client_min_rating_rank:
            return RuleViolation(
                "R7",
                f"Bond rating rank {snap.asset_rating_rank} below min "
                f"{snap.client_min_rating_rank}",
            )
    return None


def eval_r8_max_monthly_trades(
    snap: PostTradeSnapshot, cfg: dict[str, Any]
) -> RuleViolation | None:
    if not cfg.get("enabled", True) or snap.order_side == Side.SELL:
        return None
    max_trades = min(snap.client_max_monthly_trades, int(cfg.get("default_max_trades_per_30d", 25)))
    if snap.trades_last_30d > max_trades:
        return RuleViolation(
            "R8", f"Monthly BUY trades {snap.trades_last_30d} exceeds {max_trades}"
        )
    return None


def eval_r9_bond_maturity_vs_horizon(
    snap: PostTradeSnapshot, cfg: dict[str, Any]
) -> RuleViolation | None:
    if not cfg.get("enabled", True):
        return None
    if snap.order_side == Side.BUY and snap.asset_maturity_days is not None:
        ratio = Decimal(str(cfg.get("max_maturity_to_horizon_ratio", "1.0")))
        max_days = Decimal(snap.client_horizon_days) * ratio
        if Decimal(snap.asset_maturity_days) > max_days:
            return RuleViolation(
                "R9",
                f"Maturity {snap.asset_maturity_days}d exceeds horizon limit {int(max_days)}d",
            )
    return None


def eval_r10_downgraded_holding_exit(
    snap: PostTradeSnapshot, cfg: dict[str, Any]
) -> RuleViolation | None:
    if not cfg.get("enabled", True):
        return None
    if snap.asset_id in snap.downgraded_assets and snap.order_side == Side.BUY:
        return RuleViolation(
            "R10", f"Asset {snap.asset_id} is downgraded below floor; BUY disallowed"
        )
    return None


def eval_r11_order_and_price_sanity(
    snap: PostTradeSnapshot, cfg: dict[str, Any]
) -> RuleViolation | None:
    if not cfg.get("enabled", True):
        return None
    min_price = int(cfg.get("min_price_paise", 100))
    max_stale = int(cfg.get("max_stale_days", 1))
    if not snap.is_market_data_valid or snap.price_paise < min_price:
        return RuleViolation("R11", f"Invalid or below-floor price: {snap.price_paise}")
    if snap.quote_price_paise is not None and snap.price_paise != snap.quote_price_paise:
        return RuleViolation(
            "R11",
            f"Order price {snap.price_paise} differs from market quote {snap.quote_price_paise}",
        )
    if snap.market_day - snap.last_trade_day > max_stale:
        return RuleViolation(
            "R11",
            f"Stale quote: market={snap.market_day}, last_trade={snap.last_trade_day}",
        )
    if snap.lot_size <= 0 or snap.order_qty <= 0 or (snap.order_qty % snap.lot_size != 0):
        return RuleViolation(
            "R11", f"Invalid order_qty={snap.order_qty} for lot_size={snap.lot_size}"
        )
    return None
