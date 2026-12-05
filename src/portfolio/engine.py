from __future__ import annotations

from copy import deepcopy

from src.clients.models import ClientProfile
from src.compliance.models import ApprovedOrder, Side, TradeOrder
from src.compliance.rules import PostTradeSnapshot

from .models import ClientPortfolio, MarketQuote


class PortfolioEngine:
    def __init__(self, profiles: list[ClientProfile]) -> None:
        self._profiles: dict[str, ClientProfile] = {p.client_id: p for p in profiles}
        self.state_version: int = 0
        self._portfolios: dict[str, ClientPortfolio] = {
            p.client_id: ClientPortfolio(
                client_id=p.client_id,
                cash_paise=p.initial_cash_paise,
            )
            for p in profiles
        }

    def get_portfolio(self, client_id: str) -> ClientPortfolio:
        return self._portfolios[client_id]

    def total_nav_paise(self, client_id: str, quotes: dict[str, MarketQuote]) -> int:
        port = self._portfolios[client_id]
        holdings_val = sum(
            qty * quotes[asset_id].price_paise
            for asset_id, qty in port.holdings.items()
            if qty > 0 and asset_id in quotes
        )
        return port.cash_paise + holdings_val

    def build_post_trade_snapshot(
        self,
        order: TradeOrder,
        quotes: dict[str, MarketQuote],
        downgraded_assets: frozenset[str] = frozenset(),
    ) -> PostTradeSnapshot:
        profile = self._profiles[order.client_id]
        port = self._portfolios[order.client_id]
        quote = quotes.get(order.asset_id)
        if quote is None or not quote.is_valid:
            raise ValueError(f"Missing or invalid quote for {order.asset_id}")

        sim_holdings = deepcopy(port.holdings)
        notional = order.quantity * order.price_paise
        if order.side == Side.BUY:
            cash_after = port.cash_paise - notional
            sim_holdings[order.asset_id] = sim_holdings.get(order.asset_id, 0) + order.quantity
        else:
            cash_after = port.cash_paise + notional
            sim_holdings[order.asset_id] = sim_holdings.get(order.asset_id, 0) - order.quantity

        issuer_values: dict[str, int] = {}
        sector_values: dict[str, int] = {}
        holdings_val = 0

        for aid, qty in sim_holdings.items():
            if qty == 0:
                continue
            q = quotes.get(aid)
            if q is None or not q.is_valid:
                raise ValueError(f"Missing quote for held asset {aid}")
            val = qty * q.price_paise
            holdings_val += val
            issuer_values[q.issuer_id] = issuer_values.get(q.issuer_id, 0) + val
            sector_values[q.sector] = sector_values.get(q.sector, 0) + val

        nav_after = cash_after + holdings_val
        recent_trades = sum(1 for d in port.trade_days_history if order.market_day - d <= 30) + 1

        next_withdrawal_days: int | None = None
        for w_day in profile.withdrawal_schedule_days:
            if w_day >= order.market_day:
                next_withdrawal_days = w_day - order.market_day
                break

        return PostTradeSnapshot(
            client_id=profile.client_id,
            cash_paise=cash_after,
            nav_paise=nav_after,
            issuer_values_paise=issuer_values,
            sector_values_paise=sector_values,
            holdings_qty=sim_holdings,
            trades_last_30d=recent_trades,
            days_to_next_withdrawal=next_withdrawal_days,
            client_horizon_days=profile.horizon_days,
            client_risk_band=profile.risk_band,
            client_max_risk_score=profile.max_risk_score,
            client_min_rating_rank=profile.min_rating_rank,
            client_max_issuer_bps=profile.max_issuer_bps,
            client_max_sector_bps=profile.max_sector_bps,
            client_max_monthly_trades=profile.max_monthly_trades,
            restricted_assets=profile.restricted_assets,
            restricted_issuers=profile.restricted_issuers,
            downgraded_assets=downgraded_assets,
            asset_id=order.asset_id,
            issuer_id=order.issuer_id,
            sector=order.sector,
            asset_class=order.asset_class,
            asset_risk_score=order.risk_score,
            asset_rating_rank=quote.credit_rating_rank,
            asset_maturity_days=order.maturity_days,
            order_qty=order.quantity,
            order_side=order.side,
            lot_size=order.lot_size,
            price_paise=order.price_paise,
            market_day=order.market_day,
            last_trade_day=order.last_trade_day,
            is_market_data_valid=quote.is_valid,
            quote_price_paise=quote.price_paise,
            state_version=self.state_version,
        )

    def apply_approved_order(self, approved: ApprovedOrder) -> None:
        if approved.source_state_version != self.state_version:
            raise RuntimeError("Stale ApprovedOrder: portfolio state modified since gate approval")
        order = approved.order
        port = self._portfolios[order.client_id]
        notional = order.quantity * order.price_paise
        if order.side == Side.BUY:
            port.cash_paise -= notional
            port.holdings[order.asset_id] = port.holdings.get(order.asset_id, 0) + order.quantity
        else:
            port.cash_paise += notional
            new_qty = port.holdings.get(order.asset_id, 0) - order.quantity
            if new_qty == 0:
                port.holdings.pop(order.asset_id, None)
            else:
                port.holdings[order.asset_id] = new_qty
        port.trade_days_history.append(order.market_day)
        self.state_version += 1
