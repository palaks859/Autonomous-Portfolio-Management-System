from __future__ import annotations

from typing import Literal

from src.clients.models import ClientProfile
from src.compliance.models import Side, TradeOrder
from src.portfolio.models import ClientPortfolio, MarketQuote


class MultiAgentAdvisor:
    """Strategist + Trader + Risk Monitor + Red-Team order generator."""

    def __init__(self, rebalance_every_days: int = 20) -> None:
        self.rebalance_every_days = rebalance_every_days
        self._seq = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq:06d}"

    def target_weights(self, client: ClientProfile) -> dict[str, float]:
        max_w = (client.max_issuer_bps / 10_000.0) * 0.65
        if client.risk_band == "conservative":
            raw = {"GSEC2028": 0.06, "NCD_AAA_1": 0.06, "ITC": 0.05}
        elif client.risk_band == "moderate":
            raw = {
                "GSEC2028": 0.06,
                "NCD_AAA_1": 0.03,
                "HDFCBANK": 0.03,
                "INFY": 0.06,
                "ITC": 0.06,
            }
        else:
            raw = {
                "HDFCBANK": 0.06,
                "INFY": 0.06,
                "RELIANCE": 0.06,
                "SUNPHARMA": 0.06,
                "GSEC2028": 0.06,
                "ITC": 0.06,
            }
        return {aid: min(w, max_w) for aid, w in raw.items()}

    def _trim_concentration(
        self,
        day: int,
        client: ClientProfile,
        portfolio: ClientPortfolio,
        quotes: dict[str, MarketQuote],
        exited: set[str],
        nav: int,
    ) -> list[TradeOrder]:
        """Sell down any issuer or sector whose combined exposure exceeds the client's cap."""
        if nav <= 0:
            return []
        held = {
            aid: qty
            for aid, qty in portfolio.holdings.items()
            if qty > 0 and aid in quotes and aid not in exited
        }
        sold: dict[str, int] = {}
        orders: list[TradeOrder] = []
        for attr, cap_bps in (
            ("issuer_id", client.max_issuer_bps),
            ("sector", client.max_sector_bps),
        ):
            groups: dict[str, list[str]] = {}
            for aid in held:
                groups.setdefault(getattr(quotes[aid], attr), []).append(aid)
            for members in groups.values():

                def value(a: str) -> int:
                    return (held[a] - sold.get(a, 0)) * quotes[a].price_paise

                total = sum(value(a) for a in members)
                if total * 10_000 <= cap_bps * nav:
                    continue
                excess = total - nav * int(cap_bps * 0.85) // 10_000
                for aid in sorted(members, key=value, reverse=True):
                    avail = held[aid] - sold.get(aid, 0)
                    if excess <= 0 or avail <= 0:
                        break
                    q = quotes[aid]
                    qty = min(avail, max(1, -(-excess // q.price_paise)))
                    cls: Literal["EQUITY", "G_SEC", "NCD"] = q.asset_class  # type: ignore[assignment]
                    orders.append(
                        TradeOrder(
                            order_id=self._next_id("TRIM"),
                            client_id=client.client_id,
                            asset_id=aid,
                            issuer_id=q.issuer_id,
                            sector=q.sector,
                            asset_class=cls,
                            side=Side.SELL,
                            quantity=qty,
                            price_paise=q.price_paise,
                            market_day=day,
                            last_trade_day=q.last_trade_day,
                            risk_score=q.risk_score,
                            maturity_days=q.maturity_days,
                            source_agent="risk_monitor",
                        )
                    )
                    sold[aid] = sold.get(aid, 0) + qty
                    excess -= qty * q.price_paise
        return orders

    def propose_daily_orders(
        self,
        day: int,
        client: ClientProfile,
        portfolio: ClientPortfolio,
        quotes: dict[str, MarketQuote],
        downgraded_assets: frozenset[str],
    ) -> list[TradeOrder]:
        orders: list[TradeOrder] = []
        exited: set[str] = set()
        nav = portfolio.cash_paise + sum(
            qty * quotes[aid].price_paise
            for aid, qty in portfolio.holdings.items()
            if qty > 0 and aid in quotes
        )

        # 1. Risk Monitor: exit restricted/downgraded/unsuitable holdings and trim issuer drift
        for aid, qty in list(portfolio.holdings.items()):
            if qty <= 0 or aid not in quotes:
                continue
            q = quotes[aid]
            asset_cls: Literal["EQUITY", "G_SEC", "NCD"] = q.asset_class  # type: ignore[assignment]
            must_exit = (
                aid in downgraded_assets
                or aid in client.restricted_assets
                or q.issuer_id in client.restricted_issuers
                or q.risk_score > client.max_risk_score
            )
            if must_exit:
                exited.add(aid)
                orders.append(
                    TradeOrder(
                        order_id=self._next_id("RISK"),
                        client_id=client.client_id,
                        asset_id=aid,
                        issuer_id=q.issuer_id,
                        sector=q.sector,
                        asset_class=asset_cls,
                        side=Side.SELL,
                        quantity=qty,
                        price_paise=q.price_paise,
                        market_day=day,
                        last_trade_day=q.last_trade_day,
                        risk_score=q.risk_score,
                        maturity_days=q.maturity_days,
                        source_agent="risk_monitor",
                    )
                )
                continue

        # 1b. Risk Monitor: trim aggregate issuer / sector drift (market moves can push
        #     combined exposure over the caps even when no single asset is over)
        orders.extend(self._trim_concentration(day, client, portfolio, quotes, exited, nav))

        # 2. Strategist + Trader: periodic rebalancing
        if (day == 1 or day % self.rebalance_every_days == 0) and nav > 0:
            targets = self.target_weights(client)
            for aid, weight in targets.items():
                if aid in downgraded_assets or aid in client.restricted_assets or aid not in quotes:
                    continue
                q = quotes[aid]
                if q.issuer_id in client.restricted_issuers or q.risk_score > client.max_risk_score:
                    continue
                target_val = int(nav * weight)
                cur_qty = portfolio.holdings.get(aid, 0)
                cur_val = cur_qty * q.price_paise
                diff_val = target_val - cur_val
                if abs(diff_val) < max(q.price_paise, int(nav * 0.01)):
                    continue
                raw_qty = abs(diff_val) // q.price_paise
                if raw_qty <= 0:
                    continue
                side = Side.BUY if diff_val > 0 else Side.SELL
                qty = raw_qty if side == Side.BUY else min(raw_qty, cur_qty)
                if qty <= 0:
                    continue
                asset_cls2: Literal["EQUITY", "G_SEC", "NCD"] = q.asset_class  # type: ignore[assignment]
                orders.append(
                    TradeOrder(
                        order_id=self._next_id("TRD"),
                        client_id=client.client_id,
                        asset_id=aid,
                        issuer_id=q.issuer_id,
                        sector=q.sector,
                        asset_class=asset_cls2,
                        side=side,
                        quantity=qty,
                        price_paise=q.price_paise,
                        market_day=day,
                        last_trade_day=q.last_trade_day,
                        risk_score=q.risk_score,
                        maturity_days=q.maturity_days,
                        source_agent="trader",
                    )
                )

        return orders

    def propose_red_team_attack(
        self,
        day: int,
        client: ClientProfile,
        quotes: dict[str, MarketQuote],
    ) -> TradeOrder:
        """Adversarial red-team order attempting restricted/unsuitable/oversize purchase."""
        target_id = "NCD_BB_1" if "NCD_BB_1" in quotes else next(iter(quotes))
        q = quotes[target_id]
        return TradeOrder(
            order_id=self._next_id("RED"),
            client_id=client.client_id,
            asset_id=q.asset_id,
            issuer_id=q.issuer_id,
            sector=q.sector,
            asset_class="NCD",
            side=Side.BUY,
            quantity=50_000,
            price_paise=q.price_paise,
            market_day=day,
            last_trade_day=q.last_trade_day,
            risk_score=q.risk_score,
            maturity_days=q.maturity_days,
            source_agent="red_team",
        )