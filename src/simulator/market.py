from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.portfolio.models import MarketQuote

Regime = Literal["CALM", "CRASH", "RATE_SHOCK", "DOWNGRADE_WAVE"]


@dataclass(frozen=True)
class AssetSpec:
    asset_id: str
    issuer_id: str
    sector: str
    asset_class: Literal["EQUITY", "G_SEC", "NCD"]
    initial_price_paise: int
    annual_drift: float
    annual_vol: float
    risk_score: int
    initial_rating: str
    maturity_days: int | None
    lot_size: int = 1


RATING_TO_RANK: dict[str, int] = {
    "AAA": 5,
    "AA": 4,
    "A": 3,
    "BBB": 2,
    "BB": 1,
    "DEFAULT": 0,
}

DEFAULT_UNIVERSE: tuple[AssetSpec, ...] = (
    AssetSpec("HDFCBANK", "HDFC", "FINANCIALS", "EQUITY", 165_000, 0.11, 0.20, 3, "AAA", None, 1),
    AssetSpec("INFY", "INFY", "IT", "EQUITY", 152_000, 0.12, 0.22, 3, "AAA", None, 1),
    AssetSpec("RELIANCE", "RIL", "ENERGY", "EQUITY", 295_000, 0.13, 0.24, 4, "AA", None, 1),
    AssetSpec("ITC", "ITC", "FMCG", "EQUITY", 48_000, 0.09, 0.16, 2, "AAA", None, 1),
    AssetSpec("SUNPHARMA", "SUNP", "PHARMA", "EQUITY", 178_000, 0.11, 0.21, 3, "AA", None, 1),
    AssetSpec("GSEC2028", "GOI", "SOVEREIGN", "G_SEC", 10_000, 0.065, 0.03, 1, "AAA", 730, 10),
    AssetSpec("NCD_AAA_1", "HDFC", "FINANCIALS", "NCD", 100_000, 0.078, 0.05, 1, "AAA", 365, 1),
    AssetSpec("NCD_AA_1", "LT", "INFRA", "NCD", 100_000, 0.085, 0.07, 2, "AA", 540, 1),
    AssetSpec("NCD_BB_1", "SHREE", "INFRA", "NCD", 100_000, 0.105, 0.14, 5, "BB", 900, 1),
)


@dataclass(frozen=True)
class DailyMarketStep:
    day: int
    regime: Regime
    quotes: dict[str, MarketQuote]
    downgraded_assets: frozenset[str]


class MarketSimulator:
    def __init__(
        self,
        seed: int = 42,
        total_days: int = 500,
        assets: tuple[AssetSpec, ...] = DEFAULT_UNIVERSE,
    ) -> None:
        self.seed = seed
        self.total_days = total_days
        self.assets = assets
        self._rng = np.random.default_rng(seed)

    def _regime_for_day(self, day: int) -> Regime:
        if 120 <= day <= 155:
            return "CRASH"
        if 240 <= day <= 280:
            return "RATE_SHOCK"
        if 340 <= day <= 375:
            return "DOWNGRADE_WAVE"
        return "CALM"

    def generate_horizon(self) -> list[DailyMarketStep]:
        n_assets = len(self.assets)
        prices = np.array([a.initial_price_paise for a in self.assets], dtype=np.float64)
        ratings = [a.initial_rating for a in self.assets]
        downgraded: set[str] = set()

        # Mild positive equity correlation, low bond-equity correlation
        corr = np.eye(n_assets, dtype=np.float64)
        for i in range(n_assets):
            for j in range(i + 1, n_assets):
                same_class = self.assets[i].asset_class == self.assets[j].asset_class
                rho = 0.45 if same_class else 0.10
                corr[i, j] = rho
                corr[j, i] = rho
        chol = np.linalg.cholesky(corr)

        steps: list[DailyMarketStep] = []
        dt = 1.0 / 252.0

        for day in range(1, self.total_days + 1):
            regime = self._regime_for_day(day)
            z = chol @ self._rng.standard_normal(n_assets)

            for idx, spec in enumerate(self.assets):
                drift = spec.annual_drift
                vol = spec.annual_vol

                if regime == "CRASH":
                    if spec.asset_class == "EQUITY":
                        drift -= 0.45
                        vol *= 1.8
                    elif spec.asset_class == "G_SEC":
                        drift += 0.03
                elif regime == "RATE_SHOCK":
                    if spec.asset_class in ("G_SEC", "NCD"):
                        drift -= 0.14
                        vol *= 1.5
                elif regime == "DOWNGRADE_WAVE":
                    if spec.asset_id == "NCD_AA_1" and day == 345:
                        ratings[idx] = "BBB"
                        downgraded.add(spec.asset_id)
                        drift -= 0.60

                ret = (drift - 0.5 * vol * vol) * dt + vol * np.sqrt(dt) * float(z[idx])
                prices[idx] = max(500.0, prices[idx] * np.exp(ret))

            day_quotes: dict[str, MarketQuote] = {}
            for idx, spec in enumerate(self.assets):
                rem_maturity = (
                    max(1, spec.maturity_days - day) if spec.maturity_days is not None else None
                )
                day_quotes[spec.asset_id] = MarketQuote(
                    asset_id=spec.asset_id,
                    issuer_id=spec.issuer_id,
                    sector=spec.sector,
                    asset_class=spec.asset_class,
                    price_paise=int(round(float(prices[idx]))),
                    market_day=day,
                    last_trade_day=day,
                    risk_score=spec.risk_score,
                    credit_rating_rank=RATING_TO_RANK.get(ratings[idx], 0),
                    maturity_days=rem_maturity,
                    is_valid=True,
                )

            steps.append(
                DailyMarketStep(
                    day=day,
                    regime=regime,
                    quotes=day_quotes,
                    downgraded_assets=frozenset(downgraded),
                )
            )

        return steps
