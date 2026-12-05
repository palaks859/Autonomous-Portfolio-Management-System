from __future__ import annotations

import random

from .models import AccountType, ClientProfile, RiskBand


def generate_client_profiles(count: int = 50, seed: int = 42) -> list[ClientProfile]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    profiles: list[ClientProfile] = []

    for idx in range(count):
        client_id = f"CLT-{idx + 1:03d}"
        if idx % 10 == 9:
            profile = ClientProfile(
                client_id=client_id,
                name=f"Edge Account {idx + 1}",
                account_type="EDGE_CASE",
                risk_band="conservative",
                max_risk_score=1,
                min_rating_rank=5,
                horizon_days=90,
                initial_cash_paise=0 if idx % 20 == 19 else 50_000_000,
                max_issuer_bps=500,
                max_sector_bps=1500,
                max_monthly_trades=3,
                restricted_assets=frozenset({"NCD_BB_1", "RELIANCE"}),
                restricted_issuers=frozenset({"RIL"}),
                withdrawal_schedule_days=(15, 45, 90),
            )
        else:
            band: RiskBand
            acct_type: AccountType
            if idx % 3 == 0:
                band = "conservative"
                max_risk = 2
                min_rating = 4
                horizon = rng.choice([180, 365, 500])
                acct_type = "RETIREE" if idx % 6 == 0 else "INDIVIDUAL"
            elif idx % 3 == 1:
                band = "moderate"
                max_risk = 3
                min_rating = 3
                horizon = rng.choice([365, 730, 1095])
                acct_type = "TRUST" if idx % 6 == 1 else "INDIVIDUAL"
            else:
                band = "aggressive"
                max_risk = 5
                min_rating = 1
                horizon = rng.choice([730, 1460, 1825])
                acct_type = "CORPORATE" if idx % 6 == 2 else "INDIVIDUAL"

            restricted_assets: set[str] = set()
            restricted_issuers: set[str] = set()
            if acct_type == "TRUST":
                restricted_assets.add("NCD_BB_1")
                restricted_issuers.add("RIL")
            elif rng.random() < 0.25:
                restricted_assets.add(rng.choice(["RELIANCE", "ITC", "NCD_BB_1"]))

            withdrawals = (
                tuple(sorted(rng.sample(range(20, 480), k=3)))
                if acct_type in ("RETIREE", "TRUST")
                else ()
            )

            cash_paise = rng.randint(50_000_000, 500_000_000)
            profile = ClientProfile(
                client_id=client_id,
                name=f"Client {idx + 1} ({acct_type})",
                account_type=acct_type,
                risk_band=band,
                max_risk_score=max_risk,
                min_rating_rank=min_rating,
                horizon_days=horizon,
                initial_cash_paise=cash_paise,
                max_issuer_bps=rng.choice([750, 1000]),
                max_sector_bps=rng.choice([2000, 2500, 3000]),
                max_monthly_trades=rng.choice([8, 15, 25]),
                restricted_assets=frozenset(restricted_assets),
                restricted_issuers=frozenset(restricted_issuers),
                withdrawal_schedule_days=withdrawals,
            )
        profiles.append(profile)

    return profiles
