"""SYNTHETIC data for testing the pipeline. Results from this say nothing about real profitability.

Teams have hidden true strengths that drift between seasons. The fake "market"
line is the true expected margin plus small noise, i.e. a very sharp market. A
correct pipeline should therefore find NO edge here: win rate near or below
break-even. If this ever shows 55%+, something is leaking.
"""
import numpy as np
import pandas as pd


def make_synthetic(n_teams=150, seasons=(2021, 2022, 2023, 2024, 2025), games_per_team=28, seed=7,
                   market_noise=1.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    off = rng.normal(0, 4, n_teams)
    dfn = rng.normal(0, 4, n_teams)
    rows = []
    for si, season in enumerate(seasons):
        if si > 0:
            off = 0.7 * off + rng.normal(0, 4 * np.sqrt(1 - 0.49), n_teams)
            dfn = 0.7 * dfn + rng.normal(0, 4 * np.sqrt(1 - 0.49), n_teams)
        n_games = n_teams * games_per_team // 2
        days = np.sort(rng.integers(0, 130, n_games))
        start = pd.Timestamp(season - 1, 11, 4)
        for i, d in enumerate(days):
            h, a = rng.choice(n_teams, 2, replace=False)
            neutral = bool(rng.random() < 0.08)
            hf = 0 if neutral else 1
            exp_h = 70 + off[h] + dfn[a] + hf * 1.75
            exp_a = 70 + off[a] + dfn[h] - hf * 1.75
            hs = int(round(rng.normal(exp_h, 8)))
            as_ = int(round(rng.normal(exp_a, 8)))
            mkt = (exp_h - exp_a) + rng.normal(0, market_noise)
            rows.append(
                dict(
                    game_id=f"{season}-{i:06d}", season=season, date=start + pd.Timedelta(days=int(d)),
                    home=f"T{h:03d}", away=f"T{a:03d}", neutral=neutral, home_score=hs, away_score=as_,
                    closing_spread=-round(mkt * 2) / 2, source="SYNTHETIC",
                )
            )
    return pd.DataFrame(rows)
