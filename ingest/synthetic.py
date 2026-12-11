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


def add_synthetic_box(games: pd.DataFrame, seed=11) -> pd.DataFrame:
    """Fake box scores consistent with each game's score (2*FGM + 3PM + FTM == PTS). SYNTHETIC."""
    rng = np.random.default_rng(seed)
    g = games.copy()
    n = len(g)
    g["poss"] = rng.normal(68, 4, n).round(1)
    g["minutes"] = 200.0
    for side, col in (("a", "away_score"), ("h", "home_score")):
        pts = g[col].clip(lower=30).astype(int).values
        g[col] = pts
        tpm = rng.integers(4, 11, n)
        ftm = rng.integers(6, 18, n)
        ftm = ftm + ((pts - tpm - ftm) % 2)  # make the remaining points even
        fgm = (pts - tpm - ftm) // 2
        vals = dict(fgm=fgm, fga=fgm + rng.integers(25, 35, n), tpm=tpm, tpa=tpm + rng.integers(10, 18, n),
                    ftm=ftm, fta=ftm + rng.integers(2, 8, n), oreb=rng.integers(5, 15, n),
                    dreb=rng.integers(18, 30, n), ast=rng.integers(8, 18, n), stl=rng.integers(3, 10, n),
                    blk=rng.integers(1, 6, n), tov=rng.integers(8, 16, n), pf=rng.integers(12, 22, n), pts=pts)
        vals["reb"] = vals["oreb"] + vals["dreb"]
        for k, v in vals.items():
            g[f"{side}_{k}"] = v.astype(float)
    return g
