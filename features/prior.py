"""Last season's rating as an explicit early-season input (found during step 2c, 2026-12-11).

prior_h/prior_a = the team's net rating (off - def) going into its LAST game of the previous season
(a pre-game value, so it never contains a later result). The feature fades out as the team plays:
    prior_diff_early = exp(-n_h/8) * prior_h - exp(-n_a/8) * prior_a
Out of sample it cut MAE by 0.04 (2024-25) / 0.07 (2026-27), and by ~0.24 in games before a team's
10th game. ratings.py already carries 60% of last season into the new one; the model wanted more.
"""
import numpy as np
import pandas as pd

TAU = 8.0


def prior_table(feat: pd.DataFrame) -> pd.DataFrame:
    """season, team, prior: each team's last pre-game net rating of season-1, keyed to season."""
    t = pd.concat([pd.DataFrame({"season": feat["season"], "date": feat["date"], "team": feat["home"],
                                 "net": feat["off_h"] - feat["def_h"]}),
                   pd.DataFrame({"season": feat["season"], "date": feat["date"], "team": feat["away"],
                                 "net": feat["off_a"] - feat["def_a"]})])
    last = t.sort_values("date").groupby(["season", "team"])["net"].last().reset_index()
    last["season"] += 1
    return last.rename(columns={"net": "prior"})


def add_prior(games_feat: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add prior_h, prior_a and prior_diff_early to any frame with season, home, away, n_h, n_a."""
    f = games_feat.drop(columns=[c for c in ("prior_h", "prior_a", "prior_diff_early") if c in games_feat])
    for side, col in (("h", "home"), ("a", "away")):
        f = f.merge(table.rename(columns={"team": col, "prior": f"prior_{side}"}), on=["season", col], how="left")
        f[f"prior_{side}"] = f[f"prior_{side}"].fillna(0.0)  # new D1 teams: average
    f["prior_diff_early"] = np.exp(-f["n_h"] / TAU) * f["prior_h"] - np.exp(-f["n_a"] / TAU) * f["prior_a"]
    return f
