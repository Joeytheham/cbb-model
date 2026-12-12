"""Leakage-safe team ratings.

Every feature for a game is computed from games played on EARLIER DATES only.
Games on the same date are scored first and only then used to update ratings,
so a game never "sees" a result that was not final at tip-off.

Why we build ratings ourselves instead of downloading Barttorvik/KenPom ratings:
published ratings are usually a current snapshot that already contains the
results you are trying to predict. Using them in a backtest leaks the future.

Convention: off = points a team scores above average; dfn = points its
opponents score against it above average (positive dfn = BAD defense).
"""
from collections import defaultdict

import numpy as np
import pandas as pd


def build_features(
    games: pd.DataFrame,
    hca: float = 3.5,      # home-court advantage in points
    carry: float = 0.6,    # share of a rating kept into the next season
    k0: float = 0.35,      # learning rate for a team's first games
    k_floor: float = 0.06,  # learning rate once a team has many games
    tau: float = 8.0,      # how fast the learning rate decays (in games)
    return_state: bool = False,  # also return the end-of-history ratings (features_from_state)
):
    need = {"game_id", "season", "date", "home", "away", "neutral", "home_score", "away_score"}
    missing = need - set(games.columns)
    if missing:
        raise ValueError(f"games table is missing columns: {sorted(missing)}")

    g = games.copy()
    g["date"] = pd.to_datetime(g["date"])
    g = g.sort_values(["date", "game_id"]).reset_index(drop=True)

    off, dfn = defaultdict(float), defaultdict(float)
    n_season = defaultdict(int)
    last_played = {}
    tot_pts, tot_teamgames = 0.0, 0
    current_season = None
    feats = []

    for _, day in g.groupby("date", sort=True):
        season = day["season"].iloc[0]
        if season != current_season:
            for t in list(off):
                off[t] *= carry
                dfn[t] *= carry
                n_season[t] = 0
            current_season = season
        mu = tot_pts / tot_teamgames if tot_teamgames else 70.0
        today = day["date"].iloc[0]

        # 1) features for all of today's games, using only prior information
        updates = []
        for r in day.itertuples(index=False):
            row, pred_h, pred_a = _game_row(off, dfn, n_season, last_played, mu, hca, today, r)
            feats.append(row)
            updates.append((r, pred_h, pred_a))

        # 2) only now update ratings with today's results
        for r, pred_h, pred_a in updates:
            h, a = r.home, r.away
            e_h, e_a = r.home_score - pred_h, r.away_score - pred_a
            kh = k_floor + (k0 - k_floor) * np.exp(-n_season[h] / tau)
            ka = k_floor + (k0 - k_floor) * np.exp(-n_season[a] / tau)
            off[h] += kh * e_h
            dfn[a] += ka * e_h
            off[a] += ka * e_a
            dfn[h] += kh * e_a
        for r, _, _ in updates:
            n_season[r.home] += 1
            n_season[r.away] += 1
            last_played[r.home] = last_played[r.away] = today
            tot_pts += r.home_score + r.away_score
            tot_teamgames += 2

    out = _derived(g.merge(pd.DataFrame(feats), on="game_id", how="left"))
    if return_state:
        state = dict(off=off, dfn=dfn, n_season=n_season, last_played=last_played, tot_pts=tot_pts,
                     tot_teamgames=tot_teamgames, current_season=current_season, hca=hca, carry=carry)
        return out, state
    return out


def _game_row(off, dfn, n_season, last_played, mu, hca, today, r):
    h, a = r.home, r.away
    hf = 0 if r.neutral else 1
    pred_h = mu + off[h] + dfn[a] + hf * hca / 2
    pred_a = mu + off[a] + dfn[h] - hf * hca / 2
    rest_h = min((today - last_played[h]).days, 7) if h in last_played else 7
    rest_a = min((today - last_played[a]).days, 7) if a in last_played else 7
    row = dict(
        game_id=r.game_id, off_h=off[h], def_h=dfn[h], off_a=off[a], def_a=dfn[a],
        n_h=n_season[h], n_a=n_season[a], rest_h=rest_h, rest_a=rest_a,
        home_flag=hf, raw_margin=pred_h - pred_a, raw_total=pred_h + pred_a,
    )
    return row, pred_h, pred_a


def _derived(out: pd.DataFrame) -> pd.DataFrame:
    out["margin"] = out["home_score"] - out["away_score"]
    out["rest_diff"] = out["rest_h"] - out["rest_a"]
    out["conf"] = np.minimum(1.0, np.minimum(out["n_h"], out["n_a"]) / 10.0)
    out["raw_margin_conf"] = out["raw_margin"] * out["conf"]
    out["total"] = out["home_score"] + out["away_score"]
    out["raw_total_conf"] = out["raw_total"] * out["conf"]
    return out


def features_from_state(state: dict, new: pd.DataFrame) -> pd.DataFrame:
    """Features for unplayed games on ONE date after every game in `state` (from build_features(...,
    return_state=True)). Same numbers as replaying the whole history, without the replay."""
    day = pd.to_datetime(new["date"]).unique()
    if len(day) != 1:
        raise ValueError("features_from_state takes games from a single date")
    today = pd.Timestamp(day[0])
    off, dfn, n_season = defaultdict(float, state["off"]), defaultdict(float, state["dfn"]), defaultdict(int, state["n_season"])
    if new["season"].iloc[0] != state["current_season"]:  # same new-season shrink as build_features
        for t in list(off):
            off[t] *= state["carry"]
            dfn[t] *= state["carry"]
            n_season[t] = 0
    mu = state["tot_pts"] / state["tot_teamgames"] if state["tot_teamgames"] else 70.0
    rows = [_game_row(off, dfn, n_season, state["last_played"], mu, state["hca"], today, r)[0]
            for r in new.itertuples(index=False)]
    g = new.copy()
    g["date"] = pd.to_datetime(g["date"])
    for c in ("home_score", "away_score"):
        if c not in g:
            g[c] = np.nan
    return _derived(g.merge(pd.DataFrame(rows), on="game_id", how="left"))
