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

# Daily re-solved ratings (added 2026-12-14). The step-by-step (Elo-style) ratings below nudge a team after
# each game and never revisit it, so a November result is never re-judged once the opponent's real level is
# known; early-season ratings come out too close together. Each morning we therefore re-fit every team's
# offense/defense (plus league scoring level and home court) by ridge least squares on ALL earlier games of
# the season, pulled toward carry * last season's final rating. off/def/raw_margin/raw_total are the solved
# values; the old step-by-step margin stays as the feature elo_margin.
# Walk-forward test 2024-27 (FEATURES + elo_margin vs before): select 2024-25 -0.029 MAE (CI -0.053..-0.005),
# confirm 2026-27 -0.064 (CI -0.092..-0.035); better in every season; biggest in a team's first 10 games.
RATINGS_VERSION = 2  # bump when the saved state's format changes (app.py cache key)
SOLVE_LAM = 1.0      # pull toward the carried prior, in "games" of evidence per rating
HCA_WEIGHT = 50.0    # pull of the fitted home-court value toward hca
MU_PRIOR = 70.0      # league points per team-game before any game of a season (data dominates after day 1)


class _Solver:
    """Normal equations for points = mu + off[team] + def[opp] +/- hca/2, one row per team-game."""

    def __init__(self, n_teams: int):
        self.T = n_teams
        self.P = 2 * n_teams + 2
        self.ata = np.zeros((self.P, self.P))
        self.atb = np.zeros(self.P)
        self.prior = np.zeros(2 * n_teams)

    def grow(self, n_teams: int):
        if n_teams <= self.T:
            return
        old, T = self, n_teams
        P = 2 * T + 2
        idx = np.r_[np.arange(old.T), T + np.arange(old.T), 2 * T, 2 * T + 1]
        ata, atb, prior = np.zeros((P, P)), np.zeros(P), np.zeros(2 * T)
        ata[np.ix_(idx, idx)], atb[idx] = old.ata, old.atb
        prior[idx[:2 * old.T]] = old.prior
        self.T, self.P, self.ata, self.atb, self.prior = T, P, ata, atb, prior

    def new_season(self, carry: float, hca: float):
        theta = self.solve(hca)
        self.prior = carry * theta[:2 * self.T]
        self.ata[:] = 0.0
        self.atb[:] = 0.0

    def add(self, t: int, o: int, side: float, pts: float):
        idx = np.array([2 * self.T, t, self.T + o, 2 * self.T + 1])
        c = np.array([1.0, 1.0, 1.0, side / 2])
        self.ata[np.ix_(idx, idx)] += np.outer(c, c)
        self.atb[idx] += c * pts

    def solve(self, hca: float) -> np.ndarray:
        T = self.T
        r, b = self.ata.copy(), self.atb.copy()
        d = np.arange(2 * T)
        r[d, d] += SOLVE_LAM
        b[:2 * T] += SOLVE_LAM * self.prior
        r[2 * T, 2 * T] += 1e-3
        b[2 * T] += 1e-3 * MU_PRIOR
        r[2 * T + 1, 2 * T + 1] += HCA_WEIGHT
        b[2 * T + 1] += HCA_WEIGHT * hca
        return np.linalg.solve(r, b)

    def copy(self):
        c = _Solver.__new__(_Solver)
        c.T, c.P, c.ata, c.atb, c.prior = self.T, self.P, self.ata.copy(), self.atb.copy(), self.prior.copy()
        return c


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
    team_ix = {}
    solver = _Solver(0)

    for _, day in g.groupby("date", sort=True):
        season = day["season"].iloc[0]
        if season != current_season:
            for t in list(off):
                off[t] *= carry
                dfn[t] *= carry
                n_season[t] = 0
            if current_season is not None:
                solver.new_season(carry, hca)
            current_season = season
        mu = tot_pts / tot_teamgames if tot_teamgames else 70.0
        today = day["date"].iloc[0]
        for t in pd.unique(day[["home", "away"]].values.ravel()):
            team_ix.setdefault(t, len(team_ix))
        solver.grow(len(team_ix))
        theta = solver.solve(hca)

        # 1) features for all of today's games, using only prior information
        updates = []
        for r in day.itertuples(index=False):
            row, pred_h, pred_a = _game_row(off, dfn, n_season, last_played, mu, hca, today, r)
            row.update(_solved_row(theta, team_ix, solver.T, r))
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
            hf = 0.0 if r.neutral else 1.0
            h_i, a_i = team_ix[r.home], team_ix[r.away]
            solver.add(h_i, a_i, hf, r.home_score)
            solver.add(a_i, h_i, -hf, r.away_score)
            n_season[r.home] += 1
            n_season[r.away] += 1
            last_played[r.home] = last_played[r.away] = today
            tot_pts += r.home_score + r.away_score
            tot_teamgames += 2

    out = _derived(g.merge(pd.DataFrame(feats), on="game_id", how="left"))
    if return_state:
        state = dict(off=off, dfn=dfn, n_season=n_season, last_played=last_played, tot_pts=tot_pts,
                     tot_teamgames=tot_teamgames, current_season=current_season, hca=hca, carry=carry,
                     team_ix=dict(team_ix), solver=solver.copy())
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
        home_flag=hf, elo_margin=pred_h - pred_a, elo_total=pred_h + pred_a,
    )
    return row, pred_h, pred_a


def _solved_row(theta, team_ix, T, r):
    """Re-solved ratings for one game; replaces the step-by-step off/def/raw_margin/raw_total.
    A team never seen before gets the average (0). Keeps the step-by-step margin as elo_margin."""
    h, a = team_ix.get(r.home), team_ix.get(r.away)
    o = lambda i: theta[i] if i is not None else 0.0  # noqa: E731
    d = lambda i: theta[T + i] if i is not None else 0.0  # noqa: E731
    mu, hca = theta[2 * T], theta[2 * T + 1]
    hf = 0 if r.neutral else 1
    pred_h = mu + o(h) + d(a) + hf * hca / 2
    pred_a = mu + o(a) + d(h) - hf * hca / 2
    return dict(off_h=o(h), def_h=d(h), off_a=o(a), def_a=d(a), hca_used=hca,
                raw_margin=pred_h - pred_a, raw_total=pred_h + pred_a)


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
    if "solver" not in state:
        raise ValueError("rating state is from an older version (no 'solver'): rebuild it with build_features")
    solver = state["solver"].copy()
    if new["season"].iloc[0] != state["current_season"]:  # same new-season shrink as build_features
        for t in list(off):
            off[t] *= state["carry"]
            dfn[t] *= state["carry"]
            n_season[t] = 0
        solver.new_season(state["carry"], state["hca"])
    mu = state["tot_pts"] / state["tot_teamgames"] if state["tot_teamgames"] else 70.0
    theta = solver.solve(state["hca"])
    rows = []
    for r in new.itertuples(index=False):
        row = _game_row(off, dfn, n_season, state["last_played"], mu, state["hca"], today, r)[0]
        row.update(_solved_row(theta, state["team_ix"], solver.T, r))
        rows.append(row)
    g = new.copy()
    g["date"] = pd.to_datetime(g["date"])
    for c in ("home_score", "away_score"):
        if c not in g:
            g[c] = np.nan
    return _derived(g.merge(pd.DataFrame(rows), on="game_id", how="left"))
