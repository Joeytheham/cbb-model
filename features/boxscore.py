"""Leakage-safe, opponent-adjusted box-score ratings (tempo, efficiency, Four Factors).

Same rules as features/ratings.py: every feature for a game comes from games on EARLIER DATES only.
All of a date's games get their features first; only then do that date's box scores update ratings.

For each per-possession stat S a team has an offense rating o_S and a defense rating d_S (what it allows).
Expected value of S for team X's offense against team Y = mu_S + o_S[X] + d_S[Y] +/- home bias,
updated by the prediction error with a learning rate that decays with the number of box games seen.
Tempo is one rating per team: expected possessions per 40 min = mu + p[X] + p[Y].

Games without a usable box score (NaN poss) neither update ratings nor count toward n.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

# offense stats, computed for side X against opponent Y from the raw box columns
STATS = ["eff", "efg", "tov", "orb", "ftr", "tpar"]

# feature groups added to the model one at a time (see run_baseline.py --ablate)
GROUPS = {
    "eff": ["box_margin"],
    "tempo": ["tempo_x_margin"],
    "four_factors": ["efg_diff", "tov_diff", "orb_diff", "ftr_diff"],
    "tpar": ["tpar_diff"],
}
# totals-model groups (models/totals.py, run_totals.py --ablate); not used by the margin model
TOTAL_GROUPS = {
    "box_total": ["box_total"],
    "tempo": ["tempo_dev"],
    "four_factors_sum": ["efg_sum", "tov_sum", "orb_sum", "ftr_sum"],
    "tpar_sum": ["tpar_sum"],
}


def _side_stats(r, x: str, y: str, tempo_poss: float) -> dict:
    g = lambda side, s: getattr(r, f"{side}_{s}")
    fga = g(x, "fga")
    return {
        "eff": 100 * g(x, "pts") / tempo_poss,
        "efg": (g(x, "fgm") + 0.5 * g(x, "tpm")) / fga,
        "tov": g(x, "tov") / tempo_poss,
        "orb": g(x, "oreb") / max(g(x, "oreb") + g(y, "dreb"), 1),
        "ftr": g(x, "fta") / fga,
        "tpar": g(x, "tpa") / fga,
    }


def build_box_features(
    games: pd.DataFrame,
    carry: float = 0.6,
    k0: float = 0.30,
    k_floor: float = 0.05,
    tau: float = 8.0,
    return_state: bool = False,
):
    """Return one row per game_id with pregame box-score features."""
    need = {"game_id", "season", "date", "home", "away", "neutral", "poss", "minutes", "a_pts", "h_pts"}
    missing = need - set(games.columns)
    if missing:
        raise ValueError(f"games table is missing box-score columns: {sorted(missing)}")

    g = games.copy()
    g["date"] = pd.to_datetime(g["date"])
    g = g.sort_values(["date", "game_id"]).reset_index(drop=True)

    o = {s: defaultdict(float) for s in STATS}
    d = {s: defaultdict(float) for s in STATS}
    pace = defaultdict(float)
    n = defaultdict(int)
    # running league sums: mean of each stat, and home-minus-away gap in non-neutral games
    sums = {s: 0.0 for s in STATS + ["tempo"]}
    cnt = 0
    hsum = {s: 0.0 for s in STATS}
    hcnt = 0
    current_season = None
    feats = []

    for _, day in g.groupby("date", sort=True):
        season = day["season"].iloc[0]
        if season != current_season:
            for t in list(n):
                pace[t] *= carry
                for s in STATS:
                    o[s][t] *= carry
                    d[s][t] *= carry
                n[t] = 0
            current_season = season
        mu = {s: (sums[s] / cnt if cnt else np.nan) for s in sums}
        hb = {s: (hsum[s] / hcnt / 2 if hcnt else 0.0) for s in STATS}

        # 1) features from prior information only
        preds = []
        for r in day.itertuples(index=False):
            row, ph, pa, pt = _box_row(o, d, pace, n, mu, hb, r)
            feats.append(row)
            preds.append((r, ph, pa, pt))

        # 2) only now update with today's box scores
        for r, ph, pa, pt in preds:
            if not (r.poss > 0):
                continue
            h, a = r.home, r.away
            tempo = r.poss * 200 / r.minutes
            obs_h = _side_stats(r, "h", "a", r.poss)
            obs_a = _side_stats(r, "a", "h", r.poss)
            kh = k_floor + (k0 - k_floor) * np.exp(-n[h] / tau)
            ka = k_floor + (k0 - k_floor) * np.exp(-n[a] / tau)
            if cnt:  # first day of all: no league mean yet, just accumulate
                for s in STATS:
                    e_h, e_a = obs_h[s] - ph[s], obs_a[s] - pa[s]
                    o[s][h] += kh * e_h
                    d[s][a] += ka * e_h
                    o[s][a] += ka * e_a
                    d[s][h] += kh * e_a
                e_t = tempo - pt
                pace[h] += kh * e_t / 2
                pace[a] += ka * e_t / 2
        for r, _, _, _ in preds:
            if not (r.poss > 0):
                continue
            obs_h = _side_stats(r, "h", "a", r.poss)
            obs_a = _side_stats(r, "a", "h", r.poss)
            for s in STATS:
                sums[s] += (obs_h[s] + obs_a[s]) / 2
                if not r.neutral:
                    hsum[s] += obs_h[s] - obs_a[s]
            sums["tempo"] += r.poss * 200 / r.minutes
            cnt += 1
            hcnt += 0 if r.neutral else 1
            n[r.home] += 1
            n[r.away] += 1

    f = _fill(pd.DataFrame(feats))
    if return_state:
        return f, dict(o=o, d=d, pace=pace, n=n, sums=sums, cnt=cnt, hsum=hsum, hcnt=hcnt,
                       current_season=current_season, carry=carry)
    return f


def _box_row(o, d, pace, n, mu, hb, r):
    h, a = r.home, r.away
    hf = 0 if r.neutral else 1
    ph = {s: mu[s] + o[s][h] + d[s][a] + hf * hb[s] for s in STATS}
    pa = {s: mu[s] + o[s][a] + d[s][h] - hf * hb[s] for s in STATS}
    pt = mu["tempo"] + pace[h] + pace[a]
    row = dict(game_id=r.game_id, pred_tempo=pt, box_n_h=n[h], box_n_a=n[a])
    row["box_margin"] = pt * (ph["eff"] - pa["eff"]) / 100
    row["tempo_x_margin"] = (pt - mu["tempo"]) * (ph["eff"] - pa["eff"]) / 100
    row["box_total"] = pt * (ph["eff"] + pa["eff"]) / 100
    row["tempo_dev"] = pt - mu["tempo"]
    for s in STATS[1:]:
        row[f"{s}_diff"] = ph[s] - pa[s]
        row[f"{s}_sum"] = ph[s] + pa[s] - 2 * mu[s]
    return row, ph, pa, pt


def _fill(f: pd.DataFrame) -> pd.DataFrame:
    cols = [c for grp in list(GROUPS.values()) + list(TOTAL_GROUPS.values()) for c in grp]
    f[cols] = f[cols].fillna(0.0)  # only the very first date lacks a league mean
    return f


def box_features_from_state(state: dict, new: pd.DataFrame) -> pd.DataFrame:
    """Box features for unplayed games on ONE date after every game in `state`
    (from build_box_features(..., return_state=True)). Same numbers as a full replay."""
    if pd.to_datetime(new["date"]).nunique() != 1:
        raise ValueError("box_features_from_state takes games from a single date")
    o = {s: defaultdict(float, state["o"][s]) for s in STATS}
    d = {s: defaultdict(float, state["d"][s]) for s in STATS}
    pace, n = defaultdict(float, state["pace"]), defaultdict(int, state["n"])
    if new["season"].iloc[0] != state["current_season"]:
        for t in list(n):
            pace[t] *= state["carry"]
            for s in STATS:
                o[s][t] *= state["carry"]
                d[s][t] *= state["carry"]
            n[t] = 0
    sums, cnt, hsum, hcnt = state["sums"], state["cnt"], state["hsum"], state["hcnt"]
    mu = {s: (sums[s] / cnt if cnt else np.nan) for s in sums}
    hb = {s: (hsum[s] / hcnt / 2 if hcnt else 0.0) for s in STATS}
    return _fill(pd.DataFrame([_box_row(o, d, pace, n, mu, hb, r)[0] for r in new.itertuples(index=False)]))
