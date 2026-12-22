"""Baseline margin model: ridge regression on leakage-safe rating features."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_FEATURES = ["raw_margin", "raw_margin_conf", "home_flag", "rest_diff"]
# box-score groups kept by `python run_baseline.py --ablate` (features/boxscore.py GROUPS)
# 2026-12-11 ablation (select 2024-25 / confirm 2026-27 MAE): base 9.069/9.240 -> 9.015/9.158.
# "eff" (box_margin) was dropped: no gain over raw_margin. tempo gain was tiny (0.003).
BOX_FEATURES = ["tempo_x_margin", "efg_diff", "tov_diff", "orb_diff", "ftr_diff", "tpar_diff"]
# 2026-12-11 (step 2c): last season's rating as an early-season input. Select -0.043 (CI -0.060..-0.027),
# confirm -0.065 (CI -0.095..-0.035). Roster continuity (features/players.py) added nothing beyond it: not used.
PRIOR_FEATURES = ["prior_diff_early"]
# 2026-12-11 (step 2c item 4): recent absences, minutes-weighted, last 3 games vs season availability
# (features/absences.py). Select -0.014 (CI -0.024..-0.005), confirm -0.010 (CI -0.023..+0.005).
ABSENCE_FEATURES = ["abs_diff"]
# 2026-12-11 (step 2c): roster-based prior incl. incoming transfers (features/transfers.py): last season's
# old-team rating, individual production and newcomer share of this season's minutes-weighted roster.
# Select -0.056 (CI -0.083..-0.033), confirm -0.016 (CI -0.048..+0.019); biggest in a team's first 10 games.
ROSTER_FEATURES = ["rost_old_diff", "rost_indiv_diff", "rost_new_diff"]
# 2026-12-14: raw_margin now comes from daily re-solved ratings (features/ratings.py); the old step-by-step
# margin is kept as elo_margin. Select -0.029 (CI -0.053..-0.005), confirm -0.064 (CI -0.092..-0.035).
ELO_FEATURES = ["elo_margin"]
# early conference play: smaller home edge and rating gaps in a team's first conference games (features/conference.py)
CONF_FEATURES = ["conf_early_hf", "conf_early_m"]
FEATURES = BASE_FEATURES + BOX_FEATURES + PRIOR_FEATURES + ABSENCE_FEATURES + ROSTER_FEATURES + ELO_FEATURES + CONF_FEATURES


def make_model(alpha: float = 10.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


# plain-language names for the "why" panel in app.py; contributions are in HOME-margin points
FEATURE_GROUPS = {
    "Team strength ratings (points scored/allowed, opponent-adjusted)": ["raw_margin", "raw_margin_conf", "elo_margin"],
    "Home court": ["home_flag"],
    "Rest days": ["rest_diff"],
    "Pace (faster games magnify the rating gap)": ["tempo_x_margin"],
    "Shooting matchup (eFG%)": ["efg_diff"],
    "Turnover matchup": ["tov_diff"],
    "Offensive rebounding matchup": ["orb_diff"],
    "Free throw rate matchup": ["ftr_diff"],
    "3-point attempt rate": ["tpar_diff"],
    "Last season's rating (fades after ~10 games)": ["prior_diff_early"],
    "This season's players: last season's teams (incl. transfers) and production": ROSTER_FEATURES,
    "Recent absences (regular players missing the last 3 games, or back)": ["abs_diff"],
    "Early conference play (closer games, smaller home edge)": CONF_FEATURES,
}


def explain(model, cols, x, hca: float = 3.5) -> tuple:
    """Split one prediction into per-group contributions (home-margin points, measured from all
    features = 0, i.e. two even teams on a neutral court with equal rest). Returns (dict, constant)."""
    scaler, ridge = model[0], model[-1]
    w = ridge.coef_ / scaler.scale_
    contrib = dict(zip(cols, w * np.asarray([x[c] for c in cols], dtype=float)))
    const = float(ridge.intercept_ - np.sum(w * scaler.mean_))
    # raw_margin already contains the home-court points (hca when not neutral): move them to "Home court"
    # (raw_margin uses the fitted home court hca_used; elo_margin uses the fixed hca)
    hf = float(x["home_flag"])
    h_fit = float(x["hca_used"]) if "hca_used" in x and pd.notna(x["hca_used"]) else hca
    i_raw, i_conf = cols.index("raw_margin"), cols.index("raw_margin_conf")
    home_part = w[i_raw] * hf * h_fit + w[i_conf] * hf * h_fit * float(x["conf"])
    contrib["raw_margin"] -= home_part
    if "elo_margin" in cols:
        elo_home = w[cols.index("elo_margin")] * hf * hca
        contrib["elo_margin"] -= elo_home
        home_part += elo_home
    contrib["home_flag"] = contrib.get("home_flag", 0.0) + home_part
    out = {g: sum(contrib.get(c, 0.0) for c in cs) for g, cs in FEATURE_GROUPS.items() if any(c in cols for c in cs)}
    return out, const


# "Shooting fade" spot (found 2026-12-21 on the 350 logged games since 2026-12-11). Holding the ratings fixed, the
# model marks down a team whose edge comes from expected shooting (efg_diff, about -20 pts per 1.0 of eFG%
# difference; learned on 2022-26). Early lines do not include this piece and the market moves toward it by
# tip-off: 0.52 pts of line move per pt of piece (t=6.1), vs 0.20 for the rest of the model. With piece >= 1.5
# and the model's edge >= 1 on the same side, the line moved our way 33-9 (+1.0 pt). ATS at the first line was
# only 26-23 (CI includes 50%), and by close the edge is priced in: bet early or not at all.
FADE_MIN_PIECE, FADE_MIN_EDGE, FADE_MAX_LINE = 1.5, 1.0, 25.0


def shooting_piece(model, cols, X: pd.DataFrame) -> np.ndarray:
    """Points of home margin the model adds or removes for expected shooting, relative to an average game
    (positive = favors home, i.e. the AWAY team is the better shooting team being marked down)."""
    if "efg_diff" not in cols:
        return np.zeros(len(X))
    scaler, ridge = model[0], model[-1]
    i = cols.index("efg_diff")
    w = ridge.coef_[i] / scaler.scale_[i]
    return w * (X["efg_diff"].to_numpy(dtype=float) - scaler.mean_[i])


def shooting_fade(piece, home_edge, home_line) -> np.ndarray:
    """+1: back home, -1: back away, 0: no spot. home_edge = model home margin minus the line's home margin
    (use the FIRST line of the day); home_line = home spread (-5.5 = home favored). Skips huge mismatches,
    whose lines barely moved in the sample."""
    piece, edge, line = (np.asarray(v, dtype=float) for v in (piece, home_edge, home_line))
    side = np.sign(piece)
    ok = ((np.abs(piece) >= FADE_MIN_PIECE) & (side * edge >= FADE_MIN_EDGE) & (np.abs(line) < FADE_MAX_LINE))
    return np.where(ok, side, 0).astype(int)
