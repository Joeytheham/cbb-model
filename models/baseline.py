"""Baseline margin model: ridge regression on leakage-safe rating features."""
import numpy as np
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
FEATURES = BASE_FEATURES + BOX_FEATURES + PRIOR_FEATURES + ABSENCE_FEATURES + ROSTER_FEATURES


def make_model(alpha: float = 10.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


# plain-language names for the "why" panel in app.py; contributions are in HOME-margin points
FEATURE_GROUPS = {
    "Team strength ratings (points scored/allowed, opponent-adjusted)": ["raw_margin", "raw_margin_conf"],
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
}


def explain(model, cols, x, hca: float = 3.5) -> tuple:
    """Split one prediction into per-group contributions (home-margin points, measured from all
    features = 0, i.e. two even teams on a neutral court with equal rest). Returns (dict, constant)."""
    scaler, ridge = model[0], model[-1]
    w = ridge.coef_ / scaler.scale_
    contrib = dict(zip(cols, w * np.asarray([x[c] for c in cols], dtype=float)))
    const = float(ridge.intercept_ - np.sum(w * scaler.mean_))
    # raw_margin already contains the home-court points (hca when not neutral): move them to "Home court"
    hf = float(x["home_flag"])
    i_raw, i_conf = cols.index("raw_margin"), cols.index("raw_margin_conf")
    home_part = w[i_raw] * hf * hca + w[i_conf] * hf * hca * float(x["conf"])
    contrib["raw_margin"] -= home_part
    contrib["home_flag"] = contrib.get("home_flag", 0.0) + home_part
    out = {g: sum(contrib.get(c, 0.0) for c in cs) for g, cs in FEATURE_GROUPS.items() if any(c in cols for c in cs)}
    return out, const
