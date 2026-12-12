"""Full-game totals model (home + away points): ridge regression on leakage-safe features.

Same ratings as the margin model (features/ratings.py): raw_total = predicted home points +
predicted away points from the opponent-adjusted offense/defense ratings. Box-score groups in
features/boxscore.py TOTAL_GROUPS are kept only if `python run_totals.py --ablate` says they help
out of sample.
"""
import numpy as np

from models.baseline import make_model

TOTAL_BASE = ["raw_total", "raw_total_conf"]
# set from the `run_totals.py --ablate` run (see CLAUDE.md, step 6)
TOTAL_BOX = ["box_total", "tempo_dev", "efg_sum", "tov_sum", "orb_sum", "ftr_sum", "tpar_sum"]
TOTAL_FEATURES = TOTAL_BASE + TOTAL_BOX


def make_totals_model(alpha: float = 10.0):
    return make_model(alpha)


# plain-language names for the app's Totals "why" panel; contributions are points added to the total
TOTAL_GROUPS_PLAIN = {
    "Team scoring ratings (offense + defense, opponent-adjusted)": ["raw_total", "raw_total_conf"],
    "Box-score efficiency x pace": ["box_total"],
    "Pace (expected possessions)": ["tempo_dev"],
    "Shooting (eFG%, both teams)": ["efg_sum"],
    "Turnovers (both teams)": ["tov_sum"],
    "Offensive rebounding (both teams)": ["orb_sum"],
    "Free throw rate (both teams)": ["ftr_sum"],
    "3-point attempt rate (both teams)": ["tpar_sum"],
}


def explain_total(model, cols, x) -> tuple:
    """Split one total prediction into per-group points ABOVE/BELOW an average game in the training data
    (features at their training means). Returns (dict, baseline total); they add up to the prediction."""
    scaler, ridge = model[0], model[-1]
    w = ridge.coef_ / scaler.scale_
    v = np.asarray([x[c] for c in cols], dtype=float)
    contrib = dict(zip(cols, w * (v - scaler.mean_)))
    out = {g: sum(contrib.get(c, 0.0) for c in cs) for g, cs in TOTAL_GROUPS_PLAIN.items() if any(c in cols for c in cs)}
    return out, float(ridge.intercept_)


def total_notes(parts: dict, r, min_pts: float = 0.3) -> list:
    """One plain sentence per factor worth at least min_pts points, biggest first."""
    notes = []
    for g, v in sorted(parts.items(), key=lambda kv: -abs(kv[1])):
        if abs(v) < min_pts:
            continue
        way = "adds" if v > 0 else "takes off"
        name = g
        if g.startswith("Pace") and "pred_tempo" in r:
            name = f"Pace (about {r['pred_tempo']:.1f} possessions expected)"
        notes.append(f"{name} {way} {abs(v):.1f} points.")
    return notes
