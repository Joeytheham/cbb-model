"""Full-game totals model (home + away points): ridge regression on leakage-safe features.

Same ratings as the margin model (features/ratings.py): raw_total = predicted home points +
predicted away points from the opponent-adjusted offense/defense ratings. Box-score groups in
features/boxscore.py TOTAL_GROUPS are kept only if `python run_totals.py --ablate` says they help
out of sample.
"""
from models.baseline import make_model

TOTAL_BASE = ["raw_total", "raw_total_conf"]
# set from the `run_totals.py --ablate` run (see CLAUDE.md, step 6)
TOTAL_BOX = ["box_total", "tempo_dev", "efg_sum", "tov_sum", "orb_sum", "ftr_sum", "tpar_sum"]
TOTAL_FEATURES = TOTAL_BASE + TOTAL_BOX


def make_totals_model(alpha: float = 10.0):
    return make_model(alpha)
