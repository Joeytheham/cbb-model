"""Baseline margin model: ridge regression on leakage-safe rating features."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_FEATURES = ["raw_margin", "raw_margin_conf", "home_flag", "rest_diff"]
# box-score groups kept by `python run_baseline.py --ablate` (features/boxscore.py GROUPS)
# 2026-12-11 ablation (select 2024-25 / confirm 2026-27 MAE): base 9.069/9.240 -> 9.015/9.158.
# "eff" (box_margin) was dropped: no gain over raw_margin. tempo gain was tiny (0.003).
BOX_FEATURES = ["tempo_x_margin", "efg_diff", "tov_diff", "orb_diff", "ftr_diff", "tpar_diff"]
FEATURES = BASE_FEATURES + BOX_FEATURES


def make_model(alpha: float = 10.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
