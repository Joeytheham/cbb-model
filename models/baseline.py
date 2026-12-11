"""Baseline margin model: ridge regression on leakage-safe rating features."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["raw_margin", "raw_margin_conf", "home_flag", "rest_diff"]


def make_model(alpha: float = 10.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
