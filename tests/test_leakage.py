"""Leakage guards. If these fail, no backtest result from this project can be trusted."""
import numpy as np
import pandas as pd

from features.ratings import build_features
from ingest.synthetic import make_synthetic

COLS = ["off_h", "def_h", "off_a", "def_a", "n_h", "n_a", "rest_h", "rest_a", "raw_margin"]


def _games():
    return make_synthetic(n_teams=40, seasons=(2022, 2023, 2024), games_per_team=24, seed=3)


def test_future_results_do_not_change_past_features():
    g = _games()
    base = build_features(g).set_index("game_id")
    cutoff = pd.to_datetime(g["date"]).quantile(0.7)

    rng = np.random.default_rng(0)
    g2 = g.copy()
    late = pd.to_datetime(g2["date"]) >= cutoff
    g2.loc[late, "home_score"] = rng.integers(40, 100, late.sum())
    g2.loc[late, "away_score"] = rng.integers(40, 100, late.sum())
    changed = build_features(g2).set_index("game_id")

    early_ids = g.loc[pd.to_datetime(g["date"]) <= cutoff, "game_id"]
    # features on the cutoff day itself must also be untouched (same-day games don't see each other)
    np.testing.assert_allclose(base.loc[early_ids, COLS].values, changed.loc[early_ids, COLS].values)


def test_a_games_own_score_never_enters_its_features():
    g = _games()
    base = build_features(g).set_index("game_id")
    g2 = g.copy()
    g2.loc[500, ["home_score", "away_score"]] = [150, 10]
    changed = build_features(g2).set_index("game_id")
    gid = g.loc[500, "game_id"]
    np.testing.assert_allclose(base.loc[gid, COLS].values.astype(float), changed.loc[gid, COLS].values.astype(float))
