"""Leakage guards. If these fail, no backtest result from this project can be trusted."""
import numpy as np
import pandas as pd

from features.ratings import build_features
from ingest.synthetic import make_synthetic

COLS = ["off_h", "def_h", "off_a", "def_a", "n_h", "n_a", "rest_h", "rest_a", "raw_margin", "raw_total", "elo_margin", "hca_used"]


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


# ---- box-score features (features/boxscore.py) ----
from features.boxscore import GROUPS, TOTAL_GROUPS, build_box_features  # noqa: E402
from ingest.synthetic import add_synthetic_box  # noqa: E402

BOX_COLS = ["pred_tempo", "box_n_h", "box_n_a"] + [c for grp in list(GROUPS.values()) + list(TOTAL_GROUPS.values()) for c in grp]
STAT_COLS = [f"{s}_{k}" for s in ("a", "h") for k in ("fgm", "fga", "tpm", "tpa", "ftm", "fta", "oreb", "dreb",
                                                      "tov", "pts")] + ["poss"]


def _box_games():
    return add_synthetic_box(_games())


def test_future_box_scores_do_not_change_past_box_features():
    g = _box_games()
    base = build_box_features(g).set_index("game_id")
    cutoff = pd.to_datetime(g["date"]).quantile(0.7)
    late = pd.to_datetime(g["date"]) >= cutoff
    g2 = g.copy()
    rng = np.random.default_rng(1)
    for c in STAT_COLS:
        g2.loc[late, c] = g2.loc[late, c] * rng.uniform(0.5, 1.5, late.sum())
    changed = build_box_features(g2).set_index("game_id")
    early_ids = g.loc[pd.to_datetime(g["date"]) <= cutoff, "game_id"]
    np.testing.assert_allclose(base.loc[early_ids, BOX_COLS].values, changed.loc[early_ids, BOX_COLS].values)
    # sanity: the perturbation does reach games after the cutoff day
    later_ids = g.loc[pd.to_datetime(g["date"]) > cutoff, "game_id"]
    assert not np.allclose(base.loc[later_ids, BOX_COLS].values, changed.loc[later_ids, BOX_COLS].values)


def test_a_games_own_box_score_never_enters_its_box_features():
    g = _box_games()
    base = build_box_features(g).set_index("game_id")
    g2 = g.copy()
    g2.loc[500, STAT_COLS] = g2.loc[500, STAT_COLS] * 2
    changed = build_box_features(g2).set_index("game_id")
    gid = g.loc[500, "game_id"]
    np.testing.assert_allclose(base.loc[gid, BOX_COLS].values.astype(float),
                               changed.loc[gid, BOX_COLS].values.astype(float))


def test_missing_box_score_is_skipped_not_counted():
    g = _box_games()
    g.loc[g.index[:50], "poss"] = np.nan
    f = build_box_features(g)
    assert f[[c for grp in GROUPS.values() for c in grp]].notna().all().all()


# ---- saved end-of-history state must give the same features as a full replay ----
from features.boxscore import box_features_from_state  # noqa: E402
from features.ratings import features_from_state  # noqa: E402


def _check_state_matches_replay(g, day):
    before = g[pd.to_datetime(g["date"]) < day]
    on_day = g[pd.to_datetime(g["date"]) == day]
    full = build_features(g).set_index("game_id")
    _, st_r = build_features(before, return_state=True)
    fast = features_from_state(st_r, on_day[["game_id", "season", "date", "home", "away", "neutral"]]).set_index("game_id")
    np.testing.assert_allclose(full.loc[fast.index, COLS + ["raw_margin_conf"]].values.astype(float),
                               fast[COLS + ["raw_margin_conf"]].values.astype(float))
    full_b = build_box_features(g).set_index("game_id")
    _, st_b = build_box_features(before, return_state=True)
    fast_b = box_features_from_state(st_b, on_day).set_index("game_id")
    np.testing.assert_allclose(full_b.loc[fast_b.index, BOX_COLS].values.astype(float),
                               fast_b[BOX_COLS].values.astype(float))


def test_state_matches_replay_mid_season():
    g = _box_games()
    _check_state_matches_replay(g, pd.to_datetime(g["date"]).sort_values().iloc[len(g) // 2])


def test_state_matches_replay_on_new_season_opening_day():
    g = _box_games()
    first_2024 = pd.to_datetime(g.loc[g["season"] == 2024, "date"]).min()
    _check_state_matches_replay(g, first_2024)


def test_prior_feature_only_uses_previous_seasons():
    from features.prior import add_prior, prior_table
    g = _box_games()
    f = build_features(g)
    base = add_prior(f, prior_table(f)).set_index("game_id")
    g2 = g.copy()
    late = g2["season"] == 2024
    g2.loc[late, "home_score"] = g2.loc[late, "home_score"] + 30
    f2 = build_features(g2)
    changed = add_prior(f2, prior_table(f2)).set_index("game_id")
    ids = g.loc[late, "game_id"]
    # 2024's prior comes from 2023 only, so altering 2024 results must not change it
    np.testing.assert_allclose(base.loc[ids, ["prior_h", "prior_a"]].values, changed.loc[ids, ["prior_h", "prior_a"]].values)
