import numpy as np
import pandas as pd

from backtest.walkforward import walk_forward
from features.boxscore import build_box_features
from features.ratings import build_features
from ingest.live_lines import book_totals, open_totals, total_history, totals_consensus
from ingest.synthetic import add_synthetic_box, make_synthetic
from models.totals import TOTAL_FEATURES, explain_total, make_totals_model


def _feat():
    g = add_synthetic_box(make_synthetic())
    return build_features(g).merge(build_box_features(g), on="game_id", how="left")


def test_total_is_home_plus_away_and_walk_forward_predicts_it():
    f = _feat()
    assert np.allclose(f["total"], f["home_score"] + f["away_score"])
    p = walk_forward(f, features=TOTAL_FEATURES, target="total", make=make_totals_model)
    assert p["pred_total"].notna().all() and "pred_margin" not in p


def test_explain_total_adds_up_to_prediction():
    f = _feat()
    train = f[f[["n_h", "n_a"]].min(axis=1) >= 3]
    m = make_totals_model().fit(train[TOTAL_FEATURES], train["total"])
    r = f.iloc[-1]
    parts, const = explain_total(m, TOTAL_FEATURES, r)
    pred = m.predict(f.iloc[[-1]][TOTAL_FEATURES])[0]
    assert abs(const + sum(parts.values()) - pred) < 1e-6


def _snaps():
    rows = []
    for ts, pt in (("2026-12-12 14:00", 140.5), ("2026-12-12 18:00", 142.5), ("2026-12-12 23:30", 150.0)):
        for book, adj in (("a", 0.0), ("b", 1.0)):
            for oc, price in (("Over", -110), ("Under", -105)):
                rows.append((pd.Timestamp(ts), "e1", pd.Timestamp("2026-12-12 23:00"), "Home U", "Away U",
                             book, "totals", oc, price, pt + adj))
        rows.append((pd.Timestamp(ts), "e1", pd.Timestamp("2026-12-12 23:00"), "Home U", "Away U",
                     "a", "spreads", "Home U", -110, -3.5))
    return pd.DataFrame(rows, columns=["snapshot_ts", "event_id", "commence_time", "home_team", "away_team",
                                       "book", "market", "outcome", "price", "point"])


def test_totals_lines_use_pregame_over_median():
    s = _snaps()
    c = totals_consensus(s)
    assert len(c) == 1 and c["total"].iloc[0] == 143.0 and c["n_books"].iloc[0] == 2  # 23:30 is in-game
    g = pd.Series({"event_id": "e1"})
    b = book_totals(s, g)
    assert list(b["line"]) == [142.5, 143.5] and list(b["under_price"]) == [-105, -105]
    h = total_history(s, g)
    assert list(h["line"]) == [141.0, 143.0]
    assert open_totals(s, pd.DataFrame([g])).iloc[0] == 141.0
