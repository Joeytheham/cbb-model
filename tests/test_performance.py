from datetime import date

import pandas as pd

from backtest.performance import ats, join_lines, line_moves_toward_model, straight_up


def _preds():
    return pd.DataFrame({
        "date": pd.to_datetime(["2026-12-11"] * 3), "home": ["A", "C", "E"], "away": ["B", "D", "F"],
        "pred_margin": [10.0, -3.0, 2.0], "margin": [6.0, 4.0, 3.0],
        "home_score": [76, 74, 73], "away_score": [70, 70, 70],
    })


def _lines():
    # game 2 logged with home/away swapped (D home) -> must flip sign when joined
    return pd.DataFrame({"date": [date(2026, 12, 11)] * 3, "home": ["A", "D", "E"], "away": ["B", "C", "F"],
                         "open_spread": [-6.0, 1.0, -3.0], "close_spread": [-7.5, 2.0, -3.0], "n_snaps": [2, 2, 2],
                         "close_min_before_tip": [10.0, 30.0, 45.0]})


def test_join_flips_swapped_games():
    j = join_lines(_preds(), _lines()).set_index("home")
    assert j.loc["C", "close_spread"] == -2.0 and j.loc["A", "close_spread"] == -7.5


def test_ats_record():
    j = join_lines(_preds(), _lines())
    r = ats(j)
    # A: model +10 vs line home by 7.5 -> bet A; won by 6 -> L.  C: model -3 vs C by 2 -> bet D; C won by 4 -> L.
    # E: model +2 vs line home by 3 -> bet F; E won by 3 -> push.
    assert (r["w"], r["l"], r["push"]) == (0, 2, 1)


def test_straight_up_and_line_moves():
    assert straight_up(_preds())["correct"] == 2
    m = line_moves_toward_model(join_lines(_preds(), _lines()))
    # A: model liked A vs open (10 > 6), line moved to A -7.5 -> toward. C: model liked D vs open C -1, moved to C -2 -> away.
    assert (m["toward"], m["games"]) == (1, 2)


def test_clv():
    from backtest.performance import clv
    r = clv(join_lines(_preds(), _lines()))
    # A: bet home at -6, closed -7.5 -> +1.5 (beat). C: bet D (away) at C -1, closed C -2 -> -1 (worse).
    # E: model +2 vs open home by 3 -> bet F at +3, closed +3 -> same.
    assert (r["beat"], r["worse"], r["same"]) == (1, 1, 1) and abs(r["avg_pts"] - (1.5 - 1.0) / 3) < 1e-9


def test_stale_close_is_not_counted():
    from backtest.performance import clv
    j = join_lines(_preds(), _lines())
    j.loc[j["home"] == "A", "close_min_before_tip"] = 150.0
    assert clv(j)["bets"] == 2


def test_fade_record_live_only():
    from backtest.performance import fade_record
    j = pd.DataFrame({"date": pd.to_datetime(["2026-12-19", "2026-12-21", "2026-12-21", "2026-12-22"]),
                      "home": ["A", "C", "E", "G"], "away": ["B", "D", "F", "H"],
                      "shoot_piece": [2.0, 2.0, -2.0, 0.5], "pred_margin": [8.0, 8.0, -5.0, 9.0],
                      "open_spread": [-6.0, -6.0, 3.0, -6.0], "close_spread": [-7.0, -7.0, 3.5, -6.0],
                      "margin": [10.0, 3.0, -10.0, 1.0]})
    r_open, r_close, k = fade_record(j)  # from 2026-12-21: C (back home -6, won by 3: L), E (back away +3... away by 10: W)
    assert (r_open["w"], r_open["l"]) == (1, 1) and len(k) == 2
    assert k["moved"].tolist() == [1.0, 0.5]
