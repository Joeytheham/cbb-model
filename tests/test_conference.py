import numpy as np
import pandas as pd

from features.conference import TAU, add_conference, parse_confs


def test_parse_confs():
    c = parse_confs(pd.Series(["ACC at ACC", "SWAC vs. Slnd", "D2 at CAA"]))
    assert c["away_conf"].tolist() == ["ACC", "SWAC", "D2"] and c["home_conf"].tolist() == ["ACC", "Slnd", "CAA"]


def test_conference_counts_use_earlier_dates_only():
    table = pd.DataFrame({"season": 2027, "team": ["A", "B", "C", "X"], "conf": ["Big", "Big", "Big", "D2"]})
    f = pd.DataFrame({"season": 2027, "date": pd.to_datetime(["2027-01-02", "2027-01-02", "2027-01-05", "2027-01-05"]),
                      "home": ["A", "C", "A", "B"], "away": ["B", "X", "C", "X"],
                      "home_flag": [1.0, 1.0, 1.0, 0.0], "raw_margin": [4.0, 20.0, 6.0, 10.0]})
    g = add_conference(f, table)
    assert g["conf_game"].tolist() == [1.0, 0.0, 1.0, 0.0]  # D2 opponents never count
    assert g["kc_h"].tolist() == [0.0, 0.0, 1.0, 1.0]       # A-B on Jan 2 is not seen on Jan 2
    assert g["kc_a"].tolist() == [0.0, 0.0, 0.0, 0.0]       # C's Jan 2 game was not a conference game
    e = np.exp(-0.5 / TAU)
    assert np.isclose(g.loc[2, "conf_early_m"], 6.0 * e) and g.loc[0, "conf_early_hf"] == 1.0
    assert g.loc[1, "conf_early_m"] == 0.0 and g.loc[3, "conf_early_m"] == 0.0
    # a later what-if game sees both earlier dates
    w = add_conference(f.iloc[[0]].assign(date=pd.Timestamp("2027-01-09")), table, played=f)
    assert w["kc_h"].iloc[0] == 2.0 and w["kc_a"].iloc[0] == 1.0
