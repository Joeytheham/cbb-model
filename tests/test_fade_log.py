import datetime as dt

import numpy as np
import pandas as pd

from backtest.fade_log import COLUMNS, append, grade


def _plays():
    return pd.DataFrame([dict(date=dt.date(2026, 12, 22), home="IU Indy", away="CSU", neutral=False, event_id="e1",
                              first_line=-3.0, line_at_flag=-4.0, model_spread=-4.1, piece=2.4, fade=1,
                              flagged_at="x", source="t"),
                         dict(date=dt.date(2026, 12, 22), home="USC", away="WMU", neutral=False, event_id="e2",
                              first_line=-22.0, line_at_flag=-22.0, model_spread=-19.8, piece=-1.9, fade=-1,
                              flagged_at="x", source="t")])[COLUMNS]


def test_append_never_changes_existing_rows():
    old = _plays()
    new = old.copy()
    new["first_line"] = 99.0  # same games flagged again with other numbers: ignored
    new.loc[2] = new.loc[0].copy()
    new.loc[2, ["home", "away", "first_line"]] = ["A", "B", -1.0]
    out = append(old, new)
    assert len(out) == 3 and out["first_line"].tolist() == [-3.0, -22.0, -1.0]


def test_grade_first_line_flag_line_and_pending():
    games = pd.DataFrame({"date": pd.to_datetime(["2026-12-22"]), "home": ["IU Indy"], "away": ["CSU"],
                          "home_score": [80], "away_score": [76]})
    lines = pd.DataFrame({"date": [dt.date(2026, 12, 22)], "home": ["IU Indy"], "away": ["CSU"], "close_spread": [-4.5]})
    q = grade(_plays(), games, lines).set_index("home")
    # won by 4: covers -3 (first line), pushes -4 (when flagged), loses -4.5 (close); line moved 1.5 our way
    assert q.loc["IU Indy", ["win_first", "win_flag", "win_close", "moved"]].tolist() == [1.0, 0.0, -1.0, 1.5]
    assert np.isnan(q.loc["USC", "win_first"])  # not finished yet
