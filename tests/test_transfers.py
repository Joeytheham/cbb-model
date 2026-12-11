"""Roster prior (features/transfers.py): transfers carry their old team's rating; only earlier dates count."""
import pandas as pd
import pytest

from features.transfers import add_roster, player_seasons, roster_table

D = pd.to_datetime(["2026-11-01", "2026-11-03", "2026-11-05"])


def row(d, season, team, pid, mins, pts=10):
    return dict(date=d, season=season, team=team, player_id=pid, minutes=mins, gs=pts)


def setup(late_player=False):
    last = [row(pd.Timestamp("2026-03-01"), 2026, "Old", "tr", 30), row(pd.Timestamp("2026-03-01"), 2026, "A", "ret", 30)]
    cur = [row(d, 2027, "A", "ret", 20) for d in D] + [row(d, 2027, "A", "tr", 20) for d in D]
    cur += [row(D[0], 2027, "A", "fr", 20)]
    if late_player:  # a newcomer who only plays ON the last date must not change that game's feature
        cur += [row(D[2], 2027, "A", "late", 40)]
    logs = pd.DataFrame(last + cur)
    prior = pd.DataFrame({"season": [2027, 2027], "team": ["Old", "A"], "prior": [10.0, -2.0]})
    ps = player_seasons(logs, prior)
    games = pd.DataFrame({"season": 2027, "date": D, "home": "A", "away": "B"})
    return add_roster(games, roster_table(logs[logs.season == 2027], ps))


def test_transfer_brings_old_team_rating():
    f = setup()
    # after game 1: ret 20 min (old -2), tr 20 min (old +10), fr 20 min (new) -> old (-40+200)/60, new 1/3
    assert f["rost_old_h"].iloc[1] == pytest.approx((20 * -2 + 20 * 10) / 60)
    assert f["rost_new_h"].iloc[1] == pytest.approx(1 / 3)
    assert f["rost_new_h"].iloc[0] == pytest.approx(0.24)  # first game: nothing earlier -> league fill


def test_no_same_day_leakage():
    a, b = setup(), setup(late_player=True)
    assert (a[["rost_old_h", "rost_new_h", "rost_indiv_h"]].values == b[["rost_old_h", "rost_new_h", "rost_indiv_h"]].values).all()
