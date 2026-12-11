"""Recent-absence feature (features/absences.py): hand-checked values and no same-day/future leakage."""
import pandas as pd
import pytest

from features.absences import add_absences, team_absences

D = pd.to_datetime(["2026-11-01", "2026-11-03", "2026-11-05", "2026-11-07", "2026-11-09"])


def logs(star_dates):
    # "bench" plays every game and fills the star's 30 minutes when he is out (full 200-minute games)
    rows = [(d, 2027, "A", "bench", 170.0 if d in set(star_dates) else 200.0) for d in D]
    rows += [(d, 2027, "A", "star", 30.0) for d in star_dates]
    return pd.DataFrame(rows, columns=["date", "season", "team", "player_id", "minutes"])


def games():
    return pd.DataFrame({"season": 2027, "date": D, "home": "A", "away": "B"})


def test_hand_values():
    # star plays games 1-3, misses game 4. After game 4: mpg 30, avail 3/4, present in 2 of last 3.
    t = team_absences(logs(D[:3]))
    assert t["abs"].iloc[3] == pytest.approx(30 * (3 / 4 - 2 / 3) / 40, abs=1e-4)
    f = add_absences(games(), t)
    assert f["abs_h"].iloc[0] == 0.0          # first game: nothing earlier
    assert f["abs_h"].iloc[4] == pytest.approx(t["abs"].iloc[3], abs=1e-6)  # game 5 sees through game 4
    assert (f["abs_a"] == 0).all() and (f["abs_diff"] == f["abs_h"]).all()


def test_no_same_day_or_future_leakage():
    full = add_absences(games(), team_absences(logs(D[:3])))
    # change what happens ON and AFTER game 4's date: game 4's own feature must not move
    alt = add_absences(games(), team_absences(logs(list(D[:3]) + [D[3], D[4]])))
    assert full["abs_h"].iloc[3] == alt["abs_h"].iloc[3]
    assert (full["abs_h"].iloc[:4].values == alt["abs_h"].iloc[:4].values).all()


def test_partial_log_skipped():
    # game 4's log is missing the bench player and the star: under 190 minutes, so it must be ignored
    lg = logs(D)
    lg = lg[~((lg["date"] == D[3]))]
    lg = pd.concat([lg, pd.DataFrame([(D[3], 2027, "A", "x", 5.0)], columns=lg.columns)])
    t = team_absences(lg)
    assert D[3] not in set(t["last_date"])
