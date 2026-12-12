from datetime import date

import pandas as pd

from ingest.live_lines import consensus, todays_games


def _snaps():
    rows = []
    for book, pt in (("a", -3.5), ("b", -4.5), ("c", -4.0)):
        rows.append(("2026-12-11 14:00", "e1", "2026-12-12 00:00", "Duke Blue Devils", "UNC Tar Heels", book,
                     "spreads", "Duke Blue Devils", -110, pt))
        rows.append(("2026-12-11 14:00", "e1", "2026-12-12 00:00", "Duke Blue Devils", "UNC Tar Heels", book,
                     "spreads", "UNC Tar Heels", -110, -pt))
    rows.append(("2026-12-11 10:00", "e1", "2026-12-12 00:00", "Duke Blue Devils", "UNC Tar Heels", "a",
                 "spreads", "Duke Blue Devils", -110, -9.0))  # older snapshot: ignored
    df = pd.DataFrame(rows, columns=["snapshot_ts", "event_id", "commence_time", "home_team", "away_team", "book",
                                     "market", "outcome", "price", "point"])
    for c in ("snapshot_ts", "commence_time"):
        df[c] = pd.to_datetime(df[c])
    return df


def test_consensus_uses_latest_snapshot_median():
    c = consensus(_snaps())
    assert len(c) == 1 and c.loc[0, "home_spread"] == -4.0 and c.loc[0, "n_books"] == 3
    assert c.loc[0, "tip_et"].date() == date(2026, 12, 11)  # 00:00 UTC = 19:00 ET the day before


def test_schedule_orientation_flips_spread_and_sets_neutral():
    c = consensus(_snaps())
    sched = pd.DataFrame({"date": [date(2026, 12, 11)], "home": ["North Carolina"], "away": ["Duke"],
                          "neutral": [True]})
    g = todays_games(c, date(2026, 12, 11), ["Duke", "North Carolina"], {"UNC Tar Heels": "North Carolina"}, sched)
    r = g.iloc[0]
    assert (r.home, r.away, r.neutral, r.sched_found) == ("North Carolina", "Duke", True, True)
    assert r.mkt_home_spread == 4.0  # Duke -4 becomes North Carolina +4


def test_in_game_snapshots_are_ignored():
    s = _snaps()
    live = s[s["snapshot_ts"] == s["snapshot_ts"].max()].copy()
    live["snapshot_ts"] = pd.Timestamp("2026-12-12 01:00")  # after the 00:00 UTC tip
    live["point"] = live["point"] * 5
    c = consensus(pd.concat([s, live]))
    assert c.loc[0, "home_spread"] == -4.0


def test_prefix_guess_not_in_schedule_is_left_unmapped():
    # "Florida Int'l Golden Panthers" prefix-matches "Florida"; FIU vs Xavier is not Florida vs Xavier.
    rows = [("2026-12-11 14:00", "e2", "2026-12-12 00:00", "Xavier Musketeers", "Florida Int'l Golden Panthers",
             "a", "spreads", "Xavier Musketeers", -110, -23.5)]
    df = pd.DataFrame(rows, columns=["snapshot_ts", "event_id", "commence_time", "home_team", "away_team", "book",
                                     "market", "outcome", "price", "point"])
    for c in ("snapshot_ts", "commence_time"):
        df[c] = pd.to_datetime(df[c])
    sched = pd.DataFrame({"date": [date(2026, 12, 11)], "home": ["Xavier"], "away": ["FIU"], "neutral": [False]})
    g = todays_games(consensus(df), date(2026, 12, 11), ["Xavier", "Florida", "FIU"], {}, sched)
    assert pd.isna(g.iloc[0].away) and not g.iloc[0].sched_found  # never scored as Xavier vs Florida
    g = todays_games(consensus(df), date(2026, 12, 11), ["Xavier", "Florida", "FIU"],
                     {"Florida Int'l Golden Panthers": "FIU"}, sched)
    assert (g.iloc[0].away, g.iloc[0].sched_found) == ("FIU", True)
