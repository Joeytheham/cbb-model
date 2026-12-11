"""Odds loader tests against a FAKE API. They prove the logic, not the live API."""
from datetime import date

import pandas as pd

from ingest import odds, warehouse
from ingest.names import build_mapping

# (home, away, tip UTC, base home spread). Dec 2-3 2025 is EST (UTC-5).
EVENTS = [
    ("Duke Blue Devils", "Michigan Wolverines", "2025-12-02T19:00:00Z", -6.5),
    ("Texas Tech Red Raiders", "Penn State Nittany Lions", "2025-12-02T19:30:00Z", -3.5),
    ("St. John's Red Storm", "Miami (OH) RedHawks", "2025-12-02T21:00:00Z", -9.5),
    ("Michigan State Spartans", "Texas Longhorns", "2025-12-03T00:00:00Z", 2.5),
    ("NC State Wolfpack", "Texas A&M Aggies", "2025-12-03T00:30:00Z", -1.5),
    ("Duke Blue Devils", "Texas Tech Red Raiders", "2025-12-03T03:00:00Z", -4.5),
]
CANON = {"Duke Blue Devils": "Duke", "Michigan Wolverines": "Michigan", "Texas Tech Red Raiders": "Texas Tech",
         "Penn State Nittany Lions": "Penn St.", "St. John's Red Storm": "St. John's",
         "Miami (OH) RedHawks": "Miami OH", "Michigan State Spartans": "Michigan St.",
         "Texas Longhorns": "Texas", "NC State Wolfpack": "N.C. State", "Texas A&M Aggies": "Texas A&M"}


def home_point(base, tip, snap):
    hours = (tip - snap).total_seconds() / 3600
    return base + round(hours * 0.25 * 2) / 2  # line drifts toward base as tip nears


class FakeClient:
    """Mimics the historical endpoint: snapshots on a 5-minute grid, 10 credits per call."""
    def __init__(self, credits=10**9):
        self.remaining, self.calls = credits, 0

    def historical(self, ts, markets):
        self.calls += 1
        snap = pd.Timestamp(ts).floor("5min")
        snap = snap if snap.tzinfo else snap.tz_localize("UTC")
        data = []
        for i, (h, a, tip, base) in enumerate(EVENTS):
            t = pd.Timestamp(tip)
            if not (snap < t < snap + pd.Timedelta(hours=36)):
                continue
            p = home_point(base, t, snap)
            books = []
            for bk, bump in (("book_a", 0.0), ("book_b", 0.5)):
                books.append({"key": bk, "title": bk, "last_update": snap.isoformat(), "markets": [
                    {"key": "spreads", "outcomes": [
                        {"name": h, "price": -110, "point": p + bump},
                        {"name": a, "price": -110, "point": -(p + bump)}]}]})
            data.append({"id": f"ev{i}", "sport_key": "basketball_ncaab", "commence_time": tip,
                         "home_team": h, "away_team": a, "bookmakers": books})
        cost = 10 if data else 0
        self.remaining -= cost
        return ({"timestamp": snap.strftime("%Y-%m-%dT%H:%M:%SZ"), "data": data},
                {"x-requests-last": str(cost), "x-requests-remaining": str(self.remaining)})


def _pull(con, **kw):
    return odds.pull_range(con, FakeClient(), date(2025, 12, 2), date(2025, 12, 2), **kw)


def test_planner_covers_every_tip_with_a_recent_snapshot():
    tips = [pd.Timestamp(e[2]).tz_localize(None) for e in EVENTS]
    snaps, w = odds.plan_snapshot_times(tips, lead_min=5, window_min=60, max_snaps=8)
    for t in tips:
        prior = [s for s in snaps if s < t]
        assert prior and (t - max(prior)).total_seconds() / 60 <= 5 + w
    snaps2, w2 = odds.plan_snapshot_times(tips, max_snaps=2)
    assert len(snaps2) <= 2 and w2 > 60  # widens the window rather than exceeding the cap


def test_closing_line_is_the_last_pre_tip_snapshot_consensus():
    con = warehouse.connect(":memory:")
    res = _pull(con)
    assert res["reason"] == "complete"
    snaps = con.execute("SELECT * FROM odds_snapshots").df()
    closing = odds.compute_closing(snaps).set_index("event_id")
    assert len(closing) == 6
    for i, (h, a, tip, base) in enumerate(EVENTS):
        row = closing.loc[f"ev{i}"]
        t = pd.Timestamp(tip).tz_localize(None)
        assert row["snapshot_ts"] < t
        assert row["minutes_before_tip"] <= 65
        # median of book_a (p) and book_b (p+0.5) is p+0.25
        assert row["closing_spread"] == home_point(base, t, row["snapshot_ts"]) + 0.25
        assert row["n_books"] == 2


def test_rerun_costs_nothing_and_credit_cap_is_hard_with_clean_resume():
    con = warehouse.connect(":memory:")
    full = _pull(con)
    again = _pull(con)
    assert again["requests"] == 0 and again["credits"] == 0

    con2 = warehouse.connect(":memory:")
    part = _pull(con2, max_credits=25)
    assert part["reason"] == "credit limit" and part["credits"] <= 25 and part["requests"] == 2
    rest = _pull(con2)
    assert part["requests"] + rest["requests"] == full["requests"]
    n1 = con.execute("SELECT count(*) FROM odds_snapshots").fetchone()[0]
    n2 = con2.execute("SELECT count(*) FROM odds_snapshots").fetchone()[0]
    assert n1 == n2


def test_join_to_games_handles_names_dates_and_flipped_home_away():
    con = warehouse.connect(":memory:")
    _pull(con)
    closing = odds.compute_closing(con.execute("SELECT * FROM odds_snapshots").df())
    odds_names = set(closing["home_team"]) | set(closing["away_team"])
    mapping = build_mapping(odds_names, set(CANON.values()))
    assert mapping["canonical"].notna().all()

    rows = []
    for i, (h, a, tip, base) in enumerate(EVENTS):
        t_et = pd.Timestamp(tip).tz_convert("America/New_York")
        hh, aa = CANON[h], CANON[a]
        if i == 0:
            hh, aa = aa, hh  # sources disagree on who is "home"
        rows.append(dict(game_id=f"g{i}", season=2026, date=t_et.date(), home=hh, away=aa,
                         neutral=False, home_score=70, away_score=65))
    games = pd.DataFrame(rows)
    out, rep = odds.attach_closing(games, closing, mapping)
    assert rep["with_spread"] == 6 and not rep["unmapped_odds_names"]
    cl = closing.set_index("event_id")
    assert out.loc[0, "line_flipped"] and out.loc[0, "closing_spread"] == -cl.loc["ev0", "closing_spread"]
    assert out.loc[1, "closing_spread"] == cl.loc["ev1", "closing_spread"]
    # ev3/ev4/ev5 tip after midnight UTC but are Dec 2 evening in ET: date handling must cope
    assert out.loc[[3, 4, 5], "closing_spread"].notna().all()


def test_estimate_is_sane():
    assert odds.estimate_credits(150, snaps_per_day=6) == 150 * 7 * 10


def test_live_csv_round_trip(tmp_path):
    class LiveFake:
        def current(self, markets):
            ev = {"id": "e1", "commence_time": "2099-01-01T00:00:00Z", "home_team": "Duke Blue Devils",
                  "away_team": "UNC Tar Heels", "bookmakers": [{"key": "bk", "markets": [{"key": "spreads",
                  "outcomes": [{"name": "Duke Blue Devils", "price": -110, "point": -4.5},
                               {"name": "UNC Tar Heels", "price": -110, "point": 4.5}]}]}]}
            return [ev], {"x-requests-remaining": "499"}

    d = tmp_path / "live"
    odds.log_current_csv(LiveFake(), str(d))
    odds.log_current_csv(LiveFake(), str(d))  # same day appends, header written once
    snaps = odds.read_live_csvs(str(d))
    assert len(snaps) == 4 and list(snaps.columns) == odds.COLS
    closing = odds.compute_closing(snaps)
    assert closing["closing_spread"].iloc[0] == -4.5
