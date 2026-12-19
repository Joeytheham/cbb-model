"""Today's lines for the app's "Analyze today's matchups" view.

Lines come from The Odds API (current odds, 1 credit per market per call) when ODDS_API_KEY
is set, otherwise from the newest CSV the free GitHub logger wrote to data/live/.
Home/away and neutral site come from Barttorvik's schedule (the unplayed rows of super_sked),
because the odds feed does not say whether a game is on a neutral court.
"""
from pathlib import Path

import pandas as pd

from ingest.barttorvik import COLMAP
from ingest.names import build_mapping
from ingest.odds import OddsClient, flatten, read_live_csvs

ET = "America/New_York"


def fetch_current(api_key: str, markets: str = "spreads"):
    """One live call (1 credit per market). Returns (snapshot rows, credits remaining or None)."""
    client = OddsClient(api_key=api_key)
    payload, _ = client.current(markets)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("min")
    return flatten(payload, now), client.remaining


def logged_snapshots(csv_dir="data/live") -> pd.DataFrame:
    return read_live_csvs(csv_dir)


def pregame(snaps: pd.DataFrame) -> pd.DataFrame:
    """Only snapshots taken before tip-off (the live feed also carries in-game lines)."""
    return snaps[pd.to_datetime(snaps["snapshot_ts"]) < pd.to_datetime(snaps["commence_time"])]


def consensus(snaps: pd.DataFrame) -> pd.DataFrame:
    """Latest PRE-GAME snapshot per event; median home spread across books."""
    snaps = pregame(snaps)
    s = snaps[(snaps["market"] == "spreads") & (snaps["outcome"] == snaps["home_team"])].dropna(subset=["point"])
    if s.empty:
        return pd.DataFrame(columns=["event_id", "commence_time", "home_team", "away_team", "home_spread",
                                     "n_books", "snapshot_ts"])
    s = s[s["snapshot_ts"] == s.groupby("event_id")["snapshot_ts"].transform("max")]
    out = (s.groupby(["event_id", "commence_time", "home_team", "away_team"], as_index=False)
           .agg(home_spread=("point", "median"), n_books=("book", "nunique"), snapshot_ts=("snapshot_ts", "max")))
    out["tip_et"] = pd.to_datetime(out["commence_time"]).dt.tz_localize("UTC").dt.tz_convert(ET)
    return out


def schedule(raw_dir="data/raw") -> pd.DataFrame:
    """Unplayed D1-vs-D1 games from the newest super_sked file: date, home, away, neutral."""
    files = sorted(Path(raw_dir).glob("super_sked_*.csv"))
    if not files:
        return pd.DataFrame(columns=["date", "home", "away", "neutral"])
    raw = pd.read_csv(files[-1], header=None)
    c = COLMAP
    df = pd.DataFrame({
        "date": pd.to_datetime(raw[c["date"]], format="%m/%d/%y").dt.date,
        "home": raw[c["home"]].astype(str), "away": raw[c["away"]].astype(str),
        "neutral": raw[c["neutral"]].astype(bool),
        "d1": (pd.to_numeric(raw[c["away_rank"]]) > 0) & (pd.to_numeric(raw[c["home_rank"]]) > 0),
    })
    return df[df["d1"]].drop(columns="d1")


def todays_games(lines: pd.DataFrame, day, canon_teams, overrides: dict, sched: pd.DataFrame) -> pd.DataFrame:
    """Map odds names to our names, keep games on `day` (ET), orient them like the schedule.

    Columns: tip_et, home, away, neutral, mkt_home_spread (in OUR home/away orientation), n_books,
    snapshot_ts, sched_found, odds_home, odds_away. Unmapped teams keep NaN home/away."""
    g = lines[lines["tip_et"].dt.date == day].copy()
    if g.empty:
        return g
    mp = build_mapping(pd.concat([g["home_team"], g["away_team"]]).unique(), canon_teams, overrides)
    m = dict(zip(mp["odds_name"], mp["canonical"]))
    guessed = set(mp.loc[mp["match_type"] == "prefix", "odds_name"])
    g["home"], g["away"] = g["home_team"].map(m), g["away_team"].map(m)
    g["mkt_home_spread"] = g["home_spread"]
    g["flipped"] = False
    sk = sched[sched["date"] == day]
    same = {(r.home, r.away): r.neutral for r in sk.itertuples()}
    neutral, found = [], []
    for i, r in g.iterrows():
        if (r.home, r.away) in same:
            neutral.append(same[(r.home, r.away)]), found.append(True)
        elif (r.away, r.home) in same:  # sources disagree on home side: use the schedule's, flip the spread
            g.at[i, "home"], g.at[i, "away"] = r.away, r.home
            g.at[i, "mkt_home_spread"] = -r.home_spread
            g.at[i, "flipped"] = True
            neutral.append(same[(r.away, r.home)]), found.append(True)
        else:
            # Both names mapped but no such scheduled game: a prefix guess is probably wrong ("Florida Int'l
            # Golden Panthers" -> "Florida"). Unmap the guessed names so the app warns instead of scoring
            # the wrong matchup; data/team_overrides.csv fixes it for good.
            if pd.notna(r.home) and pd.notna(r.away):
                if r.home_team in guessed:
                    g.at[i, "home"] = None
                if r.away_team in guessed:
                    g.at[i, "away"] = None
            neutral.append(False), found.append(False)
    g["neutral"], g["sched_found"] = neutral, found
    g = g.rename(columns={"home_team": "odds_home", "away_team": "odds_away"})
    return g.sort_values("tip_et").reset_index(drop=True)


def book_lines(snaps: pd.DataFrame, game) -> pd.DataFrame:
    """Every book's spread for one game (latest pre-game snapshot), in our home/away orientation."""
    snaps = pregame(snaps)
    s = snaps[(snaps["event_id"] == game["event_id"]) & (snaps["market"] == "spreads")]
    s = s[s["snapshot_ts"] == s["snapshot_ts"].max()]
    home_name = game["odds_away"] if game["flipped"] else game["odds_home"]
    h = s[s["outcome"] == home_name].set_index("book")
    a = s[s["outcome"] != home_name].set_index("book")
    out = pd.DataFrame({"home_line": h["point"], "home_price": h["price"],
                        "away_line": a["point"], "away_price": a["price"]}).dropna(subset=["home_line"])
    return out.reset_index().sort_values("home_line")


def line_history(snaps: pd.DataFrame, game, prefiltered: bool = False) -> pd.DataFrame:
    """Median home spread (our orientation) at every pre-game snapshot of one game, oldest first."""
    if not prefiltered:
        snaps = pregame(snaps)
    s = snaps[(snaps["event_id"] == game["event_id"]) & (snaps["market"] == "spreads")]
    home_name = game["odds_away"] if game["flipped"] else game["odds_home"]
    s = s[s["outcome"] == home_name].dropna(subset=["point"])
    h = (s.groupby("snapshot_ts").agg(home_line=("point", "median"), n_books=("book", "nunique"))
         .reset_index().sort_values("snapshot_ts"))
    h["time_et"] = pd.to_datetime(h["snapshot_ts"]).dt.tz_localize("UTC").dt.tz_convert(ET)
    return h


def open_lines(snaps: pd.DataFrame, games: pd.DataFrame) -> pd.Series:
    """First logged median home spread per game (our orientation), aligned to games' index."""
    snaps = pregame(snaps[snaps["event_id"].isin(games["event_id"])])  # once, not per game (was ~2.5 s/page)
    first = []
    for _, g in games.iterrows():
        h = line_history(snaps, g, prefiltered=True)
        first.append(h["home_line"].iloc[0] if len(h) else float("nan"))
    return pd.Series(first, index=games.index)


# ------------------------------------------------------------------ totals (over/under), same shapes
def totals_consensus(snaps: pd.DataFrame) -> pd.DataFrame:
    """Latest PRE-GAME snapshot per event; median total (the Over's point) across books.
    Same columns as consensus(), with home_spread = NaN and the line in `total`, so todays_games() works."""
    snaps = pregame(snaps)
    s = snaps[(snaps["market"] == "totals") & (snaps["outcome"].str.lower() == "over")].dropna(subset=["point"])
    if s.empty:
        return pd.DataFrame(columns=["event_id", "commence_time", "home_team", "away_team", "home_spread",
                                     "total", "n_books", "snapshot_ts"])
    s = s[s["snapshot_ts"] == s.groupby("event_id")["snapshot_ts"].transform("max")]
    out = (s.groupby(["event_id", "commence_time", "home_team", "away_team"], as_index=False)
           .agg(total=("point", "median"), n_books=("book", "nunique"), snapshot_ts=("snapshot_ts", "max")))
    out["home_spread"] = float("nan")
    out["tip_et"] = pd.to_datetime(out["commence_time"]).dt.tz_localize("UTC").dt.tz_convert(ET)
    return out


def book_totals(snaps: pd.DataFrame, game) -> pd.DataFrame:
    """Every book's total for one game (latest pre-game snapshot): line, over price, under price."""
    snaps = pregame(snaps)
    s = snaps[(snaps["event_id"] == game["event_id"]) & (snaps["market"] == "totals")]
    s = s[s["snapshot_ts"] == s["snapshot_ts"].max()]
    o = s[s["outcome"].str.lower() == "over"].set_index("book")
    u = s[s["outcome"].str.lower() == "under"].set_index("book")
    out = pd.DataFrame({"line": o["point"], "over_price": o["price"], "under_price": u["price"]}).dropna(subset=["line"])
    return out.reset_index().sort_values("line")


def total_history(snaps: pd.DataFrame, game, prefiltered: bool = False) -> pd.DataFrame:
    """Median total at every pre-game snapshot of one game, oldest first (column `line`)."""
    if not prefiltered:
        snaps = pregame(snaps)
    s = snaps[(snaps["event_id"] == game["event_id"]) & (snaps["market"] == "totals")
              & (snaps["outcome"].str.lower() == "over")].dropna(subset=["point"])
    h = (s.groupby("snapshot_ts").agg(line=("point", "median"), n_books=("book", "nunique"))
         .reset_index().sort_values("snapshot_ts"))
    h["time_et"] = pd.to_datetime(h["snapshot_ts"]).dt.tz_localize("UTC").dt.tz_convert(ET)
    return h


def open_totals(snaps: pd.DataFrame, games: pd.DataFrame) -> pd.Series:
    """First logged median total per game, aligned to games' index."""
    snaps = pregame(snaps[snaps["event_id"].isin(games["event_id"])])  # once, not per game
    first = []
    for _, g in games.iterrows():
        h = total_history(snaps, g, prefiltered=True)
        first.append(h["line"].iloc[0] if len(h) else float("nan"))
    return pd.Series(first, index=games.index)
