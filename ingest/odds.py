"""The Odds API loader: historical pull, closing-line selection, join to games.

Needs a paid plan for history. Set the key in the environment (never in code):
    export ODDS_API_KEY=...

Workflow
    python -m ingest.odds estimate --start 2024-11-04 --end 2025-04-08
    python -m ingest.odds pull --db data/warehouse.duckdb --start 2024-11-04 --end 2025-04-08 \
                               --markets spreads --max-credits 20000
    python -m ingest.odds attach --db data/warehouse.duckdb     # builds closing_lines + games_lines
    python -m ingest.odds live --db data/warehouse.duckdb        # free-tier daily line logging

How a "closing line" is obtained: for each game day we fetch one discovery snapshot
(09:00 ET) to learn the day's tip-off times, then fetch a few snapshots timed just
before clusters of tip-offs. A game's closing line is the median home spread across
books in the LAST snapshot before its tip. We store how many minutes before tip that
snapshot was, so the backtest can drop stale lines.

Credit safety: every request is logged; re-running never re-pays; --max-credits is a
hard stop; empty responses are free per the API docs.

Verified against the API docs: endpoint path, parameters, response shape, 10 credits
per region per market, x-requests-* headers, sport key basketball_ncaab. NOT verified
against a live call (no key/network in the build sandbox): do one small pull first.
"""
import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from ingest import warehouse
from ingest.names import build_mapping

SPORT = "basketball_ncaab"
BASE = "https://api.the-odds-api.com/v4"
ET = ZoneInfo("America/New_York")
UTC = timezone.utc
COST = 10  # credits per region per market, historical endpoint
COLS = ["snapshot_ts", "event_id", "commence_time", "home_team", "away_team",
        "book", "market", "outcome", "price", "point"]


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t if t.tzinfo is None else t.tz_convert("UTC").tz_localize(None)


# ----------------------------------------------------------------- API client
class OddsClient:
    def __init__(self, api_key=None, regions="us", bookmakers=None):
        """bookmakers: comma-separated book keys sent INSTEAD of regions (the API bills every group of
        up to 10 books like one region, so 'us books + pinnacle' should cost the same as regions=us)."""
        self.api_key = api_key or os.environ.get("ODDS_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set the ODDS_API_KEY environment variable.")
        self.regions = regions
        self.bookmakers = bookmakers
        self.remaining = None

    def _get(self, path, params):
        where = dict(bookmakers=self.bookmakers) if self.bookmakers else dict(regions=self.regions)
        q = dict(params, apiKey=self.api_key, oddsFormat="american", dateFormat="iso", **where)
        url = f"{BASE}{path}?{urllib.parse.urlencode(q)}"
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                headers = {k.lower(): v for k, v in r.headers.items()}
                payload = json.loads(r.read())
        except urllib.error.HTTPError as e:  # never echo the URL: it contains the key
            raise RuntimeError(f"Odds API returned HTTP {e.code}: {e.read()[:200]!r}") from None
        if "x-requests-remaining" in headers:
            self.remaining = float(headers["x-requests-remaining"])
        return payload, headers

    def historical(self, ts, markets):
        return self._get(f"/historical/sports/{SPORT}/odds",
                         {"markets": markets, "date": pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")})

    def current(self, markets):
        return self._get(f"/sports/{SPORT}/odds/", {"markets": markets})


# ------------------------------------------------------------------- parsing
def flatten(events, snapshot_ts) -> pd.DataFrame:
    ts = _utc(snapshot_ts)
    rows = []
    for ev in events or []:
        ct = _utc(ev["commence_time"])
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                for oc in mk.get("outcomes", []):
                    rows.append((ts, ev["id"], ct, ev["home_team"], ev["away_team"],
                                 bk["key"], mk["key"], oc["name"], oc.get("price"), oc.get("point")))
    df = pd.DataFrame(rows, columns=COLS)
    df["price"] = pd.to_numeric(df["price"])
    df["point"] = pd.to_numeric(df["point"])
    return df


# ------------------------------------------------------------------- planning
def plan_snapshot_times(commences, lead_min=5, window_min=60, max_snaps=8):
    """Snapshot times that put a fresh line within (lead+window) minutes before every tip.

    Greedy: snapshot `lead_min` before the earliest uncovered tip; that snapshot
    covers every tip within the next `window_min`. If that needs more than
    `max_snaps`, the window widens in 15-minute steps (cheaper, staler lines)."""
    ts = sorted(pd.Timestamp(t) for t in commences)
    if not ts:
        return [], window_min
    w = window_min
    while True:
        snaps, i = [], 0
        while i < len(ts):
            snap = ts[i] - pd.Timedelta(minutes=lead_min)
            snaps.append(snap)
            limit = snap + pd.Timedelta(minutes=lead_min + w)
            while i < len(ts) and ts[i] <= limit:
                i += 1
        if len(snaps) <= max_snaps:
            return snaps, w
        w += 15


def estimate_credits(n_days, snaps_per_day=6, n_markets=1, n_regions=1):
    """Rough cost: 1 discovery snapshot + planned snapshots per game day."""
    return n_days * (1 + snaps_per_day) * COST * n_markets * n_regions


def day_window_utc(d: date):
    """Games that tip between 09:00 ET on d and 06:00 ET the next day."""
    start = datetime(d.year, d.month, d.day, 9, 0, tzinfo=ET).astimezone(UTC)
    n = d + timedelta(days=1)
    end = datetime(n.year, n.month, n.day, 6, 0, tzinfo=ET).astimezone(UTC)
    return _utc(start), _utc(end)


# -------------------------------------------------------------------- pulling
def _key(ts, markets, regions):
    return f"{_utc(ts).isoformat()}|{markets}|{regions}"


def _logged(con, key) -> bool:
    return con.execute("SELECT 1 FROM fetch_log WHERE request_key = ?", [key]).fetchone() is not None


def _fetch_and_store(con, client, ts, markets, regions) -> float:
    payload, headers = client.historical(ts, markets)
    events = payload.get("data") or []
    snap_ts = _utc(payload.get("timestamp", ts))
    n_units = len(markets.split(",")) * len(regions.split(","))
    cost = float(headers.get("x-requests-last", COST * n_units if events else 0))
    exists = con.execute("SELECT 1 FROM odds_snapshots WHERE snapshot_ts = ? LIMIT 1",
                         [snap_ts.to_pydatetime()]).fetchone()
    if not exists:  # two requested times can resolve to the same stored snapshot
        warehouse.append_snapshots(con, flatten(events, snap_ts))
    con.execute("INSERT INTO fetch_log VALUES (?,?,?,?,?,?,?)",
                [_key(ts, markets, regions), _utc(ts).to_pydatetime(), markets, regions, cost,
                 len(events), datetime.now(UTC).replace(tzinfo=None)])
    return cost


def pull_range(con, client, start: date, end: date, markets="spreads", regions="us",
               max_credits=20000, window_min=60, max_snaps=8, lead_min=5) -> dict:
    n_units = len(markets.split(",")) * len(regions.split(","))
    need = COST * n_units
    spent, requests, d = 0.0, 0, start

    def can_afford():
        if spent + need > max_credits:
            return False
        return client.remaining is None or client.remaining >= need

    while d <= end:
        w0, w1 = day_window_utc(d)
        todo = []
        if not _logged(con, _key(w0, markets, regions)):
            todo.append(w0)  # discovery snapshot
        for ts in todo:
            if not can_afford():
                return dict(requests=requests, credits=spent, stopped_before=str(d), reason="credit limit")
            spent += _fetch_and_store(con, client, ts, markets, regions)
            requests += 1
        commences = con.execute(
            "SELECT DISTINCT commence_time FROM odds_snapshots WHERE commence_time >= ? AND commence_time < ?",
            [w0.to_pydatetime(), w1.to_pydatetime()]).df()["commence_time"]
        snaps, _ = plan_snapshot_times(commences, lead_min, window_min, max_snaps)
        for s in snaps:
            if _logged(con, _key(s, markets, regions)):
                continue
            if not can_afford():
                return dict(requests=requests, credits=spent, stopped_before=str(d), reason="credit limit")
            spent += _fetch_and_store(con, client, s, markets, regions)
            requests += 1
        d += timedelta(days=1)
    return dict(requests=requests, credits=spent, stopped_before=None, reason="complete")


def log_current(con, client, markets="spreads,totals", regions="us") -> int:
    """Free-tier friendly: log today's live lines (1 credit per market per region)."""
    payload, _ = client.current(markets)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("min")
    df = flatten(payload, now)
    warehouse.append_snapshots(con, df)
    con.execute("INSERT OR REPLACE INTO fetch_log VALUES (?,?,?,?,?,?,?)",
                [f"live|{now.isoformat()}|{markets}|{regions}", now.to_pydatetime(), markets, regions,
                 float(len(markets.split(",")) * len(regions.split(","))), len(payload),
                 now.to_pydatetime()])
    return len(payload)


def log_current_csv(client, csv_dir, markets="spreads") -> int:
    """Append today's live lines to csv_dir/YYYY-MM-DD.csv (UTC date). Plain CSV so a free
    scheduler (GitHub Actions, cron) can commit it; `attach` reads these files automatically."""
    payload, headers = client.current(markets)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("min")
    df = flatten(payload, now)
    os.makedirs(csv_dir, exist_ok=True)
    path = os.path.join(csv_dir, f"{now.date()}.csv")
    # explicit format: pandas drops the time when every value is midnight (a 00:00 UTC run),
    # which mixes "2026-12-20" with "2026-12-20 04:16:00" in one file
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False,
              date_format="%Y-%m-%d %H:%M:%S")
    left, last = headers.get("x-requests-remaining", "?"), headers.get("x-requests-last", "?")
    books = ",".join(sorted(df["book"].unique())) if len(df) else "-"
    print(f"{now} logged {len(payload)} events, {len(df)} rows -> {path}; this call cost {last} credit(s); "
          f"credits remaining: {left}; books: {books}")
    return len(payload)


def read_live_csvs(csv_dir) -> pd.DataFrame:
    files = sorted(Path(csv_dir).glob("*.csv")) if os.path.isdir(csv_dir) else []
    if not files:
        return pd.DataFrame(columns=COLS)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in ("snapshot_ts", "commence_time"):
        df[c] = pd.to_datetime(df[c], format="ISO8601")  # tolerates date-only rows from old midnight runs
    return df[COLS]


# ------------------------------------------------------------- closing lines
def compute_closing(snaps: pd.DataFrame) -> pd.DataFrame:
    """Last pre-tip snapshot per event; consensus (median across books) home spread and total."""
    s = snaps.drop_duplicates(subset=["snapshot_ts", "event_id", "book", "market", "outcome"])
    s = s[(s["snapshot_ts"] < s["commence_time"]) & s["point"].notna()]
    parts = []
    for market, pick, col, pcol in (("spreads", "home", "closing_spread", "spread_price_home"),
                                    ("totals", "over", "closing_total", "total_price_over")):
        m = s[s["market"] == market]
        if m.empty:
            continue
        m = m[m["snapshot_ts"] == m.groupby("event_id")["snapshot_ts"].transform("max")]
        m = m[m["outcome"] == m["home_team"]] if pick == "home" else m[m["outcome"].str.lower() == "over"]
        g = m.groupby("event_id").agg(
            **{col: ("point", "median"), pcol: ("price", "median"),
               f"n_books_{market}": ("book", "nunique"), f"ts_{market}": ("snapshot_ts", "max"),
               "commence_time": ("commence_time", "first"), "home_team": ("home_team", "first"),
               "away_team": ("away_team", "first")})
        parts.append(g)
    if not parts:
        return pd.DataFrame()
    out = parts[0] if len(parts) == 1 else parts[0].join(
        parts[1].drop(columns=["commence_time", "home_team", "away_team"]), how="outer")
    ts_cols = [c for c in ("ts_spreads", "ts_totals") if c in out]
    out["snapshot_ts"] = out[ts_cols].max(axis=1)
    out["minutes_before_tip"] = (out["commence_time"] - out["snapshot_ts"]).dt.total_seconds() / 60
    n_cols = [c for c in ("n_books_spreads", "n_books_totals") if c in out]
    out["n_books"] = out[n_cols].max(axis=1)
    return out.reset_index()


# --------------------------------------------------------- join to the games
def attach_closing(games: pd.DataFrame, closing: pd.DataFrame, mapping: pd.DataFrame, date_tol=1):
    """Add closing_spread / closing_total to games. Matches on ET date (+/- date_tol days)
    and BOTH teams. If the sources disagree on who is home (neutral sites), the spread
    sign is flipped. Returns (games_with_lines, report)."""
    mp = dict(zip(mapping["odds_name"], mapping["canonical"]))
    cl = closing.copy()
    cl["h"] = cl["home_team"].map(mp)
    cl["a"] = cl["away_team"].map(mp)
    unmapped = sorted(set(cl.loc[cl["h"].isna(), "home_team"]) | set(cl.loc[cl["a"].isna(), "away_team"]))
    cl = cl.dropna(subset=["h", "a"]).copy()
    cl["d"] = pd.to_datetime(cl["commence_time"]).dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.date
    cl = cl.sort_values("minutes_before_tip")
    lookup = {}
    for r in cl.itertuples(index=False):
        lookup.setdefault((r.d, r.h, r.a), r)  # freshest line wins

    g = games.copy()
    n = len(g)
    spread, total, age, books, flipped = ([None] * n for _ in range(5))
    dates = pd.to_datetime(g["date"]).dt.date.tolist()
    for i, (gd, h, a) in enumerate(zip(dates, g["home"], g["away"])):
        hit = None
        for off in [0] + [x for k in range(1, date_tol + 1) for x in (-k, k)]:
            dd = gd + timedelta(days=off)
            if (dd, h, a) in lookup:
                hit, fl = lookup[(dd, h, a)], False
                break
            if (dd, a, h) in lookup:
                hit, fl = lookup[(dd, a, h)], True
                break
        if hit is None:
            continue
        sp = getattr(hit, "closing_spread", None)
        spread[i] = (-sp if fl else sp) if sp is not None and pd.notna(sp) else None
        total[i] = getattr(hit, "closing_total", None)
        age[i], books[i], flipped[i] = hit.minutes_before_tip, hit.n_books, fl
    g["closing_spread"] = pd.to_numeric(pd.Series(spread, index=g.index))
    g["closing_total"] = pd.to_numeric(pd.Series(total, index=g.index))
    g["line_minutes_before_tip"] = pd.to_numeric(pd.Series(age, index=g.index))
    g["line_n_books"] = pd.to_numeric(pd.Series(books, index=g.index))
    g["line_flipped"] = pd.Series(flipped, index=g.index)
    report = dict(games=n, with_spread=int(g["closing_spread"].notna().sum()),
                  events=len(closing), unmapped_odds_names=unmapped)
    return g, report


# ------------------------------------------------------------------------ CLI
def _date(s):
    return date.fromisoformat(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate")
    e.add_argument("--start", type=_date, required=True)
    e.add_argument("--end", type=_date, required=True)
    e.add_argument("--markets", default="spreads")
    e.add_argument("--snaps-per-day", type=int, default=6)
    for name in ("pull", "attach", "live"):
        p = sub.add_parser(name)
        p.add_argument("--db", default="data/warehouse.duckdb")
        if name == "pull":
            p.add_argument("--start", type=_date, required=True)
            p.add_argument("--end", type=_date, required=True)
            p.add_argument("--markets", default="spreads")
            p.add_argument("--regions", default="us")
            p.add_argument("--max-credits", type=float, required=True)
            p.add_argument("--window-min", type=int, default=60)
            p.add_argument("--max-snaps", type=int, default=8)
        if name == "live":
            p.add_argument("--markets", default="spreads")  # 1 credit per call on the free tier
            p.add_argument("--bookmakers", default=None,
                           help="book keys instead of --regions us (<= 10 books bill like one region)")
        if name in ("live", "attach"):
            p.add_argument("--csv-dir", default="data/live",
                           help="live: write CSVs here instead of the DB; attach: also read them")
            if name == "live":
                p.add_argument("--to-db", action="store_true", help="log into the DuckDB file instead")
    a = ap.parse_args()

    if a.cmd == "estimate":
        days = (a.end - a.start).days + 1
        nm = len(a.markets.split(","))
        print(f"{days} calendar days, ~{a.snaps_per_day} snapshots/day, {nm} market(s): "
              f"~{estimate_credits(days, a.snaps_per_day, nm):,.0f} credits (upper bound; offseason days are free).")
    elif a.cmd == "pull":
        con = warehouse.connect(a.db)
        res = pull_range(con, OddsClient(regions=a.regions), a.start, a.end, a.markets, a.regions,
                         a.max_credits, a.window_min, a.max_snaps)
        print(res)
        if res["stopped_before"]:
            print("Stopped at the credit limit. Re-run the same command later; fetched snapshots are skipped.")
    elif a.cmd == "live":
        if a.to_db:
            con = warehouse.connect(a.db)
            print(f"logged {log_current(con, OddsClient(bookmakers=a.bookmakers), a.markets)} events")
        else:
            log_current_csv(OddsClient(bookmakers=a.bookmakers), a.csv_dir, a.markets)
    elif a.cmd == "attach":
        con = warehouse.connect(a.db)
        snaps = con.execute("SELECT * FROM odds_snapshots").df()
        con.close()
        live = read_live_csvs(a.csv_dir)
        if not live.empty:
            print(f"adding {len(live):,} logged rows from {a.csv_dir}")
            snaps = pd.concat([snaps, live], ignore_index=True)  # release the write connection before the read-only reads below
        closing = compute_closing(snaps)
        if closing.empty:
            raise SystemExit("No usable pre-tip snapshots yet. Run `pull` or `live` first.")
        games = warehouse.read_games(a.db)
        overrides = {}
        ov_path = os.path.join(os.path.dirname(a.db) or ".", "team_overrides.csv")
        if os.path.exists(ov_path):
            ov = pd.read_csv(ov_path)
            overrides = dict(zip(ov["odds_name"], ov["canonical"]))
        odds_names = set(closing["home_team"]) | set(closing["away_team"])
        canon = set(games["home"]) | set(games["away"])
        mapping = build_mapping(odds_names, canon, overrides)
        review = os.path.join(os.path.dirname(a.db) or ".", "team_review.csv")
        mapping[mapping["match_type"] != "exact"].to_csv(review, index=False)
        warehouse.write_table(a.db, "closing_lines", closing)
        warehouse.write_table(a.db, "team_names", mapping[["odds_name", "canonical", "match_type"]])
        gl, rep = attach_closing(games, closing, mapping)
        warehouse.write_table(a.db, "games_lines", gl)
        print(f"games with a closing spread: {rep['with_spread']:,} of {rep['games']:,}")
        print(f"odds events seen: {rep['events']:,}; unmapped odds team names: {len(rep['unmapped_odds_names'])}")
        print(f"Review non-exact name matches in {review}; add fixes to team_overrides.csv "
              f"(columns: odds_name,canonical) and re-run attach.")


if __name__ == "__main__":
    main()
