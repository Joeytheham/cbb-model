"""Local Streamlit page for exploring the model.  Run:  streamlit run app.py

Everything runs on your computer from data/warehouse.duckdb (build it with
`python -m ingest.barttorvik load 2022 ... 2027`). No paid services are called.

Backtest tab: walk-forward predictions (trained only on earlier seasons).
Matchup tab: uses ratings as of today, i.e. after every game in the database. That is fine for
predicting future games but must never be used to judge past games (it contains their results).
"""
import hashlib
import math
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from urllib.parse import quote_plus

import sys

import numpy as np
import pandas as pd
import streamlit as st

# Streamlit Cloud re-runs this file after a git pull but keeps the project's other modules (models/, features/, ...)
# loaded from the app's start, so new code here could import names an old models/baseline.py lacks (ImportError,
# 2026-12-23). Forget every project module when any project file changed since the last run (or on the first run
# of this code in a process), so the imports below load the current files.
_ROOT = os.path.dirname(os.path.abspath(__file__)) + os.sep
_proj = {n: m.__file__ for n, m in list(sys.modules.items())
         if getattr(m, "__file__", None) and m.__file__.startswith(_ROOT) and n != "__main__"}
_seen = getattr(sys, "_cbb_mtimes", None)


def _mtime(f):
    try:
        return os.path.getmtime(f)
    except OSError:
        return None


if _seen is None or any(_mtime(f) != t for f, t in _seen.items()):
    for _n in _proj:
        sys.modules.pop(_n, None)

from backtest import fade_log, performance as perf
from backtest.walkforward import BREAKEVEN, walk_forward, wilson
from features.absences import add_absences, load_table
from features import transfers
from features.boxscore import box_features_from_state
from features.conference import add_conference, conf_table
from features.prior import add_prior, prior_table
from features.bundle import build_features_bundle, data_key, fetch as fetch_bundle, load_games_from_raw
from features.ratings import features_from_state
from ingest.live_lines import (book_lines, book_totals, consensus, line_history, open_lines, open_totals, fetch_current,
                               logged_snapshots, schedule, todays_games, total_history, totals_consensus)
from models.predict import predict_new
from models.baseline import FADE_MIN_PIECE, FEATURES, explain, make_model, shooting_fade, shooting_piece
from models.narrative import analyst_notes
from models.totals import TOTAL_FEATURES, explain_total, make_totals_model, total_notes

sys._cbb_mtimes = {m.__file__: _mtime(m.__file__) for n, m in list(sys.modules.items())
                   if getattr(m, "__file__", None) and m.__file__.startswith(_ROOT) and n != "__main__"}

DB = "data/warehouse.duckdb"
# Every cache below keeps only its newest entry (max_entries). The logger commits new results 6x/day and a running
# app keeps its caches across those updates, so without a cap each refresh added another copy of the games,
# ratings and models until Streamlit Community Cloud throttled the app for going over its memory limit.
st.set_page_config(page_title="CBB model", layout="wide")


def input_stamp() -> tuple:
    """Modification times of every input file: cheap to read, changes whenever the logger commits new data."""
    files = sorted(Path("data/raw").glob("super_sked_*.csv")) + [Path("data/absences.csv"), Path("data/rosters.csv")]
    return tuple((str(f), f.stat().st_mtime) for f in files if f.exists())


@st.cache_data(show_spinner=False, max_entries=1)
def input_key(stamp: tuple) -> str:
    """Hash of the input files and feature code (features/bundle.py); stamp is only the cache key."""
    return data_key()


@st.cache_resource(show_spinner="Loading the model's ratings...", max_entries=1)
def app_data(key: str):
    """(games, feat, ratings state, box state). Normally downloaded ready-made: the GitHub logger builds it after
    each results refresh (features/bundle.py), because rebuilding ~30,000 games on Streamlit Cloud's throttled CPU
    left the app stuck. Built here only if that file is missing or was made from other data/code."""
    b = fetch_bundle(key)
    if b is not None:
        return b["games"], b["feat"], b["st_r"], b["st_b"]
    with st.spinner("Building leakage-safe ratings for every game (prebuilt file not available, takes a while)..."):
        games = load_games_from_raw(DB)
        return (games,) + build_features_bundle(games)


def ratings_bundle(*_):
    """(feat, ratings state, box state) for the current data."""
    return app_data(input_key(input_stamp()))[1:]


@st.cache_data(show_spinner="Running walk-forward backtest...", max_entries=1)
def backtest(feat: pd.DataFrame) -> pd.DataFrame:
    return walk_forward(feat, features=[c for c in FEATURES if c in feat.columns])


@st.cache_resource(show_spinner="Training on all finished games...", max_entries=1)
def full_model(feat: pd.DataFrame):
    cols = [c for c in FEATURES if c in feat.columns]
    train = feat[feat[["n_h", "n_a"]].min(axis=1) >= 3]
    return make_model().fit(train[cols], train["margin"]), cols


@st.cache_resource(show_spinner="Training the totals model on all finished games...", max_entries=1)
def full_totals_model(feat: pd.DataFrame):
    cols = [c for c in TOTAL_FEATURES if c in feat.columns]
    train = feat[(feat[["n_h", "n_a"]].min(axis=1) >= 3) & feat["total"].notna()]
    return make_totals_model().fit(train[cols], train["total"]), cols


@st.cache_resource(show_spinner=False, max_entries=1)
def season_model(feat: pd.DataFrame):
    """Model trained only on seasons before the current one: the same model walk_forward uses for this
    season, so live picks are out of sample."""
    cols = [c for c in FEATURES if c in feat.columns]
    cur = feat["season"].max()
    train = feat[(feat["season"] < cur) & (feat[["n_h", "n_a"]].min(axis=1) >= 3)]
    return make_model().fit(train[cols], train["margin"]), cols


def clv_games(lines_all: pd.DataFrame, j: pd.DataFrame) -> pd.DataFrame:
    """Games since TRACK_START whose tip has passed: finished ones (j, from walk-forward preds) plus started or
    unscored ones scored now from saved ratings with the season model."""
    cols_keep = ["date", "home", "away", "open_spread", "close_spread", "pred_margin", "close_min_before_tip"]
    done = j[cols_keep].copy() if not j.empty else pd.DataFrame(columns=cols_keep)
    done["date"] = pd.to_datetime(done["date"]).dt.date
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    st_ = lines_all[(pd.to_datetime(lines_all["commence_time"]) < now)
                    & (pd.to_datetime(lines_all["date"]) >= TRACK_START)]
    if not done.empty:
        key = set(zip(done["date"], done["home"], done["away"])) | set(zip(done["date"], done["away"], done["home"]))
        st_ = st_[[k not in key for k in zip(st_["date"], st_["home"], st_["away"])]]
    last_day = pd.to_datetime(games["date"]).max().date()
    st_ = st_[st_["date"] > last_day]  # games on days after the last loaded result: ratings state is valid
    parts = [done]
    if not st_.empty:
        m, cols = season_model(feat)
        sched = schedule()
        neutral = {(r.date, r.home, r.away): r.neutral for r in sched.itertuples()}
        for d, g in st_.groupby("date"):
            mu = [(r.home, r.away, neutral.get((d, r.home, r.away), False)) for r in g.itertuples()]
            p = predict_games(games, mu, m, cols, d)
            parts.append(g.assign(pred_margin=p["pred_margin"].values)[cols_keep])
    return pd.concat(parts, ignore_index=True)


def predict_games(games: pd.DataFrame, matchups, model, cols, day=None) -> pd.DataFrame:
    """Score unplayed games (home, away, neutral) on `day` (models/predict.py, shared with the logger)."""
    feat_all, st_r, st_b = ratings_bundle()
    return predict_new(feat_all, st_r, st_b, matchups, model, cols, day)


def predict_matchup(games, home, away, neutral, model, cols) -> pd.Series:
    return predict_cached(((home, away, bool(neutral)),), None).iloc[0]


@st.cache_data(show_spinner=False, max_entries=50)
def predict_cached(matchups: tuple, day):
    """Cached so moving a slider or switching tabs does not replay 30,000 games again."""
    model, cols = full_model(feat)
    p = predict_games(games, list(matchups), model, cols, day)
    tmodel, tcols = full_totals_model(feat)
    p["pred_total"] = tmodel.predict(p[tcols].astype(float))
    return p


def odds_key():
    try:
        k = st.secrets.get("ODDS_API_KEY")
    except Exception:  # no secrets file
        k = None
    return k or os.environ.get("ODDS_API_KEY")


def fetched_history() -> list:
    return _fetched_store()


@st.cache_resource
def _fetched_store() -> list:
    """Live fetches kept in memory for everyone until the app restarts (adds points to line history)."""
    return []


@st.cache_data(ttl=900, max_entries=4, show_spinner="Fetching live lines (1 Odds API credit)...")
def live_snapshot(_key: str, nonce: int, markets: str = "spreads"):
    """Cached 15 min for everyone, so reloading the page does not spend credits. 1 credit per market."""
    return fetch_current(_key, markets)


def table_key(name: str, view: pd.DataFrame) -> str:
    """Widget key that changes whenever the table's games or order change, so Streamlit drops a remembered click
    instead of applying its row number to different rows (IndexError when the table got shorter, 2026-12-30)."""
    sig = "|".join(view["home"].astype(str) + "~" + view["away"].astype(str))
    return f"{name}_{hashlib.md5(sig.encode()).hexdigest()[:10]}"


def fmt_line(x) -> str:
    """Spreads always carry a sign: -9.5, +8.5 (PK for a pick'em)."""
    return "PK" if abs(x) < 0.05 else f"{x:+.1f}"


def news_url(team: str) -> str:
    """Google News search for the last 3 days (free, opens in a new tab)."""
    return "https://news.google.com/search?q=" + quote_plus(f'"{team}" basketball when:3d') + "&hl=en-US&gl=US&ceid=US:en"


def fmt_price(x) -> str:
    return "" if pd.isna(x) else f"{int(x):+d}"


def show_books(snaps, g):
    st.markdown(f"#### Lines by book: {g['away']} at {g['home']}" if not g["neutral"]
                else f"#### Lines by book: {g['away']} vs {g['home']} (neutral)")
    b = book_lines(snaps, g)
    if b.empty:
        st.info("No per-book lines in this snapshot.")
        return
    st.dataframe(pd.DataFrame({
        "book": b["book"],
        g["home"]: b["home_line"].map(fmt_line) + "  (" + b["home_price"].map(fmt_price) + ")",
        g["away"]: b["away_line"].map(fmt_line) + "  (" + b["away_price"].map(fmt_price) + ")",
    }), width="stretch", hide_index=True)
    best_h, best_a = b["home_line"].max(), b["away_line"].max()
    st.caption(f"Median {g['home']} {fmt_line(g['mkt_home_spread'])}. Best number for {g['home']}: "
               f"{fmt_line(best_h)} ({', '.join(b.loc[b['home_line'] == best_h, 'book'])}); for {g['away']}: "
               f"{fmt_line(best_a)} ({', '.join(b.loc[b['away_line'] == best_a, 'book'])}). Prices in parentheses.")


def show_movement(snaps, g, r):
    home = g["home"]
    h = line_history(snaps, g)
    st.markdown(f"#### Line movement: {g['away']} {'vs' if g['neutral'] else 'at'} {home} (spread for {home})")
    if len(h) < 2:
        st.info("Only one snapshot so far. The logger adds one ~6 times a day; each live fetch adds one too.")
    chart = h.set_index(h["time_et"].dt.tz_localize(None))[["home_line"]].rename(columns={"home_line": "market (median)"})
    chart["model"] = -r["pred_margin"]
    st.line_chart(chart)
    st.dataframe(pd.DataFrame({"time (ET)": h["time_et"].dt.strftime("%m-%d %H:%M"),
                               f"{home} spread": h["home_line"].map(fmt_line), "books": h["n_books"]}),
                 width="stretch", hide_index=True)
    mv = h["home_line"].iloc[-1] - h["home_line"].iloc[0]
    if abs(mv) >= 0.05:
        toward = home if mv < 0 else g["away"]
        st.caption(f"Moved {abs(mv):.1f} points toward {toward} since the first snapshot. Movement toward the side "
                   "the model likes is a good sign for the model; movement away often means news it can't see.")


def show_reason(g, r):
    model, cols = full_model(feat)
    parts, const = explain(model, cols, r)
    home, away = g["home"], g["away"]
    pm = r["pred_margin"]
    mkt_margin = -g["mkt_home_spread"]
    gap = pm - mkt_margin  # >0: model likes home more than the market
    st.markdown(f"#### Why the model says {home} {fmt_line(-pm)} (market {home} {fmt_line(g['mkt_home_spread'])})")
    lean = home if gap > 0 else away
    oh, oa = (g["odds_away"], g["odds_home"]) if g["flipped"] else (g["odds_home"], g["odds_away"])
    st.markdown(f"Check the news: [{away}]({news_url(oa)}) · [{home}]({news_url(oh)})")
    st.write(f"The model is **{abs(gap):.1f} points more favorable to {lean}** than the market.")
    notes_plain = analyst_notes(r, parts, home, away)
    if notes_plain:
        st.markdown("**Analyst breakdown** (biggest factors first)")
        for n in notes_plain:
            st.markdown("- " + n)
    st.caption(f"Full point-by-point table (points toward each team in the model's number for {home}):")
    rows = [(k, v) for k, v in parts.items()] + [("Baseline (average home result in training data)", const)]
    tbl = pd.DataFrame({
        "factor": [k for k, _ in rows],
        "points": [f"{abs(v):.1f} toward {home if v > 0 else away}" if abs(v) >= 0.05 else "0.0" for _, v in rows],
    })
    st.dataframe(tbl, width="stretch", hide_index=True)
    who = lambda m: f"{home if m > 0 else away} by {abs(m):.1f}" if abs(m) >= 0.05 else "a pick'em"
    st.caption(f"These add up to {who(pm)}. The ratings alone (team strength + home court, before the model's "
               f"weighting) say {who(r['raw_margin'])}.")
    biggest = max(parts.items(), key=lambda kv: abs(kv[1]))
    notes = [f"Largest factor: **{biggest[0]}**, {abs(biggest[1]):.1f} points toward {home if biggest[1] > 0 else away}."]
    notes.append(f"Ratings: {home} offense {r['off_h']:+.1f}, defense {r['def_h']:+.1f}; {away} offense "
                 f"{r['off_a']:+.1f}, defense {r['def_a']:+.1f} (points vs average; defense + means allows more).")
    n_min = int(min(r["n_h"], r["n_a"]))
    if n_min < 8:
        notes.append(f"Only {n_min} games played by one team this season, so its rating is still shaky.")
    if int(r["rest_h"]) != int(r["rest_a"]):
        notes.append(f"Rest: {home} {int(r['rest_h'])} days, {away} {int(r['rest_a'])} days (capped at 7).")
    notes.append("The model only sees an absence after a player has already missed games. It does not know about "
                 "new injuries, suspensions, lineup changes, travel or motivation. The market does, so a big gap is "
                 "often explained by news the model can't see.")
    for n in notes:
        st.markdown("- " + n)


def show_total_books(snaps, g):
    st.markdown(f"#### Totals by book: {g['away']} {'vs' if g['neutral'] else 'at'} {g['home']}")
    b = book_totals(snaps, g)
    if b.empty:
        st.info("No per-book totals in this snapshot.")
        return
    st.dataframe(pd.DataFrame({"book": b["book"], "total": b["line"].map(lambda x: f"{x:.1f}"),
                               "over": b["over_price"].map(fmt_price), "under": b["under_price"].map(fmt_price)}),
                 width="stretch", hide_index=True)
    lo, hi = b["line"].min(), b["line"].max()
    st.caption(f"Median {g['mkt_total']:.1f}. Best number for the Over: {lo:.1f} "
               f"({', '.join(b.loc[b['line'] == lo, 'book'])}); for the Under: {hi:.1f} "
               f"({', '.join(b.loc[b['line'] == hi, 'book'])}).")


def show_total_movement(snaps, g, r):
    h = total_history(snaps, g)
    st.markdown(f"#### Total movement: {g['away']} {'vs' if g['neutral'] else 'at'} {g['home']}")
    if len(h) < 2:
        st.info("Only one snapshot so far. The logger adds one ~6 times a day; each live fetch adds one too.")
    chart = h.set_index(h["time_et"].dt.tz_localize(None))[["line"]].rename(columns={"line": "market (median)"})
    chart["model"] = r["pred_total"]
    st.line_chart(chart)
    st.dataframe(pd.DataFrame({"time (ET)": h["time_et"].dt.strftime("%m-%d %H:%M"),
                               "total": h["line"].map(lambda x: f"{x:.1f}"), "books": h["n_books"]}),
                 width="stretch", hide_index=True)
    mv = h["line"].iloc[-1] - h["line"].iloc[0]
    if abs(mv) >= 0.05:
        st.caption(f"Moved {abs(mv):.1f} points {'up (toward the Over)' if mv > 0 else 'down (toward the Under)'} "
                   "since the first snapshot. Movement toward the model's side is a good sign for the model; "
                   "movement away often means news it can't see.")


def show_total_reason(g, r):
    model, cols = full_totals_model(feat)
    parts, const = explain_total(model, cols, r)
    home, away = g["home"], g["away"]
    pt, mkt = r["pred_total"], g["mkt_total"]
    gap = pt - mkt
    st.markdown(f"#### Why the model says {pt:.1f} (market {mkt:.1f})")
    oh, oa = (g["odds_away"], g["odds_home"]) if g["flipped"] else (g["odds_home"], g["odds_away"])
    st.markdown(f"Check the news: [{away}]({news_url(oa)}) · [{home}]({news_url(oh)})")
    st.write(f"The model is **{abs(gap):.1f} points {'higher' if gap > 0 else 'lower'}** than the market "
             f"(leans **{'Over' if gap > 0 else 'Under'}**).")
    notes = total_notes(parts, r)
    if notes:
        st.markdown("**Analyst breakdown** (biggest factors first, vs an average game)")
        for n in notes:
            st.markdown("- " + n)
    rows = [("Baseline (average total in training data)", const)] + list(parts.items())
    st.dataframe(pd.DataFrame({"factor": [k for k, _ in rows],
                               "points": [f"{v:.1f}" if k.startswith("Baseline") else f"{v:+.1f}" for k, v in rows]}),
                 width="stretch", hide_index=True)
    st.caption(f"These add up to {pt:.1f}. The ratings alone (predicted points for each team, before the "
               f"model's weighting) say {r['raw_total']:.1f}. Scoring ratings and box-score efficiency overlap, "
               "so their split between rows matters less than their sum.")
    extra = [f"Ratings: {home} offense {r['off_h']:+.1f}, defense {r['def_h']:+.1f}; {away} offense "
             f"{r['off_a']:+.1f}, defense {r['def_a']:+.1f} (points vs average; defense + means allows more)."]
    n_min = int(min(r["n_h"], r["n_a"]))
    if n_min < 8:
        extra.append(f"Only {n_min} games played by one team this season, so its ratings are still shaky.")
    extra.append("The model does not know about new injuries, lineup changes, travel, altitude, referees or "
                 "motivation. The market does, so a big gap is often explained by news the model can't see.")
    for n in extra:
        st.markdown("- " + n)


try:
    games = app_data(input_key(input_stamp()))[0]
except Exception as e:
    st.error(f"Could not read {DB}: {e}\n\nBuild it first: `python -m ingest.barttorvik load 2022 2023 2024 2025 2026 2027`")
    st.stop()

feat = ratings_bundle()[0]
preds = backtest(feat)
preds["error"] = preds["pred_margin"] - preds["margin"]
resid_sd = float(preds["error"].std())

def data_stamp() -> float:
    """Newest modification time of the logged lines and results files."""
    files = list(Path("data/live").glob("*.csv")) + list(Path("data/raw").glob("super_sked_*.csv"))
    return max((f.stat().st_mtime for f in files), default=0.0)


@st.fragment(run_every="2m")
def watch_for_new_data():
    """Every 2 minutes, check if the logger pushed new lines/results; if so, rerun the whole page."""
    stamp = data_stamp()
    seen = st.session_state.setdefault("data_stamp", stamp)
    if stamp > seen:
        st.session_state["data_stamp"] = stamp
        st.rerun(scope="app")


watch_for_new_data()
st.title("College basketball margin model")
st.caption(f"{len(games):,} games, {games['date'].min():%Y-%m-%d} to {games['date'].max():%Y-%m-%d}. "
           "Margins are HOME minus AWAY points.")

tab_today, tab_totals, tab_perf, tab_match, tab_team, tab_bt = st.tabs(
    ["Spreads", "Totals", "Performance history", "Matchup", "Team ratings", "Backtest"])

latest_season = games["season"].max()
teams = sorted(set(games.loc[games["season"] == latest_season, "home"])
               | set(games.loc[games["season"] == latest_season, "away"]))

with tab_today:
    st.subheader("Spreads: today's matchups")
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    day = st.date_input("Date (Eastern)", today_et)
    key = odds_key()
    c1, c2 = st.columns([1, 3])
    if key:
        if c1.button("Fetch live lines"):
            fetched = live_snapshot(key, int(datetime.now().timestamp() // 900))
            st.session_state["live"] = fetched
            hist = fetched_history()
            if not any(f[0]["snapshot_ts"].iloc[0] == fetched[0]["snapshot_ts"].iloc[0] for f in hist if len(f[0])):
                hist.append(fetched)
                del hist[:-48]  # keep only the newest 48 live fetches, not every one until the app restarts
        c2.caption("Each fetch uses 1 Odds API credit (free plan: 500/month; the GitHub logger uses ~372). "
                   "Results are reused for 15 minutes.")
    else:
        c2.caption("No ODDS_API_KEY set, so this shows the newest lines the GitHub logger saved in data/live/. "
                   "Add the key in the app's Secrets to fetch live lines.")
    # logged snapshots + every live fetch since the app started = the day's line history
    snaps = pd.concat([logged_snapshots()] + [f[0] for f in fetched_history()], ignore_index=True)
    snaps = snaps.drop_duplicates(["snapshot_ts", "event_id", "book", "market", "outcome"])
    if "live" in st.session_state:
        left = st.session_state["live"][1]
        src = f"live fetch, credits left: {left:.0f}" if left is not None else "live fetch"
    else:
        src = "logged lines in data/live/"
    lines = consensus(snaps)
    ov = pd.read_csv("data/team_overrides.csv") if Path("data/team_overrides.csv").exists() else None
    overrides = dict(zip(ov["odds_name"], ov["canonical"])) if ov is not None else {}
    all_teams = sorted(set(games["home"]) | set(games["away"]))
    tg = todays_games(lines, day, all_teams, overrides, schedule()) if not lines.empty else pd.DataFrame()
    if tg.empty:
        st.info(f"No lines for {day} in the {src}. Try Fetch live lines, or another date.")
    else:
        st.caption(f"Lines: {src}, snapshot {tg['snapshot_ts'].max():%Y-%m-%d %H:%M} UTC. "
                   "Market spread = median across books. Spreads are for the HOME team (-5.5 = home favored).")
        ok = tg.dropna(subset=["home", "away"])
        bad = tg[tg["home"].isna() | tg["away"].isna()]
        if not ok.empty:
            model, cols = full_model(feat)
            p = predict_cached(tuple(zip(ok["home"], ok["away"], ok["neutral"].astype(bool))), day)
            ok = ok.reset_index(drop=True)
            ok["model_spread"] = -p["pred_margin"].values
            ok["n_h"], ok["n_a"] = p["n_h"].values, p["n_a"].values
            ok["difference"] = ok["model_spread"] - ok["mkt_home_spread"]
            ok["model_side"] = np.where(ok["difference"] < 0, ok["home"], ok["away"])
            ok["open_line"] = open_lines(snaps, ok).values
            ok["move"] = ok["mkt_home_spread"] - ok["open_line"]
            # points the line moved toward the model's side since the first logged line (home spread falling
            # = market moving toward home). >= 0.5 counts as a real move.
            ok["toward"] = np.where(ok["difference"] < 0, -ok["move"], ok["move"])
            # shooting fade: judged at the FIRST line of the day (the market prices it in by tip-off)
            first = ok["open_line"].fillna(ok["mkt_home_spread"])
            ok["shoot_piece"] = shooting_piece(model, cols, p)
            ok["fade"] = shooting_fade(ok["shoot_piece"], p["pred_margin"].values + first, first)
            n_tow = int((ok["toward"] >= 0.5).sum())
            st.markdown(f"**🟢 {n_tow} game(s) with the line moving toward the model** (green rows) · "
                        f"🔴 {int((ok['toward'] <= -0.5).sum())} moving against")
            st.markdown(f"**🎯 {int((ok['fade'] != 0).sum())} shooting-fade spot(s)**: the model marks down a team whose "
                        f"edge comes from shooting by {FADE_MIN_PIECE}+ pts and is 1+ pt off the first line that way. "
                        "Early lines tend to move toward these; bet them early or not at all.")
            f1, f2, f3 = st.columns([1, 1, 2])
            only_tow = f1.toggle("Only lines moving toward the model", value=False)
            only_fade = f2.toggle("Only shooting-fade spots", value=False)
            min_diff = f3.slider("Only show games where |difference| is at least", 0.0, 10.0, 0.0, 0.5)
            view = ok[ok["difference"].abs() >= min_diff]
            if only_tow:
                view = view[view["toward"] >= 0.5]
            if only_fade:
                view = view[view["fade"] != 0]
            view = view.sort_values("difference", key=abs, ascending=False)
            view = view.reset_index(drop=True)
            out = pd.DataFrame({
                "tip (ET)": view["tip_et"].dt.strftime("%H:%M") + np.where(
                    view["tip_et"] <= pd.Timestamp.now(tz="America/New_York"), " (started)", ""),
                "matchup": np.where(view["neutral"], view["away"] + " vs " + view["home"],
                                    view["away"] + " at " + view["home"]),
                "site": np.where(view["neutral"], "neutral", "home: " + view["home"]),
                "market spread (home)": view["mkt_home_spread"].map(fmt_line),
                "model spread (home)": view["model_spread"].map(fmt_line),
                "difference": view["difference"].map(lambda d: f"{d:+.1f}"),
                "model leans": view["model_side"],
                "shooting fade": [("🎯 back %s (fade %s, %.1f pts)" % (((h, a) if f > 0 else (a, h)) + (abs(sp),))) if f else ""
                                  for f, h, a, sp in zip(view["fade"], view["home"], view["away"], view["shoot_piece"])],
                "line vs model": [("" if pd.isna(t) else "🟢 toward +%.1f" % t if t >= 0.5 else
                                   "🔴 against %.1f" % t if t <= -0.5 else "⚪ flat") for t in view["toward"]],
                "open": view["open_line"].map(lambda x: "" if pd.isna(x) else fmt_line(x)),
                "move": view["move"].map(lambda x: "" if pd.isna(x) else ("0.0" if abs(x) < 0.05 else f"{x:+.1f}")),
                "books": view["n_books"].astype(int).astype(str) + " books",
                "away news": [news_url(n) for n in np.where(view["flipped"], view["odds_home"], view["odds_away"])],
                "home news": [news_url(n) for n in np.where(view["flipped"], view["odds_away"], view["odds_home"])],
                "games played (home/away)": view["n_h"].astype(int).astype(str) + " / " + view["n_a"].astype(int).astype(str),
            })
            out.loc[~view["sched_found"].values, "site"] = "home: " + view["home"] + " (not in schedule; assumed home)"
            st.caption("Click a **matchup** to see why the model differs from the market, a **books** cell to "
                       "see every sportsbook's line, **news** for the last 3 days of news on that team, or **open/move** for the line's movement today.")
            tow = view["toward"].to_numpy()

            def _tint(row):
                t = tow[row.name]
                c = ("background-color: rgba(30,123,52,0.16)" if t >= 0.5 else
                     "background-color: rgba(179,38,30,0.08)" if t <= -0.5 else "")
                return [c] * len(row)

            ev = st.dataframe(out.style.apply(_tint, axis=1), width="stretch", hide_index=True, on_select="rerun",
                              selection_mode="single-cell", key=table_key("today_table", view),
                              column_config={"away news": st.column_config.LinkColumn("away news", display_text="news"),
                                             "home news": st.column_config.LinkColumn("home news", display_text="news")})
            st.caption("difference = model spread - market spread. Negative: model likes the home team more than "
                       "the market; positive: the away team. The model has NOT yet been tested against closing "
                       "lines (no historical odds loaded), so these differences are not proven betting edges. "
                       "Big differences are more often the model missing something (injuries, lineup news) than "
                       "the market being wrong.")
            cells = ev.selection.cells if ev is not None else []
            if cells:
                row_i, col = cells[0]
            if cells and row_i < len(view):  # a click kept from an earlier, longer table is ignored
                g = view.iloc[row_i]
                if col == "books":
                    show_books(snaps, g)
                elif col in ("open", "move", "line vs model"):
                    show_movement(snaps, g, p[p["home"].eq(g["home"]) & p["away"].eq(g["away"])].iloc[0])
                elif col in ("matchup", "model leans", "model spread (home)", "difference", "market spread (home)"):
                    show_reason(g, p[p["home"].eq(g["home"]) & p["away"].eq(g["away"])].iloc[0])
        if not bad.empty:
            st.warning("Could not match these odds-feed team names; add them to data/team_overrides.csv: "
                       + ", ".join(sorted(set(bad.loc[bad["home"].isna(), "odds_home"]) | set(bad.loc[bad["away"].isna(), "odds_away"]))))

with tab_totals:
    st.subheader("Totals: today's over/unders")
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    tday = st.date_input("Date (Eastern)", today_et, key="totals_day")
    key = odds_key()
    c1, c2 = st.columns([1, 3])
    if key:
        if c1.button("Fetch live totals"):
            fetched = live_snapshot(key, int(datetime.now().timestamp() // 900), "totals")
            st.session_state["live_totals"] = fetched
            hist = fetched_history()
            if not any(f[0]["snapshot_ts"].iloc[0] == fetched[0]["snapshot_ts"].iloc[0]
                       and set(f[0]["market"]) == set(fetched[0]["market"]) for f in hist if len(f[0])):
                hist.append(fetched)
                del hist[:-48]  # keep only the newest 48 live fetches, not every one until the app restarts
        c2.caption("Each fetch uses 1 Odds API credit (totals only; free plan: 500/month; the GitHub logger "
                   "uses ~372). Results are reused for 15 minutes.")
    else:
        c2.caption("No ODDS_API_KEY set, so this shows the newest totals the GitHub logger saved in data/live/.")
    tsnaps = pd.concat([logged_snapshots()] + [f[0] for f in fetched_history()], ignore_index=True)
    tsnaps = tsnaps.drop_duplicates(["snapshot_ts", "event_id", "book", "market", "outcome"])
    if "live_totals" in st.session_state:
        left = st.session_state["live_totals"][1]
        tsrc = f"live fetch, credits left: {left:.0f}" if left is not None else "live fetch"
    else:
        tsrc = "logged lines in data/live/"
    tlines = totals_consensus(tsnaps)
    ov = pd.read_csv("data/team_overrides.csv") if Path("data/team_overrides.csv").exists() else None
    overrides = dict(zip(ov["odds_name"], ov["canonical"])) if ov is not None else {}
    all_teams = sorted(set(games["home"]) | set(games["away"]))
    ttg = todays_games(tlines, tday, all_teams, overrides, schedule()) if not tlines.empty else pd.DataFrame()
    if ttg.empty:
        st.info(f"No totals for {tday} in the {tsrc}. The logger starts saving totals once this change is on "
                "main; until then use Fetch live totals, or another date.")
    else:
        st.caption(f"Lines: {tsrc}, snapshot {ttg['snapshot_ts'].max():%Y-%m-%d %H:%M} UTC. "
                   "Market total = median across books (home + away points).")
        ok = ttg.dropna(subset=["home", "away"])
        bad = ttg[ttg["home"].isna() | ttg["away"].isna()]
        if not ok.empty:
            p = predict_cached(tuple(zip(ok["home"], ok["away"], ok["neutral"].astype(bool))), tday)
            ok = ok.reset_index(drop=True)
            ok["mkt_total"] = ok["total"]
            ok["model_total"] = p["pred_total"].values
            ok["n_h"], ok["n_a"] = p["n_h"].values, p["n_a"].values
            ok["difference"] = ok["model_total"] - ok["mkt_total"]
            ok["model_side"] = np.where(ok["difference"] > 0, "Over", "Under")
            ok["open_line"] = open_totals(tsnaps, ok).values
            ok["move"] = ok["mkt_total"] - ok["open_line"]
            # points the total moved toward the model's side since the first logged line (Over: total rising,
            # Under: total falling). >= 0.5 counts as a real move. NaN when there is no opening line.
            ok["toward"] = np.where(ok["difference"] > 0, ok["move"], -ok["move"])
            min_diff = st.slider("Only show games where |difference| is at least", 0.0, 15.0, 0.0, 0.5,
                                 key="totals_min_diff")
            view = ok[ok["difference"].abs() >= min_diff].sort_values("difference", key=abs, ascending=False)
            view = view.reset_index(drop=True)
            out = pd.DataFrame({
                "tip (ET)": view["tip_et"].dt.strftime("%H:%M") + np.where(
                    view["tip_et"] <= pd.Timestamp.now(tz="America/New_York"), " (started)", ""),
                "matchup": np.where(view["neutral"], view["away"] + " vs " + view["home"],
                                    view["away"] + " at " + view["home"]),
                "site": np.where(view["neutral"], "neutral", "home: " + view["home"]),
                "market total": view["mkt_total"].map(lambda x: f"{x:.1f}"),
                "model total": view["model_total"].map(lambda x: f"{x:.1f}"),
                "difference": view["difference"].map(lambda d: f"{d:+.1f}"),
                "model leans": view["model_side"],
                "line vs model": [("" if pd.isna(t) else "🟢 toward +%.1f" % t if t >= 0.5 else
                                   "🔴 against %.1f" % t if t <= -0.5 else "⚪ flat") for t in view["toward"]],
                "open": view["open_line"].map(lambda x: "" if pd.isna(x) else f"{x:.1f}"),
                "move": view["move"].map(lambda x: "" if pd.isna(x) else ("0.0" if abs(x) < 0.05 else f"{x:+.1f}")),
                "books": view["n_books"].astype(int).astype(str) + " books",
                "away news": [news_url(n) for n in np.where(view["flipped"], view["odds_home"], view["odds_away"])],
                "home news": [news_url(n) for n in np.where(view["flipped"], view["odds_away"], view["odds_home"])],
                "games played (home/away)": view["n_h"].astype(int).astype(str) + " / " + view["n_a"].astype(int).astype(str),
            })
            out.loc[~view["sched_found"].values, "site"] = "home: " + view["home"] + " (not in schedule; assumed home)"
            st.caption("Click a **matchup** to see why the model differs from the market, a **books** cell to "
                       "see every sportsbook's total, **news** for the last 3 days of news on that team, or "
                       "**open/move** for the total's movement today.")
            tow = view["toward"].to_numpy()

            def _tint(row):
                t = tow[row.name]
                c = ("background-color: rgba(30,123,52,0.16)" if t >= 0.5 else
                     "background-color: rgba(179,38,30,0.08)" if t <= -0.5 else "")
                return [c] * len(row)

            ev = st.dataframe(out.style.apply(_tint, axis=1), width="stretch", hide_index=True, on_select="rerun",
                              selection_mode="single-cell", key=table_key("totals_table", view),
                              column_config={"away news": st.column_config.LinkColumn("away news", display_text="news"),
                                             "home news": st.column_config.LinkColumn("home news", display_text="news")})
            st.caption("difference = model total - market total. Positive: model leans Over; negative: Under. "
                       "Walk-forward MAE vs actual totals is 13.2 points (`python run_totals.py`), but the model "
                       "has NOT been tested against totals lines yet, so these differences are not proven edges.")
            cells = ev.selection.cells if ev is not None else []
            if cells:
                row_i, col = cells[0]
            if cells and row_i < len(view):  # a click kept from an earlier, longer table is ignored
                g = view.iloc[row_i]
                r = p[p["home"].eq(g["home"]) & p["away"].eq(g["away"])].iloc[0]
                if col == "books":
                    show_total_books(tsnaps, g)
                elif col in ("open", "move", "line vs model"):
                    show_total_movement(tsnaps, g, r)
                elif col in ("matchup", "model leans", "model total", "difference", "market total"):
                    show_total_reason(g, r)
        if not bad.empty:
            st.warning("Could not match these odds-feed team names; add them to data/team_overrides.csv: "
                       + ", ".join(sorted(set(bad.loc[bad["home"].isna(), "odds_home"]) | set(bad.loc[bad["away"].isna(), "odds_away"]))))

TRACK_START = pd.Timestamp("2026-12-11")  # live tracking began with Denver at UTSA

def record_box(title: str, r: dict, small: bool = False) -> str:
    """One colored record box: green above .500, red below, grey at .500 or with no bets."""
    w, l, pu = r["w"], r["l"], r["push"]
    bg, fg = (("#e6f4ea", "#1e7b34") if w > l else ("#fdecea", "#b3261e") if w < l else ("#f1f3f4", "#5f6368"))
    rec = f"{w}-{l}" + (f"-{pu}" if pu else "")
    pct = "no bets yet" if np.isnan(r["pct"]) else f"{r['pct']:.1%} · 95% CI {r['lo']:.0%}-{r['hi']:.0%}"
    size = "2.2rem" if small else "3rem"
    return (f'<div style="background:{bg};color:{fg};border-radius:12px;padding:14px 16px;text-align:center;'
            f'border:1px solid {fg}33"><div style="font-size:0.95rem;font-weight:600">{title}</div>'
            f'<div style="font-size:{size};font-weight:800;line-height:1.15;margin:4px 0">{rec}</div>'
            f'<div style="font-size:0.8rem;opacity:0.85">{pct}</div></div>')


def edge_boxes(j: pd.DataFrame) -> None:
    """ATS record vs the last logged pre-game line, by how far the model differed from that line."""
    tiers = [("5+ pts differential", 5.0, np.inf), ("3-5 pts differential", 3.0, 5.0),
             ("2-3 pts differential", 2.0, 3.0), ("Under 2 pts", 0.0, 2.0)]
    cols = st.columns([1, 1, 1, 0.8])
    for col, (title, lo, hi) in zip(cols, tiers):
        r = perf.ats(j, lo, hi) if not j.empty else dict(w=0, l=0, push=0, pct=np.nan, lo=np.nan, hi=np.nan)
        col.markdown(record_box(title, r, small=lo == 0), unsafe_allow_html=True)
    r0 = perf.ats(j) if not j.empty else None
    note = "Against the spread vs the last pre-game line the logger saved (W-L-push, -110). Each game counts in one box only (3-5 means at least 3 and under 5)."
    if r0 and r0["w"] + r0["l"]:
        note += (f" Break-even {BREAKEVEN:.1%}. On these {r0['bets']} games the model misses by {r0['model_mae']:.2f} pts "
                 f"vs the market's {r0['market_mae']:.2f}; small samples are mostly luck.")
    st.caption(note)


def fade_section(j: pd.DataFrame, lines_all: pd.DataFrame) -> None:
    """Shooting-fade record (Spreads tab 🎯 column) from the frozen log data/fade_plays.csv (backtest/fade_log.py):
    plays are saved when flagged, so later model changes cannot rewrite the record."""
    st.markdown("#### 🎯 Shooting-fade plays")
    q = fade_log.grade(fade_log.load(), games, lines_all)
    done = q[q["win_first"].notna()] if len(q) else q

    def rec(col):
        x = done[col] if len(done) else pd.Series(dtype=float)
        w, l, pu = int((x > 0).sum()), int((x < 0).sum()), int((x == 0).sum())
        lo, hi = wilson(w, w + l)
        return dict(w=w, l=l, push=pu, pct=w / (w + l) if w + l else np.nan, lo=lo, hi=hi)

    a, b, c = st.columns(3)
    a.markdown(record_box(f"At first logged line (since {perf.FADE_START:%b %d})", rec("win_first")), unsafe_allow_html=True)
    b.markdown(record_box("At the line when flagged", rec("win_flag"), small=True), unsafe_allow_html=True)
    c.markdown(record_box("At last pre-game line", rec("win_close"), small=True), unsafe_allow_html=True)
    note = (f"{len(fade_log.load())} plays logged, {len(done)} graded. Each play is saved the first time it is flagged "
            "(the logger checks every run) and never changed, so model updates cannot rewrite this record. "
            "Bet = the 🎯 side, -110.")
    if len(done):
        mv = done["moved"]
        note += f" Line moved toward the play in {int((mv > 0).sum())} and against it in {int((mv < 0).sum())}."
    if not j.empty:  # discovery sample, recomputed with today's model: context only
        m, cols = season_model(feat)
        o, _, ko = perf.fade_record(j.assign(shoot_piece=shooting_piece(m, cols, j)), TRACK_START, perf.FADE_START)
        note += (f" The rule was found on {TRACK_START:%b %d}-{perf.FADE_START - pd.Timedelta(days=1):%b %d} games, where "
                 f"it went {o['w']}-{o['l']}-{o['push']}; that sample flatters it, so only the boxes above are a real test.")
    st.caption(note)
    if len(q):
        t = q.sort_values("date", ascending=False)
        side = t["fade"].to_numpy()
        res = lambda x: np.where(x > 0, "W", np.where(x < 0, "L", np.where(x == 0, "P", "")))
        st.dataframe(pd.DataFrame({
            "date": pd.to_datetime(t["date"]).dt.strftime("%b %d"),
            "backed": np.where(side > 0, t["home"], t["away"]), "faded": np.where(side > 0, t["away"], t["home"]),
            "first line": (side * t["first_line"]).map(fmt_line), "when flagged": (side * t["line_at_flag"]).map(fmt_line),
            "close": (side * t["close_spread"]).map(fmt_line), "backed margin": (side * t["margin"]).map(lambda x: "pending" if pd.isna(x) else f"{x:+.0f}"),
            "result (first line)": res(t["win_first"])}), width="stretch", hide_index=True)


with tab_perf:
    st.subheader("Performance history")
    st.caption("Live record since 2026-12-11 (first game: Denver at UTSA). Each pick uses ratings from earlier "
               "dates only and a model trained only on earlier seasons, compared with the last pre-game line "
               "the logger saved. Games count once their final scores are loaded (results refresh daily).")
    live = preds[pd.to_datetime(preds["date"]) >= TRACK_START]
    ov2 = pd.read_csv("data/team_overrides.csv") if Path("data/team_overrides.csv").exists() else None
    lines_all = perf.logged_lines(logged_snapshots(), sorted(set(games["home"]) | set(games["away"])),
                                  dict(zip(ov2["odds_name"], ov2["canonical"])) if ov2 is not None else {})
    j = perf.join_lines(live, lines_all)
    edge_boxes(j)
    fade_section(j, lines_all)
    if live.empty:
        st.info("No finished games since tracking started yet. Today's games (starting with Denver at UTSA) "
                "show up here after tomorrow morning's results refresh.")
    else:
        su = perf.straight_up(live)
        a, b, c = st.columns(3)
        a.metric("Games tracked", f"{su['games']:,}")
        b.metric("Winners picked", f"{su['correct']}-{su['wrong']}", f"{su['pct']:.1%}", delta_color="off")
        c.metric("Avg miss on the margin", f"{su['mae']:.2f} pts")
        st.caption(f"Winner % 95% CI: {su['lo']:.1%} to {su['hi']:.1%}. Picking winners is the easy part; "
                   "the spread record below is what matters for betting.")
    st.markdown("#### Beating the closing line (CLV)")
    cg = clv_games(lines_all, j)
    c0 = perf.clv(cg)
    if c0["bets"] == 0 and cg.empty:
        st.info("No tracked games have tipped off yet. CLV needs no final score, so games count as soon as they start.")
    else:
        a, b, c = st.columns(3)
        a.metric("Bets tracked", c0["bets"])
        b.metric("Beat the closing line", f"{c0['beat']}-{c0['worse']}" + (f" ({c0['same']} same)" if c0["same"] else ""),
                 "" if np.isnan(c0["pct"]) else f"{c0['pct']:.0%}", delta_color="off")
        c.metric("Avg CLV per bet", "" if np.isnan(c0["avg_pts"]) else f"{c0['avg_pts']:+.2f} pts")
        n_stale = int((cg["close_min_before_tip"] > perf.FRESH_CLOSE_MIN).sum())
        if n_stale:
            st.caption(f"{n_stale} game(s) left out: our last pre-game snapshot was more than "
                       f"{perf.FRESH_CLOSE_MIN} min before tip-off, so it is not a real closing line.")
        if not np.isnan(c0["lo"]):
            st.caption(f"Beat % 95% CI: {c0['lo']:.0%} to {c0['hi']:.0%} (games whose line did not move are left out "
                       "of the %). Over hundreds of bets, beating the close more than ~50% with positive average CLV "
                       "is the best early sign of a real edge; win/loss records take far longer to mean anything.")
        rows = []
        for t in (0.0, 2.0, 4.0, 6.0):
            r = perf.clv(cg, t)
            rows.append({"bet when model differs by": f"{t:.0f}+ pts" if t else "any amount", "bets": r["bets"],
                         "beat-worse-same": f"{r['beat']}-{r['worse']}-{r['same']}",
                         "beat %": "" if np.isnan(r["pct"]) else f"{r['pct']:.0%}",
                         "95% CI": "" if np.isnan(r["lo"]) else f"{r['lo']:.0%} to {r['hi']:.0%}",
                         "avg CLV": "" if np.isnan(r["avg_pts"]) else f"{r['avg_pts']:+.2f} pts"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        cg = cg.assign(edge=cg["pred_margin"] + cg["open_spread"]).sort_values("date", ascending=False)
        side_home = cg["edge"] > 0
        pts = np.where(side_home, cg["open_spread"] - cg["close_spread"], cg["close_spread"] - cg["open_spread"])
        st.dataframe(pd.DataFrame({
            "date": pd.to_datetime(cg["date"]).dt.strftime("%Y-%m-%d"),
            "matchup": cg["away"] + " at " + cg["home"],
            "model (home)": (-cg["pred_margin"]).map(fmt_line),
            "bet": np.where(side_home, cg["home"] + " " + cg["open_spread"].map(fmt_line),
                            cg["away"] + " " + (-cg["open_spread"]).map(fmt_line)),
            "closed": np.where(side_home, cg["home"] + " " + cg["close_spread"].map(fmt_line),
                               cg["away"] + " " + (-cg["close_spread"]).map(fmt_line)),
            "CLV": [("0.0" if abs(x) < 0.05 else f"{x:+.1f}") for x in pts],
            "close taken": [f"{m:.0f} min before tip" + ("" if m <= perf.FRESH_CLOSE_MIN else " (stale, not counted)")
                            for m in cg["close_min_before_tip"]],
        }), width="stretch", hide_index=True)
        st.caption("Bet = the model's side at the first line the logger saw that day (usually ~11 AM ET, not the "
                   "true opening line). Close = the last pre-game snapshot (median across books). Picks come from "
                   "a model trained only on earlier seasons, so they can differ by a few tenths from today's tab.")

    st.markdown("#### Against the spread (games the logger saw)")
    if j.empty:
        st.info(f"No finished games with a logged line yet. The logger started 2026-12-11 and has lines for "
                f"{len(lines_all)} games so far; they count here once their final scores are loaded (the "
                "results file refreshes once a day). Until a few hundred games are in, any ATS record is mostly luck.")
    else:
        rows = []
        for t in (0.0, 2.0, 4.0, 6.0):
            r = perf.ats(j, t)
            rows.append({"bet when model differs by": f"{t:.0f}+ pts" if t else "any amount", "bets": r["bets"],
                         "record (W-L-P)": f"{r['w']}-{r['l']}-{r['push']}",
                         "win %": "" if np.isnan(r["pct"]) else f"{r['pct']:.1%}",
                         "95% CI": "" if np.isnan(r["lo"]) else f"{r['lo']:.1%} to {r['hi']:.1%}",
                         "ROI at -110": "" if np.isnan(r["roi"]) else f"{r['roi']:+.1%}"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        r0 = perf.ats(j)
        st.caption(f"Break-even at -110 is {BREAKEVEN:.1%}. On these {r0['bets']} games: model avg miss "
                   f"{r0['model_mae']:.2f} pts vs market (closing line) {r0['market_mae']:.2f} pts; the model "
                   "has to beat the market's number before any edge is believable. Lines are the last pre-game "
                   "snapshot the logger took (median across books), not always the true close.")
        show = j.sort_values("date", ascending=False).head(200)
        edge = show["pred_margin"] + show["close_spread"]
        diff = show["margin"] + show["close_spread"]
        res = np.where(diff == 0, "push", np.where((edge > 0) == (diff > 0), "W", "L"))
        st.dataframe(pd.DataFrame({
            "date": pd.to_datetime(show["date"]).dt.strftime("%Y-%m-%d"),
            "matchup": show["away"] + " at " + show["home"],
            "line (home)": show["close_spread"].map(fmt_line),
            "model (home)": (-show["pred_margin"]).map(fmt_line),
            "final": show["away_score"].astype(int).astype(str) + "-" + show["home_score"].astype(int).astype(str),
            "model side": np.where(edge > 0, show["home"], show["away"]),
            "ATS": res,
        }), width="stretch", hide_index=True)

    st.markdown("#### Tracked games")
    recent = live.sort_values("date", ascending=False)
    ok_w = np.sign(recent["pred_margin"]) == np.sign(recent["margin"])
    st.dataframe(pd.DataFrame({
        "date": pd.to_datetime(recent["date"]).dt.strftime("%Y-%m-%d"),
        "matchup": recent["away"] + np.where(recent["neutral"], " vs ", " at ") + recent["home"],
        "model (home)": (-recent["pred_margin"]).map(fmt_line),
        "final (away-home)": recent["away_score"].astype(int).astype(str) + "-" + recent["home_score"].astype(int).astype(str),
        "miss (pts)": (recent["pred_margin"] - recent["margin"]).abs().round(1),
        "winner": np.where(ok_w, "✓", "✗"),
    }), width="stretch", hide_index=True)

    with st.expander("Before live tracking: backtest on 2024 to 2026-12-10 (no betting lines)"):
        old = preds[pd.to_datetime(preds["date"]) < TRACK_START]
        so = perf.straight_up(old)
        st.markdown(f"{so['games']:,} games: winners {so['correct']:,}-{so['wrong']:,} ({so['pct']:.1%}, 95% CI "
                    f"{so['lo']:.1%} to {so['hi']:.1%}), avg miss {so['mae']:.2f} pts, within 10 pts "
                    f"{so['within_10']:.0%}. Same out-of-sample method as above; no spread record because no "
                    "historical lines are loaded (step 3 of the plan).")
        st.dataframe(perf.by_season(old), width="stretch", hide_index=True)

with tab_match:
    st.subheader("Predict a game")
    c1, c2, c3 = st.columns([2, 2, 1])
    home = c1.selectbox("Home team", teams, index=teams.index("Duke") if "Duke" in teams else 0)
    away = c2.selectbox("Away team", teams, index=teams.index("North Carolina") if "North Carolina" in teams else 1)
    neutral = c3.checkbox("Neutral site")
    if home == away:
        st.warning("Pick two different teams.")
    else:
        model, cols = full_model(feat)
        r = predict_matchup(games, home, away, neutral, model, cols)
        m = r["pred_margin"]
        win_p = 0.5 * (1 + math.erf(m / (resid_sd * math.sqrt(2))))
        fav, dog = (home, away) if m >= 0 else (away, home)
        a, b, c = st.columns(3)
        a.metric("Predicted margin", f"{fav} by {abs(m):.1f}")
        b.metric(f"{home} win chance", f"{win_p:.0%}")
        c.metric("Model spread (home)", fmt_line(-m))
        st.caption(f"Win chance assumes errors are roughly normal with SD {resid_sd:.1f} points (from the backtest). "
                   f"Games played this season: {home} {int(r['n_h'])}, {away} {int(r['n_a'])}. "
                   "Few games means a shaky rating.")
        show = {"raw rating margin": r["raw_margin"], "home offense": r["off_h"], "home defense (+ = bad)": r["def_h"],
                "away offense": r["off_a"], "away defense (+ = bad)": r["def_a"],
                "rest days home / away": f"{int(r['rest_h'])} / {int(r['rest_a'])}"}
        for k in ["pred_tempo", "efg_diff", "tov_diff", "orb_diff", "ftr_diff", "tpar_diff"]:
            if k in r:
                show[k] = r[k]
        st.dataframe(pd.Series(show, name="value").astype(str), width="stretch")

with tab_team:
    st.subheader("Rating over time (before each game)")
    team = st.selectbox("Team", teams, index=teams.index("Duke") if "Duke" in teams else 0, key="team")
    seasons = sorted(games["season"].unique())
    pick = st.multiselect("Seasons", seasons, default=seasons[-2:])
    h = feat[feat["home"] == team].assign(off=lambda d: d["off_h"], dfn=lambda d: d["def_h"], opp=lambda d: d["away"],
                                          pts=lambda d: d["home_score"], opp_pts=lambda d: d["away_score"])
    a = feat[feat["away"] == team].assign(off=lambda d: d["off_a"], dfn=lambda d: d["def_a"], opp=lambda d: d["home"],
                                          pts=lambda d: d["away_score"], opp_pts=lambda d: d["home_score"])
    t = pd.concat([h, a]).sort_values("date")
    t = t[t["season"].isin(pick)]
    t["net rating"] = t["off"] - t["dfn"]
    st.line_chart(t.set_index("date")[["net rating", "off", "dfn"]])
    st.caption("off = points scored above average; dfn = points allowed above average (lower is better); "
               "net = off - dfn. Ratings shown are what the model knew before each game.")
    st.dataframe(t[["date", "season", "opp", "pts", "opp_pts", "off", "dfn", "net rating"]]
                 .sort_values("date", ascending=False).round(dict.fromkeys(["off", "dfn", "net rating"], 2)), width="stretch", hide_index=True)

with tab_bt:
    st.subheader("Walk-forward backtest (each season predicted by a model trained on earlier seasons)")
    by = preds.groupby("season").agg(games=("error", "size"), model_MAE=("error", lambda e: e.abs().mean()))
    if "closing_spread" in preds and preds["closing_spread"].notna().any():
        p = preds.dropna(subset=["closing_spread"])
        by["market_MAE"] = (-p["closing_spread"] - p["margin"]).abs().groupby(p["season"]).mean()
    else:
        st.info("No closing lines yet, so no market comparison or betting results (step 3 of the plan).")
    st.dataframe(by.round(3), width="stretch")
    st.metric("Overall model MAE", f"{preds['error'].abs().mean():.2f} points")
    st.bar_chart(np.histogram(preds["error"].clip(-40, 40), bins=40, range=(-40, 40))[0])
    st.caption("Histogram of prediction errors (predicted minus actual margin), -40 to +40 points.")
    s = st.selectbox("Season", sorted(preds["season"].unique(), reverse=True))
    q = st.text_input("Filter by team name (optional)")
    view = preds[preds["season"] == s]
    if q:
        view = view[view["home"].str.contains(q, case=False) | view["away"].str.contains(q, case=False)]
    st.dataframe(view[["date", "home", "away", "home_score", "away_score", "margin", "pred_margin", "error"]]
                 .sort_values("date", ascending=False).round(dict.fromkeys(["pred_margin", "error"], 1)), width="stretch", hide_index=True)
