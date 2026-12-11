"""Local Streamlit page for exploring the model.  Run:  streamlit run app.py

Everything runs on your computer from data/warehouse.duckdb (build it with
`python -m ingest.barttorvik load 2022 ... 2027`). No paid services are called.

Backtest tab: walk-forward predictions (trained only on earlier seasons).
Matchup tab: uses ratings as of today, i.e. after every game in the database. That is fine for
predicting future games but must never be used to judge past games (it contains their results).
"""
import math
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from backtest.walkforward import walk_forward
from features.boxscore import build_box_features
from features.ratings import build_features
from ingest.live_lines import consensus, fetch_current, logged_snapshots, schedule, todays_games
from ingest.warehouse import read_games
from models.baseline import FEATURES, make_model

DB = "data/warehouse.duckdb"
st.set_page_config(page_title="CBB model", layout="wide")


@st.cache_data(show_spinner="Loading games...")
def load_games(db: str) -> pd.DataFrame:
    if not Path(db).exists():  # e.g. on Streamlit Community Cloud: build from the season files in data/raw
        from ingest.barttorvik import load_seasons
        years = sorted(int(p.stem.rsplit("_", 1)[1]) for p in Path("data/raw").glob("super_sked_*.csv"))
        load_seasons(years, db)
    try:
        return read_games(db, "games_lines")
    except Exception:
        return read_games(db)


def featurize(games: pd.DataFrame) -> pd.DataFrame:
    feat = build_features(games)
    if "poss" in games.columns:
        feat = feat.merge(build_box_features(games), on="game_id", how="left")
    return feat


@st.cache_data(show_spinner="Building leakage-safe features...")
def features_for(games: pd.DataFrame) -> pd.DataFrame:
    return featurize(games)


@st.cache_data(show_spinner="Running walk-forward backtest...")
def backtest(feat: pd.DataFrame) -> pd.DataFrame:
    return walk_forward(feat, features=[c for c in FEATURES if c in feat.columns])


@st.cache_resource(show_spinner="Training on all finished games...")
def full_model(feat: pd.DataFrame):
    cols = [c for c in FEATURES if c in feat.columns]
    train = feat[feat[["n_h", "n_a"]].min(axis=1) >= 3]
    return make_model().fit(train[cols], train["margin"]), cols


def predict_games(games: pd.DataFrame, matchups, model, cols, day=None) -> pd.DataFrame:
    """Append unplayed games (home, away, neutral) on `day` (default: the day after the last game).
    All of them share one date, so they see every real game before it and never each other."""
    last = games.sort_values("date").iloc[-1]
    when = pd.to_datetime(last["date"]) + pd.Timedelta(days=1)
    if day is not None:
        when = max(when, pd.Timestamp(day))
    rows = []
    for i, (home, away, neutral) in enumerate(matchups):
        row = {c: np.nan for c in games.columns}
        row.update(game_id=f"whatif-{i}", season=last["season"], date=when, home=home, away=away,
                   neutral=bool(neutral), home_score=0, away_score=0, poss=np.nan)
        rows.append(row)
    f = featurize(pd.concat([games, pd.DataFrame(rows)], ignore_index=True))
    f = f[f["game_id"].str.startswith("whatif-")].copy()
    f["order"] = f["game_id"].str.split("-").str[1].astype(int)
    f = f.sort_values("order").reset_index(drop=True)
    f["pred_margin"] = model.predict(f[cols].astype(float))
    return f


def predict_matchup(games, home, away, neutral, model, cols) -> pd.Series:
    return predict_cached(((home, away, bool(neutral)),), None).iloc[0]


@st.cache_data(show_spinner="Scoring games (rebuilding every rating up to today, can take ~30 s)...", max_entries=50)
def predict_cached(matchups: tuple, day):
    """Cached so moving a slider or switching tabs does not replay 30,000 games again."""
    model, cols = full_model(feat)
    return predict_games(games, list(matchups), model, cols, day)


def odds_key():
    try:
        k = st.secrets.get("ODDS_API_KEY")
    except Exception:  # no secrets file
        k = None
    return k or os.environ.get("ODDS_API_KEY")


@st.cache_data(ttl=900, show_spinner="Fetching live lines (1 Odds API credit)...")
def live_snapshot(_key: str, nonce: int):
    """Cached 15 min for everyone, so reloading the page does not spend credits."""
    return fetch_current(_key)


try:
    games = load_games(DB)
except Exception as e:
    st.error(f"Could not read {DB}: {e}\n\nBuild it first: `python -m ingest.barttorvik load 2022 2023 2024 2025 2026 2027`")
    st.stop()

feat = features_for(games)
preds = backtest(feat)
preds["error"] = preds["pred_margin"] - preds["margin"]
resid_sd = float(preds["error"].std())

st.title("College basketball margin model")
st.caption(f"{len(games):,} games, {games['date'].min():%Y-%m-%d} to {games['date'].max():%Y-%m-%d}. "
           "Margins are HOME minus AWAY points.")

tab_today, tab_match, tab_team, tab_bt = st.tabs(["Analyze today's matchups", "Matchup", "Team ratings", "Backtest"])

latest_season = games["season"].max()
teams = sorted(set(games.loc[games["season"] == latest_season, "home"])
               | set(games.loc[games["season"] == latest_season, "away"]))

with tab_today:
    st.subheader("Analyze today's matchups")
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    day = st.date_input("Date (Eastern)", today_et)
    key = odds_key()
    c1, c2 = st.columns([1, 3])
    if key:
        if c1.button("Fetch live lines"):
            st.session_state["live"] = live_snapshot(key, int(datetime.now().timestamp() // 900))
        c2.caption("Each fetch uses 1 Odds API credit (free plan: 500/month; the GitHub logger uses ~186). "
                   "Results are reused for 15 minutes.")
    else:
        c2.caption("No ODDS_API_KEY set, so this shows the newest lines the GitHub logger saved in data/live/. "
                   "Add the key in the app's Secrets to fetch live lines.")
    if "live" in st.session_state:
        snaps, left = st.session_state["live"]
        src = f"live fetch, credits left: {left:.0f}" if left is not None else "live fetch"
    else:
        snaps, src = logged_snapshots(), "logged lines in data/live/"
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
            min_diff = st.slider("Only show games where |difference| is at least", 0.0, 10.0, 0.0, 0.5)
            view = ok[ok["difference"].abs() >= min_diff].sort_values("difference", key=abs, ascending=False)
            out = pd.DataFrame({
                "tip (ET)": view["tip_et"].dt.strftime("%H:%M"),
                "matchup": view["away"] + " vs " + view["home"],
                "site": np.where(view["neutral"], "neutral", "home: " + view["home"]),
                "market spread (home)": view["mkt_home_spread"],
                "model spread (home)": view["model_spread"].round(1),
                "difference": view["difference"].round(1),
                "model leans": view["model_side"],
                "books": view["n_books"],
                "games played (home/away)": view["n_h"].astype(int).astype(str) + " / " + view["n_a"].astype(int).astype(str),
            })
            out.loc[~view["neutral"].values, "matchup"] = (view["away"] + " at " + view["home"])[~view["neutral"].values]
            out.loc[~view["sched_found"].values, "site"] = "home: " + view["home"] + " (not in schedule; assumed home)"
            st.dataframe(out, width="stretch", hide_index=True)
            st.caption("difference = model spread - market spread. Negative: model likes the home team more than "
                       "the market; positive: the away team. The model has NOT yet been tested against closing "
                       "lines (no historical odds loaded), so these differences are not proven betting edges. "
                       "Big differences are more often the model missing something (injuries, lineup news) than "
                       "the market being wrong.")
        if not bad.empty:
            st.warning("Could not match these odds-feed team names; add them to data/team_overrides.csv: "
                       + ", ".join(sorted(set(bad.loc[bad["home"].isna(), "odds_home"]) | set(bad.loc[bad["away"].isna(), "odds_away"]))))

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
        c.metric("Model spread (home)", f"{-m:+.1f}")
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
