"""Local Streamlit page for exploring the model.  Run:  streamlit run app.py

Everything runs on your computer from data/warehouse.duckdb (build it with
`python -m ingest.barttorvik load 2022 ... 2027`). No paid services are called.

Backtest tab: walk-forward predictions (trained only on earlier seasons).
Matchup tab: uses ratings as of today, i.e. after every game in the database. That is fine for
predicting future games but must never be used to judge past games (it contains their results).
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from backtest.walkforward import walk_forward
from features.boxscore import build_box_features
from features.ratings import build_features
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


def predict_matchup(games: pd.DataFrame, home: str, away: str, neutral: bool, model, cols) -> pd.Series:
    """Append an unplayed game dated the day after the last game; its features see every real game."""
    last = games.sort_values("date").iloc[-1]
    row = {c: np.nan for c in games.columns}
    row.update(game_id="whatif", season=last["season"], date=pd.to_datetime(last["date"]) + pd.Timedelta(days=1),
               home=home, away=away, neutral=neutral, home_score=0, away_score=0, poss=np.nan)
    f = featurize(pd.concat([games, pd.DataFrame([row])], ignore_index=True))
    r = f[f["game_id"] == "whatif"].iloc[0].copy()
    r["pred_margin"] = model.predict(pd.DataFrame([r[cols]]).astype(float))[0]
    return r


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

tab_match, tab_team, tab_bt = st.tabs(["Matchup", "Team ratings", "Backtest"])

latest_season = games["season"].max()
teams = sorted(set(games.loc[games["season"] == latest_season, "home"])
               | set(games.loc[games["season"] == latest_season, "away"]))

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
