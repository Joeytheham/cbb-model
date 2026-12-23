"""Frozen shooting-fade plays (data/fade_plays.csv), so later model changes cannot rewrite the live record.

The logger (log-lines.yml) runs `python -m backtest.fade_log record --bundle <file>` on every run, after the new
lines and results are in. For each game that has not started yet it checks the flag exactly as the Spreads tab does
(full model on all finished games, judged at the game's FIRST logged line). A flagged game is appended once and never
changed or removed. line_at_flag = the consensus line when it was recorded (what you could still bet then).
Rows with source=backfill were copied from what the app showed on 2026-12-21/22, before this log existed.
"""
import argparse
import gzip
import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parent.parent / "data" / "fade_plays.csv"
COLUMNS = ["date", "home", "away", "neutral", "event_id", "first_line", "line_at_flag", "model_spread", "piece",
           "fade", "flagged_at", "source"]
ET = ZoneInfo("America/New_York")


def load(path: Path = PATH) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    p = pd.read_csv(path)
    p["date"] = pd.to_datetime(p["date"]).dt.date
    return p


def new_plays(feat, st_r, st_b, snaps, sched, overrides, now=None) -> pd.DataFrame:
    """Flagged, not-yet-started games in the logged lines (today and tomorrow, ET)."""
    from ingest.live_lines import consensus, open_lines, todays_games
    from models.baseline import FEATURES, make_model, shooting_fade, shooting_piece
    from models.predict import predict_new
    now = now or datetime.now(timezone.utc)
    cols = [c for c in FEATURES if c in feat.columns]
    train = feat[feat[["n_h", "n_a"]].min(axis=1) >= 3]
    model = make_model().fit(train[cols], train["margin"])  # same as the app's full_model
    lines = consensus(snaps)
    teams = sorted(set(feat["home"]) | set(feat["away"]))
    out = []
    for day in {now.astimezone(ET).date(), (now + timedelta(days=1)).astimezone(ET).date()}:
        g = todays_games(lines, day, teams, overrides, sched) if not lines.empty else pd.DataFrame()
        if g.empty:
            continue
        g = g.dropna(subset=["home", "away"])
        g = g[g["tip_et"] > pd.Timestamp(now).tz_convert(ET)].reset_index(drop=True)  # not started yet
        if g.empty:
            continue
        p = predict_new(feat, st_r, st_b, list(zip(g["home"], g["away"], g["neutral"].astype(bool))), model, cols, day)
        first = open_lines(snaps, g).fillna(g["mkt_home_spread"]).to_numpy()
        piece = shooting_piece(model, cols, p)
        fade = shooting_fade(piece, p["pred_margin"].to_numpy() + first, first)
        k = fade != 0
        out.append(pd.DataFrame({
            "date": day, "home": g["home"][k].values, "away": g["away"][k].values,
            "neutral": g["neutral"][k].astype(bool).values, "event_id": g["event_id"][k].values,
            "first_line": first[k], "line_at_flag": g["mkt_home_spread"][k].values,
            "model_spread": -p["pred_margin"].to_numpy()[k], "piece": piece[k], "fade": fade[k],
            "flagged_at": now.strftime("%Y-%m-%d %H:%M"), "source": "logger"}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COLUMNS)


def append(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Add plays not already logged (same date and teams). Existing rows are never changed."""
    seen = set(zip(old["date"], old["home"], old["away"]))
    new = new[[(d, h, a) not in seen for d, h, a in zip(new["date"], new["home"], new["away"])]]
    return pd.concat([old, new], ignore_index=True)[COLUMNS] if len(new) else old


def grade(plays: pd.DataFrame, games: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Plays with margin (games) and last pre-game line (performance.logged_lines). Adds result columns:
    win_first (at the first line), win_flag (at line_at_flag), close_spread, moved (toward the play, pts)."""
    if plays.empty:
        return plays.assign(margin=[], close_spread=[], win_first=[], win_flag=[], moved=[])
    g = games.assign(date=pd.to_datetime(games["date"]).dt.date,
                     margin=games["home_score"] - games["away_score"])[["date", "home", "away", "margin"]]
    q = plays.merge(g.dropna(subset=["margin"]), on=["date", "home", "away"], how="left")  # pending: NaN margin
    if not lines.empty:
        q = q.merge(lines[["date", "home", "away", "close_spread"]], on=["date", "home", "away"], how="left")
    else:
        q["close_spread"] = np.nan
    q["close_spread"] = q["close_spread"].fillna(q["line_at_flag"])
    s = q["fade"]
    q["win_first"] = np.sign(s * (q["margin"] + q["first_line"]))
    q["win_flag"] = np.sign(s * (q["margin"] + q["line_at_flag"]))
    q["win_close"] = np.sign(s * (q["margin"] + q["close_spread"]))
    q["moved"] = s * (q["first_line"] - q["close_spread"])
    return q


def record(bundle: str | None) -> None:
    from features.bundle import data_key, fetch
    from ingest.live_lines import logged_snapshots, schedule
    if bundle and Path(bundle).exists():
        with gzip.open(bundle, "rb") as f:
            b = pickle.load(f)
    else:
        b = fetch(data_key())
    if b is None:
        print("fade_log: no app bundle matching the current data; nothing recorded")
        return
    ov = Path("data/team_overrides.csv")
    o = pd.read_csv(ov) if ov.exists() else None
    overrides = dict(zip(o["odds_name"], o["canonical"])) if o is not None else {}
    new = new_plays(b["feat"], b["st_r"], b["st_b"], logged_snapshots(), schedule(), overrides)
    old = load()
    allp = append(old, new)
    if len(allp) > len(old):
        allp.to_csv(PATH, index=False)
    print(f"fade_log: {len(new)} flagged now, {len(allp) - len(old)} new, {len(allp)} logged in total")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["record"])
    ap.add_argument("--bundle", default=None)
    a = ap.parse_args()
    record(a.bundle)
