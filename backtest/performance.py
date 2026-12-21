"""Performance history for the app: how the model has done on games it predicted.

Every prediction here is walk-forward (backtest/walkforward.py): made from ratings built on earlier dates
only, by a model trained only on earlier seasons. So these are honest out-of-sample numbers.

Against-the-spread (ATS) results need a real pre-game line, which we only have for games the free logger
saw (data/live/, since 2026-12-11). That sample is tiny at first; the 95% CI says how little it proves.
"""
import numpy as np
import pandas as pd

from backtest.walkforward import BREAKEVEN, WIN_PAYOUT, wilson
from ingest.live_lines import pregame
from ingest.names import build_mapping
from models.baseline import shooting_fade

ET = "America/New_York"


def straight_up(p: pd.DataFrame) -> dict:
    """Did the model pick the winner? (Ties in prediction are skipped.)"""
    q = p[(p["pred_margin"] != 0) & (p["margin"] != 0)]
    w = int((np.sign(q["pred_margin"]) == np.sign(q["margin"])).sum())
    n = len(q)
    lo, hi = wilson(w, n)
    err = q["pred_margin"] - q["margin"]
    return dict(games=n, correct=w, wrong=n - w, pct=w / n if n else np.nan, lo=lo, hi=hi,
                mae=err.abs().mean(), rmse=float(np.sqrt((err ** 2).mean())) if n else np.nan,
                within_5=(err.abs() <= 5).mean(), within_10=(err.abs() <= 10).mean())


def by_season(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, g in p.groupby("season"):
        r = straight_up(g)
        rows.append({"season": f"{s - 1}-{str(s)[2:]}", "games": r["games"],
                     "winners picked": f"{r['correct']}-{r['wrong']}",
                     "win %": f"{r['pct']:.1%}", "95% CI": f"{r['lo']:.1%} to {r['hi']:.1%}",
                     "avg miss (pts)": round(r["mae"], 2), "within 10 pts": f"{r['within_10']:.0%}"})
    return pd.DataFrame(rows)


def logged_lines(snaps: pd.DataFrame, canon_teams, overrides: dict) -> pd.DataFrame:
    """Open (first) and close (last pre-game) median home spread for every game the logger saw."""
    s = pregame(snaps)
    s = s[(s["market"] == "spreads") & (s["outcome"] == s["home_team"])].dropna(subset=["point"])
    if s.empty:
        return pd.DataFrame(columns=["date", "home", "away", "open_spread", "close_spread", "n_snaps", "commence_time", "close_min_before_tip"])
    med = (s.groupby(["event_id", "commence_time", "home_team", "away_team", "snapshot_ts"])["point"]
           .median().reset_index().sort_values("snapshot_ts"))
    ev = (med.groupby(["event_id", "commence_time", "home_team", "away_team"])
          .agg(open_spread=("point", "first"), close_spread=("point", "last"), n_snaps=("point", "size"),
               close_ts=("snapshot_ts", "last"))
          .reset_index())
    ev["close_min_before_tip"] = (pd.to_datetime(ev["commence_time"]) - pd.to_datetime(ev["close_ts"])).dt.total_seconds() / 60
    mp = build_mapping(pd.concat([ev["home_team"], ev["away_team"]]).unique(), canon_teams, overrides)
    m = dict(zip(mp["odds_name"], mp["canonical"]))
    ev["home"], ev["away"] = ev["home_team"].map(m), ev["away_team"].map(m)
    ev["date"] = pd.to_datetime(ev["commence_time"]).dt.tz_localize("UTC").dt.tz_convert(ET).dt.date
    return ev.dropna(subset=["home", "away"])[["date", "home", "away", "open_spread", "close_spread", "n_snaps",
                                               "commence_time", "close_min_before_tip"]]


def join_lines(p: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Attach logged lines to predicted games (same ET date, both teams; flips sign if home/away differ)."""
    if lines.empty:
        return p.iloc[0:0].assign(open_spread=np.nan, close_spread=np.nan)
    q = p.copy()
    q["d"] = pd.to_datetime(q["date"]).dt.date
    a = lines.rename(columns={"date": "d"})
    same = q.merge(a, on=["d", "home", "away"])
    b = a.rename(columns={"home": "away", "away": "home"}).assign(
        open_spread=lambda x: -x["open_spread"], close_spread=lambda x: -x["close_spread"])
    flipped = q.merge(b, on=["d", "home", "away"])
    return pd.concat([same, flipped], ignore_index=True).drop(columns="d")


def ats(j: pd.DataFrame, min_edge: float = 0.0, max_edge: float = np.inf) -> dict:
    """Against the closing logged line at -110. Model bets the side its margin favors vs the line.
    Only games where the model differs from the line by min_edge <= |edge| < max_edge count."""
    j = j.dropna(subset=["close_spread", "margin"])
    mkt = -j["close_spread"]
    edge = j["pred_margin"] - mkt
    j = j[(edge.abs() >= max(min_edge, 1e-9)) & (edge.abs() < max_edge)]
    edge = edge.loc[j.index]
    diff = j["margin"] - (-j["close_spread"])  # >0: home covered
    win = np.where(edge > 0, diff > 0, diff < 0)
    push = (diff == 0).values
    w, pu = int(win.sum()), int(push.sum())
    l = len(j) - w - pu
    lo, hi = wilson(w, w + l)
    return dict(bets=len(j), w=w, l=l, push=pu, pct=w / (w + l) if w + l else np.nan, lo=lo, hi=hi,
                roi=(w * WIN_PAYOUT - l) / (w + l) if w + l else np.nan,
                model_mae=(j["pred_margin"] - j["margin"]).abs().mean(),
                market_mae=(mkt.loc[j.index] - j["margin"]).abs().mean())


def line_moves_toward_model(j: pd.DataFrame) -> dict:
    """Closing-line value proxy: did the line move from open to close toward the side the model liked
    at the open? Needs no final score. Games whose line did not move are left out."""
    j = j.dropna(subset=["open_spread", "close_spread"])
    edge_open = j["pred_margin"] - (-j["open_spread"])  # >0: model likes home vs the opening line
    move = (-j["close_spread"]) - (-j["open_spread"])  # >0: market moved toward home
    k = (move != 0) & (edge_open != 0)
    good = int((np.sign(move[k]) == np.sign(edge_open[k])).sum())
    n = int(k.sum())
    lo, hi = wilson(good, n)
    return dict(games=n, toward=good, pct=good / n if n else np.nan, lo=lo, hi=hi)


FRESH_CLOSE_MIN = 60  # a "close" older than this before tip-off is stale and is left out of CLV


def clv(j: pd.DataFrame, min_edge: float = 0.0, max_close_age: float = FRESH_CLOSE_MIN) -> dict:
    """Closing line value. The bet: the model's side at the FIRST logged line of the day, placed when the
    model differs from that line by at least min_edge. It beat the close if the last pre-game line ended up
    worse for that side (e.g. bet home -3, closed -4.5 = +1.5 points of CLV)."""
    j = j.dropna(subset=["open_spread", "close_spread", "pred_margin"])
    if "close_min_before_tip" in j:
        j = j[j["close_min_before_tip"] <= max_close_age]
    edge = j["pred_margin"] - (-j["open_spread"])  # >0: model likes home vs the opening line
    j, edge = j[edge.abs() >= max(min_edge, 1e-9)], edge[edge.abs() >= max(min_edge, 1e-9)]
    pts = np.where(edge > 0, j["open_spread"] - j["close_spread"], j["close_spread"] - j["open_spread"])
    beat, worse = int((pts > 0).sum()), int((pts < 0).sum())
    lo, hi = wilson(beat, beat + worse)
    return dict(bets=len(j), beat=beat, same=int((pts == 0).sum()), worse=worse,
                pct=beat / (beat + worse) if beat + worse else np.nan, lo=lo, hi=hi,
                avg_pts=float(pts.mean()) if len(j) else np.nan, points=pts)


FADE_START = pd.Timestamp("2026-12-21")  # shooting-fade rule found on Dec 11-19 games; live record starts here


def _record(side: np.ndarray, margin: pd.Series, line: pd.Series) -> dict:
    """W-L-push for betting `side` (+1 home, -1 away) at home spread `line`, -110."""
    d = side * (margin.to_numpy() + line.to_numpy())
    w, l, pu = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
    lo, hi = wilson(w, w + l)
    return dict(bets=len(d), w=w, l=l, push=pu, pct=w / (w + l) if w + l else np.nan, lo=lo, hi=hi,
                roi=(w * WIN_PAYOUT - l) / (w + l) if w + l else np.nan)


def fade_record(j: pd.DataFrame, start=FADE_START, end=None) -> tuple:
    """Shooting-fade plays (models.baseline.shooting_fade, judged at the first logged line) among finished games
    from `start` (before `end`). j needs a shoot_piece column. Returns (record at first line, record at close,
    plays table with fade side, line move toward the play)."""
    j = j.dropna(subset=["open_spread", "close_spread", "margin", "shoot_piece"])
    d = pd.to_datetime(j["date"])
    j = j[(d >= start) & ((d < end) if end is not None else True)].drop_duplicates(["date", "home", "away"])
    f = shooting_fade(j["shoot_piece"], j["pred_margin"] + j["open_spread"], j["open_spread"])
    k = j[f != 0].assign(fade=f[f != 0])
    k["moved"] = k["fade"] * (k["open_spread"] - k["close_spread"])
    return (_record(k["fade"].to_numpy(), k["margin"], k["open_spread"]),
            _record(k["fade"].to_numpy(), k["margin"], k["close_spread"]), k)


__all__ = ["fade_record", "FADE_START", "straight_up", "by_season", "logged_lines", "join_lines", "ats", "clv", "line_moves_toward_model", "BREAKEVEN"]
