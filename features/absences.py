"""Recent absences from Barttorvik player game logs (step 2c item 4, 2026-12-11).

The logs have NO row for a player who did not play, so "absent" = the player appeared for the team earlier
this season but has no row in some of the team's last games. After each logged team game i (season S),
using that game and the team's earlier games only:
  mpg_j   = player j's minutes per game in the games he played
  avail_j = share of the team's games so far that player j played in (what the ratings already "assume")
  pres_j  = share of the team's last K=3 games he played in
  abs     = sum_j mpg_j * (avail_j - pres_j) / 40   (starter-equivalents; + = missing more than usual,
                                                       - = players who had missed games are back)
Team-games with under MIN_TEAM_MINUTES logged minutes (0.12% of them: partial logs, which would make players
who did play look absent) are skipped; the next game then uses the team's last complete game.
A game on date d gets each team's value from its last logged game on a date STRICTLY before d.
Feature: abs_diff = abs_home - abs_away (0 for a team with no earlier logged game this season).

Out of sample (walk-forward, on top of FEATURES): select 2024-25 -0.0144 MAE (CI -0.024..-0.005),
confirm 2026-27 -0.0097 (CI -0.023..+0.005). All 9 variants tried (K 2/3/5 x min mpg 0/15/22) helped in both
periods (-0.006..-0.018); K=3, all players was the best on the select seasons. Small but consistent.

The app cannot see the (gitignored) logs, so the per-team table is saved to data/absences.csv:
  python -m features.absences build 2022 2023 ... 2027   # from cached logs (fetches missing ones)
  python -m features.absences refresh                    # re-download the newest season's logs, update it
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

K = 3
MIN_TEAM_MINUTES = 190  # a full game is 200 (5 x 40); rounding gives ~199-201
FEATURE = "abs_diff"
TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "absences.csv"


def team_absences(logs: pd.DataFrame, k: int = K) -> pd.DataFrame:
    """season, team, last_date, abs: the value valid for the team's NEXT game after last_date."""
    tot = logs.groupby(["season", "team", "date"])["minutes"].transform("sum")
    logs = logs[tot >= MIN_TEAM_MINUTES]
    out = []
    for (s, t), g in logs.groupby(["season", "team"]):
        m = g.pivot_table(index="date", columns="player_id", values="minutes", aggfunc="sum").fillna(0.0)
        M = m.values
        P = (M > 0).astype(float)
        cm, cp = M.cumsum(0), P.cumsum(0)
        n = np.arange(1, len(M) + 1)[:, None]
        mpg = np.divide(cm, cp, out=np.zeros_like(cm), where=cp > 0)
        pres = np.vstack([P[max(0, i - k + 1):i + 1].mean(0) for i in range(len(P))])
        out.append(pd.DataFrame({"season": s, "team": t, "last_date": m.index.values,
                                 "abs": np.round((mpg * (cp / n - pres)).sum(1) / 40, 4)}))
    if not out:
        return pd.DataFrame(columns=["season", "team", "last_date", "abs"])
    return pd.concat(out, ignore_index=True)


def add_absences(feat: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add abs_h, abs_a, abs_diff to any frame with season, date, home, away (row order kept)."""
    f = feat.drop(columns=[c for c in ("abs_h", "abs_a", FEATURE) if c in feat.columns]).reset_index(drop=True)
    tab = table.assign(last_date=pd.to_datetime(table["last_date"])).sort_values("last_date")
    left = pd.DataFrame({"_r": np.arange(len(f)), "_d": pd.to_datetime(f["date"]), "season": f["season"]})
    for side, col in (("h", "home"), ("a", "away")):
        j = pd.merge_asof(left.assign(team=f[col].values).sort_values("_d"), tab, left_on="_d",
                          right_on="last_date", by=["season", "team"], allow_exact_matches=False)
        f[f"abs_{side}"] = j.set_index("_r")["abs"].reindex(left["_r"]).fillna(0.0).values
    f[FEATURE] = f["abs_h"] - f["abs_a"]
    return f


def load_table(path: Path = TABLE_PATH):
    """The saved table, or None if it has not been built (callers then skip the feature)."""
    if not Path(path).exists():
        return None
    return pd.read_csv(path, parse_dates=["last_date"])


def update_table(seasons, refetch: bool = False, path: Path = TABLE_PATH) -> pd.DataFrame:
    """Rebuild the rows of `seasons` from the player logs (downloading missing ones) and save."""
    from features.players import load_logs
    from ingest.player_data import fetch_player_games

    for s in seasons:
        fetch_player_games(s, refetch=refetch)
    new = team_absences(load_logs(seasons))
    if new.empty:
        raise SystemExit("no player logs found: table not changed")
    old = load_table(path)
    if old is not None:
        new = pd.concat([old[~old["season"].isin(seasons)], new], ignore_index=True)
    new = new.sort_values(["season", "team", "last_date"])
    new["last_date"] = pd.to_datetime(new["last_date"]).dt.strftime("%Y-%m-%d")
    new.to_csv(path, index=False)
    print(f"wrote {len(new):,} rows to {path} (seasons {sorted(int(x) for x in new['season'].unique())})")
    return new


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "build":
        update_table([int(y) for y in sys.argv[2:]])
    elif len(sys.argv) == 2 and sys.argv[1] == "refresh":
        # newest season with a results file (a new season starts once ingest.barttorvik has its file)
        raw = TABLE_PATH.parent / "raw"
        update_table([max(int(p.stem.rsplit("_", 1)[1]) for p in raw.glob("super_sked_*.csv"))], refetch=True)
    else:
        print("usage: python -m features.absences build <year> [<year> ...]\n"
              "       python -m features.absences refresh")
