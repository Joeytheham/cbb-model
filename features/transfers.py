"""Roster-based prior: what this season's players did LAST season, incl. incoming transfers (step 2c, 2026-12-11).

For a team's game on date d (season S), roster = players who played for the team in S on dates BEFORE d,
weighted by their minutes for the team so far (m_j). Each player is valued from season S-1 (any D1 team):
  old_j   = final pre-game net rating of the team he played most minutes for in S-1 (features.prior table);
            returning players get their own team's, transfers bring their old team's
  indiv_j = his S-1 Game Score per 40 minus his S-1 team's, shrunk by minutes: x * min / (min + 300)
  new_j   = 1 if he has no S-1 D1 minutes (freshman / from outside D1)
Team values (minutes-weighted; new players count as 0 in old/indiv):
  rost_old = sum m_j old_j / sum m_j,  rost_indiv = sum m_j indiv_j / sum m_j,  rost_new = sum m_j new_j / sum m_j
Features are home - away. Only verified columns (ingest/player_data.PLAYER_COLS) are used.

Out of sample (on top of FEATURES incl. abs_diff), old+new+indiv: select 2024-25 -0.056 MAE (CI -0.083..-0.033),
confirm 2026-27 -0.016 (CI -0.048..+0.019). By season: 2024 -0.056, 2025 -0.057, 2026 -0.020, 2027 (718 games,
all early) +0.016. Gains are largest in a team's first 10 games (-0.07..-0.15). old alone / old+new gained less.

Saved for the app (which cannot see the gitignored logs):
  data/player_priors.csv  season, player_id, old, indiv (from season-1; needs the warehouse for team ratings)
  data/rosters.csv        season, team, last_date, rost_*
  python -m features.transfers build 2022 ... 2027   # both files (run locally; once per new season too)
  python -m features.transfers refresh               # newest season's rosters from cached logs + priors
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ingest.player_data import RAW_DIR, read_player_games, to_frame

COLS = ["rost_old", "rost_indiv", "rost_new"]
FEATURES = [f"{c}_diff" for c in COLS]
SHRINK = 300.0
NEW_FILL = 0.24  # league-average newcomer minutes share (used only when a team has no earlier game)
DATA = Path(__file__).resolve().parent.parent / "data"
PRIORS_PATH, TABLE_PATH = DATA / "player_priors.csv", DATA / "rosters.csv"


def load_full_logs(seasons) -> pd.DataFrame:
    frames = []
    for s in seasons:
        p = RAW_DIR / f"player_games_{s}.json.gz"
        if p.exists():
            frames.append(to_frame(read_player_games(p)))
    df = pd.concat(frames, ignore_index=True)
    fgm, fga = df.fg2m + df.fg3m, df.fg2a + df.fg3a
    df["gs"] = (df.pts + 0.4 * fgm - 0.7 * fga - 0.4 * (df.fta - df.ftm) + 0.7 * df.oreb + 0.3 * df.dreb
                + df.stl + 0.7 * df.ast + 0.7 * df.blk - 0.4 * df.pf - df.tov)
    return df


def player_seasons(logs: pd.DataFrame, prior: pd.DataFrame) -> pd.DataFrame:
    """season (= S, the season the values are used in), player_id, old, indiv from season S-1."""
    pt = logs.groupby(["season", "player_id", "team"])[["minutes", "gs"]].sum().reset_index()
    team = pt.groupby(["season", "team"])[["minutes", "gs"]].sum()
    team_gs40 = (40 * team["gs"] / team["minutes"]).rename("team_gs40")
    pt = pt.join(team_gs40, on=["season", "team"])
    pt["rel"] = 40 * pt["gs"] / pt["minutes"].clip(lower=1) - pt["team_gs40"]
    main = pt.sort_values("minutes").groupby(["season", "player_id"]).last()  # team with most minutes
    tot = pt.groupby(["season", "player_id"])[["minutes"]].sum()
    rel = (pt["rel"] * pt["minutes"]).groupby([pt["season"], pt["player_id"]]).sum() / tot["minutes"].clip(lower=1)
    out = pd.DataFrame({"team": main["team"], "min": tot["minutes"],
                        "indiv": rel * tot["minutes"] / (tot["minutes"] + SHRINK)}).reset_index()
    out["season"] += 1  # used in the NEXT season
    # old team's final rating of season S-1 = features.prior table keyed to season S
    out = out.merge(prior.rename(columns={"prior": "old"}), on=["season", "team"], how="left")
    return out[["season", "player_id", "old", "indiv"]]


def roster_table(logs: pd.DataFrame, ps: pd.DataFrame) -> pd.DataFrame:
    """season, team, last_date, rost_*: values valid for the team's NEXT game after last_date."""
    val = ps.set_index(["season", "player_id"])
    out = []
    for (s, t), g in logs.groupby(["season", "team"]):
        m = g.pivot_table(index="date", columns="player_id", values="minutes", aggfunc="sum").fillna(0.0)
        cm = m.values.cumsum(0)
        idx = pd.MultiIndex.from_product([[s], m.columns])
        v = val.reindex(idx)
        known = v["indiv"].notna().values
        old = v["old"].fillna(0.0).values  # known player, old team unrated (no prior season loaded): 0 = average
        indiv = v["indiv"].fillna(0.0).values
        tot = cm.sum(1)
        out.append(pd.DataFrame({"season": s, "team": t, "last_date": m.index.values,
                                 "rost_old": cm @ (old * known) / tot,
                                 "rost_indiv": cm @ indiv / tot,
                                 "rost_new": cm @ (~known).astype(float) / tot}))
    return pd.concat(out, ignore_index=True)


def add_roster(feat: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add rost_*_h/_a and rost_*_diff (home - away), each side as of its last game STRICTLY before the date."""
    f = feat.drop(columns=[c for c in feat.columns if c.startswith("rost_")]).reset_index(drop=True)
    tab = table.assign(last_date=pd.to_datetime(table["last_date"])).sort_values("last_date")
    left = pd.DataFrame({"_r": np.arange(len(f)), "_d": pd.to_datetime(f["date"]), "season": f["season"]})
    for side, col in (("h", "home"), ("a", "away")):
        j = pd.merge_asof(left.assign(team=f[col].values).sort_values("_d"), tab, left_on="_d",
                          right_on="last_date", by=["season", "team"], allow_exact_matches=False)
        j = j.set_index("_r").reindex(left["_r"])
        for c in COLS:
            f[f"{c}_{side}"] = j[c].values
    for c in COLS:
        fill = NEW_FILL if c == "rost_new" else 0.0
        for side in ("h", "a"):
            f[f"{c}_{side}"] = f[f"{c}_{side}"].fillna(fill)
        f[f"{c}_diff"] = f[f"{c}_h"] - f[f"{c}_a"]
    return f


def load_table(path: Path = TABLE_PATH):
    """data/rosters.csv, or None if not built (callers then skip the features)."""
    return pd.read_csv(path, parse_dates=["last_date"]) if Path(path).exists() else None


def _save(df: pd.DataFrame, path: Path, seasons) -> None:
    if Path(path).exists():
        old = pd.read_csv(path)
        df = pd.concat([old[~old["season"].isin(seasons)], df], ignore_index=True)
    if "last_date" in df:
        df["last_date"] = pd.to_datetime(df["last_date"]).dt.strftime("%Y-%m-%d")
    df.sort_values(list(df.columns[:2])).round(4).to_csv(path, index=False)
    print(f"wrote {len(df):,} rows to {path}")


def build(seasons, db: str = "data/warehouse.duckdb") -> None:
    """Player priors (needs last-season team ratings from the warehouse) and roster tables for `seasons`."""
    from features.prior import prior_table
    from features.ratings import build_features
    from ingest.player_data import fetch_player_games
    from ingest.warehouse import read_games

    for s in [min(seasons) - 1] + list(seasons):
        fetch_player_games(s)
    logs = load_full_logs([min(seasons) - 1] + list(seasons))
    ps = player_seasons(logs, prior_table(build_features(read_games(db))))
    ps = ps[ps["season"].isin(seasons)]
    _save(ps, PRIORS_PATH, seasons)
    _save(roster_table(logs[logs["season"].isin(seasons)], ps), TABLE_PATH, seasons)


def refresh() -> None:
    """Newest season's roster table from its cached player logs (features.absences refresh downloads them)."""
    from ingest.player_data import fetch_player_games

    year = max(int(q.stem.rsplit("_", 1)[1]) for q in (DATA / "raw").glob("super_sked_*.csv"))
    ps = pd.read_csv(PRIORS_PATH)
    if not (ps["season"] == year).any():
        raise SystemExit(f"no player priors for {year}: run `python -m features.transfers build {year}` locally")
    fetch_player_games(year)
    _save(roster_table(load_full_logs([year]), ps[ps["season"] == year]), TABLE_PATH, [year])


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "build":
        build([int(y) for y in sys.argv[2:]])
    elif sys.argv[1:] == ["refresh"]:
        refresh()
    else:
        print("usage: python -m features.transfers build <year> [...]\n       python -m features.transfers refresh")
