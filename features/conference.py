"""Early conference play adjustment (found 2026-12-22).

Walk-forward 2024-26: in a pair's first conference meeting (mostly January) the model over-rated the home team by
0.55-0.86 pts every season and overstated rating gaps (slope 0.82-1.00), because the ratings were built mostly on
non-conference mismatches. By the rematch it was accurate.

Conference per team and season comes from super_sked col 2, "AwayConf at HomeConf" / "AwayConf vs. HomeConf".
VERIFIED 2026-12-22 on 2024/2026/2027: parses on every row, "vs." exactly when col 7 (neutral) == 1, one conference per
team per season, present on unplayed rows too, and same conference <=> col 6 in {1, 2} (conference regular season /
tournament). "D2" = non-D1 opponent.

Features (both 0 outside conference games, fading as the two teams play conference games on EARLIER dates):
    early = conf_game * exp(-k / TAU), k = mean of the two teams' earlier conference games
    conf_early_hf = early * home_flag      (home edge in early conference play)
    conf_early_m  = early * raw_margin     (rating gap in early conference play)
Out of sample (on top of FEATURES): select 2024-25 -0.0088 MAE (CI -0.020..+0.002), confirm 2026-27 -0.0086
(CI -0.024..+0.006); better in all 4 seasons (2024 -0.008, 2025 -0.010, 2026 -0.010, 2027 -0.003); on the 2,405
early-conference games -0.043 (CI -0.091..+0.001); other games -0.003.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TAU = 6.0
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
COLS = ["conf_game", "kc_h", "kc_a", "conf_early_hf", "conf_early_m"]


def parse_confs(cells: pd.Series) -> pd.DataFrame:
    """super_sked col 2 -> away_conf, home_conf."""
    sp = cells.astype(str).str.extract(r"^(.*?) (?:at|vs\.?) (.*)$")
    return sp.rename(columns={0: "away_conf", 1: "home_conf"})


def conf_table(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """season, team, conf for every team in every cached super_sked file (played and unplayed rows)."""
    parts = []
    for f in sorted(Path(raw_dir).glob("super_sked_*.csv")):
        d = pd.read_csv(f, header=None, low_memory=False, usecols=[2, 8, 14])
        season = int(f.stem.rsplit("_", 1)[1])
        c = parse_confs(d[2])
        parts += [pd.DataFrame({"season": season, "team": d[8], "conf": c["away_conf"]}),
                  pd.DataFrame({"season": season, "team": d[14], "conf": c["home_conf"]})]
    if not parts:
        return pd.DataFrame(columns=["season", "team", "conf"])
    return pd.concat(parts).dropna().drop_duplicates(["season", "team"])


def _conf_game(f: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    t = table.set_index(["season", "team"])["conf"]
    ch = pd.Series(t.reindex(pd.MultiIndex.from_arrays([f["season"], f["home"]])).to_numpy(), index=f.index)
    ca = pd.Series(t.reindex(pd.MultiIndex.from_arrays([f["season"], f["away"]])).to_numpy(), index=f.index)
    return ((ch == ca) & ch.notna() & (ch != "D2")).astype(float)


def add_conference(f: pd.DataFrame, table: pd.DataFrame, played: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add COLS to f (season, date, home, away, home_flag, raw_margin). Earlier conference games are counted from
    `played` (finished games; default f itself), on dates STRICTLY before each row's date."""
    f = f.drop(columns=[c for c in COLS if c in f]).copy()
    played = f if played is None else played
    f["conf_game"] = _conf_game(f, table)
    pc = played[["season", "date", "home", "away"]].assign(cg=_conf_game(played, table))
    pc = pc[pc["cg"] > 0]
    t = pd.concat([pc[["season", "date", "home"]].rename(columns={"home": "team"}),
                   pc[["season", "date", "away"]].rename(columns={"away": "team"})])
    cnt = t.groupby(["season", "team", "date"]).size().groupby(level=[0, 1]).cumsum().rename("n").reset_index()
    cnt["date"] = pd.to_datetime(cnt["date"])
    for side, col in (("h", "home"), ("a", "away")):
        q = f[["season", col, "date"]].rename(columns={col: "team"}).assign(date=lambda x: pd.to_datetime(x["date"]))
        q["_i"] = np.arange(len(q))
        q = q.sort_values("date")
        m = pd.merge_asof(q, cnt.sort_values("date").astype({"date": q["date"].dtype}), on="date",
                          by=["season", "team"], allow_exact_matches=False)  # same-day games never count
        f[f"kc_{side}"] = m.sort_values("_i")["n"].fillna(0.0).to_numpy()
    early = f["conf_game"] * np.exp(-(f["kc_h"] + f["kc_a"]) / 2 / TAU)
    f["conf_early_hf"] = early * f["home_flag"]
    f["conf_early_m"] = early * f["raw_margin"]
    return f
