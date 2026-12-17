"""Best-effort Barttorvik download + normalization into the canonical games table.

STATUS: super_sked COLMAP verified 2026-12-11 against the real 2026 file
(55 columns, no header). The file for year Y is the season ending in Y
(2026 = 2025-26). Checked: team1 (col 8) is the away side in every "A at B"
game; col 27/28 are team1/team2 points (verified on away wins); col 7 == 1
exactly when the matchup reads "vs." (neutral site); cols 46/47 hold the D1
ranks and are 0 for non-D1 teams, matching the "D2" conference label.

    python -m ingest.barttorvik inspect 2026
    python -m ingest.barttorvik load 2022 2023 2024 2025 2026 --db data/warehouse.duckdb

Also note: Barttorvik gives game RESULTS; it does not give betting lines.
Closing spreads must come from a separate odds source (the ingest/odds.py
step in the project plan) and be joined on date + teams.
"""
import ast
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Candidate endpoints (unverified).
URLS = {
    "super_sked": "https://barttorvik.com/{year}_super_sked.csv",
    "team_results": "https://barttorvik.com/{year}_team_results.csv",
}

# canonical column -> integer position in the raw super_sked file (verified, see docstring).
# For neutral-site games "home" is simply team2; build_features gives it no home edge.
COLMAP = {
    "key": 0,
    "date": 1,
    "away": 8,
    "home": 14,
    "neutral": 7,
    "away_score": 27,
    "home_score": 28,
    "away_rank": 46,
    "home_rank": 47,
}


BOX_COL = 50  # Python-literal list, layout documented in CLAUDE.md ("Box scores")
BOX_STATS = ["fgm", "fga", "tpm", "tpa", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"]
BOX_COLUMNS = [f"{side}_{s}" for side in ("a", "h") for s in BOX_STATS] + ["poss", "minutes"]


def parse_box(cell, away: str, home: str, away_score, home_score) -> list:
    """One raw box-score cell -> values for BOX_COLUMNS (a_* = away = team1). NaNs if unusable.

    Unusable: missing/unparseable, team names that don't match the game row, or points that don't
    reconcile (2*FGM + 3PM + FTM == PTS == final score). ~0.2% of D1 games fail that check.
    """
    nan = [float("nan")] * len(BOX_COLUMNS)
    if not isinstance(cell, str) or not cell.startswith("["):
        return nan
    try:
        b = ast.literal_eval(cell)
        if len(b) < 35 or b[2] != away or b[3] != home:
            return nan
        a_vals = [float(v) for v in b[4:19]]
        h_vals = [float(v) for v in b[19:34]]
        poss, minutes = float(b[34]), float(b[1])
    except (ValueError, SyntaxError, TypeError):
        return nan
    for vals, score in ((a_vals, away_score), (h_vals, home_score)):
        fgm, tpm, ftm, pts = vals[0], vals[2], vals[4], vals[14]
        if not (2 * fgm + tpm + ftm == pts == score):
            return nan
    if not (poss > 0 and minutes > 0):
        return nan
    return a_vals + h_vals + [poss, minutes]


def fetch_raw(kind: str, year: int) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url = URLS[kind].format(year=year)
    dest = RAW_DIR / f"{kind}_{year}.csv"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def inspect_raw(path: Path, rows: int = 5) -> None:
    df = pd.read_csv(path, header=None, nrows=rows)
    print(f"{path}  ->  {df.shape[1]} columns")
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(df)


def normalize_games(path: Path, season: int, colmap: dict = None, d1_only: bool = True,
                    box: bool = True) -> pd.DataFrame:
    colmap = colmap or COLMAP
    unset = [k for k, v in colmap.items() if v is None]
    if unset:
        raise RuntimeError(
            f"COLMAP not filled in for {unset}. Run inspect first and map the real columns."
        )
    raw = pd.read_csv(path, header=None)
    pick = lambda key: raw[colmap[key]] if isinstance(colmap[key], int) else raw[colmap[key]]
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(pick("date"), format="%m/%d/%y"),
            "home": pick("home").astype(str),
            "away": pick("away").astype(str),
            "neutral": pick("neutral").astype(bool),
            "home_score": pd.to_numeric(pick("home_score")),
            "away_score": pd.to_numeric(pick("away_score")),
        }
    )
    if d1_only:  # non-D1 opponents have rank 0; their 70-point blowouts distort ratings
        d1 = (pd.to_numeric(pick("away_rank")) > 0) & (pd.to_numeric(pick("home_rank")) > 0)
        df = df[d1.values]
    if box and BOX_COL in raw.columns:
        boxes = [parse_box(c, a, h, as_, hs) for c, a, h, as_, hs in zip(
            raw.loc[df.index, BOX_COL], df["away"], df["home"], df["away_score"], df["home_score"])]
        df = pd.concat([df, pd.DataFrame(boxes, index=df.index, columns=BOX_COLUMNS)], axis=1)
    df = df.dropna(subset=["home_score", "away_score"]).copy()  # unplayed games have no score
    df["season"] = season
    df["closing_spread"] = float("nan")  # join from an odds source later
    df["source"] = "barttorvik"
    df["game_id"] = [f"{season}-{i:06d}" for i in range(len(df))]
    return df.sort_values(["date", "home"]).reset_index(drop=True)


def load_seasons(years, db_path, refetch=False) -> pd.DataFrame:
    from ingest.warehouse import write_games

    frames = []
    for y in years:
        path = RAW_DIR / f"super_sked_{y}.csv"
        if refetch or not path.exists():
            path = fetch_raw("super_sked", y)
        g = normalize_games(path, y)
        print(f"{y}: {len(g):,} D1 games  {g['date'].min().date()} .. {g['date'].max().date()}  "
              f"neutral {g['neutral'].mean():.1%}  box scores {g['poss'].notna().mean():.1%}")
        frames.append(g)
    games = pd.concat(frames, ignore_index=True)
    write_games(games, db_path)
    print(f"wrote {len(games):,} games to {db_path}")
    return games


def current_season(today=None) -> int:
    """Season year as Barttorvik names it: 2026-27 -> 2027 (new season from August)."""
    today = today or pd.Timestamp.now(tz="America/New_York")
    return today.year + 1 if today.month >= 8 else today.year


def refresh(year: int) -> None:
    """Re-download one season's super_sked, keeping the old file unless the new one looks sane
    (same column count, no fewer games with scores, and at most a few rows fewer: the source sometimes drops
    a cancelled future game). Used by the daily GitHub Action."""
    path = RAW_DIR / f"super_sked_{year}.csv"
    old = pd.read_csv(path, header=None) if path.exists() else None
    backup = path.with_suffix(".bak")
    if path.exists():
        path.replace(backup)
    try:
        new = pd.read_csv(fetch_raw("super_sked", year), header=None)
        played = pd.to_numeric(new[COLMAP["home_score"]], errors="coerce").notna().sum()
        if old is not None:
            old_played = pd.to_numeric(old[COLMAP["home_score"]], errors="coerce").notna().sum()
            if new.shape[1] != old.shape[1] or played < old_played or len(new) < 0.98 * len(old):
                raise RuntimeError(f"new file looks wrong: {new.shape} ({played} scored) vs old {old.shape} "
                                   f"({old_played} scored)")
        print(f"refreshed {path}: {len(new):,} rows, {played:,} with scores")
        backup.unlink(missing_ok=True)
    except Exception as e:
        if backup.exists():
            backup.replace(path)
        raise SystemExit(f"refresh failed, kept the old file: {e}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "refresh":
        refresh(int(sys.argv[2]) if len(sys.argv) >= 3 else current_season())
        sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == "inspect":
        year = int(sys.argv[2])
        inspect_raw(fetch_raw("super_sked", year))
    elif len(sys.argv) >= 3 and sys.argv[1] == "load":
        args = sys.argv[2:]
        db = "data/warehouse.duckdb"
        if "--db" in args:
            i = args.index("--db")
            db = args[i + 1]
            args = args[:i] + args[i + 2:]
        refetch = "--refetch" in args  # past seasons are cached in data/raw; current season needs refetch
        load_seasons([int(a) for a in args if a != "--refetch"], db, refetch)
    else:
        print("usage: python -m ingest.barttorvik inspect <year>\n"
              "       python -m ingest.barttorvik load <year> [<year> ...] [--db PATH] [--refetch]")
