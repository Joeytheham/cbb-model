"""Barttorvik player game-log cache, inspection, and VERIFIED column names.

The raw file has no header. Only the columns in PLAYER_COLS are named; each was verified 2026-12-11:
- counting stats: summed over a team's players they equal our super_sked box score in 100% of
  team-games (2026: 11,484; 2027: 3,428). FGM = 2PM + 3PM and FGA = 2PA + 3PA also match 100%.
- oreb/dreb/tov: player-credited only. The box score adds team rebounds/turnovers, so the player sum
  is never higher than the box (100%) and equals it in ~20% (rebounds) / ~55% (turnovers) of games.
- minutes: team sum equals the game's minutes (200, +25 per OT) in 99.3-99.7% (rounding).
- team/opponent: 100% exact matches with our team names. venue: H/A/N.
- player_id: stable across seasons (98.2% same name for ids in 2026 and 2027; classes advance Fr->So etc.).
Every other column (rates such as usage/ORtg/BPM parts, col 49) is UNVERIFIED: do not use it.
"""
import gzip
import io
import json
import sys
import urllib.request
from pathlib import Path


RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PLAYER_GAMES_URL = "https://barttorvik.com/{year}_all_advgames.json.gz"

PLAYER_COLS = {
    "date": 0, "opponent": 5, "minutes": 8,
    "fg2m": 23, "fg2a": 24, "fg3m": 25, "fg3a": 26, "ftm": 27, "fta": 28, "pts": 33,
    "oreb": 34, "dreb": 35, "ast": 36, "tov": 37, "stl": 38, "blk": 39, "pf": 42,
    "venue": 46, "team": 47, "player": 48, "cls": 50, "player_id": 51, "season": 52,
}


def fetch_player_games(year: int, refetch: bool = False) -> Path:
    """Download and cache one season's player game-log gzip JSON."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / f"player_games_{year}.json.gz"
    if dest.exists() and not refetch:
        return dest

    url = PLAYER_GAMES_URL.format(year=year)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    backup = dest.with_suffix(".bak")
    if dest.exists():
        dest.replace(backup)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            content = resp.read()
        if not content.startswith(b"\x1f\x8b"):
            raise RuntimeError("player game-log response is not gzip data")
        with gzip.GzipFile(fileobj=io.BytesIO(content), mode="rb") as stream:
            parsed = json.loads(stream.read())
        if not isinstance(parsed, list) or not parsed:
            raise RuntimeError("player game-log JSON did not contain a non-empty list")
        dest.write_bytes(content)
        if backup.exists():
            backup.unlink()
    except Exception as exc:
        if backup.exists():
            backup.replace(dest)
        raise SystemExit(f"download failed, kept the cached file: {exc}")
    return dest


def read_player_games(path: Path) -> list:
    """Read a cached gzip JSON list, without interpreting row columns."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list):
        raise RuntimeError("player game-log JSON root must be a list")
    if rows and not isinstance(rows[0], list):
        raise RuntimeError("player game-log rows must be lists")
    return rows


def to_frame(rows: list):
    """Named DataFrame with only the verified columns (see PLAYER_COLS)."""
    import pandas as pd

    df = pd.DataFrame([[r[i] for i in PLAYER_COLS.values()] for r in rows], columns=list(PLAYER_COLS))
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df


def inspect_player_games(path: Path, rows: int = 5) -> None:
    """Print only a small, compact sample plus row/column counts."""
    data = read_player_games(path)
    widths = sorted({len(row) for row in data})
    print(f"{path}  ->  {len(data):,} rows; widths {widths}")
    for i, row in enumerate(data[:rows]):
        print(f"row {i}: {row}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] in ("fetch", "inspect"):
        year = int(sys.argv[2])
        refetch = "--refetch" in sys.argv
        path = fetch_player_games(year, refetch=refetch)
        if sys.argv[1] == "inspect":
            inspect_player_games(path)
        else:
            print(path)
    else:
        print("usage: python -m ingest.player_data fetch <year> [--refetch]\n"
              "       python -m ingest.player_data inspect <year>")
