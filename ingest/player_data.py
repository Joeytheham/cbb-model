"""Barttorvik player game-log cache and inspection helpers.

The raw game-log file has no header and its column meanings are unverified.
This module intentionally does not guess or use any columns for features.
"""
import gzip
import io
import json
import sys
import urllib.request
from pathlib import Path


RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PLAYER_GAMES_URL = "https://barttorvik.com/{year}_all_advgames.json.gz"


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
