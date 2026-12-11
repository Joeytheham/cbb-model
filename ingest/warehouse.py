"""DuckDB storage.

Tables
  games           canonical results: game_id, season, date, home, away, neutral,
                  home_score, away_score, (closing_spread, source optional)
  odds_snapshots  every line we ever fetched, long format, one row per outcome
  fetch_log       one row per API request (so a re-run never pays twice)
  team_names      odds-provider team name -> canonical (results-source) name
  closing_lines   last pre-tip consensus line per event (derived)
  games_lines     games joined to closing lines (derived)
  bets            ledger: every recommendation/bet, its price, and where the line closed

Spread convention everywhere: HOME spread, -5.5 = home favored by 5.5.
All timestamps are naive UTC.
"""
from pathlib import Path

import duckdb
import pandas as pd

REQUIRED = ["game_id", "season", "date", "home", "away", "neutral", "home_score", "away_score"]

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS odds_snapshots (
        snapshot_ts TIMESTAMP, event_id VARCHAR, commence_time TIMESTAMP,
        home_team VARCHAR, away_team VARCHAR, book VARCHAR, market VARCHAR,
        outcome VARCHAR, price DOUBLE, point DOUBLE)""",
    """CREATE TABLE IF NOT EXISTS fetch_log (
        request_key VARCHAR PRIMARY KEY, requested_ts TIMESTAMP, markets VARCHAR,
        regions VARCHAR, credits_used DOUBLE, n_events INTEGER, fetched_at TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS team_names (
        odds_name VARCHAR PRIMARY KEY, canonical VARCHAR, match_type VARCHAR)""",
    """CREATE TABLE IF NOT EXISTS bets (
        bet_id VARCHAR PRIMARY KEY, placed_at TIMESTAMP, game_id VARCHAR, market VARCHAR,
        side VARCHAR, line DOUBLE, price INTEGER, stake DOUBLE, model_line DOUBLE,
        closing_line DOUBLE, result VARCHAR, profit DOUBLE, paper BOOLEAN)""",
]


def connect(db_path) -> duckdb.DuckDBPyConnection:
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    for stmt in SCHEMA:
        con.execute(stmt)
    return con


def write_table(db_path, name: str, df: pd.DataFrame) -> None:
    con = connect(db_path)
    con.register("tmp_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp_df")
    con.close()


def write_games(df: pd.DataFrame, db_path: str) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"games frame missing columns: {missing}")
    write_table(db_path, "games", df)


def read_table(db_path, name: str) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute(f"SELECT * FROM {name}").df()
    con.close()
    return df


def read_games(db_path: str, table: str = "games") -> pd.DataFrame:
    return read_table(db_path, table).sort_values(["date", "game_id"]).reset_index(drop=True)


def append_snapshots(con, df: pd.DataFrame) -> None:
    if df.empty:
        return
    con.register("snap_df", df)
    con.execute(
        "INSERT INTO odds_snapshots SELECT snapshot_ts, event_id, commence_time, home_team, "
        "away_team, book, market, outcome, price, point FROM snap_df"
    )
    con.unregister("snap_df")
