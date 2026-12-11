"""Run the baseline walk-forward backtest.

  python run_baseline.py --synthetic        # pipeline self-test on fake data (meaningless for profit)
  python run_baseline.py --db data/warehouse.duckdb   # real data once ingested
"""
import argparse

from backtest.walkforward import evaluate, walk_forward
from features.ratings import build_features
from ingest.synthetic import make_synthetic
from ingest.warehouse import read_games, write_games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/warehouse.duckdb")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    if a.synthetic:
        db = "data/synthetic.duckdb"  # separate file so fake data never mixes with the real warehouse
        write_games(make_synthetic(), db)
        print("*** SYNTHETIC DATA: this only tests the pipeline. Results say nothing about real profit. ***\n")
    else:
        db = a.db

    try:
        games = read_games(db, "games_lines")  # games joined to closing spreads (python -m ingest.odds attach)
    except Exception:
        games = read_games(db)
    feat = build_features(games)
    preds = walk_forward(feat)
    print(evaluate(preds))


if __name__ == "__main__":
    main()
