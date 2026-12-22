"""Run the baseline walk-forward backtest.

  python run_baseline.py --synthetic        # pipeline self-test on fake data (meaningless for profit)
  python run_baseline.py --db data/warehouse.duckdb   # real data, once ingested
  python run_baseline.py --ablate           # add box-score feature groups one at a time, report MAE
"""
import argparse

import numpy as np

from backtest.walkforward import evaluate, walk_forward
from features.absences import add_absences, load_table
from features.boxscore import GROUPS, build_box_features
from features import transfers
from features.conference import add_conference, conf_table
from features.prior import add_prior, prior_table
from features.ratings import build_features
from ingest.synthetic import add_synthetic_box, make_synthetic
from ingest.warehouse import read_games, write_games
from models.baseline import ABSENCE_FEATURES, BASE_FEATURES, FEATURES, PRIOR_FEATURES, ROSTER_FEATURES, CONF_FEATURES


def ablate(feat, select_seasons, confirm_seasons):
    """Greedy forward selection: keep a group only if it lowers MAE on select_seasons.
    confirm_seasons are reported but never used to decide, so they stay an honest check."""
    def mae(cols):
        p = walk_forward(feat, features=cols)
        err = (p["pred_margin"] - p["margin"]).abs()
        return err[p["season"].isin(select_seasons)].mean(), err[p["season"].isin(confirm_seasons)].mean()

    kept = list(BASE_FEATURES)
    best_sel, best_conf = mae(kept)
    print(f"select seasons {select_seasons}, confirm seasons {confirm_seasons}")
    print(f"{'step':<28}{'select MAE':>11}{'confirm MAE':>13}")
    print(f"{'baseline':<28}{best_sel:>11.3f}{best_conf:>13.3f}")
    for name, cols in list(GROUPS.items()) + [("prior", PRIOR_FEATURES), ("absences", ABSENCE_FEATURES), ("roster", ROSTER_FEATURES)]:
        if not all(c in feat.columns for c in cols):
            continue
        sel, conf = mae(kept + cols)
        keep = sel < best_sel
        print(f"{'+ ' + name:<28}{sel:>11.3f}{conf:>13.3f}  {'KEEP' if keep else 'drop'}")
        if keep:
            kept += cols
            best_sel, best_conf = sel, conf
    print(f"\nselected features: {kept}")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/warehouse.duckdb")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--ablate", action="store_true")
    a = ap.parse_args()

    if a.synthetic:
        db = "data/synthetic.duckdb"  # separate file so fake data never mixes with the real warehouse
        write_games(add_synthetic_box(make_synthetic()), db)
        print("*** SYNTHETIC DATA: this only tests the pipeline. Results say nothing about real profit. ***\n")
    else:
        db = a.db

    try:
        games = read_games(db, "games_lines")  # games joined to closing lines (python -m ingest.odds attach)
    except Exception:
        games = read_games(db)
    feat = build_features(games)
    features = BASE_FEATURES
    if "poss" in games.columns:
        feat = feat.merge(build_box_features(games), on="game_id", how="left")
        feat = add_prior(feat, prior_table(feat))
        features = FEATURES
        absences = load_table()
        if absences is None or a.synthetic:
            print("No data/absences.csv (python -m features.absences build ...): skipping abs_diff.\n")
            features = [c for c in FEATURES if c not in ABSENCE_FEATURES]
        else:
            feat = add_absences(feat, absences)
        rosters = transfers.load_table()
        if rosters is None or a.synthetic:
            print("No data/rosters.csv (python -m features.transfers build ...): skipping rost_*.\n")
            features = [c for c in features if c not in ROSTER_FEATURES]
        else:
            feat = transfers.add_roster(feat, rosters)
        if a.synthetic:
            features = [c for c in features if c not in CONF_FEATURES]
        else:
            feat = add_conference(feat, conf_table())
    else:
        print("No box-score columns: re-run `python -m ingest.barttorvik load ...`. Using base features.\n")

    if a.ablate:
        seasons = sorted(feat["season"].unique())[2:]  # walk-forward test seasons
        half = int(np.ceil(len(seasons) / 2))
        ablate(feat, seasons[:half], seasons[half:])
        return
    preds = walk_forward(feat, features=features)
    print(f"features: {features}")
    print(evaluate(preds))


if __name__ == "__main__":
    main()
