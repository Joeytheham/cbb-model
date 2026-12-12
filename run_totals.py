"""Walk-forward backtest of the full-game totals model (over/unders).

  python run_totals.py            # MAE vs actual totals (and vs closing totals once they exist)
  python run_totals.py --ablate   # add box-score total groups one at a time
No historical totals lines yet: this judges accuracy, not betting edge.
"""
import argparse

import numpy as np

from backtest.walkforward import walk_forward
from features.boxscore import TOTAL_GROUPS, build_box_features
from features.ratings import build_features
from ingest.warehouse import read_games
from models.totals import TOTAL_BASE, TOTAL_FEATURES, make_totals_model


def boot_ci(d, n=2000, seed=0):
    """95% CI of the mean of per-game error differences (paired bootstrap)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def run(feat, cols):
    p = walk_forward(feat, features=cols, target="total", make=make_totals_model)
    return p, (p["pred_total"] - p["total"]).abs()


def ablate(feat, sel, conf):
    kept = list(TOTAL_BASE)
    _, best = run(feat, kept)
    s, c = [best[_p["season"].isin(x)] for _p in [run(feat, kept)[0]] for x in (sel, conf)]
    print(f"select {sel}, confirm {conf}")
    print(f"{'step':<22}{'select MAE':>11}{'confirm MAE':>13}   select dMAE CI / confirm dMAE CI")
    print(f"{'base':<22}{s.mean():>11.3f}{c.mean():>13.3f}")
    for name, cols in TOTAL_GROUPS.items():
        p, err = run(feat, kept + cols)
        ms, mc = p["season"].isin(sel), p["season"].isin(conf)
        d = err - best
        keep = d[ms].mean() < 0
        lo1, hi1 = boot_ci(d[ms]); lo2, hi2 = boot_ci(d[mc])
        print(f"{'+ ' + name:<22}{err[ms].mean():>11.3f}{err[mc].mean():>13.3f}   "
              f"{d[ms].mean():+.3f} ({lo1:+.3f}..{hi1:+.3f}) / {d[mc].mean():+.3f} ({lo2:+.3f}..{hi2:+.3f})  "
              f"{'KEEP' if keep else 'drop'}")
        if keep:
            kept += cols
            best = err
    print(f"\nselected: {kept}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/warehouse.duckdb")
    ap.add_argument("--ablate", action="store_true")
    a = ap.parse_args()
    games = read_games(a.db)
    feat = build_features(games).merge(build_box_features(games), on="game_id", how="left")
    if a.ablate:
        seasons = sorted(feat["season"].unique())[2:]
        half = int(np.ceil(len(seasons) / 2))
        return ablate(feat, seasons[:half], seasons[half:])
    p, err = run(feat, TOTAL_FEATURES)
    naive = (p.groupby("season")["total"].transform("mean") - p["total"]).abs()  # hindsight season mean
    print(f"features: {TOTAL_FEATURES}")
    print(f"Test games: {len(p):,}  seasons: {sorted(p['season'].unique())}")
    print(f"Totals model MAE vs actual total: {err.mean():.2f}")
    print(f"Season-average total (hindsight) MAE: {naive.mean():.2f}")
    print(p.assign(err=err).groupby("season")["err"].agg(["count", "mean"]).round(2).to_string())
    if "closing_total" in p and p["closing_total"].notna().any():
        q = p.dropna(subset=["closing_total"])
        print(f"Market MAE: {(q['closing_total'] - q['total']).abs().mean():.2f} on {len(q):,} games")
    else:
        print("No closing totals yet: accuracy only, no betting evaluation.")


if __name__ == "__main__":
    main()
