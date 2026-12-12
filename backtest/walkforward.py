"""Walk-forward backtest: train on past seasons, predict the next one. Never shuffle.

Betting convention: closing_spread is the HOME spread (-5.5 = home favored by 5.5),
so the market's implied home margin is -closing_spread. Bets are placed at -110.
"""
import numpy as np
import pandas as pd

from models.baseline import FEATURES, make_model

WIN_PAYOUT = 100 / 110  # profit per 1 unit risked at -110
BREAKEVEN = 110 / 210   # 52.38%


def wilson(wins: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = wins / n
    d = 1 + z**2 / n
    c = p + z**2 / (2 * n)
    m = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return ((c - m) / d, (c + m) / d)


def walk_forward(feat: pd.DataFrame, min_train_seasons: int = 2, min_games: int = 5, alpha: float = 10.0,
                 features=None, target: str = "margin", make=None):
    """target: "margin" (pred_margin) or "total" (pred_total, home + away points, models/totals.py)."""
    features = list(features or FEATURES)
    make = make or make_model
    pred_col = f"pred_{target}"
    seasons = sorted(feat["season"].unique())
    parts = []
    for i in range(min_train_seasons, len(seasons)):
        test_s = seasons[i]
        train = feat[(feat["season"] < test_s) & (feat[["n_h", "n_a"]].min(axis=1) >= 3)]
        test = feat[(feat["season"] == test_s) & (feat[["n_h", "n_a"]].min(axis=1) >= min_games)].copy()
        if train.empty or test.empty:
            continue
        model = make(alpha).fit(train[features], train[target])
        test[pred_col] = model.predict(test[features])
        parts.append(test)
    if not parts:
        raise RuntimeError("Not enough seasons for walk-forward testing.")
    return pd.concat(parts, ignore_index=True)


def evaluate(preds: pd.DataFrame, thresholds=(0.0, 1.0, 2.0, 3.0, 4.0)) -> str:
    lines = []
    lines.append(f"Test games: {len(preds):,}  seasons: {sorted(preds['season'].unique())}")
    lines.append(f"Model MAE vs actual margin: {np.abs(preds['pred_margin'] - preds['margin']).mean():.2f}")
    has_mkt = "closing_spread" in preds and preds["closing_spread"].notna().any()
    if not has_mkt:
        lines.append("No closing lines in the data, so no betting evaluation is possible.")
        return "\n".join(lines)

    p = preds.dropna(subset=["closing_spread"]).copy()
    p["mkt_margin"] = -p["closing_spread"]
    lines.append(f"Market  MAE vs actual margin: {np.abs(p['mkt_margin'] - p['margin']).mean():.2f}")
    lines.append(f"(Model has to beat the market's MAE before any betting edge is plausible.)\n")
    lines.append(f"Break-even win rate at -110: {BREAKEVEN:.1%}")
    lines.append(f"{'edge>=':>6} {'bets':>6} {'W':>5} {'L':>5} {'push':>5} {'win%':>7} {'95% CI':>15} {'ROI':>8}")
    p["edge"] = p["pred_margin"] - p["mkt_margin"]
    for t in thresholds:
        b = p[p["edge"].abs() >= max(t, 1e-9)]
        side_home = b["edge"] > 0
        diff = b["margin"] - b["mkt_margin"]  # >0 means home covered
        win = np.where(side_home, diff > 0, diff < 0)
        push = diff == 0
        w, push_n = int(win.sum()), int(push.sum())
        n = len(b)
        l = n - w - push_n
        dec = w + l
        wr = w / dec if dec else np.nan
        lo, hi = wilson(w, dec)
        roi = (w * WIN_PAYOUT - l) / dec if dec else np.nan
        lines.append(f"{t:>6.1f} {n:>6} {w:>5} {l:>5} {push_n:>5} {wr:>7.1%} {lo:>7.1%}-{hi:<6.1%} {roi:>8.1%}")
    return "\n".join(lines)
