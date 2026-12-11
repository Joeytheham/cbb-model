"""Roster continuity from Barttorvik player game logs (step 2c).

For a team's game on date d in season S:
  roster  = players who have appeared for the team in season S on dates BEFORE d (never the same day)
  cont    = share of the team's season S-1 minutes played by players in that roster (0..1)
Before a team's first game nothing is known, so cont = NaN (filled with the league mean later).

Why it can help: our ratings carry 60% of last season's rating into the new one for EVERY team. A team that
brings back 85% of its minutes should keep more of it; a team rebuilt through the transfer portal less.
The model gets that as an interaction with the team's end-of-last-season rating, weighted toward early games.
Only verified columns (ingest/player_data.PLAYER_COLS) are used.

RESULT 2026-12-11: NOT USED BY THE MODEL. Out of sample, continuity on top of features/prior.py changed MAE by
-0.0065 (2024-25, CI -0.0135..+0.0004) and -0.0019 (2026-27, CI -0.0117..+0.0078): no measurable gain.
Kept for later experiments (e.g. incoming-transfer production).
"""
import numpy as np
import pandas as pd

from ingest.player_data import RAW_DIR, read_player_games, to_frame

GROUPS = {
    "continuity": ["cont_prior_diff", "cont_diff_early"],
}


def load_logs(seasons) -> pd.DataFrame:
    frames = []
    for s in seasons:
        path = RAW_DIR / f"player_games_{s}.json.gz"
        if path.exists():
            frames.append(to_frame(read_player_games(path))[["date", "season", "team", "player_id", "minutes"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["date", "season", "team", "player_id", "minutes"])


def continuity(logs: pd.DataFrame) -> pd.DataFrame:
    """One row per (season, team, date) the team played: cont as of the START of that date."""
    prior = logs.assign(season=logs["season"] + 1).groupby(["season", "team", "player_id"])["minutes"].sum()
    prior_tot = prior.groupby(["season", "team"]).sum()
    out = []
    for (s, t), g in logs.groupby(["season", "team"]):
        if (s, t) not in prior_tot.index or prior_tot[(s, t)] <= 0:
            continue
        pm = prior.loc[(s, t)] if (s, t) in prior.index.droplevel(2) else pd.Series(dtype=float)
        first_seen = g.groupby("player_id")["date"].min()
        for d in sorted(g["date"].unique()):
            seen = first_seen.index[first_seen < d]  # strictly earlier dates only
            out.append((s, t, d, pm.reindex(seen).fillna(0).sum() / prior_tot[(s, t)] if len(seen) else np.nan))
    return pd.DataFrame(out, columns=["season", "team", "date", "cont"])


def add_player_features(feat: pd.DataFrame, cont: pd.DataFrame, tau: float = 8.0) -> pd.DataFrame:
    """Join continuity to games and build the model features. Needs feat from build_features
    (n_h, n_a, off_*, def_*) plus prior-season end ratings computed here from feat itself."""
    f = feat.copy()
    f["date"] = pd.to_datetime(f["date"])
    c = cont.assign(date=pd.to_datetime(cont["date"]))
    for side, col in (("h", "home"), ("a", "away")):
        f = f.merge(c.rename(columns={"team": col, "cont": f"cont_{side}"}), on=["season", col, "date"], how="left")
    mean = c["cont"].mean()
    for side in ("h", "a"):
        f[f"cont_{side}"] = f[f"cont_{side}"].fillna(mean)
    # each team's last known net rating of the previous season (pre-game value of its final game: leakage-safe)
    t = pd.concat([f[["season", "date", "home"]].assign(team=f["home"], net=f["off_h"] - f["def_h"]),
                   f[["season", "date", "away"]].assign(team=f["away"], net=f["off_a"] - f["def_a"])])
    last = t.sort_values("date").groupby(["season", "team"])["net"].last().reset_index()
    last["season"] += 1
    for side, col in (("h", "home"), ("a", "away")):
        f = f.merge(last.rename(columns={"team": col, "net": f"prior_{side}"}), on=["season", col], how="left")
        f[f"prior_{side}"] = f[f"prior_{side}"].fillna(0.0)
    eh, ea = np.exp(-f["n_h"] / tau), np.exp(-f["n_a"] / tau)
    f["cont_prior_diff"] = eh * (f["cont_h"] - mean) * f["prior_h"] - ea * (f["cont_a"] - mean) * f["prior_a"]
    f["cont_diff_early"] = eh * (f["cont_h"] - mean) - ea * (f["cont_a"] - mean)
    return f
