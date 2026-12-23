"""Score unplayed games from the saved end-of-history ratings (no replay). Shared by app.py and the logger
(backtest/fade_log.py) so both make the same predictions."""
import pandas as pd

from features import transfers
from features.absences import add_absences, load_table
from features.boxscore import box_features_from_state
from features.conference import add_conference, conf_table
from features.prior import add_prior, prior_table
from features.ratings import features_from_state


def predict_new(feat: pd.DataFrame, st_r, st_b, matchups, model, cols, day=None) -> pd.DataFrame:
    """matchups = [(home, away, neutral)] all on `day` (default: the day after the last game). They share one
    date, so they never see each other."""
    last = feat.sort_values("date").iloc[-1]
    when = pd.to_datetime(last["date"]) + pd.Timedelta(days=1)
    if day is not None:
        when = max(when, pd.Timestamp(day).as_unit(when.unit))  # same unit, or later merges fail
    new = pd.DataFrame([dict(game_id=f"whatif-{i}", season=last["season"], date=when, home=h, away=a,
                             neutral=bool(nt)) for i, (h, a, nt) in enumerate(matchups)])
    f = features_from_state(st_r, new)
    if st_b is not None:
        f = f.merge(box_features_from_state(st_b, new), on="game_id", how="left")
    f = add_prior(f, prior_table(feat))
    if "abs_diff" in cols:
        f = add_absences(f, load_table())
    if "rost_old_diff" in cols:
        f = transfers.add_roster(f, transfers.load_table())
    if "conf_early_m" in cols:
        f = add_conference(f, conf_table(), played=feat)
    f["pred_margin"] = model.predict(f[cols].astype(float))
    return f.reset_index(drop=True)
