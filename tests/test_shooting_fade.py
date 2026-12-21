import numpy as np
import pandas as pd

from models.baseline import make_model, shooting_fade, shooting_piece


def test_shooting_fade_rule():
    # piece favors home by 2, model 1.5 pts better for home than the first line, line 6: back home
    # same but edge on the other side, piece too small, or a huge mismatch: no spot; mirrored: back away
    f = shooting_fade([2.0, 2.0, 1.0, 2.0, -2.0], [1.5, -1.5, 3.0, 1.5, -1.2], [-6, -6, -6, -30, 4])
    assert f.tolist() == [1, 0, 0, 0, -1]


def test_shooting_piece_matches_coefficient():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"raw_margin": rng.normal(0, 10, 500), "efg_diff": rng.normal(0, 0.05, 500)})
    y = X["raw_margin"] - 20 * X["efg_diff"] + rng.normal(0, 0.01, 500)
    cols = ["raw_margin", "efg_diff"]
    m = make_model(alpha=1e-6).fit(X[cols], y)
    p = shooting_piece(m, cols, X)
    assert np.allclose(p, -20 * (X["efg_diff"] - X["efg_diff"].mean()), atol=0.05)
    assert np.all(shooting_piece(m, ["raw_margin"], X) == 0)
