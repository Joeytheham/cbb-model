"""Pins the verified super_sked layout using rows copied from the real 2026 file."""
import pandas as pd

from ingest.barttorvik import normalize_games


def _row(key, date, matchup, away, home, neutral, a_pts, h_pts, a_rank, h_rank):
    r = [None] * 55
    r[0], r[1], r[3], r[7], r[8], r[14] = key, date, matchup, neutral, away, home
    r[27], r[28], r[46], r[47] = a_pts, h_pts, a_rank, h_rank
    return r


def test_columns_and_d1_filter(tmp_path):
    rows = [
        _row("IdahoWashington St.11-3", "11/3/25", "x Idaho at y Washington St.", "Idaho", "Washington St.", 0, 83, 81, 200, 150),
        _row("ArizonaFlorida11-3", "11/3/25", "2 Arizona vs. 4 Florida", "Arizona", "Florida", 1, 93, 87, 2, 4),
        _row("PaineKennesaw St.11-3", "11/3/25", "0 Paine at 137 Kennesaw St.", "Paine", "Kennesaw St.", 0, 29, 105, 0, 137),
    ]
    p = tmp_path / "s.csv"
    pd.DataFrame(rows).to_csv(p, header=False, index=False)
    g = normalize_games(p, 2026)
    assert len(g) == 2  # non-D1 game dropped
    idaho = g[g.away == "Idaho"].iloc[0]
    assert (idaho.home, idaho.away_score, idaho.home_score, idaho.neutral) == ("Washington St.", 83, 81, False)
    assert g[g.away == "Arizona"].iloc[0].neutral
    assert str(idaho.date.date()) == "2025-11-03"
    assert len(normalize_games(p, 2026, d1_only=False)) == 3
