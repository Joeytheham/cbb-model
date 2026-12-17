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


def test_parse_box_real_row():
    """Real 2026 cell (N.C. Central at N.C. State, 66-114). team1 = away."""
    from ingest.barttorvik import BOX_COLUMNS, parse_box
    cell = ("['11/3/25', 200.0, 'North Carolina Central', 'N.C. State', 21.0, 48.0, 5.0, 18.0, 19.0, 28.0, 7.0, "
            "17.0, 24.0, 9.0, 8.0, 2.0, 18.0, 19.0, 66.0, 37.0, 64.0, 19.0, 40.0, 21.0, 30.0, 14.0, 26.0, 40.0, "
            "27.0, 13.0, 1.0, 9.0, 21.0, 114.0, 72.775, '', 'N.C. State', 'North Carolina Central']")
    v = dict(zip(BOX_COLUMNS, parse_box(cell, "North Carolina Central", "N.C. State", 66, 114)))
    assert v["a_pts"] == 66 and v["h_pts"] == 114 and v["a_fga"] == 48 and v["h_tpm"] == 19
    assert v["poss"] == 72.775 and v["minutes"] == 200
    import math
    assert math.isnan(parse_box(cell, "North Carolina Central", "N.C. State", 66, 113)[0])  # score mismatch
    assert math.isnan(parse_box(cell, "N.C. State", "North Carolina Central", 114, 66)[0])  # sides swapped


def _refresh_with(monkeypatch, tmp_path, old_rows, new_rows):
    """Run refresh(2027) with old_rows on disk and new_rows as the 'download'. Returns the file left on disk."""
    import pytest  # noqa: F401
    from ingest import barttorvik as b
    monkeypatch.setattr(b, "RAW_DIR", tmp_path)
    path = tmp_path / "super_sked_2027.csv"
    pd.DataFrame(old_rows).to_csv(path, header=False, index=False)

    def fake_fetch(kind, year):
        pd.DataFrame(new_rows).to_csv(path, header=False, index=False)
        return path
    monkeypatch.setattr(b, "fetch_raw", fake_fetch)
    try:
        b.refresh(2027)
    except SystemExit:
        pass
    return pd.read_csv(path, header=None)


def test_refresh_accepts_a_dropped_future_game(monkeypatch, tmp_path):
    # 2026-12-15: the source removed 3 unplayed games; the old "never fewer rows" check blocked all results
    played = [_row(f"k{i}", "12/1/26", "x", "A", "B", 0, 60, 70, 1, 2) for i in range(60)]
    future = [_row(f"f{i}", "2/1/27", "x", "A", "B", 0, None, None, 1, 2) for i in range(40)]
    scored_now = [_row("f0", "2/1/27", "x", "A", "B", 0, 55, 66, 1, 2)]
    out = _refresh_with(monkeypatch, tmp_path, played + future, played + scored_now + future[2:])
    assert len(out) == 99


def test_refresh_rejects_lost_results(monkeypatch, tmp_path):
    played = [_row(f"k{i}", "12/1/26", "x", "A", "B", 0, 60, 70, 1, 2) for i in range(60)]
    future = [_row(f"f{i}", "2/1/27", "x", "A", "B", 0, None, None, 1, 2) for i in range(40)]
    out = _refresh_with(monkeypatch, tmp_path, played + future, played[:-1] + future + future[:1])
    assert len(out) == 100  # old file kept
