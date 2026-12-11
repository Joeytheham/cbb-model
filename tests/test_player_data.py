import gzip
import json

import pytest

import ingest.player_data as player_data
from ingest.player_data import fetch_player_games, inspect_player_games, read_player_games


def _write_log(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(rows, stream)


def test_read_cached_player_log_without_column_mapping(tmp_path):
    path = tmp_path / "player_games_2027.json.gz"
    _write_log(path, [["20261103", 12, "Alpha", "Beta"], ["20261104", 15, "Gamma", "Delta"]])

    rows = read_player_games(path)

    assert rows == [["20261103", 12, "Alpha", "Beta"], ["20261104", 15, "Gamma", "Delta"]]


def test_read_rejects_wrong_json_shape(tmp_path):
    path = tmp_path / "bad.json.gz"
    _write_log(path, {"not": "a row list"})
    with pytest.raises(RuntimeError, match="root must be a list"):
        read_player_games(path)


def test_inspect_summarizes_small_sample(tmp_path, capsys):
    path = tmp_path / "player_games_2027.json.gz"
    _write_log(path, [["20261103", 12], ["20261104", 15]])

    inspect_player_games(path, rows=1)

    out = capsys.readouterr().out
    assert "2 rows" in out
    assert "widths [2]" in out
    assert "row 0" in out


def test_fetch_reuses_cached_file(monkeypatch, tmp_path):
    monkeypatch.setattr(player_data, "RAW_DIR", tmp_path)
    dest = tmp_path / "player_games_2027.json.gz"
    _write_log(dest, [["cached"]])

    def should_not_open(*args, **kwargs):
        raise AssertionError("cached file should not be downloaded")

    monkeypatch.setattr(player_data.urllib.request, "urlopen", should_not_open)

    assert fetch_player_games(2027) == dest


def test_verified_columns_on_a_real_row():
    """First row of the real 2027 file (Liam McChesney, Manhattan at Kentucky, 2026-11-03), pinned so a
    layout change at Barttorvik fails loudly."""
    from ingest.player_data import PLAYER_COLS, to_frame
    row = [None] * 53
    for k, v in {0: '20261103', 5: 'Kentucky', 8: 10.7, 23: 1.0, 24: 1.0, 25: 0.0, 26: 1.0, 27: 0.0, 28: 0.0,
                 33: 2, 34: 0.0, 35: 0.0, 36: 0.0, 37: 1.0, 38: 0.0, 39: 1.0, 42: 3.0, 46: 'A', 47: 'Manhattan',
                 48: 'Liam McChesney', 50: 'Sr', 51: 71840, 52: 2027}.items():
        row[k] = v
    r = to_frame([row]).iloc[0]
    assert (r.team, r.opponent, r.venue, r.player, r.player_id, r.season) == ("Manhattan", "Kentucky", "A", "Liam McChesney", 71840, 2027)
    assert r.minutes == 10.7 and r.pts == 2 and 2 * (r.fg2m + r.fg3m) + r.fg3m + r.ftm == r.pts
    assert str(r.date.date()) == "2026-11-03" and len(PLAYER_COLS) == 23
