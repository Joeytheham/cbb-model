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
