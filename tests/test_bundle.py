import gzip
import pickle

from features import bundle


def test_data_key_changes_with_inputs(tmp_path):
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/raw/super_sked_2027.csv").write_text("a,b\n")
    k1 = bundle.data_key(tmp_path)
    assert k1 == bundle.data_key(tmp_path)
    (tmp_path / "data/raw/super_sked_2027.csv").write_text("a,c\n")
    assert bundle.data_key(tmp_path) != k1


def test_fetch_uses_bundle_only_when_key_matches(tmp_path):
    p = tmp_path / "b.pkl.gz"
    with gzip.open(p, "wb") as f:
        pickle.dump({"key": "abc", "games": 1}, f)
    assert bundle.fetch("abc", p.as_uri())["games"] == 1
    assert bundle.fetch("other", p.as_uri()) is None
    assert bundle.fetch("abc", (tmp_path / "missing.gz").as_uri()) is None
