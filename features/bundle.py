"""Prebuilt app data: games + features for every played game + end-of-history ratings, in one file.

Building the ratings replays ~30,000 games (~45 s of CPU). Streamlit Community Cloud gives the app a small, throttled
CPU, so doing that on every app start (and after every results refresh) left the page stuck on "Building
leakage-safe ratings...". The GitHub logger builds this file instead and uploads it as a release asset; the app
downloads it and only rebuilds itself when the file does not match its data.

    python -m features.bundle build data/app_bundle.pkl.gz     # what the logger runs
    python -m features.bundle key                               # the data key of the files on disk

The key is a hash of every input file and of the feature code, so a bundle built from other data or other code
is never used (the app then builds locally, as before). The key also holds the pandas/numpy versions, so the
logger installs requirements.txt like Streamlit Cloud does.
"""
import gzip
import hashlib
import io
import os
import pickle
import sys
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

BUNDLE_URL = os.environ.get(
    "APP_BUNDLE_URL", "https://github.com/Joeytheham/cbb-model/releases/download/app-cache/app_bundle.pkl.gz")
_ROOT = Path(__file__).resolve().parent.parent
_CODE = ["features/ratings.py", "features/boxscore.py", "features/prior.py", "features/absences.py",
         "features/transfers.py", "features/conference.py", "features/bundle.py", "ingest/barttorvik.py", "ingest/warehouse.py"]


def data_key(root: Path = _ROOT) -> str:
    """Hash of the inputs: results files, absences/rosters tables and the feature code."""
    import numpy as np
    from features.ratings import RATINGS_VERSION
    files = sorted((root / "data/raw").glob("super_sked_*.csv"))
    files += [root / p for p in ["data/absences.csv", "data/rosters.csv"] + _CODE]
    # pickles are only safe to share between the same pandas/numpy versions
    h = hashlib.sha256(f"v{RATINGS_VERSION} pandas {pd.__version__} numpy {np.__version__}".encode())
    for f in files:
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes() if f.exists() else b"-")
    return h.hexdigest()[:16]


def load_games_from_raw(db: str) -> pd.DataFrame:
    from ingest.barttorvik import load_seasons
    from ingest.warehouse import read_games
    years = sorted(int(p.stem.rsplit("_", 1)[1]) for p in Path("data/raw").glob("super_sked_*.csv"))
    load_seasons(years, db)
    try:
        return read_games(db, "games_lines")
    except Exception:
        return read_games(db)


def build_features_bundle(games: pd.DataFrame):
    """(feat, ratings state, box state): the same steps the app used to run on start."""
    from features import transfers
    from features.absences import add_absences, load_table
    from features.boxscore import build_box_features
    from features.conference import add_conference, conf_table
    from features.prior import add_prior, prior_table
    from features.ratings import build_features
    feat, st_r = build_features(games, return_state=True)
    st_b = None
    if "poss" in games.columns:
        box, st_b = build_box_features(games, return_state=True)
        feat = feat.merge(box, on="game_id", how="left")
    feat = add_prior(feat, prior_table(feat))
    absences = load_table()
    if absences is not None:
        feat = add_absences(feat, absences)
    rosters = transfers.load_table()
    if rosters is not None:
        feat = transfers.add_roster(feat, rosters)
    feat = add_conference(feat, conf_table())
    return feat, st_r, st_b


def build(out: str) -> dict:
    key = data_key()
    with tempfile.TemporaryDirectory() as d:
        games = load_games_from_raw(str(Path(d) / "w.duckdb"))
    feat, st_r, st_b = build_features_bundle(games)
    b = dict(key=key, games=games, feat=feat, st_r=st_r, st_b=st_b)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wb", compresslevel=6) as f:
        pickle.dump(b, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {out}: key {key}, {len(games):,} games, {Path(out).stat().st_size / 1e6:.1f} MB")
    return b


def fetch(key: str, url: str = BUNDLE_URL, timeout: float = 60) -> dict | None:
    """The prebuilt bundle if it matches `key`, else None (missing, offline, other data or code).
    Only this repository's own release (written by its own GitHub Action) is read."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            raw = r.read()
        b = pickle.load(gzip.GzipFile(fileobj=io.BytesIO(raw)))
    except Exception as e:
        print(f"app bundle not used ({type(e).__name__}: {e})")
        return None
    if b.get("key") != key:
        print(f"app bundle not used: key {b.get('key')} != local {key}")
        return None
    return b


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build(sys.argv[2] if len(sys.argv) > 2 else "data/app_bundle.pkl.gz")
    elif cmd == "key":
        print(data_key())
    else:
        sys.exit("usage: python -m features.bundle build [out.pkl.gz] | key")
