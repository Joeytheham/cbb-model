import pandas as pd
from ingest.odds import read_live_csvs, COLS


def test_reads_date_only_midnight_rows(tmp_path):
    # a 00:00 UTC logger run used to write "2026-12-20" without the time
    row = dict(zip(COLS, ["2026-12-20", "e1", "2026-12-21 00:00:00", "H", "A", "b", "spreads", "H", -110, -3.5]))
    row2 = dict(row, snapshot_ts="2026-12-20 04:16:00")
    pd.DataFrame([row, row2]).to_csv(tmp_path / "2026-12-20.csv", index=False)
    df = read_live_csvs(str(tmp_path))
    assert list(df["snapshot_ts"].dt.hour) == [0, 4]
