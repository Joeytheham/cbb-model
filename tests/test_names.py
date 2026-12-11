import pandas as pd

from ingest.names import build_mapping, normalize

CANON = ["Duke", "Michigan", "Michigan St.", "Miami OH", "Miami FL", "Penn St.", "St. John's",
         "Texas", "Texas Tech", "N.C. State", "Texas A&M"]


def _m(names, overrides=None):
    df = build_mapping(names, CANON, overrides)
    return {r.odds_name: (r.canonical, r.match_type) for r in df.itertuples()}


def test_mascots_are_stripped_and_longest_team_wins():
    m = _m(["Duke Blue Devils", "Michigan Wolverines", "Michigan State Spartans",
            "Miami (OH) RedHawks", "Penn State Nittany Lions", "St. John's Red Storm",
            "Texas Tech Red Raiders", "Texas Longhorns", "NC State Wolfpack", "Texas A&M Aggies"])
    assert m["Duke Blue Devils"] == ("Duke", "prefix")
    assert m["Michigan Wolverines"][0] == "Michigan"
    assert m["Michigan State Spartans"][0] == "Michigan St."  # not plain "Michigan"
    assert m["Miami (OH) RedHawks"][0] == "Miami OH"
    assert m["Penn State Nittany Lions"][0] == "Penn St."
    assert m["St. John's Red Storm"][0] == "St. John's"
    assert m["Texas Tech Red Raiders"][0] == "Texas Tech"  # not plain "Texas"
    assert m["Texas Longhorns"][0] == "Texas"
    assert m["NC State Wolfpack"][0] == "N.C. State"
    assert m["Texas A&M Aggies"][0] == "Texas A&M"


def test_unknown_names_stay_unresolved_and_overrides_win():
    m = _m(["Miami Hurricanes", "Some Unknown College Lions"], overrides={"Miami Hurricanes": "Miami FL"})
    assert m["Miami Hurricanes"] == ("Miami FL", "override")
    assert pd.isna(m["Some Unknown College Lions"][0]) and m["Some Unknown College Lions"][1] == "unresolved"
    # without the override it must NOT be guessed
    assert pd.isna(_m(["Miami Hurricanes"])["Miami Hurricanes"][0])


def test_normalize_is_stable():
    assert normalize("Saint Mary's") == normalize("St. Mary's")
