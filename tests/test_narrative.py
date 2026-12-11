"""Analyst breakdown text (models/narrative.py): right team named, small factors left out, biggest first."""
from models.narrative import analyst_notes

ROW = dict(off_h=8.0, def_h=-4.0, off_a=1.0, def_a=2.0, neutral=0, rest_h=3, rest_a=3, raw_margin=12.0,
           tempo_x_margin=0.2, pred_tempo=70.0, efg_diff=-0.031, tov_diff=0.01, orb_diff=0.0, ftr_diff=0.0,
           tpar_diff=0.0, prior_h=5.0, prior_a=-2.0, rost_old_h=3.0, rost_old_a=-1.0, rost_new_h=0.4,
           rost_new_a=0.1, rost_indiv_h=0.0, rost_indiv_a=0.0, abs_h=0.0, abs_a=0.5)
PARTS = {"Team strength ratings (points scored/allowed, opponent-adjusted)": 9.0, "Home court": 3.0,
         "Rest days": 0.0, "Shooting matchup (eFG%)": -0.8, "Turnover matchup": 0.1,
         "Recent absences (regular players missing the last 3 games, or back)": 0.6,
         "This season's players: last season's teams (incl. transfers) and production": 0.4}


def test_notes():
    n = analyst_notes(ROW, PARTS, "Duke", "UNC")
    assert n[0].startswith("Duke has been the better team") and "+15.0" not in n[0] and "+12.0" in n[0]
    assert n[0].endswith("(+9.0 for Duke)")
    assert any(s.startswith("UNC should shoot better") and s.endswith("(+0.8 for UNC)") for s in n)
    assert any("UNC has been missing regular players" in s and "20 more minutes" in s for s in n)
    assert any("Duke gives 40% of its minutes to players new" in s for s in n)
    assert not any("turnover" in s.lower() or "rested" in s for s in n)  # under 0.3 points / equal rest


def test_scaled_back_and_dotted_names():
    n = analyst_notes(ROW, PARTS, "Duke", "Nicholls St.")
    assert not any(".." in s for s in n)
    p = dict(PARTS, **{"Shooting matchup (eFG%)": 0.8})  # UNC shoots better but the points go to Duke
    n = analyst_notes(ROW, p, "Duke", "UNC")
    assert any(s.startswith("UNC should shoot better") and "scales it back" in s and s.endswith("(+0.8 for Duke)")
               for s in n)
