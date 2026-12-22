"""Plain-language "analyst breakdown" of one prediction, for the why panel in app.py.

Takes the per-group point contributions from models.baseline.explain (home-margin points: + helps home) and the
game's feature row, and writes one sentence per factor that moves the number by at least MIN_PTS, biggest first:
who has the edge, in what, and the number behind it. Pure function, no Streamlit, so it is easy to test.
"""
import math

MIN_PTS = 0.3


def _v(r, k, default=0.0):
    try:
        x = float(r[k])
    except (KeyError, TypeError, ValueError):
        return default
    return default if math.isnan(x) else x


def _pts(v, home, away):
    return f"(+{abs(v):.1f} for {home if v > 0 else away})"


def _sentence(group, r, home, away, edge=None):
    """The 'because' for one factor group, from the feature row. None if there is nothing useful to say.
    edge (a dict) gets 'team': the team the fact favors, when the sentence names one."""
    edge = {} if edge is None else edge

    def hi(d):  # (team with the higher value, other)
        return (home, away) if d > 0 else (away, home)
    g = group.lower()
    if g.startswith("team strength"):
        nh, na = _v(r, "off_h") - _v(r, "def_h"), _v(r, "off_a") - _v(r, "def_a")
        t, o = hi(nh - na)
        edge["team"] = t
        nt, no = (nh, na) if t == home else (na, nh)
        return (f"{t} has been the better team this season: about {nt:+.1f} points per game against an average "
                f"opponent (schedule-adjusted), compared with {no:+.1f} for {o}.")
    if g.startswith("home court"):
        return f"{home} is playing at home." if not bool(_v(r, "neutral", 0)) else None
    if g.startswith("rest"):
        rh, ra = int(_v(r, "rest_h")), int(_v(r, "rest_a"))
        if rh == ra:
            return None
        t, o = hi(rh - ra)
        return f"{t} is better rested ({max(rh, ra)} days off vs {min(rh, ra)} for {o})."
    if g.startswith("pace"):
        fav = home if _v(r, "raw_margin") > 0 else away
        faster = (_v(r, "tempo_x_margin") > 0) == (_v(r, "raw_margin") > 0)
        pt = _v(r, "pred_tempo", float("nan"))
        pace = f" (about {pt:.0f} possessions)" if not math.isnan(pt) else ""
        return (f"This projects as a {'faster' if faster else 'slower'}-than-usual game{pace}; "
                f"{'more possessions give the better team more chances to pull away' if faster else 'fewer possessions keep it closer'}, "
                f"which {'helps' if faster else 'hurts'} {fav}.")
    if g.startswith("shooting"):
        d = _v(r, "efg_diff")
        t, o = hi(d)
        edge["team"] = t
        return (f"{t} should shoot better in this matchup: its offense against {o}'s defense projects to an "
                f"effective FG% about {abs(d) * 100:.1f} points higher.")
    if g.startswith("turnover"):
        d = _v(r, "tov_diff")
        o, t = hi(d)  # lower turnover rate wins
        edge["team"] = t
        return (f"{t} should take better care of the ball: about {abs(d) * 100:.1f} fewer turnovers per 100 "
                f"possessions than {o} in this matchup.")
    if g.startswith("offensive rebounding"):
        d = _v(r, "orb_diff")
        t, o = hi(d)
        edge["team"] = t
        return (f"{t} has the edge on the offensive glass: it projects to grab about {abs(d) * 100:.0f} percentage points "
                f"more of its own misses than {o}.")
    if g.startswith("free throw"):
        d = _v(r, "ftr_diff")
        t, o = hi(d)
        edge["team"] = t
        return (f"{t} should get to the line more: about {abs(d) * 100:.0f} more free-throw attempts per 100 "
                f"shots than {o}.")
    if g.startswith("3-point"):
        d = _v(r, "tpar_diff")
        t, o = hi(d)
        return (f"{t} leans on the three more: about {abs(d) * 100:.0f} percentage points more of its shots from deep than {o}.")
    if g.startswith("last season"):
        ph, pa = _v(r, "prior_h"), _v(r, "prior_a")
        t, o = hi(ph - pa)
        edge["team"] = t
        return (f"It's early, so last season still counts: {t} finished last year at {max(ph, pa):+.1f} points per "
                f"game vs average, {o} at {min(ph, pa):+.1f}.")
    if g.startswith("this season's players"):
        bits = []
        oh, oa = _v(r, "rost_old_h"), _v(r, "rost_old_a")
        if abs(oh - oa) >= 1:
            t, o = hi(oh - oa)
            bits.append(f"{t}'s current players (transfers included) came from teams that were {abs(oh - oa):.1f} "
                        f"points per game better last season than {o}'s")
        nh, na = _v(r, "rost_new_h"), _v(r, "rost_new_a")
        if abs(nh - na) >= 0.10:
            t, o = hi(nh - na)
            bits.append(f"{t} gives {max(nh, na) * 100:.0f}% of its minutes to players new to Division I "
                        f"({min(nh, na) * 100:.0f}% for {o})")
        ih, ia = _v(r, "rost_indiv_h"), _v(r, "rost_indiv_a")
        if abs(ih - ia) >= 0.5:
            t, o = hi(ih - ia)
            bits.append(f"{t}'s players were the more productive individuals on their teams last season")
        return ("Roster: " + "; ".join(bits) + ".") if bits else None
    if g.startswith("recent absences"):
        bits = []
        for team, a in ((home, _v(r, "abs_h")), (away, _v(r, "abs_a"))):
            if a >= 0.15:
                bits.append(f"{team} has been missing regular players lately (about {a * 40:.0f} more minutes a game "
                            f"absent over its last 3 games than usual)")
            elif a <= -0.15:
                bits.append(f"{team} has players back who had missed earlier games (about {-a * 40:.0f} minutes a "
                            f"game more than usual)")
        return ("; ".join(bits) + ".") if bits else None
    if g.startswith("early conference"):
        return ("Early conference play: league rivals play closer games than ratings built mostly on non-conference "
                "games suggest, so the model trims the rating gap and the home edge for a team's first conference games.")
    return None


def analyst_notes(r, parts: dict, home: str, away: str, min_pts: float = MIN_PTS) -> list:
    """Sentences for the factors worth at least min_pts points, biggest first, each ending with its points."""
    out = []
    for group, v in sorted(parts.items(), key=lambda kv: -abs(kv[1])):
        if abs(v) < min_pts:
            continue
        edge = {}
        s = _sentence(group, r, home, away, edge)
        if not s:
            continue
        s = s.replace("..", ".").replace(".;", ";")  # team names like "Nicholls St."
        if edge.get("team") and edge["team"] != (home if v > 0 else away):
            s += (f" That edge is already part of {edge['team']}'s overall rating, so the model scales it back "
                  f"a little here.")
        out.append(f"{s} {_pts(v, home, away)}")
    return out
