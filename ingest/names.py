"""Match odds-provider team names ("Duke Blue Devils") to results-source names ("Duke").

Order of trust: manual override > exact normalized match > prefix match (name
starts with a known team, remainder is the mascot, at most 3 words, longest known
team wins) > unresolved. Fuzzy matching is only ever a SUGGESTION for a human to
review; it is never applied automatically.

Prefix matches can still be wrong (e.g. an unknown school whose name starts with
a known one). Two safety nets: every non-exact match is written to a review CSV,
and the later join requires the same date and BOTH teams to line up with a real
game, so a wrong mapping almost never produces a false match.
"""
import difflib
import re

import pandas as pd


def normalize(name: str) -> str:
    s = str(name).lower().replace("&", " and ")
    s = s.replace(".", "").replace("'", "").replace("’", "")
    s = re.sub(r"[(),\-/]", " ", s)
    s = re.sub(r"\bsaint\b", "st", s)
    s = re.sub(r"\bstate\b", "st", s)
    return re.sub(r"\s+", " ", s).strip()


def build_mapping(odds_names, canon_names, overrides=None) -> pd.DataFrame:
    overrides = overrides or {}
    canon_norm = {}
    for c in canon_names:
        canon_norm.setdefault(normalize(c), c)
    keys_longest_first = sorted(canon_norm, key=len, reverse=True)

    rows = []
    for o in sorted(set(odds_names)):
        n = normalize(o)
        if o in overrides:
            rows.append((o, overrides[o], "override", None))
        elif n in canon_norm:
            rows.append((o, canon_norm[n], "exact", None))
        else:
            hit = next(
                (k for k in keys_longest_first
                 if n.startswith(k + " ") and len(n[len(k) + 1:].split()) <= 3),
                None,
            )
            if hit:
                rows.append((o, canon_norm[hit], "prefix", None))
            else:
                sug = difflib.get_close_matches(n, list(canon_norm), n=1, cutoff=0.6)
                rows.append((o, None, "unresolved", canon_norm[sug[0]] if sug else None))
    return pd.DataFrame(rows, columns=["odds_name", "canonical", "match_type", "suggestion"])
