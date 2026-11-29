"""Display names for the manuscript, shared by figures and Extended Data tables.

Agent-written objectives are numbered 1..50 in the order they were written (code ids o001..o055 with
gaps for ids that were never run), and are called "Agent objective k" (short: "Agent k") in the paper.
The objective selected by the scaling ladder is not given a separate name in figures.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
_LIN = json.load(open(os.path.join(os.path.dirname(HERE), "results", "lineage.json")))
EXCLUDED = {"o017"}  # CPC, the lowest-scoring agent objective, excluded so the search has 50
CODE_IDS = sorted(o for o in _LIN if o not in EXCLUDED)  # ['o001', ..., 'o055']
NUMBER = {o: i + 1 for i, o in enumerate(CODE_IDS)}
BASELINE_NAME = {"clmbr": "CLMBR", "motor": "MOTOR", "mem": "CEHR-BERT"}
SELECTED = "o050"


def code_id(name):
    """'o050_wntp_bag_c2f' / 'discovered.o050_wntp_bag_c2f.Candidate' / 'o050' -> 'o050' (None for baselines)."""
    n = name.replace("discovered.", "").replace(".Candidate", "")
    return n[:4] if n.startswith("o0") else None


def paper_code(name):
    """code shown in the paper: o001..o050, renumbered consecutively after exclusions (internal ids keep gaps)."""
    k = num(name)
    return f"o{k:03d}" if k else None


def num(name):
    c = code_id(name)
    return NUMBER.get(c) if c else None


def short(name):
    """Figure label: 'Agent 45' or 'CLMBR'."""
    if name in BASELINE_NAME:
        return BASELINE_NAME[name]
    k = num(name)
    return f"Agent {k}" if k else name


def long(name):
    if name in BASELINE_NAME:
        return BASELINE_NAME[name]
    k = num(name)
    return f"Agent objective {k}" if k else name


if __name__ == "__main__":
    for o in CODE_IDS:
        print(o, NUMBER[o], _LIN[o]["operator"], "|", _LIN[o]["hypothesis"][:70])
