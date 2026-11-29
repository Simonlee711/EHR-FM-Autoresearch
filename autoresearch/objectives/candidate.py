"""AGENT-EDITABLE. The research agent's current proposal. Copy to discovered/<name>.py to keep
a record of every idea tried. Must define `Objective` subclass named `Candidate`."""
from .composed import ComposedObjective


class Candidate(ComposedObjective):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="causal", components=[
            {"name": "ntp", "w": 1.0}, {"name": "tte", "w": 0.5, "K": 256, "n_pos": 64}])
