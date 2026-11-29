"""Temporal: next-token + MOTOR time-to-event."""
from ..composed import ComposedObjective


class Candidate(ComposedObjective):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="causal", components=[{"name": "ntp", "w": 1.0}, {"name": "tte", "w": 1.0, "K": 256, "n_pos": 64}])
