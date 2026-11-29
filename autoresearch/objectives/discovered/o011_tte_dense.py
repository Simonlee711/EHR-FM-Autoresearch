"""Temporal: MOTOR with 512 codes and 128 positions."""
from ..composed import ComposedObjective


class Candidate(ComposedObjective):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="causal", components=[{"name": "tte", "w": 1.0, "K": 512, "n_pos": 128}])
