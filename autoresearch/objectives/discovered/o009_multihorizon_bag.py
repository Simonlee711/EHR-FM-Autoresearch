"""Temporal/hierarchical-in-time: future bags at 1h, 1d, 7d, 30d."""
from ..composed import ComposedObjective


class Candidate(ComposedObjective):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="causal", components=[{"name": "bag", "w": 1.0, "horizon": 0.0417, "n_pos": 32}, {"name": "bag", "w": 1.0, "horizon": 1.0, "n_pos": 32}, {"name": "bag", "w": 1.0, "horizon": 7.0, "n_pos": 32}, {"name": "bag", "w": 1.0, "horizon": 30.0, "n_pos": 32}])
