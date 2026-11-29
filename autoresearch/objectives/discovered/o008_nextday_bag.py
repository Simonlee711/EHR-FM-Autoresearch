"""Temporal: original-CLMBR-style next-day bag-of-codes prediction."""
from ..composed import ComposedObjective


class Candidate(ComposedObjective):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="causal", components=[{"name": "bag", "w": 1.0, "horizon": 1.0, "n_pos": 64}])
