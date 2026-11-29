"""Masking: high-ratio (40%) masked event modeling (MAE-style)."""
from ..composed import ComposedObjective


class Candidate(ComposedObjective):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="bidir", components=[{"name": "mem", "w": 1.0, "rate": 0.4}])
