"""Masking curriculum: mask ratio ramps 15% -> 50% over training (easy -> hard)."""
from ..composed import ComposedObjective


class Candidate(ComposedObjective):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="bidir", components=[{"name": "mem", "w": 1.0, "rate": 0.15}])

    def loss(self, model, batch, progress):
        self.comps[0].rate = 0.15 + 0.35 * progress
        return super().loss(model, batch, progress)
