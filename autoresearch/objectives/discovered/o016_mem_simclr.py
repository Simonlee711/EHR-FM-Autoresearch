"""Contrastive: MEM + SimCLR between two event-dropout views."""
from ..composed import ComposedObjective


class Candidate(ComposedObjective):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="bidir", components=[{"name": "mem", "w": 1.0, "rate": 0.15}, {"name": "nce", "w": 0.5, "drop": 0.3, "temp": 0.1}])
