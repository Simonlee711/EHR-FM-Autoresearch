"""Masking: whole-timestamp masking (mask all co-occurring events)."""
from ..composed import ComposedObjective


class Candidate(ComposedObjective):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="bidir", components=[{"name": "mem", "w": 1.0, "rate": 0.3, "whole_timestamp": True}])
