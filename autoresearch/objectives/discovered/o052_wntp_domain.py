"""Structural variant of o036: domain-balanced weighting (LAB, VITAL, MED, DX, events get equal total weight)."""
from ._wntp import WeightedNTP


class Candidate(WeightedNTP):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, mode="domain")
