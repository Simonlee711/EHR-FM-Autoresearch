"""Combination: re-weighted NTP (o036) + coarse-to-fine hierarchy curriculum (o015)."""
from ._wntp import WeightedNTP


class Candidate(WeightedNTP):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, mode="power", alpha=0.5, c2f=True)
