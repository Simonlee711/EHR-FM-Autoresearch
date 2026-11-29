"""Combination: re-weighted NTP + next-day bag + coarse-to-fine hierarchy (o036+o027+o015)."""
from ._wntp import WeightedNTP


class Candidate(WeightedNTP):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, mode="power", alpha=0.5, bag=1.0, c2f=True)
