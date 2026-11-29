"""Combination: re-weighted NTP (o036) + next-day bag (o027)."""
from ._wntp import WeightedNTP


class Candidate(WeightedNTP):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, mode="power", alpha=0.5, bag=1.0)
