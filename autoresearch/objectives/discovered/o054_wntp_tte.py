"""Combination: re-weighted NTP (o036) + MOTOR time-to-event (weight 0.3)."""
from ._wntp import WeightedNTP


class Candidate(WeightedNTP):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, mode="power", alpha=0.5, tte=0.3)
