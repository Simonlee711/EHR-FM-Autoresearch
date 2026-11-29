"""Alternative emphasis on hard/rare targets: focal-loss NTP (gamma = 2), no frequency weights."""
from ._wntp import WeightedNTP


class Candidate(WeightedNTP):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, mode="power", alpha=0.0, focal=2.0)
