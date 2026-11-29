"""Hill-climb from o036: stronger frequency re-weighting (w ∝ f^-0.75)."""
from ._wntp import WeightedNTP


class Candidate(WeightedNTP):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, mode="power", alpha=0.75)
