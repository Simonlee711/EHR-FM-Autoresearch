"""Information-weighted NTP: target weight ∝ unigram surprisal -log p(base code)."""
from ._wntp import WeightedNTP


class Candidate(WeightedNTP):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, mode="surprisal")
