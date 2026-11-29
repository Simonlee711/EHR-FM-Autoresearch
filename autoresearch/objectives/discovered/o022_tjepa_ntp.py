"""T-JEPA + next-token prediction (token grounding + latent forecasting)."""
from .o021_future_jepa import Candidate as _T


class Candidate(_T):
    def __init__(self, d, vocab):
        super().__init__(d, vocab, w_ntp=1.0)
