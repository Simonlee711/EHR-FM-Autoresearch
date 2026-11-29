"""Manually designed baseline objectives, re-implemented on the identical backbone, data and
token budget (controlled comparison)."""
from .composed import ComposedObjective


class CLMBR(ComposedObjective):
    """CLMBR / CEHR-GPT style: autoregressive next-event prediction."""
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="causal", components=[{"name": "ntp", "w": 1.0}])


class MOTOR(ComposedObjective):
    """MOTOR: piecewise-exponential time-to-event over frequent codes."""
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="causal", components=[{"name": "tte", "w": 1.0, "K": 256, "n_pos": 64}])


class MEM(ComposedObjective):
    """CEHR-BERT / CORE-BEHRT style masked event modeling (bidirectional)."""
    def __init__(self, d, vocab):
        super().__init__(d, vocab, attn="bidir", components=[{"name": "mem", "w": 1.0, "rate": 0.15}])

