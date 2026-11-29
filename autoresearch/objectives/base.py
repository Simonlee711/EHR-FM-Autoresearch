"""Objective interface (the search space phi).

An objective owns:
  * `attn`            : "causal" or "bidir" -- used for pretraining AND frozen evaluation
  * heads (nn.Modules): any trainable params, discarded after pretraining. Their total size is
                        capped at HEAD_PARAM_CAP x backbone params (enforced by train.py)
  * `loss(model, batch, progress) -> (loss, logs)` : `model` is the CountingBackbone;
                        every forward call is charged against the token budget
  * `sample_extra(rec) -> dict[np.ndarray]` (optional): runs in the data thread with access to
                        the subject's FULL record (rec.tokens, rec.days, rec.start, rec.end, rec.vocab,
                        rec.rng); use it to build future-looking targets (e.g. time-to-event)
  * `lr_scale`, `batch_size`, `lr_schedule(progress)` (optional optimisation choices)

The backbone, tokenizer, context length, representation pooling and probes are FIXED.
"""
import math
import torch
import torch.nn as nn

HEAD_PARAM_CAP = 1.0


class Objective(nn.Module):
    attn = "causal"
    lr_scale = 1.0
    batch_size = 32
    weight_decay = 0.1
    sample_extra = None  # set to a method to enable

    def __init__(self, d_model: int, vocab):
        super().__init__()
        self.d = d_model
        self.vocab = vocab

    def lr_schedule(self, progress: float) -> float:
        """Multiplier on the base LR as a function of budget progress in [0,1]."""
        warm = 0.05
        if progress < warm:
            return progress / warm
        q = (progress - warm) / (1 - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(q, 1.0)))

    def loss(self, model, batch, progress: float):
        raise NotImplementedError


def masked_mean(x, m):
    m = m.float()
    return (x * m).sum() / m.sum().clamp_min(1.0)
