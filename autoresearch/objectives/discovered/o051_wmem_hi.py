"""Transfer of o036's idea to masking: 40% masked event modeling (o001) with frequency-re-weighted
reconstruction loss (w ∝ f^-0.5). Tests whether re-weighting helps bidirectional objectives too."""
import torch, torch.nn.functional as F
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd
from ._wntp import token_weights


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab):
        super().__init__(d, vocab)
        self.mem = MaskedEvent(d, vocab, rate=0.4)
        self.register_buffer("w", token_weights(vocab, "power", 0.5), persistent=False)
        self.gen = None

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b = self.mem.corrupt(batch, self.gen)
        h = fwd(model, b, self.attn)
        m = b["mlm_mask"]
        t = b["orig_tokens"][m]
        ce = F.cross_entropy(self.mem.head(h[m]).float(), t, reduction="none")
        w = self.w[t]
        l = (ce * w).sum() / w.sum()
        return l, {"wmem": l.item()}
