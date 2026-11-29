"""Contrastive predictive coding: from causal state h_i, predict the (stop-grad) mean state of
the next 64 events; InfoNCE against other positions/patients in the batch. No extra forward."""
import torch, torch.nn as nn
from ..base import Objective
from ._lib import fwd, info_nce


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, horizon=64, n_pos=8, w_ntp=0.0):
        super().__init__(d, vocab)
        self.pred = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.tproj = nn.Linear(d, d)
        self.hz, self.n_pos, self.w_ntp = horizon, n_pos, w_ntp
        self.ntp = nn.Linear(d, vocab.size) if w_ntp else None

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        B, L, d = h.shape
        n = batch["valid"].sum(1)
        cs = h.detach().float().cumsum(1)
        hi = (n - self.hz - 1).clamp_min(2)
        pos = (torch.rand(B, self.n_pos, device=h.device) * (hi[:, None] - 1)).long() + 1
        end = (pos + self.hz).clamp(max=L - 1)
        tgt = (torch.gather(cs, 1, end[..., None].expand(-1, -1, d)) - torch.gather(cs, 1, pos[..., None].expand(-1, -1, d))) / self.hz
        ctx = torch.gather(h, 1, pos[..., None].expand(-1, -1, d))
        l = info_nce(self.pred(ctx).reshape(-1, d), self.tproj(tgt.to(h.dtype)).reshape(-1, d))
        logs = {"cpc": l.item()}
        if self.ntp is not None:
            import torch.nn.functional as F
            from ..base import masked_mean
            lg = self.ntp(h[:, :-1]).float()
            ln = masked_mean(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), batch["tokens"][:, 1:].reshape(-1), reduction="none").view(B, -1), batch["valid"][:, 1:])
            l = l + self.w_ntp * ln; logs["ntp"] = ln.item()
        return l, logs
