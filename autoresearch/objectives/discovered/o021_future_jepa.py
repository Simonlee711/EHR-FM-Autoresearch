"""JEPA in time (T-JEPA, causal): at sampled positions i the predictor maps the causal state
h_i (+ the horizon embedding) to the EMA teacher's mean latent over the next k events, for
k in {8, 64, 256}. Latent forecasting instead of token forecasting."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ._lib import fwd, EMATeacher

HZ = [8, 64, 256]


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, n_pos=16, w_ntp=0.0):
        super().__init__(d, vocab)
        self.hemb = nn.Embedding(len(HZ), d)
        self.pred = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.teacher, self.n_pos, self.w_ntp = EMATeacher(0.996, 0.9999), n_pos, w_ntp
        self.ntp = nn.Linear(d, vocab.size) if w_ntp else None

    def loss(self, model, batch, progress):
        self.teacher.update(model, progress)
        h = fwd(model, batch, self.attn)
        y = self.teacher(model, batch, self.attn)
        y = F.layer_norm(y, y.shape[-1:])
        B, L, d = h.shape
        n = batch["valid"].sum(1)
        cs = torch.cat([torch.zeros_like(y[:, :1]), y.cumsum(1)], 1)  # B,L+1,d
        tot, logs = 0, {}
        for j, k in enumerate(HZ):
            hi = (n - 2).clamp_min(2)
            pos = (torch.rand(B, self.n_pos, device=h.device) * (hi[:, None] - 1)).long() + 1
            end = torch.minimum(pos + k, n[:, None] - 1)
            cnt = (end - pos).clamp_min(1)[..., None].float()
            tg = (torch.gather(cs, 1, (end + 1)[..., None].expand(-1, -1, d)) - torch.gather(cs, 1, (pos + 1)[..., None].expand(-1, -1, d))) / cnt
            ctx = torch.gather(h, 1, pos[..., None].expand(-1, -1, d)) + self.hemb.weight[j]
            l = F.mse_loss(self.pred(ctx).float(), tg)
            tot = tot + l; logs[f"j{k}"] = l.item()
        if self.ntp is not None:
            from ..base import masked_mean
            lg = self.ntp(h[:, :-1]).float()
            ln = masked_mean(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), batch["tokens"][:, 1:].reshape(-1), reduction="none").view(B, -1), batch["valid"][:, 1:])
            tot = tot + self.w_ntp * ln; logs["ntp"] = ln.item()
        return tot, logs
