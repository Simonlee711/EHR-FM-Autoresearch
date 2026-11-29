"""Hierarchical JEPA (H-JEPA): span-masked bidirectional student predicts EMA-teacher latents at
three temporal scales: masked events, the mean latent of each masked event's timestamp group,
and the mean latent of its calendar day. Multi-scale latent targets mimic EHR's
event < encounter-moment < day hierarchy."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd, EMATeacher


def group_mean(y, gid, valid):
    B, L, d = y.shape
    G = int(gid.max()) + 1
    s = torch.zeros(B, G, d, device=y.device).scatter_add_(1, gid[..., None].expand(-1, -1, d), y * valid[..., None])
    c = torch.zeros(B, G, device=y.device).scatter_add_(1, gid, valid.float()).clamp_min(1)
    return torch.gather(s / c[..., None], 1, gid[..., None].expand(-1, -1, d))


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab):
        super().__init__(d, vocab)
        self.masker = MaskedEvent(d, vocab, rate=0.3, span=4)
        self.heads = nn.ModuleList([nn.Linear(d, d) for _ in range(3)])
        self.teacher, self.gen = EMATeacher(0.996, 0.9999), None

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        self.teacher.update(model, progress)
        b = self.masker.corrupt(batch, self.gen)
        h = fwd(model, b, self.attn)
        y = self.teacher(model, batch, self.attn, top_k=2)
        v, t, m = batch["valid"], batch["t"], b["mlm_mask"]
        newg = torch.ones_like(v); newg[:, 1:] = t[:, 1:] != t[:, :-1]
        g_ts = newg.long().cumsum(1) - 1
        day = torch.floor(t).long()
        g_day = day - day[:, :1]
        targets = [y, group_mean(y, g_ts, v), group_mean(y, g_day.clamp(0, 511), v)]
        tot, logs = 0, {}
        for k, (hd, tg) in enumerate(zip(self.heads, targets)):
            l = F.smooth_l1_loss(hd(h[m]).float(), tg[m]) if m.any() else h.sum() * 0
            tot = tot + l; logs[f"s{k}"] = l.item()
        return tot, logs
