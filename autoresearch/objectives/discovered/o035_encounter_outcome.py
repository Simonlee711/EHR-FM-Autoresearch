"""Encounter-outcome self-supervision: at positions inside a hospital stay, predict (a) the set
of diagnosis codes recorded at the stay's discharge, (b) log time remaining to discharge,
(c) whether the record ends with death within 30 days. All targets come from the record
itself (no task labels). Plus next-token prediction for grounding."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ._lib import fwd, gather_pos


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, n_pos=32, w_ntp=1.0):
        super().__init__(d, vocab)
        self.dx = np.array([i for i, b in enumerate(vocab.base_names) if b.startswith("DX//")])
        self.dslot = -np.ones(vocab.n_base, np.int64); self.dslot[self.dx] = np.arange(len(self.dx))
        self.dis, self.adm, self.death = (vocab.id["HOSPITAL_DISCHARGE"], vocab.id["HOSPITAL_ADMISSION"], vocab.id["MEDS_DEATH"])
        self.h_dx, self.h_los, self.h_death = nn.Linear(d, len(self.dx)), nn.Linear(d, 1), nn.Linear(d, 1)
        self.ntp = nn.Linear(d, vocab.size)
        self.n_pos, self.w_ntp = n_pos, w_ntp
        self.sample_extra = self._extra

    def _extra(self, rec):
        nv = int(rec.window["valid"].sum())
        pos = rec.rng.choice(nv, size=self.n_pos, replace=nv < self.n_pos)
        gpos = rec.start + np.maximum(pos - 1, 0)          # global index of event at window pos
        tok, day = rec.tokens, rec.days
        dis_idx = np.where(tok == self.dis)[0]
        death_idx = np.where(tok == self.death)[0]
        Y = np.zeros((self.n_pos, len(self.dx)), bool); los = np.zeros(self.n_pos, np.float32)
        has = np.zeros(self.n_pos, bool); dth = np.zeros(self.n_pos, np.float32)
        base = rec.vocab.tok2base
        for k, g in enumerate(gpos):
            j = np.searchsorted(dis_idx, g, side="left")
            if j < len(dis_idx):
                e = dis_idx[j]; td = day[e]
                if td - day[g] < 60:
                    has[k] = True
                    los[k] = np.log1p((td - day[g]) * 24)
                    lo = np.searchsorted(day, td, side="left"); hi = np.searchsorted(day, td, side="right")
                    sl = self.dslot[base[tok[lo:hi]]]; Y[k, sl[sl >= 0]] = True
            dth[k] = float(len(death_idx) > 0 and 0 <= day[death_idx[0]] - day[g] <= 30)
        return {"eo_pos": pos.astype(np.int64), "eo_dx": Y, "eo_los": los, "eo_has": has, "eo_death": dth}

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        hp = gather_pos(h, batch["eo_pos"])
        has = batch["eo_has"]
        ldx = F.binary_cross_entropy_with_logits(self.h_dx(hp[has]).float(), batch["eo_dx"][has].float()) * 20 if has.any() else h.sum() * 0
        llos = F.smooth_l1_loss(self.h_los(hp[has]).squeeze(-1).float(), batch["eo_los"][has]) if has.any() else h.sum() * 0
        ldth = F.binary_cross_entropy_with_logits(self.h_death(hp).squeeze(-1).float(), batch["eo_death"])
        lg = self.ntp(h[:, :-1]).float()
        lntp = masked_mean(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), batch["tokens"][:, 1:].reshape(-1), reduction="none").view(h.shape[0], -1), batch["valid"][:, 1:])
        return ldx + llos + ldth + self.w_ntp * lntp, {"dx": ldx.item(), "los": llos.item(), "dth": ldth.item(), "ntp": lntp.item()}
