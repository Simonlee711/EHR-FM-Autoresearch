"""Masking (value-only): for 30% of measurement tokens hide only the value (token -> CODE|nv)
and predict the decile bin; plus standard 15% MEM on everything else. Hypothesis: forces the
model to infer physiology from context (labs/vitals co-vary), giving state-rich features."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd, nv_map


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, vrate=0.3):
        super().__init__(d, vocab)
        self.mem = MaskedEvent(d, vocab, rate=0.15)
        self.bin_head = nn.Linear(d, vocab.nbins)
        self.register_buffer("nv", torch.tensor(nv_map(vocab)), persistent=False)
        self.register_buffer("isval", torch.tensor(vocab.is_meas_value), persistent=False)
        self.register_buffer("vbin", torch.tensor(vocab.value_bin), persistent=False)
        self.vrate, self.gen = vrate, None

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b = self.mem.corrupt(batch, self.gen)
        tok = batch["tokens"]
        vm = self.isval[tok] & ~b["mlm_mask"] & (torch.rand(tok.shape, device=tok.device, generator=self.gen) < self.vrate)
        t2 = torch.where(vm, self.nv[tok], b["tokens"])
        h = fwd(model, b, self.attn, tokens=t2)
        l1, lg = self.mem(h, b, model)
        l2 = F.cross_entropy(self.bin_head(h[vm]).float(), self.vbin[tok[vm]]) if vm.any() else h.sum() * 0
        return l1 + l2, {**lg, "vbin": l2.item()}
