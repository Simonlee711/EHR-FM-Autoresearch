"""ComposedObjective: weighted sum of components under one attention mode. Used for the
random-search baseline (and available to the agent)."""
import torch
import torch.nn as nn

from .base import Objective
from .components import REGISTRY


class ComposedObjective(Objective):
    def __init__(self, d, vocab, attn="causal", components=None, lr_scale=1.0, batch_size=32, seed=0):
        super().__init__(d, vocab)
        self.attn, self.lr_scale, self.batch_size = attn, lr_scale, batch_size
        self.spec = components or [{"name": "ntp", "w": 1.0}]
        self.comps = nn.ModuleList()
        self.weights = []
        for c in self.spec:
            kw = {k: v for k, v in c.items() if k not in ("name", "w")}
            m = REGISTRY[c["name"]](d, vocab, **kw)
            if m.needs_causal and attn != "causal":
                raise ValueError(f"{c['name']} looks into the future and needs causal attention")
            self.comps.append(m)
            self.weights.append(float(c["w"]))
        self.gen = None
        if any(hasattr(m, "extra") for m in self.comps):
            self.sample_extra = self._extra

    def _extra(self, rec):
        out = {}
        for m in self.comps:
            if hasattr(m, "extra"):
                out.update(m.extra(rec))
        return out

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b = batch
        for m in self.comps:
            if hasattr(m, "corrupt"):
                b = m.corrupt(b, self.gen)
        h = model(tokens=b["tokens"], age=b["age"], dt=b["dt"], valid=b["valid"], attn=self.attn)
        total, logs = 0.0, {}
        for w, m in zip(self.weights, self.comps):
            if m.__class__.__name__ == "Contrastive":
                l, lg = m(h, batch, model, attn=self.attn, gen=self.gen)
            else:
                l, lg = m(h, b, model)
            total = total + w * l
            logs.update(lg)
        return total, logs
