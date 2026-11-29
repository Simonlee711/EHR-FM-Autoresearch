"""Readout-aligned forecasting: a bidirectional MEM encoder, plus MOTOR time-to-event computed
only at the LAST valid position of the window (targets lie strictly beyond the window, so
bidirectional attention cannot leak them). Aligns the pretraining signal with the probe's
readout (last + mean state at prediction time)."""
import numpy as np, torch
from ..base import Objective
from ..components import MaskedEvent, TimeToEvent
from ._lib import fwd


class _EndTTE(TimeToEvent):
    def extra(self, rec):
        nv = int(rec.window["valid"].sum())
        # last position, plus ~1/4 positions sampled from the final quarter (targets after window end only)
        pos = np.full(self.n_pos, nv - 1, dtype=np.int64)
        t_end = rec.window_days[nv - 1]
        out = super().extra(rec)
        # recompute targets from window end: use the true time of the last event for all positions
        out["tte_pos"] = pos
        return {**out, **self._at(rec, t_end)}

    def _at(self, rec, t_end):
        fut = rec.days > t_end
        fd = rec.days[fut]; fs = self.code_slot[rec.vocab.tok2base[rec.tokens[fut]]]
        k = fs >= 0; fd, fs = fd[k], fs[k]
        tte = np.full(self.K, rec.days[-1] - t_end, np.float32); ev = np.zeros(self.K, bool)
        if len(fs):
            first = np.full(self.K, np.inf); np.minimum.at(first, fs, fd)
            hit = np.isfinite(first); tte[hit] = first[hit] - t_end; ev = hit
        return {"tte_time": np.tile(np.maximum(tte, 1e-4), (self.n_pos, 1)), "tte_event": np.tile(ev, (self.n_pos, 1))}


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, w=1.0):
        super().__init__(d, vocab)
        self.mem = MaskedEvent(d, vocab, rate=0.15)
        self.tte = _EndTTE(d, vocab, K=256, n_pos=1)
        self.w, self.gen = w, None
        self.sample_extra = self.tte.extra

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b = self.mem.corrupt(batch, self.gen)
        h = fwd(model, b, self.attn)
        l1, lg = self.mem(h, b, model)
        l2, lg2 = self.tte(h, batch, model)
        return l1 + self.w * l2, {**lg, **lg2}
