"""Reusable loss components. Baseline objectives (CLMBR, MOTOR, CEHR-BERT) and the random
search space are built from these; the research agent may import them or write new ones.

Each component: nn.Module with
    needs_causal : True if its targets look into the future (only valid with causal attention)
    corrupt(batch, rng) -> batch      (optional, input corruption e.g. masking)
    forward(h, batch, model) -> (loss, logs)
    extra(rec) -> dict                (optional, data-thread target builder)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import masked_mean


def _rmsnorm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


# --------------------------------------------------------------------------- CLMBR / NTP
class NextToken(nn.Module):
    """Next-token prediction over the full vocabulary (CLMBR-style autoregressive objective)."""
    needs_causal = True

    def __init__(self, d, vocab):
        super().__init__()
        self.head = nn.Linear(d, vocab.size)

    def forward(self, h, batch, model):
        logits = self.head(h[:, :-1]).float()
        tgt = batch["tokens"][:, 1:]
        m = batch["valid"][:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none")
        l = masked_mean(ce.view_as(tgt), m)
        return l, {"ntp": l.item()}


# --------------------------------------------------------------------------- MLM / MEM
class MaskedEvent(nn.Module):
    """BERT-style masked event modeling: mask `rate` of events (80/10/10), optionally in
    contiguous spans or whole timestamps, predict the original token."""
    needs_causal = False

    def __init__(self, d, vocab, rate=0.15, span=1, whole_timestamp=False):
        super().__init__()
        self.vocab, self.rate, self.span, self.whole_ts = vocab, rate, span, whole_timestamp
        self.head = nn.Linear(d, vocab.size)

    def corrupt(self, batch, gen):
        tok, valid = batch["tokens"], batch["valid"]
        B, L = tok.shape
        cand = valid.clone()
        cand[:, 0] = False  # never mask the gender token
        if self.whole_ts:
            # mask all events sharing a timestamp with a sampled anchor
            t = batch["t"]
            anchor = (torch.rand(B, L, device=tok.device, generator=gen) < self.rate / 3) & cand
            same = (t[:, :, None] == t[:, None, :]) & anchor[:, :, None]
            m = same.any(1) & cand
        elif self.span > 1:
            start = (torch.rand(B, L, device=tok.device, generator=gen) < self.rate / self.span) & cand
            m = start.clone()
            for k in range(1, self.span):
                m[:, k:] |= start[:, :-k]
            m &= cand
        else:
            m = (torch.rand(B, L, device=tok.device, generator=gen) < self.rate) & cand
        r = torch.rand(B, L, device=tok.device, generator=gen)
        new = tok.clone()
        new[m & (r < 0.8)] = self.vocab.MASK
        rnd = m & (r >= 0.8) & (r < 0.9)
        new[rnd] = torch.randint(self.vocab.n_special, self.vocab.size, (int(rnd.sum()),), device=tok.device, generator=gen)
        b = dict(batch)
        b["tokens"], b["mlm_mask"], b["orig_tokens"] = new, m, tok
        return b

    def forward(self, h, batch, model):
        m = batch["mlm_mask"]
        if m.sum() == 0:
            return h.sum() * 0, {"mem": 0.0}
        logits = self.head(h[m]).float()
        l = F.cross_entropy(logits, batch["orig_tokens"][m])
        return l, {"mem": l.item()}


# --------------------------------------------------------------------------- MOTOR / TTE
TTE_BINS_DAYS = [0.0, 1 / 24, 6 / 24, 1.0, 3.0, 7.0, 30.0, 90.0, 365.0, 1e9]


class TimeToEvent(nn.Module):
    """MOTOR piecewise-exponential time-to-event pretraining over the K most frequent base
    codes, censored at the end of the subject's record. Targets built in the data thread from
    the full future record; loss on `n_pos` sampled positions per window."""
    needs_causal = True

    def __init__(self, d, vocab, K=256, n_pos=64, rank=64, bins=TTE_BINS_DAYS):
        super().__init__()
        self.vocab, self.K, self.n_pos = vocab, K, n_pos
        freq = np.load(_freq_path(), allow_pickle=False) if _freq_exists() else None
        order = np.argsort(-freq) if freq is not None else np.arange(vocab.n_base)
        order = [b for b in order if b >= 3][:K]  # skip pad/mask/unk bases
        self.register_buffer("codes", torch.tensor(order, dtype=torch.long), persistent=False)
        self.codes_np = np.asarray(order)
        self.code_slot = -np.ones(vocab.n_base, np.int64)
        self.code_slot[self.codes_np] = np.arange(len(order))
        self.bins = torch.tensor(bins, dtype=torch.float32)
        nb = len(bins) - 1
        self.nb, self.rank = nb, rank
        self.proj = nn.Linear(d, nb * rank)
        self.task = nn.Linear(rank, K)
        self.time_bias = nn.Parameter(torch.zeros(1, nb, K))
        if freq is not None:  # init bias at log2 of the marginal event rate (per day)
            rate = np.maximum(freq[order] / max(freq.sum(), 1) * 20.0, 1e-6)
            self.task.bias.data = torch.log2(torch.tensor(rate, dtype=torch.float32))

    def extra(self, rec):
        L = rec.window["tokens"].shape[0]
        n_valid = int(rec.window["valid"].sum())
        pos = rec.rng.choice(n_valid, size=self.n_pos, replace=n_valid < self.n_pos)
        t_pos = rec.window_days[pos]  # absolute days at those positions
        fut_days = rec.days[rec.start:]
        fut_slot = self.code_slot[rec.vocab.tok2base[rec.tokens[rec.start:]]]
        keep = fut_slot >= 0
        fd, fs = fut_days[keep], fut_slot[keep]
        end_day = rec.days[-1]
        order = np.lexsort((fd, fs))
        BIG = 1e6
        keyv = fs[order] * BIG + (fd[order] - rec.days[rec.start])
        q = (np.arange(self.K)[None, :] * BIG + (t_pos - rec.days[rec.start])[:, None])
        j = np.searchsorted(keyv, q.ravel(), side="right").reshape(q.shape)
        jj = np.minimum(j, len(keyv) - 1) if len(keyv) else np.zeros_like(j)
        hit = (j < len(keyv)) & (np.floor(keyv[jj] / BIG + 1e-9) == np.arange(self.K)[None, :]) if len(keyv) else np.zeros(q.shape, bool)
        nxt = keyv[jj] - np.arange(self.K)[None, :] * BIG + rec.days[rec.start] if len(keyv) else np.zeros(q.shape)
        tte = np.where(hit, nxt - t_pos[:, None], end_day - t_pos[:, None])
        return {"tte_pos": pos.astype(np.int64), "tte_time": np.maximum(tte, 1e-4).astype(np.float32),
                "tte_event": hit}

    def forward(self, h, batch, model):
        pos = batch["tte_pos"]
        hp = torch.gather(h, 1, pos[..., None].expand(-1, -1, h.shape[-1]))  # B,P,d
        B, P, _ = hp.shape
        z = self.proj(hp).view(B, P, self.nb, self.rank)
        logits = self.task(_rmsnorm(z)) + self.time_bias  # B,P,nb,K   (log2 hazard per day)
        bins = self.bins.to(h.device)
        t = batch["tte_time"][:, :, None, :]  # B,P,1,K
        lo, hi = bins[:-1].view(1, 1, -1, 1), bins[1:].view(1, 1, -1, 1)
        in_bin = (t.clamp(max=hi) - lo).clamp(min=0)  # time at risk in each bin
        is_ev = batch["tte_event"][:, :, None, :] & (t > lo) & (t <= hi)
        logits = logits.float()
        surv = torch.exp2(logits) * in_bin
        ev = -math.log(2) * torch.where(is_ev, logits, torch.zeros_like(logits))
        l = (surv + ev).sum((-1, -2)).mean() / self.K
        return l, {"tte": l.item()}


def _freq_path():
    from ..data import CACHE
    import os
    return os.path.join(CACHE, "base_freq.npy")


def _freq_exists():
    import os
    return os.path.exists(_freq_path())


def ensure_base_freq(site, vocab):
    """Base-code frequencies on train subjects (used to pick MOTOR / bag targets)."""
    if _freq_exists():
        return
    tr = np.where(site.split == "train")[0]
    cnt = np.zeros(vocab.n_base, np.int64)
    for i in tr[::5]:
        a, b = site.offsets[i], site.offsets[i + 1]
        cnt += np.bincount(vocab.tok2base[np.asarray(site.tokens[a:b], dtype=np.int64)], minlength=vocab.n_base)
    np.save(_freq_path(), cnt)


# --------------------------------------------------------------------------- future bag
class FutureBag(nn.Module):
    """Multi-label prediction of which base codes occur in (t, t+horizon] days."""
    needs_causal = True

    def __init__(self, d, vocab, horizon=1.0, n_pos=32):
        super().__init__()
        self.vocab, self.h, self.n_pos = vocab, horizon, n_pos
        self.head = nn.Linear(d, vocab.n_base)

    def extra(self, rec):
        n_valid = int(rec.window["valid"].sum())
        pos = rec.rng.choice(n_valid, size=self.n_pos, replace=n_valid < self.n_pos)
        t = rec.window_days[pos]
        fd = rec.days[rec.start:]
        fb = rec.vocab.tok2base[rec.tokens[rec.start:]]
        Y = np.zeros((self.n_pos, self.vocab.n_base), bool)
        lo = np.searchsorted(fd, t, side="right")
        hi = np.searchsorted(fd, t + self.h, side="right")
        for k in range(self.n_pos):
            Y[k, fb[lo[k]:hi[k]]] = True
        return {f"bag{self.h}_pos": pos.astype(np.int64), f"bag{self.h}_y": Y}

    def forward(self, h, batch, model):
        pos = batch[f"bag{self.h}_pos"]
        hp = torch.gather(h, 1, pos[..., None].expand(-1, -1, h.shape[-1]))
        l = F.binary_cross_entropy_with_logits(self.head(hp).float(), batch[f"bag{self.h}_y"].float())
        return l, {f"bag{self.h}": l.item()}


# --------------------------------------------------------------------------- time gap
class NextGap(nn.Module):
    """Regress log1p(hours) to the next event (causal)."""
    needs_causal = True

    def __init__(self, d, vocab):
        super().__init__()
        self.head = nn.Linear(d, 1)

    def forward(self, h, batch, model):
        y = torch.log1p(batch["dt"][:, 1:])
        p = self.head(h[:, :-1]).squeeze(-1).float()
        l = masked_mean(F.smooth_l1_loss(p, y, reduction="none"), batch["valid"][:, 1:])
        return l, {"gap": l.item()}


# --------------------------------------------------------------------------- contrastive
class Contrastive(nn.Module):
    """InfoNCE between pooled representations of two random-masked views of each window.
    Costs one extra backbone forward (charged to the budget)."""
    needs_causal = False

    def __init__(self, d, vocab, drop=0.3, temp=0.1):
        super().__init__()
        self.vocab, self.drop, self.temp = vocab, drop, temp
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))

    def _view(self, batch, gen):
        b = dict(batch)
        m = (torch.rand(batch["tokens"].shape, device=batch["tokens"].device, generator=gen) < self.drop) & batch["valid"]
        m[:, 0] = False
        b["tokens"] = batch["tokens"].masked_fill(m, self.vocab.MASK)
        return b

    def forward(self, h, batch, model, attn="bidir", gen=None):
        v = self._view(batch, gen)
        h2 = model(tokens=v["tokens"], age=v["age"], dt=v["dt"], valid=v["valid"], attn=attn)
        m = batch["valid"].float()[..., None]
        z1 = F.normalize(self.proj((h * m).sum(1) / m.sum(1)), dim=-1).float()
        z2 = F.normalize(self.proj((h2 * m).sum(1) / m.sum(1)), dim=-1).float()
        logits = z1 @ z2.T / self.temp
        y = torch.arange(len(z1), device=z1.device)
        l = 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))
        return l, {"nce": l.item()}


REGISTRY = {"ntp": NextToken, "mem": MaskedEvent, "tte": TimeToEvent, "bag": FutureBag,
            "gap": NextGap, "nce": Contrastive}
