"""Agent helper library (agent-written): EMA teachers, latent predictors, code hierarchy,
second-window sampling. Not used by the baseline objectives."""
import copy, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base import Objective, masked_mean
from ...model import Block


def fwd(model, b, attn, tokens=None, valid=None, age=None, dt=None):
    return model(tokens=b["tokens"] if tokens is None else tokens, age=b["age"] if age is None else age,
                 dt=b["dt"] if dt is None else dt, valid=b["valid"] if valid is None else valid, attn=attn)


def pool(h, valid):
    m = valid.float()[..., None]
    return (h * m).sum(1) / m.sum(1).clamp_min(1)


def gather_pos(h, pos):
    return torch.gather(h, 1, pos[..., None].expand(-1, -1, h.shape[-1]))


def sample_positions(rec, n, lo=1, hi_margin=0):
    nv = int(rec.window["valid"].sum())
    hi = max(nv - hi_margin, lo + 1)
    return rec.rng.integers(lo, hi, size=n).astype(np.int64)


# ------------------------------------------------------------------ EMA teacher
class EMATeacher:
    """EMA copy of the backbone. Every teacher forward is charged to the token budget."""

    def __init__(self, tau0=0.996, tau1=0.9999):
        self.t, self.tau0, self.tau1 = None, tau0, tau1

    @torch.no_grad()
    def update(self, model, progress):
        s = model.backbone
        if self.t is None:
            self.t = copy.deepcopy(s).eval()
            for p in self.t.parameters():
                p.requires_grad_(False)
            return
        tau = self.tau0 + (self.tau1 - self.tau0) * progress
        for pt, ps in zip(self.t.parameters(), s.parameters()):
            pt.lerp_(ps.detach(), 1 - tau)

    @torch.no_grad()
    def __call__(self, model, b, attn, top_k=1, tokens=None, valid=None):
        model.tokens_seen += b["tokens"].shape[0] * b["tokens"].shape[1]
        if top_k == 1:
            return fwd(self.t, b, attn, tokens=tokens, valid=valid).float()
        outs = []
        hooks = [blk.register_forward_hook(lambda m, i, o: outs.append(o)) for blk in self.t.blocks[-top_k:]]
        fwd(self.t, b, attn, tokens=tokens, valid=valid)
        for h in hooks:
            h.remove()
        return torch.stack([F.layer_norm(o.float(), o.shape[-1:]) for o in outs]).mean(0)


# ------------------------------------------------------------------ latent predictor
class Predictor(nn.Module):
    """Narrow transformer predictor (I-JEPA style) with its own RoPE."""

    def __init__(self, d, width=None, n_layers=2, heads=4, max_len=512):
        super().__init__()
        w = width or max(d // 2, 64)
        self.inp, self.out = nn.Linear(d, w), nn.Linear(w, d)
        self.mask_tok = nn.Parameter(torch.zeros(w))
        nn.init.normal_(self.mask_tok, std=0.02)
        self.blocks = nn.ModuleList([Block(w, heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(w)
        hd = w // heads
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.arange(max_len).float()[:, None] * inv[None]
        self.register_buffer("cos", ang.cos()[None, None], persistent=False)
        self.register_buffer("sin", ang.sin()[None, None], persistent=False)

    def forward(self, h, is_target, time_emb, valid, causal=False):
        x = self.inp(h)
        x = torch.where(is_target[..., None], self.mask_tok + self.inp(time_emb), x)
        L = x.shape[1]
        mask = valid[:, None, None, :]
        if causal:
            mask = mask & torch.ones(L, L, dtype=torch.bool, device=x.device).tril()[None, None]
        for b in self.blocks:
            x = b(x, self.cos[..., :L, :], self.sin[..., :L, :], mask)
        return self.out(self.norm(x))


# ------------------------------------------------------------------ code hierarchy
def hierarchy(vocab):
    """base -> level1 (domain + ICD chapter / ATC anatomical group) and level2 (ICD 2-char /
    ATC therapeutic subgroup / measurement)."""
    l1, l2 = [], []
    for b in vocab.base_names:
        parts = b.split("//")
        if parts[0] == "DX" and len(parts) > 1:
            l1.append("DX:" + parts[1][:1]); l2.append("DX:" + parts[1][:2])
        elif parts[0] == "MED" and len(parts) > 1:
            l1.append("MED:" + parts[1][:1]); l2.append("MED:" + parts[1][:3])
        elif parts[0] in ("LAB", "VITAL"):
            l1.append(parts[0]); l2.append(b)
        else:
            l1.append("EVT"); l2.append(b)
    u1 = {k: i for i, k in enumerate(dict.fromkeys(l1))}
    u2 = {k: i for i, k in enumerate(dict.fromkeys(l2))}
    return np.array([u1[k] for k in l1]), np.array([u2[k] for k in l2]), len(u1), len(u2)


def nv_map(vocab):
    """token id -> id of the same measurement with no value (for value-only masking)."""
    out = np.arange(vocab.size)
    for i, t in enumerate(vocab.tokens):
        if "|q" in t:
            out[i] = vocab.id[t.split("|")[0] + "|nv"]
    return out


# ------------------------------------------------------------------ second window
def second_window(rec, L=512, disjoint=True):
    """Another window from the same subject (prefers non-overlapping)."""
    n = len(rec.tokens)
    span = L - 1
    if disjoint and n > 2 * span:
        cands = [s for s in (rec.rng.integers(0, n - span + 1) for _ in range(8)) if abs(s - rec.start) >= span]
        st = int(cands[0]) if cands else int(rec.rng.integers(0, n - span + 1))
    else:
        st = int(rec.rng.integers(0, max(n - span, 0) + 1))
    en = min(st + span, n)
    tok, day = rec.tokens[st:en], rec.days[st:en]
    birth = rec.window_days[0] - rec.window["age"][0] * 365.25
    k = len(tok) + 1
    out = {"w2_tokens": np.zeros(L, np.int64), "w2_age": np.zeros(L, np.float32), "w2_dt": np.zeros(L, np.float32),
           "w2_valid": np.zeros(L, bool)}
    out["w2_tokens"][0] = rec.window["tokens"][0]
    out["w2_tokens"][1:k] = tok
    df = np.concatenate([[day[0]], day])
    out["w2_age"][:k] = (df - birth) / 365.25
    out["w2_dt"][1:k] = np.maximum(np.diff(df), 0) * 24
    out["w2_valid"][:k] = True
    return out


def info_nce(a, b, temp=0.1):
    a, b = F.normalize(a.float(), dim=-1), F.normalize(b.float(), dim=-1)
    logits = a @ b.T / temp
    y = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def vicreg(z1, z2, sim=25.0, var=25.0, cov=1.0):
    z1, z2 = z1.float(), z2.float()
    inv = F.mse_loss(z1, z2)
    def vc(z):
        z = z - z.mean(0)
        std = torch.sqrt(z.var(0) + 1e-4)
        c = (z.T @ z) / (len(z) - 1)
        off = c - torch.diag(torch.diag(c))
        return F.relu(1 - std).mean(), off.pow(2).sum() / z.shape[1]
    v1, c1 = vc(z1); v2, c2 = vc(z2)
    return sim * inv + var * (v1 + v2) + cov * (c1 + c2)
