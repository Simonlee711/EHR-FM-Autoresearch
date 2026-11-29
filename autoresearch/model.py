"""FIXED backbone (not editable by the research agent).

Pre-norm transformer over event tokens with
  * token embedding + continuous-time embedding (age, log inter-event gap)
  * rotary position embedding over token index
  * attention mode chosen per call: "causal" or "bidir" (same weights; the objective
    declares which mode it pretrains with, and the same mode is used for evaluation)

Size presets define the parameter-budget scaling axis. `params` = all backbone params
(embeddings included); heads created by objectives are not part of the backbone and are
discarded after pretraining.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {
    #        d_model, n_layer, n_head
    "xs": (128, 4, 4),       # ~1M
    "s": (256, 6, 4),        # ~5M
    "m": (384, 8, 6),        # ~15M
    "l": (512, 12, 8),       # ~38M
    "xl": (768, 12, 12),     # ~86M
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x, cos, sin, mask):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class Backbone(nn.Module):
    N_TIME_FREQ = 8

    def __init__(self, vocab_size, size="xs", max_len=512):
        super().__init__()
        d, n, h = SIZES[size]
        self.d, self.size_name = d, size
        self.tok = nn.Embedding(vocab_size, d)
        self.time = nn.Linear(2 + 4 * self.N_TIME_FREQ, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(n)])
        self.norm = RMSNorm(d)
        hd = d // h
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.arange(max_len).float()[:, None] * inv[None]
        self.register_buffer("cos", ang.cos()[None, None], persistent=False)
        self.register_buffer("sin", ang.sin()[None, None], persistent=False)
        freqs = torch.logspace(-1, 3, self.N_TIME_FREQ)  # periods: hours .. years scale
        self.register_buffer("freqs", freqs, persistent=False)
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * n))
            nn.init.normal_(b.fc2.weight, std=0.02 / math.sqrt(2 * n))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def time_features(self, age, dt):
        la = age[..., None] * 365.25 * 24 / self.freqs  # age in hours / period
        ld = torch.log1p(dt)[..., None] / self.freqs.log1p()
        return torch.cat([age[..., None] / 100.0, torch.log1p(dt)[..., None] / 5.0,
                          la.sin(), la.cos(), ld.sin(), ld.cos()], -1)

    def embed(self, tokens, age, dt):
        return self.tok(tokens) + self.time(self.time_features(age, dt))

    def forward(self, tokens=None, age=None, dt=None, valid=None, attn="causal", x=None, **_):
        """Returns final normalised hidden states [B, L, d].
        Pass `x` to supply pre-computed input embeddings (e.g. from `embed` with noise)."""
        if x is None:
            x = self.embed(tokens, age, dt)
        B, L, _ = x.shape
        mask = None
        if valid is not None:
            mask = valid[:, None, None, :]
        if attn == "causal":
            c = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()[None, None]
            mask = c if mask is None else (mask & c)
        elif attn != "bidir":
            raise ValueError(attn)
        cos, sin = self.cos[..., :L, :], self.sin[..., :L, :]
        for b in self.blocks:
            x = b(x, cos, sin, mask)
        return self.norm(x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class CountingBackbone(nn.Module):
    """Wraps the backbone and counts tokens processed (B*L per forward call). The compute
    budget of every pretraining run is expressed in these backbone-tokens, so objectives
    that use several views / teacher passes pay for them."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.tokens_seen = 0

    def forward(self, *a, **k):
        x = k.get("x")
        t = k.get("tokens") if x is None else x
        if t is None and a:
            t = a[0]
        self.tokens_seen += t.shape[0] * t.shape[1]
        return self.backbone(*a, **k)

    def embed(self, *a, **k):
        return self.backbone.embed(*a, **k)

    @property
    def d(self):
        return self.backbone.d
