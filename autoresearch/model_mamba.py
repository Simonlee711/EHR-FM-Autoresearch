"""Mamba-2 backbone (architecture-transfer experiment; not used by the search).

Drop-in replacement for model.Backbone: same token + continuous-time embedding, same
forward signature and output ([B, L, d] final normalised hidden states), so objectives,
the pretraining loop and the FM featurizer are unchanged. Attention is replaced by a
Mamba-2 selective state-space mixer (SSD, Dao & Gu 2024), written in plain PyTorch with
the chunked matmul form of the scan (no CUDA kernels; runs on MPS / CPU).

  attn="causal"  forward scan only
  attn="bidir"   weight-tied bidirectional scan (forward + reversed, summed; as in Caduceus),
                 so causal and bidirectional objectives use the same parameters, like the
                 transformer's per-call attention mode.

Padding (valid=False, right-padded) is zeroed before every mixer, so padded positions add
nothing to the state in either direction.

Sizes: same d_model as the transformer preset, twice the layers (one Mamba-2 block has
about half the parameters of an attention + MLP block), which matches parameter counts.
xl_mamba (d=768, 23 layers) is close to the "mamba-tiny" EHR model of Context Clues (Wornow et al.
2024, arXiv 2412.16178; d=768, 24 layers, Mamba-1), which also used one learning rate across
architectures. Mamba-2 is used here because its chunked scan is matmul-based and runs on MPS
(Mamba-1 without CUDA kernels falls back to a sequential scan).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import RMSNorm, Backbone

#           d_model, n_layer   (same d as the transformer preset; layers set to match its parameter count)
MAMBA_SIZES = {"xs_mamba": (128, 7), "s_mamba": (256, 12), "m_mamba": (384, 15), "l_mamba": (512, 24), "xl_mamba": (768, 23)}
CHUNK = 64


def segsum(x):
    """x [..., T] -> [..., T, T] with out[i, j] = sum_{k=j+1..i} x[k] (i >= j), -inf above the diagonal."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)
    m1 = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1)
    x = x.masked_fill(~m1, 0)
    s = torch.cumsum(x, dim=-2)
    m0 = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), 0)
    return s.masked_fill(~m0, -torch.inf)


def ssd(X, A, B, C, chunk=CHUNK):
    """Chunked SSD scan, B and C shared across heads (ngroups=1), written as batched matmuls.
    X [b,l,h,p] (already * dt), A [b,l,h] (already * dt), B, C [b,l,n]."""
    b, l, h, p = X.shape
    pad = (-l) % chunk
    if pad:
        X = F.pad(X, (0, 0, 0, 0, 0, pad)); B = F.pad(B, (0, 0, 0, pad)); C = F.pad(C, (0, 0, 0, pad))
        A = F.pad(A, (0, 0, 0, pad))
    c = X.shape[1] // chunk
    X = X.reshape(b, c, chunk, h, p).permute(0, 3, 1, 2, 4)        # b h c l p
    B, C = B.reshape(b, c, chunk, -1), C.reshape(b, c, chunk, -1)  # b c l n
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)             # b h c l
    Acs = torch.cumsum(A, -1)
    CB = C @ B.transpose(-1, -2)                                   # b c l s
    Y = (CB[:, None] * torch.exp(segsum(A))) @ X                   # b h c l p
    decay = torch.exp(Acs[..., -1:] - Acs)                         # b h c l
    states = (X * decay[..., None]).transpose(-1, -2) @ B[:, None] # b h c p n
    states = torch.cat([torch.zeros_like(states[:, :, :1]), states], 2)
    dchunk = torch.exp(segsum(F.pad(Acs[..., -1], (1, 0))))        # b h c+1 c+1
    states = torch.einsum("bhzc,bhcpn->bhzpn", dchunk, states)[:, :, :-1]
    Y = Y + (C[:, None] @ states.transpose(-1, -2)) * torch.exp(Acs)[..., None]
    return Y.permute(0, 2, 3, 1, 4).reshape(b, c * chunk, h, p)[:, :l]


class Mamba2Mixer(nn.Module):
    def __init__(self, d, expand=2, headdim=64, d_state=64, d_conv=4):
        super().__init__()
        self.ed, self.nh, self.p, self.n = expand * d, expand * d // headdim, headdim, d_state
        conv_ch = self.ed + 2 * d_state
        self.in_proj = nn.Linear(d, 2 * self.ed + 2 * d_state + self.nh, bias=False)
        self.conv = nn.Conv1d(conv_ch, conv_ch, d_conv, groups=conv_ch, padding=d_conv - 1)
        dt = torch.exp(torch.rand(self.nh) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nh).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.nh))
        self.norm = RMSNorm(self.ed)
        self.out_proj = nn.Linear(self.ed, d, bias=False)

    def forward(self, u, keep):
        """u [B, L, d] (normalised, padding zeroed); keep [B, L, 1] float or None."""
        Bsz, L, _ = u.shape
        z, xBC, dt = torch.split(self.in_proj(u), [self.ed, self.ed + 2 * self.n, self.nh], -1)
        xBC = F.silu(self.conv(xBC.transpose(1, 2))[..., :L].transpose(1, 2))
        x, Bm, Cm = torch.split(xBC, [self.ed, self.n, self.n], -1)
        if keep is not None:
            x = x * keep
        with torch.autocast(u.device.type, enabled=False):
            x, Bm, Cm, dt = x.float(), Bm.float(), Cm.float(), dt.float()
            dt = F.softplus(dt + self.dt_bias)  # B L h
            A = -torch.exp(self.A_log.float())
            xh = x.view(Bsz, L, self.nh, self.p)
            y = ssd(xh * dt[..., None], A * dt, Bm, Cm) + xh * self.D[:, None]
        y = y.reshape(Bsz, L, self.ed).to(z.dtype)
        return self.out_proj(self.norm(y * F.silu(z)))


class MambaBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n = RMSNorm(d)
        self.mix = Mamba2Mixer(d)

    def forward(self, x, keep, bidir):
        u = self.n(x)
        if keep is not None:
            u = u * keep
        y = self.mix(u, keep)
        if bidir:
            kr = keep.flip(1) if keep is not None else None
            y = y + self.mix(u.flip(1), kr).flip(1)
        return x + y


class MambaBackbone(Backbone):
    """Same interface as Backbone (embed / time_features / forward / n_params)."""

    def __init__(self, vocab_size, size="xl_mamba", max_len=512):
        nn.Module.__init__(self)
        d, n = MAMBA_SIZES[size]
        self.d, self.size_name, self.arch = d, size, "mamba"
        self.tok = nn.Embedding(vocab_size, d)
        self.time = nn.Linear(2 + 4 * self.N_TIME_FREQ, d)
        self.blocks = nn.ModuleList([MambaBlock(d) for _ in range(n)])
        self.norm = RMSNorm(d)
        self.register_buffer("freqs", torch.logspace(-1, 3, self.N_TIME_FREQ), persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                self._init(m)
        for b in self.blocks:
            nn.init.normal_(b.mix.out_proj.weight, std=0.02 / math.sqrt(2 * n))

    def forward(self, tokens=None, age=None, dt=None, valid=None, attn="causal", x=None, **_):
        if attn not in ("causal", "bidir"):
            raise ValueError(attn)
        if x is None:
            x = self.embed(tokens, age, dt)
        keep = valid[..., None].to(x.dtype) if valid is not None else None
        for b in self.blocks:
            x = b(x, keep, attn == "bidir")
        return self.norm(x)


def make_backbone(vocab_size, size, max_len=512):
    if size in MAMBA_SIZES:
        return MambaBackbone(vocab_size, size, max_len)
    return Backbone(vocab_size, size, max_len)
