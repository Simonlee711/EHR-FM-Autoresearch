"""FIXED pretraining loop + FM featurizer.

Budget is in backbone-tokens (B x L per forward, including extra views / teacher passes),
so objectives are compared at equal compute regardless of how they spend it.
"""
import json, math, os, time
import numpy as np
import torch

from .data import Site, Vocab, PretrainSampler, prediction_windows, to_torch, CONTEXT_LEN
from .model import Backbone, CountingBackbone, SIZES
from .model_mamba import make_backbone
from .objectives import load_objective
from .objectives.base import HEAD_PARAM_CAP
from .objectives.components import ensure_base_freq

# micro-batch (gradient accumulation) for big models to bound memory; effective batch unchanged
MICRO = {"l": 16, "xl": 8, "m_mamba": 16, "l_mamba": 8, "xl_mamba": 4}
BASE_LR = {"xs": 1e-3, "s": 8e-4, "m": 6e-4, "l": 4e-4, "xl": 3e-4,
           # Mamba-2 runs use the LR of the transformer preset with the same d_model
           "xs_mamba": 1e-3, "s_mamba": 8e-4, "m_mamba": 6e-4, "l_mamba": 4e-4, "xl_mamba": 3e-4}


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pretrain(objective, size="xs", budget_tokens=2_000_000, seed=0, site="mimic", log_every=50,
             verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    V = Vocab()
    S = Site(site)
    ensure_base_freq(S, V)
    bb = make_backbone(V.size, size, CONTEXT_LEN).to(dev)
    model = CountingBackbone(bb)
    obj = load_objective(objective, bb.d, V).to(dev)
    n_bb = bb.n_params()
    n_head = sum(p.numel() for p in obj.parameters() if p.requires_grad)
    if n_head > HEAD_PARAM_CAP * n_bb:
        raise ValueError(f"objective heads ({n_head:,}) exceed cap ({HEAD_PARAM_CAP}x backbone = {n_bb:,})")
    params = list(bb.parameters()) + [p for p in obj.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    base_lr = BASE_LR[size] * obj.lr_scale
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": obj.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=base_lr, betas=(0.9, 0.95))
    sampler = PretrainSampler(S, obj.batch_size, seed, sample_extra=obj.sample_extra, vocab=V)
    t0, step, hist = time.time(), 0, []
    use_amp = dev.type in ("cuda", "mps")
    while model.tokens_seen < budget_tokens:
        progress = model.tokens_seen / budget_tokens
        for g in opt.param_groups:
            g["lr"] = base_lr * obj.lr_schedule(progress)
        batch = to_torch(sampler.next(), dev)
        opt.zero_grad(set_to_none=True)
        mb = MICRO.get(size, obj.batch_size)
        n_chunks = max(1, obj.batch_size // mb)
        for c in range(n_chunks):
            sub = {k: v[c * mb:(c + 1) * mb] for k, v in batch.items()} if n_chunks > 1 else batch
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, logs = obj.loss(model, sub, progress)
            if not torch.isfinite(loss):
                sampler.close()
                raise FloatingPointError(f"non-finite loss at step {step}: {logs}")
            (loss / n_chunks).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if dev.type == "mps" and step % 50 == 0:
            torch.mps.empty_cache()  # release cached blocks (dynamic-shape objectives otherwise grow the pool)
        if step % log_every == 0 or model.tokens_seen >= budget_tokens:
            el = time.time() - t0
            rec = dict(step=step, tokens=model.tokens_seen, loss=float(loss.item()), tok_s=model.tokens_seen / el, **logs)
            hist.append(rec)
            if verbose:
                print(f"  step {step:5d} tok {model.tokens_seen/1e6:7.2f}M loss {loss.item():.4f} "
                      f"{' '.join(f'{k}={v:.3f}' for k, v in logs.items())} {rec['tok_s']/1e3:.1f}k tok/s", flush=True)
    sampler.close()
    info = dict(objective=objective, size=size, backbone_params=n_bb, head_params=n_head, budget_tokens=budget_tokens,
                tokens_seen=model.tokens_seen, steps=step, train_time_s=time.time() - t0, attn=obj.attn,
                final_loss=hist[-1]["loss"] if hist else float("nan"),
                spec=getattr(obj, "spec_json", None) or json.dumps(getattr(obj, "spec", None)))
    return bb.eval(), obj.attn, info


def fm_featurizer(backbone, attn, batch_size=None):
    """FIXED representation: concat(last valid hidden state, mean over valid hidden states)."""
    dev = next(backbone.parameters()).device
    if batch_size is None:
        batch_size = {"l": 32, "xl": 16, "l_mamba": 32, "xl_mamba": 16}.get(getattr(backbone, "size_name", ""), 128)

    @torch.no_grad()
    def featurize(site, subject_ids, pred_days):
        outs = []
        for i in range(0, len(subject_ids), batch_size):
            w = prediction_windows(site, subject_ids[i:i + batch_size], pred_days[i:i + batch_size])
            b = to_torch(w, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type in ("cuda", "mps")):
                h = backbone(tokens=b["tokens"], age=b["age"], dt=b["dt"], valid=b["valid"], attn=attn).float()
            v = b["valid"].float()[..., None]
            last = h[torch.arange(h.shape[0], device=dev), b["valid"].sum(1) - 1]
            mean = (h * v).sum(1) / v.sum(1)
            outs.append(torch.cat([last, mean], -1).cpu().numpy())
            if dev.type == "mps" and (i // batch_size) % 50 == 0:
                torch.mps.empty_cache()
        return np.concatenate(outs).astype(np.float32)
    return featurize


def save_checkpoint(backbone, attn, info, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": backbone.state_dict(), "attn": attn, "info": info}, path)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu")
    V = Vocab()
    bb = make_backbone(V.size, ck["info"]["size"], CONTEXT_LEN)
    bb.load_state_dict(ck["state_dict"])
    return bb.to(device()).eval(), ck["attn"], ck["info"]
