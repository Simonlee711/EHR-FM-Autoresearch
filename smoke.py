"""Smoke-test objectives: one fwd/bwd on a small batch. usage: python smoke.py [names...]"""
import sys, glob, os, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autoresearch.data import Vocab, Site, to_torch, PretrainSampler
from autoresearch.model import Backbone, CountingBackbone
from autoresearch.objectives import load_objective
V = Vocab(); S = Site("mimic"); dev = torch.device("mps")
names = sys.argv[1:] or sorted(f"discovered.{os.path.basename(p)[:-3]}.Candidate" for p in glob.glob("autoresearch/objectives/discovered/o*.py"))
for name in names:
    try:
        bb = Backbone(V.size, "xs").to(dev); m = CountingBackbone(bb); o = load_objective(name, bb.d, V).to(dev)
        smp = PretrainSampler(S, 8, 0, sample_extra=o.sample_extra, vocab=V)
        t = time.time()
        for step in range(2):
            b = to_torch(smp.next(), dev)
            with torch.autocast("mps", dtype=torch.bfloat16):
                l, lg = o.loss(m, b, 0.5)
            l.backward()
        smp.close()
        nh = sum(p.numel() for p in o.parameters() if p.requires_grad)
        print(f"OK   {name:48s} {o.attn:6s} loss={l.item():.3f} tok/fwd={m.tokens_seen/2/4096:.1f} heads={nh/1e6:.2f}M {time.time()-t:.1f}s")
    except Exception as e:
        import traceback; print(f"FAIL {name}: {type(e).__name__}: {e}"); traceback.print_exc(limit=3)
