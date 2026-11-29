"""Random objective search baseline: samples a ComposedObjective from a parameterised space
covering the same building blocks the agent starts with."""
import json
import numpy as np

from .composed import ComposedObjective


def sample_spec(seed):
    r = np.random.default_rng(seed)
    attn = r.choice(["causal", "bidir"])
    pool = ["ntp", "tte", "bag", "gap"] if attn == "causal" else ["mem", "nce"]
    k = int(r.integers(1, min(3, len(pool)) + 1))
    names = list(r.choice(pool, size=k, replace=False))
    w = r.dirichlet(np.ones(k)) * k
    comps = []
    for n, wi in zip(names, w):
        c = {"name": n, "w": round(float(wi), 3)}
        if n == "mem":
            c.update(rate=round(float(r.uniform(0.1, 0.5)), 2), span=int(r.choice([1, 1, 3, 8])),
                     whole_timestamp=bool(r.random() < 0.3))
        if n == "tte":
            c.update(K=int(r.choice([64, 256, 512])), n_pos=int(r.choice([32, 64])))
        if n == "bag":
            c.update(horizon=float(r.choice([0.25, 1.0, 7.0, 30.0])))
        if n == "nce":
            c.update(drop=round(float(r.uniform(0.1, 0.5)), 2), temp=float(r.choice([0.05, 0.1, 0.2])))
        comps.append(c)
    if attn == "bidir" and not any(c["name"] == "mem" for c in comps):
        comps.append({"name": "mem", "w": 1.0, "rate": 0.15})
    return {"attn": str(attn), "components": comps, "lr_scale": round(float(10 ** r.uniform(-0.5, 0.5)), 3)}


class RandomObjective(ComposedObjective):
    def __init__(self, d, vocab, seed=0):
        spec = sample_spec(seed)
        self_spec = json.dumps(spec)
        super().__init__(d, vocab, **spec)
        self.spec_json = self_spec
