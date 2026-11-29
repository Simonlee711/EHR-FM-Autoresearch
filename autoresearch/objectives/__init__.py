import importlib

NAMED = {
    "clmbr": "baselines.CLMBR",
    "motor": "baselines.MOTOR",
    "mem": "baselines.MEM",
    "candidate": "candidate.Candidate",
}


def load_objective(name, d, vocab):
    """name: one of NAMED, 'random:<seed>', 'composed:<json>', or 'discovered.<module>.<Class>'."""
    import json
    if name.startswith("random:"):
        from .random_search import RandomObjective
        return RandomObjective(d, vocab, seed=int(name.split(":", 1)[1]))
    if name.startswith("composed:"):
        from .composed import ComposedObjective
        return ComposedObjective(d, vocab, **json.loads(name.split(":", 1)[1]))
    path = NAMED.get(name, name)
    mod, cls = path.rsplit(".", 1)
    m = importlib.import_module(f"autoresearch.objectives.{mod}")
    return getattr(m, cls)(d, vocab)
