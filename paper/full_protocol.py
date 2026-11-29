"""Full FoMoH protocol results (written by `run.py evalckpt` to results/full/ckpt-<run_id>-<site>.parquet).

Helpers used by make_figures.py: load the per-checkpoint results, average over probe repeats, and summarise a
(pretraining site, evaluation site, size) setting with the task-mean AUROC at each N and its standard error.
"""
import glob, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, ROOT)
from autoresearch.tasks import PAPER_TASKS, LABS  # noqa: E402

NS = [100, 1000, 10000, 100000]
NL = {100: "A", 1000: "B", 10000: "C", 100000: "D"}  # macro-safe labels for N
ORDER = ["o050", "o049", "o054", "clmbr", "mem", "motor"]
SITE = {"mimic": "MIMIC-IV", "eicu": "eICU-CRD", "nwicu": "NWICU"}
FAIR = ["auroc_gap_sex", "auroc_gap_utilization"]   # groups named in the setup section


def short(obj):
    o = obj.replace("discovered.", "").replace(".Candidate", "")
    return o.split("_")[0] if o.startswith("o0") else o


def load():
    idx = pd.read_csv(os.path.join(ROOT, "results", "runs.tsv"), sep="\t").drop_duplicates("run_id", keep="last")
    meta = idx.set_index("run_id")
    out = []
    for p in glob.glob(os.path.join(ROOT, "results", "full", "ckpt-*.parquet")):
        d = pd.read_parquet(p)
        rid = d.run_id.iloc[0]
        if rid not in meta.index:
            continue
        m = meta.loc[rid]
        d["obj"] = short(m.objective)
        d["size"] = m["size"]
        d["budget"] = int(m.budget_tokens)
        d["pre"] = m.pretrain_site if isinstance(m.pretrain_site, str) and m.pretrain_site else "mimic"
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d = d[d.obj.isin(ORDER) & (d.budget == 32_000_000)]
    return d


def per_task(d):
    """Mean over probe repeats -> one row per checkpoint x site x task x N."""
    keys = ["obj", "size", "pre", "site", "task", "n_requested"]
    return d.groupby(keys).mean(numeric_only=True).reset_index()


def block(s, pre, site, size):
    """Summary rows for one (pretraining site, evaluation site, size) setting."""
    g = s[(s.pre == pre) & (s.site == site) & (s["size"] == size)]
    rows = {}
    for o in ORDER:
        h = g[g.obj == o]
        if h.empty:
            continue
        ph = h[h.task.isin(PAPER_TASKS)]
        r = {}
        for n in NS:
            x = ph[ph.n_requested == n]
            r[n] = x.auroc.mean()
            # s.e. of the task-mean from per-task bootstrap s.d. (tasks treated as independent)
            r[f"se{n}"] = np.sqrt((x.auroc_std ** 2).sum()) / max(len(x), 1)
        top = ph[ph.n_requested == ph.n_requested.max()]
        r["labs"] = h[h.task.isin(LABS) & (h.n_requested == h.n_requested.max())].auroc.mean()
        r["ece"] = top.ece.mean()
        r["fair"] = top[FAIR].mean(axis=1).mean()
        r["ntask"] = top.task.nunique()
        rows[o] = r
    return rows
