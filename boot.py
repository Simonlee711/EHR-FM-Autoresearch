"""Test-set bootstrap for the paper's figures: 95% CIs and paired p-values for every reported score.

Resampling unit = test patient. For each site, B = 1000 Poisson(1) weights per held-out patient are drawn once
(fixed seed) and shared by every model, task, N and rep at that site, so differences between models are
paired and task means keep the within-patient correlation between tasks.

  score  = mean over tasks of [mean over N (1k, 10k) of mean over reps] AUROC   (as in runs.tsv)
  CI     = 2.5 / 97.5 percentiles of the B bootstrap scores
  p      = two-sided, from the bootstrap z statistic of the paired difference: z = d / sd_B(d)

Per-run task draws are cached in results/boot/{run_id}-{site}.parquet.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = os.path.dirname(os.path.abspath(__file__))
PRED = os.path.join(ROOT, "results", "preds")
CACHE = os.path.join(ROOT, "results", "boot")
B = 1000
_W = {}


def site_weights(site, subject_ids):
    """Poisson(1) weights [B, len(subject_ids)], a fixed function of (site, subject id)."""
    key = site
    if key not in _W:
        from autoresearch.benchmark import load_labels
        from autoresearch.tasks import PAPER_TASKS, LABS
        u = set()
        for t in list(PAPER_TASKS) + list(LABS):
            l = load_labels(site, t)
            if l is not None:
                u.update(l[l.split == "held_out"].subject_id.unique().tolist())
        u = np.array(sorted(u))
        rng = np.random.default_rng({"mimic": 11, "eicu": 12, "nwicu": 13}[site])
        _W[key] = (u, rng.poisson(1.0, size=(B, len(u))).astype(np.float32))
    u, W = _W[key]
    pos = np.searchsorted(u, subject_ids)
    assert (u[np.minimum(pos, len(u) - 1)] == subject_ids).all(), "subject outside the held-out universe"
    return W[:, pos]


def wauc(y, p, W):
    """Weighted AUROC for each row of W ([B, n]); ties count 1/2. Returns [B]."""
    o = np.argsort(p, kind="mergesort"); y, p, W = y[o], p[o], W[:, o]
    neg = W * (y == 0); pos = W * (y == 1)
    # group ties
    _, start = np.unique(p, return_index=True)
    gn = np.add.reduceat(neg, start, axis=1); gp = np.add.reduceat(pos, start, axis=1)
    below = np.concatenate([np.zeros((W.shape[0], 1), W.dtype), np.cumsum(gn, axis=1)[:, :-1]], axis=1)
    num = (gp * (below + 0.5 * gn)).sum(1)
    den = pos.sum(1) * neg.sum(1)
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def task_draws(run_id, site):
    """DataFrame index=task, columns = 'point' + 0..B-1 (AUROC averaged over reps, then N)."""
    os.makedirs(CACHE, exist_ok=True)
    c = os.path.join(CACHE, f"{run_id}-{site}.parquet")
    src = os.path.join(PRED, f"{run_id}-{site}.parquet")
    if not os.path.exists(src):
        return None
    if os.path.exists(c) and os.path.getmtime(c) >= os.path.getmtime(src):
        return pd.read_parquet(c)
    d = pd.read_parquet(src)
    out = {}
    for task, g in d.groupby("task"):
        per_n = []
        for n, gn in g.groupby("n_requested"):
            reps = []
            for r, gr in gn.groupby("rep"):
                gr = gr.sort_values("i")
                y, p = gr.y.values.astype(np.int8), gr.p.values.astype(np.float64)
                W = site_weights(site, gr.subject_id.values)
                one = np.ones((1, len(y)), np.float32)
                reps.append(np.concatenate([wauc(y, p, one), wauc(y, p, W)]))
            per_n.append(np.nanmean(reps, axis=0))
        out[task] = np.nanmean(per_n, axis=0)
    df = pd.DataFrame(out).T
    df.columns = ["point"] + [str(i) for i in range(B)]
    df.to_parquet(c)
    return df


def score(run_id, site, tasks=None):
    """(point, draws[B]) of the task-mean AUROC, or None if predictions are missing."""
    d = task_draws(run_id, site)
    if d is None:
        return None
    if tasks is not None:
        d = d.loc[[t for t in tasks if t in d.index]]
    v = d.mean(0).values
    return v[0], v[1:]


def ci(draws):
    return np.nanpercentile(draws, 2.5), np.nanpercentile(draws, 97.5)


def pval(point, draws):
    """Two-sided bootstrap-z p-value for H0: difference = 0."""
    sd = np.nanstd(draws, ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return np.nan
    return float(2 * norm.sf(abs(point) / sd))


def diff(a, b):
    """Paired difference of two score() results -> (point, draws, lo, hi, p)."""
    if a is None or b is None:
        return None
    pt, dr = a[0] - b[0], a[1] - b[1]
    lo, hi = ci(dr)
    return pt, dr, lo, hi, pval(pt, dr)


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float); n = np.sum(np.isfinite(p)); o = np.argsort(np.where(np.isfinite(p), p, np.inf))
    q = np.full_like(p, np.nan); prev = 1.0
    for k in range(n - 1, -1, -1):
        i = o[k]; prev = min(prev, p[i] * n / (k + 1)); q[i] = prev
    return q


def fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}" if p < 0.01 else f"P = {p:.2f}"


# ----------------------------------------------------------------------------- clinical-utility predictions (XL)
UTIL = os.path.join(ROOT, "results", "utility")
UTIL_RUNS = {"o050": "1118-110029-87aa", "o054": "1118-131331-5c3a", "o049": "1118-153109-c62d",
             "clmbr": "1118-015446-0c7e", "mem": "1118-061928-1c69", "motor": "1118-083635-081b"}
_UW = {}


def util_weights(site, subject_ids):
    """Clinical-utility tasks use the same 1,000 per-site patient weights as every other score."""
    return site_weights(site, subject_ids)


def util_draws(model, site, n_req="1000"):
    """Per-task AUROC draws (rep 0) for one XL utility model: index=task, columns point + 0..B-1."""
    os.makedirs(CACHE, exist_ok=True)
    c = os.path.join(CACHE, f"util-{model}-{site}-{n_req}.parquet")
    src = os.path.join(UTIL, f"pred-{UTIL_RUNS[model]}-{site}.parquet")
    if os.path.exists(c) and os.path.getmtime(c) >= os.path.getmtime(src):
        return pd.read_parquet(c)
    d = pd.read_parquet(src, columns=["task", "n_req", "rep", "subject_id", "y", "p"])
    d = d[(d.n_req.astype(str) == n_req) & (d.rep == 0)]
    out = {}
    for task, g in d.groupby("task"):
        y = g.y.values.astype(np.int8)
        if y.sum() < 1 or y.sum() == len(y):
            continue
        p = g.p.values.astype(np.float64)
        W = util_weights(site, g.subject_id.values)
        out[task] = np.concatenate([wauc(y, p, np.ones((1, len(y)), np.float32)), wauc(y, p, W)])
    df = pd.DataFrame(out).T
    df.columns = ["point"] + [str(i) for i in range(B)]
    df.to_parquet(c)
    return df


if __name__ == "__main__":
    import sys, time
    if sys.argv[1:] == ["util"]:
        for site in ("mimic", "eicu", "nwicu"):
            for nr in ("1000", "all"):
                for m in UTIL_RUNS:
                    t0 = time.time(); d = util_draws(m, site, nr)
                    print(site, nr, m, len(d), f"{time.time() - t0:.0f}s", flush=True)
