"""Clinical-utility evaluation of a saved checkpoint (eval only; no training of the backbone).

For every task of the FoMoH suite (20) and the extended suite (extended_tasks.py), at each site:
linear probe on the frozen representation (same featurizer as the paper), trained on the train
split with all rows (capped at 100k) and with N=1000 (3 draws); L2 strength chosen on the
`tuning` split by log-loss (warm-started path). Saves every held_out (test) prediction, so
the analysis can count patients, not only AUROC:

    results/utility/pred-<run_id>-<site>.parquet  task, n_req, rep, subject_id, prediction_time, y, p

    python utility.py <run_id> [sites...]       (resumable: finished sites are skipped)
"""
import os, sys, time, glob, warnings
import torch  # noqa: F401  -- must precede sklearn (see autoresearch/__init__.py)
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from autoresearch import tasks as T
from autoresearch.data import DATA, Site
from autoresearch.benchmark import _featurize_unique, _rows, sample_train

OUT = os.path.join(ROOT, "results", "utility")
LAMBDAS = np.logspace(4, -4, 9)  # strong -> weak, warm-started
MIN_POS_TRAIN, MIN_POS_TEST = 10, 5


def load(site, task, ext):
    p = os.path.join(DATA, site, "labels_ext" if ext else "labels", f"{task}.parquet")
    if not os.path.exists(p):
        return None
    l = pd.read_parquet(p).rename(columns={"boolean_value": "label"})
    l["pred_day"] = l.prediction_time.values.astype("datetime64[us]").astype(np.int64) / 86_400_000_000.0
    return l[["subject_id", "prediction_time", "pred_day", "label", "split"]].reset_index(drop=True)


def task_list(site):
    out = [(t, False) for t in T.ALL_TASKS]
    out += [(os.path.basename(p)[:-8], True) for p in sorted(glob.glob(os.path.join(DATA, site, "labels_ext", "*.parquet")))]
    return out


def probe(Xtr, ytr, Xtu, ytu):
    """L2 logistic regression; lambda by tuning-split log-loss along a warm-started path."""
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xtu)
    lr = LogisticRegression(max_iter=500, solver="lbfgs", warm_start=True)
    best, best_ll = None, np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for lam in LAMBDAS:
            lr.set_params(C=1.0 / lam)
            lr.fit(A, ytr)
            ll = log_loss(ytu, lr.predict_proba(B)[:, 1], labels=[0, 1])
            if ll < best_ll:
                best_ll, best = ll, (lr.coef_.copy(), lr.intercept_.copy(), lam)
    coef, icpt, lam = best
    return lambda X: 1 / (1 + np.exp(-(sc.transform(X) @ coef.ravel() + icpt[0]))), lam


def run_site(run_id, site, feat):
    out = os.path.join(OUT, f"pred-{run_id}-{site}.parquet")
    if os.path.exists(out):
        print(f"skip {site} (exists)"); return
    S = Site(site)
    plan = []
    for task, ext in task_list(site):
        l = load(site, task, ext)
        if l is None:
            continue
        tr, tu, te = (l[l.split == s] for s in ("train", "tuning", "held_out"))
        tr = tr.sample(T.TRAIN_CAP, random_state=0) if len(tr) > T.TRAIN_CAP else tr
        te = te.sample(T.TEST_CAP, random_state=0) if len(te) > T.TEST_CAP else te
        if tr.label.sum() < MIN_POS_TRAIN or te.label.sum() < MIN_POS_TEST or tu.label.sum() < 2:
            continue
        subs = [("all", 0, tr)] + [(1000, r, sample_train(tr, 1000, seed=1000 * r + 1000)) for r in range(3)
                                   if len(tr) > 1000]
        plan.append((task, ext, tu, te, subs))
    frames = [f for _, _, tu, te, subs in plan for f in [tu, te] + [s for *_, s in subs]]
    t0 = time.time()
    X, key = _featurize_unique(feat, S, frames)
    print(f"[{site}] {len(plan)} tasks, featurized {X.shape[0]:,} points dim={X.shape[1]} in {time.time()-t0:.0f}s", flush=True)
    rows = []
    for task, ext, tu, te, subs in plan:
        Xte, Xtu = _rows(X, key, te), _rows(X, key, tu)
        yte, ytu = te.label.values.astype(np.int8), tu.label.values.astype(int)
        for n, r, s in subs:
            ys = s.label.values.astype(int)
            if ys.sum() < 2:
                continue
            f, lam = probe(_rows(X, key, s), ys, Xtu, ytu)
            p = f(Xte).astype(np.float32)
            rows.append(pd.DataFrame(dict(task=task, ext=ext, n_req=str(n), rep=r, lam=lam,
                                          subject_id=te.subject_id.values, prediction_time=te.prediction_time.values,
                                          y=yte, p=p)))
            if n == "all":
                print(f"  {task:26s} pos={int(yte.sum()):5d} auroc={roc_auc_score(yte, p):.3f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(out)


def main():
    run_id, sites = sys.argv[1], sys.argv[2:] or T.SITES
    from autoresearch.train import load_checkpoint, fm_featurizer
    idx = pd.read_csv(os.path.join(ROOT, "checkpoints", "index.tsv"), sep="\t")
    row = idx[idx.run_id == run_id].iloc[-1]
    bb, attn, info = load_checkpoint(os.path.join(ROOT, row.checkpoint))
    feat = fm_featurizer(bb, attn)
    for site in sites:
        run_site(run_id, site, feat)
    print(f"== RESULT {run_id} utility eval done")


if __name__ == "__main__":
    main()
