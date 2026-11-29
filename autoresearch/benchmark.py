"""FIXED evaluation framework, following Jeanselme et al. "A clinically meaningful foundation
model evaluation for structured EHR" (arXiv 2505.16941), Sec. 4.5-4.6:

  * frozen features -> L2 logistic regression, lambda chosen by 5-fold CV on a log grid
    10^-4..10^4 (sklearn C = 1/lambda)
  * label-efficiency curve: N in {100, 1k, 10k, 100k} training rows (train capped at 100k,
    test capped at 50k), class imbalance kept as in the data
  * discrimination: AUROC (+AUPRC); calibration: ECE (10 equal-width bins) and Brier
  * 100x test-set bootstrap at the observation level for std / CIs
  * fairness: per metric, Delta = max_g |d_g - d_{not g}| over groups of sex and healthcare
    utilisation tertiles (distinct record-days per year before prediction time). Race is not
    available in these harmonised extracts; age tertiles are reported as an extra attribute.
  * ranking: per task rank of each model per metric family, averaged across tasks

A *featurizer* is any callable  f(site: Site, subject_ids, pred_days) -> np.ndarray | sparse,
so FMs and tabular baselines go through the identical pipeline.
"""
import os, time, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, MaxAbsScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from .data import DATA, Site
from . import tasks as T

LAMBDAS = np.logspace(-4, 4, 9)


# ----------------------------------------------------------------------------- labels
def load_labels(site, task):
    p = os.path.join(DATA, site, "labels", f"{task}.parquet")
    if not os.path.exists(p):
        return None
    l = pd.read_parquet(p)
    l = l.rename(columns={"boolean_value": "label"})
    l["pred_day"] = l.prediction_time.values.astype("datetime64[us]").astype(np.int64) / 86_400_000_000.0
    if "split" not in l.columns:
        l["split"] = "held_out"
    return l[["subject_id", "prediction_time", "pred_day", "label", "split"]].reset_index(drop=True)


# ----------------------------------------------------------------------------- metrics
def ece(y, p, n_bins=10):
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return tot


def metrics(y, p):
    y = np.asarray(y, int)
    if y.min() == y.max():
        return dict(auroc=np.nan, auprc=np.nan, ece=ece(y, p), brier=brier_score_loss(y, p))
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                ece=ece(y, p), brier=brier_score_loss(y, p))


def bootstrap(y, p, n=100, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        out.append(metrics(y[i], p[i]))
    return pd.DataFrame(out).std().to_dict()


def fairness(y, p, groups: dict):
    """groups: attr -> array of group labels. Returns {f'{metric}_gap_{attr}': Delta}."""
    out = {}
    for attr, g in groups.items():
        gaps = {m: [] for m in ("auroc", "ece", "brier")}
        for gv in np.unique(g[~pd.isna(g)]):
            a, b = g == gv, g != gv
            if a.sum() < 20 or b.sum() < 20:
                continue
            ma, mb = metrics(y[a], p[a]), metrics(y[b], p[b])
            for m in gaps:
                if np.isfinite(ma[m]) and np.isfinite(mb[m]):
                    gaps[m].append(abs(ma[m] - mb[m]))
        for m, v in gaps.items():
            out[f"{m}_gap_{attr}"] = max(v) if v else np.nan
    return out


# ----------------------------------------------------------------------------- groups
def subgroup_attributes(site: Site, subject_ids, pred_days):
    sex, util, age = [], [], []
    tok_f = None
    for sid, t in zip(subject_ids, pred_days):
        i = site.row[sid]
        a, b = site.offsets[i], site.offsets[i + 1]
        d = np.asarray(site.days[a:b])
        d = d[d <= t]
        sex.append(int(site.gender[i]))
        span = max((t - d[0]) / 365.25, 1.0) if len(d) else 1.0
        util.append(len(np.unique(np.floor(d))) / span if len(d) else 0.0)
        age.append((t - site.birth[i]) / 365.25)
    tert = lambda x: pd.qcut(pd.Series(x).rank(method="first"), 3, labels=False).values
    return {"sex": np.asarray(sex), "utilization": tert(util), "age": tert(age)}


# ----------------------------------------------------------------------------- probe
def fit_probe(X, y, seed=0, n_folds=5, lambdas=LAMBDAS):
    sparse = sp.issparse(X)
    scaler = MaxAbsScaler() if sparse else StandardScaler()
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    k = min(n_folds, n_pos, n_neg)
    lr = LogisticRegression(max_iter=2000, solver="lbfgs")
    pipe = make_pipeline(scaler, lr)
    if k < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs = GridSearchCV(pipe, {"logisticregression__C": 1.0 / lambdas}, scoring="neg_log_loss",
                          cv=StratifiedKFold(k, shuffle=True, random_state=seed), n_jobs=-1, refit=True)
        gs.fit(X, y)
    return gs.best_estimator_


def sample_train(df, n, seed):
    """N rows (class imbalance preserved); guarantees >=2 positives so CV is defined."""
    if n >= len(df):
        return df
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), n, replace=False)
    s = df.iloc[idx]
    if s.label.sum() < 2:
        pos = df[df.label].sample(min(2, int(df.label.sum())), random_state=seed)
        s = pd.concat([s.iloc[: n - len(pos)], pos])
    return s


# ----------------------------------------------------------------------------- driver
def _featurize_unique(featurize, site, frames):
    """Featurize the union of (subject, pred_day) pairs once; return {key: row} index + matrix."""
    allp = pd.concat([f[["subject_id", "pred_day"]] for f in frames]).drop_duplicates().reset_index(drop=True)
    X = featurize(site, allp.subject_id.values, allp.pred_day.values)
    key = {(s, d): i for i, (s, d) in enumerate(zip(allp.subject_id.values, allp.pred_day.values))}
    return X, key


def _rows(X, key, df):
    idx = np.fromiter((key[(s, d)] for s, d in zip(df.subject_id.values, df.pred_day.values)), int, len(df))
    return X[idx]


def evaluate(featurize, model_name, site="mimic", tasks=None, n_train=None, train_split="train",
             test_split="held_out", n_reps=None, n_boot=100, with_fairness=True, seed=0,
             probe=None, verbose=True, featurize_site=None, test_cap=None, train_cap=None, preds=None):
    """Run the full linear-probe benchmark. Returns long-form DataFrame (one row per
    task x N x rep) with metrics, bootstrap stds and fairness gaps.

    `site` is where labels/probes/test come from. Transportability = pass a featurizer whose
    model was pretrained on another site (the featurizer itself decides where it was trained).
    """
    tasks = tasks or T.ALL_TASKS
    n_train = n_train or T.N_TRAIN
    n_reps = n_reps or {100: 5, 1000: 3}
    S = featurize_site or Site(site)
    rng_seed = seed
    plan = []
    for task in tasks:
        l = load_labels(site, task)
        if l is None:
            continue
        tr = l[l.split == train_split]
        te = l[l.split == test_split]
        tcap, rcap = test_cap or T.TEST_CAP, train_cap or T.TRAIN_CAP
        tr = tr.sample(rcap, random_state=0) if len(tr) > rcap else tr
        te = te.sample(tcap, random_state=0) if len(te) > tcap else te
        if te.label.nunique() < 2 or tr.label.sum() < 2:
            continue
        subs = []
        ns = [n for n in n_train if n < len(tr)]
        if len(ns) < len(n_train):
            ns.append(max(n_train))  # "all available rows" (capped), reported under the largest N
        for n in ns:
            for r in range(n_reps.get(n, 1) if n < len(tr) else 1):
                subs.append((n, r, sample_train(tr, n, seed=rng_seed + 1000 * r + n)))
        plan.append((task, te, subs))
    if not plan:
        return pd.DataFrame()
    frames = [te for _, te, _ in plan] + [s for _, _, subs in plan for _, _, s in subs]
    t0 = time.time()
    X, key = _featurize_unique(featurize, S, frames)
    if verbose:
        print(f"[{model_name}] featurized {X.shape[0]:,} prediction points dim={X.shape[1]} in {time.time()-t0:.0f}s", flush=True)

    out = []
    for task, te, subs in plan:
        Xte = _rows(X, key, te)
        yte = te.label.values.astype(int)
        groups = subgroup_attributes(S, te.subject_id.values, te.pred_day.values) if with_fairness else {}
        for n, r, s in subs:
            t1 = time.time()
            clf = (probe or fit_probe)(_rows(X, key, s), s.label.values.astype(int), seed=r)
            if clf is None:
                continue
            p = clf.predict_proba(Xte)[:, 1]
            if preds is not None:  # per-patient test predictions, for test-set bootstrap CIs
                preds.append(pd.DataFrame(dict(task=task, n_requested=n, rep=r, i=np.arange(len(te), dtype=np.int32),
                                               subject_id=te.subject_id.values, y=yte.astype(np.int8), p=p.astype(np.float32))))
            row = dict(model=model_name, site=site, task=task, n_train=min(n, len(s)), n_requested=n, rep=r,
                       n_test=len(te), prevalence=yte.mean(), **metrics(yte, p))
            if n_boot:
                row.update({f"{k}_std": v for k, v in bootstrap(yte, p, n_boot, seed=r).items()})
            if with_fairness:
                row.update(fairness(yte, p, groups))
            out.append(row)
            if verbose:
                print(f"  {task:26s} N={n:>6} rep={r} auroc={row['auroc']:.3f} ece={row['ece']:.3f} ({time.time()-t1:.0f}s)", flush=True)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- summaries
def summarize(df):
    """Mean over reps -> one row per model x task x N."""
    keys = ["model", "site", "task", "n_requested"]
    return df.groupby(keys).mean(numeric_only=True).reset_index()


def rank_table(df, n=None):
    """Paper Table 1: average rank across tasks for calibration, discrimination, fairness."""
    s = summarize(df)
    n = n or s.n_requested.max()
    s = s[s.n_requested == n].copy()
    gap_cols = [c for c in s.columns if "auroc_gap_" in c and "std" not in c]
    s["fair"] = s[gap_cols].mean(axis=1) if gap_cols else np.nan
    s["calib"] = s["ece"]
    r = pd.DataFrame({
        "Calibration": s.groupby("task").calib.rank(ascending=True),
        "Discrimination": s.groupby("task").auroc.rank(ascending=False),
        "Fairness": s.groupby("task").fair.rank(ascending=True),
        "model": s.model})
    t = r.groupby("model").mean().round(2)
    return t.sort_values("Discrimination")


def gap_to_baseline(df, fm, baselines, n_values=(100, 100000)):
    """Paper Fig. 1: AUROC(best FM) - AUROC(best baseline) per task at given N."""
    s = summarize(df)
    out = []
    for n in n_values:
        sn = s[s.n_requested == n]
        for task, g in sn.groupby("task"):
            f = g[g.model == fm].auroc
            b = g[g.model.isin(baselines)].auroc
            if len(f) and len(b):
                out.append(dict(task=task, n=n, fm=f.max(), best_baseline=b.max(), gap=f.max() - b.max()))
    return pd.DataFrame(out)
