"""Clinical-utility analysis of results/utility/pred-*.parquet (written by utility.py).

Compares each agent objective with each baseline objective on the same test patients:
  * discrimination per task: AUROC, AUPRC, paired bootstrap 95% CI of the difference
  * rare events: the same by prevalence band
  * cases found: with an alert budget equal to the number of true cases (flag the k highest-risk
    patients, k = #positives), how many true cases each model finds; and, at 80% sensitivity,
    how many false alarms each model raises. Differences are reported per task and summed.

  * alert budget: flag the 10% highest-risk patients; true cases found by each model (and the
    number needed to evaluate per case); for future phenotypes, the median lead time (days from
    the prediction time to the first recorded diagnosis) of the cases each model flags.
  Primary tasks: the FoMoH tasks and future phenotype incidence (horizon_tasks.py); the in-stay
  extended suite (extended_tasks.py: dx_/rx_/lb_) is supplementary.

    python utility_analysis.py          -> results/utility/{auc,paired,bands,groups,overall}.tsv
"""
import glob, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from autoresearch import tasks as T

U = os.path.join(ROOT, "results", "utility")
AGENT = ["o050", "o054", "o049"]
BASELINE_OBJS = ["clmbr", "motor", "mem"]
NAME = {"o050": "Agent 45", "o054": "o054", "o049": "o049", "clmbr": "CLMBR", "motor": "MOTOR", "mem": "CEHR-BERT"}
BANDS = [(0, 0.005, "<0.5%"), (0.005, 0.02, "0.5-2%"), (0.02, 0.10, "2-10%"), (0.10, 1.01, ">=10%")]
NBOOT = 1000  # the same 1,000 patient resamples as boot.py


def short(o):
    o = o.replace("discovered.", "").replace(".Candidate", "")
    return o.split("_")[0] if o.startswith("o0") else o


def group(task):
    if task in T.PROGNOSIS: return "FoMoH prognosis"
    if task in T.PHENOTYPES: return "phenotype (index stay)"
    if task in T.LABS: return "FoMoH lab"
    if task.startswith("hz"): return f"future phenotype ({task[2:4]})"
    return {"dx": "new diagnosis (suppl.)", "rx": "treatment start (suppl.)", "lb": "lab abnormality (suppl.)"}[task[:2]]


ALERT = 0.10  # alert budget: flag the 10% highest-risk patients


def onset_map(site, task):
    """First-diagnosis time of positives of a future-incidence task (for lead time)."""
    if not task.startswith("hz"):
        return None
    l = pd.read_parquet(os.path.join(os.path.dirname(ROOT), "data", site, "labels_ext", f"{task}.parquet"),
                        columns=["subject_id", "prediction_time", "onset_time"])
    return l.set_index(["subject_id", "prediction_time"]).onset_time


def load():
    runs = pd.read_csv(os.path.join(ROOT, "results", "runs.tsv"), sep="\t").drop_duplicates("run_id", keep="last").set_index("run_id")
    d = []
    for p in sorted(glob.glob(os.path.join(U, "pred-*.parquet"))):
        rid, site = os.path.basename(p)[5:-8].rsplit("-", 1)
        x = pd.read_parquet(p)
        x["model"], x["size"], x["site"] = short(runs.loc[rid].objective), runs.loc[rid]["size"], site
        d.append(x)
    return pd.concat(d, ignore_index=True)


def cases(y, p, k=None):
    """True cases among the k highest-risk patients (k = #positives by default)."""
    k = int(y.sum()) if k is None else k
    top = np.argsort(-p, kind="stable")[:k]
    return int(y[top].sum())


def top_alert(y, p, frac=ALERT):
    """True cases among the frac highest-risk patients."""
    k = max(int(round(frac * len(y))), 1)
    return int(y[np.argsort(-p, kind="stable")[:k]].sum())


def false_alarms_at_sens(y, p, sens=0.8):
    pos = np.sort(p[y == 1])[::-1]
    thr = pos[max(int(np.ceil(sens * len(pos))) - 1, 0)]
    return int(((p >= thr) & (y == 0)).sum())


def per_task(d):
    """One row per (size, site, n_req, rep, task, model)."""
    rows = []
    for k, g in d.groupby(["size", "site", "n_req", "rep", "task", "model"]):
        y, p = g.y.values.astype(int), g.p.values.astype(float)
        rows.append(dict(zip(["size", "site", "n_req", "rep", "task", "model"], k), n=len(y), pos=int(y.sum()),
                         prev=y.mean(), auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                         cases=cases(y, p), fa80=false_alarms_at_sens(y, p)))
    t = pd.DataFrame(rows)
    t["group"] = t.task.map(group)
    return t


def draw_metrics(y, p, W, frac=ALERT, sens=0.8):
    """Vectorised equivalents of roc_auc / average_precision / cases / false_alarms_at_sens / top_alert on the
    patient-weighted resamples W ([B, n] integer multiplicities). Matches the per-draw expanded-sample computation
    (np.repeat(arange(n), W[j])) exactly, including stable tie order. Returns dict of [B] arrays and a validity mask."""
    from boot import wauc
    W = W.astype(np.int64)
    yb = y.astype(bool)
    P = (W * yb).sum(1); N = (W * ~yb).sum(1); n_ = P + N
    ok = (P > 0) & (N > 0)
    out = {"auroc": wauc(y, p, W)}
    # average precision: descending score, ties grouped
    o = np.argsort(-p, kind="stable"); ps, ys, Ws = p[o], yb[o], W[:, o]
    _, start = np.unique(-ps, return_index=True)
    gp = np.add.reduceat(Ws * ys, start, axis=1); gn = np.add.reduceat(Ws * ~ys, start, axis=1)
    TP, FP = np.cumsum(gp, 1), np.cumsum(gn, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["auprc"] = np.where(ok, (gp / np.maximum(P, 1)[:, None] * TP / np.maximum(TP + FP, 1)).sum(1), np.nan)
    # top-k counts in the stable descending order (ties keep index order, as in the expanded sample)
    cw = np.cumsum(Ws, 1)
    def topk(k):
        take = np.clip(k[:, None] - (cw - Ws), 0, Ws)
        return (take * ys).sum(1)
    out["cases"] = topk(P)
    out["alert"] = topk(np.maximum(np.round(frac * n_).astype(np.int64), 1))
    # false alarms at 80% sensitivity
    pi = np.where(yb)[0]; po = pi[np.argsort(-p[pi], kind="stable")]
    cwp = np.cumsum(W[:, po], 1)
    m = np.maximum(np.ceil(sens * P.astype(float)).astype(np.int64) - 1, 0)
    idx = np.minimum((cwp <= m[:, None]).sum(1), len(po) - 1)
    thr = p[po][idx]
    ni = np.where(~yb)[0]; no = ni[np.argsort(-p[ni], kind="stable")]
    cwn = np.cumsum(W[:, no], 1)
    c = np.searchsorted(-p[no], -thr, side="right")
    out["fa80"] = np.where(c > 0, cwn[np.arange(len(c)), np.maximum(c - 1, 0)], 0)
    return out, ok


POOL = ("cases", "fa80", "alert")  # count metrics whose bootstrap draws are kept for pooled CIs


def subject_weights(d, site, seed=0):
    """Poisson(1) bootstrap weights per test patient, shared by every task and model pair at a site, so
    the per-task draws can be summed into pooled CIs (patients, not stays, are the resampling unit)."""
    from boot import site_weights  # the same 1,000 Poisson(1) weights per test patient as every other interval
    subj = np.unique(d.loc[d.site == site, "subject_id"].values)
    W = site_weights(site, subj)[:NBOOT].astype(np.int32)
    return pd.Index(subj), W


def paired(d, a, b, size, site, n_req="all", rep=0, seed=0, sw=None, draws=None):
    """Paired patient-level bootstrap of AUROC / AUPRC / count differences (a - b), per task.
    draws (dict) collects the count-metric bootstrap draws per task for pooled CIs."""
    subj, W = sw if sw is not None else subject_weights(d, site, seed)
    sel = d[(d["size"] == size) & (d.site == site) & (d.n_req == n_req) & (d.rep == rep) & d.model.isin([a, b])]
    out = []
    for task, g in sel.groupby("task"):
        w = g.pivot_table(index=["subject_id", "prediction_time"], columns="model", values="p")
        if a not in w or b not in w:
            continue
        yy = g[g.model == a].set_index(["subject_id", "prediction_time"]).y.reindex(w.index).values.astype(int)
        pa, pb = w[a].values, w[b].values
        n = len(yy)
        base = dict(auroc=roc_auc_score(yy, pa) - roc_auc_score(yy, pb),
                    auprc=average_precision_score(yy, pa) - average_precision_score(yy, pb),
                    cases=cases(yy, pa) - cases(yy, pb),
                    fa80=false_alarms_at_sens(yy, pa) - false_alarms_at_sens(yy, pb),
                    alert=top_alert(yy, pa) - top_alert(yy, pb))
        bs = {k: [] for k in base}
        cnt = {k: np.zeros(NBOOT) for k in POOL}
        col = subj.get_indexer(w.index.get_level_values("subject_id"))
        Wt = W[:, col]
        ma, ok = draw_metrics(yy, pa, Wt); mb, _ = draw_metrics(yy, pb, Wt)
        for k in base:
            bs[k] = list((ma[k] - mb[k])[ok])
        for k in POOL:
            cnt[k] = np.where(ok, ma[k] - mb[k], 0).astype(float)
        if draws is not None:
            draws[(size, site, n_req, a, b, task)] = cnt
        r = dict(size=size, site=site, n_req=n_req, task=task, group=group(task), a=a, b=b, n=n, pos=int(yy.sum()),
                 prev=yy.mean(), auprc_b=average_precision_score(yy, pb), cases_b=cases(yy, pb),
                 alert_a=top_alert(yy, pa), alert_b=top_alert(yy, pb), n_alert=max(int(round(ALERT * n)), 1))
        om = onset_map(site, task)
        if om is not None:  # lead time (days from prediction to first diagnosis) of cases each model flags
            on = om.reindex(w.index).values
            tp = w.index.get_level_values("prediction_time").values
            for m, pm in (("a", pa), ("b", pb)):
                top = np.argsort(-pm, kind="stable")[:max(int(round(ALERT * n)), 1)]
                hit = top[yy[top] == 1]
                r[f"lead_{m}"] = float(np.median((on[hit] - tp[hit]) / np.timedelta64(1, "D"))) if len(hit) else np.nan
        for k, v in base.items():
            lo, hi = np.percentile(bs[k], [2.5, 97.5])
            r.update({f"d_{k}": v, f"d_{k}_lo": lo, f"d_{k}_hi": hi})
        out.append(r)
    return pd.DataFrame(out)


def band(prev):
    for lo, hi, nm in BANDS:
        if lo <= prev < hi:
            return nm


def main():
    d = load()
    print(d.groupby(["size", "site", "model"]).task.nunique().to_string())
    t = per_task(d)
    t.to_csv(os.path.join(U, "auc.tsv"), sep="\t", index=False)
    P, draws = [], {}
    for site in sorted(d.site.unique()):
        sw = subject_weights(d, site)
        for size in sorted(d["size"].unique()):
            have = set(d[(d["size"] == size) & (d.site == site)].model)
            for a in AGENT:
                for b in BASELINE_OBJS:
                    if a in have and b in have:
                        for n_req in ("all", "1000"):
                            P.append(paired(d, a, b, size, site, n_req, sw=sw, draws=draws))
    P = pd.concat(P, ignore_index=True)
    P["band"] = P.prev.map(band)
    P["sig_win"] = P.d_auroc_lo > 0
    P["sig_loss"] = P.d_auroc_hi < 0
    P.to_csv(os.path.join(U, "paired.tsv"), sep="\t", index=False)
    agg = dict(tasks=("task", "count"), d_auroc=("d_auroc", "mean"), win=("d_auroc", lambda x: int((x > 0).sum())),
               sig_win=("sig_win", "sum"), sig_loss=("sig_loss", "sum"), d_auprc=("d_auprc", "mean"),
               extra_cases=("d_cases", "sum"), cases_b=("cases_b", "sum"), d_fa80=("d_fa80", "sum"),
               extra_alert=("d_alert", "sum"), alert_a=("alert_a", "sum"), alert_b=("alert_b", "sum"),
               n_alert=("n_alert", "sum"), pos=("pos", "sum"))
    B = P.groupby(["size", "site", "n_req", "a", "b", "band"]).agg(**agg).reset_index()
    G = P.groupby(["size", "site", "n_req", "a", "b", "group"]).agg(**agg).reset_index()
    A = P.groupby(["size", "site", "n_req", "a", "b"]).agg(**agg).reset_index()
    for X, by in ((B, "band"), (G, "group"), (A, None)):
        # number needed to evaluate (alerts per true case) within the alert budget
        X["nne_a"], X["nne_b"] = X.n_alert / X.alert_a.clip(lower=1), X.n_alert / X.alert_b.clip(lower=1)
        # pooled 95% CI of summed count differences (draws share patient weights across tasks)
        for k, nm in (("alert", "extra_alert"), ("cases", "extra_cases"), ("fa80", "d_fa80")):
            lo, hi = [], []
            for _, r in X.iterrows():
                m = (P["size"] == r["size"]) & (P.site == r.site) & (P.n_req == r.n_req) & (P.a == r.a) & (P.b == r.b)
                if by:
                    m &= P[by] == r[by]
                tot = sum(draws[(r["size"], r.site, r.n_req, r.a, r.b, t)][k] for t in P.loc[m, "task"])
                l, h = np.percentile(tot, [2.5, 97.5]); lo.append(l); hi.append(h)
            X[f"{nm}_lo"], X[f"{nm}_hi"] = lo, hi
    B.to_csv(os.path.join(U, "bands.tsv"), sep="\t", index=False)
    G.to_csv(os.path.join(U, "groups.tsv"), sep="\t", index=False)
    A.to_csv(os.path.join(U, "overall.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 220)
    print(A.round(4).to_string(index=False))
    print(B[B.a == "o050"].round(4).to_string(index=False))
    print(G[G.a == "o050"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
