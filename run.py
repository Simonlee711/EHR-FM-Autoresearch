"""Experiment runner: pretrain one objective, evaluate it, and log the result.

  # one pretraining run + evaluation, appended to results/runs.tsv
  python run.py train --objective clmbr --size xs --budget 8M --fidelity screen
  python run.py train --objective discovered.o050_wntp_bag_c2f.Candidate --size xs --budget 8M --fidelity screen
  python run.py train --objective motor --size m --budget 32M --fidelity scale --transport

  # full FoMoH protocol on a saved checkpoint, at every site
  python run.py evalckpt --run-id <run_id>

  # supervised count baseline (FEMR features + logistic regression)
  python run.py baselines --site mimic

  # paper-style report (rank table, FM-vs-baseline gap, label-efficiency curves)
  python run.py report

Fidelities (multi-fidelity evaluation):
  screen : 14 FoMoH tasks (SEARCH_TASKS) on the validation (`tuning`) split, N in {1k, 10k} -> search signal
  scale  : ALL_TASKS on the test (`held_out`) split, N in {1k, 10k}, no bootstrap        -> reported ladder scores;
           MIMIC-pretrained runs are also scored on the validation split (14 FoMoH tasks) -> promotion and selection
  full   : paper protocol: ALL_TASKS on held_out, N in {100,1k,10k,100k}, 100x bootstrap,
           fairness gaps; --transport also probes eICU/NWICU with the MIMIC-pretrained model

Splits: objectives are screened, promoted and selected on the validation split only; the test split is used only
to report results.
"""
import argparse, json, os, sys, time, uuid
if len(sys.argv) > 1 and sys.argv[1] in ("train", "evalckpt"):
    import torch  # noqa: F401  -- must precede sklearn (see autoresearch/__init__.py)
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from autoresearch import tasks as T
from autoresearch.benchmark import evaluate, rank_table, gap_to_baseline, summarize
from autoresearch.data import Site

RES = os.path.join(ROOT, "results")
FIDELITY = {
    "screen": dict(tasks=T.SEARCH_TASKS, test_split=T.VAL_SPLIT, n_train=[1000, 10000], n_reps={1000: 2},
                   n_boot=0, with_fairness=False),
    "scale": dict(tasks=T.ALL_TASKS, test_split="held_out", n_train=[1000, 10000], n_reps={1000: 2},
                  n_boot=0, with_fairness=False, test_cap=10000),
    "full": dict(tasks=T.ALL_TASKS, test_split="held_out", n_train=T.N_TRAIN, n_reps={100: 5, 1000: 3},
                 n_boot=100, with_fairness=True),
}


def parse_tokens(s):
    s = str(s).upper()
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(s[-1], 1)
    return int(float(s.rstrip("KMB")) * mult)


def append_tsv(path, row):
    df = pd.DataFrame([row])
    if os.path.exists(path):
        old = pd.read_csv(path, sep="\t", nrows=0).columns.tolist()
        if old != df.columns.tolist() and set(old) != set(df.columns):
            full = pd.concat([pd.read_csv(path, sep="\t"), df], ignore_index=True)
            full.to_csv(path, sep="\t", index=False)
            return
        df = df.reindex(columns=old)
    df.to_csv(path, sep="\t", mode="a", header=not os.path.exists(path), index=False)


def save_preds(pr, run_id, site):
    """results/preds/{run_id}-{site}.parquet: task, n_requested, rep, i, subject_id, y, p (test split)."""
    if not pr:
        return
    try:
        d = os.path.join(RES, "preds"); os.makedirs(d, exist_ok=True)
        pd.concat(pr, ignore_index=True).to_parquet(os.path.join(d, f"{run_id}-{site}.parquet"))
    except Exception as e:  # never lose a run over this
        print(f"[warn] could not save predictions: {e}", flush=True)


def cmd_train(a):
    from autoresearch.train import pretrain, fm_featurizer, save_checkpoint
    run_id = time.strftime("%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    print(f"== run {run_id}: objective={a.objective} size={a.size} budget={a.budget} fidelity={a.fidelity}")
    bb, attn, info = pretrain(a.objective, a.size, parse_tokens(a.budget), a.seed, a.pretrain_site)
    if a.fidelity == "weights":  # re-pretrain only to (re)create a checkpoint; no eval, no runs.tsv row
        path = os.path.join(ROOT, "checkpoints", f"{run_id}.pt")
        save_checkpoint(bb, attn, info, path)
        append_tsv(os.path.join(ROOT, "checkpoints", "index.tsv"), dict(run_id=run_id, objective=a.objective, size=a.size,
                   budget_tokens=info["budget_tokens"], seed=a.seed, attn=attn, checkpoint=f"checkpoints/{run_id}.pt", notes=a.notes))
        print(f"== RESULT {run_id} weights-only checkpoint saved -> {path}")
        return
    if not a.no_save:  # always keep EHR-FM weights (saved before evaluation)
        save_checkpoint(bb, attn, info, os.path.join(ROOT, "checkpoints", f"{run_id}.pt"))
        append_tsv(os.path.join(ROOT, "checkpoints", "index.tsv"), dict(run_id=run_id, objective=a.objective, size=a.size,
                   budget_tokens=info["budget_tokens"], seed=a.seed, attn=attn, pretrain_site=a.pretrain_site,
                   checkpoint=f"checkpoints/{run_id}.pt", notes=a.fidelity))
    feat = fm_featurizer(bb, attn)
    name = f"{a.objective}|{a.size}|{a.budget}|s{a.seed}"
    keep = a.fidelity == "scale"  # scale runs keep per-patient test predictions (bootstrap CIs)
    pr = [] if keep else None
    res = evaluate(feat, name, site=a.pretrain_site, preds=pr, **FIDELITY[a.fidelity])
    save_preds(pr, run_id, a.pretrain_site)
    res["run_id"] = run_id
    os.makedirs(os.path.join(RES, a.fidelity), exist_ok=True)
    res.to_parquet(os.path.join(RES, a.fidelity, f"{run_id}.parquet"))
    site_scores = {}
    if a.transport:
        for s_ in T.SITES:
            if s_ == a.pretrain_site:
                continue
            pr = [] if keep else None
            r2 = evaluate(feat, name + f"|transport->{s_}", site=s_, preds=pr, **FIDELITY[a.fidelity])
            save_preds(pr, run_id, s_)
            r2["run_id"] = run_id
            r2.to_parquet(os.path.join(RES, a.fidelity, f"{run_id}-transport-{s_}.parquet"))
            s2 = summarize(r2)
            s2 = s2[s2.task.isin(T.PAPER_TASKS)]
            site_scores[f"score_{s_}"] = round(s2.auroc.mean(), 4)
            site_scores[f"per_task_{s_}"] = json.dumps(s2.groupby("task").auroc.mean().round(4).to_dict())
    val_scores = {}
    if a.fidelity == "scale" and a.pretrain_site == "mimic":  # validation score used for promotion and selection
        rv = evaluate(feat, name + "|val", site="mimic", **{**FIDELITY["scale"], "tasks": T.SEARCH_TASKS,
                                                          "test_split": T.VAL_SPLIT})
        rv["run_id"] = run_id
        rv.to_parquet(os.path.join(RES, a.fidelity, f"{run_id}-val.parquet"))
        sv = summarize(rv)
        val_scores = dict(score_val=round(sv.auroc.mean(), 4),
                          per_task_val=json.dumps(sv.groupby("task").auroc.mean().round(4).to_dict()))
    sm = summarize(res)
    score = sm.auroc.mean()
    per_task = sm.groupby("task").auroc.mean().round(4).to_dict()
    row = dict(run_id=run_id, fidelity=a.fidelity, objective=a.objective, size=a.size,
               backbone_params=info["backbone_params"], budget_tokens=info["budget_tokens"], seed=a.seed,
               attn=attn, score_mean_auroc=round(score, 4),
               score_n1k=round(sm[sm.n_requested == 1000].auroc.mean(), 4),
               score_heldout_tasks=round(sm[sm.task.isin(T.HELDOUT_TASKS)].auroc.mean(), 4),
               score_search_tasks=round(sm[sm.task.isin(T.SEARCH_TASKS)].auroc.mean(), 4),
               mean_ece=round(sm.ece.mean(), 4), final_loss=round(info["final_loss"], 4),
               train_min=round(info["train_time_s"] / 60, 1), per_task=json.dumps(per_task),
               spec=info["spec"], notes=a.notes or "",
               checkpoint="" if a.no_save else f"checkpoints/{run_id}.pt",
               pretrain_site=a.pretrain_site, tok_per_s=round(info["tokens_seen"] / max(info["train_time_s"], 1)),
               **site_scores, **val_scores)
    append_tsv(os.path.join(RES, "runs.tsv"), row)
    print(f"== RESULT {run_id} score(mean AUROC)={score:.4f}  n1k={row['score_n1k']}  per_task={per_task}")
    return row


def cmd_evalckpt(a):
    """Full FoMoH protocol (N=100..100k, bootstrap, fairness) for a saved checkpoint, at every site.
    Resumable: sites whose parquet already exists are skipped."""
    from autoresearch.train import load_checkpoint, fm_featurizer
    idx = pd.read_csv(os.path.join(ROOT, "checkpoints", "index.tsv"), sep="\t")
    row = idx[idx.run_id == a.run_id].iloc[-1]
    bb, attn, info = load_checkpoint(os.path.join(ROOT, row.checkpoint))
    feat = fm_featurizer(bb, attn)
    psite = row.pretrain_site if isinstance(row.pretrain_site, str) and row.pretrain_site else "mimic"
    name = f"{row.objective}|{row['size']}|{row.budget_tokens}|s{row.seed}|pre-{psite}"
    d = os.path.join(RES, "full"); os.makedirs(d, exist_ok=True)
    for site in (a.sites or T.SITES):
        out = os.path.join(d, f"ckpt-{a.run_id}-{site}.parquet")
        if os.path.exists(out):
            print(f"skip {site} (exists)"); continue
        res = evaluate(feat, name, site=site, **FIDELITY["full"])
        res["run_id"] = a.run_id
        res.to_parquet(out)
        sm = summarize(res)
        r = dict(run_id=a.run_id, objective=row.objective, size=row["size"], budget_tokens=row.budget_tokens,
                 seed=row.seed, pretrain_site=psite, eval_site=site,
                 fomoh_auroc=round(sm[sm.task.isin(T.PAPER_TASKS)].auroc.mean(), 4),
                 labs_auroc=round(sm[sm.task.isin(T.HELDOUT_TASKS)].auroc.mean(), 4),
                 **{f"auroc_n{n}": round(sm[sm.n_requested == n].auroc.mean(), 4) for n in T.N_TRAIN},
                 mean_ece=round(sm.ece.mean(), 4))
        append_tsv(os.path.join(RES, "full_runs.tsv"), r)
    print(f"== RESULT {a.run_id} full-protocol eval done")


def cmd_baselines(a):
    from autoresearch.baselines import BASELINES
    os.makedirs(os.path.join(RES, a.fidelity), exist_ok=True)
    for name, (feat, probe) in BASELINES.items():
        if a.only and name not in a.only:
            continue
        res = evaluate(feat, name, site=a.site, probe=probe, **FIDELITY[a.fidelity])
        res.to_parquet(os.path.join(RES, a.fidelity, f"baseline-{a.site}-{name}.parquet"))
        print(summarize(res).groupby("n_requested")[["auroc", "ece", "brier"]].mean())


def cmd_report(a):
    import glob
    d = os.path.join(RES, a.fidelity)
    df = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(d, "*.parquet"))], ignore_index=True)
    df = df[df.site == a.site]
    print(f"\n### Rank table ({a.site}, N=max) -- lower is better")
    print(rank_table(df).to_string())
    s = summarize(df)
    print(f"\n### Mean AUROC by N ({a.site})")
    print(s.pivot_table(index="model", columns="n_requested", values="auroc").round(3).to_string())
    print(f"\n### Mean ECE by N ({a.site})")
    print(s.pivot_table(index="model", columns="n_requested", values="ece").round(3).to_string())
    bl = [m for m in df.model.unique() if m.split("|")[0] == "FEMR-LR"]
    fms = [m for m in df.model.unique() if m not in bl]
    if bl and fms:
        best = s[s.model.isin(fms)].groupby("model").auroc.mean().idxmax()
        print(f"\n### AUROC gap: best FM ({best}) - best baseline")
        print(gap_to_baseline(df, best, bl).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--objective", required=True)
    t.add_argument("--size", default="xs")
    t.add_argument("--budget", default="8M")
    t.add_argument("--fidelity", default="screen", choices=list(FIDELITY) + ["weights"])
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--pretrain-site", default="mimic")
    t.add_argument("--transport", action="store_true")
    t.add_argument("--no-save", action="store_true")
    t.add_argument("--notes", default="")
    b = sub.add_parser("baselines")
    b.add_argument("--site", default="mimic")
    b.add_argument("--fidelity", default="full", choices=FIDELITY)
    b.add_argument("--only", nargs="*")
    e = sub.add_parser("evalckpt")
    e.add_argument("--run-id", required=True)
    e.add_argument("--sites", nargs="*")
    r = sub.add_parser("report")
    r.add_argument("--site", default="mimic")
    r.add_argument("--fidelity", default="full", choices=FIDELITY)
    a = ap.parse_args()
    {"train": cmd_train, "baselines": cmd_baselines, "report": cmd_report, "evalckpt": cmd_evalckpt}[a.cmd](a)
