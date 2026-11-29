"""Re-run the scale-protocol linear probes on saved checkpoints and keep per-patient test predictions,
so every score in the paper's figures can carry a test-set bootstrap CI (boot.py).

Same protocol as run.py --fidelity scale (held_out test split, N = 1k x2 reps and 10k, test cap 10k),
restricted to the 14 FoMoH tasks. MIMIC-IV-pretrained checkpoints are evaluated at all three sites;
checkpoints pretrained at eICU-CRD / NWICU only at their own site. Resumable: existing files are skipped.

    python preds_eval.py            # whole priority list
    python preds_eval.py --list     # print the plan
Writes results/preds/{run_id}-{site}.parquet (task, n_requested, rep, i, subject_id, y, p).
"""
import argparse, json, os, sys, time, traceback
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import torch  # noqa: F401,E402  (torch before sklearn: libomp)
from autoresearch import tasks as T  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "preds")
FINAL6 = ["discovered.o050_wntp_bag_c2f.Candidate", "discovered.o054_wntp_tte.Candidate",
          "discovered.o049_wntp_c2f.Candidate", "clmbr", "motor", "mem"]


def plan():
    r = pd.read_csv(os.path.join(RES, "runs.tsv"), sep="\t")
    idx = pd.read_csv(os.path.join(ROOT, "checkpoints", "index.tsv"), sep="\t")
    r = r[(r.fidelity == "scale") & r.run_id.isin(idx.run_id) & (r.seed == 0)].copy()
    r["ps"] = r.pretrain_site.fillna("mimic")
    r = r.drop_duplicates(["objective", "size", "budget_tokens", "ps"], keep="last")
    M = 32_000_000
    lad = r[(r.budget_tokens == M) & (r.ps == "mimic")]
    promoted = set(lad[lad["size"] == "s"].objective)
    steps = []

    def add(d, sites):
        for _, x in d.iterrows():
            steps.append((x.run_id, x.objective, x["size"], int(x.budget_tokens), x.ps, sites or [x.ps]))

    f6 = lambda d: d[d.objective.isin(FINAL6)]
    for z in ("xs", "s", "m"):
        add(f6(lad[lad["size"] == z]), T.SITES)
    add(lad[lad["size"].str.endswith("_mamba")], T.SITES)
    add(f6(r[(r["size"] == "m") & (r.budget_tokens == M) & (r.ps != "mimic")]), None)
    # other promoted objectives before L/XL and the token runs
    oth = lad[lad.objective.isin(promoted - set(FINAL6)) & lad["size"].isin(["xs", "s", "m"])]
    for z in ("xs", "s", "m"):
        add(oth[oth["size"] == z], T.SITES)
    add(f6(lad[lad["size"] == "l"]), T.SITES)
    add(f6(lad[lad["size"] == "xl"]), T.SITES)
    add(f6(r[(r["size"] == "m") & r.budget_tokens.isin([8_000_000, 128_000_000]) & (r.ps == "mimic")]), T.SITES)
    return steps


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", action="store_true"); a = ap.parse_args()
    steps = plan()
    os.makedirs(OUT, exist_ok=True)
    todo = [s for s in steps if any(not os.path.exists(os.path.join(OUT, f"{s[0]}-{site}.parquet")) for site in s[5])]
    print(f"{len(steps)} checkpoints in plan, {len(todo)} to do", flush=True)
    if a.list:
        for s in todo:
            print(*s)
        return
    from autoresearch.train import load_checkpoint, fm_featurizer
    from autoresearch.benchmark import evaluate
    import run as RUN
    idx = pd.read_csv(os.path.join(ROOT, "checkpoints", "index.tsv"), sep="\t")
    runs = pd.read_csv(os.path.join(RES, "runs.tsv"), sep="\t").set_index("run_id")
    fid = dict(RUN.FIDELITY["scale"]); fid["tasks"] = list(T.PAPER_TASKS)
    for run_id, obj, size, bud, ps, sites in todo:
        try:
            t0 = time.time()
            row = idx[idx.run_id == run_id].iloc[-1]
            bb, attn, info = load_checkpoint(os.path.join(ROOT, row.checkpoint))
            feat = fm_featurizer(bb, attn)
            for site in sites:
                out = os.path.join(OUT, f"{run_id}-{site}.parquet")
                if os.path.exists(out):
                    continue
                pr = []
                res = evaluate(feat, f"{obj}|{size}|{bud}|pre-{ps}", site=site, preds=pr, verbose=False, **fid)
                pd.concat(pr, ignore_index=True).to_parquet(out)
                # sanity: the re-run must reproduce the logged per-task AUROC
                col = "per_task" if site == ps else f"per_task_{site}"
                ref = runs.loc[run_id, col] if col in runs.columns else None
                if isinstance(ref, str):
                    ref = json.loads(ref)
                    got = res.groupby(["task", "n_requested"]).auroc.mean().groupby("task").mean()
                    dev = max(abs(got[t] - ref[t]) for t in got.index if t in ref)
                    print(f"  {site}: max |dAUROC| vs runs.tsv = {dev:.4f}", flush=True)
            print(f"done {run_id} {obj.replace('discovered.', '')[:22]} {size} {bud // 10**6}M pre-{ps} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            del bb, feat
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            traceback.print_exc()
            print(f"FAILED {run_id}", flush=True)


if __name__ == "__main__":
    main()
