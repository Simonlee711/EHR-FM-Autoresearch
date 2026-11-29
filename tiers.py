"""Tiered scaling queue management (multi-fidelity promotion).

  python tiers.py rebuild          # rewrite the SCALING section of results/queue.txt (keeps search lines)
  python tiers.py promote          # after a tier finishes, insert the top-k discovered objectives into the next tier
  python tiers.py status

  python tiers.py select           # the selection rule (after T2)

Tiers (fidelity `scale`; reported scores on the test split at 3 sites; promotion and selection use only the
MIMIC-IV FoMoH score on the validation split, column `per_task_val`):
  T1  xs (0.96M) @32M tokens : all 50 agent objectives + the 3 baseline objectives
  T2  s (5M), m (15M) @32M   : top 8 agent objectives (by T1 validation score) + baselines
  T3  m @8M/128M, l (38M), xl (86M) @32M : top 3 (by Base validation score) + baselines
      + local pretraining at eICU/NWICU (m @32M) for the same objectives
Selection: the agent objective with the highest mean validation score over XS, S and Base.
"""
import glob, json, os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
Q = os.path.join(ROOT, "results", "queue.txt")
RUNS = os.path.join(ROOT, "results", "runs.tsv")
BL = ["clmbr", "mem", "motor"]  # CLMBR, CEHR-BERT, MOTOR
EXCLUDED = {"o017"}  # o017_cpc: excluded from every analysis (the agent's search is analysed as 50 proposals)
MARK = "# ================= SCALING (tiered) ================="
TIERS = [("T1", [("xs", "32M")]), ("T2", [("s", "32M"), ("m", "32M")]),
         ("T3", [("m", "8M"), ("m", "128M"), ("l", "32M"), ("xl", "32M")])]
TOPK = {"T2": 8, "T3": 3}


def discovered():
    return sorted(f"discovered.{os.path.basename(p)[:-3]}.Candidate"
                  for p in glob.glob(os.path.join(ROOT, "autoresearch/objectives/discovered/o*.py"))
                  if os.path.basename(p)[:4] not in EXCLUDED)


def lines(p):
    return [l.rstrip("\n") for l in open(p)] if os.path.exists(p) else []


LADDER_SEEDS = [0, 1, 2, 3, 4]  # pretraining seeds per ladder run; scores are averaged over seeds


def line(obj, size, b, seed=0):
    return f"{obj} {size} {b} {seed} scale scaling"


def block(tier, objs):
    out = []
    for size, b in dict(TIERS)[tier]:
        out.append(f"# block {tier} {size} {b}")
        out += [line(o, size, b, s) for s in LADDER_SEEDS for o in objs]
    return out


def split_queue():
    L = lines(Q)
    if MARK in L:
        i = L.index(MARK)
        return L[:i], L[i:]
    # ladder lines outside the tiered section are dropped if not yet run
    keep = [l for l in L if not (l.endswith(" scale scaling") or l.startswith("# ----------------") or l.startswith("# block"))]
    return keep, []


def rebuild():
    head, _ = split_queue()
    done = set(lines(os.path.join(ROOT, "results", "queue_done.txt")))
    tail = [MARK] + block("T1", BL + discovered())
    # keep already-finished scaling lines out of the way (they are in queue_done and will be skipped anyway)
    open(Q, "w").write("\n".join(head + tail) + "\n")
    print(f"T1 queued: {len(BL) + len(discovered())} objectives at xs/32M")


def scores(size, budget):
    """MIMIC-IV FoMoH mean AUROC on the validation split (the only score used for promotion and selection)."""
    r = pd.read_csv(RUNS, sep="\t")
    r = r[(r.fidelity == "scale") & (r["size"] == size) & (r.budget_tokens == budget) & (r.pretrain_site.fillna("mimic") == "mimic")]
    from autoresearch.tasks import PAPER_TASKS
    if "per_task_val" not in r:
        return pd.Series(dtype=float)
    r = r[r.per_task_val.notna()].copy()
    r["fomoh"] = r.per_task_val.map(lambda s: sum(json.loads(s)[t] for t in PAPER_TASKS) / len(PAPER_TASKS))
    return r.groupby("objective").fomoh.mean().sort_values(ascending=False)


def select():
    """Selection rule: highest mean MIMIC-IV validation score over the rungs every candidate completed (XS, S, Base)."""
    per = pd.concat({z: scores(z, 32_000_000) for z in ("xs", "s", "m")}, axis=1).dropna()
    if per.empty:
        print("no validation scores for XS, S and Base yet"); return
    per = per[per.index.str.startswith("discovered.")]
    per["mean"] = per.mean(axis=1)
    per = per.sort_values("mean", ascending=False)
    print(per.round(4).to_string())
    print("selected:", per.index[0] if len(per) else None)


def promote():
    L = lines(Q)
    have = "\n".join(L)
    if "# block T2" not in have:
        s = scores("xs", 32_000_000)
        disc = [o for o in s.index if o.startswith("discovered.")]
        missing = [o for o in discovered() if o not in s.index]
        if missing:
            print(f"T1 not complete ({len(missing)} discovered objectives missing)"); return
        top = disc[:TOPK["T2"]]
        L += block("T2", BL + top)
        print("T2 promoted:", top)
    elif "# block T3" not in have:
        s = scores("m", 32_000_000)
        disc = [o for o in s.index if o.startswith("discovered.")]
        if len(disc) < TOPK["T2"]:
            print("T2 not complete"); return
        top = disc[:TOPK["T3"]]
        t3 = block("T3", BL + top)
        # local pretraining at the other sites (m/32M), before the expensive l/xl blocks
        local = []
        for site in ("eicu", "nwicu"):
            local.append(f"# block T3local {site} m 32M")
            local += [f"{o} m 32M {s} scale scaling site={site}" for s in LADDER_SEEDS for o in BL + top]
        i = next(k for k, l in enumerate(t3) if l.startswith("# block T3 l "))
        L += t3[:i] + local + t3[i:]
        print("T3 promoted:", top)
    elif "# block FULL" not in have:
        # final stage: full FoMoH protocol (all N, bootstrap, fairness, all 3 sites) from the saved
        # checkpoints of the largest models and the locally pretrained models
        idx = pd.read_csv(os.path.join(ROOT, "checkpoints", "index.tsv"), sep="\t")
        idx["pretrain_site"] = idx.pretrain_site.fillna("mimic")
        t3 = [l for l in L[L.index(next(x for x in L if x.startswith("# block T3"))):] if l and not l.startswith("#")]
        objs = sorted({l.split()[0] for l in t3})
        sel = idx[idx.objective.isin(objs) & (idx.budget_tokens == 32_000_000) & (idx.seed == 0) &
                  (((idx["size"] == "xl") & (idx.pretrain_site == "mimic")) | ((idx["size"] == "m") & (idx.pretrain_site != "mimic")))]
        sel = sel.drop_duplicates(["objective", "size", "pretrain_site"], keep="last")
        if sel.empty:
            print("no T3 checkpoints yet"); return
        L += ["# block FULL"] + [f"@evalckpt {r.run_id} xl - full" for r in sel.itertuples()]
        print(f"FULL promoted: {len(sel)} checkpoints")
    else:
        print("all tiers queued"); return
    open(Q, "w").write("\n".join(L) + "\n")


def status():
    L = lines(Q)
    done = set(lines(os.path.join(ROOT, "results", "queue_done.txt")))
    todo = [l for l in L if l and not l.startswith("#") and l not in done]
    from collections import Counter
    print("pending by kind:", Counter(l.split()[4] + ":" + l.split()[1] + "/" + l.split()[2] for l in todo))


if __name__ == "__main__":
    {"rebuild": rebuild, "promote": promote, "status": status, "select": select}[sys.argv[1]]()
