"""Number macros for the full-protocol XL results, the re-weighting exponent alpha under the full protocol and
the clinical-utility analysis.

Reads results/full/ckpt-*.parquet and results/utility/{overall,bands,groups,paired}.tsv (test split) and writes
paper/generated/numbers_extra.tex.
    python numbers_extra.py
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # repository root
sys.path.insert(0, ROOT)
from autoresearch.tasks import PAPER_TASKS, LABS  # noqa: E402
import full_protocol as PF  # noqa: E402

U = os.path.join(ROOT, "results", "utility")
NS = PF.NS
# alpha runs at Base, 32M tokens, MIMIC-IV pretraining (o050 adds the two auxiliary targets at alpha=0.5)
ALPHA = {"zero": "1116-090456-afa0", "quarter": "1116-171515-3868", "half": "1116-154435-026b", "tquarter": "1116-162817-dd61"}
ALPHA_SEL = "1116-132342-f9f9"


def sg(x, nd=3):
    return ("+" if x >= 0 else "$-$") + f"{abs(x):.{nd}f}"


def f3(x, nd=3):
    return f"{x:.{nd}f}"


def alpha_macros():
    M = {}
    for key, rid in list(ALPHA.items()) + [("sel", ALPHA_SEL)]:
        for site, sk in (("mimic", "M"), ("eicu", "E"), ("nwicu", "W")):
            p = os.path.join(ROOT, "results", "full", f"ckpt-{rid}-{site}.parquet")
            if not os.path.exists(p):
                continue
            d = pd.read_parquet(p).groupby(["task", "n_requested"]).mean(numeric_only=True).reset_index()
            ph = d[d.task.isin(PAPER_TASKS)]
            v = [ph[ph.n_requested == n].auroc.mean() for n in NS]
            top = d.n_requested.max()
            M[f"Aa{key}{sk}fomoh"] = f3(np.mean(v))
            M[f"Aa{key}{sk}nA"] = f3(v[0])
            M[f"Aa{key}{sk}nD"] = f3(v[-1])
            M[f"Aa{key}{sk}labs"] = f3(d[d.task.isin(LABS) & (d.n_requested == top)].auroc.mean())
    return M


def xl_macros():
    """Full protocol, XL on MIMIC-IV: every objective by N."""
    s = PF.per_task(PF.load())
    rows = PF.block(s, "mimic", "mimic", "xl")
    M = {}
    for o, r in rows.items():
        ok = {"o050": "sel", "o049": "cf", "o054": "tte", "clmbr": "clmbr", "mem": "cb", "motor": "motor"}[o]
        for n in NS:
            M[f"X{ok}n{PF.NL[n]}"] = f3(r[n])
        M[f"X{ok}labs"] = f3(r["labs"])
    return M


def utility_macros():
    M = {}
    O = pd.read_csv(os.path.join(U, "overall.tsv"), sep="\t", dtype={"n_req": str})
    B = pd.read_csv(os.path.join(U, "bands.tsv"), sep="\t", dtype={"n_req": str})
    G = pd.read_csv(os.path.join(U, "groups.tsv"), sep="\t", dtype={"n_req": str})
    P = pd.read_csv(os.path.join(U, "paired.tsv"), sep="\t", dtype={"n_req": str})
    SK = {"mimic": "M", "eicu": "E", "nwicu": "W"}
    NK = {"1000": "k", "all": "a"}
    BK = {"<0.5%": "rare", "0.5-2%": "unc", "2-10%": "com", ">=10%": "freq"}
    GK = {"phenotype (index stay)": "pheno", "new diagnosis (suppl.)": "dx", "future phenotype (1y)": "hzone",
          "future phenotype (3y)": "hzthree", "FoMoH lab": "lab", "treatment start (suppl.)": "rx"}

    def put(pref, r):
        M[f"{pref}dauc"] = sg(r.d_auroc)
        M[f"{pref}win"] = str(int(r.sig_win)); M[f"{pref}loss"] = str(int(r.sig_loss)); M[f"{pref}k"] = str(int(r.tasks))
        M[f"{pref}xa"] = sg(r.extra_alert, 0)
        if "extra_alert_lo" in r:
            M[f"{pref}xaci"] = f"{sg(r.extra_alert_lo, 0)} to {sg(r.extra_alert_hi, 0)}"
        M[f"{pref}ala"] = f"{int(r.alert_a):,}"; M[f"{pref}alb"] = f"{int(r.alert_b):,}"
        M[f"{pref}rel"] = f"{100 * (r.alert_a / max(r.alert_b, 1) - 1):+.0f}\\%".replace("+", "+").replace("-", "$-$")
        M[f"{pref}nnea"] = f"{r.nne_a:.0f}"; M[f"{pref}nneb"] = f"{r.nne_b:.0f}"
        M[f"{pref}fa"] = sg(r.d_fa80, 0).replace("+-", "-")
        M[f"{pref}fa"] = (("+" if r.d_fa80 >= 0 else "$-$") + f"{abs(int(r.d_fa80)):,}")

    for b in ("clmbr", "motor", "mem"):
        bk = {"clmbr": "C", "motor": "T", "mem": "B"}[b]
        for _, r in O[(O.a == "o050") & (O.b == b) & (O["size"] == "xl")].iterrows():
            put(f"U{bk}{SK[r.site]}{NK[r.n_req]}", r)
        for _, r in B[(B.a == "o050") & (B.b == b) & (B["size"] == "xl")].iterrows():
            put(f"U{bk}{SK[r.site]}{NK[r.n_req]}{BK[r.band]}", r)
        for _, r in G[(G.a == "o050") & (G.b == b) & (G["size"] == "xl") & G.group.isin(GK)].iterrows():
            put(f"U{bk}{SK[r.site]}{NK[r.n_req]}{GK[r.group]}", r)
    # future-incidence detail (MIMIC-IV, all labels, vs CLMBR)
    h = P[(P.a == "o050") & (P.b == "clmbr") & (P.site == "mimic") & (P.n_req == "all") & P.task.str.startswith("hz")]
    if len(h):
        M["Uhzpos"] = f"{int(h[h.task.str.startswith('hz1y')].pos.sum()):,}"
        M["Uhzposthree"] = f"{int(h[h.task.str.startswith('hz3y')].pos.sum()):,}"
        lead = pd.concat([h.lead_a, h.lead_b]).dropna()
        M["Uleadlo"] = f"{lead.quantile(0.25) / 30.4:.0f}"; M["Uleadhi"] = f"{lead.quantile(0.75) / 30.4:.0f}"
        M["Uleadda"] = f"{(h.lead_a - h.lead_b).median():+.0f}".replace("-", "$-$")
        for t, k in (("hz3y_htn", "htn"), ("hz3y_osteoporosis", "ost"), ("hz3y_schizophrenia", "scz"), ("hz3y_ami", "ami")):
            x = h[h.task == t]
            if len(x):
                M[f"Uhz{k}"] = sg(x.d_auroc.iloc[0])
    return M


def write(path, M, note):
    with open(path, "w") as f:
        f.write(f"% generated by paper/numbers_extra.py ({note})\n")
        for k, v in M.items():
            assert k.isalpha(), k
            f.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")


def main():
    M = dict(alpha_macros())
    M.update(xl_macros())
    M.update(utility_macros())
    os.makedirs(os.path.join(HERE, "generated"), exist_ok=True)
    write(os.path.join(HERE, "generated", "numbers_extra.tex"), M, "full protocol, alpha, utility")
    for k, v in M.items():
        print(k, v)


if __name__ == "__main__":
    main()
