"""Frequency-weighting exponent alpha: target mass by event category and downstream trade-offs.

Uses only existing runs (no new pretraining). Writes figures/fig_alpha_tradeoff.pdf and
generated/alpha_summary.json.
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
AM = os.path.dirname(HERE)  # repository root
sys.path.insert(0, AM)
import analyze  # noqa: E402
from autoresearch.tasks import PAPER_TASKS, LABS  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "legend.frameon": False})
MM = 1 / 25.4
OUT = {}

# ------------------------------------------------------------------ 1. target mass by category
voc = json.load(open(os.path.join(AM, "cache", "vocab.json")))
f = np.load(os.path.join(AM, "cache", "base_freq.npy")).astype(np.float64)
names = voc["base_names"]
def cat(n):
    for p, c in (("LAB//", "Laboratory"), ("VITAL//", "Vital sign"), ("MED//", "Medication"), ("DX//", "Diagnosis")):
        if n.startswith(p):
            return c
    return "Admin/other"
cats = np.array([cat(n) for n in names])
CATS = ["Vital sign", "Laboratory", "Medication", "Diagnosis", "Admin/other"]
ALPHAS = np.round(np.linspace(0, 1, 21), 2)


def weights(alpha):
    """exactly as in o036/o046/o047: w = ((f+100)/mean)^-alpha, normalised to mean 1 under the data."""
    ff = f + 100
    w = (ff / ff.mean()) ** -alpha
    return w / np.average(w, weights=f) if f.sum() else w


mass = {}
for a in ALPHAS:
    q = f * weights(a); q = q / q.sum()
    mass[a] = {c: float(q[cats == c].sum()) for c in CATS}
mass = pd.DataFrame(mass).T
OUT["target_mass"] = mass.loc[[0.0, 0.25, 0.5, 0.75, 1.0]].round(4).to_dict()
OUT["n_codes"] = {c: int((cats == c).sum()) for c in CATS}
# share of target mass carried by the lab codes that define the six lab tasks
LABCODE = {"lab_aki": "LAB//CREATININE", "lab_anemia": "LAB//HEMOGLOBIN", "lab_hyperkalemia": "LAB//POTASSIUM",
           "lab_hypoglycemia": "LAB//GLUCOSE", "lab_hyponatremia": "LAB//SODIUM", "lab_thrombocytopenia": "LAB//PLATELETS"}
idx = {n: i for i, n in enumerate(names)}
OUT["labcode_found"] = {t: (c in idx) for t, c in LABCODE.items()}

# ------------------------------------------------------------------ 2. downstream AUROC by task family vs alpha
r = analyze.load()
SWEEP = {"clmbr": 0.0, "o047_wntp_a025": 0.25, "o036_reweighted_ntp": 0.5, "o046_wntp_a075": 0.75}
FAM = {"Acute": ["mortality", "long_los", "readmission"],
       "Common phenotypes": ["pheno_ami", "pheno_htn", "pheno_ischemic_stroke", "pheno_t2dm", "pheno_osteoporosis"],
       "Rare phenotypes": ["pheno_celiac", "pheno_cll", "pheno_masld", "pheno_pancreatic_cancer", "pheno_schizophrenia", "pheno_sle"],
       "Laboratory": LABS}
CONDS = [("XS, 8M tokens", "screen", "xs", 8_000_000), ("XS, 32M", "scale", "xs", 32_000_000),
         ("S, 32M", "scale", "s", 32_000_000), ("Base, 32M", "scale", "m", 32_000_000)]
rows = []
for lab, fid, z, b in CONDS:
    d = r[(r.fidelity == fid) & (r["size"] == z) & (r.budget_tokens == b) & (r.pretrain_site.fillna("mimic") == "mimic")]
    for n, a in SWEEP.items():
        dd = d[d.name == n]
        for _, x in dd.iterrows():
            pt = json.loads(x.per_task)
            row = {"cond": lab, "name": n, "alpha": a, "seed": x.seed}
            for fam, ts in FAM.items():
                row[fam] = np.mean([pt[t] for t in ts]) if all(t in pt for t in ts) else np.nan
            row["Phenotypes"] = np.mean([pt[t] for t in FAM["Common phenotypes"] + FAM["Rare phenotypes"]])
            for t in PAPER_TASKS + LABS:
                row[t] = pt.get(t, np.nan)
            for site in ("eicu", "nwicu"):
                ps = x.get(f"per_task_{site}")
                if isinstance(ps, str):
                    pp = json.loads(ps)
                    row[f"{site}_pheno"] = np.mean([pp[t] for t in pp if t.startswith("pheno_")])
                    row[f"{site}_acute"] = np.mean([pp[t] for t in pp if not t.startswith("pheno_")])
            rows.append(row)
R = pd.DataFrame(rows)
G = R.groupby(["cond", "alpha"]).mean(numeric_only=True).reset_index()
SD = R.groupby(["cond", "alpha"]).std(numeric_only=True).reset_index()
OUT["family_by_alpha"] = {c: G[G.cond == c].set_index("alpha")[["Acute", "Common phenotypes", "Rare phenotypes", "Laboratory"]].round(4).to_dict()
                          for c, *_ in CONDS}
OUT["external_by_alpha"] = {c: G[G.cond == c].set_index("alpha")[[k for k in G.columns if k.startswith(("eicu", "nwicu"))]].round(4).to_dict()
                            for c, *_ in CONDS[1:]}
OUT["seed_sd_xs8M"] = SD[SD.cond == "XS, 8M tokens"].set_index("alpha")[["Acute", "Common phenotypes", "Rare phenotypes", "Laboratory"]].round(4).to_dict()

# per-task sensitivity: change from alpha=0 to alpha=0.5, averaged over the four conditions
sens = {}
for t in PAPER_TASKS + LABS:
    v = [G[(G.cond == c) & (G.alpha == 0.5)][t].values[0] - G[(G.cond == c) & (G.alpha == 0.0)][t].values[0] for c, *_ in CONDS]
    v = [x for x in v if np.isfinite(x)]
    sens[t] = (float(np.mean(v)), float(np.min(v)), float(np.max(v)), int(np.sum(np.array(v) > 0)))
OUT["task_delta_a05_vs_a0"] = {t: [round(x, 4) for x in v[:3]] + [v[3]] for t, v in sens.items()}

# prevalence (MIMIC-IV test) for each task, from the cohort table used in the paper
PREV = {"mortality": 9.3, "readmission": 20.6, "long_los": 51.0, "pheno_ami": 8.6, "pheno_celiac": 0.22, "pheno_cll": 0.07,
        "pheno_htn": 46.1, "pheno_ischemic_stroke": 2.7, "pheno_masld": 0.68, "pheno_osteoporosis": 3.0,
        "pheno_pancreatic_cancer": 0.29, "pheno_schizophrenia": 0.58, "pheno_sle": 0.31, "pheno_t2dm": 14.3,
        "lab_aki": 12.2, "lab_anemia": 6.9, "lab_hyperkalemia": 6.0, "lab_hypoglycemia": 6.6, "lab_hyponatremia": 5.0,
        "lab_thrombocytopenia": 6.7}
ph = [t for t in PAPER_TASKS if t.startswith("pheno_")]
rho = spearmanr([np.log(PREV[t]) for t in ph], [sens[t][0] for t in ph])
OUT["phenotype_delta_vs_logprev_spearman"] = [round(rho.correlation, 3), round(rho.pvalue, 4)]

# lab tasks: how much target mass does the defining lab code lose at alpha=0.5?
lm = {}
for t, c in LABCODE.items():
    if c in idx:
        i = idx[c]
        q0 = f[i] / f.sum(); q5 = (f * weights(0.5))[i] / (f * weights(0.5)).sum()
        lm[t] = {"code": c, "freq_share": round(float(q0), 5), "mass_ratio_a05": round(float(q5 / q0), 3), "delta": round(sens[t][0], 4)}
OUT["lab_code_mass"] = lm

# ------------------------------------------------------------------ 3. matched alpha=0 vs 0.5 pairs within auxiliary contexts
PAIRS = [("plain next event", "clmbr", "o036_reweighted_ntp"), ("+ next-day bag", "o027_ntp_bag", "o048_wntp_bag"),
         ("+ coarse-to-fine", "o015_coarse2fine", "o049_wntp_c2f")]
pairs = {}
for lab, fid, z, b in CONDS[:2]:
    d = r[(r.fidelity == fid) & (r["size"] == z) & (r.budget_tokens == b) & (r.pretrain_site.fillna("mimic") == "mimic")]
    for ctx, a0, a5 in PAIRS:
        out = {}
        for fam, ts in list(FAM.items()) + [("Phenotypes", FAM["Common phenotypes"] + FAM["Rare phenotypes"])]:
            def fv(nm):
                vv = [np.mean([json.loads(p)[t] for t in ts]) for p in d[d.name == nm].per_task if all(t in json.loads(p) for t in ts)]
                return np.mean(vv) if vv else np.nan
            v0, v5 = fv(a0), fv(a5)
            out[fam] = round(float(v5 - v0), 4)
        out["n_seeds"] = (int((d.name == a0).sum()), int((d.name == a5).sum()))
        pairs[f"{lab} | {ctx}"] = out
OUT["matched_pairs_delta_a05_minus_a0"] = pairs

json.dump(OUT, open(os.path.join(HERE, "generated", "alpha_summary.json"), "w"), indent=1, default=float)

# ------------------------------------------------------------------ figure
C4 = {0.0: "#0072B2", 0.25: "#56B4E9", 0.5: "#D55E00", 0.75: "#E69F00"}
CC = {"Vital sign": "#4D4D4D", "Laboratory": "#8C8C8C", "Medication": "#E69F00", "Diagnosis": "#D55E00", "Admin/other": "#D9D9D9"}
fig = plt.figure(figsize=(183 * MM, 112 * MM))
gs = fig.add_gridspec(2, 3, wspace=0.45, hspace=0.6, left=0.085, right=0.985, top=0.93, bottom=0.15)

def panel(ax, s, x=-0.2):
    ax.text(x, 1.06, s, transform=ax.transAxes, fontsize=9, fontweight="bold")

# a: target mass by category vs alpha
ax = fig.add_subplot(gs[0, 0]); panel(ax, "a")
bottom = np.zeros(len(ALPHAS))
for c in CATS:
    ax.fill_between(ALPHAS, bottom, bottom + mass[c].values, color=CC[c], lw=0, label=c)
    bottom += mass[c].values
for a in (0.25, 0.5, 0.75):
    ax.axvline(a, color="white", lw=0.6, ls=":")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel(r"weighting exponent $\alpha$  ($w \propto f^{-\alpha}$)")
ax.set_ylabel("share of next-event target mass")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=5.6, handlelength=1)
ax.set_title("Where the learning signal goes", loc="left", fontweight="bold")

# b: family AUROC vs alpha at Base (and XS 8M with seeds)
ax = fig.add_subplot(gs[0, 1]); panel(ax, "b")
FC = {"Acute": "#333333", "Common phenotypes": "#E69F00", "Rare phenotypes": "#D55E00", "Laboratory": "#0072B2"}
g = G[G.cond == "Base, 32M"].sort_values("alpha")
for fam in FAM:
    y = g[fam].values - g[fam].values[0]
    ax.plot(g.alpha, y, color=FC[fam], marker="o", ms=3, lw=1.2, label=fam)
ax.axhline(0, color="#999999", lw=0.5)
ax.set_xticks([0, 0.25, 0.5, 0.75]); ax.set_xlabel(r"$\alpha$ (Base backbone, 32M tokens)")
ax.set_ylabel(r"$\Delta$ AUROC vs $\alpha=0$ (CLMBR)")
ax.legend(fontsize=5.6, loc="lower left")
ax.set_title("Task families respond differently", loc="left", fontweight="bold")

# c: phenotype vs lab plane, all conditions
ax = fig.add_subplot(gs[0, 2]); panel(ax, "c")
mk = {"XS, 8M tokens": "s", "XS, 32M": "^", "S, 32M": "D", "Base, 32M": "o"}
for cnd, *_ in CONDS[1:]:  # XS/8M runs predate the lab tasks
    g = G[G.cond == cnd].sort_values("alpha")
    x0, y0 = g.Phenotypes.values[0], g.Laboratory.values[0]
    ax.plot(g.Phenotypes - x0, g.Laboratory - y0, color="#BBBBBB", lw=0.7, zorder=1)
    for _, row in g.iterrows():
        ax.scatter(row.Phenotypes - x0, row.Laboratory - y0, color=C4[row.alpha], marker=mk[cnd], s=16, zorder=3, lw=0)
ax.axhline(0, color="#999999", lw=0.5); ax.axvline(0, color="#999999", lw=0.5)
ax.set_xlabel(r"$\Delta$ phenotype AUROC vs $\alpha=0$"); ax.set_ylabel(r"$\Delta$ laboratory AUROC vs $\alpha=0$")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=C4[a], ms=4, label=f"α={a:g}") for a in C4] + \
    [Line2D([], [], marker=mk[c], ls="", color="#666666", ms=3.5, label=c) for c, *_ in CONDS[1:]]
ax.legend(handles=h, fontsize=5.0, ncol=2, loc="lower left", handletextpad=0.2, columnspacing=0.6)
ax.set_title("Phenotype–laboratory plane", loc="left", fontweight="bold")

# d: per-task delta (alpha .5 vs 0) vs prevalence
ax = fig.add_subplot(gs[1, 0:2]); panel(ax, "d", x=-0.08)
tasks = sorted(PAPER_TASKS + LABS, key=lambda t: sens[t][0])
TL = {"mortality": "Mortality", "readmission": "Readmission", "long_los": "Long LOS", "pheno_ami": "AMI", "pheno_celiac": "Celiac",
      "pheno_cll": "CLL", "pheno_htn": "HTN", "pheno_ischemic_stroke": "Stroke", "pheno_masld": "MASLD", "pheno_osteoporosis": "Osteop.",
      "pheno_pancreatic_cancer": "Panc. ca.", "pheno_schizophrenia": "Schizo.", "pheno_sle": "SLE", "pheno_t2dm": "T2DM",
      "lab_aki": "AKI", "lab_anemia": "Anaemia", "lab_hyperkalemia": "Hyper-K", "lab_hypoglycemia": "Hypo-glyc.",
      "lab_hyponatremia": "Hypo-Na", "lab_thrombocytopenia": "Thrombocyt."}
def fam_of(t):
    for fam, ts in FAM.items():
        if t in ts:
            return fam
for i, t in enumerate(tasks):
    m_, lo_, hi_, k = sens[t]
    ax.plot([i, i], [lo_, hi_], color=FC[fam_of(t)], lw=0.8, alpha=0.6)
    ax.scatter(i, m_, color=FC[fam_of(t)], s=14, zorder=3)
ax.axhline(0, color="#999999", lw=0.5)
ax.set_xticks(range(len(tasks))); ax.set_xticklabels([TL[t] for t in tasks], rotation=60, ha="right", fontsize=5.8)
ax.set_ylabel(r"$\Delta$ AUROC, $\alpha=0.5$ vs $0$")
ax.set_title("Per task: mean and range over four model/budget conditions", loc="left", fontweight="bold")

# e: matched pairs in auxiliary contexts
ax = fig.add_subplot(gs[1, 2]); panel(ax, "e")
keys = list(pairs)
fams = ["Phenotypes", "Laboratory", "Acute"]
for j, fam in enumerate(fams):
    vals = [pairs[k][fam] for k in keys]
    ax.scatter(vals, np.arange(len(keys)) + (j - 1) * 0.22, color={"Phenotypes": "#D55E00", "Laboratory": "#0072B2", "Acute": "#333333"}[fam],
               s=14, label=fam, zorder=3)
ax.axvline(0, color="#999999", lw=0.5)
ax.set_yticks(range(len(keys))); ax.set_yticklabels([k.replace(" | ", "\n") for k in keys], fontsize=5.4)
ax.invert_yaxis(); ax.set_xlabel(r"$\Delta$ AUROC, $\alpha=0.5$ minus $\alpha=0$")
ax.legend(fontsize=5.4, loc="lower right")
ax.set_title("Same contrast, other objectives", loc="left", fontweight="bold")
fig.savefig(os.path.join(HERE, "figures", "fig_alpha_tradeoff.pdf")); plt.close(fig)
print(json.dumps(OUT, indent=1, default=float))
