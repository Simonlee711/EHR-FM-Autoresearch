"""Figures 1-5 and Table 1 for the Nature Machine Intelligence manuscript.

All numbers are read from ../results/runs.tsv (test split). Run with
  python make_figures.py
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # repository root
import analyze  # noqa: E402
from autoresearch.tasks import PAPER_TASKS, LABS  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

FIG = os.path.join(HERE, "figures")
GEN = os.path.join(HERE, "generated")
os.makedirs(FIG, exist_ok=True); os.makedirs(GEN, exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "lines.linewidth": 1.0, "legend.frameon": False,
})
MM = 1 / 25.4
W2 = 183 * MM  # double-column width

# ---------------------------------------------------------------- palette (Okabe-Ito based)
SEL = "o050_wntp_bag_c2f"
C = {SEL: "#D55E00", "o054_wntp_tte": "#E69F00", "o049_wntp_c2f": "#F0C05A",
     "clmbr": "#0072B2", "motor": "#009E73", "mem": "#CC79A7"}
GREY = "#B8B8B8"
import names as NN  # noqa: E402
from names import short as _short  # noqa: E402  agent objectives are "Agent k" (order written)
PRETTY = {}
BASELINE_OBJS = ["clmbr", "motor", "mem"]
TOP3 = [SEL, "o054_wntp_tte", "o049_wntp_c2f"]
SIZES = ["xs", "s", "m", "l", "xl"]
SIZE_LBL = {"xs": "XS\n0.96M", "s": "S\n5.1M", "m": "Base\n15M", "l": "Large\n38M", "xl": "XL\n86M"}
FAMC = {"autoregressive": "#D55E00", "temporal": "#E69F00", "hierarchical": "#7B61C9", "masking": "#0072B2",
        "denoising": "#56B4E9", "contrastive": "#009E73", "jepa": "#CC79A7", "baseline": "#222222", "random": "#9A9A9A"}
FAM_LBL = {"autoregressive": "Autoregressive", "temporal": "Temporal", "hierarchical": "Hierarchical",
           "masking": "Masked modelling", "denoising": "Denoising", "contrastive": "Contrastive",
           "jepa": "Latent prediction", "baseline": "Baseline", "random": "Random search"}
TASK_LBL = {"mortality": "Mortality", "readmission": "Readmission", "long_los": "Long LOS", "pheno_ami": "AMI",
            "pheno_celiac": "Celiac", "pheno_cll": "CLL", "pheno_htn": "Hypertension", "pheno_ischemic_stroke": "Stroke",
            "pheno_masld": "MASLD", "pheno_osteoporosis": "Osteoporosis", "pheno_pancreatic_cancer": "Pancreatic ca.",
            "pheno_schizophrenia": "Schizophrenia", "pheno_sle": "SLE", "pheno_t2dm": "T2DM",
            "lab_aki": "AKI", "lab_anemia": "Anaemia", "lab_hyperkalemia": "Hyperkalaemia",
            "lab_hypoglycemia": "Hypoglycaemia", "lab_hyponatremia": "Hyponatraemia", "lab_thrombocytopenia": "Thrombocytopenia"}

NUM = {}  # numbers exported to the manuscript as \N... macros


def col(n):
    return C.get(n, GREY)


def label(n):
    return _short(n)


def panel(ax, letter, x=-0.16, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name)); plt.close(fig)


# ================================================================ data
analyze.PAPER_EXCLUDE |= {"discovered.o017_cpc.Candidate"}  # lowest-scoring agent objective, excluded so the search has 50
r = analyze.load()
r["ps"] = r.pretrain_site.fillna("mimic")
LIN = analyze.lineage()
screen = r[(r.fidelity == "screen") & (r["size"] == "xs") & (r.budget_tokens == 8_000_000)]
lb = analyze.leaderboard(r)  # search-scale leaderboard (seed-averaged)
lb = lb.set_index("name")
sc = r[r.fidelity == "scale"]
ladder32 = sc[(sc.budget_tokens == 32_000_000) & (sc.ps == "mimic")]
promoted = sorted(ladder32[ladder32["size"] != "xs"].name.unique())
agents_promoted = [n for n in promoted if n not in BASELINE_OBJS]


def site_tasks(site):
    ref = sc[sc[f"per_task_{site}"].notna() & (sc.ps == "mimic")]
    return sorted(json.loads(ref.iloc[0][f"per_task_{site}"]))


TS = {"eicu": site_tasks("eicu"), "nwicu": site_tasks("nwicu")}


def scores(size, budget, ps="mimic"):
    """name -> {mimic, eicu, nwicu, labs} FoMoH mean AUROC, test split (matched tasks for local runs)."""
    d = sc[(sc["size"] == size) & (sc.budget_tokens == budget) & (sc.ps == ps)]
    out = {}
    for _, x in d.iterrows():
        if ps == "mimic":
            out[x["name"]] = {"mimic": x.fomoh, "eicu": x.score_eicu, "nwicu": x.score_nwicu, "labs": x.labs,
                              "pt": json.loads(x.per_task)}
        else:
            pt = json.loads(x.per_task)
            out[x["name"]] = {ps: float(np.mean([pt[t] for t in TS[ps]])), "mimic_transport": x.score_mimic}
    return out


LAD = {z: scores(z, 32_000_000) for z in SIZES}
TOK = {b: scores("m", b) for b in (8_000_000, 32_000_000, 128_000_000)}
LOC = {s: scores("m", 32_000_000, s) for s in ("eicu", "nwicu")}


def best_baseline(dct, key):
    v = [dct[n][key] for n in BASELINE_OBJS if n in dct and np.isfinite(dct[n].get(key, np.nan))]
    return max(v) if v else np.nan


# selection score: mean MIMIC-IV over XS, S, Base (sizes run for every promoted objective)
selscore = {n: np.mean([LAD[z][n]["mimic"] for z in ("xs", "s", "m")]) for n in promoted}
assert max((selscore[n], n) for n in agents_promoted)[1] == SEL, "selection rule no longer picks o050"


# ================================================================ Figure 1: study design (schematic)
def box(ax, x, y, w, h, text, fc="#F2F2F2", ec="#666666", fs=6.3, bold=False, tc="#111111", lw=0.6, r_=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r_}", fc=fc, ec=ec, lw=lw,
                                transform=ax.transAxes, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, transform=ax.transAxes,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color="#444444", lw=0.8, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), transform=ax.transAxes, arrowstyle=style, mutation_scale=7,
                                 color=color, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", clip_on=False))


def fig1():
    """Hero schematic: five grey panels, numbered, minimal glyphs (dissertation hero style)."""
    from matplotlib.patches import Circle, Rectangle
    fig = plt.figure(figsize=(W2, 66 * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 183); ax.set_ylim(0, 66); ax.axis("off")
    K = "#111111"; G = "#8A8A8A"; BG = "#EFEFEF"; LG = "#BDBDBD"
    margin, gap = 1.5, 4.2
    pw = (183 - 2 * margin - 4 * gap) / 5
    ph, py = 61.0, 2.5
    px = [margin + i * (pw + gap) for i in range(5)]
    titles = ["Fixed model", "Agent writes code", "Hill-climbing", "Scaling ladder", "Validation"]
    caps = ["MIMIC-IV ICU records;\ntokenizer, transformer and\nprobe held fixed",
            "one hypothesis per proposal;\nonly the pretraining\nobjective changes",
            f"{len(NN.NUMBER)} proposals at\n1M parameters, vs random\nsearch on the same parts",
            f"{len(NN.NUMBER) + 3} → 6 objectives; promote\nwhat keeps its lead; select\non MIMIC-IV only",
            "two external ICU datasets\nand a second architecture\n(Mamba-2), never used\nfor selection"]
    for i, x in enumerate(px):
        ax.add_patch(FancyBboxPatch((x, py), pw, ph, boxstyle="round,pad=0,rounding_size=2.0", fc=BG, ec="none"))
        ax.add_patch(Circle((x + 4.3, py + ph - 5.0), 2.3, fc=K, ec="none"))
        ax.text(x + 4.3, py + ph - 5.0, str(i + 1), ha="center", va="center", color="white", fontsize=6.6, fontweight="bold")
        ax.text(x + 7.8, py + ph - 5.0, titles[i], ha="left", va="center", fontsize=7.0, fontweight="bold")
        ax.text(x + pw / 2, py + 2.6, caps[i], ha="center", va="bottom", fontsize=5.3, color="#555555", linespacing=1.3)
        if i < 4:
            cx = x + pw + gap / 2
            ax.plot([cx - 0.8, cx + 0.8, cx - 0.8], [py + ph / 2 + 2.6, py + ph / 2, py + ph / 2 - 2.6], color="#9A9A9A", lw=1.5,
                    solid_capstyle="round", solid_joinstyle="round")
    rng = np.random.default_rng(7)
    yc = 36.0  # vertical centre of the glyph area

    # ---- 1: event grid -> transformer stack
    x0 = px[0]
    for rr in range(5):
        for cc in range(6):
            ax.add_patch(Circle((x0 + 4.6 + cc * 2.45, yc + 5.2 - rr * 2.6), 0.8, fc=K if rng.random() > 0.22 else "white", ec=K, lw=0.5))
    ax.text(x0 + 2.0, yc, "$x$", fontsize=7.5, ha="center", va="center")
    ax.text(x0 + 10.7, yc - 9.0, "events over time", ha="center", fontsize=5.2, color=G)
    ax.add_patch(FancyArrowPatch((x0 + 18.4, yc), (x0 + 21.4, yc), arrowstyle="-|>", mutation_scale=6, color=K, lw=0.8))
    for k in range(3):
        ax.add_patch(FancyBboxPatch((x0 + 22.2, yc - 5.6 + k * 3.9), 7.4, 3.0, boxstyle="round,pad=0,rounding_size=0.7", fc="white", ec=K, lw=0.7))
    ax.text(x0 + 25.9, yc - 9.0, "transformer", ha="center", fontsize=5.2, color=G)
    ax.text(x0 + pw / 2, 17.4, "1M → 86M parameters", ha="center", fontsize=5.6)

    # ---- 2: parent -> child under a hypothesis
    x0 = px[1]; r_ = 3.9
    ax.add_patch(Circle((x0 + 6.8, yc - 1.0), r_, fc="white", ec=K, lw=0.9))
    ax.text(x0 + 6.8, yc - 1.0, r"$\phi_{k}$", ha="center", va="center", fontsize=8)
    ax.add_patch(Circle((x0 + pw - 6.8, yc - 1.0), r_, fc="#DADADA", ec=K, lw=0.9, ls=(0, (2.0, 1.3))))
    ax.text(x0 + pw - 6.8, yc - 1.0, r"$\phi_{k+1}$", ha="center", va="center", fontsize=7.5)
    ax.add_patch(FancyArrowPatch((x0 + 6.8 + r_ + 0.3, yc - 1.0), (x0 + pw - 6.8 - r_ - 0.3, yc - 1.0), arrowstyle="-|>", mutation_scale=7, color=K, lw=0.9))
    mx = x0 + pw / 2
    ax.add_patch(Rectangle((mx - 1.9, yc + 6.0), 3.8, 3.8, fc=K, ec="none"))
    ax.text(mx + 2.6, yc + 7.9, "$h_k$", fontsize=7, va="center")
    ax.add_patch(FancyArrowPatch((mx, yc + 6.0), (mx, yc - 0.4), arrowstyle="-|>", mutation_scale=6, color=K, lw=0.8))
    ax.text(mx, yc - 3.4, "write code", ha="center", va="top", fontsize=5.2, color=G)
    ax.text(x0 + pw / 2, 19.0, r"keep if $s(\phi_{k+1}) > s(\phi_k)$" + "\nover 3 seeds", ha="center", va="center", fontsize=5.6, linespacing=1.3)

    # ---- 3: hill-climbing trajectory (real search scores, stylised)
    x0 = px[2]; L, Rr, B, T = x0 + 3.5, x0 + pw - 3.0, 18.5, 50.5
    d = screen[screen.seed == 0].sort_values("run_id")
    ag = d[d.objective.str.startswith("discovered.")].drop_duplicates("objective").copy()
    ag = ag.sort_values("run_id")
    rs = d[d.objective.str.startswith("random:")].drop_duplicates("objective")
    bl = lb.loc[BASELINE_OBJS].score.max()
    lo, hi = 0.60, ag.score_mean_auroc.max() + 0.006
    n = len(ag)
    def X(i): return L + (i - 0.5) / n * (Rr - L)
    def Y(v): return B + (min(max(v, lo), hi) - lo) / (hi - lo) * (T - B)
    vis = ag.score_mean_auroc.values
    for i, v in enumerate(vis):
        if v >= lo:
            ax.add_patch(Circle((X(i + 1), Y(v)), 0.42, fc="#C8C8C8", ec="none", zorder=2))
    cm = np.maximum.accumulate(vis)
    xs_ = [X(i + 0.5) for i in range(n + 1)]; ys_ = [Y(c) for c in cm] + [Y(cm[-1])]
    ax.step(xs_, ys_, where="post", color=K, lw=1.2, zorder=4)
    rcm = np.maximum.accumulate(rs.score_mean_auroc.values)
    xr = [X(i + 0.5) for i in range(len(rcm) + 1)]; yr = [Y(c) for c in rcm] + [Y(rcm[-1])]
    ax.step(xr, yr, where="post", color="#9A9A9A", lw=1.0, ls=(0, (1.2, 1.0)), zorder=3)
    ax.plot([L, Rr], [Y(bl), Y(bl)], color=K, lw=0.8, ls=(0, (2.4, 1.6)), zorder=3)
    ax.text(Rr, Y(cm[-1]) + 1.2, "agent", fontsize=5.3, ha="right", va="bottom")
    bb = dict(boxstyle="square,pad=0.08", fc=BG, ec="none")
    ax.text(X(len(rcm)) + 0.4, Y(rcm[-1]) - 2.6, "random", fontsize=5.3, ha="left", va="center", color="#666666", bbox=bb, zorder=5)
    ax.text(Rr, Y(bl) - 1.0, "best baseline", fontsize=5.3, ha="right", va="top", bbox=bb, zorder=5)
    ax.plot([L, Rr], [B - 1.0, B - 1.0], color="#9A9A9A", lw=0.5)
    ax.text((L + Rr) / 2, B - 1.8, "proposals →", ha="center", va="top", fontsize=5.2, color="#555555")

    # ---- 4: scaling ladder (real MIMIC-IV values, stylised)
    x0 = px[3]; L, Rr, B, T = x0 + 4.0, x0 + pw - 4.0, 20.5, 49.0
    vals = [LAD[z][n_]["mimic"] for z in SIZES for n_ in LAD[z] if n_ in promoted and n_ not in BASELINE_OBJS] + [best_baseline(LAD[z], "mimic") for z in SIZES]
    lo, hi = min(vals) - 0.002, max(vals) + 0.002
    Xs = np.linspace(L, Rr, 5)
    def Y2(v): return B + (v - lo) / (hi - lo) * (T - B)
    for n_ in promoted:
        if n_ in BASELINE_OBJS or n_ == SEL:
            continue
        ys = [LAD[z].get(n_, {}).get("mimic", np.nan) for z in SIZES]
        ax.plot(Xs, [Y2(v) for v in ys], color=LG, lw=0.7, marker="o", ms=1.4, mfc=LG, mec="none")
    bm = [best_baseline(LAD[z], "mimic") for z in SIZES]
    ax.plot(Xs, [Y2(v) for v in bm], color=K, lw=0.8, ls=(0, (2.4, 1.6)), marker="o", ms=2.0, mfc="white", mec=K, mew=0.5)
    sv = [LAD[z][SEL]["mimic"] for z in SIZES]
    ax.plot(Xs, [Y2(v) for v in sv], color=K, lw=1.3, marker="o", ms=2.3)
    ax.text(Xs[-1] + 0.5, Y2(sv[-1]) + 1.2, "selected", fontsize=5.3, ha="right", va="bottom")
    ax.text(Xs[-1] + 0.5, Y2(bm[-1]) - 2.4, "best baseline", fontsize=5.3, ha="right", va="top")
    ax.plot([L - 1.2, Rr + 1.2], [B - 1.5, B - 1.5], color="#9A9A9A", lw=0.5)
    for xx, z in zip(Xs, SIZES):
        ax.text(xx, B - 2.3, SIZE_NAME_SHORT[z], ha="center", va="top", fontsize=5.0, color="#555555")

    # ---- 5: selected model -> three validation targets
    x0 = px[4]; sx, sy = x0 + 6.0, yc - 1.0
    ax.plot(sx, sy, marker="*", ms=16, color=K, mec="none")
    ax.text(sx, sy - 5.0, "selected", ha="center", va="top", fontsize=5.8, fontweight="bold")
    for name, ty, filled in (("eICU-CRD", yc + 9.0, True), ("NWICU", yc - 1.0, True), ("Mamba-2", yc - 11.0, False)):
        tx = x0 + 17.5
        ax.add_patch(FancyArrowPatch((sx + 3.0, sy), (tx - 2.9, ty), arrowstyle="-|>", mutation_scale=6, color=K, lw=0.7))
        ax.add_patch(Circle((tx, ty), 2.6, fc="white" if filled else "#DADADA", ec=K, lw=0.8, ls="-" if filled else (0, (2, 1.2))))
        ax.text(tx + 3.5, ty, name, ha="left", va="center", fontsize=5.4)
    save(fig, "fig1_study_design.pdf")


SIZE_NAME_SHORT = {"xs": "XS", "s": "S", "m": "Base", "l": "Large", "xl": "XL"}
AM = os.path.dirname(HERE)  # repository root
UT = os.path.join(AM, "results", "utility")
BASE_COL = {"clmbr": C["clmbr"], "motor": C["motor"], "mem": C["mem"]}


def lbl_num(n):
    """'Agent 45' for agent objectives, baseline names otherwise."""
    return label(n)


# ================================================================ Figure 2: the search
def fig2():
    FH = 118
    fig = plt.figure(figsize=(W2, FH * MM))
    gsa = fig.add_gridspec(1, 1, left=0.065, right=0.60, top=0.93, bottom=0.61)
    gsB = fig.add_gridspec(1, 1, left=0.70, right=0.99, top=0.93, bottom=0.61)
    gsC = fig.add_gridspec(1, 1, left=0.065, right=0.36, top=0.43, bottom=0.13)
    gsD = fig.add_gridspec(1, 1, left=0.47, right=0.70, top=0.43, bottom=0.13)
    gse = fig.add_gridspec(1, 1, left=0.80, right=0.99, top=0.43, bottom=0.13)
    # the genealogy, family and move panels now form Extended Data Fig. (ed_search)
    figE = plt.figure(figsize=(W2, 72 * MM))
    gsb = figE.add_gridspec(1, 1, left=0.10, right=0.34, top=0.86, bottom=0.20)
    gsc = figE.add_gridspec(1, 1, left=0.42, right=0.72, top=0.86, bottom=0.20)
    gsd = figE.add_gridspec(1, 1, left=0.80, right=0.99, top=0.86, bottom=0.20)
    best_bl = lb.loc[BASELINE_OBJS].score.max()
    AGC = "#7A7A7A"  # agent objectives

    # ---- a: every proposal in the order written
    ax = fig.add_subplot(gsa[0, 0]); panel(ax, "a", x=-0.09, y=1.10)
    d = screen[screen.seed == 0].sort_values("run_id")
    ag = d[d.objective.str.startswith("discovered.")].drop_duplicates("objective").copy()
    ag["k"] = ag.name.map(lambda n: int(label(n).split()[1]))
    ag = ag.sort_values("k"); x = ag.k.values
    ax.scatter(x, ag.score_mean_auroc.values, s=10, color=AGC, alpha=0.95, lw=0, zorder=3, label="agent objective")
    ax.step(x, ag.score_mean_auroc.cummax(), where="post", color="#111111", lw=1.1, label="agent, best so far", zorder=4)
    rs = d[d.objective.str.startswith("random:")].drop_duplicates("objective").copy()
    rs["k"] = rs.objective.str.extract(r"random:(\d+)")[0].astype(int)
    rs = rs.sort_values("k")
    xr = rs.k.values % 50 + 1  # three independent searches of 50 trials (0-49, 50-99, 100-149)
    ax.scatter(xr, rs.score_mean_auroc, s=6, marker="x", color="#B0B0B0", lw=0.5, label="random trial (3 × 50)", zorder=2)
    for j in range(3):
        g_ = rs[rs.k // 50 == j]
        ax.step(g_.k.values % 50 + 1, g_.score_mean_auroc.cummax(), where="post", color="#8A8A8A", lw=0.9,
                label="random, best so far" if j == 0 else None, zorder=2)
    ax.axhline(best_bl, ls="--", color=C["clmbr"], lw=0.8, label="best baseline (CLMBR)")
    for n, txt, off in (("o036_reweighted_ntp", str(NN.num("o036")), (-2, 2)), (SEL, str(NN.num(SEL)), (-2, 2))):
        r_ = ag[ag.name == n]
        if len(r_):
            ax.annotate(txt, (r_.k.iloc[0], r_.score_mean_auroc.iloc[0]), xytext=off, textcoords="offset points", fontsize=6,
                        fontweight="bold", ha="right", va="bottom")
    ax.set_ylim(0.53, 0.70); ax.set_xlim(0, len(ag) + 1)
    ax.set_xlabel("agent objective (order written)"); ax.set_ylabel("FoMoH AUROC, MIMIC-IV")
    ax.legend(loc="lower right", fontsize=5.2, handlelength=1.4, frameon=True, framealpha=0.9, edgecolor="none", borderpad=0.3)
    NUM["randbest"] = f"{rs.score_mean_auroc.max():.3f}"; NUM["nrandom"] = str(len(rs))
    _v = rs.score_mean_auroc.values; _runs = [_v[rs.k.values // 50 == j].max() for j in range(3)]
    _rng = np.random.default_rng(0); _b = np.array([_rng.choice(_v, 50, replace=False).max() for _ in range(1000)])
    NUM["rand_med"] = f"{np.median(_runs):.3f}"; NUM["rand_runs"] = ", ".join(f"{x:.3f}" for x in sorted(_runs))
    NUM["rand_lo"], NUM["rand_hi"] = (f"{x:.3f}" for x in np.percentile(_b, [2.5, 97.5]))
    NUM["rand_pct"] = f"{100 * (ag.score_mean_auroc.max() > _b).mean():.0f}"
    NUM["rand_b"] = _b; NUM["rand_v"] = _v; NUM["rand_k"] = rs.k.values; NUM["ag_v"] = ag.score_mean_auroc.values
    NUM["firstcross"] = str(int(x[np.argmax(ag.score_mean_auroc.cummax().values > best_bl)]))

    # ---- b: the hill climb as a genealogy: score by generation (baselines = 0), every parent -> child link
    ax = figE.add_subplot(gsb[0, 0]); panel(ax, "a", x=-0.30, y=1.10)
    nm = {n[:4]: n for n in lb.index if n.startswith("o")}
    def key(p):
        return p[:4] if p.startswith("o") else p
    depth = {m_: 0 for m_ in BASELINE_OBJS}
    def dep(o):
        if o not in depth:
            ps = [key(p) for p in LIN.get(o, {}).get("parents", [])]
            depth[o] = 1 + max([dep(p) for p in ps if p in LIN or p in BASELINE_OBJS] or [0])
        return depth[o]
    for o in LIN:
        dep(o)
    rng = np.random.default_rng(3)
    P = {}
    for o, dd in depth.items():
        n = o if o in BASELINE_OBJS else nm.get(o)
        if n is None or n not in lb.index:
            continue
        P[o] = (dd + (0 if o in BASELINE_OBJS else rng.uniform(-0.22, 0.22)), lb.loc[n].score)
    anc = set(); stack = [SEL[:4]]
    while stack:
        o = stack.pop()
        for p in LIN.get(o, {}).get("parents", []):
            anc.add((key(p), o)); stack.append(key(p))
    for o, v in LIN.items():
        for p in v.get("parents", []):
            pk = key(p)
            if o in P and pk in P:
                on = (pk, o) in anc
                ax.plot([P[pk][0], P[o][0]], [P[pk][1], P[o][1]], color=C[SEL] if on else "#BDBDBD", lw=1.1 if on else 0.35,
                        zorder=3 if on else 1, alpha=1 if on else 0.7)
    for o, (xx, yy) in P.items():
        if o in BASELINE_OBJS:
            ax.plot(xx, yy, "D", ms=4, color=C[o], mec="white", mew=0.3, zorder=5)
            ax.annotate(label(o), (xx, yy), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=5.2)
        else:
            on = any(o == e[0] or o == e[1] for e in anc)
            ax.scatter(xx, yy, s=14 if on else 8, color=C[SEL] if on else AGC, lw=0, zorder=4)
            if on:
                ax.annotate(label(nm[o]).split()[1], (xx, yy), xytext=(0, 4 if o in ("o050", "o036", "o027") else -9),
                            textcoords="offset points", ha="center", fontsize=5.4, fontweight="bold", color=C[SEL] if o == SEL[:4] else "#111111")
    ax.axhline(best_bl, ls="--", color=C["clmbr"], lw=0.7, zorder=0)
    mx = max(depth.values())
    ax.set_xticks(range(mx + 1)); ax.set_xticklabels(["baseline"] + [str(i) for i in range(1, mx + 1)], fontsize=6)
    ax.set_xlim(-1.1, mx + 0.4); ax.set_ylim(0.53, 0.70)
    ax.set_xlabel("generation (steps from a baseline objective)"); ax.set_ylabel("FoMoH AUROC, MIMIC-IV")
    ax.set_title(f"Lineage of agent objective {NN.num(SEL)}", loc="left", fontweight="bold")
    NUM["ngen"] = str(mx)

    # ---- d: what each kind of move bought (child minus its best parent, search scale)
    ax = figE.add_subplot(gsd[0, 0]); panel(ax, "c", x=-0.38, y=1.10)
    OPS = {"tune": ["hyperparameter", "weighting form", "loss re-weighting", "curriculum", "input corruption", "masking shape"],
           "new target": ["new target", "auxiliary", "multi-scale", "readout alignment"],
           "combine": ["combination", "transfer"], "new family": ["new family"]}
    op_of = {o: k for k, v in OPS.items() for o in v}
    def pscore(p):
        if p in lb.index:
            return lb.loc[p].score
        m = [n for n in lb.index if n.startswith(p + "_")]
        return lb.loc[m[0]].score if m else np.nan
    rows = []
    for n in lb.index:
        L_ = LIN.get(n[:4])
        if not L_ or not n.startswith("o"):
            continue
        ps = [pscore(p) for p in L_.get("parents", [])]
        ps = [v for v in ps if np.isfinite(v)]
        if ps:
            rows.append(dict(n=n, op=op_of.get(L_["operator"], "tune"), d=lb.loc[n].score - max(ps)))
    M = pd.DataFrame(rows); ops = list(OPS)
    rng = np.random.default_rng(2)
    for i, o in enumerate(ops):
        v = M[M.op == o]
        ax.scatter(rng.uniform(-0.18, 0.18, len(v)) + i, v.d, s=10, color=AGC, lw=0, alpha=0.8, zorder=3)
        bm = np.array([rng.choice(v.d.values, len(v)).mean() for _ in range(1000)])
        lo, hi = np.percentile(bm, [2.5, 97.5])
        ax.errorbar(i + 0.32, v.d.mean(), yerr=[[v.d.mean() - lo], [hi - v.d.mean()]], fmt="o", ms=3.2, color="#111111",
                    elinewidth=0.8, capsize=1.6, zorder=4)
        ax.text(i, 1.0, f"{int((v.d > 0).sum())}/{len(v)}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.6)
    ax.axhline(0, color="#111111", lw=0.6)
    ax.set_xticks(range(len(ops))); ax.set_xticklabels(ops, fontsize=5.8, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.5, len(ops) - 0.4)
    ax.set_ylabel("Δ AUROC vs best parent")
    ax.set_title("Gain over parent", loc="left", fontweight="bold", pad=10)
    NUM["opn"] = str(len(M))
    for o in ops:
        v = M[M.op == o]; NUM["op" + o.replace(" ", "")] = f"{(v.d > 0).sum()} of {len(v)}"

    # ---- c: technique families at both data scales (search 8M -> Tier 1 32M)
    ax = figE.add_subplot(gsc[0, 0]); panel(ax, "b", x=-0.16, y=1.10)
    fams = ["autoregressive", "temporal", "hierarchical", "masking", "denoising", "contrastive", "jepa", "baseline"]
    g = lb.reset_index(); g = g[g.family != "random"]
    t1f = ladder32[ladder32["size"] == "xs"].groupby(["name", "family"]).fomoh.mean().reset_index()
    rng = np.random.default_rng(1)
    for i, f in enumerate(fams):
        for j, (vals, alpha, mk) in enumerate(((g[g.family == f].score.values, 0.45, "o"), (t1f[t1f.family == f].fomoh.values, 1.0, "o"))):
            xpos = i + (-0.19 if j == 0 else 0.19)
            if len(vals) > 1:
                bp = ax.boxplot([vals], positions=[xpos], widths=0.3, patch_artist=True, showfliers=False,
                                medianprops=dict(color="#111111", lw=0.7), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5),
                                boxprops=dict(lw=0.5))
                bp["boxes"][0].set_facecolor(FAMC[f]); bp["boxes"][0].set_alpha(0.25 if j == 0 else 0.45)
            ax.scatter(xpos + rng.uniform(-0.07, 0.07, len(vals)), vals, s=5, color=FAMC[f], alpha=alpha, lw=0, zorder=3,
                       marker="D" if f == "baseline" else "o")
    ax.axhline(best_bl, ls="--", color=C["clmbr"], lw=0.6)
    ax.axhline(t1f[t1f.name == "clmbr"].fomoh.iloc[0], ls="-", color=C["clmbr"], lw=0.6)
    ax.set_xticks(range(len(fams))); ax.set_xticklabels([FAM_LBL[f] for f in fams], fontsize=5.6, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(fams) - 0.4); ax.set_ylabel("FoMoH AUROC, MIMIC-IV")
    ax.set_title("Technique families at 8M and 32M tokens", loc="left", fontweight="bold")
    ax.legend(handles=[Patch(fc="#BBBBBB", alpha=0.45, label="search (8M)"), Patch(fc="#666666", alpha=0.8, label="Tier 1 (32M)"),
                       Line2D([], [], color=C["clmbr"], ls="--", lw=0.8, label="CLMBR, 8M"), Line2D([], [], color=C["clmbr"], lw=0.8, label="CLMBR, 32M")],
              loc="lower left", fontsize=5.0, ncol=2, frameon=False, handlelength=1.4, columnspacing=0.8)
    NUM["nwithin"] = str(int(((g.family != "baseline") & ((g.score - best_bl).abs() <= 0.01)).sum()))
    NUM["nabove"] = str(int(((g.family != "baseline") & (g.score > best_bl)).sum()))

    # ---- d: search score vs Tier-1 score
    ax = fig.add_subplot(gse[0, 0]); panel(ax, "e", x=-0.38, y=1.06)
    t1 = ladder32[ladder32["size"] == "xs"].groupby("name").fomoh.mean()
    common = [n for n in t1.index if n in lb.index]
    xs_, ys_ = lb.loc[common].score.values, t1.loc[common].values
    fam = [lb.loc[n].family for n in common]
    ax.scatter(xs_, ys_, s=11, c=[FAMC[f] for f in fam], lw=0, alpha=0.9)
    for n in common:
        if n in (SEL, "o040_bidir_end_bags", "clmbr"):
            off = {SEL: (-30, 8), "o040_bidir_end_bags": (-40, -10), "clmbr": (6, -10), "o036_reweighted_ntp": (-14, -18)}[n]
            ax.annotate(label(n), (lb.loc[n].score, t1[n]), xytext=off, textcoords="offset points", fontsize=5.2,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#888888"))
    rho = spearmanr(xs_, ys_)
    ax.text(0.97, 0.04, f"Spearman ρ = {rho.correlation:.2f} ({fmtp(rho.pvalue)})\n{len(common)} objectives", transform=ax.transAxes,
            va="bottom", ha="right", fontsize=5.8)
    ax.set_xlim(0.535, 0.69); ax.set_ylim(0.53, 0.735)
    ax.set_xlabel("search score (8M tokens)"); ax.set_ylabel("Tier 1 score (32M tokens)")
    ax.set_title("Search vs Tier 1 score", loc="left", fontweight="bold")
    NUM["rhotier"] = f"{rho.correlation:.2f}"; NUM["rhotierp"] = fmtp(rho.pvalue)
    gain = (t1.loc[common] - lb.loc[common].score)
    NUM["tiergainmed"] = f"{gain.median():.3f}"
    lat = [n for n in common if lb.loc[n].family == "jepa" or n.startswith("o017")]
    NUM["latmean"] = f"{t1.loc[lat].mean():.3f}"; NUM["othmean"] = f"{t1.loc[[n for n in common if n not in lat]].mean():.3f}"

    save(figE, "ed_search.pdf")
    _fig2_vs_random(fig, gsB, gsC, gsD, ag, rs, best_bl)
    save(fig, "fig2_search.pdf")


def fmtp(p):
    if not np.isfinite(p):
        return "P n/a"
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}" if p < 0.01 else f"P = {p:.2f}"



# ================================================================ test-set bootstrap (100 resamples): CIs and paired P values
import boot as BT  # noqa: E402

FAM = TOP3  # the agent family carried through every experiment (Agents 46, 50, 45), shown with equal weight
FAMLBL = "Agent family (" + ", ".join(sorted((str(NN.num(o)) for o in TOP3), key=int)) + ")"
_RID = {}
for _, _x in sc.iterrows():  # same "last row wins" rule as LAD / preds_eval
    _RID[(_x["name"], _x["size"], int(_x.budget_tokens), _x.ps)] = _x.run_id
_BS = {}
STATS = []  # rows for the Extended Data statistics table


def bs(n, z, site, budget=32_000_000, ps="mimic"):
    """(point, draws[100]) of the FoMoH mean AUROC for one checkpoint at one site, or None."""
    k = (n, z, site, budget, ps)
    if k not in _BS:
        rid = _RID.get((n, z, budget, ps)); out = None
        if rid is not None:
            out = BT.score(rid, site, PAPER_TASKS if site == "mimic" else TS[site])
        _BS[k] = out
    return _BS[k]


def eb(ax, x, y, n, z, site, color, budget=32_000_000, ps="mimic", lw=0.7, cap=1.4, horizontal=False, alpha=1.0):
    b = bs(n, z, site, budget, ps)
    if b is None or not np.isfinite(y):
        return None
    lo, hi = BT.ci(b[1])
    if horizontal:
        ax.errorbar(y, x, xerr=[[y - lo], [hi - y]], fmt="none", ecolor=color, elinewidth=lw, capsize=cap, zorder=6, alpha=alpha)
    else:
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=color, elinewidth=lw, capsize=cap, zorder=6, alpha=alpha)
    return lo, hi


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def fam_lead(dct, z, site, budget=32_000_000, ps="mimic", setting=""):
    """Family mean minus the best baseline objective (chosen on the point estimate): (d, lo, hi, P, best baseline)."""
    m = [n for n in BASELINE_OBJS if n in dct and np.isfinite(dct[n].get(site, np.nan))]
    f = [n for n in FAM if n in dct and np.isfinite(dct[n].get(site, np.nan))]
    if not m or not f:
        return None
    bm = max(m, key=lambda n: dct[n][site])
    d = np.mean([dct[n][site] for n in f]) - dct[bm][site]
    bf = [bs(n, z, site, budget, ps) for n in f]; bb = bs(bm, z, site, budget, ps)
    if any(b is None for b in bf) or bb is None or len(f) < len(FAM):
        return d, np.nan, np.nan, np.nan, bm
    dr = np.mean([b[1] for b in bf], 0) - bb[1]
    lo, hi = BT.ci(dr); p = BT.pval(d, dr)
    if setting:
        STATS.append(dict(setting=setting, site=site, a=FAMLBL, b=label(bm), d=d, lo=lo, hi=hi, p=p))
        for n in f:  # every member against every baseline objective
            for b_ in m:
                x1, x2 = bs(n, z, site, budget, ps), bs(b_, z, site, budget, ps)
                if x1 is None or x2 is None:
                    continue
                dd = dct[n][site] - dct[b_][site]; dr2 = x1[1] - x2[1]
                l2, h2 = BT.ci(dr2)
                STATS.append(dict(setting=setting, site=site, a=label(n), b=label(b_), d=dd, lo=l2, hi=h2, p=BT.pval(dd, dr2)))
    return d, lo, hi, p, bm


SITE_NAME = {"mimic": "MIMIC-IV", "eicu": "eICU-CRD", "nwicu": "NWICU"}
DODGE = {FAM[0]: -0.10, FAM[1]: -0.06, FAM[2]: -0.02, "clmbr": 0.02, "mem": 0.06, "motor": 0.10}


# ================================================================ Figure 3: scaling ladder and selection
def size_lines(ax, site, names, ylab=True, title="", sizes=SIZES, table=None):
    table = table or LAD
    xs = np.arange(len(sizes))
    for n in names:
        y = [table[z].get(n, {}).get(site, np.nan) for z in sizes]
        key = n in FAM or n in BASELINE_OBJS
        c = col(n) if key else GREY; o = DODGE.get(n, 0.0)
        ax.plot(xs + o, y, color=c, lw=1.2 if key else 0.6, ls="--" if n in BASELINE_OBJS else "-", marker="o" if key else None, ms=2.6,
                zorder=4 if n in FAM else 3, alpha=1 if key else 0.7)
        for i, z in enumerate(sizes):
            eb(ax, xs[i] + o, y[i], n, z, site, c, lw=0.6 if key else 0.35, cap=1.2 if key else 0)
    ax.set_xticks(xs); ax.set_xticklabels([SIZE_LBL[z] for z in sizes], fontsize=6)
    if ylab:
        ax.set_ylabel("FoMoH AUROC (95% CI)")
    if title:
        ax.set_title(title, loc="left", fontweight="bold")


def lead_stars(ax, site, sizes=SIZES, table=None, setting="ladder"):
    """Significance of the family's lead over the best baseline objective, written above each size."""
    table = table or LAD
    out = {}
    for i, z in enumerate(sizes):
        r_ = fam_lead(table[z], z, site, setting=f"{setting}, {SIZE_NAME_SHORT.get(z, z)}")
        if r_ is None:
            continue
        out[z] = r_
        ax.text(i, 1.0, stars(r_[3]), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color=C[SEL])
    return out


def legend_handles(include_other=True):
    h = [Line2D([], [], color=col(n), lw=1.2, marker="o", ms=3, label=label(n)) for n in FAM]
    if include_other:
        h.append(Line2D([], [], color=GREY, lw=0.6, label="other promoted (5)"))
    h += [Line2D([], [], color=col(n), lw=1.1, ls="--", marker="o", ms=3, label=label(n)) for n in BASELINE_OBJS]
    return h


FINAL6 = TOP3 + BASELINE_OBJS


def _fig2_vs_random(fig, gsB, gsC, gsD, ag, rs, best_bl):
    """Fig. 2b-d: the agent against random search over the same components (XS, 8M tokens, one seed)."""
    import json as _json
    from scipy.stats import mannwhitneyu
    a = ag.score_mean_auroc.values; v = rs.score_mean_auroc.values
    AGK, RDK = "#111111", "#9A9A9A"
    worst_bl = lb.loc[BASELINE_OBJS].score.min()
    rng = np.random.default_rng(11)

    # ---- b: every trial, agent vs random
    ax = fig.add_subplot(gsB[0, 0]); panel(ax, "b", x=-0.30, y=1.10)
    for i, (y, c_) in enumerate(((v, RDK), (a, AGK))):
        parts = ax.violinplot([y], positions=[i], widths=0.75, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(c_); pc.set_alpha(0.13); pc.set_edgecolor("none")
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(y)), y, s=5 if i == 0 else 7, color=c_, lw=0,
                   alpha=0.75 if i == 0 else 0.95, marker="o", zorder=3)
        ax.plot([i - 0.3, i + 0.3], [np.median(y)] * 2, color=c_, lw=1.6, zorder=4, solid_capstyle="butt")
        hi = (y > best_bl).mean(); lo = (y < worst_bl).mean()
        ax.text(i + 0.12, 0.722, f"{100 * hi:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color=c_)
        ax.text(i + 0.12, 0.709, f"{100 * lo:.0f}%", ha="center", va="center", fontsize=6.2, color=c_)
    ax.axhline(best_bl, ls="--", color=C["clmbr"], lw=0.8)
    ax.axhline(worst_bl, ls=":", color="#777777", lw=0.7)
    ax.text(0.56, 0.722, "> CLMBR", fontsize=5.0, va="center", ha="center", color=C["clmbr"])
    ax.text(0.56, 0.709, "< weakest baseline", fontsize=5.0, va="center", ha="center", color="#666666")
    bd = np.array([np.median(rng.choice(a, len(a))) - np.median(rng.choice(v, len(v))) for _ in range(1000)])
    mw = mannwhitneyu(a, v)
    ax.text(0.5, 0.527, f"Δ median +{np.median(a) - np.median(v):.3f}\n(95% CI {np.percentile(bd, 2.5):.3f}–{np.percentile(bd, 97.5):.3f})\n{fmtp(mw.pvalue)}",
            ha="center", va="center", fontsize=5.4, color="#333333")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"random\n{len(v)} trials", f"agent\n{len(a)} objectives"])
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(0.505, 0.73)
    ax.set_ylabel("FoMoH AUROC, MIMIC-IV")
    ax.set_title("Score distribution by search strategy", loc="left", fontweight="bold")
    NUM["vs_dmed"] = f"{np.median(a) - np.median(v):.3f}"; NUM["vs_dlo"] = f"{np.percentile(bd, 2.5):.3f}"
    NUM["vs_dhi"] = f"{np.percentile(bd, 97.5):.3f}"; NUM["vs_p"] = fmtp(mw.pvalue)
    NUM["vs_hi"] = (f"{100 * (a > best_bl).mean():.0f}", f"{100 * (v > best_bl).mean():.0f}")
    NUM["vs_lo"] = (f"{100 * (a < worst_bl).mean():.0f}", f"{100 * (v < worst_bl).mean():.0f}")

    # ---- c: how many random trials match the agent
    ax = fig.add_subplot(gsC[0, 0]); panel(ax, "c", x=-0.17, y=1.10)
    ns = np.unique(np.round(np.logspace(0, np.log10(len(v)), 40)).astype(int))
    B = np.array([[rng.choice(v, n, replace=False).max() for _ in range(1000)] for n in ns])
    med, lo_, hi_ = np.median(B, 1), np.percentile(B, 2.5, 1), np.percentile(B, 97.5, 1)
    ax.fill_between(ns, lo_, hi_, color=RDK, alpha=0.22, lw=0, step="post")
    ax.step(ns, med, where="post", color="#7A7A7A", lw=1.1, label="random search, best of n\n(median, 95% interval)")
    ab = np.maximum.accumulate(a); xa = np.arange(1, len(a) + 1)
    ax.step(xa, ab, where="post", color=AGK, lw=1.4, label="agent, best so far")
    ax.axhline(best_bl, ls="--", color=C["clmbr"], lw=0.8)
    # agent's first proposal ~ random best of n
    n1 = int(ns[np.argmax(med >= ab[0])]) if (med >= ab[0]).any() else None
    if n1:
        ax.plot([n1, n1], [0.6, ab[0]], color="#444444", lw=0.6, ls=":")
        ax.scatter([1], [ab[0]], s=14, color=AGK, zorder=5)
        ax.text(n1 * 0.92, 0.641, f"agent's 1st proposal\n≈ random's best of {n1}", fontsize=5.4, ha="right", va="center", color="#333333")
    ax.scatter([len(a)], [ab[-1]], s=14, color=AGK, zorder=5)
    ax.annotate(f"> all {len(v)}\nrandom trials", (len(a), ab[-1]), xytext=(len(a) * 1.25, ab[-1] + 0.0035), fontsize=5.4,
                ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color="#888888"))
    ax.set_xscale("log"); ax.set_xlim(0.9, len(v) * 1.08); ax.set_ylim(0.6, 0.692)
    ax.set_xticks([1, 3, 10, 30, 50, 150]); ax.set_xticklabels(["1", "3", "10", "30", "50", "150"])
    ax.set_xlabel("trials (n)"); ax.set_ylabel("best FoMoH AUROC so far")
    ax.legend(loc="lower right", fontsize=5.0, frameon=False, handlelength=1.4)
    ax.set_title("Best score as a function of trials", loc="left", fontweight="bold")
    NUM["vs_n1"] = str(n1)
    NUM["vsdmed"] = "+" + NUM["vs_dmed"]; NUM["vsdlo"] = "+" + NUM["vs_dlo"]; NUM["vsdhi"] = "+" + NUM["vs_dhi"]
    NUM["vsp"] = NUM["vs_p"].replace("<", "$<$").replace("=", "$=$")
    NUM["vshiag"], NUM["vshirand"] = NUM["vs_hi"]; NUM["vsloag"], NUM["vslorand"] = NUM["vs_lo"]; NUM["vsnone"] = str(n1)

    # ---- d: which components random search shows matter
    ax = fig.add_subplot(gsD[0, 0]); panel(ax, "d", x=-0.42, y=1.10)
    comps = rs.spec.map(lambda x: {c["name"] for c in _json.loads(x).get("components", [])} if isinstance(x, str) else set())
    feats = [("next-event (NTP)", comps.map(lambda z: "ntp" in z)), ("causal attention", rs.attn == "causal"),
             ("time gap", comps.map(lambda z: "gap" in z)), ("time to event", comps.map(lambda z: "tte" in z)),
             ("next-day code set", comps.map(lambda z: "bag" in z)), ("masked events", comps.map(lambda z: "mem" in z)),
             ("contrastive (NCE)", comps.map(lambda z: "nce" in z))]
    rows = []
    for nm, m in feats:
        m = m.values.astype(bool); w, wo = v[m], v[~m]
        bs = [rng.choice(w, len(w)).mean() - rng.choice(wo, len(wo)).mean() for _ in range(1000)]
        rows.append((nm, w.mean() - wo.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), mannwhitneyu(w, wo).pvalue, m.sum()))
    rows.sort(key=lambda t: t[1])
    for i, (nm, dlt, l_, h_, p_, nn) in enumerate(rows):
        c_ = "#0072B2" if dlt > 0 else "#B33A3A"
        ax.plot([l_, h_], [i, i], color=c_, lw=1.0); ax.scatter([dlt], [i], s=14, color=c_, zorder=3)
        ax.text(0.074, i, fmtp(p_)[2:].replace("= ", ""), fontsize=5.0, va="center", ha="right", color="#555555")
    ax.axvline(0, color="#333333", lw=0.6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([t[0] for t in rows], fontsize=5.6)
    ax.set_xlim(-0.075, 0.078); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Δ AUROC, random trials\nwith vs without")
    ax.set_title("Effect of each component", loc="left", fontweight="bold")
    ax.text(0.074, len(rows) - 0.3, "P", fontsize=5.0, ha="right", va="bottom", color="#555555")

def fig3():
    fig = plt.figure(figsize=(W2, 118 * MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1], wspace=0.45, hspace=0.62, left=0.065, right=0.985, top=0.93, bottom=0.13)
    ax = fig.add_subplot(gs[:, 0]); panel(ax, "a", x=-0.15, y=1.04)
    size_lines(ax, "mimic", promoted)
    ax.set_title("MIMIC-IV, 32M tokens", loc="left", fontweight="bold", pad=12)
    ax.set_xlabel("backbone size (parameters)")
    ax.legend(handles=legend_handles(), loc="lower right", fontsize=5.6, ncol=2, columnspacing=0.8, handlelength=2.0)
    ax.set_ylim(0.65, 0.765)
    L = lead_stars(ax, "mimic")
    NUM["ladlead"] = L
    dl = [LAD[z][SEL]["mimic"] - best_baseline(LAD[z], "mimic") for z in SIZES]
    # b: rank agreement between every pair of rungs (bootstrap CI over test patients)
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", x=-0.3)
    R = np.full((5, 5), np.nan); Nn = np.zeros((5, 5), int); RC = {}
    for i, z1 in enumerate(SIZES):
        for j, z2 in enumerate(SIZES):
            com = [n for n in promoted if n in LAD[z1] and n in LAD[z2]]
            if i != j and len(com) >= 5:
                R[i, j] = spearmanr([LAD[z1][n]["mimic"] for n in com], [LAD[z2][n]["mimic"] for n in com]).correlation
                Nn[i, j] = len(com)
                b1 = [bs(n, z1, "mimic") for n in com]; b2 = [bs(n, z2, "mimic") for n in com]
                if all(b is not None for b in b1 + b2):
                    A_ = np.array([b[1] for b in b1]); B_ = np.array([b[1] for b in b2])
                    rr = [spearmanr(A_[:, k], B_[:, k]).correlation for k in range(A_.shape[1])]
                    RC[(i, j)] = BT.ci(np.array(rr))
    ax.imshow(np.tril(R, -1) + np.where(np.triu(np.ones((5, 5)), 0) > 0, np.nan, 0), cmap="Greys", vmin=0, vmax=1)
    for i in range(5):
        for j in range(i):
            ci_ = RC.get((i, j))
            t = f"{R[i, j]:.2f}" + (f"\n[{ci_[0]:.2f}, {ci_[1]:.2f}]" if ci_ else "") + f"\nn = {Nn[i, j]}"
            ax.text(j, i, t, ha="center", va="center", fontsize=4.6, color="white" if R[i, j] > 0.6 else "#111111", linespacing=1.1)
    ax.set_xticks(range(5)); ax.set_xticklabels([SIZE_NAME_SHORT[z] for z in SIZES], fontsize=6)
    ax.set_yticks(range(5)); ax.set_yticklabels([SIZE_NAME_SHORT[z] for z in SIZES], fontsize=6)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(4.5, 0.5); ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ax.set_title("Rank agreement between sizes (ρ)", loc="left", fontweight="bold")
    NUM["rhoxss"] = f"{R[1, 0]:.2f}"; NUM["rhosbase"] = f"{R[2, 1]:.2f}"; NUM["rhobasel"] = f"{R[3, 2]:.2f}"; NUM["rholxl"] = f"{R[4, 3]:.2f}"
    NUM["rhobasexl"] = f"{R[4, 2]:.2f}"; NUM["rhoci"] = RC
    rk11 = pd.DataFrame({z: {n: LAD[z][n]["mimic"] for n in promoted} for z in ("xs", "s", "m")}).rank(ascending=False)
    NUM["rk11"] = rk11
    # c: token scaling at Base, MIMIC-IV
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", x=-0.25)
    bud = [8_000_000, 32_000_000, 128_000_000]
    for n in FINAL6:
        y = [TOK[b].get(n, {}).get("mimic", np.nan) for b in bud]; o = DODGE[n]
        ax.plot(np.arange(3) + o, y, color=col(n), lw=1.1, ls="--" if n in BASELINE_OBJS else "-", marker="o", ms=2.6)
        for i, b in enumerate(bud):
            eb(ax, i + o, y[i], n, "m", "mimic", col(n), budget=b)
    for i, b in enumerate(bud):
        r_ = fam_lead(TOK[b], "m", "mimic", budget=b, setting=f"tokens, Base {b // 10**6}M")
        if r_:
            ax.text(i, 1.0, stars(r_[3]), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color=C[SEL])
    ax.set_xticks(range(3)); ax.set_xticklabels(["8M", "32M", "128M"]); ax.set_xlabel("pretraining tokens (Base)")
    ax.set_ylabel("FoMoH AUROC (95% CI)"); ax.set_title("Pretraining data", loc="left", fontweight="bold", pad=10)
    # d: selection score (mean over XS, S, Base), with bootstrap CI
    ax = fig.add_subplot(gs[1, 1:]); panel(ax, "d", x=-0.1)
    ss = pd.Series(selscore).sort_values(ascending=False)
    ax.bar(range(len(ss)), ss.values - 0.67, bottom=0.67, color=[col(n) if n in FINAL6 else GREY for n in ss.index], width=0.7)
    for i, n in enumerate(ss.index):
        b = [bs(n, z, "mimic") for z in ("xs", "s", "m")]
        if all(x is not None for x in b):
            lo, hi = BT.ci(np.mean([x[1] for x in b], 0))
            ax.errorbar(i, ss[n], yerr=[[ss[n] - lo], [hi - ss[n]]], fmt="none", ecolor="#222222", elinewidth=0.6, capsize=1.3)
    ax.set_xticks(range(len(ss))); ax.set_xticklabels([label(n).replace(" ", "\n").replace("CEHR-BERT", "CEHR-\nBERT") for n in ss.index], fontsize=5.5)
    ax.set_ylim(0.67, 0.745); ax.set_ylabel("selection score (95% CI)")
    ax.set_title("Selection rule: highest mean over the sizes every candidate reached", loc="left", fontweight="bold")
    save(fig, "fig3_scaling_selection.pdf")
    NUM.update({f"lead{z}": f"{d:+.3f}" for z, d in zip(SIZES, dl)})


# ================================================================ Figure 4: external datasets
def fig4():
    fig = plt.figure(figsize=(W2, 124 * MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.95], wspace=0.55, hspace=0.95, left=0.06, right=0.985, top=0.92, bottom=0.10)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", x=-0.24, y=1.1)
    size_lines(ax, "eicu", promoted); ax.set_ylim(0.65, 0.755)
    ax.set_title("eICU-CRD (208 hospitals)", loc="left", fontweight="bold", pad=10)
    lead_stars(ax, "eicu", setting="ladder")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", x=-0.24, y=1.1)
    size_lines(ax, "nwicu", promoted, ylab=False); ax.set_ylim(0.66, 0.775)
    ax.set_title("NWICU", loc="left", fontweight="bold", pad=10)
    lead_stars(ax, "nwicu", setting="ladder")
    fig.legend(handles=legend_handles(), loc="center", bbox_to_anchor=(0.33, 0.47), fontsize=5.6, ncol=7, columnspacing=1.0, handlelength=1.8)
    ax = fig.add_subplot(gs[:, 2])
    rows = [(z, LAD[z], 32_000_000) for z in SIZES] + [("m", TOK[8_000_000], 8_000_000), ("m", TOK[128_000_000], 128_000_000)]
    cols_ = ["mimic", "eicu", "nwicu"]
    M = np.full((len(rows), 3), np.nan); Pm = np.full_like(M, np.nan)
    for i, (z, dct, b) in enumerate(rows):
        for j, c_ in enumerate(cols_):
            r_ = fam_lead(dct, z, c_, budget=b)
            if r_ is not None:
                M[i, j], Pm[i, j] = r_[0], r_[3]
    rlabels = ["XS", "S", "Base", "Large", "XL", "Base, 8M tokens", "Base, 128M tokens"]
    from matplotlib.colors import TwoSlopeNorm
    im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(0, -0.04, 0.04), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(3):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.3f}\n{stars(Pm[i, j])}", ha="center", va="center", fontsize=5.6, linespacing=1.0,
                        color="white" if abs(M[i, j]) > 0.025 else "#111111")
    ax.set_xticks(range(3)); ax.set_xticklabels(["MIMIC-IV\n(selection)", "eICU-CRD", "NWICU"], fontsize=5.8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(rlabels, fontsize=6)
    ax.axhline(4.5, color="white", lw=2)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.03, aspect=25)
    cb.set_label("Δ AUROC, agent family − best baseline", fontsize=6); cb.ax.tick_params(labelsize=5.5)
    pos = ax.get_position(); ax.set_position([pos.x0, pos.y0, pos.width, pos.height - 0.07])
    fig.text(pos.x0 - 0.13, 0.975, "c", fontsize=9, fontweight="bold", ha="left", va="top")
    fig.text(pos.x0 - 0.10, 0.975, "Family lead over the best baseline objective", fontsize=7, fontweight="bold", ha="left", va="top")
    NUM["heat"] = M; NUM["heatp"] = Pm
    NUM["local"] = {}
    for k, s in enumerate(("eicu", "nwicu")):
        ax = fig.add_subplot(gs[1, k]); panel(ax, "d" if k == 0 else "e", x=-0.24)
        for n in FINAL6:
            a_ = LAD["m"][n][s]; b_ = LOC[s][n][s]; o = DODGE[n] * 0.6
            ax.plot([0 + o, 1 + o], [a_, b_], color=col(n), lw=1.1, ls="--" if n in BASELINE_OBJS else "-", marker="o", ms=3)
            eb(ax, 0 + o, a_, n, "m", s, col(n)); eb(ax, 1 + o, b_, n, "m", s, col(n), ps=s)
            ax.text(1.12, b_, label(n), fontsize=5.2, va="center", color=col(n))
        r0 = fam_lead(LAD["m"], "m", s, setting="Base, MIMIC-IV pretraining")
        r1 = fam_lead(LOC[s], "m", s, ps=s, setting=f"Base, pretrained at {SITE_NAME[s]}")
        NUM["local"][s] = r1
        for xx, r_ in ((0, r0), (1, r1)):
            if r_:
                ax.text(xx, 1.0, stars(r_[3]), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color=C[SEL])
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pretrained on\nMIMIC-IV", f"pretrained at\n{SITE_NAME[s]}"])
        ax.set_xlim(-0.25, 1.7)
        ax.set_ylabel("FoMoH AUROC (95% CI)" if k == 0 else "")
        ax.set_title(f"Local pretraining, {SITE_NAME[s]} (Base)", loc="left", fontweight="bold", pad=10)
    _spread_labels(fig)
    save(fig, "fig4_validation.pdf")


def _spread_labels(fig):
    for ax in fig.axes:
        ts = [t for t in ax.texts if 1.0 < t.get_position()[0] < 1.3 and t.get_transform() == ax.transData]
        if len(ts) < 2:
            continue
        ts.sort(key=lambda t: t.get_position()[1])
        lo, hi = ax.get_ylim(); step = (hi - lo) * 0.045
        ys = [t.get_position()[1] for t in ts]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + step)
        for t, y in zip(ts, ys):
            t.set_position((t.get_position()[0], y))


# ================================================================ Figure 5: architecture (Mamba-2)
MSIZES = ["xs_mamba", "s_mamba", "m_mamba", "l_mamba", "xl_mamba"]
TSIZE = {"xs_mamba": "xs", "s_mamba": "s", "m_mamba": "m", "l_mamba": "l", "xl_mamba": "xl"}


def mamba_scores():
    d = sc[(sc["size"].isin(MSIZES)) & (sc.budget_tokens == 32_000_000) & (sc.ps == "mimic")]
    out = {z: {} for z in MSIZES}
    for _, x in d.iterrows():
        out[x["size"]][x["name"]] = {"mimic": x.fomoh, "eicu": x.score_eicu, "nwicu": x.score_nwicu}
    return out


def fig5():
    """Architecture transfer: same objectives, Mamba-2 backbone (XS-XL, 32M tokens, MIMIC-IV pretraining).
    Panels fill in as runs finish."""
    MB = mamba_scores()
    fig = plt.figure(figsize=(W2, 66 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.72, 0.95, 1.5], wspace=0.38, left=0.01, right=0.985, top=0.84, bottom=0.2)
    # a: schematic in the Fig. 1 glyph style; solid = transformer, hatched = Mamba-2 (as in c)
    from matplotlib.patches import Circle, FancyBboxPatch
    ax = fig.add_subplot(gs[0, 0]); ax.axis("off"); panel(ax, "a", x=0.0, y=1.05)
    bb = ax.get_position(); w, h = bb.width * 183, bb.height * 66  # axis units = mm
    ax.set_xlim(0, w); ax.set_ylim(0, h)
    K, G = "#111111", "#6E6E6E"
    cx = w / 2
    ax.text(4.2, h + 1.6, "Same objective", ha="left", va="bottom", fontsize=7.0, fontweight="bold")
    yo = h - 6.0
    ax.add_patch(Circle((cx, yo), 3.6, fc="white", ec=K, lw=0.8, zorder=3))
    ax.text(cx, yo, r"$\phi$", ha="center", va="center", fontsize=8.5, zorder=4)
    xs_ = (w * 0.26, w * 0.74)
    bw, bh, gap = 8.6, 2.1, 0.75
    top = yo - 8.6
    for x_, hatch, name, sub in ((xs_[0], None, "Transformer", "attention"),
                                 (xs_[1], "//////", "Mamba-2", "state-space scan")):
        ax.annotate("", xy=(x_, top + 0.5), xytext=(cx + (x_ - cx) * 0.33, yo - 3.7),
                    arrowprops=dict(arrowstyle="-|>", color=K, lw=0.7, mutation_scale=6, shrinkA=0, shrinkB=0))
        for k in range(3):
            y_ = top - (k + 1) * bh - k * gap
            ax.add_patch(FancyBboxPatch((x_ - bw / 2, y_), bw, bh, boxstyle="round,pad=0,rounding_size=0.5",
                                        fc="white", ec=K, lw=0.7, hatch=hatch, zorder=3))
        yb = top - 3 * bh - 2 * gap
        ax.text(x_, yb - 1.6, name, ha="center", va="top", fontsize=5.8)
        ax.text(x_, yb - 4.2, sub, ha="center", va="top", fontsize=5.0, color=G)
    # parameter-matched sizes
    ys = 4.2
    labs = ["XS", "S", "Base", "Large", "XL"]; rad = [0.55, 0.8, 1.05, 1.3, 1.55]
    xs5 = np.linspace(4.0, w - 4.0, 5)
    ax.plot([xs5[0], xs5[-1]], [ys, ys], color="#BDBDBD", lw=0.6, zorder=1)
    for x_, r_, l_ in zip(xs5, rad, labs):
        ax.add_patch(Circle((x_, ys), r_, fc=K, ec="none", zorder=3))
        ax.text(x_, ys - 2.4, l_, ha="center", va="top", fontsize=4.8, color=G)
    ax.text(cx, ys + 2.6, "matched at 1M to 86M parameters", ha="center", va="bottom", fontsize=5.0, color=G)
    # b: Mamba vs transformer, every objective x size x site, CIs on both axes
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", x=-0.25, y=1.05)
    pts = 0
    for z in MSIZES:
        for n in FINAL6:
            for s, mk in (("mimic", "o"), ("eicu", "s"), ("nwicu", "^")):
                a_ = LAD[TSIZE[z]].get(n, {}).get(s, np.nan); b_ = MB[z].get(n, {}).get(s, np.nan)
                if np.isfinite(a_) and np.isfinite(b_):
                    ax.scatter(a_, b_, s=13, marker=mk, color=col(n), lw=0.3, edgecolor="white", alpha=1.0, zorder=7); pts += 1
                    eb(ax, a_, b_, n, z, s, col(n), lw=0.3, cap=0, alpha=0.3)  # Mamba CI (vertical)
                    eb(ax, b_, a_, n, TSIZE[z], s, col(n), lw=0.3, cap=0, horizontal=True, alpha=0.3)  # transformer CI
    ax.plot([0.64, 0.78], [0.64, 0.78], color="#BBBBBB", lw=0.6, ls=":")
    ax.set_xlim(0.64, 0.78); ax.set_ylim(0.64, 0.78)
    ax.set_xlabel("FoMoH AUROC, transformer"); ax.set_ylabel("FoMoH AUROC, Mamba-2")
    ax.set_title("Same ranking", loc="left", fontweight="bold")
    ax.legend(handles=[Line2D([], [], marker=m_, ls="", color="#555555", ms=3, label=SITE_NAME[s]) for s, m_ in
                       (("mimic", "o"), ("eicu", "s"), ("nwicu", "^"))], fontsize=5.0, loc="upper left", handletextpad=0.1)
    if pts == 0:
        ax.text(0.5, 0.5, "runs in progress", transform=ax.transAxes, ha="center", va="center", fontsize=6, color="#888888", style="italic")
    # c: family lead over the best baseline objective, per architecture x size x site (95% CI, paired P)
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", x=-0.12, y=1.05)
    xs_ = np.arange(len(MSIZES)); w = 0.13; k = 0
    SHADE = {"mimic": "#D55E00", "eicu": "#E69F00", "nwicu": "#F0C05A"}
    NUM["mamba_lead"] = {}
    for s in ("mimic", "eicu", "nwicu"):
        for arch, hatch in (("transformer", None), ("Mamba-2", "//////")):
            for i, z in enumerate(MSIZES):
                zt = TSIZE[z]
                dct = LAD[zt] if arch == "transformer" else MB[z]
                r_ = fam_lead(dct, zt if arch == "transformer" else z, s, setting=f"{arch}, {SIZE_NAME_SHORT[zt]}" if arch == "Mamba-2" else "")
                if r_ is None:
                    continue
                x_ = i + (k - 2.5) * w
                ax.bar(x_, r_[0], width=w, color=SHADE[s] if hatch is None else "white", edgecolor=SHADE[s], hatch=hatch, lw=0.6)
                if np.isfinite(r_[1]):
                    ax.errorbar(x_, r_[0], yerr=[[r_[0] - r_[1]], [r_[2] - r_[0]]], fmt="none", ecolor="#222222", elinewidth=0.5, capsize=1.0)
                    ax.text(x_, max(r_[2], r_[0]) + 0.002, stars(r_[3]).replace("n.s.", ""), ha="center", va="bottom", fontsize=4.6, rotation=90)
                if arch == "Mamba-2":
                    NUM["mamba_lead"][(z, s)] = r_
            k += 1
    ax.axhline(0, color="#333333", lw=0.6)
    ax.set_xticks(xs_); ax.set_xticklabels([SIZE_NAME_SHORT[TSIZE[z]] for z in MSIZES]); ax.set_xlim(-0.6, len(MSIZES) - 0.4)
    ax.set_ylabel("Δ AUROC, family − best baseline")
    ax.set_title("Lead on both architectures", loc="left", fontweight="bold")
    from matplotlib.patches import Patch as _P
    ax.legend(handles=[_P(fc=SHADE[s], label=SITE_NAME[s]) for s in SHADE] +
              [_P(fc="#999999", label="transformer"), _P(fc="white", ec="#555555", hatch="//////", label="Mamba-2")],
              fontsize=5.0, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), handlelength=1.2, columnspacing=0.8)
    save(fig, "fig5_architecture.pdf")
    NUM["mamba_points"] = str(pts)
    # rank agreement between architectures: Spearman over the six objectives within each size x site
    from scipy.stats import spearmanr
    rhos, top_fam = [], 0
    for z in MSIZES:
        for s in ("mimic", "eicu", "nwicu"):
            ns = [n for n in FINAL6 if np.isfinite(LAD[TSIZE[z]].get(n, {}).get(s, np.nan)) and np.isfinite(MB[z].get(n, {}).get(s, np.nan))]
            if len(ns) == len(FINAL6):
                ta = [LAD[TSIZE[z]][n][s] for n in ns]; mb = [MB[z][n][s] for n in ns]
                rhos.append(spearmanr(ta, mb).correlation); top_fam += ns[int(np.argmax(mb))] in TOP3
    if rhos:
        NUM["archrho"] = f"{np.median(rhos):.2f}"; NUM["archrholo"] = f"{np.min(rhos):.2f}"; NUM["archrhohi"] = f"{np.max(rhos):.2f}"
        NUM["archk"] = str(len(rhos)); NUM["archtopfam"] = str(top_fam)


# ================================================================ Figure 6: what the agent family improves
def full_protocol():
    import full_protocol as PF
    return PF, PF.per_task(PF.load())


UMAP = {"o050": SEL, "o054": "o054_wntp_tte", "o049": "o049_wntp_c2f", "clmbr": "clmbr", "mem": "mem", "motor": "motor"}
UFAM = ["o050", "o054", "o049"]


def util_family(site, nr="1000", labs=False):
    """Per-task family-mean minus each baseline objective: {b: DataFrame(task, d, lo, hi, p, q)} + per-task draws."""
    D = {m: BT.util_draws(m, site, nr) for m in UMAP}
    tasks = sorted(set.intersection(*[set(d.index) for d in D.values()]))
    tasks = [t for t in tasks if labs or not t.startswith(("lab_", "lb_"))]
    F = np.mean([D[m].loc[tasks].values for m in UFAM], 0)
    out = {}
    for b in BASELINE_OBJS:
        X = F - D[b].loc[tasks].values
        pts, dr = X[:, 0], X[:, 1:]
        lo, hi = np.nanpercentile(dr, 2.5, 1), np.nanpercentile(dr, 97.5, 1)
        p = np.array([BT.pval(pt, r) for pt, r in zip(pts, dr)])
        out[b] = (pd.DataFrame(dict(task=tasks, d=pts, lo=lo, hi=hi, p=p, q=BT.bh(p))), dr)
    return out


def fig6():
    PF, s = full_protocol()
    P = pd.read_csv(os.path.join(UT, "paired.tsv"), sep="\t", dtype={"n_req": str})
    O = pd.read_csv(os.path.join(UT, "bands.tsv"), sep="\t", dtype={"n_req": str})
    meta = P[(P["size"] == "xl")].drop_duplicates(["site", "task"]).set_index(["site", "task"])[["group", "prev", "band"]]
    O = O[(O["size"] == "xl")]
    fig = plt.figure(figsize=(W2, 130 * MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.15, 1], wspace=0.55, hspace=0.85, left=0.075, right=0.985, top=0.95, bottom=0.08)
    # a: label efficiency, XL MIMIC-IV, full protocol
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", x=-0.25)
    rows = PF.block(s, "mimic", "mimic", "xl")
    for o, r_ in rows.items():
        n = UMAP[o]; off = 1 + DODGE[n] * 0.4
        ax.errorbar(np.array(PF.NS) * off, [r_[k] for k in PF.NS], yerr=[1.96 * r_[f"se{k}"] for k in PF.NS], color=col(n),
                    lw=1.1, ls="--" if n in BASELINE_OBJS else "-", marker="o", ms=2.4, capsize=1.2, elinewidth=0.6, label=label(n))
    ax.set_xscale("log"); ax.set_xlabel("labelled patients for the probe (N)"); ax.set_ylabel("FoMoH AUROC, XL, MIMIC-IV (95% CI)")
    ax.set_title("Fewer labels needed", loc="left", fontweight="bold")
    ax.legend(fontsize=5.0, loc="lower right", ncol=2, columnspacing=0.6, handlelength=1.6)
    cl = [rows["clmbr"][k] for k in PF.NS]; fm = {k: np.mean([rows[o][k] for o in UFAM]) for k in PF.NS}
    NUM["fp_xl"] = {k: (rows["o050"][k], rows["clmbr"][k]) for k in PF.NS}
    NUM["fp_fam"] = fm
    from scipy.stats import norm as _norm
    NUM["fp_p"] = {k: 2 * _norm.sf(abs(fm[k] - rows["clmbr"][k]) /
                                    np.sqrt(np.mean([rows[o][f"se{k}"] for o in UFAM]) ** 2 + rows["clmbr"][f"se{k}"] ** 2)) for k in PF.NS}
    tgt = fm[1000]
    if cl[1] < tgt < cl[2]:
        f_ = (tgt - cl[1]) / (cl[2] - cl[1]); NUM["labelmult"] = f"{10 ** (3 + f_) / 1000:.1f}"
    # b: per-task gain of the family over CLMBR vs prevalence, MIMIC-IV, 1k labels
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", x=-0.2)
    UF = {site: util_family(site) for site in ("mimic", "eicu", "nwicu")}
    q, dr = UF["mimic"]["clmbr"]
    q = q.join(meta.loc["mimic"], on="task")
    GC = {"FoMoH prognosis": "#222222", "phenotype (index stay)": C[SEL], "new diagnosis (suppl.)": "#E69F00",
          "treatment start (suppl.)": "#7B61C9", "future phenotype (1y)": "#56B4E9", "future phenotype (3y)": "#0072B2"}
    GL = {"FoMoH prognosis": "prognosis", "phenotype (index stay)": "phenotypes", "new diagnosis (suppl.)": "new diagnoses",
          "treatment start (suppl.)": "treatment starts", "future phenotype (1y)": "future, 1 y", "future phenotype (3y)": "future, 3 y"}
    for g_, c_ in GC.items():
        h = q[q.group == g_]
        if h.empty:
            continue
        ax.errorbar(h.prev * 100, h.d, yerr=[h.d - h.lo, h.hi - h.d], fmt="none", ecolor=c_, elinewidth=0.35, alpha=0.5, zorder=2)
        sig = h.q < 0.05
        ax.scatter(h.prev[sig] * 100, h.d[sig], s=11, color=c_, lw=0, zorder=4, label=GL[g_])
        ax.scatter(h.prev[~sig] * 100, h.d[~sig], s=11, facecolor="white", edgecolor=c_, lw=0.6, zorder=4)
    edges = np.array([0.0002, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3, 1.0])
    mid, mv, ml, mh = [], [], [], []
    pv = q.prev.values
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        m = (pv >= lo_) & (pv < hi_)
        if m.sum() >= 3:
            mid.append(np.sqrt(lo_ * hi_) * 100); mv.append(q.d.values[m].mean())
            l_, h_ = BT.ci(np.nanmean(dr[m], 0)); ml.append(l_); mh.append(h_)
    ax.fill_between(mid, ml, mh, color="#111111", alpha=0.12, lw=0, zorder=1)
    ax.plot(mid, mv, color="#111111", lw=1.0, marker="s", ms=2.2, label="bin mean (95% CI)", zorder=5)
    ax.axhline(0, color="#777777", lw=0.6)
    ax.set_xscale("log"); ax.set_xlabel("outcome prevalence (%)"); ax.set_ylabel("Δ AUROC, family − CLMBR (95% CI)")
    ax.set_title("Gains concentrate in uncommon outcomes", loc="left", fontweight="bold")
    ax.legend(fontsize=4.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), handletextpad=0.2, ncol=4, columnspacing=0.6)
    ax.set_ylim(-0.15, 0.25)
    NUM["b_rho"] = spearmanr(np.log(q.prev), q.d); NUM["b_n"] = len(q)
    # c: mean delta by prevalence band, per site, vs each baseline objective (1k labels), 95% CI
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", x=-0.25)
    bands = ["<0.5%", "0.5-2%", "2-10%", ">=10%"]
    w = 0.8 / 9; k = 0; NUM["band"] = {}
    for si, site in enumerate(("mimic", "eicu", "nwicu")):
        for b in BASELINE_OBJS:
            t, drb = UF[site][b]; bd = meta.loc[site].reindex(t.task).band.values
            for i, band in enumerate(bands):
                m = bd == band
                if m.sum() == 0:
                    continue
                v = t.d.values[m].mean(); lo, hi = BT.ci(np.nanmean(drb[m], 0)); p = BT.pval(v, np.nanmean(drb[m], 0))
                x_ = i + (k - 4) * w
                ax.bar(x_, v, width=w, color=col(b), alpha=[1, 0.65, 0.35][si], lw=0)
                ax.errorbar(x_, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="#333333", elinewidth=0.4, capsize=0)
                NUM["band"][(site, b, band)] = (v, lo, hi, p, int(m.sum()))
                STATS.append(dict(setting=f"XL utility, 1k labels, prevalence {band}", site=site, a=FAMLBL, b=label(b), d=v, lo=lo, hi=hi, p=p))
            k += 1
    ax.axhline(0, color="#333333", lw=0.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(["<0.5%", "0.5–2%", "2–10%", "≥10%"]); ax.set_xlabel("outcome prevalence")
    ax.set_ylabel("mean Δ AUROC, family − baseline (95% CI)")
    from matplotlib.patches import Patch as _P
    hs = [_P(fc=col(b), label=label(b)) for b in BASELINE_OBJS] + [_P(fc="#777777", alpha=a_, label=s_) for a_, s_ in
                                                           ((1, "MIMIC-IV"), (0.65, "eICU-CRD"), (0.35, "NWICU"))]
    ax.legend(handles=hs, fontsize=4.8, loc="upper center", ncol=3, handlelength=1.0, columnspacing=0.6, bbox_to_anchor=(0.5, -0.2))
    ax.set_ylim(-0.05, 0.135)
    ax.set_title("At all three sites", loc="left", fontweight="bold")
    # d: alert budget: extra true cases in the top-10% alerts, rare outcomes, each family member vs each baseline (1k labels)
    ax = fig.add_subplot(gs[1, 0:2]); panel(ax, "d", x=-0.1)
    xt, xl_ = [], []; i = 0; w = 0.8 / 3
    MC = {"o050": C[SEL], "o054": C["o054_wntp_tte"], "o049": C["o049_wntp_c2f"]}
    NUM["rare"] = {}
    for site in ("mimic", "eicu", "nwicu"):
        for b in BASELINE_OBJS:
            sub = O[(O.site == site) & (O.n_req == "1000") & (O.band == "<0.5%") & (O.b == b)]
            for j, a in enumerate(UFAM):
                r_ = sub[sub.a == a]
                if r_.empty:
                    continue
                r_ = r_.iloc[0]; x_ = i + (j - 1) * w
                ax.bar(x_, r_.extra_alert, width=w * 0.92, color=MC[a])
                if "extra_alert_lo" in r_ and np.isfinite(r_.extra_alert_lo):
                    ax.errorbar(x_, r_.extra_alert, yerr=[[r_.extra_alert - r_.extra_alert_lo], [r_.extra_alert_hi - r_.extra_alert]],
                                fmt="none", ecolor="#222222", elinewidth=0.5, capsize=1.0)
                NUM["rare"][(site, b, a)] = (int(r_.alert_a), int(r_.alert_b), r_.get("extra_alert_lo", np.nan), r_.get("extra_alert_hi", np.nan))
            xt.append(i); xl_.append(label(b)); i += 1
        i += 0.5
    ax.axhline(0, color="#333333", lw=0.6)
    ax.set_xticks(xt); ax.set_xticklabels(xl_, fontsize=5.4)
    for k_, site in enumerate(("mimic", "eicu", "nwicu")):
        ax.text(1 + k_ * 3.5, 1.02, SITE_NAME[site], transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, fontweight="bold")
    ax.set_ylabel("extra cases among top-10% alerts\n(prevalence < 0.5%, 95% CI)")
    ax.legend(handles=[_P(fc=MC[a], label=label(UMAP[a])) for a in UFAM], fontsize=5.4, loc="upper right", ncol=3)
    ax.set_title("Rare cases caught at the same alert budget (1k labels)", loc="left", fontweight="bold", pad=12)
    # e: per-task wins / losses of the family mean (BH q < 0.05), per site and baseline objective (1k labels)
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "e", x=-0.25)
    yy = 0; yt, yl = [], []; NUM["winloss"] = {}
    for site in ("mimic", "eicu", "nwicu"):
        for b in BASELINE_OBJS:
            t = UF[site][b][0]
            wv, lv = int(((t.q < 0.05) & (t.d > 0)).sum()), int(((t.q < 0.05) & (t.d < 0)).sum())
            NUM["winloss"][(site, b)] = (wv, lv, len(t))
            ax.barh(yy, wv, color=C[SEL], height=0.7); ax.barh(yy, -lv, color=col(b), height=0.7)
            ax.text(wv + 0.8, yy, str(wv), va="center", fontsize=5.0); ax.text(-lv - 0.8, yy, str(lv), va="center", ha="right", fontsize=5.0)
            yt.append(yy); yl.append(f"{SITE_NAME[site]} vs {label(b)}"); yy += 1
        yy += 0.4
    ax.axvline(0, color="#333333", lw=0.6)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=5.0); ax.invert_yaxis()
    lim = ax.get_xlim(); m_ = max(abs(lim[0]), abs(lim[1])) * 1.15; ax.set_xlim(-m_, m_)
    ax.set_xlabel("tasks worse | better (BH q < 0.05)")
    ax.set_title("Per-task wins and losses", loc="left", fontweight="bold")
    save(fig, "fig6_utility.pdf")


def stats_table():
    """Extended Data table: every family / member vs baseline contrast in Figs 3-6 (Δ, 95% CI, P, BH q)."""
    d = pd.DataFrame(STATS).drop_duplicates(["setting", "site", "a", "b"])
    if d.empty:
        return
    d["q"] = BT.bh(d.p.values)
    d.to_csv(os.path.join(GEN, "stats_all.tsv"), sep="\t", index=False)
    fam = d[d.a == FAMLBL]
    L = [r"\begin{longtable}{llllrrr}", r"\caption{\textbf{Statistical tests for every comparison in Figs 3--6.} Agent family = mean of Agents " + ", ".join(sorted((str(NN.num(o)) for o in TOP3), key=int)[:-1]) + " and " + sorted((str(NN.num(o)) for o in TOP3), key=int)[-1] + "; "
         r"$\Delta$ = family minus the baseline objective (for the scaling rows, the best baseline objective at that setting). 95\% CI from 1,000 bootstrap "
         r"resamples of test patients, shared by all models at a site (paired); two-sided $P$ from the bootstrap $z$ statistic; $q$ = Benjamini--Hochberg "
         r"over all " + str(len(d)) + r" contrasts, including every single member against every baseline objective (Supplementary Data).}\label{tab:ed_stats}\\",
         r"\toprule setting & site & vs & $\Delta$ AUROC & 95\% CI & $P$ & $q$\\ \midrule\endfirsthead\toprule setting & site & vs & $\Delta$ & 95\% CI & $P$ & $q$\\ \midrule\endhead"]
    def fp(p):
        return "$<$0.001" if p < 0.001 else f"{p:.3f}"
    for _, r_ in fam.iterrows():
        if not np.isfinite(r_.p):
            continue
        L.append(f"{r_.setting.replace('%', chr(92) + '%')} & {SITE_NAME[r_.site]} & {r_.b} & {r_.d:+.3f} & [{r_.lo:+.3f}, {r_.hi:+.3f}] & {fp(r_.p)} & {fp(r_.q)}\\\\")
    L += [r"\bottomrule", r"\end{longtable}"]
    open(os.path.join(GEN, "ed_table_stats.tex"), "w").write("\n".join(L).replace("$+", "$+").replace("+-", "-"))



# ================================================================ Extended Data figures
def ed_alpha():
    """Produced by analysis_alpha.py (figures/fig_alpha_tradeoff.pdf)."""
    pass


def ed_pertask():
    """Per-task Δ (selected − CLMBR) for every size and site."""
    cols = [(z, s) for s in ("mimic", "eicu", "nwicu") for z in SIZES]
    tasks = PAPER_TASKS
    M = np.full((len(tasks), len(cols)), np.nan)
    for j, (z, s) in enumerate(cols):
        key = "pt" if s == "mimic" else None
        d = sc[(sc["size"] == z) & (sc.budget_tokens == 32_000_000) & (sc.ps == "mimic")].set_index("name")
        for i, t in enumerate(tasks):
            try:
                a_ = json.loads(d.loc[SEL, "per_task" if s == "mimic" else f"per_task_{s}"]).get(t, np.nan)
                b_ = json.loads(d.loc["clmbr", "per_task" if s == "mimic" else f"per_task_{s}"]).get(t, np.nan)
                M[i, j] = a_ - b_
            except (KeyError, TypeError):
                pass
    from matplotlib.colors import TwoSlopeNorm
    fig, ax = plt.subplots(figsize=(W2, 80 * MM), gridspec_kw=dict(left=0.13, right=0.97, top=0.86, bottom=0.08))
    im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(0, -0.12, 0.12), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "–" if not np.isfinite(M[i, j]) else f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=5.0,
                    color="white" if np.isfinite(M[i, j]) and abs(M[i, j]) > 0.08 else "#222222")
    ax.set_yticks(range(len(tasks))); ax.set_yticklabels([TASK_LBL[t] for t in tasks], fontsize=6)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([SIZE_NAME_SHORT[z] for z, _ in cols], fontsize=6); ax.xaxis.tick_top()
    for k, s in enumerate(("MIMIC-IV", "eICU-CRD", "NWICU")):
        ax.text(2 + 5 * k, -1.6, s, ha="center", fontsize=6.5, fontweight="bold")
    for xb in (4.5, 9.5):
        ax.axvline(xb, color="white", lw=2.5)
    ax.tick_params(length=0); ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label(f"Δ AUROC, {label(SEL)} − CLMBR", fontsize=6)
    save(fig, "ed_pertask.pdf")


def ed_full():
    """Full protocol at the locally pretrained Base models: label efficiency, calibration and fairness."""
    PF, s = full_protocol()
    SN = {"o050": SEL, "o049": "o049_wntp_c2f", "o054": "o054_wntp_tte", "clmbr": "clmbr", "mem": "mem", "motor": "motor"}
    fig, axs = plt.subplots(1, 4, figsize=(W2, 55 * MM), gridspec_kw=dict(wspace=0.5, left=0.06, right=0.99, top=0.85, bottom=0.22))
    for k, (pre, site, size, ttl) in enumerate((("eicu", "eicu", "m", "Pretrained at eICU-CRD (Base)"), ("nwicu", "nwicu", "m", "Pretrained at NWICU (Base)"))):
        ax = axs[k]; panel(ax, "ab"[k], x=-0.3)
        rows = PF.block(s, pre, site, size)
        for o, r_ in rows.items():
            n = SN[o]
            ax.errorbar(PF.NS, [r_[q] for q in PF.NS], yerr=[1.96 * r_[f"se{q}"] for q in PF.NS], color=col(n), lw=1.6 if n == SEL else 0.9,
                        ls="--" if n in BASELINE_OBJS else "-", marker="o", ms=2.2, capsize=1, elinewidth=0.5, label=label(n))
        ax.set_xscale("log"); ax.set_xlabel("N"); ax.set_ylabel("FoMoH AUROC"); ax.set_title(ttl, loc="left", fontweight="bold", fontsize=6.3)
    axs[0].legend(fontsize=4.8, loc="lower right")
    for k, (key, ttl) in enumerate((("ece", "Calibration (ECE, lower better)"), ("fair", "Fairness gap (lower better)"))):
        ax = axs[2 + k]; panel(ax, "cd"[k], x=-0.3)
        settings = (("mimic", "mimic", "xl", "XL\nMIMIC-IV"), ("eicu", "eicu", "m", "Base\neICU-CRD"), ("nwicu", "nwicu", "m", "Base\nNWICU"))
        for j, (pre, site, size, nm) in enumerate(settings):
            rows = PF.block(s, pre, site, size)
            for i, o in enumerate(["o050", "o049", "o054", "clmbr", "motor", "mem"]):
                if o in rows:
                    ax.bar(j + (i - 2.5) * 0.13, rows[o][key], width=0.13, color=col(SN[o]))
        ax.set_xticks(range(3)); ax.set_xticklabels([x_[3] for x_ in settings], fontsize=5.5)
        ax.set_title(ttl, loc="left", fontweight="bold", fontsize=6.3)
    save(fig, "ed_full.pdf")


def ed_future():
    P = pd.read_csv(os.path.join(UT, "paired.tsv"), sep="\t", dtype={"n_req": str})
    h = P[(P["size"] == "xl") & (P.a == "o050") & P.task.str.startswith("hz") & (P.n_req == "all")]
    bases = [b for b in BASELINE_OBJS if b in set(h.b)]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 70 * MM), gridspec_kw=dict(wspace=0.65, left=0.12, right=0.98, top=0.88, bottom=0.12,
                                                                         width_ratios=[1, 1, 0.8]))
    PHL = {"ami": "AMI", "htn": "Hypertension", "ischemic_stroke": "Stroke", "masld": "MASLD", "osteoporosis": "Osteoporosis",
           "pancreatic_cancer": "Pancreatic ca.", "schizophrenia": "Schizophrenia", "sle": "SLE", "t2dm": "T2DM", "celiac": "Celiac", "cll": "CLL"}
    for k, (site, hz) in enumerate((("mimic", "hz1y"), ("mimic", "hz3y"))):
        ax = axs[k]; panel(ax, "ab"[k], x=-0.45)
        sub = h[(h.site == site) & h.task.str.startswith(hz)].copy()
        sub["ph"] = sub.task.str[5:]
        order = sorted(sub.ph.unique(), key=lambda p: -sub[sub.ph == p].pos.max())
        for j, b in enumerate(bases):
            x_ = sub[sub.b == b].set_index("ph").reindex(order)
            yy = np.arange(len(order)) + (j - (len(bases) - 1) / 2) * 0.22
            ax.errorbar(x_.d_auroc, yy, xerr=[x_.d_auroc - x_.d_auroc_lo, x_.d_auroc_hi - x_.d_auroc], fmt="o", ms=2.4, color=col(b),
                        elinewidth=0.6, capsize=0, label=f"vs {label(b)}")
        ax.axvline(0, color="#333333", lw=0.6)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([f"{PHL.get(p, p)} ({int(sub[sub.ph == p].pos.max())})" for p in order], fontsize=5.6); ax.invert_yaxis()
        ax.set_xlabel(f"Δ AUROC, {label(SEL)} − baseline (95% CI)")
        ax.set_title(f"MIMIC-IV, new diagnosis within {hz[2]} year{'s' if hz[2] != '1' else ''}", loc="left", fontweight="bold", fontsize=6.3)
        if k == 0:
            ax.legend(fontsize=5.0, loc="lower right")
    ax = axs[2]; panel(ax, "c", x=-0.3)
    sub = h[(h.site == "mimic") & (h.b == "clmbr")].dropna(subset=["lead_a", "lead_b"])
    ax.scatter(sub.lead_b / 30.4, sub.lead_a / 30.4, s=10, color=C[SEL], lw=0)
    m_ = max(sub.lead_a.max(), sub.lead_b.max()) / 30.4 + 1
    ax.plot([0, m_], [0, m_], ls=":", color="#999999", lw=0.6); ax.set_xlim(0, m_); ax.set_ylim(0, m_)
    ax.set_xlabel("CLMBR (months)"); ax.set_ylabel(f"{label(SEL)} (months)")
    ax.set_title("Median lead time of flagged cases", loc="left", fontweight="bold", fontsize=6.3)
    save(fig, "ed_future.pdf")


def ed_ranks():
    rk = NUM["rk11"]
    fig, ax = plt.subplots(figsize=(90 * MM, 62 * MM), gridspec_kw=dict(left=0.14, right=0.72, top=0.9, bottom=0.12))
    for n in promoted:
        ax.plot(range(3), rk.loc[n], color=col(n) if n in FINAL6 else GREY, lw=1.6 if n == SEL else 0.9,
                ls="--" if n in BASELINE_OBJS else "-", marker="o", ms=2.4, zorder=5 if n == SEL else 3)
        ax.text(2.1, rk.loc[n, "m"], label(n), fontsize=5.2, va="center", color=col(n) if n in FINAL6 else "#666666")
    ax.invert_yaxis(); ax.set_yticks(range(1, len(promoted) + 1)); ax.set_xticks(range(3)); ax.set_xticklabels(["XS", "S", "Base"])
    ax.set_ylabel(f"rank among the {len(promoted)} ladder objectives (MIMIC-IV)")
    ax.text(0.5, len(promoted) + 0.9, f"ρ = {NUM['rhoxss']}", ha="center", fontsize=5.6, color="#555555")
    ax.text(1.5, len(promoted) + 0.9, f"ρ = {NUM['rhosbase']}", ha="center", fontsize=5.6, color="#555555")
    ax.set_ylim(len(promoted) + 1.4, 0.4)
    _spread_labels(fig)
    save(fig, "ed_ranks.pdf")


def ed_groups():
    """Family mean minus each baseline objective by task group, every site and label budget (95% CI, paired bootstrap)."""
    P = pd.read_csv(os.path.join(UT, "paired.tsv"), sep="\t", dtype={"n_req": str})
    meta = P[(P["size"] == "xl")].drop_duplicates(["site", "task"]).set_index(["site", "task"])[["group"]]
    groups = [("phenotype (index stay)", "phenotypes"), ("FoMoH prognosis", "prognosis"),
              ("new diagnosis (suppl.)", "new diagnoses"), ("treatment start (suppl.)", "treatments"),
              ("future phenotype (1y)", "future, 1 y"), ("future phenotype (3y)", "future, 3 y"),
              ("lab abnormality (suppl.)", "lab abnormal"), ("FoMoH lab", "FoMoH lab")]
    fig, axs = plt.subplots(2, 3, figsize=(W2, 110 * MM), sharey="row",
                            gridspec_kw=dict(wspace=0.12, hspace=0.8, left=0.09, right=0.99, top=0.92, bottom=0.13))
    for j, site in enumerate(("mimic", "eicu", "nwicu")):
        for i, (nr, nl) in enumerate((("1000", "1k labels"), ("all", "all labels"))):
            ax = axs[i, j]
            UF = util_family(site, nr, labs=True)
            for k, b in enumerate(BASELINE_OBJS):
                t, dr = UF[b]; gr = meta.loc[site].reindex(t.task).group.values
                for gi, (g_, _) in enumerate(groups):
                    m = gr == g_
                    if m.sum() == 0:
                        continue
                    v = t.d.values[m].mean(); dd = np.nanmean(dr[m], 0); lo, hi = BT.ci(dd); p = BT.pval(v, dd)
                    x_ = gi + (k - 1) * 0.27
                    ax.bar(x_, v, width=0.27, color=col(b), label=f"vs {label(b)}" if gi == 0 else None)
                    ax.errorbar(x_, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="#333333", elinewidth=0.45, capsize=0)
                    st = stars(p).replace("n.s.", "")
                    if st:
                        ax.text(x_, (hi if v >= 0 else lo) + (0.003 if v >= 0 else -0.003), st, ha="center", va="bottom" if v >= 0 else "top",
                                fontsize=4.2, rotation=90)
                    STATS.append(dict(setting=f"XL utility, {nl}, {g_}", site=site, a=FAMLBL, b=label(b), d=v, lo=lo, hi=hi, p=p))
            ax.axhline(0, color="#333333", lw=0.6)
            ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[1] for g in groups], fontsize=5.0, rotation=40, ha="right", rotation_mode="anchor")
            ax.set_title(f"{SITE_NAME[site]}, {nl}", loc="left", fontweight="bold", fontsize=6.3)
            if j == 0:
                ax.set_ylabel("mean Δ AUROC, family − baseline\n(95% CI)")
    panel(axs[0, 0], "a", x=-0.32); panel(axs[1, 0], "b", x=-0.32)
    axs[0, 2].legend(fontsize=5.2, loc="upper right")
    save(fig, "ed_groups.pdf")


# ================================================================ Table 1
def table1():
    rows = FINAL6

    def v(d, n, k):
        return d.get(n, {}).get(k, np.nan)
    colspec = ([("MIMIC-IV", z, "mimic", LAD[z]) for z in SIZES] +
               [("eICU-CRD", z, "eicu", LAD[z]) for z in ("m", "xl")] +
               [("NWICU", z, "nwicu", LAD[z]) for z in ("m", "xl")] +
               [("128M", "M", "mimic", TOK[128_000_000]), ("128M", "E", "eicu", TOK[128_000_000]), ("128M", "N", "nwicu", TOK[128_000_000])] +
               [("Local", "E", "eicu", LOC["eicu"]), ("Local", "N", "nwicu", LOC["nwicu"])])
    best = [max(v(d, n, k) for n in rows) for _, _, k, d in colspec]
    L = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.2pt}",
         r"\caption{\textbf{FoMoH mean AUROC of the three agent objectives that reached the top of the scaling ladder and the three baseline objectives, under every condition.}",
         r"All models use the same backbone, tokenizer, data and token budget and are scored on the held-out test split with frozen linear probes. Columns group by question:",
         r"\emph{MIMIC-IV}: selection site, 32M pretraining tokens, by backbone size (XS 0.96M, S 5.1M, Base 15M, Large 38M, XL 86M parameters);",
         r"\emph{eICU-CRD} and \emph{NWICU}: external sites never used for a decision (models pretrained on MIMIC-IV, probed locally on 10 and 13 tasks);",
         r"\emph{128M}: Base backbone with 4$\times$ the tokens (M, E, N = MIMIC-IV, eICU-CRD, NWICU);",
         r"\emph{Local}: Base backbone pretrained at the external site itself on 32M tokens, scored on the same tasks as transfer.",
         r"Bold: best in column. $\star$: the objective chosen by the selection rule (mean MIMIC-IV AUROC over XS, S and Base). One seed per cell;",
         r"seed s.d.\ at the search scale is 0.003--0.007. Every objective at every rung is in Extended Data Table~\ref{tab:ed_ladder}.}",
         r"\label{tab:main}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "c" * 5 + "|cc|cc|ccc|cc}", r"\toprule",
         r" & \multicolumn{5}{c|}{MIMIC-IV (selection)} & \multicolumn{2}{c|}{eICU-CRD} & \multicolumn{2}{c|}{NWICU} & \multicolumn{3}{c|}{128M tokens} & \multicolumn{2}{c}{Local} \\",
         r"Objective & XS & S & Base & Large & XL & Base & XL & Base & XL & M & E & N & E & N \\", r"\midrule"]
    names = {n: label(n) + (r" $\star$" if n == SEL else "") for n in rows}
    for i, n in enumerate(rows):
        cells = []
        for (g_, z, k, d), b in zip(colspec, best):
            x = v(d, n, k)
            cells.append("--" if not np.isfinite(x) else (f"\\textbf{{{x:.3f}}}" if abs(x - b) < 1e-9 else f"{x:.3f}"))
        L.append(names[n] + " & " + " & ".join(cells) + r" \\")
        if i == 2:
            L.append(r"\midrule")
    dl = [f"{v(d, SEL, k) - best_baseline(d, k):+.3f}" for (g_, z, k, d) in colspec]
    L += [r"\midrule", label(SEL) + r" $-$ best baseline & " + " & ".join(dl) + r" \\", r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    open(os.path.join(GEN, "table1.tex"), "w").write("\n".join(L) + "\n")


def _ps(p):
    if not np.isfinite(p):
        return "$P$ pending"
    return "$P<0.001$" if p < 0.001 else f"$P={p:.3f}$" if p < 0.01 else f"$P={p:.2f}$"


def _st(r_, short=False):
    """'+0.022 (95% CI +0.015 to +0.030; P<0.001)' from (d, lo, hi, p, ...)."""
    if r_ is None:
        return "n/a"
    d, lo, hi, p = r_[:4]
    sg = lambda x: ("+" if x >= 0 else "$-$") + f"{abs(x):.3f}"
    if not np.isfinite(lo):
        return sg(d) + ("" if short else " (CI pending)")
    return f"{sg(d)} (95\\% CI {sg(lo)} to {sg(hi)}; {_ps(p)})"


ZK = {"xs": "xs", "s": "s", "m": "base", "l": "large", "xl": "xl"}


def stat_macros():
    """\\N... macros with family-vs-baseline differences, 95% CIs and P values for the Results text."""
    for (z, s), r_ in [((z, s), fam_lead(LAD[z], z, s)) for z in SIZES for s in ("mimic", "eicu", "nwicu")]:
        NUM[f"fam{s}{ZK[z]}"] = _st(r_)
        NUM[f"famd{s}{ZK[z]}"] = _st(r_, short=True).split(" (")[0]
    for b, k in ((8_000_000, "eight"), (128_000_000, "big")):
        for s in ("mimic", "eicu", "nwicu"):
            NUM[f"famtok{k}{s}"] = _st(fam_lead(TOK[b], "m", s, budget=b))
    for s in ("eicu", "nwicu"):
        NUM[f"famlocal{s}"] = _st(fam_lead(LOC[s], "m", s, ps=s))
    MB = mamba_scores()
    for z in MSIZES:
        for s in ("mimic", "eicu", "nwicu"):
            NUM[f"mamba{s}{ZK[TSIZE[z]]}"] = _st(fam_lead(MB[z], z, s)) if MB[z] else "pending"
    # how many family-vs-baseline contrasts are positive / significant
    d = pd.DataFrame(STATS).drop_duplicates(["setting", "site", "a", "b"])
    if not d.empty:
        d["q"] = BT.bh(d.p.values)
        f = d[(d.a == FAMLBL) & d.setting.str.startswith("ladder") & np.isfinite(d.p)]
        NUM["nladtests"] = str(len(f)); NUM["nladsig"] = str(int(((f.q < 0.05) & (f.d > 0)).sum()))
        NUM["nladneg"] = str(int(((f.q < 0.05) & (f.d < 0)).sum()))
        NUM["ntests"] = str(len(d))
    if "fp_p" in NUM:
        for k, L in zip((100, 1000, 10000, 100000), "ABCD"):
            NUM[f"fpfam{L}"] = f"{NUM['fp_fam'][k]:.3f}"; NUM[f"fpp{L}"] = _ps(NUM["fp_p"][k])
    if "b_rho" in NUM:
        NUM["brho"] = f"{NUM['b_rho'].correlation:.2f}"; NUM["brhop"] = _ps(NUM["b_rho"].pvalue); NUM["bn"] = str(NUM["b_n"])
    BK = {"<0.5%": "rare", "0.5-2%": "unc", "2-10%": "com", ">=10%": "freq"}
    for (site, b, band), r_ in NUM.get("band", {}).items():
        NUM[f"band{site}{b}{BK[band]}"] = _st(r_)
        NUM[f"bandn{site}{b}{BK[band]}"] = str(r_[4])
    for (site, b), (w_, l_, n_) in NUM.get("winloss", {}).items():
        NUM[f"win{site}{b}"] = str(w_); NUM[f"loss{site}{b}"] = str(l_); NUM[f"ntask{site}{b}"] = str(n_)
    for (site, b, a), (aa, ab, lo, hi) in NUM.get("rare", {}).items():
        k = f"rare{site}{b}{ {'o050': 'ff', 'o054': 'fz', 'o049': 'fn'}[a]}"
        NUM[k + "a"] = f"{aa:,}"; NUM[k + "b"] = f"{ab:,}"
        NUM[k + "ci"] = (f"{'+' if lo >= 0 else '$-$'}{abs(lo):.0f} to {'+' if hi >= 0 else '$-$'}{abs(hi):.0f}" if np.isfinite(lo) else "pending")


def macros():
    out = [f"\\providecommand{{\\N{k}}}{{{x}}}" for k, x in NUM.items() if isinstance(x, str) and k.isalpha()]
    open(os.path.join(GEN, "numbers.tex"), "w").write("\n".join(out) + "\n")


def ed_random():
    """random search vs the agent: best-so-far per run, resampled best-of-50, all scores."""
    v, k, b, a = NUM["rand_v"], NUM["rand_k"], NUM["rand_b"], NUM["ag_v"]
    bl = lb.loc[BASELINE_OBJS].score.max()
    fig = plt.figure(figsize=(W2, 58 * MM))
    gs = fig.add_gridspec(1, 3, left=0.06, right=0.99, top=0.86, bottom=0.18, wspace=0.32, width_ratios=[1.25, 1, 0.8])
    # a: best so far, agent vs each random search
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", x=-0.15, y=1.10)
    for j in range(3):
        m = k // 50 == j
        ax.step(np.arange(1, 51), np.maximum.accumulate(v[m]), where="post", color="#8A8A8A", lw=0.9,
                label="random search (×3)" if j == 0 else None)
    ax.step(np.arange(1, len(a) + 1), np.maximum.accumulate(a), where="post", color="#111111", lw=1.3, label="agent")
    ax.axhline(bl, ls="--", color=C["clmbr"], lw=0.8, label="CLMBR")
    ax.set_xlim(0, 51); ax.set_xlabel("trial"); ax.set_ylabel("best so far, FoMoH AUROC")
    ax.legend(loc="lower right", fontsize=5.2, frameon=False)
    # b: resampled best-of-50
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", x=-0.18, y=1.10)
    bins = np.arange(np.floor(b.min() * 1000) / 1000 - 0.0005, max(b.max(), a.max()) + 0.0015, 0.001)
    ax.hist(b, bins=bins, color="#B8B8B8", edgecolor="white", lw=0.3)
    ax.axvline(a.max(), color="#111111", lw=1.3); ax.axvline(bl, color=C["clmbr"], ls="--", lw=0.8)
    ax.text(a.max(), ax.get_ylim()[1] * 0.97, " agent", fontsize=5.6, va="top", ha="left")
    ax.set_xlabel("best of 50, FoMoH AUROC"); ax.set_ylabel("resampled random searches")
    ax.set_xlim(bins[0] - 0.002, a.max() + 0.004)
    # c: every trial
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", x=-0.30, y=1.10)
    rng = np.random.default_rng(5)
    for i, (y, c_) in enumerate(((v, "#9A9A9A"), (a, "#111111"))):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=5, color=c_, lw=0, alpha=0.8)
        ax.plot([i - 0.28, i + 0.28], [np.median(y)] * 2, color=c_, lw=1.2)
    ax.axhline(bl, ls="--", color=C["clmbr"], lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"random\n(n={len(v)})", f"agent\n(n={len(a)})"]); ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("FoMoH AUROC, MIMIC-IV")
    save(fig, "ed_random.pdf")


if __name__ == "__main__":
    only = sys.argv[1:]
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, ed_random, ed_pertask, ed_full, ed_future, ed_ranks, ed_groups, table1, stat_macros, stats_table, macros):
        if not only or f.__name__ in only or f.__name__ in ("fig3",) and "ed_ranks" in only:
            f()
    print({k: v for k, v in NUM.items() if isinstance(v, str)})
    import adjustbox_tables; adjustbox_tables.main()
    for k in ("fp_xl", "b_rho", "b_n") + tuple(k for k in NUM if k.startswith("rare_")):
        if k in NUM:
            print(k, NUM[k])
    print("selscore", {label(k): round(v, 4) for k, v in sorted(selscore.items(), key=lambda x: -x[1])})
