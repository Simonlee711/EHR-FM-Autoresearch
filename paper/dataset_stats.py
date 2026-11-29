"""Dataset statistics for the manuscript: Extended Data figure (ed_datasets.pdf) and table (ed_table_datasets.tex).

Reads the tokenised sites (../autoresearch/cache/<site>/) and the FoMoH task cohorts (../data/<site>/labels/).
Statistics are computed once and cached in generated/dataset_stats.json.
  python dataset_stats.py
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
AM = ROOT  # repository root
CACHE = os.path.join(AM, "cache")
LABELS = os.environ.get("EHR_DATA", os.path.join(ROOT, "data"))
FIG = os.path.join(HERE, "figures")
GEN = os.path.join(HERE, "generated")
OUT = os.path.join(GEN, "dataset_stats.json")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

plt.rcParams.update({  # identical to make_figures.py
    "font.family": "Arial", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "lines.linewidth": 1.0, "legend.frameon": False,
})
MM = 1 / 25.4
W2 = 183 * MM
SITES = ["mimic", "eicu", "nwicu"]
SITE_NAME = {"mimic": "MIMIC-IV", "eicu": "eICU-CRD", "nwicu": "NWICU"}
SC = {"mimic": "#D55E00", "eicu": "#E69F00", "nwicu": "#F0C05A"}  # site shades, as in Figs 5c and 6c
CATS = ["LAB", "VITAL", "MED", "DX", "OTHER"]
CAT_NAME = {"LAB": "laboratory", "VITAL": "vital sign", "MED": "medication", "DX": "diagnosis", "OTHER": "admission, discharge, ICU, death"}
CAT_C = {"LAB": "#56B4E9", "VITAL": "#0072B2", "MED": "#CC79A7", "DX": "#009E73", "OTHER": "#BBBBBB"}
CONTEXT = 512
BUDGETS = [8_000_000, 32_000_000, 128_000_000]
EPOCH = pd.Timestamp("1970-01-01")


def panel(ax, letter, x=-0.16, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def qs(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))]


def days(ts):
    return (pd.to_datetime(ts) - EPOCH).dt.total_seconds().values / 86400.0


def compute():
    vocab = json.load(open(os.path.join(CACHE, "vocab.json")))
    base = vocab["base_names"]; tok2base = np.asarray(vocab["tok2base"])
    cat_of_base = np.array([b.split("//")[0] if b.split("//")[0] in CATS[:4] else "OTHER" for b in base])
    out = {}
    for site in SITES:
        d = os.path.join(CACHE, site)
        tok = np.load(os.path.join(d, "tokens.npy"), mmap_mode="r")
        day = np.load(os.path.join(d, "days.npy"), mmap_mode="r")
        off = np.load(os.path.join(d, "offsets.npy"))
        subj = pd.read_parquet(os.path.join(d, "subjects.parquet"))
        lengths = np.diff(off)
        has = lengths > 0
        span = np.asarray(day[off[1:][has] - 1]) - np.asarray(day[off[:-1][has]])
        cnt_tok = np.bincount(np.asarray(tok, dtype=np.int64), minlength=len(tok2base))
        cnt_base = np.bincount(tok2base, weights=cnt_tok, minlength=len(base))
        cat = {c: float(cnt_base[cat_of_base == c].sum()) for c in CATS}
        clin = np.isin(cat_of_base, CATS[:4])
        cb = np.sort(cnt_base[clin & (cnt_base > 0)])[::-1]
        tr = (subj.split.values == "train")
        # FoMoH cohort: index admissions (mortality task), with age, sex, length of stay and outcomes
        lab = pd.read_parquet(os.path.join(LABELS, site, "labels", "mortality.parquet"))
        b = subj.set_index("subject_id")
        age = (days(lab.prediction_time) - b.birth_day.reindex(lab.subject_id).values) / 365.25
        age = np.where((age >= 15) & (age <= 110), age, np.nan)
        g = b.gender_tok.reindex(lab.subject_id).values
        los = days(lab.discharge_time) - days(lab.admit_time)
        prev = {}
        for t in ("mortality", "long_los", "readmission"):
            p = os.path.join(LABELS, site, "labels", f"{t}.parquet")
            if os.path.exists(p):
                y = pd.read_parquet(p, columns=["boolean_value"]).boolean_value.values
                prev[t] = [float(y.mean()), int(len(y))]
        out[site] = dict(
            patients=int(len(subj)), split={k: int(v) for k, v in subj.split.value_counts().items()},
            events=int(len(tok)), events_train=int(lengths[tr].sum()),
            events_per_patient=qs(lengths[has]), span_days=qs(span), fit_context=float((lengths[has] <= CONTEXT).mean()),
            cat=cat, distinct_codes={c: int(((cnt_base > 0) & (cat_of_base == c)).sum()) for c in CATS[:4]},
            rank_freq=(cb / cb.sum()).tolist(),
            cohort_adm=int(len(lab)), cohort_pat=int(lab.subject_id.nunique()),
            age=qs(age), age_missing=float(np.isnan(age).mean()), female=float(np.mean(g == 3)),
            los=qs(los), prev=prev,
            hist_len=np.histogram(np.log10(lengths[has]), bins=np.linspace(0, 5.5, 56))[0].tolist(),
            hist_age=np.histogram(age[np.isfinite(age)], bins=np.arange(15, 106, 5))[0].tolist(),
            hist_los=np.histogram(np.log10(np.clip(los, 1 / 24, None)), bins=np.linspace(np.log10(1 / 24), 3, 50))[0].tolist(),
        )
        print(site, "done", flush=True)
    json.dump(out, open(OUT, "w"))
    return out


def figure(S):
    fig = plt.figure(figsize=(W2, 112 * MM))
    gs = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.95, left=0.075, right=0.985, top=0.93, bottom=0.09)
    # a: event mix
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", x=-0.3)
    for i, s in enumerate(SITES):
        tot = sum(S[s]["cat"].values()); left = 0
        for c in CATS:
            w = S[s]["cat"][c] / tot
            ax.barh(i, w, left=left, color=CAT_C[c], height=0.62, lw=0)
            if w > 0.08:
                ax.text(left + w / 2, i, f"{100 * w:.0f}", ha="center", va="center", fontsize=5.6, color="white")
            left += w
    ax.set_yticks(range(3)); ax.set_yticklabels([SITE_NAME[s] for s in SITES]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50", "100"]); ax.set_xlabel("share of events (%)")
    ax.set_title("Event mix", loc="left", fontweight="bold")
    ax.legend(handles=[Patch(color=CAT_C[c], label=CAT_NAME[c]) for c in CATS], fontsize=5.2, ncol=3, loc="upper center",
              bbox_to_anchor=(0.42, -0.27), handlelength=0.9, columnspacing=0.7)
    # b: events per patient, with the 512-event context
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", x=-0.22)
    e = np.linspace(0, 5.5, 56); c_ = (e[:-1] + e[1:]) / 2
    for s in SITES:
        h = np.asarray(S[s]["hist_len"], float); ax.plot(10 ** c_, h / h.sum(), color=SC[s], lw=1.1, label=SITE_NAME[s])
    ax.axvline(CONTEXT, color="#111111", lw=0.7, ls="--")
    ax.annotate("512-event\ncontext", xy=(CONTEXT, 0.055), xytext=(1.2e4, 0.06), fontsize=5.4, va="center",
                arrowprops=dict(arrowstyle="-", color="#111111", lw=0.5))
    ax.set_xscale("log"); ax.set_xlabel("events per patient"); ax.set_ylabel("share of patients")
    ax.set_title("Record length", loc="left", fontweight="bold"); ax.legend(fontsize=5.6, loc="upper left")
    # c: age at prediction time
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", x=-0.22)
    ab = np.arange(15, 106, 5); ac = (ab[:-1] + ab[1:]) / 2
    for s in SITES:
        h = np.asarray(S[s]["hist_age"], float)
        ax.plot(ac, h / h.sum(), color=SC[s], lw=1.1, label=f"{SITE_NAME[s]} ({100 * S[s]['female']:.0f}% female)")
    ax.set_xlabel("age at prediction time (years)"); ax.set_ylabel("share of index admissions")
    ax.set_title("Age and sex", loc="left", fontweight="bold"); ax.legend(fontsize=5.4, loc="upper left")
    # d: length of stay
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "d", x=-0.3)
    le = np.linspace(np.log10(1 / 24), 3, 50); lc = (le[:-1] + le[1:]) / 2
    for s in SITES:
        h = np.asarray(S[s]["hist_los"], float); ax.plot(10 ** lc, h / h.sum(), color=SC[s], lw=1.1, label=SITE_NAME[s])
    ax.axvline(7, color="#111111", lw=0.7, ls="--"); ax.text(7 * 1.12, 0.04, "7 days", fontsize=5.4, va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xscale("log"); ax.set_xlim(1.5, 200); ax.set_xlabel("length of stay (days)"); ax.set_ylabel("share of index admissions")
    ax.set_title("Length of stay", loc="left", fontweight="bold")
    # e: rank-frequency of clinical codes (the long tail the re-weighting acts on)
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "e", x=-0.22)
    for s in SITES:
        f = np.asarray(S[s]["rank_freq"]); ax.plot(np.arange(1, len(f) + 1), f, color=SC[s], lw=1.1, label=SITE_NAME[s])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("code rank"); ax.set_ylabel("share of clinical events")
    ax.set_title("Code frequency", loc="left", fontweight="bold")
    # f: pretraining budgets against the MIMIC-IV training pool
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "f", x=-0.22)
    pool = S["mimic"]["events_train"]
    xs = np.arange(len(BUDGETS))
    ax.bar(xs, [b / 1e6 for b in BUDGETS], color="#666666", width=0.6)
    ax.axhline(pool / 1e6, color=SC["mimic"], lw=1.0)
    ax.text(-0.38, pool / 1e6 + 2, f"MIMIC-IV training split, {pool / 1e6:.0f}M events", fontsize=5.4, color=SC["mimic"], ha="left", va="bottom")
    for x_, b in zip(xs, BUDGETS):
        ax.text(x_, b / 1e6, f"{b / pool:.2f}×", ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(xs); ax.set_xticklabels([f"{b // 10**6}M" for b in BUDGETS]); ax.set_xlabel("pretraining budget (tokens)")
    ax.set_ylabel("tokens (millions)"); ax.set_title("Pretraining tokens", loc="left", fontweight="bold")
    fig.savefig(os.path.join(FIG, "ed_datasets.pdf")); plt.close(fig)


def table(S):
    f = lambda v: f"{v:,}".replace(",", "{,}")
    q = lambda v, d=0: f"{v[0]:.{d}f} [{v[1]:.{d}f}--{v[2]:.{d}f}]"
    pc = lambda v: f"{100 * v:.1f}"
    rows = []
    def row(name, fn):
        rows.append(name + " & " + " & ".join(fn(S[s]) for s in SITES) + r" \\")
    rows.append(r"\multicolumn{4}{l}{\textit{Patients and events}}\\")
    row("Patients", lambda x: f(x["patients"]))
    row(r"\quad train / tuning / test", lambda x: " / ".join(f(x["split"].get(k, 0)) for k in ("train", "tuning", "held_out")))
    row("Events", lambda x: f(x["events"]))
    row(r"Events per patient, median [IQR]", lambda x: q(x["events_per_patient"]))
    row(r"Record span (days), median [IQR]", lambda x: q(x["span_days"], 1))
    row(r"Patients whose record fits in 512 events (\%)", lambda x: pc(x["fit_context"]))
    for c in CATS[:4]:
        row(rf"{CAT_NAME[c].capitalize()} events (\%)", lambda x, c=c: pc(x["cat"][c] / sum(x["cat"].values())))
    row(r"Distinct codes (lab / vital / medication / diagnosis)", lambda x: " / ".join(str(x["distinct_codes"][c]) for c in CATS[:4]))
    rows.append(r"\midrule\multicolumn{4}{l}{\textit{FoMoH cohort (index admissions)}}\\")
    row("Index admissions", lambda x: f(x["cohort_adm"]))
    row("Patients", lambda x: f(x["cohort_pat"]))
    row(r"Age at prediction time (years), median [IQR]", lambda x: q(x["age"]))
    row(r"Female (\%)", lambda x: pc(x["female"]))
    row(r"Length of stay (days), median [IQR]", lambda x: q(x["los"], 1))
    row(r"In-hospital mortality (\%)", lambda x: pc(x["prev"]["mortality"][0]))
    row(r"Length of stay $>$7 days (\%)", lambda x: pc(x["prev"]["long_los"][0]))
    row(r"30-day readmission (\%)", lambda x: pc(x["prev"]["readmission"][0]) if "readmission" in x["prev"] else "--")
    rows.append(r"\midrule\multicolumn{4}{l}{\textit{Pretraining}}\\")
    row(r"Training-split events (pretraining pool)", lambda x: f(x["events_train"]))
    pool = S["mimic"]["events_train"]
    rows.append(r"Passes over the MIMIC-IV pool at 8M / 32M / 128M tokens & " + " / ".join(f"{b / pool:.2f}" for b in BUDGETS) + r" & -- & -- \\")
    L = [r"% AUTO-GENERATED by paper/dataset_stats.py -- do not edit",
         r"\begin{table}[t!]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{Datasets.} The three ICU datasets after harmonisation to MEDS and to the shared vocabulary. Events are "
         r"tokenised records over all splits; the FoMoH cohort is the set of index admissions (an ICU stay of at least 48 hours, patient alive "
         r"48 hours after admission) at which predictions are made. Age is computed at the prediction time; ages above 89 are top-coded "
         r"in the source data. eICU-CRD does not link stays across admissions and has no "
         r"readmission task. Pretraining uses the MIMIC-IV training split only; a budget of $B$ tokens is $B/\text{pool}$ passes over it. "
         r"IQR, interquartile range.}",
         r"\label{tab:ed_datasets}", r"\begin{tabular}{l rrr}", r"\toprule",
         r" & MIMIC-IV & eICU-CRD & NWICU \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(GEN, "ed_table_datasets.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    S = json.load(open(OUT)) if os.path.exists(OUT) and "--recompute" not in sys.argv else compute()
    figure(S); table(S)
    for s in SITES:
        x = S[s]
        print(s, x["patients"], x["events"], x["events_train"], "age", [round(v, 1) for v in x["age"]], "agemiss", round(x["age_missing"], 3),
              "female", round(x["female"], 3), "los", [round(v, 1) for v in x["los"]], "fit", round(x["fit_context"], 3),
              {k: round(v[0], 3) for k, v in x["prev"].items()})
