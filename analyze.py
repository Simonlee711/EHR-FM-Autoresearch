"""Load results/runs.tsv and print leaderboards.

  python analyze.py leaderboard [--size xs --budget 8M --fidelity screen]
"""
import argparse, json, os, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "results", "runs.tsv")
BASELINES = ["clmbr", "motor", "mem"]
# paper names of the backbone size presets (code keys xs/s/m/l/xl)
SIZE_NAME = {"xs": "XS", "s": "S", "m": "Base", "l": "Large", "xl": "XL"}
SIZE_NAME.update({k + "_mamba": "Mamba " + v for k, v in list(SIZE_NAME.items())})
SIZE_ORDER = ["xs", "s", "m", "l", "xl"]


def fmt_params(p):
    return f"{p/1e6:.2f}M" if p < 1e6 else (f"{p/1e6:.1f}M" if p < 1e7 else f"{p/1e6:.0f}M")


def size_label(size, params=None):
    n = SIZE_NAME.get(size, str(size))
    return n if params is None else f"{n} ({fmt_params(params)})"

FAMILY = {  # agent-assigned family for each discovered objective id
    "o001": "masking", "o002": "masking", "o003": "masking", "o004": "masking", "o005": "masking",
    "o006": "masking", "o007": "autoregressive", "o008": "temporal", "o009": "temporal",
    "o010": "temporal", "o011": "temporal", "o012": "temporal", "o013": "hierarchical",
    "o014": "hierarchical", "o015": "hierarchical", "o016": "contrastive", "o017": "contrastive",
    "o018": "contrastive", "o019": "jepa", "o020": "jepa", "o021": "jepa", "o022": "jepa",
    "o023": "denoising", "o024": "hierarchical", "o025": "contrastive", "o026": "masking",
    "o027": "temporal", "o028": "autoregressive", "o030": "temporal", "o031": "jepa",
    "o034": "contrastive", "o035": "temporal", "o036": "autoregressive", "o037": "autoregressive",
    "o038": "jepa", "o039": "temporal", "o040": "temporal", "o041": "contrastive", "o042": "jepa",
    "o044": "denoising", "o045": "masking",
    "o046": "autoregressive", "o047": "autoregressive", "o048": "autoregressive", "o049": "autoregressive",
    "o050": "autoregressive", "o051": "masking", "o052": "autoregressive", "o053": "autoregressive",
    "o054": "autoregressive", "o055": "autoregressive",
}


def short(obj):
    m = re.match(r"discovered\.(o\d+)_([^.]+)\.Candidate", obj)
    return f"{m.group(1)}_{m.group(2)}" if m else obj


def family(obj):
    m = re.match(r"discovered\.(o\d+)_", obj)
    if m:
        return FAMILY.get(m.group(1), "other")
    if obj.startswith("random:"):
        return "random"
    return "baseline"


PAPER_EXCLUDE = set()  # objectives left out of the paper's analyses (the figure scripts add o017_cpc)


def load():
    r = pd.read_csv(RUNS, sep="\t")
    r = r[r.objective.isin(BASELINES) | r.objective.str.startswith(("discovered.", "random:"))]  # objectives in the study
    if PAPER_EXCLUDE:
        r = r[~r.objective.isin(PAPER_EXCLUDE)].reset_index(drop=True)
    r["name"] = r.objective.map(short)
    r["family"] = r.objective.map(family)
    from autoresearch.tasks import PAPER_TASKS, LABS
    pt = r.per_task.map(json.loads)
    r["fomoh"] = pt.map(lambda d: np.mean([d[t] for t in PAPER_TASKS]) if all(t in d for t in PAPER_TASKS) else np.nan)
    r["labs"] = pt.map(lambda d: np.mean([d[t] for t in LABS]) if all(t in d for t in LABS) else np.nan)
    return r


def leaderboard(r, size="xs", budget=8_000_000, fidelity="screen", col="score_mean_auroc"):
    d = r[(r["size"] == size) & (r.budget_tokens == budget) & (r.fidelity == fidelity)]
    g = d.groupby(["name", "family", "attn"]).agg(score=(col, "mean"), sd=(col, "std"), n=(col, "size"),
                                                   n1k=("score_n1k", "mean")).reset_index()
    best_bl = g[g.family == "baseline"].score.max()
    g["delta_vs_best_baseline"] = g.score - best_bl
    return g.sort_values("score", ascending=False)


def lineage():
    p = os.path.join(ROOT, "results", "lineage.json")
    return json.load(open(p)) if os.path.exists(p) else {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["leaderboard"])
    ap.add_argument("--size", default="xs")
    ap.add_argument("--budget", default="8M")
    ap.add_argument("--fidelity", default="screen")
    a = ap.parse_args()
    b = int(float(a.budget.rstrip("MK")) * (1e6 if a.budget.endswith("M") else 1e3))
    pd.set_option("display.width", 200)
    print(leaderboard(load(), a.size, b, a.fidelity).round(4).to_string(index=False))
