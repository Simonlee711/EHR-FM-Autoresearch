"""Future phenotype incidence after the ICU stay (utility analysis; never used for search or selection).

Same 11 FoMoH phenotypes (same ICD-10 groups), same cohort and prediction time as the FoMoH tasks
(one row per ICU stay with LOS >= 48 h, t_p = admission + 48 h, same split), but the outcome is a
FIRST diagnosis recorded at a later encounter, within H after discharge of the index stay:

  eligible : survived the index stay; no code of the phenotype up to its discharge (any earlier stay
             or the index stay itself)
  positive : first code in (discharge, discharge + H]
  negative : no code by discharge + H AND the patient is still observed at or after discharge + H
             (any event); patients without follow-up to H and without the diagnosis are excluded
             (unknown status), so absence of follow-up is never counted as a negative.

H = 1 year and 3 years. eICU-CRD has no follow-up after discharge (no linkage across stays), so the
tasks exist at MIMIC-IV (1 and 3 years) and NWICU (1 year only; nobody there is followed for 3 years).

    python horizon_tasks.py   -> data/<site>/labels_ext/hz{1,3}y_<pheno>.parquet + results/utility/horizon_tasks.tsv
"""
import glob, os, sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EHR_DATA", os.path.join(ROOT, "data"))  # MEDS extracts: <EHR_DATA>/<site>/{data,labels,metadata}
OUT = os.path.join(ROOT, "results", "utility")
SITES = ["mimic", "nwicu"]  # eICU: no post-discharge follow-up
PH = {"ami": ["I21", "I22"], "celiac": ["K900"], "cll": ["C911"], "htn": ["I10", "I11", "I12", "I13", "I14", "I15", "I16"],
      "ischemic_stroke": ["I63"], "masld": ["K760", "K7581"], "osteoporosis": ["M80", "M81"], "pancreatic_cancer": ["C25"],
      "schizophrenia": ["F20"], "sle": ["M32"], "t2dm": ["E11"]}
HORIZONS = {"1y": 365, "3y": 3 * 365}
SITE_HORIZONS = {"mimic": ["1y", "3y"], "nwicu": ["1y"]}  # NWICU: nobody is followed for 3 years


def scan(site, coh):
    ids = pa.array(np.unique(coh.subject_id.values))
    pre = tuple(p for v in PH.values() for p in v)
    last, dx = [], []
    for f in sorted(glob.glob(os.path.join(DATA, site, "data", "*.parquet"))):
        t = pq.read_table(f, columns=["subject_id", "time", "code"])
        t = t.filter(pc.is_in(t["subject_id"], ids))
        t = t.filter(pc.invert(pc.is_null(t["time"])))
        last.append(t.group_by("subject_id").aggregate([("time", "max")]).to_pandas())
        d = t.filter(pc.starts_with(t["code"], "DX//")).to_pandas()
        d["c"] = d.code.str.split("//").str[-1]
        dx.append(d[d.c.str.startswith(pre)][["subject_id", "time", "c"]])
        del t
    return pd.concat(last).groupby("subject_id").time_max.max(), pd.concat(dx, ignore_index=True)


def build(site):
    coh = pd.read_parquet(os.path.join(DATA, site, "labels", "mortality.parquet")).reset_index(drop=True)
    coh["row"] = np.arange(len(coh))
    last, dx = scan(site, coh)
    coh["last"] = coh.subject_id.map(last)
    died = coh.boolean_value.astype(bool)
    j = dx.merge(coh[["row", "subject_id", "discharge_time"]], on="subject_id")
    out_dir = os.path.join(DATA, site, "labels_ext"); os.makedirs(out_dir, exist_ok=True)
    stats = []
    for nm, pre in PH.items():
        h = j[j.c.str.startswith(tuple(pre))]
        prior = set(h[h.time <= h.discharge_time].row)
        first = h[h.time > h.discharge_time].groupby("row").time.min()  # first code after discharge
        for hz in SITE_HORIZONS[site]:
            days = HORIZONS[hz]
            end = coh.discharge_time + pd.Timedelta(days=days)
            onset = coh.row.map(first)
            pos = onset.notna() & (onset <= end)
            observed = coh["last"] >= end
            keep = ~died & ~coh.row.isin(prior) & (pos | observed)
            l = coh[keep].drop(columns=["row", "last", "boolean_value"]).copy()
            l["boolean_value"] = pos[keep].values
            l["onset_time"] = onset[keep].where(pos[keep]).values  # first diagnosis (positives), for lead time
            task = f"hz{hz}_{nm}"
            l.to_parquet(os.path.join(out_dir, f"{task}.parquet"), index=False)
            te, tr = l[l.split == "held_out"], l[l.split == "train"]
            stats.append(dict(site=site, task=task, pheno=nm, horizon=hz, n=len(l), n_test=len(te),
                              pos_test=int(te.boolean_value.sum()), pos_train=int(tr.boolean_value.sum()),
                              prev_test=te.boolean_value.mean(),
                              median_lead_days=float((onset[keep & pos] - coh.prediction_time[keep & pos]).dt.days.median())
                              if (keep & pos).any() else np.nan))
    print(f"[{site}] {len(coh):,} stays", flush=True)
    return pd.DataFrame(stats)


def main(sites=SITES):
    os.makedirs(OUT, exist_ok=True)
    st = pd.concat([build(s) for s in sites], ignore_index=True)
    st.to_csv(os.path.join(OUT, "horizon_tasks.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(st.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or SITES)
