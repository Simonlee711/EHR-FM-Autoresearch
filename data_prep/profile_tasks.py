"""Check the FoMoH task definitions (cohort, prediction time, label rule) empirically from the label files.

    python data_prep/profile_tasks.py <site>    -> data_prep/tasks_<site>.json
"""
import glob, json, os, sys
import numpy as np, pandas as pd

site = sys.argv[1] if len(sys.argv) > 1 else "mimic"
D = os.path.join(os.environ.get("EHR_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), site)
enc = pd.read_parquet(f"{D}/metadata/encounters.parquet")
LABS = {"lab_aki": "LAB//CREATININE", "lab_anemia": "LAB//HEMOGLOBIN", "lab_hyperkalemia": "LAB//POTASSIUM",
        "lab_hypoglycemia": "LAB//GLUCOSE", "lab_hyponatremia": "LAB//SODIUM", "lab_thrombocytopenia": "LAB//PLATELETS"}
PH = {"pheno_ami": ["I21", "I22"], "pheno_celiac": ["K900"], "pheno_cll": ["C911"], "pheno_htn": ["I10", "I11", "I12", "I13", "I15", "I16"],
      "pheno_ischemic_stroke": ["I63"], "pheno_masld": ["K760", "K7581"], "pheno_osteoporosis": ["M80", "M81"],
      "pheno_pancreatic_cancer": ["C25"], "pheno_schizophrenia": ["F20"], "pheno_sle": ["M32"], "pheno_t2dm": ["E11"]}
ev = []
for f in sorted(glob.glob(f"{D}/data/*.parquet")):
    d = pd.read_parquet(f, columns=["subject_id", "time", "code", "numeric_value"])
    ev.append(d[d.code.str.startswith("DX//") | d.code.isin(list(LABS.values()))])
ev = pd.concat(ev)
dx = ev[ev.code.str.startswith("DX//")].copy(); dx["icd"] = dx.code.str.replace("DX//ICD10//", "", regex=False)
lab = ev[~ev.code.str.startswith("DX//")]
out = {}
for f in sorted(glob.glob(f"{D}/labels/*.parquet")):
    t = f.split("/")[-1][:-8]
    l = pd.read_parquet(f).rename(columns={"boolean_value": "y"})
    l = l.merge(enc[["encounter_id", "died_in_hospital", "death_time", "is_icu"]], on="encounter_id", how="left")
    l["los_d"] = (l.discharge_time - l.admit_time).dt.total_seconds() / 86400
    l["pt_h"] = (l.prediction_time - l.admit_time).dt.total_seconds() / 3600
    r = {"n": len(l), "n_subj": l.subject_id.nunique(), "prev": round(l.y.mean(), 4),
         "pred_minus_admit_h_median": round(l.pt_h.median(), 1), "min_los_days": round(l.los_d.min(), 2),
         "pred_eq_discharge": round((l.prediction_time == l.discharge_time).mean(), 3),
         "frac_icu": round(l.is_icu.mean(), 3)}
    if t == "mortality":
        r["agree_died_in_hospital"] = round((l.y == l.died_in_hospital).mean(), 4)
        r["died_before_pred"] = int((l.death_time < l.prediction_time).sum())
    if t == "long_los":
        for th in (5, 7, 10, 14):
            r[f"agree_los>{th}d"] = round((l.y == (l.los_d > th)).mean(), 4)
    if t == "readmission":
        e = enc.sort_values(["subject_id", "admit_time"]).copy()
        e["next_admit"] = e.groupby("subject_id").admit_time.shift(-1)
        l2 = l.merge(e[["encounter_id", "next_admit"]], on="encounter_id")
        gap = (l2.next_admit - l2.discharge_time).dt.total_seconds() / 86400
        for th in (30,):
            r[f"agree_next_admit<={th}d"] = round((l2.y == (gap <= th)).mean(), 4)
        r["died_in_hosp_included"] = int(l2.died_in_hospital.sum())
    if t in PH:
        pre = PH[t]
        hit = dx[dx.icd.str.startswith(tuple(pre))][["subject_id", "time"]]
        m = l[["subject_id", "prediction_time", "admit_time", "discharge_time", "y"]].reset_index().merge(hit, on="subject_id", how="left")
        g = m.groupby("index")
        def frac(mask):
            return m.assign(k=mask).groupby("index").k.any()
        before = frac(m.time <= m.prediction_time)
        this_enc = frac((m.time >= m.admit_time) & (m.time <= m.discharge_time + pd.Timedelta(hours=1)))
        within1y = frac((m.time > m.prediction_time) & (m.time <= m.prediction_time + pd.Timedelta(days=365)))
        anyafter = frac(m.time > m.prediction_time)
        y = l.y.values
        r.update({"code_before_pred_any": round(before.mean(), 4),
                  "agree_code_this_encounter": round((this_enc.values == y).mean(), 4),
                  "agree_code_within_1y_after": round((within1y.values == y).mean(), 4),
                  "agree_code_any_after": round((anyafter.values == y).mean(), 4),
                  "pos_with_code_this_enc": round(this_enc.values[y].mean(), 3) if y.any() else None})
    if t in LABS:
        lb = lab[lab.code == LABS[t]][["subject_id", "time", "numeric_value"]]
        m = l[["subject_id", "prediction_time", "discharge_time", "y"]].reset_index().merge(lb, on="subject_id", how="left")
        aft = m[(m.time > m.prediction_time) & (m.time <= m.discharge_time)]
        bef = m[(m.time <= m.prediction_time) & (m.time > m.prediction_time - pd.Timedelta(hours=48))]
        a = aft.groupby("index").numeric_value.agg(["min", "max"]).reindex(l.index)
        b = bef.groupby("index").numeric_value.agg(["min", "max", "last"]).reindex(l.index)
        r["has_lab_after"] = round(a["min"].notna().mean(), 3)
        y = l.y.values
        stat = "max" if t in ("lab_aki", "lab_hyperkalemia") else "min"
        best = None
        vals = a[stat].values
        for th in np.unique(np.nanpercentile(vals, np.linspace(1, 99, 197))):
            pred = (vals >= th) if stat == "max" else (vals <= th)
            acc = np.mean(pred == y)
            if best is None or acc > best[1]:
                best = (float(th), acc)
        r[f"best_threshold_on_{stat}_after_pred"] = [round(best[0], 3), round(best[1], 4)]
        if t == "lab_aki":
            ratio = a["max"].values / b["min"].values
            for k in (1.5,):
                r["agree_ratio>=1.5_vs_48h_baseline"] = round(np.mean((ratio >= k) == y), 4)
            r["agree_rise>=0.3"] = round(np.mean(((a["max"].values - b["min"].values) >= 0.3) == y), 4)
        r["baseline_abnormal_frac"] = round(float(np.nanmean((b["last"].values >= best[0]) if stat == "max" else (b["last"].values <= best[0]))), 3)
    out[t] = r
    print(t, json.dumps(r), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"tasks_{site}.json"), "w"), indent=1)
