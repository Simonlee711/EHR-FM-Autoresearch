"""Extended clinical task suite (utility analysis; never used for search or selection).

Built on the FoMoH mortality cohort of each site (one row per ICU stay with LOS >= 48 h,
prediction time t_p = admission + 48 h, same train / held_out split), with the same three rule
types the released FoMoH labels follow (Methods, Tasks and evaluation):

  dx_*   phenotype: an ICD-10 code in the group is recorded during the index stay;
         rows whose patient has the code before t_p (this or an earlier stay) are dropped.
  rx_*   treatment start: an ATC-4 drug class is first given in (t_p, discharge];
         rows where the class was already given in [admission, t_p] are dropped.
  lb_*   lab abnormality: the extreme value in (t_p, discharge] crosses the threshold;
         rows already abnormal in [admission, t_p] are dropped.

    python extended_tasks.py            -> data/<site>/labels_ext/<task>.parquet + results/utility/ext_tasks.tsv
"""
import glob, os, sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EHR_DATA", os.path.join(ROOT, "data"))  # MEDS extracts: <EHR_DATA>/<site>/{data,labels,metadata}
OUT = os.path.join(ROOT, "results", "utility")
SITES = ["mimic", "eicu", "nwicu"]

# ICD-10 prefixes (harmonised codes have no dot: DX//ICD10//I4891)
DX = {
    # common / acute
    "dx_sepsis": ["A40", "A41"], "dx_septic_shock": ["R6521"], "dx_heart_failure": ["I50"],
    "dx_afib": ["I48"], "dx_ckd": ["N18"], "dx_copd": ["J44"], "dx_pneumonia": [f"J{i}" for i in range(12, 19)],
    "dx_resp_failure": ["J96"], "dx_ards": ["J80"], "dx_delirium": ["F05"], "dx_pe": ["I26"],
    "dx_dvt": ["I824"], "dx_gi_bleed": ["K920", "K921", "K922"], "dx_cirrhosis": ["K74"],
    "dx_pancreatitis": ["K85"], "dx_cdiff": ["A047"], "dx_cardiac_arrest": ["I46"], "dx_shock": ["R57"],
    "dx_depression": ["F32", "F33"], "dx_dementia": ["F01", "F02", "F03", "G30"], "dx_obesity": ["E66"],
    "dx_hypothyroid": ["E03"], "dx_pressure_ulcer": ["L89"], "dx_uti": ["N390"], "dx_aki_coded": ["N17"],
    "dx_encephalopathy": ["G934", "G92"], "dx_malnutrition": ["E40", "E41", "E42", "E43", "E44", "E46"],
    # cancers
    "dx_lung_cancer": ["C34"], "dx_colorectal_cancer": ["C18", "C19", "C20"], "dx_breast_cancer": ["C50"],
    "dx_lymphoma": ["C81", "C82", "C83", "C84", "C85"], "dx_leukemia": ["C91", "C92", "C93", "C94", "C95"],
    "dx_myeloma": ["C900"], "dx_liver_cancer": ["C22"], "dx_brain_cancer": ["C71"], "dx_metastases": ["C77", "C78", "C79"],
    # rare
    "dx_myasthenia": ["G700"], "dx_gbs": ["G610"], "dx_ttp": ["M311"], "dx_hlh": ["D761"], "dx_sarcoidosis": ["D86"],
    "dx_endocarditis": ["I33", "I38", "I39"], "dx_nec_fasciitis": ["M726"], "dx_rhabdo": ["M6282"],
    "dx_tb": ["A15", "A16", "A17", "A18", "A19"], "dx_hiv": ["B20"], "dx_cushing": ["E24"],
    "dx_adrenal_insuff": ["E271", "E272", "E274"], "dx_aortic_dissection": ["I710"], "dx_tamponade": ["I314"],
    "dx_als": ["G1221"], "dx_myocarditis": ["I40"], "dx_takotsubo": ["I5181"], "dx_dka": ["E101", "E111"],
    "dx_status_epilepticus": ["G41"], "dx_meningitis": ["G00", "G01", "G02", "G03"], "dx_encephalitis": ["G04", "G05"],
    "dx_cardiomyopathy": ["I42"], "dx_autoimmune_hep": ["K754"], "dx_pbc": ["K743"], "dx_sickle_cell": ["D57"],
    "dx_ms": ["G35"], "dx_parkinson": ["G20"], "dx_vasculitis": ["M30", "M31"], "dx_dic": ["D65"],
    "dx_hit": ["D7582"], "dx_aplastic_anemia": ["D60", "D61"], "dx_spinal_cord_inj": ["S14", "S24", "S34"],
    "dx_nms": ["G210"], "dx_osteomyelitis": ["M86"], "dx_lupus_nephritis": ["M3214"],
}
# ATC-4 classes (MED//ATC4//C01CA)
RX = {"rx_vasopressor": ["C01CA"], "rx_carbapenem": ["J01DH"], "rx_heparin": ["B01AB"], "rx_doac": ["B01AF", "B01AE"],
      "rx_insulin": ["A10AB", "A10AC", "A10AD", "A10AE"], "rx_antipsychotic": ["N05AH", "N05AX", "N05AD"],
      "rx_loop_diuretic": ["C03CA"], "rx_steroid": ["H02AB"], "rx_antifungal": ["J02AC", "J02AX"],
      "rx_amiodarone": ["C01BD"], "rx_vancomycin": ["J01XA"], "rx_antiepileptic": ["N03AX", "N03AG", "N03AB"]}
# (lab, direction, threshold) on the harmonised units
LB = {"lb_lactate": ("LACTATE", ">", 4.0), "lb_hyperbili": ("BILI_TOTAL", ">", 3.0),
      "lb_shock_liver": ("ALT", ">", 1000.0), "lb_coagulopathy": ("INR", ">", 2.0),
      "lb_hypernatremia": ("SODIUM", ">", 150.0), "lb_hypokalemia": ("POTASSIUM", "<", 3.0),
      "lb_acidosis": ("PH", "<", 7.2), "lb_leukocytosis": ("WBC", ">", 20.0), "lb_leukopenia": ("WBC", "<", 2.0),
      "lb_hypoxemia": ("PO2", "<", 60.0), "lb_hypophos": ("PHOSPHATE", "<", 1.0), "lb_ck_high": ("CK", ">", 5000.0),
      "lb_hypoalbumin": ("ALBUMIN", "<", 2.0), "lb_lipase_high": ("LIPASE", ">", 180.0)}


def scan(site, cohort):
    """Events of cohort subjects for the codes the tasks need (filtered in pyarrow to bound memory)."""
    subj = pa_ids = np.unique(cohort.subject_id.values)
    keep_dx = sorted({p for v in DX.values() for p in v})
    keep_rx = sorted({c for v in RX.values() for c in v})
    keep_lb = sorted({v[0] for v in LB.values()})
    parts = []
    import pyarrow as pa
    ids = pa.array(pa_ids)
    for f in sorted(glob.glob(os.path.join(DATA, site, "data", "*.parquet"))):
        t = pq.read_table(f, columns=["subject_id", "time", "code", "numeric_value"])
        t = t.filter(pc.is_in(t["subject_id"], ids))
        code = t["code"]
        m = pc.or_(pc.starts_with(code, "DX//"), pc.or_(pc.starts_with(code, "MED//"), pc.starts_with(code, "LAB//")))
        t = t.filter(m)
        d = t.to_pandas()
        d["kind"] = d.code.str.slice(0, 3)
        d["c"] = d.code.str.split("//").str[-1]
        dx = d[(d.kind == "DX/") & d.c.str.startswith(tuple(keep_dx))]
        rx = d[(d.kind == "MED") & d.c.isin(keep_rx)]
        lb = d[(d.kind == "LAB") & d.c.isin(keep_lb)]
        parts.append(pd.concat([dx, rx, lb])[["subject_id", "time", "kind", "c", "numeric_value"]])
        del t, d
    return pd.concat(parts, ignore_index=True)


def build(site):
    coh = pd.read_parquet(os.path.join(DATA, site, "labels", "mortality.parquet"))
    coh = coh.drop(columns=["boolean_value"]).reset_index(drop=True)
    coh["row"] = np.arange(len(coh))
    ev = scan(site, coh)
    # keep only abnormal lab values (any rule on that lab) before the stay join, to bound memory
    lab = ev.kind == "LAB"
    ab = np.zeros(len(ev), bool)
    for name, op, thr in LB.values():
        m = lab & (ev.c == name).values
        ab |= (m & ((ev.numeric_value > thr) if op == ">" else (ev.numeric_value < thr))).values
    ev = ev[~lab.values | ab].reset_index(drop=True)
    print(f"[{site}] cohort {len(coh):,} rows, {len(ev):,} task events", flush=True)
    # join events to stays of the same subject (a subject can have several cohort rows)
    j = ev.merge(coh[["row", "subject_id", "prediction_time", "admit_time", "discharge_time"]], on="subject_id")
    before = j.time <= j.prediction_time
    in_stay = (j.time >= j.admit_time) & (j.time <= j.discharge_time)
    after = (j.time > j.prediction_time) & (j.time <= j.discharge_time)
    early = (j.time >= j.admit_time) & before
    out_dir = os.path.join(DATA, site, "labels_ext"); os.makedirs(out_dir, exist_ok=True)
    stats = []

    def write(task, pos_rows, drop_rows, group, rule):
        l = coh[~coh.row.isin(drop_rows)].copy()
        l["boolean_value"] = l.row.isin(pos_rows)
        l = l.drop(columns=["row"])
        l.to_parquet(os.path.join(out_dir, f"{task}.parquet"), index=False)
        te = l[l.split == "held_out"]
        stats.append(dict(site=site, task=task, group=group, rule=rule, n_test=len(te),
                          pos_test=int(te.boolean_value.sum()), prev_test=te.boolean_value.mean(),
                          pos_train=int(l[l.split == "train"].boolean_value.sum())))

    dxj = j[j.kind == "DX/"]
    for task, pre in DX.items():
        h = dxj[dxj.c.str.startswith(tuple(pre))]
        write(task, h[in_stay[h.index]].row.unique(), h[(h.time < h.prediction_time)].row.unique(),
              "diagnosis", "ICD-10 " + ", ".join(pre))
    rxj = j[j.kind == "MED"]
    for task, cl in RX.items():
        h = rxj[rxj.c.isin(cl)]
        write(task, h[after[h.index]].row.unique(), h[early[h.index]].row.unique(), "treatment", "ATC " + ", ".join(cl))
    lbj = j[j.kind == "LAB"]
    for task, (lab, op, thr) in LB.items():
        h = lbj[(lbj.c == lab)]
        ab = h.numeric_value > thr if op == ">" else h.numeric_value < thr
        h = h[ab]
        write(task, h[after[h.index]].row.unique(), h[early[h.index]].row.unique(), "lab", f"{lab} {op} {thr:g}")
    return pd.DataFrame(stats)


def main(sites=SITES):
    os.makedirs(OUT, exist_ok=True)
    st = pd.concat([build(s) for s in sites], ignore_index=True)
    st.to_csv(os.path.join(OUT, "ext_tasks.tsv"), sep="\t", index=False)
    piv = st.pivot_table(index=["group", "task"], columns="site", values="pos_test")
    print(piv.to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or SITES)
