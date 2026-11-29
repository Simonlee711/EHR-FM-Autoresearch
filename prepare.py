"""FIXED tokenizer + preprocessing (not editable by the research agent).

Converts a harmonised MEDS site (data/<site>/data/*.parquet) into flat numpy arrays:

    cache/<site>/tokens.npy   int16  [N]   token ids (static tokens removed)
    cache/<site>/days.npy     float64[N]   event time in days since 1970
    cache/<site>/values.npy   float32[N]   raw numeric value (NaN if none) -- baselines only
    cache/<site>/offsets.npy  int64  [S+1] per-subject slice into tokens/days
    cache/<site>/subjects.parquet          subject_id, split, birth_day, gender_tok

Tokenizer (built once from MIMIC train subjects, reused for every site):
  * measurements (LAB//*, VITAL//* in the harmonised vocab) -> `CODE|q0..q9` decile bins
    (edges from MIMIC train), or `CODE|nv` when the value is missing
  * meds  MED//ATC4//B05CB   -> MED//B05C   (ATC level 3, harmonised vocab)
  * dx    DX//ICD10//I4891   -> DX//I48     (3-char ICD10, harmonised vocab)
  * anything else in-domain but out-of-vocab -> UNK_<prefix>
  * GENDER / MEDS_BIRTH are stripped from the stream; gender is stored per subject and
    prepended to every window by the loader, birth is used to compute age.

Usage:  python prepare.py --site mimic [--site eicu ...]
"""
import argparse, glob, json, os, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EHR_DATA", os.path.join(ROOT, "data"))  # MEDS extracts: <EHR_DATA>/<site>/{data,labels,metadata}
CACHE = os.path.join(ROOT, "cache")
VOCAB_PATH = os.path.join(CACHE, "vocab.json")
NBINS = 10
EVENT_CODES = ["MEDS_DEATH", "HOSPITAL_ADMISSION", "HOSPITAL_DISCHARGE", "ICU_ADMISSION"]
SPECIALS = ["[PAD]", "[MASK]", "[UNK]", "GENDER//F", "GENDER//M", "GENDER//UNK"]
UNKS = ["UNK//DX", "UNK//MED", "UNK//LAB", "UNK//VITAL"]


def base_code(code: str) -> str:
    """Raw harmonised code -> vocabulary base code (before value binning)."""
    if code.startswith("DX//ICD10//"):
        return "DX//" + code[len("DX//ICD10//"):][:3]
    if code.startswith("MED//ATC4//"):
        return "MED//" + code[len("MED//ATC4//"):][:4]
    return code


def build_vocab():
    fv = json.load(open(os.path.join(DATA, "_vocab", "feature_vocab.json")))
    meas, med, dx = fv["meas"], fv["med"], fv["dx"]
    # decile edges from MIMIC train subjects
    subj = pd.read_parquet(os.path.join(DATA, "mimic/metadata/subjects.parquet"))
    train_ids = set(subj.subject_id[subj.split == "train"])
    vals = {m: [] for m in meas}
    for f in sorted(glob.glob(os.path.join(DATA, "mimic/data/*.parquet")))[:4]:
        d = pd.read_parquet(f, columns=["subject_id", "code", "numeric_value"])
        d = d[d.code.isin(meas) & d.numeric_value.notna() & d.subject_id.isin(train_ids)]
        for m, g in d.groupby("code"):
            v = g.numeric_value.values
            if len(v) > 200000:
                v = np.random.default_rng(0).choice(v, 200000, replace=False)
            vals[m].append(v)
    edges = {}
    for m in meas:
        v = np.concatenate(vals[m]) if vals[m] else np.zeros(0)
        e = np.quantile(v, np.linspace(0, 1, NBINS + 1)[1:-1]).tolist() if len(v) > 100 else []
        edges[m] = e
    tokens = list(SPECIALS) + EVENT_CODES + UNKS
    for m in meas:
        tokens += [f"{m}|nv"] + [f"{m}|q{i}" for i in range(NBINS)]
    tokens += med + dx
    # base-code grouping (value bins collapse onto their measurement code)
    def tok_base(t):
        return t.split("|")[0]
    bases = []
    for t in tokens:
        b = tok_base(t)
        if b not in bases:
            bases.append(b)
    vocab = {
        "tokens": tokens,
        "base_names": bases,
        "tok2base": [bases.index(tok_base(t)) for t in tokens],
        "meas": meas, "med": med, "dx": dx,
        "edges": edges, "nbins": NBINS,
        "is_meas_value": [1 if "|q" in t else 0 for t in tokens],
        "value_bin": [int(t.split("|q")[1]) if "|q" in t else -1 for t in tokens],
    }
    os.makedirs(CACHE, exist_ok=True)
    json.dump(vocab, open(VOCAB_PATH, "w"))
    print(f"vocab: {len(tokens)} tokens, {len(bases)} base codes")
    return vocab


def load_vocab():
    return json.load(open(VOCAB_PATH)) if os.path.exists(VOCAB_PATH) else build_vocab()


def tokenize_site(site: str, vocab):
    t0 = time.time()
    tok_id = {t: i for i, t in enumerate(vocab["tokens"])}
    meas = set(vocab["meas"])
    edges = {m: np.asarray(e, dtype=np.float64) for m, e in vocab["edges"].items()}
    out = os.path.join(CACHE, site)
    os.makedirs(out, exist_ok=True)

    # subjects / splits
    meta = os.path.join(DATA, site, "metadata")
    subj = pd.read_parquet(os.path.join(meta, "subjects.parquet"))
    if "split" not in subj.columns:
        sp_path = os.path.join(meta, "subject_splits.parquet")
        subj = subj.merge(pd.read_parquet(sp_path), on="subject_id", how="left") if os.path.exists(sp_path) else subj.assign(split="held_out")
    subj["split"] = subj["split"].fillna("held_out")

    files = sorted(glob.glob(os.path.join(DATA, site, "data", "*.parquet")))
    frames = []
    for f in files:
        d = pq.read_table(f, columns=["subject_id", "time", "code", "numeric_value"]).to_pandas()
        codes, uniq = pd.factorize(d.code)
        # map each unique raw code -> (base string, is_meas)
        ub = [base_code(c) for c in uniq]
        tid = np.full(len(uniq), tok_id["[UNK]"], dtype=np.int32)
        is_meas = np.zeros(len(uniq), dtype=bool)
        drop = np.zeros(len(uniq), dtype=bool)
        for j, (c, b) in enumerate(zip(uniq, ub)):
            if c.startswith("GENDER//") or c == "MEDS_BIRTH":
                drop[j] = True
            elif b in meas:
                is_meas[j] = True
            elif b in tok_id:
                tid[j] = tok_id[b]
            else:
                pre = c.split("//")[0]
                tid[j] = tok_id.get(f"UNK//{pre}", tok_id["[UNK]"])
        keep = ~drop[codes]
        d, codes = d[keep], codes[keep]
        tok = tid[codes].copy()
        mrows = is_meas[codes]
        if mrows.any():
            vals = d.numeric_value.values
            mcodes = codes[mrows]
            mv = vals[mrows]
            mt = np.empty(len(mcodes), dtype=np.int32)
            for j in np.unique(mcodes):
                sel = mcodes == j
                b = ub[j]
                v = mv[sel]
                bins = np.searchsorted(edges[b], v, side="right") if len(edges[b]) else np.zeros(len(v), int)
                ids = np.array([tok_id[f"{b}|q{k}"] for k in range(vocab["nbins"])], dtype=np.int32)[np.minimum(bins, vocab["nbins"] - 1)]
                ids[np.isnan(v)] = tok_id[f"{b}|nv"]
                mt[sel] = ids
            tok[mrows] = mt
        days = d.time.values.astype("datetime64[us]").astype(np.int64) / 86_400_000_000.0
        frames.append(pd.DataFrame({"subject_id": d.subject_id.values, "days": days, "tok": tok.astype(np.int16),
                                   "val": d.numeric_value.values.astype(np.float32)}))
        print(f"  {site}: {os.path.basename(f)} {len(d):,} events", flush=True)
    ev = pd.concat(frames, ignore_index=True)
    ev = ev.sort_values(["subject_id", "days"], kind="stable").reset_index(drop=True)
    ev = ev[ev.subject_id.isin(subj.subject_id)]

    sids, starts = np.unique(ev.subject_id.values, return_index=True)
    offsets = np.append(starts, len(ev)).astype(np.int64)
    subj = subj.set_index("subject_id").loc[sids].reset_index()
    birth = subj.birth_time.values.astype("datetime64[us]").astype(np.int64) / 86_400_000_000.0
    first = ev.days.values[starts]
    birth = np.where(np.isnan(birth), first - 365.25 * 60, birth)  # unknown birth -> assume age 60
    gtok = subj.sex.map({"F": tok_id["GENDER//F"], "M": tok_id["GENDER//M"]}).fillna(tok_id["GENDER//UNK"]).astype(np.int16)
    np.save(os.path.join(out, "tokens.npy"), ev.tok.values.astype(np.int16))
    np.save(os.path.join(out, "days.npy"), ev.days.values.astype(np.float64))
    np.save(os.path.join(out, "offsets.npy"), offsets)
    np.save(os.path.join(out, "values.npy"), ev.val.values.astype(np.float32))  # raw value (NaN if none), for tabular baselines only
    pd.DataFrame({"subject_id": sids, "split": subj.split.values, "birth_day": birth, "gender_tok": gtok.values}).to_parquet(os.path.join(out, "subjects.parquet"))
    unk = np.isin(ev.tok.values, [tok_id[u] for u in UNKS + ["[UNK]"]]).mean()
    print(f"{site}: {len(sids):,} subjects, {len(ev):,} tokens, unk-rate {unk:.3f}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", action="append", default=None)
    ap.add_argument("--rebuild-vocab", action="store_true")
    a = ap.parse_args()
    vocab = build_vocab() if a.rebuild_vocab else load_vocab()
    for s in a.site or ["mimic"]:
        tokenize_site(s, vocab)
