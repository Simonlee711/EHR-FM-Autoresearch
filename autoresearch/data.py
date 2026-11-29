"""FIXED data access: pretraining window sampler + prediction-time window builder.

A *window* is always `[gender_tok] + up to (L-1) consecutive events` of one subject.
Every batch is a dict of tensors:
    tokens  [B,L] long   (0 = PAD, right padded)
    valid   [B,L] bool
    age     [B,L] float  age in years at each token
    dt      [B,L] float  hours since previous token (0 at the first event)
    t       [B,L] float  days since the window's first event (useful for temporal objectives)
plus whatever the objective's `sample_extra` returns (stacked numpy -> tensors).
"""
import json, os, queue, threading
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
DATA = os.environ.get("EHR_DATA", os.path.join(ROOT, "data"))  # MEDS extracts: <EHR_DATA>/<site>/{data,labels,metadata}
CONTEXT_LEN = 512  # FIXED


class Vocab:
    def __init__(self):
        v = json.load(open(os.path.join(CACHE, "vocab.json")))
        self.tokens = v["tokens"]
        self.size = len(self.tokens)
        self.id = {t: i for i, t in enumerate(self.tokens)}
        self.base_names = v["base_names"]
        self.n_base = len(self.base_names)
        self.tok2base = np.asarray(v["tok2base"], dtype=np.int64)
        self.is_meas_value = np.asarray(v["is_meas_value"], dtype=bool)
        self.value_bin = np.asarray(v["value_bin"], dtype=np.int64)
        self.nbins = v["nbins"]
        self.PAD, self.MASK, self.UNK = 0, 1, 2
        self.n_special = 6  # PAD, MASK, UNK, 3 gender tokens


class Site:
    """Memory-mapped tokenised site."""

    def __init__(self, site="mimic"):
        d = os.path.join(CACHE, site)
        self.name = site
        self.tokens = np.load(os.path.join(d, "tokens.npy"), mmap_mode="r")
        self.days = np.load(os.path.join(d, "days.npy"), mmap_mode="r")
        self.offsets = np.load(os.path.join(d, "offsets.npy"))
        s = pd.read_parquet(os.path.join(d, "subjects.parquet"))
        self.subject_ids = s.subject_id.values
        self.split = s.split.values
        self.birth = s.birth_day.values
        self.gender = s.gender_tok.values.astype(np.int64)
        self.row = {sid: i for i, sid in enumerate(self.subject_ids)}
        self.lengths = np.diff(self.offsets)

    def subject(self, i):
        a, b = self.offsets[i], self.offsets[i + 1]
        return np.asarray(self.tokens[a:b], dtype=np.int64), np.asarray(self.days[a:b])


def make_window(site: Site, i: int, start: int, end: int, L: int = CONTEXT_LEN):
    """Events [start, end) of subject i (local indices) -> one window (numpy dict, length L)."""
    a = site.offsets[i]
    tok = np.asarray(site.tokens[a + start:a + end], dtype=np.int64)
    day = np.asarray(site.days[a + start:a + end], dtype=np.float64)
    n = len(tok) + 1
    out_tok = np.zeros(L, np.int64)
    out_age = np.zeros(L, np.float32)
    out_dt = np.zeros(L, np.float32)
    out_t = np.zeros(L, np.float32)
    out_tok[0] = site.gender[i]
    out_tok[1:n] = tok
    d0 = day[0] if len(day) else 0.0
    days_full = np.concatenate([[d0], day])
    out_age[:n] = (days_full - site.birth[i]) / 365.25
    out_dt[1:n] = np.maximum(np.diff(days_full), 0) * 24.0
    out_t[:n] = days_full - d0
    valid = np.zeros(L, bool)
    valid[:n] = True
    return dict(tokens=out_tok, valid=valid, age=out_age, dt=out_dt, t=out_t), days_full


def to_torch(batch: dict, device):
    import torch
    out = {}
    for k, v in batch.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        if t.dtype == torch.float64:
            t = t.float()
        out[k] = t.to(device, non_blocking=True)
    return out


class PretrainSampler:
    """Uniform-over-windows sampler of length-L windows from `split` subjects, with a
    background thread so CPU-side target construction overlaps GPU compute."""

    def __init__(self, site: Site, batch_size: int, seed: int, split="train", L=CONTEXT_LEN,
                 sample_extra=None, vocab=None, prefetch=6):
        self.site, self.B, self.L = site, batch_size, L
        self.rng = np.random.default_rng(seed)
        self.idx = np.where(site.split == split)[0]
        lens = site.lengths[self.idx].astype(np.float64)
        self.w = np.maximum(lens - (L - 1), 1.0)  # number of distinct windows per subject
        self.w /= self.w.sum()
        self.sample_extra = sample_extra
        self.vocab = vocab
        self.q = queue.Queue(maxsize=prefetch)
        self._stop = False
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _one(self):
        i = self.idx[self.rng.choice(len(self.idx), p=self.w)]
        n = self.site.lengths[i]
        start = int(self.rng.integers(0, max(n - (self.L - 1), 0) + 1))
        end = min(start + self.L - 1, n)
        win, days_full = make_window(self.site, i, start, end, self.L)
        if self.sample_extra is not None:
            tok, day = self.site.subject(i)
            rec = SimpleNamespace(tokens=tok, days=day, start=start, end=end, window=win,
                                  window_days=days_full, vocab=self.vocab, rng=self.rng)
            win.update(self.sample_extra(rec))
        return win

    def make_batch(self):
        items = [self._one() for _ in range(self.B)]
        return {k: np.stack([it[k] for it in items]) for k in items[0]}

    def _loop(self):
        while not self._stop:
            self.q.put(self.make_batch())

    def next(self):
        return self.q.get()

    def close(self):
        self._stop = True
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass


def prediction_windows(site: Site, subject_ids, pred_days, L=CONTEXT_LEN):
    """For each (subject, prediction time) the last L-1 events with time <= prediction time."""
    out = []
    for sid, pd_ in zip(subject_ids, pred_days):
        i = site.row[sid]
        a, b = site.offsets[i], site.offsets[i + 1]
        end = int(np.searchsorted(site.days[a:b], pd_, side="right"))
        start = max(0, end - (L - 1))
        win, _ = make_window(site, i, start, max(end, start), L)
        out.append(win)
    return {k: np.stack([w[k] for w in out]) for k in out[0]}
