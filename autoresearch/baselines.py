"""Supervised count baseline (FEMR): logistic regression on event counts over the full history.

Features: age at the prediction time and the count of every code (harmonised vocabulary, base codes) between the
first event and the prediction time. The probe protocol is the same as for the foundation models.
"""
import numpy as np
import scipy.sparse as sp

from .data import Vocab


def femr_counts(site, subject_ids, pred_days):
    V = Vocab()
    nb = V.n_base
    rows, cols, vals = [], [], []
    for r, (sid, t) in enumerate(zip(subject_ids, pred_days)):
        i = site.row[sid]
        a, b = site.offsets[i], site.offsets[i + 1]
        end = a + int(np.searchsorted(site.days[a:b], t, side="right"))
        base = V.tok2base[np.asarray(site.tokens[a:end], dtype=np.int64)]
        c = np.bincount(base, minlength=nb)
        nz = np.nonzero(c)[0]
        rows += [r] * (len(nz) + 1)
        cols += list(nz) + [nb]
        vals += list(c[nz].astype(np.float32)) + [(t - site.birth[i]) / 365.25]
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(subject_ids), nb + 1), dtype=np.float32)


BASELINES = {"FEMR-LR": (femr_counts, None)}
