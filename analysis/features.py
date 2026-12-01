"""Subject-level EEG metrics and feature sets shared by the modeling notebooks.

Everything here is computed on the clean sample (paper inclusion rule minus ad.QC_EXCLUDE).
"""
from __future__ import annotations

import numpy as np

import aphantasia_data as ad
import models as m

CONDS = ["DO_VIS", "DONT_VIS", "REST", "DO_AUD"]
PAIRS = [("DO_VIS", "REST"), ("DONT_VIS", "REST"), ("DONT_VIS", "DO_VIS"), ("DO_VIS", "DO_AUD")]
PNAME = {("DO_VIS", "REST"): "Do-vis vs Rest", ("DONT_VIS", "REST"): "Don't-vis vs Rest",
         ("DONT_VIS", "DO_VIS"): "Don't-vis vs Do-vis", ("DO_VIS", "DO_AUD"): "Do-vis vs Do-aud"}
CNAME = {("DO_VIS", "REST"): "Do−Rest", ("DONT_VIS", "REST"): "Don't−Rest",
         ("DONT_VIS", "DO_VIS"): "Don't−Do", ("DO_VIS", "DO_AUD"): "Vis−Aud"}
# Clusters reported by the paper (selected by the authors on this same sample -> not independent).
PAPER_BANDS = {"Don't−Do 11.3–14.3 Hz": (11.33, 14.33), "Don't−Do 20.7–22 Hz": (20.67, 22),
               "Don't−Do 34–36.7 Hz": (34, 36.67)}


class Data:
    """Per-subject trial data for the clean sample."""

    def __init__(self):
        self.Q = ad.load_questionnaires()
        self.SUBJ = [p for p in ad.included_subjects() if p not in ad.QC_EXCLUDE]
        self.vviq = np.array([self.Q[p]["VVIQ"] for p in self.SUBJ])
        self.S = {p: {c: np.log10(ad.load_spectra(p, c)) for c in CONDS} for p in self.SUBJ}
        self.BR = {p: {c: m.band_region_features(self.S[p][c]) for c in CONDS} for p in self.SUBJ}
        self.GB = {p: {c: m.global_band_features(self.S[p][c]) for c in CONDS} for p in self.SUBJ}
        self.EO = {p: {c: m.eog_features(ad.load_eog_aligned(p, c)) for c in CONDS} for p in self.SUBJ}


def subject_metrics(D: Data, p: int, sel=slice(None)) -> dict:
    """24 metrics: 4 contrasts x 5 bands of global log-power difference + 4 within-subject decoding accuracies."""
    out = {}
    for a, b in PAIRS:
        d = D.GB[p][a][sel].mean(0) - D.GB[p][b][sel].mean(0)
        for k, band in enumerate(m.BAND_NAMES):
            out[f"Δ {CNAME[(a, b)]} | {band}"] = d[k]
    for a, b in PAIRS:
        X = np.concatenate([D.S[p][a][sel], D.S[p][b][sel]]).reshape(-1, 64 * 106)
        y = np.r_[np.ones(len(D.S[p][a][sel]), bool), np.zeros(len(D.S[p][b][sel]), bool)]
        out[f"decode {PNAME[(a, b)]}"] = m.loo_nc(X, y)
    return out


def metric_table(D: Data):
    """Returns (names, values (n, 24), split-half reliabilities (24,))."""
    rows = [subject_metrics(D, p) for p in D.SUBJ]
    odd = [subject_metrics(D, p, slice(0, None, 2)) for p in D.SUBJ]
    even = [subject_metrics(D, p, slice(1, None, 2)) for p in D.SUBJ]
    names = list(rows[0])
    vals = np.array([[r[k] for k in names] for r in rows])
    rel = np.array([m.spearman_brown(np.corrcoef([o[k] for o in odd], [e[k] for e in even])[0, 1]) for k in names])
    return names, vals, rel


def band_diff(D: Data, p: int, lo: float, hi: float, sel=slice(None)) -> float:
    mk = (m.F >= lo - 1e-6) & (m.F <= hi + 1e-6)
    return D.S[p]["DONT_VIS"][sel].mean((0, 1))[mk].mean() - D.S[p]["DO_VIS"][sel].mean((0, 1))[mk].mean()


def paper_band_table(D: Data) -> np.ndarray:
    return np.array([[band_diff(D, p, lo, hi) for lo, hi in PAPER_BANDS.values()] for p in D.SUBJ])


def feature_sets(D: Data, metric_vals: np.ndarray) -> dict:
    """Subject-level feature matrices (one row per subject in D.SUBJ)."""
    def contrast_br(p, a, b):
        return D.BR[p][a].mean(0) - D.BR[p][b].mean(0)
    return {
        "A contrasts band×region (100)": np.stack([np.concatenate([contrast_br(p, a, b) for a, b in PAIRS]) for p in D.SUBJ]),
        "B contrasts global (20)": metric_vals[:, :20],
        "C decoding accuracies (4)": metric_vals[:, 20:24],
        "D paper bands Don't−Do (3)": paper_band_table(D),
        "E absolute Do-vis power (25)": np.stack([D.BR[p]["DO_VIS"].mean(0) for p in D.SUBJ]),
        "F EOG only (24)": np.stack([np.concatenate([D.EO[p][c].mean(0) for c in ["DO_VIS", "DONT_VIS", "REST"]]) for p in D.SUBJ]),
    }


def transfer_aucs(D: Data, train_pool: list[int] | None = None, alpha: float = 10.0) -> dict:
    """Leave-one-subject-out transfer of a trial-level classifier, per pair, for raw EEG and EEG | EOG features.

    Each held-out subject is scored by a model trained on train_pool minus that subject
    (default: everyone else, which is group-neutral). Returns {(variant, pair): aucs (n,)}.
    """
    pool = D.SUBJ if train_pool is None else train_pool
    out = {}
    for variant in ("EEG", "EEG | EOG"):
        for a, b in PAIRS:
            data = {}
            for p in D.SUBJ:
                X = np.concatenate([D.BR[p][a], D.BR[p][b]])
                y = np.r_[np.ones(len(D.BR[p][a]), bool), np.zeros(len(D.BR[p][b]), bool)]
                if variant != "EEG":
                    X = m.residualize(X, np.concatenate([D.EO[p][a], D.EO[p][b]]))
                data[p] = (X - X.mean(0), y)
            aucs = np.zeros(len(D.SUBJ))
            for i, p in enumerate(D.SUBJ):
                train = [q for q in pool if q != p]
                f = m.ridge_classifier_fit(np.concatenate([data[q][0] for q in train]),
                                           np.concatenate([data[q][1] for q in train]), alpha)
                aucs[i] = m.auc(f(data[p][0]), data[p][1])
            out[(variant, (a, b))] = aucs
    return out
