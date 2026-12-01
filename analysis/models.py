"""Modeling utilities for 02_aphantasia_modeling.ipynb (numpy/scipy only; sklearn is broken here).

Conventions
- Spectra are analysed as log10 power. Subject-level metrics are within-subject contrasts
  (condition A - condition B), because absolute power is dominated by between-subject factors.
- Electrode-level topography is unreliable (CMS reference), so features are pooled into
  5 bands x 5 scalp regions.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

import aphantasia_data as ad

F = ad.FREQS
BAND_NAMES = list(ad.BANDS)


# ----------------------------------------------------------------------------- features
def region_of(label: str) -> str:
    u = label.upper()
    if u.startswith(("PO", "O", "I")):
        return "occipital"
    if u.startswith(("FT", "T", "TP")):
        return "temporal"
    if u.startswith(("CP", "P")):
        return "parietal"
    if u.startswith(("FC", "C")):
        return "central"
    return "frontal"  # Fp, AF, F


REGION_NAMES = ["frontal", "central", "temporal", "parietal", "occipital"]
REGION_IDX = {r: np.array([i for i, c in enumerate(ad.CHANNELS) if region_of(c) == r]) for r in REGION_NAMES}
FEATURE_NAMES = [f"{b}|{r}" for b in BAND_NAMES for r in REGION_NAMES]


def band_region_features(spec_log: np.ndarray) -> np.ndarray:
    """(trials, 64, 106) log power -> (trials, 25): band-major, then region."""
    out = []
    for b in BAND_NAMES:
        m = ad.band_mask(b)
        bp = spec_log[:, :, m].mean(2)  # (trials, 64)
        out += [bp[:, REGION_IDX[r]].mean(1) for r in REGION_NAMES]
    return np.stack(out, 1)


def global_band_features(spec_log: np.ndarray) -> np.ndarray:
    """(trials, 64, 106) -> (trials, 5): 64-channel mean log power per band."""
    g = spec_log.mean(1)
    return np.stack([g[:, ad.band_mask(b)].mean(1) for b in BAND_NAMES], 1)


EOG_FEATURE_NAMES = [f"EOG{ch}|{k}" for ch in (1, 2) for k in ("logSD", "1-4Hz", "4-8Hz", "8-13Hz")]


def eog_features(eog: np.ndarray) -> np.ndarray:
    """(trials, 2, 6144) EOG at 2048 Hz -> (trials, 8): per channel log SD + log band power."""
    x = eog - eog.mean(2, keepdims=True)
    f = np.fft.rfftfreq(x.shape[2], 1 / 2048)
    P = np.abs(np.fft.rfft(x * np.hanning(x.shape[2]), axis=2)) ** 2
    feats = []
    for ch in range(2):
        feats.append(np.log10(x[:, ch].std(1)))
        for lo, hi in ((1, 4), (4, 8), (8, 13)):
            feats.append(np.log10(P[:, ch, (f >= lo) & (f < hi)].mean(1)))
    return np.stack(feats, 1)


# ----------------------------------------------------------------------------- decoding
def loo_nc(X: np.ndarray, y: np.ndarray) -> float:
    """Paper's decoder: leave-one-trial-out nearest centroid on summed |residuals|. Returns balanced accuracy.

    X: (trials, features); y: bool labels.
    """
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    S1, S0 = X[y].sum(0), X[~y].sum(0)
    own = np.where(y[:, None], (S1 - X) / (n1 - 1), (S0 - X) / (n0 - 1))
    other = np.where(y[:, None], S0 / n0, S1 / n1)
    correct = np.abs(X - own).sum(1) < np.abs(X - other).sum(1)
    return 0.5 * (correct[y].mean() + correct[~y].mean())


def decode_with_null(X, y, n_perm=200, rng=None):
    """Balanced accuracy, permutation-null mean, and permutation p (one-sided, >=)."""
    rng = rng or np.random.default_rng(0)
    acc = loo_nc(X, y)
    null = np.array([loo_nc(X, rng.permutation(y)) for _ in range(n_perm)])
    return acc, null.mean(), (1 + (null >= acc).sum()) / (n_perm + 1)


def zscore_within(X):
    sd = X.std(0)
    sd[sd == 0] = 1
    return (X - X.mean(0)) / sd


def residualize(Y, Z):
    """Remove the linear contribution of covariates Z (trials, k) from each column of Y (trials, p)."""
    Z1 = np.c_[np.ones(len(Z)), Z]
    beta, *_ = np.linalg.lstsq(Z1, Y, rcond=None)
    return Y - Z1 @ beta


# ----------------------------------------------------------------------------- statistics
def spearman_brown(r):
    return 2 * r / (1 + r)


def crawford_howell(case: float, controls: np.ndarray):
    """Crawford & Howell (1998) single case vs small control sample.

    Returns t, two-tailed p, df, and the estimated % of controls with a lower score.
    """
    c = np.asarray(controls, float)
    n = len(c)
    t = (case - c.mean()) / (c.std(ddof=1) * np.sqrt((n + 1) / n))
    return t, 2 * stats.t.sf(abs(t), n - 1), n - 1, 100 * stats.t.cdf(t, n - 1)


def holm(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(o):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def auc(scores, labels):
    """P(score of a positive > score of a negative), ties = 0.5 (Mann-Whitney)."""
    s, lab = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[lab], s[~lab]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return gt / (len(pos) * len(neg))


def hedges_g(a, b):
    """Standardised mean difference (a - b) with small-sample correction; works column-wise."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(0, ddof=1) + (nb - 1) * b.var(0, ddof=1)) / (na + nb - 2))
    return (a.mean(0) - b.mean(0)) / sp * (1 - 3 / (4 * (na + nb) - 9))


def perm_group_diff(V, low, n_perm=5000, rng=None):
    """Two-sided permutation p for the mean difference low - high, for every column of V at once."""
    rng = rng or np.random.default_rng(0)
    V = np.asarray(V, float)
    low = np.asarray(low, bool)
    n1, n0 = low.sum(), (~low).sum()
    obs = V[low].mean(0) - V[~low].mean(0)
    P = np.array([rng.permutation(low) for _ in range(n_perm)])
    null = (P @ V) / n1 - ((~P) @ V) / n0
    return obs, (1 + (np.abs(null) >= np.abs(obs)).sum(0)) / (n_perm + 1)


def boot_g_ci(a, b, n_boot=4000, rng=None):
    """Percentile bootstrap CI of Hedges g, column-wise, resampling within each group."""
    rng = rng or np.random.default_rng(0)
    a, b = np.asarray(a, float), np.asarray(b, float)
    gs = np.array([hedges_g(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(n_boot)])
    return np.nanpercentile(gs, 2.5, axis=0), np.nanpercentile(gs, 97.5, axis=0)


def fdr_bh(p, q=0.05):
    """Benjamini-Hochberg: returns (significant mask, adjusted q-values)."""
    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    qv = np.empty(n)
    qv[o] = np.minimum(adj, 1)
    return qv < q, qv


def min_detectable_d(n1, n2, alpha=0.05, power=0.8):
    """Two-sample t-test: smallest true d with the given power (normal approximation, df-corrected)."""
    df = n1 + n2 - 2
    return (stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * np.sqrt(1 / n1 + 1 / n2)


def min_detectable_r(n, alpha=0.05, power=0.8):
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return np.tanh(z / np.sqrt(n - 3))


def single_case_critical_sd(n_controls, alpha=0.05):
    """|case - control mean| in control-SD units needed for Crawford-Howell p < alpha."""
    return stats.t.ppf(1 - alpha / 2, n_controls - 1) * np.sqrt((n_controls + 1) / n_controls)


# ----------------------------------------------------------------------------- ridge regression
ALPHAS = np.logspace(-2, 4, 25)


def _ridge_fit(X, y, alphas):
    """Standardise X, centre y, choose alpha by analytic LOO error, return predictor."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Xs = (X - mu) / sd
    ym = y.mean()
    yc = y - ym
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    Uy = U.T @ yc
    best, best_err = None, np.inf
    n = len(y)
    for a in alphas:
        d = s ** 2 / (s ** 2 + a)
        fitted = U @ (d * Uy)
        h = (U ** 2) @ d + 1 / n  # leverage incl. intercept
        err = np.mean(((yc - fitted) / (1 - h)) ** 2)
        if err < best_err:
            best, best_err = a, err
    beta = Vt.T @ ((s / (s ** 2 + best)) * Uy)
    return lambda Xn: ((Xn - mu) / sd) @ beta + ym, best


def ridge_loso(X, y, alphas=ALPHAS):
    """Leave-one-subject-out predictions (one row = one subject), alpha nested inside each fold."""
    n = len(y)
    pred = np.empty(n)
    for i in range(n):
        tr = np.arange(n) != i
        f, _ = _ridge_fit(X[tr], y[tr], alphas)
        pred[i] = f(X[i:i + 1])[0]
    return pred


def stratified_folds(y, k, rng):
    """Folds balanced on y: sort by y (random tie-break) and deal consecutive blocks across folds.

    For binary y this is ordinary stratification; for continuous y it balances the y-distribution,
    which removes most of the negative bias of CV correlations under the null.
    """
    order = np.lexsort((rng.random(len(y)), y))
    fold_of = np.empty(len(y), int)
    for start in range(0, len(y), k):
        block = order[start:start + k]
        fold_of[block] = rng.permutation(k)[:len(block)]
    return [np.where(fold_of == f)[0] for f in range(k)]


def ridge_kfold(X, y, k=5, repeats=20, alphas=ALPHAS, seed=0, stratify=False):
    """Repeated k-fold CV predictions (averaged over repeats); alpha nested inside each fold.

    Preferred over LOSO here: with strong shrinkage LOSO predictions are anti-correlated with y
    under the null (held-out y shifts the training mean), giving null r around -0.5.
    stratify=True balances y across folds (see stratified_folds) and largely removes that bias.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    pred = np.zeros(n)
    for _ in range(repeats):
        folds = stratified_folds(y, k, rng) if stratify else np.array_split(rng.permutation(n), k)
        for te in folds:
            tr = np.setdiff1d(np.arange(n), te)
            f, _ = _ridge_fit(X[tr], y[tr], alphas)
            pred[te] += f(X[te])
    return pred / repeats


def cv_scores(y, pred):
    r = np.corrcoef(y, pred)[0, 1]
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return r, r2


def perm_pipeline(X, y, n_perm=500, rng=None, cv=None):
    """Null distributions of CV r and R^2 by re-running the whole CV pipeline on shuffled y.

    Returns (null_r, null_r2, null_preds) where null_preds[k] are the CV predictions for permutation k
    (used for permutation nulls of AUC on the same predictions).
    """
    rng = rng or np.random.default_rng(0)
    cv = cv or (lambda X_, y_: ridge_kfold(X_, y_, repeats=5))
    nr, nr2, npred = np.empty(n_perm), np.empty(n_perm), []
    for k in range(n_perm):
        yp = rng.permutation(y)
        p = cv(X, yp)
        nr[k], nr2[k] = cv_scores(yp, p)
        npred.append((yp, p))
    return nr, nr2, npred


# ----------------------------------------------------------------------------- cross-subject transfer
def ridge_classifier_fit(X, y, alpha=10.0):
    """Ridge regression on +/-1 labels (equivalent to regularised LDA for two classes)."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Xs = (X - mu) / sd
    t = np.where(y, 1.0, -1.0)
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (t - t.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w
