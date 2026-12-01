"""Loaders for the Arnold et al. (2025) "pink elephant" aphantasia EEG dataset.

Expects the zips to be extracted into <repo>/data/ (git-ignored):
    data/P_Spectra/<COND>/...   (from Spectra.zip)
    data/P_Eye_Muscles/<COND>/  (from Trial_EOG_Data.zip)
    data/Qs/                    (from Questionnaire_Data.zip)

See CLAUDE.md for the dataset's pitfalls; the loaders below handle them:
- .mat files are v7.3 (HDF5); h5py returns dimensions reversed vs MATLAB.
- Spectra frequency axis is not stored: it is 5:1/3:40 Hz (106 bins).
- Some trials / whole files are NaN; P19 VIS files collapse to 2-D.
- EOG files carry stale trials from the previously processed subject:
  only the first N trials are valid, N = Spectra trial count (same subject/condition).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FREQS = np.linspace(5, 40, 106)  # Hz, 1/3-Hz steps

# Biosemi 64 order as stored in the .gdf headers (channels 2-65).
CHANNELS = [
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1", "C1",
    "C3", "C5", "T7", "TP7", "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7", "P9",
    "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz", "Fpz", "Fp2", "AF8", "AF4",
    "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6", "FC4", "FC2", "FCz", "Cz",
    "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2", "P2", "P4", "P6", "P8",
    "P10", "PO8", "PO4", "O2",
]

# Frequency bands used in the paper's band-wise decoding.
BANDS = {
    "theta": (5, 7),
    "low alpha": (8, 9),
    "high alpha": (10, 12),
    "beta": (13, 30),
    "low gamma": (31, 40),
}

# condition -> (spectra folder, spectra file tag, EOG file tag)
CONDITIONS = {
    "DO_VIS": ("DO_VIS", "DO_Visual", "VIS_DO"),
    "DONT_VIS": ("DONT_VIS", "DONT_Visual", "VIS_DONT"),
    "DO_AUD": ("DO_AUD", "DO_Audio", "AUD_DO"),
    "DONT_AUD": ("DONT_AUD", "DONT_Audio", "AUD_DONT"),
    "REST": ("REST", "REST", "REST"),
}


def _read_first_var(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        key = next(k for k in f.keys() if not k.startswith("#"))
        return f[key][()]


def band_mask(band: str | tuple[float, float]) -> np.ndarray:
    lo, hi = BANDS[band] if isinstance(band, str) else band
    return (FREQS >= lo - 1e-6) & (FREQS <= hi + 1e-6)


def load_spectra(pid: int, cond: str, return_mask: bool = False):
    """Power spectra, shape (trials, 64 channels, 106 freqs), linear power.

    All-NaN files return an empty (0, 64, 106) array; NaN trials are dropped.
    With return_mask=True also returns the boolean keep-mask over the file's trials,
    needed to align EOG trials (see load_eog_aligned).
    """
    folder, tag, _ = CONDITIONS[cond]
    a = _read_first_var(DATA_DIR / "P_Spectra" / folder / f"{pid}_{tag}_Spectra.mat")
    if a.ndim == 2:  # single trial: h5py (106, 64)
        a = a[None]
    a = np.transpose(a, (0, 2, 1))  # (trials, chan, freq)
    keep = ~np.isnan(a).any(axis=(1, 2))
    return (a[keep], keep) if return_mask else a[keep]


def load_eog_aligned(pid: int, cond: str) -> np.ndarray | None:
    """EOG trials aligned 1:1 with load_spectra(pid, cond): (trials, 2, 6144), or None if no EOG file."""
    _, keep = load_spectra(pid, cond, return_mask=True)
    e = load_eog(pid, cond, len(keep))
    return None if e is None else e[keep]


def load_eog(pid: int, cond: str, n_valid: int) -> np.ndarray | None:
    """EOG, shape (n_valid, 2, 6144) at 2048 Hz, truncated to the valid trials.

    Returns None if the subject has no EOG file. `n_valid` should be the
    Spectra trial count for the same subject/condition (see module docstring).
    """
    folder, _, tag = CONDITIONS[cond]
    path = DATA_DIR / "P_Eye_Muscles" / folder / f"{pid}_{tag}_Eyes.mat"
    if not path.exists():
        return None
    a = _read_first_var(path)  # h5py: (trials, 2, 6144)
    return a[:n_valid]


def load_questionnaires() -> dict[int, dict[str, float]]:
    """pid -> {VVIQ, CAIS, AQ, age, gender}. gender: 'F' (Identity=1) / 'M' (Identity=2), inferred."""
    out = {}
    for p in sorted((DATA_DIR / "Qs").glob("P*_BEH_DATA.mat")):
        pid = int(p.name[1:].split("_")[0])
        with h5py.File(p, "r") as f:
            b = f["BEH_DATA"]
            g = lambda k: float(b[k][()].item())
            out[pid] = {
                "VVIQ": g("VVIQ_II_score"),
                "CAIS": g("CAIS_score"),
                "AQ": g("AQ_Score"),
                "age": g("Age"),
                "gender": "M" if g("Identity") == 2 else "F",
            }
    return out


def trial_counts(conds=tuple(CONDITIONS)) -> dict[int, dict[str, int]]:
    counts = {}
    for pid in range(1, 49):
        counts[pid] = {c: len(load_spectra(pid, c)) for c in conds}
    return counts


def included_subjects(min_trials: int = 10, require_questionnaire: bool = True) -> list[int]:
    """Paper's rule: >= min_trials in every one of the 5 conditions."""
    counts = trial_counts()
    q = load_questionnaires() if require_questionnaire else None
    return [
        pid for pid, c in counts.items()
        if min(c.values()) >= min_trials and (q is None or pid in q)
    ]


# Recordings with a huge common-mode signal in the raw gdf (comb-like or ~300x-low Spectra);
# exactly the subjects without EOG files. Found by the QC rule in 01_visual_do_dont_eda.ipynb §1.3.
QC_EXCLUDE = (3, 18, 22, 30, 39, 46)

RAW_ZIPS = [(1, 15, "EEG_Trial_Data_Ps_1-15.zip"), (16, 30, "EEG_Trial_Data_Ps_16-30.zip"),
            (31, 48, "EEG_Trial_Data_Ps_31-48.zip")]
EOG_EX = ("EX3", "EX5")  # the two connected external electrodes (above/below right eye); other EX are floating


def load_raw_trial(pid: int, trial: int) -> tuple[np.ndarray, list[str]]:
    """One raw trial straight from the EEG zip: (samples, 74) in µV at 2048 Hz, plus channel labels.

    Data are on the Biosemi CMS reference (no re-referencing). STATUS is constant (no triggers).
    """
    import struct
    import zipfile

    zname = next(z for lo, hi, z in RAW_ZIPS if lo <= pid <= hi)
    with zipfile.ZipFile(DATA_DIR.parent / zname) as zf:
        d = zf.read(f"{pid}/{pid}_Test_T{trial}.gdf")
    ns = struct.unpack("<H", d[252:254])[0]
    hlen = struct.unpack("<H", d[184:186])[0] * 256
    nrec = struct.unpack("<q", d[236:244])[0]
    V = 256
    labels = [d[V + 16 * i:V + 16 * (i + 1)].decode("latin1").strip("\x00 ") for i in range(ns)]
    f8 = lambda off: np.frombuffer(d[V + off * ns:V + (off + 8) * ns], "<f8")
    pmin, pmax, dmin, dmax = f8(104), f8(112), f8(120), f8(128)
    gdftyp = set(np.frombuffer(d[V + 220 * ns:V + 224 * ns], "<u4").tolist())
    assert gdftyp == {5}, f"expected int32 samples, got GDF types {gdftyp}"
    a = np.frombuffer(d[hlen:hlen + 4 * ns * nrec], "<i4").reshape(nrec, ns).astype(float)
    return (a - dmin) / (dmax - dmin) * (pmax - pmin) + pmin, labels


def electrode_xy(labels=CHANNELS) -> np.ndarray:
    """Approximate 2-D scalp positions (azimuthal equidistant, nose up, radius 1 = 90 deg from Cz).

    Built from the 10-10 naming scheme; good enough for topographic plots.
    """
    row_pos = {"FP": 10, "AF": 20, "F": 30, "FC": 40, "FT": 40, "C": 50, "T": 50,
               "CP": 60, "TP": 60, "P": 70, "PO": 80, "O": 90, "I": 100}
    ring_az = {"FP": 18, "AF": 36, "F": 54, "FC": 72, "FT": 72, "C": 90, "T": 90,
               "CP": 108, "TP": 108, "P": 126, "PO": 144, "O": 162, "I": 180}

    def polar(theta_deg, az_deg):
        r = theta_deg / 90
        return np.array([r * np.sin(np.radians(az_deg)), r * np.cos(np.radians(az_deg))])

    xy = []
    for lab in labels:
        u = lab.upper()
        row = u.rstrip("0123456789Z")
        suffix = u[len(row):]
        frac = row_pos[row]
        mid = polar(abs(frac - 50) / 100 * 180, 0 if frac < 50 else 180)
        if suffix == "Z":
            if row == "I":
                mid = polar(90, 180)
            xy.append(mid)
            continue
        n = int(suffix)
        k = (n + 1) // 2
        if row in ("FP", "O", "FT", "T", "TP"):
            f = 1.0
        elif row in ("AF", "PO"):
            f = {2: 0.5, 4: 1.0}[k]  # AF3/PO3 halfway, AF7/PO7 on the outer ring
        else:
            f = k / 4  # 1,3,5,7 -> .25,.5,.75,1 ; 9 -> 1.25
        edge = polar(72, ring_az[row])
        p = mid + f * (edge - mid)
        if n % 2 == 1:
            p = p * np.array([-1, 1])
        xy.append(p)
    return np.array(xy)
