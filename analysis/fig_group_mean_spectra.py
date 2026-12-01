"""Standalone group-mean spectra: Do imagine vs Don't imagine (visual) vs Rest, mean ± 1 SE across subjects.

Sample = paper inclusion rule minus the QC-flagged recordings (ad.QC_EXCLUDE), N = 34.
The three curves overlap almost completely, so an inset zooms into the alpha peak.

Writes reports/fig_group_mean_spectra.png. Usage: python3 analysis/fig_group_mean_spectra.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import aphantasia_data as ad

OUT = Path(__file__).resolve().parent.parent / "reports" / "fig_group_mean_spectra.png"
F = ad.FREQS
CONDS = {"DO_VIS": ("Do imagine (visual)", "#2a78d6"),
         "DONT_VIS": ("Don't imagine (visual)", "#eb6834"),
         "REST": ("Rest", "#1baf7a")}
C = {"ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "bg": "#fcfcfb"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": C["ink2"],
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": C["ink"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": C["grid"], "grid.linewidth": 0.6, "xtick.color": C["muted"], "ytick.color": C["muted"],
    "legend.frameon": False, "figure.facecolor": C["bg"], "axes.facecolor": C["bg"],
})

subj = [p for p in ad.included_subjects() if p not in ad.QC_EXCLUDE]
n = len(subj)
G = {c: np.stack([np.log10(ad.load_spectra(p, c)).mean((0, 1)) for p in subj]) for c in CONDS}  # (n, 106)

fig, ax = plt.subplots(figsize=(8, 5))
zoom = (F >= 7) & (F <= 15)
ins = ax.inset_axes([0.58, 0.58, 0.40, 0.38])  # upper-right, clear of the descending 1/f curve
for c, (lab, col) in CONDS.items():
    mu, se = G[c].mean(0), G[c].std(0, ddof=1) / np.sqrt(n)
    for a, m in ((ax, slice(None)), (ins, zoom)):
        a.fill_between(F[m], (mu - se)[m], (mu + se)[m], color=col, alpha=0.15, lw=0)
        a.plot(F[m], mu[m], color=col, lw=2 if a is ax else 1.8, label=lab)

ax.set(xlabel="frequency (Hz)", ylabel="log10 power (64-channel mean)", xlim=(5, 40),
       title=f"Group-mean spectra, N = {n} (shading: ±1 SE across subjects)")
ax.legend(loc="lower left", fontsize=9)
ins.set_title("zoom: 7–15 Hz", fontsize=9, color=C["ink2"], weight="normal")
ins.tick_params(labelsize=8)
ins.set_facecolor(C["bg"])
for s in ("top", "right"):
    ins.spines[s].set_visible(True)
ind = ax.indicate_inset_zoom(ins, edgecolor=C["muted"], alpha=0.8)
for line in getattr(ind, "connectors", None) or ind[1]:  # keep only the zoom rectangle
    line.set_visible(False)

fig.tight_layout()
fig.savefig(OUT, dpi=300, facecolor=C["bg"])
pk = {c: F[zoom][G[c].mean(0)[zoom].argmax()] for c in CONDS}
print(f"wrote {OUT}; N = {n}; group alpha peak (Hz): {pk}")
