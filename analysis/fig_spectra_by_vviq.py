"""Standalone version of the notebook's "Every subject, Do imagine" panel (§1.2).

Each line = one subject's global (64-channel mean) log10 spectrum on Do-imagine (visual) trials.
Normal subjects are coloured by VVIQ-2 on a high-contrast gradient; the QC-flagged recordings
(same rule as notebook §1.3) are drawn separately in red and labelled.

Writes reports/fig_spectra_by_vviq.png. Usage: python3 analysis/fig_spectra_by_vviq.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import aphantasia_data as ad

OUT = Path(__file__).resolve().parent.parent / "reports" / "fig_spectra_by_vviq.png"
F = ad.FREQS
C = {"flag": "#e34948", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "bg": "#fcfcfb"}
CMAP = plt.get_cmap("viridis")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": C["ink2"],
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": C["ink"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": C["grid"], "grid.linewidth": 0.6, "xtick.color": C["muted"], "ytick.color": C["muted"],
    "legend.frameon": False, "figure.facecolor": C["bg"], "axes.facecolor": C["bg"],
})

Q = ad.load_questionnaires()
subj = ad.included_subjects()
vviq = np.array([Q[p]["VVIQ"] for p in subj])
do = np.stack([np.log10(ad.load_spectra(p, "DO_VIS")).mean((0, 1)) for p in subj])          # (n, 106)
dont = np.stack([np.log10(ad.load_spectra(p, "DONT_VIS")).mean((0, 1)) for p in subj])

# QC rule from notebook §1.3, computed on the Do+Don't average
avg = (do + dont) / 2
rough = np.abs(np.diff(avg, 2, axis=1)).mean(1)
level = avg.mean(1)
zlev = (level - np.median(level)) / (1.4826 * stats.median_abs_deviation(level))
flag = (rough > 0.05) | (np.abs(zlev) > 5)
flagged = [p for p, f in zip(subj, flag) if f]
assert flagged == [3, 18, 22, 30, 39, 46], flagged
comb = [p for p, f, r in zip(subj, flag, rough) if f and r > 0.05]
low_power = [p for p, f, r in zip(subj, flag, rough) if f and r <= 0.05]

fig, ax = plt.subplots(figsize=(8, 5))
norm = plt.Normalize(32, 160)
for i in np.argsort(vviq):  # high VVIQ drawn last
    if not flag[i]:
        ax.plot(F, do[i], color=CMAP(norm(vviq[i])), lw=1.1, alpha=0.9)
for i in np.where(flag)[0]:
    ax.plot(F, do[i], color=C["flag"], lw=1.1, ls=(0, (4, 2)), alpha=0.95)

# group labels for the flagged recordings, placed in the empty band below the comb lines
ci = [subj.index(p) for p in comb]
ax.text(5.6, do[ci, :20].min() - 0.08, "comb-like spectra: " + ", ".join(f"P{p}" for p in comb),
        va="top", fontsize=9, color=C["flag"])
for p in low_power:
    i = subj.index(p)
    ax.text(15, do[i, int(np.argmin(np.abs(F - 15)))] + 0.08,
            f"P{p}: ~300× lower power than everyone else", va="bottom", fontsize=9, color=C["flag"])

ax.plot([], [], color=C["flag"], lw=1.1, ls=(0, (4, 2)), label=f"flagged recordings (n = {flag.sum()}, excluded later)")
ax.legend(loc="center right", bbox_to_anchor=(1, 0.35), fontsize=8.5)  # empty band between comb lines and P22
ax.set(xlabel="frequency (Hz)", ylabel="log10 power (64-channel mean)", xlim=(5, 40),
       title=f"Every subject, Do imagine (visual), N = {len(subj)}")
fig.subplots_adjust(left=0.09, right=0.84, top=0.92, bottom=0.11)
cax = fig.add_axes([0.87, 0.11, 0.022, 0.81])
cb = fig.colorbar(plt.cm.ScalarMappable(norm, CMAP), cax=cax)
cb.set_label("VVIQ-2 (32 = no imagery, 160 = as vivid as seeing)", color=C["ink2"])
cb.outline.set_visible(False)
fig.savefig(OUT, dpi=300, facecolor=C["bg"])
print(f"wrote {OUT}; flagged: comb {comb}, low power {low_power}")
