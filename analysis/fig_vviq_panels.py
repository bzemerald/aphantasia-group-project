"""High-resolution standalone versions of two §0 panels from 01_visual_do_dont_eda.ipynb.

Writes to reports/:
    fig_vviq_distribution.png  - VVIQ-2 histogram (low-imagery VVIQ <= 60 in red)
    fig_vviq_vs_aq.png         - VVIQ-2 vs AQ scatter with Pearson r

Sample = the notebook's §0 set: paper inclusion rule (>= 10 trials in all 5 conditions + questionnaire), N = 40.
Usage: python3 analysis/fig_vviq_panels.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import aphantasia_data as ad

OUT = Path(__file__).resolve().parent.parent / "reports"
DPI = 300
C = {"main": "#2a78d6", "low": "#e34948", "ink": "#0b0b0b", "ink2": "#52514e",
     "muted": "#898781", "grid": "#e1e0d9", "bg": "#fcfcfb"}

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
aq = np.array([Q[p]["AQ"] for p in subj])
low = vviq <= 60


def fmt_p(p):
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".")


# ---- VVIQ distribution ----
fig, ax = plt.subplots(figsize=(4.6, 3.4))
bins = np.arange(30, 165, 10)
ax.hist(vviq[~low], bins=bins, color=C["main"], edgecolor=C["bg"], lw=1.5, label="VVIQ > 60")
ax.hist(vviq[low], bins=bins, color=C["low"], edgecolor=C["bg"], lw=1.5, label="VVIQ ≤ 60")
ax.set(xlabel="VVIQ-2 (32 = no imagery, 160 = as vivid as seeing)", ylabel="subjects",
       title=f"VVIQ-2 distribution (N = {len(subj)})", xlim=(28, 164))
ax.yaxis.get_major_locator().set_params(integer=True)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "fig_vviq_distribution.png", dpi=DPI, facecolor=C["bg"])
plt.close(fig)

# ---- VVIQ vs AQ ----
r, p = stats.pearsonr(vviq, aq)
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.scatter(vviq[~low], aq[~low], s=34, color=C["main"], edgecolor=C["bg"], lw=0.8, label="VVIQ > 60", zorder=3)
ax.scatter(vviq[low], aq[low], s=34, color=C["low"], edgecolor=C["bg"], lw=0.8, label="VVIQ ≤ 60", zorder=3)
b = np.polyfit(vviq, aq, 1)
xx = np.array([vviq.min(), vviq.max()])
ax.plot(xx, np.polyval(b, xx), color=C["ink2"], lw=1, zorder=2)
ax.set(xlabel="VVIQ-2", ylabel="AQ (autism quotient)", title=f"VVIQ vs AQ: r = {r:.2f}, {fmt_p(p)}")
ax.legend(loc="upper right", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "fig_vviq_vs_aq.png", dpi=DPI, facecolor=C["bg"])
plt.close(fig)

print(f"N = {len(subj)}, VVIQ <= 60: {int(low.sum())}, r(VVIQ, AQ) = {r:.3f}, p = {p:.4f}")
