"""Generate publication-quality figures from stress_test_v2.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

JSON_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/stress_test_v2.json"
OUT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45"

with open(JSON_PATH) as f:
    res = json.load(f)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})

# ---- Figure 1: 4-Panel Main Benchmark ----
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
fig.patch.set_facecolor("white")

# Panel A: Pink-Beam Bandwidth Percolation Transition
ax = axes[0, 0]
bws = [r["bw"] * 100 for r in res["bw_sweep"]]
p1_cov = [r["p1_cov"] * 100 for r in res["bw_sweep"]]
p1_cc = [r["p1_cc"] for r in res["bw_sweep"]]
sym_cov = [r["sym_cov"] * 100 for r in res["bw_sweep"]]
sym_cc = [r["sym_cc"] for r in res["bw_sweep"]]

ax.plot(bws, p1_cov, "o-", color="#1f6fb2", lw=2.2, ms=6, label="Friedel-only coverage (%)")
ax.plot(bws, [c * 100 for c in p1_cc], "s--", color="#0d3b66", lw=2.0, ms=5.5, label="Friedel-only CC × 100")
ax.plot(bws, sym_cov, "^:", color="#e07a5f", lw=1.8, ms=5.5, label=r"$P2_12_12_1$ sym coverage (%)")
ax.set_xlabel(r"Pink-beam bandwidth $\Delta\lambda/\lambda$ (%)")
ax.set_ylabel("Percentage (%)")
ax.set_ylim(-4, 108)
ax.set_title("A. Ewald-Sphere Percolation Transition (3° steps)")
ax.grid(alpha=0.25)
ax.legend(loc="lower right", frameon=True, fontsize=8.5)

# Panel B: Photon Dose Sweep vs Best-Case Oracle Se-Met SAD
ax = axes[0, 1]
doses = [r["total_ph"] for r in res["dose_sweep"]]
cdbo_wpe = [r["cdbo_wpe"] for r in res["dose_sweep"]]
sad_wpe = [r["sad_wpe"] for r in res["dose_sweep"]]

ax.semilogx(doses, cdbo_wpe, "o-", color="#1b9e77", lw=2.4, ms=6.5, label="CDBO-PR (ab initio, no heavy atoms)")
ax.semilogx(doses, sad_wpe, "D--", color="#d95f02", lw=2.1, ms=6, label="Oracle Se-Met SAD* (6 Se/AU, known $F_A$)")
ax.axhline(45, color="#888888", ls=":", lw=1.2, label="Traceable map threshold (~45°)")
ax.set_xlabel("Total photons per unique reflection (all exposures)")
ax.set_ylabel("Amplitude-weighted mean phase error (deg)")
ax.set_ylim(0, max(max(cdbo_wpe), max(sad_wpe), 52) * 1.08)
ax.set_title("B. Dose Efficiency vs. Best-Case Se-Met SAD*")
ax.grid(alpha=0.25, which="both")
ax.legend(loc="upper right", frameon=True, fontsize=8.3)

# Panel C: Resolution-Shell Flatness at 3,000 total photons/refl
ax = axes[1, 0]
dose_3000 = next(r for r in res["dose_sweep"] if r["total_ph"] == 3000)
shells = dose_3000["shells"]
sh_labels = [s[0].replace("inf", "∞") + " Å" for s in shells]
sh_wpe = [s[2] for s in shells]
sh_cc = [s[3] for s in shells]
x = np.arange(len(sh_labels))
bars = ax.bar(x, sh_wpe, width=0.58, color="#3a86a8", alpha=0.88, edgecolor="#1d4e68")
for b, w in zip(bars, sh_wpe):
    ax.text(b.get_x() + b.get_width() / 2, w + 0.35, f"{w:.1f}°", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(sh_labels, fontsize=8.8)
ax.set_ylabel("Weighted mean phase error (deg)")
ax.set_ylim(0, max(sh_wpe) * 1.38 + 2.0)
ax.set_title("C. Resolution-Shell Flatness (3,000 total ph/refl)")
ax.grid(axis="y", alpha=0.25)
ax2 = ax.twinx()
ax2.plot(x, sh_cc, "o-", color="#d62828", lw=2.0, ms=6, label="Shell CC")
ax2.set_ylabel("Shell Map CC", color="#d62828")
ax2.tick_params(axis="y", labelcolor="#d62828")
ax2.set_ylim(0.8, 1.015)
ax2.spines["top"].set_visible(False)

# Panel D: Realistic Imperfections Robustness
ax = axes[1, 1]
imp = res["imperfections"]
labels = [
    item["label"]
    .replace("Clean baseline (gamma=1, bg=0)", "Clean baseline")
    .replace("Partial coherence (gamma=0.6)", "Partial coherence (γ = 0.6)")
    .replace("Diffuse background (0.5x mean I)", "Diffuse bg (0.5× ⟨I⟩)")
    .replace("Heavy background (2.0x mean I)", "Heavy bg (2.0× ⟨I⟩)")
    .replace("Ronchi m=+/-3 grating leakage", "Ronchi m = ±3 leakage")
    .replace("Noisy ref I (2000 ph/refl)", "Noisy ref I (2,000 ph/refl)")
    .replace("ALL combined (g=0.7,bg=0.5,3rd,ref)", "ALL combined + XFEL jitter")
    for item in imp
]
ccs = [item["cc"] for item in imp]
wpes = [item["wpe"] for item in imp]
y = np.arange(len(labels))[::-1]
colors = ["#2a9d8f" if c >= 0.90 else ("#e9c46a" if c >= 0.70 else "#e76f51") for c in ccs]
bars = ax.barh(y, ccs, height=0.62, color=colors, edgecolor="#333333", linewidth=0.6)
for yi, c, w in zip(y, ccs, wpes):
    ax.text(c - 0.02, yi, f"CC={c:.3f} ({w:.1f}°)",
            va="center", ha="right", fontsize=8.0,
            color="white" if c > 0.5 else "#222222", fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=8.7)
ax.set_xlim(0, 1.05)
ax.axvline(0.80, color="#555555", ls=":", lw=1.1)
ax.set_xlabel("Electron-density Map Correlation Coefficient (CC)")
ax.set_title("D. Robustness Under Imperfections (500 ph/refl/shot)")
ax.grid(axis="x", alpha=0.25)

plt.tight_layout(pad=2.0)
fig1_path = f"{OUT_DIR}/cdbo_pr_benchmark.png"
fig.savefig(fig1_path, bbox_inches="tight")
plt.close(fig)

# ---- Figure 2: XFEL Baseline Projection & Unit-Cell Size Scaling ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))
fig.patch.set_facecolor("white")

# Left: XFEL I_{0,t} + eps_t Fluctuation Rejection
naive = res["test_c_naive"]
proj = res["test_c_proj"]
cats = ["Naive mean\nsubtraction", "Known-baseline\nprojection"]
cc_vals = [naive["cc"], proj["cc"]]
wpe_vals = [naive["wpe"], proj["wpe"]]
x = np.arange(2)
b1 = ax1.bar(x, cc_vals, width=0.52, color=["#e76f51", "#1b9e77"], edgecolor="#333333", linewidth=0.7)
for bi, c, w in zip(b1, cc_vals, wpe_vals):
    ax1.text(bi.get_x() + bi.get_width() / 2, c + 0.025, f"CC = {c:.4f}\nwMPE = {w:.2f}°",
             ha="center", va="bottom", fontsize=8.8, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(cats, fontsize=9.8)
ax1.set_ylim(0, 1.18)
ax1.set_ylabel("Map CC")
ax1.set_title("A. XFEL SASE Fluctuations (25% $I_0$, 20% $\\epsilon$)")
ax1.grid(axis="y", alpha=0.25)
ax1.text(0.26, 0.94, f"Rank ratio σ₂/σ₃:\n{naive['rank_ratio']:.1f}  →  {proj['rank_ratio']:.1e}",
         transform=ax1.transAxes, ha="center", va="top", fontsize=8.3,
         bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f8f7", edgecolor="#b7d4cc"))

# Right: Macromolecular Size-Scaling Law (fixed narrow 5% bandwidth!)
sizes = res["size_scaling"]
vols = [s["volume"] / 1000.0 for s in sizes]
ppfs = [s["pairs_per_frame"] for s in sizes]
covs = [s["cov"] * 100 for s in sizes]
labels_s = [f"{int(s['cell'][0])}×{int(s['cell'][1])}×{int(s['cell'][2])} Å" for s in sizes]
x2 = np.arange(len(vols))
bars2 = ax2.bar(x2, covs, width=0.52, color="#3a86a8", edgecolor="#1d4e68")
for bi, cv, pf in zip(bars2, covs, ppfs):
    ax2.text(bi.get_x() + bi.get_width() / 2, cv + 2.5, f"{cv:.1f}%\n({pf:.0f} pairs/fr)",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax2.set_xticks(x2)
ax2.set_xticklabels(labels_s, fontsize=9.2)
ax2.set_ylim(0, 118)
ax2.set_ylabel("Connected 3D Graph Coverage (%)")
ax2.set_title("B. Size-Scaling Advantage (fixed narrow 5% bw)")
ax2.grid(axis="y", alpha=0.25)

plt.tight_layout(pad=2.0)
fig2_path = f"{OUT_DIR}/cdbo_pr_scaling_xfel.png"
fig.savefig(fig2_path, bbox_inches="tight")
plt.close(fig)

print(f"Saved {fig1_path} and {fig2_path}")
