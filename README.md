# Coherent Dual-Beam Offset Phase Retrieval (CDBO-PR)

Preprint manuscript, formal proofs, numerical validation suite, and wave-optical beamline feasibility study for **Coherent Dual-Beam Offset Phase Retrieval (CDBO-PR)** in *ab initio* macromolecular crystallography.

> **Scope note:** CDBO-PR does **not** solve the classical unmodulated single-beam crystallographic phase problem from $\{|F(\mathbf{h})|^2\}$ alone. Instead, it proposes an achromatic dual-beam shear illumination geometry—enabled by nanometer-period **Multilayer Laue Gratings (MLGs)**—paired with a closed-form gauge-synchronization pipeline that directly recovers reciprocal-space phase differences under unknown shot-to-shot phase jitter and fluctuating pulse energy/split ratio.

## Repository Structure

```
cdbo-pr/
├── preprint/
│   ├── main.tex                   # arXiv-ready LaTeX manuscript
│   ├── main.pdf                   # Compiled 13-page PDF
│   ├── cdbo_pr_arxiv.tar.gz       # Self-contained arXiv upload bundle
│   └── figures/                   # Publication figures (PNG)
├── scripts/
│   ├── test_crl_pl.py             # 3D CDBO-PR, VQH-PL, and Z12 homometric twin tests
│   ├── stress_test_cdbo.py        # 1,952-atom P2_12_12_1 Ewald-sphere Laue benchmark
│   ├── beamline_feasibility.py    # MLG vs. Ronchi, Fresnel visibility, detector overlap, Laue dose
│   ├── step2_o2_and_crlb.py       # Global O(2) spectral frame sync & exact Friedel-reduced CRLB
│   └── make_figures.py            # Benchmark figure generator
├── results/
│   ├── stress_test_v2.json        # Macromolecular stress test metrics
│   ├── feasibility_results.json   # Wave-optical & beamline feasibility outputs
│   └── step2_crlb_results.json    # O(2) sync & CRLB vs. SAD* comparison data
└── reports/
    ├── cdbo_pr_validation_report.md
    ├── cdbo_pr_beamline_feasibility.md
    └── cdbo_pr_theory_and_crlb.md
```

## Key Results Summary

1. **Exact Blind-Jitter & Baseline Cancellation:** Known-baseline subspace projection annihilates arbitrary per-shot pulse energy $I_{0,t}$, split ratio $\epsilon_t^2$, and static diffuse background, while conic whitening recovers $O(2)$-gauged edge phase differences from $T \ge 3$ blind exposures.
2. **Global $O(2) = U(1) \rtimes \mathbb{Z}_2$ Frame Sync & Wilson-Loop Locking:** Spectral frame synchronization across all frames per axis plus discrete plaquette holonomy locking reduces all axis ambiguities to a single global enantiomorph bit; Friedel-law phase locking resolves the global $U(1)$ origin phase in absent-origin space groups such as $P2_12_12_1$.
3. **1,952-Atom $P2_12_12_1$ Benchmark ($d_{\min} = 3.4\text{ \AA}$):** Noiseless recovery achieves $\mathrm{CC} = 1.000000$ and $\mathrm{wMPE} = 9.57 \times 10^{-7\circ}$ across $98.57\%$ of reciprocal space using only Friedel symmetry.
4. **Near-CRLB Efficiency:** With exact Fisher weights ($2\kappa \min(I_v, I_u)$ in the balanced 50/50 MLG limit), blind CDBO-PR tracks within $1.70\text{--}2.17\times$ of the known-$\alpha_t$ Friedel-reduced CRLB from 300 to 20,000 photons/reflection ($4.3\text{--}9.5\times$ lower phase error than oracle-substructure Se-Met SAD$^*$).
5. **Beamline Feasibility (17.5 keV):** Normal-incidence lithographic Ronchi gratings fail (aspect ratios $79\text{:}1\text{--}2{,}850\text{:}1$), whereas demonstrated WC/SiC Multilayer Laue Gratings provide pure two-beam splitting, $\gamma \ge 0.87\text{--}0.99$ Fresnel visibility at $25\text{--}200\text{ }\mu\text{m}$ gaps, $92.6\%\text{--}98.4\%$ resolved detector spots, and $9.21\text{ MGy}$ total dose on a $25\text{ }\mu\text{m}$ cryo lysozyme crystal ($0.016\text{--}1.23\text{ MGy/hit}$ in serial XFEL mode).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/test_crl_pl.py
python scripts/step2_o2_and_crlb.py
python scripts/beamline_feasibility.py
```

To recompile the preprint locally:

```bash
cd preprint
pdflatex main.tex
pdflatex main.tex
```
