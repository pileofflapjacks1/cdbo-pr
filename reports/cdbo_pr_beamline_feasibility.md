# CDBO-PR Wave-Optical & Beamline Feasibility Study

This study tests **every major physical/hardware objection** against Coherent Dual-Beam Offset Phase Retrieval (CDBO-PR) using quantitative X-ray optical constants, angular-spectrum Fresnel propagation, 2D Ewald–Laue area-detector projection, exact stationary pink-beam Laue dose formulas, and period-matching tolerances.

---

## Executive Verdict

> [!IMPORTANT]
> **Critical Hardware Pivot Discovered:** Standard normal-incidence lithographic Ronchi phase gratings ($D = 2a$) **fail** for protein crystallography in the hard X-ray regime—they require aspect ratios of **`79:1` to `2,850:1`** (vs. `~32:1` best nanofabricated phase gratings).
>
> **Replacing the Ronchi grating with a *Multilayer Laue Grating (MLG)* beamsplitter** ($d_{\text{MLG}} = a$, already experimentally demonstrated at **2.5, 5, and 10 nm periods** with **38% / 38% balanced splitting** at 17.5 keV and **6.6%–13% relative bandwidth**) solves fabrication, 0th-order/half-integer contamination, $m = \pm 3$ leakage, and pink-beam acceptance simultaneously.

![Four-panel wave-optical and beamline feasibility study for CDBO-PR at 17.5 keV](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/cdbo_pr_beamline_feasibility.png)

### Regime-by-Regime Feasibility Matrix (17.5 keV, MLG Beamsplitter)

| Target Regime | Unit Cell ($a\times b\times c$) | Verdict | Key Enabling Window / Constraint |
|---|---|---|---|
| **Membrane proteins / GPCRs** | $150\times 120\times 90\text{ Å}$ | **GO (Primary Sweet Spot)** | Graded MLG ($d = 9\text{–}15\text{ nm}$), $z = 25\text{–}200\text{ }\mu\text{m}$ ($\gamma = 0.90\text{–}1.00$), 8% bw → **96.8%** resolved spots, **0.08–1.18 MGy/hit** (serial XFEL) |
| **Large complexes / Viruses** | $250\text{–}300\text{ Å}$ | **GO (Best Optical Margin)** | $z = 25\text{–}500\text{ }\mu\text{m}$ ($\gamma = 0.87\text{–}1.00$), 3–5% bw → **92.6–98.4%** resolved spots, **1.23 MGy/hit** |
| **Standard proteins (Lysozyme)** | $79\times 79\times 38\text{ Å}$ | **CONDITIONAL GO** | $d = 3.8\text{–}7.9\text{ nm}$ MLG fits demonstrated 2.5–10 nm range; needs tight gap $z = 20\text{–}100\text{ }\mu\text{m}$ ($\gamma = 0.91\text{–}1.00$ at $5\text{ }\mu\text{rad}$); **9.21 MGy** total on *one* $25\text{ }\mu\text{m}$ cryo crystal |
| **Small molecules** | $a \approx 3\text{–}10\text{ Å}$ | **USE DIRECT METHODS / MONOLITHIC Si** | Below MLG period limit; direct methods already solve small $N$ ab initio |

---

## 1. Why Normal-Incidence Lithographic Gratings Fail (and Why MLGs Work)

For a binary $\pi$-phase grating, the required structure height is $t_\pi = \lambda / (2\delta)$. Computed from electron densities ($n_e$) and Thomson refractive decrements $\delta = r_e \lambda^2 n_e / (2\pi)$ at 17.5 keV ($\lambda = 0.708\text{ Å}$):

| Material | $t_\pi$ (µm) | Transmission | AR: Lysozyme (7.9 nm hp) | AR: Membrane Prot (15 nm hp) | AR: Virus (30 nm hp) |
|---|---:|---:|---:|---:|---:|
| Diamond | 14.92 | 99.7% | 1,888× | 994× | 497× |
| Si | 22.51 | 96.7% | 2,850× | 1,501× | 750× |
| W | 3.36 | 55.5% | 425× | 224× | 112× |
| Au | 3.37 | 49.3% | 427× | 225× | 112× |

*(12.4 keV gives $t_\pi = 2.38\text{–}15.95\text{ }\mu\text{m}$, still AR = `79×–2,019×`—far beyond the ~32:1 state of the art for nanofabricated hard X-ray phase gratings.)*

**Why a Multilayer Laue Grating (MLG) transforms feasibility:**
- Deposited via magnetron sputtering (atomically smooth nm-scale layers) and sliced to ~5 µm optical thickness—**already demonstrated at 2.5, 5.0, and 10.0 nm periods** (*Photonics Research* 2026) with **38% / 38% balanced `U` / `D` beam splitting** at 17.5 keV (76% total efficiency; up to ~92% ideal at 60 keV).
- **Pure 2-beam diffraction:** eliminates half-integer 0th-order peaks and $m = \pm 3$ Ronchi leakage completely.
- **Direct unit-cell period match:** $d_{\text{MLG}} = d_{\mathbf{g}} = a$ (not $2a$).
- **Intrinsic pink-beam acceptance:** `6.6%` relative spectral bandwidth at $d = 5\text{ nm}$ (~`13%` at $10\text{ nm}$) and `0.47–1.0 mrad` rocking width—matching the **8–15% percolation threshold** found in our macromolecular stress test.
- **Achromatic lateral phase jitter:** translating the MLG transversely by $\Delta x_t$ imparts $\alpha_t = 2\pi \Delta x_t / d_{\text{MLG}}$ independent of $\lambda$, while symmetric Bragg incidence yields $(k_{z,D} - k_{z,U}) z = 0$ identically at the center ray.

---

## 2. Fresnel Visibility, Beam Divergence & Gap Distance $z$

Exact angular-spectrum averaging over Gaussian beam divergence $\sigma_\theta$, broadband spectrum ($\Delta\lambda/\lambda = 10\%$), and finite beam footprint walk-off $\Delta x = (\lambda/d_{\text{MLG}}) z$ at **17.5 keV**:

| Target ($d_{\text{MLG}}$, beam width) | $z$ (µm) | Walk-off (µm) | $\gamma$ ($\sigma_\theta = 2\text{ }\mu\text{rad}$) | $\gamma$ ($5\text{ }\mu\text{rad}$) | $\gamma$ ($15\text{ }\mu\text{rad}$) | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| **Lysozyme** (79 Å, 10 µm) | 25 | 0.22 | 0.998 | 0.994 | **0.956** | 0.999 |
| **Lysozyme** (79 Å, 10 µm) | 50 | 0.45 | 0.993 | **0.977** | **0.834** | 0.996 |
| **Lysozyme** (79 Å, 10 µm) | 100 | 0.90 | 0.972 | **0.909** | 0.483 | 0.984 |
| **Lysozyme** (79 Å, 10 µm) | 200 | 1.79 | 0.892 | **0.684** | 0.055 | 0.938 |
| **Membrane Prot** (150 Å, 10 µm) | 100 | 0.47 | 0.992 | **0.974** | **0.818** | 0.996 |
| **Membrane Prot** (150 Å, 10 µm) | 200 | 0.94 | 0.969 | **0.900** | 0.446 | 0.982 |
| **Virus** (300 Å, 20 µm) | 500 | 1.18 | 0.972 | **0.866** | 0.289 | 0.993 |

**Engineering takeaway:** Keep the MLG **close-coupled** to the crystal ($z \approx 25\text{–}100\text{ }\mu\text{m}$ for lysozyme; $z \approx 50\text{–}200\text{ }\mu\text{m}$ for membrane proteins; up to $500\text{ }\mu\text{m}$ for viruses). Modern XFEL and 4th-generation synchrotron beams ($\sigma_\theta \approx 2\text{–}5\text{ }\mu\text{rad}$) preserve $\gamma \ge 0.87\text{–}0.99$ throughout this entire window—well above the $\gamma = 0.6$ regime already validated at `CC = 0.9934` (`wMPE = 2.11°`).

---

## 3. 2D Area-Detector Laue Spot Separation & Harmonic Overlap

Simulated on a Jungfrau/EIGER-class flat detector ($4000\times 4000$ px, $75\text{ }\mu\text{m}$ pixel size, 17.5 keV, spot FWHM = `2.5 px`, clean separation threshold = `2× FWHM`):

| Target | $d_{\min}$ | $\Delta\lambda/\lambda$ | Spots / frame | Median NN | MLG Resolved % | Ronchi (+0th) % | Harmonics? |
|---|---:|---:|---:|---:|---:|---:|---|
| Lysozyme ($79\times 79\times 38\text{ Å}$) | 2.8 Å | 10% | 211 | 31.6 px | **97.3%** | 96.0% | **NO** |
| Lysozyme ($79\times 79\times 38\text{ Å}$) | 2.8 Å | 15% | 310 | 26.9 px | **95.9%** | 94.1% | **NO** |
| Membrane Prot ($150\times 120\times 90\text{ Å}$) | 3.0 Å | 8% | 887 | 23.3 px | **96.8%** | 92.9% | **NO** |
| Membrane Prot ($150\times 120\times 90\text{ Å}$) | 3.0 Å | 12% | 1,338 | 18.8 px | **95.2%** | 89.4% | **NO** |
| Large Complex ($250\times 250\times 200\text{ Å}$) | 3.5 Å | 5% | 2,305 | 16.0 px | **92.6%** | 89.0% | **NO** |
| Virus ($300\times 300\times 300\text{ Å}$) | 4.0 Å | 3% | 1,776 | 20.6 px | **98.4%** | 95.6% | **NO** |

Because $\lambda_{\max}/\lambda_{\min} \le 1.15 < 2.0$, **exact $n \ge 2$ harmonic overlap is strictly impossible**—avoiding the classic broad white-beam Laue bottleneck.

---

## 4. Exact Pink-Beam Laue Radiation Dose & Extinction Length

Using the exact stationary pink-beam Laue integrated yield $N_{\text{ph}}/\Phi_{\text{tot}} = r_e^2 (|F_{\text{rms}}|/V_{\text{cell}})^2 \lambda^3 V_{\text{xtal}} / (2\sin^2\theta \cdot \Delta\lambda/\lambda)$ with realistic Wilson $f_{\text{eff}} = 2.2\,e^-$, MLG efficiency `0.76`, $\mu_{\text{en}}/\rho = 0.75\text{ cm}^2/\text{g}$ at 17.5 keV, and target **1,200 total ph/refl** (`wMPE ≈ 2.9°`):

| Target | $\Lambda_{\text{ext}}$ | Orientations | 1-hit Dose (Serial XFEL) | Full Single-Crystal Dose | Photons / shot ($T=8$) | Total shots |
|---|---:|---:|---:|---:|---:|---:|
| Lysozyme (10 µm) | 21 mm | 580 | **0.248 MGy** | 143.8 MGy | $1.94\times 10^{10}$ | 4,633 |
| **Lysozyme (25 µm)** | 21 mm | 580 | **0.016 MGy** | **9.21 MGy** | $7.77\times 10^{9}$ | 4,633 |
| Membrane Prot (10 µm) | 55 mm | 589 | **1.182 MGy** | 695.9 MGy | $9.25\times 10^{10}$ | 4,709 |
| Membrane Prot (25 µm) | 55 mm | 589 | **0.076 MGy** | 44.5 MGy *(~11 MGy at 300 ph/refl)* | $3.70\times 10^{10}$ | 4,709 |
| Virus (15 µm) | 224 mm | 663 | **1.232 MGy** | 815.5 MGy | $2.17\times 10^{11}$ | 5,297 |

- **Kinematical approximation is exact:** extinction lengths (21–224 mm) exceed crystal sizes by **~1,000–15,000×**.
- **Single-crystal cryo feasibility:** a single $25\text{ }\mu\text{m}$ lysozyme crystal absorbs only **9.2 MGy** (`3.3×` below the 30 MGy Garman/Henderson limit). At 300 ph/refl (`wMPE ≈ 7°`), even a $25\text{ }\mu\text{m}$ membrane protein drops to **~11 MGy**.
- **Serial XFEL feasibility:** single-orientation hits are **0.016–1.23 MGy** (`80×–1,800×` below XFEL damage), and required shot intensities ($8\times 10^9$–$2\times 10^{11}$ ph/pulse) are readily available at LCLS, EuXFEL, and SwissFEL.

---

## 5. The Tightest Real Engineering Bottleneck: **Period Matching ($\delta d / d$)**

> [!WARNING]
> **Be brutally honest about this constraint in the paper:** For two plane waves with momentum mismatch $\delta q_x = |1/d_{\text{MLG}} - 1/a|$ to stay in phase across a crystal width $L_x$ ($\delta q_x L_x < 1/4$), we require:
> $$\frac{\delta d}{d} \le \frac{a}{4 L_x}.$$

| Regime | Required $\delta d / d$ |
|---|---:|
| Lysozyme ($a = 79\text{ Å}$, wide $L_x = 10\text{ }\mu\text{m}$) | **0.0198%** *(very tight!)* |
| Membrane Prot ($a = 150\text{ Å}$, wide $L_x = 10\text{ }\mu\text{m}$) | **0.0375%** *(tight!)* |
| Virus ($a = 300\text{ Å}$, wide $L_x = 15\text{ }\mu\text{m}$) | **0.0500%** *(tight!)* |
| **Nanocrystal or 1D sheet beam** ($a = 150\text{ Å},\; L_x = 1\text{ }\mu\text{m}$) | **0.3750%** *(easily achievable with a graded-period MLG!)* |

**Design Solution (1D Line-Focus / Nanocrystal Sweet Spot):** Because $\delta q_z = 0$ along the beam and $\delta q_y = 0$ perpendicular to the shear axis, **only the illuminated width $w_x$ along the shear vector $\mathbf{g}$ matters**.
- Illuminating a crystal with a **1D line-focused / sheet beam** ($w_x = 1\text{–}2\text{ }\mu\text{m}$ along $\mathbf{g}$, $w_y = 25\text{ }\mu\text{m}$ perpendicular, crystal depth $L_z = 25\text{ }\mu\text{m}$) preserves full scattering volume (~$1{,}000\text{ }\mu\text{m}^3$, low dose) while relaxing the period tolerance by **10×** to $\delta d/d \le 0.2\text{–}0.4\%$.
- Translating a **graded-period MLG** laterally across a 10 mm deposition gradient dials $d_{\text{MLG}}$ continuously to match any crystal unit cell within `0.01%–0.03%` slope across the $1\text{–}2\text{ }\mu\text{m}$ beam waist.
- Note that the diffraction-limited divergence of a $2\text{ }\mu\text{m}$ focus at $17.5\text{ keV}$ is $\sigma_\theta \approx 11\text{ }\mu\text{rad}$, which still yields **$\gamma = 0.85\text{–}0.99$** at the close-coupled gap $z = 25\text{–}50\text{ }\mu\text{m}$ (see Panel A).

---

## Remaining Steps Before Submission

1. **Swap greedy Prim frame stitcher → global $O(2)$ spectral frame synchronization** (closes the 10% bandwidth Friedel-only dip).
2. **Formal proofs + CRLB curve** overlaid onto the dose plot.
3. **Full arXiv-ready LaTeX preprint** incorporating the MLG hardware architecture, period-matching sheet-beam geometry, prior-art comparison, and all three figures.

## Artifacts
- Feasibility script: [beamline_feasibility.py](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/beamline_feasibility.py)
- Raw JSON results: [feasibility_results.json](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/feasibility_results.json)
- Figure: [cdbo_pr_beamline_feasibility.png](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/cdbo_pr_beamline_feasibility.png)
