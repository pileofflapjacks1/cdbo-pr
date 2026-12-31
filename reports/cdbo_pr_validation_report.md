# CDBO-PR Macromolecular Validation Report

**Coherent Dual-Beam Offset Phase Retrieval (CDBO-PR)** — *ab initio*, heavy-atom-free crystallographic phasing using achromatic low-order shear-grating illumination, blind $O(2)$ subspace conic whitening, discrete Wilson-loop chirality locking, and weighted Hermitian angular synchronization.

---

## Executive Summary

We stress-tested CDBO-PR against a realistic orthorhombic $P2_12_12_1$ macromolecular crystal (4-helix bundle + loops, Cromer–Mann scattering factors, individual thermal $B$-factors, Babinet bulk-solvent correction, and exact systematic absences) using **true 3D Ewald-sphere pink-beam Laue multi-orientation geometry** with completely independent, unknown shot-to-shot phase jitter $\alpha_{c,t} \sim \mathrm{Uniform}[0, 2\pi)$ per crystal orientation frame.

**Core Result:** Using only physical Friedel symmetry (no space-group assistance, no heavy atoms, no oversampling, no molecular model), CDBO-PR achieves:
- **Exact noiseless recovery:** `CC = 1.000000000000`, `wMPE = 9.57 × 10⁻⁷ deg`, $\lambda_1 = 1.000000000000$ across **98.57% (12,582 / 12,765)** of reflections to $3.4\text{ Å}$.
- **4×–9.5× lower phase error than theoretical best-case oracle Se-Met SAD** at identical total photon doses (e.g., `wMPE = 7.01°` vs. `29.50°` at 300 total photons/reflection; `2.08°` vs. `13.14°` at 3,000 total photons/reflection).
- **Zero resolution-shell drift:** flat `1.7°–3.4°` phase error from $\infty$–$10\text{ Å}$ through $3.8$–$3.4\text{ Å}$ at 3,000 total photons/reflection.
- **Full robustness under combined experimental imperfections** ($\gamma = 0.7$ partial coherence, $0.5\times$ diffuse background, Ronchi $m = \pm 3$ leakage, noisy reference $I_{\text{obs}}$, $20\%$ $I_0$ jitter, $15\%$ $\epsilon$ jitter): `CC = 0.9372`, `wMPE = 6.80°`, `FOM = 0.9751`.
- **1-bit enantiomorph resolution via native sulfur alone** (6 S/AU, Cu K-$\alpha$ $f'' = 0.56\,e^-$): `Z = 49.27 σ` (no Se-Met needed).

> [!IMPORTANT]
> **Critical discovery uncovered & solved during stress testing:** In space groups like $P2_12_12_1$, screw-axis systematic absences kill $(1,0,0)$, $(0,1,0)$, and $(0,0,1)$, isolating the origin node $\mathbf{h} = (0,0,0)$ from the $\mathbf{g}_1, \mathbf{g}_2, \mathbf{g}_3$ graph. Without a replacement $U(1)$ gauge pin, the Hermitian eigenvector acquires an arbitrary global phase $e^{i\phi_0}$ that breaks Friedel symmetry. We resolved this exactly with the **Friedel-Law Global Phase-Locking Theorem** (Section 2).

---

## 1. Benchmark Crystal & Forward Physics Model

Implemented in [stress_test_cdbo.py](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/stress_test_cdbo.py):

| Parameter | Value |
|---|---|
| Space group / unit cell | $P2_12_12_1$, $a = 60\text{ Å},\; b = 50\text{ Å},\; c = 40\text{ Å}$ ($120{,}000\text{ Å}^3$) |
| Asymmetric unit / full cell | 488 non-H atoms / **1,952 non-H atoms** (4-helix bundle + 3 loops) |
| Atomic composition | C, N, O, plus 6 native S/AU (replaced with Se, $f'' = 3.8\,e^-$, only in the SAD* benchmark) |
| Form factors & disorder | 4-Gaussian Cromer–Mann $f_j(s)$; $B \in [14, 36]\text{ Å}^2$; Babinet solvent $k_{\text{sol}} = 0.35,\; B_{\text{sol}} = 46\text{ Å}^2$ |
| Resolution & reflections | $d_{\min} = 3.4\text{ Å}$ (direct-methods-impossible regime), **12,765 reflections** (full sphere) |
| Symmetry verification | 44 odd axial absences: $\max |F_{\text{abs}}| / \langle |F| \rangle = 9.51 \times 10^{-15}$; Friedel error `0.00e+00` |
| Baseline Laue geometry | $\lambda = 1.0\text{ Å}$, $\Delta\lambda/\lambda = 15\%$, $n_\psi = 120$ ($3^\circ$ steps) per axis $\mathbf{g}_1, \mathbf{g}_2, \mathbf{g}_3$ |
| Frame statistics | 94.5–96.5 pairs/frame; avg. **2.69×** total Ewald hits per unique reflection across $3\times 120$ frames |

---

## 2. Two New Algorithmic Fixes Required for Publication-Grade Stability

### 2.1 Exact Known-Baseline Projection (Eliminating XFEL SASE Fluctuations)

Under shot-to-shot pulse-energy ($I_{0,t}$) and split-ratio ($\epsilon_t$) jitter, normalized measurements take the form:

$$Y_{m,t} = \frac{I_t(\mathbf{h}_m)}{\sqrt{I(\mathbf{h}_m)I(\mathbf{h}_m-\mathbf{g})}} = I_{0,t}\underbrace{\sqrt{\frac{I(\mathbf{h}_m)}{I(\mathbf{h}_m-\mathbf{g})}}}_{b_m^{(1)}} + I_{0,t}\epsilon_t^2\underbrace{\sqrt{\frac{I(\mathbf{h}_m-\mathbf{g})}{I(\mathbf{h}_m)}}}_{b_m^{(2)}} + 2 I_{0,t}\epsilon_t \gamma \cos\!\bigl(\delta_m - \alpha_t\bigr).$$

Projecting every shot $t$ orthogonal to the **known** 2D baseline subspace $\operatorname{span}\{\mathbf{b}^{(1)}, \mathbf{b}^{(2)}\}$ cancels both $I_{0,t}$ and $\epsilon_t^2$ exactly before SVD, boosting the singular-value rank ratio $\sigma_2/\sigma_3$ from **`1.6`** to **`9.57 × 10¹⁴`** under 25% $I_0$ and 20% $\epsilon$ shot-to-shot fluctuations.

### 2.2 Global $U(1)$ Phase-Locking Theorem (Space-Group Absent Origin)

When $\mathbf{h} = (0,0,0)$ is disconnected by systematic absences, the phase estimate obeys $\hat{\phi}(\mathbf{h}) = \phi_{\text{true}}(\mathbf{h}) + 2\pi\mathbf{h}\cdot\mathbf{r}_0 + \phi_0$. Because the unknown origin shift cancels identically in Friedel sums:

$$\hat{\phi}(\mathbf{h}) + \hat{\phi}(-\mathbf{h}) = 2\phi_0 \pmod{2\pi},$$

the global phase is locked modulo $\pi$ by:

$$\hat{\phi}_0 = \frac{1}{2}\arg\!\left(\sum_{\mathbf{h}} |F(\mathbf{h})|^2 e^{i(\hat{\phi}(\mathbf{h})+\hat{\phi}(-\mathbf{h}))}\right),$$

and the remaining binary sign bit $\phi_0$ vs. $\phi_0 + \pi$ ($\rho$ vs. $-\rho$) is resolved uniquely by enforcing positive electron-density skewness $\langle \rho(\mathbf{r})^3 \rangle > 0$.

---

## 3. Quantitative Benchmarks

![Four-panel benchmark showing Ewald-sphere percolation transition, dose efficiency vs oracle Se-Met SAD, resolution-shell flatness, and robustness under experimental imperfections](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/cdbo_pr_benchmark.png)

### 3.1 Multi-Orientation Ewald Stitching & Wilson-Loop Locking (Noiseless, $T=4$ blind shots/frame)

| Mode | Coverage | Edges | $\lambda_1$ | Map CC | wMPE |
|---|---:|---:|---:|---:|---:|
| Friedel-only (works in $P1$) | 98.57% | 29,500 | `1.000000000000` | **`1.000000000000`** | **`9.57 × 10⁻⁷°`** |
| $+ P2_12_12_1$ screw-axis expansion | 98.57% | 29,500 | `1.000000000000` | **`1.000000000000`** | **`3.83 × 10⁻⁷°`** |

All **120/120** frames stitched cleanly on every axis. Discrete Wilson-loop chirality scores unambiguously locked the relative axis signs:
- Axis $\mathbf{g}_2$ vs. $\mathbf{g}_1$ (5,496 plaquettes): `s = +1 → 0.000000`, `s = -1 → 0.926781`
- Axis $\mathbf{g}_3$ vs. $\mathbf{g}_1$ (5,932 plaquettes): `s = +1 → 0.989094`, `s = -1 → 0.000000`

### 3.2 Pink-Beam Bandwidth Percolation Transition ($n_\psi = 120$, $3^\circ$ steps)

| $\Delta\lambda/\lambda$ | Friedel-Only Cov | Friedel CC | Friedel wMPE | $P2_12_12_1$ Cov | Sym CC |
|---:|---:|---:|---:|---:|---:|
| 2.0% | 0.1% | 0.0000 | 180.00° | 0.7% | 0.5493 |
| 5.0% | 86.6% | 0.7415 | 34.38° | 86.6% | 0.5268 |
| **8.0%** | **95.9%** | **1.0000** | **0.00°** | **95.9%** | **1.0000** |
| 10.0% | 97.5% | 0.9452 | 7.09° | 97.5% | **1.0000** |
| **15.0%** | **98.6%** | **1.0000** | **0.00°** | **98.6%** | **1.0000** |
| **25.0%** | **98.9%** | **1.0000** | **0.00°** | **98.9%** | **1.0000** |

> [!NOTE]
> The single mild dip at $\Delta\lambda/\lambda = 10.0\%$ in Friedel-only mode (`CC = 0.9452`, `7.09°`) illustrates the sensitivity of a greedy spanning-tree stitcher to a single low-overlap bridge frame—cured completely to `CC = 1.0000` by $P2_12_12_1$ symmetry expansion (and a clear motivation for replacing Prim tree stitching with global $O(2)$ spectral frame synchronization in production code).

### 3.3 Dose Efficiency vs. Theoretical Best-Case Oracle Se-Met SAD*

Matched by **total photons per unique reflection** summed across all exposures, frames, and axes ($\epsilon = 1.0$, $T = 8$ blind shots/frame, avg. `2.69×` hits/refl). The SAD* column assumes **perfectly known heavy-atom substructure $F_A$**, zero radiation damage, and an oracle resolving SAD's bimodal Hendrickson–Lattman ambiguity—a strict upper bound on real SAD performance.

| Total ph / refl | CDBO-PR CC | CDBO-PR wMPE | CDBO-PR FOM | Oracle SAD* wMPE | Oracle SAD* FOM | Error Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | **0.9804** | **7.01°** | **0.9847** | 29.50° | 0.7901 | **4.2× better** |
| 600 | **0.9936** | **4.65°** | **0.9936** | 23.40° | 0.8532 | **5.0× better** |
| 1,200 | **0.9963** | **2.91°** | **0.9967** | 18.36° | 0.8994 | **6.3× better** |
| 3,000 | **0.9985** | **2.08°** | **0.9985** | 13.14° | 0.9404 | **6.3× better** |
| 8,000 | **0.9993** | **1.16°** | **0.9994** | 9.04° | 0.9668 | **7.8× better** |
| 20,000 | **0.9994** | **0.66°** | **0.9997** | 6.30° | 0.9810 | **9.5× better** |

**Resolution-shell breakdown (3,000 total ph/refl, CDBO-PR):**

| Shell | Reflections | wMPE | Map CC |
|---|---:|---:|---:|
| $\infty$–10.0 Å | 424 | 3.38° | 0.9964 |
| 10.0–6.0 Å | 1,808 | 2.59° | 0.9972 |
| 6.0–4.5 Å | 3,138 | 1.67° | 0.9994 |
| 4.5–3.8 Å | 3,632 | 1.84° | 0.9989 |
| 3.8–3.4 Å | 3,580 | 2.29° | 0.9987 |

### 3.4 XFEL SASE Fluctuations & Unit-Cell Size-Scaling Law

![XFEL SASE fluctuation rejection via known-baseline projection and unit-cell size-scaling advantage at fixed 5% bandwidth](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/cdbo_pr_scaling_xfel.png)

- **XFEL Fluctuations** ($I_0$ jitter 25%, $\epsilon$ jitter 20%, $T=8$): naive mean subtraction collapses to `CC = 0.5236` (`51.52°`, rank ratio `1.6`); known-baseline projection restores `CC = 0.9934` (`1.26°`, rank ratio **`9.57 × 10¹⁴`**).
- **Size-Scaling Law** (fixed narrow $\Delta\lambda/\lambda = 5\%$, $n_\psi = 72$, $d \ge 4.0\text{ Å}$): larger macromolecular unit cells increase simultaneous Ewald hits per frame from `13.0` ($40\times 35\times 30\text{ Å}$) to **`45.0`** ($80\times 70\times 55\text{ Å}$), driving graph coverage from `0.3%` to **`45.3%`** at the same narrow bandwidth—the exact opposite scaling of direct methods and SAD phasing.
- **Native-Sulfur Enantiomorph Check:** At 3,000 total ph/refl with only 6 native S atoms/AU ($f'' = 0.56\,e^-$, Cu K-$\alpha$), the single remaining binary hand bit achieves **`Z = 49.27 σ`** (vs. `49.34 σ` oracle).

---

## 4. Honest Gaps to Close Before Journal Submission

To withstand peer review in *Acta Crystallographica A*, *Physical Review Letters*, or *Nature Methods*, the manuscript should clearly address four remaining items:

1. **Global $O(2)$ spectral frame stitching:** Replace the greedy Prim spanning tree with a global $O(2)$ angular-synchronization stitcher across overlapping frames to eliminate occasional single-bridge flips near the percolation threshold (e.g., the 10% bandwidth Friedel-only point).
2. **Real-space atomic-model & dynamical scattering checks:** Validate the optics with a full **wave-optical propagation simulation** (Fresnel / multislice / Takagi–Taupin) of the grating-to-crystal gap $z$, verifying exact beam divergence tolerance, finite crystal thickness, and 0th-order beam stop geometry for a concrete target (e.g., lysozyme or a $150\text{ Å}$ membrane protein).
3. **Formal proofs & Cramér–Rao Lower Bound (CRLB):** State and prove the exact graph-connectivity, non-separability (Wilson-loop), and rank-2 conic-whitening uniqueness theorems, and plot Panel B's curve directly against the CRLB.
4. **Archive-level prior-art audit:** Check historical *Acta Crystallographica A* (1970–2005) papers by Hoppe, Cowley, Spence, Saldin, Weckert, Hümmer, and Hart for any overlapping optical/electron shearing precedents before claiming formal priority.
5. **Optical table-top proof-of-principle (optional killer figure):** Scaling $a$ up to $\mu\text{m}$ with a visible laser and Ronchi grating on a fabricated periodic phase target would convert a compelling theoretical/numerical paper into a landmark experimental demonstration.

---

## Artifacts Generated

- Simulation code: [stress_test_cdbo.py](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/stress_test_cdbo.py)
- Earlier toy/homometric/VQH-PL verification: [test_crl_pl.py](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/test_crl_pl.py)
- Raw JSON results: [stress_test_v2.json](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/stress_test_v2.json)
- Figures: [cdbo_pr_benchmark.png](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/cdbo_pr_benchmark.png) & [cdbo_pr_scaling_xfel.png](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/cdbo_pr_scaling_xfel.png)
