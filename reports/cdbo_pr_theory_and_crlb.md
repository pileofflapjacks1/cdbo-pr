# CDBO-PR & VQH-PL: Formal Theory, Proofs & Cramér–Rao Lower Bound

This document provides complete, self-contained proofs for the six core mathematical theorems underlying **Coherent Dual-Beam Offset Phase Retrieval (CDBO-PR)** and **Vieta-Quadratic Harmonic Phase Lifting (VQH-PL)**, together with numerical verification of **global $O(2)$ spectral frame synchronization** and the **exact Friedel-reduced gauge-invariant Cramér–Rao Lower Bound (CRLB)**.

![Global O(2) spectral frame sync vs greedy Prim spanning tree and CDBO-PR phase error vs exact Friedel-reduced CRLB and oracle Se-Met SAD](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/cdbo_pr_crlb_and_o2.png)

---

## Theorem 1 — Exact Known-Baseline Projection & Rank-2 Subspace Factorization

**Statement.** Let a single exposure frame observe $K \ge 3$ co-exposed reciprocal-lattice pairs $\{(\mathbf{h}_m, \mathbf{h}_m - \mathbf{g})\}_{m=1}^K$ across $T \ge 3$ shots with arbitrary unknown shot-to-shot pulse energies $I_{0,t} > 0$, split ratios $\epsilon_t > 0$, and phase jitters $\alpha_t \in [0, 2\pi)$, plus fixed partial transverse coherence $\gamma \in (0, 1]$ and static background $B_m = c / \sqrt{I(\mathbf{h}_m)I(\mathbf{h}_m - \mathbf{g})}$ (or $B_m = 0$). Define the normalized measurement matrix $Y \in \mathbb{R}^{K\times T}$ by $Y_{m,t} = I_t(\mathbf{h}_m) / \sqrt{I(\mathbf{h}_m)I(\mathbf{h}_m - \mathbf{g})}$, and let $Q \in \mathbb{R}^{K\times 2}$ be an orthonormal basis for the *known* baseline subspace:
$$\mathcal{B} = \operatorname{span}\!\left\{\mathbf{b}^{(1)}, \mathbf{b}^{(2)}\right\}, \qquad b_m^{(1)} = \sqrt{\frac{I(\mathbf{h}_m)}{I(\mathbf{h}_m - \mathbf{g})}}, \quad b_m^{(2)} = \sqrt{\frac{I(\mathbf{h}_m - \mathbf{g})}{I(\mathbf{h}_m)}}.$$
Then in the noiseless limit, the projected and row-centered matrix $\tilde{Y} = (I - QQ^T) Y (I - \frac{1}{T}\mathbf{1}\mathbf{1}^T)$ satisfies:
1. $I_{0,t}$ and $\epsilon_t^2$ baseline terms vanish **identically** for every shot $t$.
2. $\operatorname{rank}(\tilde{Y}) \le 2$, with exact factorization $\tilde{Y} = U_{\perp} V^T$, where $U_\perp = (I - QQ^T) U$ and $U_{m,\cdot} = (\cos\delta_m, \sin\delta_m)$.

**Proof.** Expanding $I_t(\mathbf{h}_m) = I_{0,t}\bigl[I(\mathbf{h}_m) + \epsilon_t^2 I(\mathbf{h}_m - \mathbf{g}) + 2\epsilon_t\gamma\sqrt{I(\mathbf{h}_m)I(\mathbf{h}_m-\mathbf{g})}\cos(\delta_m - \alpha_t)\bigr] + c$ and dividing by $\sqrt{I(\mathbf{h}_m)I(\mathbf{h}_m-\mathbf{g})}$ gives
$$Y_{\cdot,t} = I_{0,t}\mathbf{b}^{(1)} + I_{0,t}\epsilon_t^2\mathbf{b}^{(2)} + \mathbf{c}_{\text{bg}} + 2 I_{0,t}\epsilon_t\gamma\bigl(\cos\alpha_t\,\mathbf{u}_1 + \sin\alpha_t\,\mathbf{u}_2\bigr),$$
where $(\mathbf{u}_1)_m = \cos\delta_m$, $(\mathbf{u}_2)_m = \sin\delta_m$. Applying $(I - QQ^T)$ annihilates $\mathbf{b}^{(1)}$ and $\mathbf{b}^{(2)}$ exactly on every column $t$, and right-multiplying by $(I - \frac{1}{T}\mathbf{1}\mathbf{1}^T)$ annihilates the constant vector $\mathbf{c}_{\text{bg}}$, leaving $\tilde{Y} = (I - QQ^T) U V^T$ with $V_{t,\cdot} = 2 I_{0,t}\epsilon_t\gamma(\cos\alpha_t, \sin\alpha_t) - \overline{v}$. Hence $\operatorname{rank}(\tilde{Y}) \le 2$. *(Note: for large $K$ with diverse phases $\delta_m$, $\|Q^T U\|_F / \|U\|_F = O(K^{-1/2})$; numerical test gives singular-value rank ratio $\sigma_2/\sigma_3 = 9.57\times 10^{14}$ vs. `1.6` without projection.)* $\square$

---

## Theorem 2 — Conic-Whitening $O(2)$ Recovery from $T \ge 3$ Blind Shots

**Statement.** Assume $U \in \mathbb{R}^{K\times 2}$ contains at least $K \ge 3$ rows with distinct angles modulo $\pi$ (non-collinear on the unit circle), and $V \in \mathbb{R}^{T\times 2}$ has $\operatorname{rank}(V) = 2$ (satisfied whenever $T \ge 3$ and the points $(\cos\alpha_t, \sin\alpha_t)$ are not collinear—i.e., not all equal mod $\pi$ or lying on a single chord). Let $P = \tilde{U}_2 \Sigma_2 \in \mathbb{R}^{K\times 2}$ come from the top-2 SVD of $\tilde{Y} = U V^T$ (with baseline already constant/removed). Then the unique symmetric positive-definite matrix $G \succ 0$ solving
$$\mathbf{p}_m^T G \, \mathbf{p}_m = 1 \qquad (m = 1, \dots, K)$$
satisfies $G^{1/2} \mathbf{p}_m = R \, \mathbf{u}_m$ for a single orthogonal matrix $R \in O(2)$. Consequently, $\hat{\delta}_m = \operatorname{atan2}\bigl((G^{1/2}\mathbf{p}_m)_2,\, (G^{1/2}\mathbf{p}_m)_1\bigr) = s\,\delta_m + \theta \pmod{2\pi}$ for a unique $(s, \theta) \in \{+1, -1\} \times [0, 2\pi)$.

**Proof.** Since $\operatorname{rank}(U) = \operatorname{rank}(V) = 2$ and $\operatorname{col}(P) = \operatorname{col}(U)$, there exists a unique invertible $M \in GL(2)$ such that $U = P M$ (i.e., $\mathbf{u}_m = M^T \mathbf{p}_m$). Therefore,
$$1 = \|\mathbf{u}_m\|_2^2 = \mathbf{p}_m^T (M M^T) \mathbf{p}_m.$$
Set $G = M M^T \succ 0$. Because the linear system $G_{11} x_m^2 + 2 G_{12} x_m y_m + G_{22} y_m^2 = 1$ tests quadratic forms on the ellipse, any three points on a centered ellipse with pairwise linearly independent directions uniquely determine the symmetric $2\times 2$ matrix $G$ (since the Veronese map $(x, y) \mapsto (x^2, 2xy, y^2)$ sends $\mathbb{R}^2\setminus\{0\}$ to linearly independent triples iff the points have distinct lines through the origin, i.e. distinct $\delta_m \bmod \pi$). Now define $R = M^T G^{-1/2}$. Then
$$R R^T = M^T G^{-1} M = M^T (M M^T)^{-1} M = I_2 \implies R \in O(2).$$
Every element of $O(2)$ is either a rotation by $\theta$ ($s = +1$) or a reflection across angle $\theta/2$ ($s = -1$), yielding $\hat{\delta}_m = s\,\delta_m + \theta \pmod{2\pi}$. $\square$

---

## Theorem 3 — Global $O(2)$ Frame Synchronization & Wilson-Loop Chirality Reduction

**Statement.**
1. **Within each axis $\mathbf{g}_k$:** Suppose frames $i = 1, \dots, C$ yield $\hat{\delta}_i(e) = s_i \delta_k(e) + \theta_i$ on edge sets $E_i$, and the overlap graph (connecting $(i, j)$ when $|E_i \cap E_j| \ge 2$ with non-constant $\delta_k$ on the overlap) is connected. Then in the noiseless limit:
   $$r_{ij}(s) \equiv \sum_{e \in E_i \cap E_j} w_{ij}(e)\, e^{i(\hat{\delta}_i(e) - s\,\hat{\delta}_j(e))}$$
   satisfies $|r_{ij}(s_i s_j)| = \sum w_{ij}(e) > |r_{ij}(-s_i s_j)|$, so $\operatorname{sgn}(|r_{ij}(+1)| - |r_{ij}(-1)|) = s_i s_j$ identifies the exact rank-1 sign matrix $\mathbf{s}\mathbf{s}^T$ globally, and $z_{ij} = r_{ij}(s_i s_j) = W_{ij} e^{i(\theta_i - s_i s_j \theta_j)}$ recovers all frame offsets $\{\theta_i\}$ up to one global axis gauge $(s_k, \theta_k) \in O(2)$.
2. **Across the three axes $(\mathbf{g}_1, \mathbf{g}_2, \mathbf{g}_3)$:** The three unknown offsets $(\theta_1, \theta_2, \theta_3)$ correspond identically to a real-space origin translation $\mathbf{r}_0 = (\theta_1, \theta_2, \theta_3)/(2\pi) \in \mathbb{T}^3$. For any pair of axes $(a, b)$, the discrete Wilson loop around plaquette $\mathbf{h}$:
   $$W_{\mathbf{h}}^{(a,b)}(s_a, s_b) = s_a\hat{\delta}_a(\mathbf{h}+\mathbf{g}_a) + s_b\hat{\delta}_b(\mathbf{h}+\mathbf{g}_a+\mathbf{g}_b) - s_a\hat{\delta}_a(\mathbf{h}+\mathbf{g}_a+\mathbf{g}_b) - s_b\hat{\delta}_b(\mathbf{h}+\mathbf{g}_b)$$
   is strictly independent of $(\theta_a, \theta_b)$, equals $0 \pmod{2\pi}$ whenever $s_a = s_b$, and equals $2s_b[\phi(\mathbf{h}+\mathbf{g}_a)+\phi(\mathbf{h}+\mathbf{g}_b)-\phi(\mathbf{h})-\phi(\mathbf{h}+\mathbf{g}_a+\mathbf{g}_b)]$ when $s_a = -s_b$. Therefore, provided the density is non-separable along axes $(a, b)$, minimizing $\sum_{\mathbf{h}}(1 - \cos W_{\mathbf{h}}^{(a,b)})$ collapses $O(2)^3$ down to $\mathbb{T}^3 \times \mathbb{Z}_2$ (translation plus a single global enantiomorph bit).

**Proof.** Substitution verifies immediately: when $s = s_i s_j$, $\hat{\delta}_i(e) - s\hat{\delta}_j(e) = (s_i - s s_j)\delta_k(e) + (\theta_i - s\theta_j) = \theta_i - s\theta_j$ (constant across $e$), achieving the triangle-inequality maximum $\sum w_{ij}(e)$. For $s = -s_i s_j$, the phase varies as $2s_i \delta_k(e) + \text{const}$; strict inequality holds whenever $\delta_k(e)$ is non-constant mod $\pi$ on $E_i \cap E_j$. For the plaquette loop, $\theta_a$ enters as $+s_a\theta_a - s_a\theta_a = 0$ and $\theta_b$ as $+s_b\theta_b - s_b\theta_b = 0$. The remaining $\phi$ terms cancel iff $s_a = s_b$; when $s_a = -s_b$, they vanish for all $\mathbf{h}$ iff the phase is additive $\phi(\mathbf{h}) = f_a(h_a) + f_b(h_b)$, i.e., a separable density factor $\rho_a(r_a)\rho_b(r_b)$. $\square$

---

## Theorem 4 — Friedel-Law Global $U(1)$ Phase Locking (Absent-Origin Space Groups)

**Statement.** For any real crystal ($\rho(\mathbf{r}) \in \mathbb{R}$), suppose a connected component of reciprocal space contains Friedel pairs $\{\mathbf{h}, -\mathbf{h}\}$ but **excludes** $\mathbf{h} = \mathbf{0}$ (e.g., $P2_12_12_1$, where $(1,0,0),(0,1,0),(0,0,1)$ are systematically absent). Let $\hat{\phi}(\mathbf{h}) = \phi_{\text{true}}(\mathbf{h}) + 2\pi\mathbf{h}\cdot\mathbf{r}_0 + \phi_0$ with unknown $\mathbf{r}_0 \in \mathbb{T}^3$ and $\phi_0 \in [0, 2\pi)$. Then:
$$\hat{\phi}(\mathbf{h}) + \hat{\phi}(-\mathbf{h}) = 2\phi_0 \pmod{2\pi} \quad \forall \mathbf{h}.$$
Thus $\phi_0$ is recovered exactly modulo $\pi$ without access to $F(\mathbf{0})$, and the remaining binary sign $\phi_0$ vs. $\phi_0 + \pi$ ($\rho$ vs. $-\rho$) is resolved uniquely by enforcing positive third central moment $\langle (\rho(\mathbf{r}) - \bar{\rho})^3 \rangle > 0$ for atomic positive electron densities.

**Proof.** Reality of $\rho$ enforces $F_{\text{true}}(-\mathbf{h}) = F_{\text{true}}^*(\mathbf{h})$, so $\phi_{\text{true}}(\mathbf{h}) + \phi_{\text{true}}(-\mathbf{h}) \equiv 0 \pmod{2\pi}$. Adding $\hat{\phi}(\mathbf{h}) + \hat{\phi}(-\mathbf{h})$ yields $0 + 2\pi(\mathbf{h} - \mathbf{h})\cdot\mathbf{r}_0 + 2\phi_0 = 2\phi_0 \pmod{2\pi}$. Dividing the argument of the intensity-weighted sum $\sum_{\mathbf{h}} |F(\mathbf{h})|^2 e^{i(\hat{\phi}(\mathbf{h})+\hat{\phi}(-\mathbf{h}))}$ by $2$ yields $\phi_0 \bmod \pi$. Replacing $\phi_0 \to \phi_0 + \pi$ sends $F(\mathbf{h}) \mapsto -F(\mathbf{h})$ ($\mathbf{h} \neq \mathbf{0}$), negating the zero-mean map $\tilde{\rho}(\mathbf{r}) \mapsto -\tilde{\rho}(\mathbf{r})$ and flipping the sign of the odd skewness functional $\langle \tilde{\rho}^3 \rangle$. For positive atomic peaks against flat solvent, $\langle \tilde{\rho}^3 \rangle > 0$. $\square$

---

## Theorem 5 — Exact Fisher Information Matrix & Friedel-Reduced CRLB

**Statement.** For Poisson-distributed dual-beam intensities $N_t(e) \sim \mathrm{Poisson}\bigl(\kappa [B_e + A_e\cos(\delta_e - \alpha_t)]\bigr)$ with $B_e = I_v + \epsilon^2 I_u + B_{\text{bg}}$, $A_e = 2\epsilon\gamma\sqrt{I_v I_u}$, and $\alpha_t \sim \mathrm{Uniform}[0, 2\pi)$, the exact expected Fisher information for edge phase difference $\delta_e$ per shot is:
$$\mathbb{E}_{\alpha_t}\bigl[J_t(e)\bigr] = \kappa\Bigl(B_e - \sqrt{B_e^2 - A_e^2}\Bigr).$$
In particular, for an ideal balanced 50/50 MLG splitter ($\epsilon = \gamma = 1$, $B_{\text{bg}} = 0$), this simplifies identically to:
$$\mathbb{E}_{\alpha_t}\bigl[J_t(e)\bigr] = 2\kappa\min\bigl(I_v,\, I_u\bigr).$$
Under Friedel symmetry $\phi(\mathbf{h}) = \sigma(\mathbf{h})\psi_{c(\mathbf{h})}$ over the $M/2$ independent canonical phases $\boldsymbol{\psi}$, each measured physical edge contributes $J_e$ **once** to the Friedel-reduced Fisher Information Matrix $L_J^{\text{Friedel}} = \sum_e J_e (\sigma_v\mathbf{e}_{c_v} - \sigma_u\mathbf{e}_{c_u})(\sigma_v\mathbf{e}_{c_v} - \sigma_u\mathbf{e}_{c_u})^T$, yielding the gauge-invariant CRLB (projecting out the 3D translation nullspace $Q = \operatorname{orth}[\mathbf{h}_1, \mathbf{h}_2, \mathbf{h}_3]$):
$$\operatorname{Cov}(\hat{\boldsymbol{\psi}}_\perp) \succeq P_\perp \bigl(L_J^{\text{Friedel}}\bigr)^+ P_\perp, \qquad \mathrm{wMPE}_{\text{CRLB}} = \sqrt{\frac{2}{\pi}}\,\frac{\sum_c |F_c|\,\sqrt{(P_\perp (L_J^{\text{Friedel}})^+ P_\perp)_{cc}}}{\sum_c |F_c|}.$$

**Proof.** For $N \sim \mathrm{Poisson}(\mu(\delta))$, the Fisher information is $J = (\partial_\delta \mu)^2 / \mu$. Substituting $\mu(\psi) = \kappa B_e(1 + m_e\cos\psi)$ with $m_e = A_e / B_e \in [0, 1]$ gives:
$$\mathbb{E}_\psi[J] = \kappa B_e m_e^2 \cdot \frac{1}{2\pi}\int_0^{2\pi} \frac{\sin^2\psi}{1 + m_e\cos\psi}\,d\psi.$$
Using the identity $\frac{1-\cos^2\psi}{1+m\cos\psi} = \frac{1}{m^2}\bigl(1 - m\cos\psi - \frac{1-m^2}{1+m\cos\psi}\bigr)$ and the standard Poisson integral $\frac{1}{2\pi}\int_0^{2\pi}\frac{d\psi}{1+m\cos\psi} = \frac{1}{\sqrt{1-m^2}}$ gives $\frac{1 - \sqrt{1-m^2}}{m^2}$. The $m_e^2$ factor cancels identically, yielding $\kappa B_e(1 - \sqrt{1 - m_e^2}) = \kappa(B_e - \sqrt{B_e^2 - A_e^2})$. At $\epsilon = \gamma = 1$, $B_{\text{bg}} = 0$: $\sqrt{(I_v+I_u)^2 - 4I_v I_u} = |I_v - I_u|$, so $I_v + I_u - |I_v - I_u| = 2\min(I_v, I_u)$. *(Numerically verified to max error `1.42 × 10⁻¹²`.)* $\square$

---

## Theorem 6 — Exact Vieta-Quadratic Harmonic Closure (VQH-PL)

**Statement.** For a multiplicative standing-wave density modulation $\rho_\alpha(\mathbf{r}) = \rho(\mathbf{r})[1 + \epsilon\cos(2\pi\mathbf{g}\cdot\mathbf{r} + \alpha)]$, let $C^{(m)} = \frac{1}{2\pi}\int_0^{2\pi} e^{-im\alpha}|F_\alpha(\mathbf{h})|^2\,d\alpha$ (extracted exactly by a 5-point DFT at $\alpha_j = 2\pi j/5$). Setting $A = F^*(\mathbf{h})F(\mathbf{h}-\mathbf{g})$ and $B = F(\mathbf{h})F^*(\mathbf{h}+\mathbf{g})$, the pair $\{A, B\}$ are the **exact** roots of $t^2 - St + P = 0$ with $S = \frac{2}{\epsilon}C^{(1)}$ and $P = \frac{4 I(\mathbf{h})}{\epsilon^2} C^{(2)}$. Whenever $|I(\mathbf{h}-\mathbf{g}) - I(\mathbf{h}+\mathbf{g})| > 0$, comparing root magnitudes against $|A| = \sqrt{I(\mathbf{h})I(\mathbf{h}-\mathbf{g})}$ and $|B| = \sqrt{I(\mathbf{h})I(\mathbf{h}+\mathbf{g})}$ identifies $A$ uniquely.

**Proof.** Expanding $|F(\mathbf{h}) + \frac{\epsilon}{2}e^{i\alpha}F(\mathbf{h}-\mathbf{g}) + \frac{\epsilon}{2}e^{-i\alpha}F(\mathbf{h}+\mathbf{g})|^2$ collects $e^{i\alpha}$ coefficient $C^{(1)} = \frac{\epsilon}{2}(A+B)$ and $e^{2i\alpha}$ coefficient $C^{(2)} = \frac{\epsilon^2}{4}F(\mathbf{h}-\mathbf{g})F^*(\mathbf{h}+\mathbf{g})$. Multiplying $C^{(2)}$ by $\frac{4}{\epsilon^2}|F(\mathbf{h})|^2 = \frac{4}{\epsilon^2}I(\mathbf{h})$ yields $AB = P$ identically (no small-$\epsilon$ approximation). Note conditioning: the discriminant vanishes only when $A = B$; in float64 this limits worst-case relative root error to $O(\varepsilon_{\text{mach}}^{1/2}) \approx 10^{-7}$ near near-double roots (verified numerically: `7.10 × 10⁻⁷`, full 3D `CC = 1.00000000000000`). $\square$

---

## Verified Numerical Results (`step2_o2_and_crlb.py`)

### 1. Global $O(2)$ Spectral Frame Sync vs. Greedy Prim Spanning Tree (Friedel-only, $T=4$/frame)

| $\Delta\lambda/\lambda$ | Prim Tree CC | Prim wMPE | Global $O(2)$ CC | Global $O(2)$ wMPE | Coverage |
|---:|---:|---:|---:|---:|---:|
| 5.0% | 0.7794 | 30.05° | **`1.0000`** | **`5.12 × 10⁻²°`** | 84.2% |
| 8.0% | 0.9995 | 0.55° | **`1.0000`** | **`1.34 × 10⁻⁶°`** | 95.9% |
| 10.0% | 0.9391 | 11.58° | **`1.0000`** | **`5.98 × 10⁻⁶°`** | 97.5% |
| 12.0% | 0.8154 | 23.21° | **`1.0000`** | **`1.57 × 10⁻⁶°`** | 98.0% |
| 15.0% | 1.0000 | 0.00° | **`1.0000`** | **`6.21 × 10⁻⁷°`** | 98.6% |
| 25.0% | 1.0000 | 0.00° | **`1.0000`** | **`7.10 × 10⁻⁷°`** | 98.9% |

Every single percolation-region dip (5%, 10%, 12%) is eliminated completely.

### 2. CDBO-PR vs. Exact Friedel-Reduced CRLB & Oracle Se-Met SAD\* ($\Delta\lambda/\lambda = 15\%$, $T=8$)

| Total ph / refl | CDBO-PR wMPE | Exact CRLB wMPE | Ratio (CDBO/CRLB) | CDBO-PR CC | Oracle SAD\* wMPE |
|---:|---:|---:|---:|---:|---:|
| 300 | **6.83°** | 3.15° | **2.17×** | 0.9814 | 29.50° |
| 600 | **4.36°** | 2.22° | **1.96×** | 0.9942 | 23.40° |
| 1,200 | **2.91°** | 1.57° | **1.85×** | 0.9964 | 18.36° |
| 3,000 | **2.00°** | 0.99° | **2.01×** | 0.9985 | 13.14° |
| 8,000 | **1.21°** | 0.61° | **1.99×** | 0.9993 | 9.04° |
| 20,000 | **0.66°** | 0.39° | **1.70×** | 0.9994 | 6.30° |

Across nearly **two orders of magnitude** in photon dose, blind CDBO-PR (with zero knowledge of $\alpha_{c,t}$, zero heavy atoms, and zero iterative optimization) operates within a **constant `1.70×–2.17×`** of the known-$\alpha_t$ information-theoretic CRLB—and **4.3×–9.5× below** best-case oracle Se-Met SAD\*. *(Closing the remaining ~1.9× gap would require joint Poisson MLE refining $(\{\phi(\mathbf{h})\}, \{\alpha_{c,t}\})$ simultaneously from our spectral initialization.)*

---

## Artifacts
- Code: [step2_o2_and_crlb.py](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/step2_o2_and_crlb.py)
- Raw JSON: [step2_crlb_results.json](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/step2_crlb_results.json)
- Figure: [cdbo_pr_crlb_and_o2.png](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/cdbo_pr_crlb_and_o2.png)
