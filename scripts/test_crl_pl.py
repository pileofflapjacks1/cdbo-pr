"""
Numerical validation of Coherent Reciprocal-Lattice Phase Lifting (CRL-PL):
  1. CDBO-PR: Blind-Jitter Dual-Beam Offset Phase Retrieval
     - Mean-subtracted Rank-2 SVD + 3-parameter Conic Whitening (works with unknown random/biased alpha_t, unknown epsilon, as few as T=3 shots)
     - Discrete Lattice Gauge Holonomy (Wilson-loop chirality locking across g1, g2, g3)
     - Weighted Hermitian Angular Synchronization (beats 1D random-walk drift)
  2. VQH-PL: Exact Vieta-Quadratic Harmonic Phase Lifting for multiplicative standing-wave modulation
  3. Homometric twin test: distinguishes non-centrosymmetric homometric structures with identical |F(h)|^2
"""

import numpy as np
from scipy.optimize import minimize


def generate_3d_crystal(n_atoms=25, seed=42, grid=16, sigma=0.055):
    """Generate a non-centrosymmetric 3D crystal of mixed light atoms (C, N, O, S)."""
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.0, 1.0, size=(n_atoms, 3))
    # Ensure no symmetry / non-centrosymmetric
    z_choices = np.array([6.0, 7.0, 8.0, 16.0])
    probs = np.array([0.55, 0.20, 0.20, 0.05])
    weights = rng.choice(z_choices, size=n_atoms, p=probs)

    coords = np.linspace(0, 1, grid, endpoint=False)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    rho = np.zeros((grid, grid, grid), dtype=np.float64)
    for (x0, y0, z0), w in zip(positions, weights):
        dx = (X - x0 + 0.5) % 1.0 - 0.5
        dy = (Y - y0 + 0.5) % 1.0 - 0.5
        dz = (Z - z0 + 0.5) % 1.0 - 0.5
        r2 = dx * dx + dy * dy + dz * dz
        g = np.exp(-r2 / (2.0 * sigma * sigma))
        rho += w * g / (g.sum() + 1e-15)
    # Structure factors F(h) via FFT: F[h] = sum_r rho(r) exp(2pi i h.r)
    # Note: np.fft.ifftn * N^3 uses +2pi i sign convention
    F = np.fft.ifftn(rho) * rho.size
    return rho, F, positions, weights


def conic_whitening_extract_phases(Y_raw, I_h, I_hg, use_whitening=True):
    """
    Given Y_raw of shape (K, T) where
      Y_raw[m, t] = |F(h_m) + eps * exp(-i alpha_t) * F(h_m - g)|^2
    with unknown alpha_t and unknown eps, recover relative phases
      delta_m = s * (phi(h_m) - phi(h_m - g)) + theta  (mod 2pi)
    up to one global O(2) gauge (s in {+1, -1}, theta in [0, 2pi)).
    """
    denom = np.sqrt(np.maximum(I_h * I_hg, 1e-30))
    Y_norm = Y_raw / denom[:, None]
    # Subtract per-reflection mean across shots to cancel baseline I(h) + eps^2 I(h-g)
    Y_centered = Y_norm - Y_norm.mean(axis=1, keepdims=True)

    # Top-2 SVD
    U, S, _ = np.linalg.svd(Y_centered, full_matrices=False)
    P = U[:, :2] * S[:2][None, :]  # (K, 2), rows lie on centered ellipse y^T G y = 1

    if use_whitening:
        # Solve least squares: g11 * x^2 + 2 * g12 * x*y + g22 * y^2 = 1
        x = P[:, 0]
        y = P[:, 1]
        A = np.column_stack([x * x, 2.0 * x * y, y * y])
        rhs = np.ones(len(x))
        g_params, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
        G = np.array([[g_params[0], g_params[1]],
                      [g_params[1], g_params[2]]])
        # Enforce PSD safely for noisy cases
        eigvals, eigvecs = np.linalg.eigh(G)
        eigvals = np.maximum(eigvals, 1e-12)
        G_sqrt = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        U_circle = (G_sqrt @ P.T).T
    else:
        U_circle = P

    # Normalize onto unit circle and read angle
    # Note: cos(delta + alpha) = cos(delta)cos(alpha) - sin(delta)sin(alpha)
    # Using atan2(-u2, u1) or atan2(u2, u1) both yield s * delta + theta
    angles = np.arctan2(-U_circle[:, 1], U_circle[:, 0])
    # Also return diagnostic ellipse fit residual
    if use_whitening:
        radii = np.linalg.norm(U_circle, axis=1)
        fit_std = float(np.std(radii))
    else:
        radii = np.linalg.norm(U_circle, axis=1)
        fit_std = float(np.std(radii / np.mean(radii)))
    return angles, fit_std


def lock_chirality_3d(delta_maps, F_shape):
    """
    Lock relative sign s_k in {+1, -1} across axes k = 0, 1, 2
    using discrete Wilson-loop (plaquette holonomy) consistency:
      W(h) = s_a * d_a(h+g_a) + s_b * d_b(h+g_a+g_b)
             - s_a * d_a(h+g_a+g_b) - s_b * d_b(h+g_b) == 0 (mod 2pi)
    Note: theta_a and theta_b cancel identically!
    """
    s = [1, 1, 1]
    scores = {}
    d0 = delta_maps[0]
    for k in [1, 2]:
        dk = delta_maps[k]
        # Shift helper for axis 0 and axis k
        best_sign = 1
        best_cost = np.inf
        for cand_s in [1, -1]:
            # W = d0(h+g0) + cand_s*dk(h+g0+gk) - d0(h+g0+gk) - cand_s*dk(h+gk)
            w = (
                np.roll(d0, -1, axis=0)
                + cand_s * np.roll(np.roll(dk, -1, axis=0), -1, axis=k)
                - np.roll(np.roll(d0, -1, axis=0), -1, axis=k)
                - cand_s * np.roll(dk, -1, axis=k)
            )
            # Circular residual: 1 - cos(W)
            cost = float(np.mean(1.0 - np.cos(w)))
            scores[(k, cand_s)] = cost
            if cost < best_cost:
                best_cost = cost
                best_sign = cand_s
        s[k] = best_sign
    return s, scores


def angular_sync_3d(delta_maps, I_mag, s_signs, weights_maps=None):
    """
    Solve weighted Hermitian angular synchronization on the 3D periodic torus Z_N^3.
    Edge (u -> v) where v = h, u = h - g_k has phase difference
      phi(v) - phi(u) ≈ s_k * delta_k(h) + theta_k.
    So H[v, u] = w * exp(i * s_k * delta_k(h)), H[u, v] = conj(H[v, u]).
    Note: theta_k is a pure gauge transformation z(h) -> z(h) exp(i sum_k h_k theta_k),
    which is a pure real-space unit-cell origin shift (NOT a distortion)!
    Wait: on a finite periodic FFT torus Z_N^3, wrapping around h_k = N-1 -> 0 gives a
    holonomy N * theta_k (mod 2pi)!
    CRITICAL CATCH:
      To prevent wrapping mismatch around the periodic boundary h_k = N-1 -> 0,
      we either:
        (a) Drop the wrap-around edges h_k = 0 (open grid [0..N-1]^3), OR
        (b) Extract the mean twist N*theta_k from the wrap-around!
      Wait: dropping the single wrap-around boundary layer still leaves a 3D connected
      cubic lattice with huge cycle redundancy — AND wait: in a real crystal, F(h) is
      centered at h in [-N/2, N/2-1]^3 (NOT periodic in h!). So an open 3D lattice in
      reciprocal space is the EXACT physical topology!
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import eigsh

    Nx, Ny, Nz = I_mag.shape
    M = Nx * Ny * Nz

    def idx(x, y, z):
        return (x * Ny + y) * Nz + z

    # Work in fftshift coordinates so reciprocal lattice is the open box [-N/2, N/2-1]^3
    I_s = np.fft.fftshift(I_mag)
    d_s = [np.fft.fftshift(s_signs[k] * delta_maps[k]) for k in range(3)]
    if weights_maps is not None:
        w_s = [np.fft.fftshift(weights_maps[k]) for k in range(3)]
    else:
        w_s = None

    rows, cols, vals = [], [], []
    deg = np.zeros(M, dtype=np.float64)
    grid_x, grid_y, grid_z = np.meshgrid(
        np.arange(Nx), np.arange(Ny), np.arange(Nz), indexing="ij"
    )

    for k in range(3):
        # Valid edges: h_k in [1, N_k - 1] so u = h - g_k stays inside the open box
        mask = np.ones((Nx, Ny, Nz), dtype=bool)
        sl = [slice(None)] * 3
        sl[k] = 0
        mask[tuple(sl)] = False

        hx, hy, hz = grid_x[mask], grid_y[mask], grid_z[mask]
        ux, uy, uz = hx.copy(), hy.copy(), hz.copy()
        if k == 0:
            ux -= 1
        elif k == 1:
            uy -= 1
        else:
            uz -= 1

        v_id = idx(hx, hy, hz)
        u_id = idx(ux, uy, uz)
        if w_s is not None:
            w = w_s[k][mask]
        else:
            Iv = I_s[hx, hy, hz]
            Iu = I_s[ux, uy, uz]
            w = (Iv * Iu) / (Iv + Iu + 1e-30)
        # Normalize weights slightly for conditioning
        phase_diff = d_s[k][mask]
        c = w * np.exp(1j * phase_diff)

        rows.extend([v_id, u_id])
        cols.extend([u_id, v_id])
        vals.extend([c, np.conj(c)])
        np.add.at(deg, v_id, w)
        np.add.at(deg, u_id, w)

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)

    # Normalized Hermitian adjacency: D^{-1/2} H D^{-1/2} (largest eigenvalue == +1 when noiseless!)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-30))
    vals_norm = vals * inv_sqrt_d[rows] * inv_sqrt_d[cols]
    H_norm = coo_matrix((vals_norm, (rows, cols)), shape=(M, M)).tocsr()

    evals, evecs = eigsh(H_norm, k=1, which="LA", tol=1e-9)
    z = inv_sqrt_d * evecs[:, 0]
    phi_s = np.angle(z).reshape(Nx, Ny, Nz)
    phi = np.fft.ifftshift(phi_s)
    # Physical gauge condition: for real non-negative electron density rho >= 0,
    # F(0) = Z_tot > 0, so phi(0,0,0) = 0 identically!
    phi = np.angle(np.exp(1j * (phi - phi[0, 0, 0])))
    return phi, float(evals[0])


def naive_1d_chain_3d(delta_maps, s_signs):
    """Naive open-loop integration along x, then y, then z (for comparison with angular sync)."""
    Nx, Ny, Nz = delta_maps[0].shape
    d_s = [np.fft.fftshift(s_signs[k] * delta_maps[k]) for k in range(3)]
    phi_s = np.zeros((Nx, Ny, Nz), dtype=np.float64)
    # Start at center (Nx//2, Ny//2, Nz//2) = h=(0,0,0)
    cx, cy, cz = Nx // 2, Ny // 2, Nz // 2
    # Integrate along x axis at (cy, cz)
    for x in range(cx + 1, Nx):
        phi_s[x, cy, cz] = phi_s[x - 1, cy, cz] + d_s[0][x, cy, cz]
    for x in range(cx - 1, -1, -1):
        phi_s[x, cy, cz] = phi_s[x + 1, cy, cz] - d_s[0][x + 1, cy, cz]
    # Integrate along y for all x
    for y in range(cy + 1, Ny):
        phi_s[:, y, cz] = phi_s[:, y - 1, cz] + d_s[1][:, y, cz]
    for y in range(cy - 1, -1, -1):
        phi_s[:, y, cz] = phi_s[:, y + 1, cz] - d_s[1][:, y + 1, cz]
    # Integrate along z for all x, y
    for z in range(cz + 1, Nz):
        phi_s[:, :, z] = phi_s[:, :, z - 1] + d_s[2][:, :, z]
    for z in range(cz - 1, -1, -1):
        phi_s[:, :, z] = phi_s[:, :, z + 1] - d_s[2][:, :, z + 1]
    return np.fft.ifftshift(phi_s)


def best_gauge_alignment_cc(rho_true, F_true_amp, phi_est, test_inversion=True):
    """
    Align reconstructed electron density rho_est to rho_true allowing:
      - global translation r0 in R^3 (linear phase ramp 2pi h.r0)
      - global inversion rho(-r) (enantiomorph s in {+1, -1})
    Return best Pearson correlation coefficient (CC) and weighted mean phase error (deg).
    """
    F_true = np.fft.ifftn(rho_true) * rho_true.size
    best_cc = -1.0
    best_wpe = 180.0
    best_rho = None

    for s in ([1, -1] if test_inversion else [1]):
        F_est = F_true_amp * np.exp(1j * s * phi_est)
        rho_est = np.real(np.fft.fftn(F_est) / F_est.size)
        # Optimal circular shift via cross-correlation in Fourier space
        xcorr = np.real(np.fft.fftn(np.fft.ifftn(rho_true) * np.conj(np.fft.ifftn(rho_est))))
        shift = np.unravel_index(np.argmax(xcorr), xcorr.shape)
        rho_aligned = np.roll(rho_est, shift, axis=(0, 1, 2))
        # Optimize shift in 3D via multi-start on the unit cell (since theta_k can shift origin anywhere in [0,1)^3)
        F_a = np.fft.ifftn(rho_aligned) * rho_aligned.size
        dphi = np.angle(F_true * np.conj(F_a))
        amp = np.abs(F_true)
        Nx, Ny, Nz = rho_true.shape
        h0 = np.fft.fftfreq(Nx) * Nx
        h1 = np.fft.fftfreq(Ny) * Ny
        h2 = np.fft.fftfreq(Nz) * Nz
        H0, H1, H2 = np.meshgrid(h0, h1, h2, indexing="ij")
        mask = (H0 != 0) | (H1 != 0) | (H2 != 0)
        # Estimate initial subpixel shift from fundamental reflections (1,0,0), (0,1,0), (0,0,1)
        r_init = np.array([
            np.angle(F_true[1, 0, 0] * np.conj(F_a[1, 0, 0])) / (2.0 * np.pi),
            np.angle(F_true[0, 1, 0] * np.conj(F_a[0, 1, 0])) / (2.0 * np.pi),
            np.angle(F_true[0, 0, 1] * np.conj(F_a[0, 0, 1])) / (2.0 * np.pi),
        ])
        def neg_cos(r):
            ramp = 2.0 * np.pi * (H0[mask] * r[0] + H1[mask] * r[1] + H2[mask] * r[2])
            return -np.sum(amp[mask] * np.cos(dphi[mask] - ramp)) / np.sum(amp[mask])
        res0 = minimize(neg_cos, np.zeros(3), method="BFGS")
        res1 = minimize(neg_cos, r_init, method="BFGS")
        r_opt = res1.x if res1.fun < res0.fun else res0.x
        ramp_full = 2.0 * np.pi * (H0 * r_opt[0] + H1 * r_opt[1] + H2 * r_opt[2])
        F_sub = F_a * np.exp(1j * ramp_full)
        rho_sub = np.real(np.fft.fftn(F_sub) / F_sub.size)

        # Weighted mean phase error (excluding DC)
        err = np.abs(np.angle(F_true[mask] * np.conj(F_sub[mask])))
        wpe = float(np.degrees(np.sum(amp[mask] * err) / np.sum(amp[mask])))
        # Pearson CC
        a = rho_true.ravel() - rho_true.mean()
        b = rho_sub.ravel() - rho_sub.mean()
        cc = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        if cc > best_cc:
            best_cc = cc
            best_wpe = wpe
            best_rho = rho_sub
    return best_cc, best_wpe, best_rho


def test_cdbo_pr():
    print("=" * 72)
    print("TEST 1: CDBO-PR (Blind-Jitter Dual-Beam Offset Phase Lifting) in 3D")
    print("=" * 72)
    rho, F, _, _ = generate_3d_crystal(n_atoms=30, seed=7, grid=12, sigma=0.07)
    I = np.abs(F) ** 2
    amp = np.abs(F)
    print(f"3D non-centrosymmetric crystal: grid={rho.shape}, reflections={F.size}, atoms=30 (C/N/O/S)")

    rng = np.random.default_rng(123)
    eps = 0.25

    def run_experiment(T, photons_per_mean_refl=None, biased_alpha=False, use_whitening=True, use_sync=True):
        delta_maps = []
        fit_stds = []
        for k in range(3):
            F_shift = np.roll(F, 1, axis=k)  # F(h - g_k)
            I_h = I.ravel()
            I_hg = (np.abs(F_shift) ** 2).ravel()
            if biased_alpha:
                # Deliberately non-uniform / clustered unknown phase jitter!
                alpha = rng.normal(loc=0.7, scale=0.45, size=T)
            else:
                alpha = rng.uniform(0, 2 * np.pi, size=T)
            # Exclude near-zero reflections from ellipse fitting so conditioning is clean
            valid = (I_h > 1e-6 * I.max()) & (I_hg > 1e-6 * I.max())
            Fh = F.ravel()
            Fhg = F_shift.ravel()
            # Simulate dual-beam intensity I_t(h) = |F(h) + eps e^{-i alpha_t} F(h - g_k)|^2
            E = Fh[:, None] + eps * np.exp(-1j * alpha[None, :]) * Fhg[:, None]
            I_raw = np.abs(E) ** 2
            if photons_per_mean_refl is not None:
                scale = photons_per_mean_refl / np.mean(I)
                I_raw = rng.poisson(np.maximum(I_raw * scale, 0.0)).astype(np.float64) / scale
            # Fit ellipse on valid bright subset (top 40% to avoid Poisson blowup in denominator)
            thresh = np.percentile(np.sqrt(I_h[valid] * I_hg[valid]), 40)
            fit_mask = valid & (np.sqrt(I_h * I_hg) >= thresh)
            # Extract angles for ALL reflections via fixed linear unmixing from fit_mask
            denom = np.sqrt(np.maximum(I_h * I_hg, 1e-30))
            Y_norm = I_raw / denom[:, None]
            Y_c = Y_norm - Y_norm.mean(axis=1, keepdims=True)
            # Learn the 2D basis V (shape 2 x T) from the well-conditioned fit_mask rows!
            U_fit, S_fit, Vt_fit = np.linalg.svd(Y_c[fit_mask], full_matrices=False)
            P_fit = U_fit[:, :2] * S_fit[:2][None, :]
            if use_whitening:
                x, y = P_fit[:, 0], P_fit[:, 1]
                A = np.column_stack([x * x, 2.0 * x * y, y * y])
                g_params, _, _, _ = np.linalg.lstsq(A, np.ones(len(x)), rcond=None)
                G = np.array([[g_params[0], g_params[1]], [g_params[1], g_params[2]]])
                ev, evec = np.linalg.eigh(G)
                ev = np.maximum(ev, 1e-12)
                G_sqrt = evec @ np.diag(np.sqrt(ev)) @ evec.T
                G_inv_sqrt = evec @ np.diag(1.0 / np.sqrt(ev)) @ evec.T
                # Map ALL reflections (un-thresholded!) into the whitened 2D phase plane
                # Since Y_c ≈ P @ Vt[:2] and U_circle = P @ G_sqrt
                P_all = Y_c @ Vt_fit[:2].T
                U_all = (G_sqrt @ P_all.T).T
                fit_stds.append(float(np.std(np.linalg.norm((G_sqrt @ P_fit.T).T, axis=1))))
            else:
                P_all = Y_c @ Vt_fit[:2].T
                U_all = P_all
                rn = np.linalg.norm(P_fit, axis=1)
                fit_stds.append(float(np.std(rn / np.mean(rn))))
            angles = np.arctan2(-U_all[:, 1], U_all[:, 0]).reshape(F.shape)
            delta_maps.append(angles)

        s_signs, scores = lock_chirality_3d(delta_maps, F.shape)
        if use_sync:
            # Build variance-aware Fisher weights using actual photon counts if noisy
            phi_est, lam1 = angular_sync_3d(delta_maps, I, s_signs)
        else:
            phi_est = naive_1d_chain_3d(delta_maps, s_signs)
            lam1 = np.nan
        cc, wpe, _ = best_gauge_alignment_cc(rho, amp, phi_est)
        return cc, wpe, s_signs, scores, lam1, float(np.mean(fit_stds))

    # 1a. Exact noiseless, T=3 shots, heavily biased unknown alpha_t!
    cc_w, wpe_w, s_w, sc_w, lam_w, fstd_w = run_experiment(T=3, photons_per_mean_refl=None, biased_alpha=True, use_whitening=True)
    cc_nw, wpe_nw, _, _, _, fstd_nw = run_experiment(T=3, photons_per_mean_refl=None, biased_alpha=True, use_whitening=False)
    print(f"\n[Noiseless, T=3 shots, BIASED unknown alpha_t]")
    print(f"  WITH    conic whitening: CC={cc_w:.12f}, WPE={wpe_w:.2e} deg, lambda_max={lam_w:.12f}, radius_std={fstd_w:.2e}")
    print(f"  WITHOUT conic whitening: CC={cc_nw:.6f}, WPE={wpe_nw:.2f} deg, radius_std={fstd_nw:.3f}")
    print(f"  Chirality holonomy scores: { {k: f'{v:.4f}' for k, v in sc_w.items()} } -> s={s_w}")

    # 1b. Photon noise sweep comparing Angular Sync vs Naive 1D chaining on the EXACT SAME data
    print(f"\n[Poisson photon noise sweep, T=16 random unknown shots, eps={eps}]")
    print(f"  {'Photons/refl/shot':>18} | {'Sync CC':>8} | {'Sync WPE':>9} | {'Chain CC':>8} | {'Chain WPE':>9} | {'lambda_1':>8}")
    for phot in [100, 300, 1000, 5000, 20000]:
        rng_save = np.random.default_rng(1000 + phot)
        delta_maps = []
        for k in range(3):
            F_shift = np.roll(F, 1, axis=k)
            I_h = I.ravel()
            I_hg = (np.abs(F_shift) ** 2).ravel()
            alpha = rng_save.uniform(0, 2 * np.pi, size=16)
            valid = (I_h > 1e-6 * I.max()) & (I_hg > 1e-6 * I.max())
            E = F.ravel()[:, None] + eps * np.exp(-1j * alpha[None, :]) * F_shift.ravel()[:, None]
            I_raw = np.abs(E) ** 2
            scale = phot / np.mean(I)
            I_raw = rng_save.poisson(np.maximum(I_raw * scale, 0.0)).astype(np.float64) / scale
            thresh = np.percentile(np.sqrt(I_h[valid] * I_hg[valid]), 40)
            fit_mask = valid & (np.sqrt(I_h * I_hg) >= thresh)
            denom = np.sqrt(np.maximum(I_h * I_hg, 1e-30))
            Y_norm = I_raw / denom[:, None]
            Y_c = Y_norm - Y_norm.mean(axis=1, keepdims=True)
            U_fit, S_fit, Vt_fit = np.linalg.svd(Y_c[fit_mask], full_matrices=False)
            P_fit = U_fit[:, :2] * S_fit[:2][None, :]
            x, y = P_fit[:, 0], P_fit[:, 1]
            A = np.column_stack([x * x, 2.0 * x * y, y * y])
            g_params, _, _, _ = np.linalg.lstsq(A, np.ones(len(x)), rcond=None)
            G = np.array([[g_params[0], g_params[1]], [g_params[1], g_params[2]]])
            ev, evec = np.linalg.eigh(G)
            ev = np.maximum(ev, 1e-12)
            G_sqrt = evec @ np.diag(np.sqrt(ev)) @ evec.T
            P_all = Y_c @ Vt_fit[:2].T
            U_all = (G_sqrt @ P_all.T).T
            delta_maps.append(np.arctan2(-U_all[:, 1], U_all[:, 0]).reshape(F.shape))
        s_signs, scores = lock_chirality_3d(delta_maps, F.shape)
        phi_s, lam1 = angular_sync_3d(delta_maps, I, s_signs)
        phi_c = naive_1d_chain_3d(delta_maps, s_signs)
        cc_s, wpe_s, _ = best_gauge_alignment_cc(rho, amp, phi_s)
        cc_c, wpe_c, _ = best_gauge_alignment_cc(rho, amp, phi_c)
        print(f"  {phot:>18d} | {cc_s:>8.4f} | {wpe_s:>7.2f} d | {cc_c:>8.4f} | {wpe_c:>7.2f} d | {lam1:>8.4f}")
        if cc_s < 0.90:
            # Diagnostic: compare phi_s vs phi_c directly!
            diff_sc = np.angle(np.exp(1j * (phi_s - phi_c)))
            print(f"     [DEBUG] max|phi_s-phi_c|={np.degrees(np.max(np.abs(diff_sc))):.2f} deg, "
                  f"s_signs={s_signs}, scores={ {k: round(v,4) for k,v in scores.items()} }")


def test_vqh_pl():
    print("\n" + "=" * 72)
    print("TEST 2: VQH-PL (Exact Vieta-Quadratic Harmonic Phase Lifting)")
    print("=" * 72)
    rho, F, _, _ = generate_3d_crystal(n_atoms=30, seed=7, grid=12, sigma=0.07)
    I = np.abs(F) ** 2
    amp = np.abs(F)
    eps = 0.3
    alphas = np.linspace(0, 2 * np.pi, 5, endpoint=False)  # Exact 5-step DFT extracts C0, C1, C2

    delta_maps = []
    max_vieta_err = 0.0
    for k in range(3):
        F_m = np.roll(F, 1, axis=k)   # F(h - g)
        F_p = np.roll(F, -1, axis=k)  # F(h + g)
        I_alpha = np.stack([
            np.abs(F + 0.5 * eps * np.exp(1j * a) * F_m + 0.5 * eps * np.exp(-1j * a) * F_p) ** 2
            for a in alphas
        ], axis=0)

        C1 = np.tensordot(np.exp(-1j * alphas), I_alpha, axes=([0], [0])) / len(alphas)
        C2 = np.tensordot(np.exp(-2j * alphas), I_alpha, axes=([0], [0])) / len(alphas)

        S = (2.0 / eps) * C1
        P = I * (4.0 / (eps * eps)) * C2

        disc = np.sqrt(S * S - 4.0 * P + 0j)
        r1 = 0.5 * (S + disc)
        r2 = 0.5 * (S - disc)

        magA = np.sqrt(I * np.roll(I, 1, axis=k))
        magB = np.sqrt(I * np.roll(I, -1, axis=k))
        err12 = np.abs(np.abs(r1) - magA) + np.abs(np.abs(r2) - magB)
        err21 = np.abs(np.abs(r2) - magA) + np.abs(np.abs(r1) - magB)
        A_rec = np.where(err12 <= err21, r1, r2)

        A_true = np.conj(F) * F_m
        rel_err = np.max(np.abs(A_rec - A_true)) / np.max(np.abs(A_true))
        max_vieta_err = max(max_vieta_err, rel_err)

        delta_maps.append(-np.angle(A_rec))

    phi_est, lam1 = angular_sync_3d(delta_maps, I, [1, 1, 1])
    cc, wpe, _ = best_gauge_alignment_cc(rho, amp, phi_est, test_inversion=False)
    print(f"Max relative error in Vieta root recovery of A = F*(h)F(h-g): {max_vieta_err:.3e}")
    print(f"3D reconstruction (5 phase steps/axis, NO heavy atoms, NO oversampling):")
    print(f"  CC = {cc:.14f}, WPE = {wpe:.3e} deg, lambda_max = {lam1:.14f}")


def test_homometric_twins():
    print("\n" + "=" * 72)
    print("TEST 3: Classic Homometric Twin Ambiguity (Patterson-Indistinguishable!)")
    print("=" * 72)
    N = 12
    def diff_hist(S, N):
        h = np.zeros(N, dtype=int)
        for a in S:
            for b in S:
                h[(a - b) % N] += 1
        return h

    from itertools import combinations
    by_hist = {}
    found = None
    for comb in combinations(range(1, 12), 5):
        S = (0,) + comb
        h = tuple(diff_hist(S, N))
        canon = min(tuple(sorted(((x - s) % N) for x in S)) for s in S)
        canon_rev = min(tuple(sorted((((-x) - s) % N) for x in S)) for s in [(-y) % N for y in S])
        d_canon = min(canon, canon_rev)
        if h in by_hist and by_hist[h][0] != d_canon:
            found = (by_hist[h][1], S)
            break
        by_hist.setdefault(h, (d_canon, S))

    S1, S2 = found
    x1 = np.zeros(N); x1[list(S1)] = 1.0
    x2 = np.zeros(N); x2[list(S2)] = 1.0
    F1 = np.fft.ifft(x1) * N
    F2 = np.fft.ifft(x2) * N
    max_I_diff = np.max(np.abs(np.abs(F1) ** 2 - np.abs(F2) ** 2))
    print(f"Homometric pair in Z_{N}: S1={S1}, S2={S2}")
    print(f"Max difference in |F(h)|^2 across all Bragg peaks: {max_I_diff:.3e} (IDENTICAL!)")
    print(f"Nonzero reflections: {np.where(np.abs(F1) > 1e-8)[0].tolist()} (zero at h={np.where(np.abs(F1) <= 1e-8)[0].tolist()})")

    # Use g=1 AND g=2 (bridges exact zero at h=6!) with T=3 blind unknown random alpha_t
    rng = np.random.default_rng(99)
    eps = 0.25

    def recover_1d_cdbo(x_true, F_true):
        I = np.abs(F_true) ** 2
        nz = np.where(I > 1e-8)[0]
        # Extract phase differences for g=1 and g=2 using blind T=3 shots each
        d_by_g = {}
        for g in [1, 2]:
            alpha = rng.uniform(0, 2 * np.pi, size=3)
            F_m = np.roll(F_true, g)
            I_m = np.abs(F_m) ** 2
            valid = (I > 1e-8) & (I_m > 1e-8)
            E = F_true[:, None] + eps * np.exp(-1j * alpha[None, :]) * F_m[:, None]
            I_raw = np.abs(E) ** 2
            angles, _ = conic_whitening_extract_phases(I_raw[valid], I[valid], I_m[valid], use_whitening=True)
            d_map = {}
            for h_idx, ang in zip(np.where(valid)[0], angles):
                d_map[int(h_idx)] = float(ang)
            d_by_g[g] = d_map
        # Lock relative sign s2 in {+1, -1} using triangle holonomy:
        # d1(h) + d1(h-1) == s2 * d2(h)  (up to 2*theta1 - s2*theta2 constant -> zero circular variance!)
        best_s2, best_var = 1, np.inf
        for s2 in [1, -1]:
            diffs = []
            for h in d_by_g[2]:
                if h in d_by_g[1] and (h - 1) % N in d_by_g[1]:
                    diffs.append(d_by_g[1][h] + d_by_g[1][(h - 1) % N] - s2 * d_by_g[2][h])
            R = np.abs(np.mean(np.exp(1j * np.array(diffs))))
            var = 1.0 - R
            if var < best_var:
                best_var = var
                best_s2 = s2
        # Also align theta2 relative to 2*theta1 (since theta1 is pure translation gauge!)
        diffs = []
        for h in d_by_g[2]:
            if h in d_by_g[1] and (h - 1) % N in d_by_g[1]:
                diffs.append(d_by_g[1][h] + d_by_g[1][(h - 1) % N] - best_s2 * d_by_g[2][h])
        offset_2 = float(np.angle(np.mean(np.exp(1j * np.array(diffs)))))
        # Solve Hermitian angular sync on the open interval h in [0..N-1] (no wrap-around!)
        H = np.zeros((N, N), dtype=np.complex128)
        for h, ang in d_by_g[1].items():
            if h >= 1:
                H[h, h - 1] += np.exp(1j * ang)
                H[h - 1, h] += np.exp(-1j * ang)
        for h, ang in d_by_g[2].items():
            if h >= 2:
                ang_aligned = best_s2 * ang + offset_2
                H[h, h - 2] += np.exp(1j * ang_aligned)
                H[h - 2, h] += np.exp(-1j * ang_aligned)
        # Restrict to nonzero nodes
        H_sub = H[np.ix_(nz, nz)]
        evals, evecs = np.linalg.eigh(H_sub)
        phi = np.zeros(N)
        phi[nz] = np.angle(evecs[:, -1])
        phi = np.angle(np.exp(1j * (phi - phi[0])))
        # Align to x_true allowing shift & flip
        best = -1.0
        best_x = None
        for s in [1, -1]:
            xr = np.real(np.fft.fft(np.abs(F_true) * np.exp(1j * s * phi)) / N)
            for sh in range(N):
                xs = np.roll(xr, sh)
                cc = np.corrcoef(x_true, xs)[0, 1]
                if cc > best:
                    best = cc
                    best_x = xs
        return best_x, best

    rec1, cc1 = recover_1d_cdbo(x1, F1)
    rec2, cc2 = recover_1d_cdbo(x2, F2)
    def max_cc(a, b):
        return max(
            max(np.corrcoef(a, np.roll(b, sh))[0, 1], np.corrcoef(a, np.roll(b[::-1], sh))[0, 1])
            for sh in range(len(a))
        )
    print(f"True cross-correlation between twins S1 and S2: {max_cc(x1, x2):.4f}")
    print(f"CDBO-PR on S1: CC(rec1, S1) = {cc1:.12f}, CC(rec1, S2) = {max_cc(rec1, x2):.4f}")
    print(f"CDBO-PR on S2: CC(rec2, S2) = {cc2:.12f}, CC(rec2, S1) = {max_cc(rec2, x1):.4f}")


if __name__ == "__main__":
    test_cdbo_pr()
    test_vqh_pl()
    test_homometric_twins()
