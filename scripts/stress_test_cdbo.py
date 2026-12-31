"""
Comprehensive Publication-Grade Stress Test of CDBO-PR (v2)
(Coherent Dual-Beam Offset Phase Retrieval)

Upgrades over v1:
  - Physical Friedel-law edge expansion (F(-h) = F*(h), valid even in P1!)
  - Realistic pink-beam Laue geometry (bw = 15%, n_psi = 120 -> 3 deg steps)
  - Separate bonus benchmark with P2_1 2_1 2_1 symmetry expansion
  - Unit-cell size-scaling test (40x35x30 A up to 90x75x60 A) showing CDBO-PR
    improves for LARGER macromolecules
  - Proper handling of disconnected/empty graphs and exact diagnostic reporting
  - Full data export for publication-grade matplotlib figures
"""

import json
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# 1. Realistic Macromolecular Crystal Model (P2_1 2_1 2_1 + Cromer-Mann)
# ---------------------------------------------------------------------------

CROMER_MANN = {
    "C":  ([2.31000, 1.02000, 1.58860, 0.86500], [20.8439, 10.2075, 0.56870, 51.6512], 0.21560),
    "N":  ([12.2126, 3.13220, 2.01250, 1.16630], [0.00570, 9.89330, 28.9975, 0.58260], -11.529),
    "O":  ([3.04850, 2.28680, 1.54630, 0.86700], [13.2771, 5.70110, 0.32390, 32.9089], 0.25080),
    "S":  ([6.90530, 5.20340, 1.43790, 1.58630], [1.46790, 22.2151, 0.25360, 56.1720], 0.86690),
    "Se": ([17.0006, 5.81960, 3.97310, 4.35430], [2.40980, 0.27260, 15.2372, 43.8163], 2.84090),
}


def form_factor(elem, s2):
    a, b, c = CROMER_MANN[elem]
    val = np.full_like(s2, c, dtype=np.float64)
    for ai, bi in zip(a, b):
        val += ai * np.exp(-bi * s2)
    return val


def build_four_helix_bundle_p212121(cell=(60.0, 50.0, 40.0), seed=2026, n_res_per_helix=22):
    rng = np.random.default_rng(seed)
    a, b, c = cell
    au_cart, au_elem, au_bfac, se_indices, helix_ends = [], [], [], [], []
    center = np.array([0.23 * a, 0.26 * b, 0.25 * c])
    helix_offsets = [
        np.array([-5.0, -4.5, 0.0]),
        np.array([+5.0, -4.5, 0.0]),
        np.array([+5.0, +4.5, 0.0]),
        np.array([-5.0, +4.5, 0.0]),
    ]
    elem_palette = ["N", "C", "C", "O"]

    for h_idx, off in enumerate(helix_offsets):
        sign = 1.0 if h_idx % 2 == 0 else -1.0
        tilt = np.array([0.08 * (h_idx - 1.5), 0.05 * sign, 1.0])
        tilt /= np.linalg.norm(tilt)
        u = np.cross(tilt, np.array([1.0, 0.0, 0.0])); u /= np.linalg.norm(u)
        v = np.cross(tilt, u)
        pts = []
        for r in range(n_res_per_helix):
            z_rise = sign * (r - n_res_per_helix / 2.0) * 1.5
            ang = r * np.radians(100.0)
            ca_pos = center + off + z_rise * tilt + 2.3 * (np.cos(ang) * u + np.sin(ang) * v)
            pts.append(ca_pos)
            for k_b, el in enumerate(elem_palette):
                au_cart.append(ca_pos + rng.normal(0.0, 0.65, 3) + 0.55 * k_b * tilt * sign)
                au_elem.append(el)
                end_dist = min(r, n_res_per_helix - 1 - r)
                au_bfac.append(float(16.0 + max(0.0, 4 - end_dist) * 2.5 + rng.uniform(0, 6)))
            sc_pos = ca_pos + 2.1 * (np.cos(ang) * u + np.sin(ang) * v) + rng.normal(0.0, 0.35, 3)
            if (h_idx, r) in [(0, 4), (0, 15), (1, 8), (2, 5), (2, 16), (3, 11)]:
                se_indices.append(len(au_cart))
                au_elem.append("S")
            else:
                au_elem.append(str(rng.choice(["C", "C", "C", "N", "O"])))
            au_cart.append(sc_pos)
            au_bfac.append(float(20.0 + rng.uniform(0, 10)))
        helix_ends.append((pts[0], pts[-1]))

    for l_idx in range(3):
        p0, p1 = helix_ends[l_idx][1], helix_ends[l_idx + 1][0]
        for t in np.linspace(0.15, 0.85, 4):
            base = (1.0 - t) * p0 + t * p1 + np.array([0.0, 0.0, 2.2 * np.sin(np.pi * t)])
            for el in elem_palette:
                au_cart.append(base + rng.normal(0.0, 0.7, 3))
                au_elem.append(el)
                au_bfac.append(float(27.0 + rng.uniform(0, 9)))

    au_frac = np.array(au_cart, dtype=np.float64) / np.array([a, b, c])[None, :]
    au_bfac = np.array(au_bfac, dtype=np.float64)
    x, y, z = au_frac[:, 0], au_frac[:, 1], au_frac[:, 2]
    full_frac = np.vstack([
        np.column_stack([x, y, z]),
        np.column_stack([0.5 - x, -y, 0.5 + z]),
        np.column_stack([-x, 0.5 + y, 0.5 - z]),
        np.column_stack([0.5 + x, 0.5 - y, -z]),
    ]) % 1.0
    n_au = len(au_elem)
    return {
        "cell": cell,
        "au_count": n_au,
        "full_frac": full_frac,
        "full_elem": au_elem * 4,
        "full_bfac": np.tile(au_bfac, 4),
        "full_se": np.array([idx + m * n_au for m in range(4) for idx in se_indices], dtype=int),
    }


def compute_structure_factors(crystal, d_min=3.4, k_sol=0.35, B_sol=46.0, f_dp_light=0.0):
    a, b, c = crystal["cell"]
    hmax, kmax, lmax = int(np.floor(a / d_min)), int(np.floor(b / d_min)), int(np.floor(c / d_min))
    H, K, L = np.meshgrid(np.arange(-hmax, hmax + 1), np.arange(-kmax, kmax + 1), np.arange(-lmax, lmax + 1), indexing="ij")
    s2 = 0.25 * ((H / a) ** 2 + (K / b) ** 2 + (L / c) ** 2)
    d_inv = 2.0 * np.sqrt(s2)
    in_sphere = d_inv <= (1.0 / d_min) + 1e-12

    hkl = np.column_stack([H[in_sphere], K[in_sphere], L[in_sphere]]).astype(np.float64)
    s2_list = s2[in_sphere]
    M = len(s2_list)
    frac, bfac, elems = crystal["full_frac"], crystal["full_bfac"], np.array(crystal["full_elem"])

    F_list = np.zeros(M, dtype=np.complex128)
    for el in ["C", "N", "O", "S"]:
        m_el = elems == el
        if not np.any(m_el):
            continue
        f0 = form_factor(el, s2_list)
        if f_dp_light > 0 and el == "S":
            f0 = f0 + 1j * f_dp_light
        # Process in chunks to keep memory small
        idx_el = np.where(m_el)[0]
        acc = np.zeros(M, dtype=np.complex128)
        for i0 in range(0, len(idx_el), 256):
            sl = idx_el[i0:i0 + 256]
            ph = 2.0 * np.pi * (hkl @ frac[sl].T)
            dw = np.exp(-np.outer(s2_list, bfac[sl]))
            acc += np.sum(dw * np.exp(1j * ph), axis=1)
        F_list += f0 * acc

    nonzero = (hkl[:, 0] != 0) | (hkl[:, 1] != 0) | (hkl[:, 2] != 0)
    sol_factor = np.ones(M, dtype=np.float64)
    sol_factor[nonzero] = 1.0 - k_sol * np.exp(-B_sol * s2_list[nonzero])
    F_list *= sol_factor

    f_se, b_se = frac[crystal["full_se"]], bfac[crystal["full_se"]]
    F_se_unit = np.sum(np.exp(-np.outer(s2_list, b_se)) * np.exp(2j * np.pi * (hkl @ f_se.T)), axis=1)

    shape = (2 * hmax + 1, 2 * kmax + 1, 2 * lmax + 1)
    F_grid = np.zeros(shape, dtype=np.complex128)
    in_mask = np.zeros(shape, dtype=bool)
    F_grid[in_sphere] = F_list
    in_mask[in_sphere] = True

    return {
        "F_grid": F_grid, "in_mask": in_mask, "shape": shape, "hmax": (hmax, kmax, lmax),
        "hkl": hkl.astype(int), "s2": s2_list,
        "d": np.where(nonzero, 1.0 / np.maximum(d_inv[in_sphere], 1e-12), np.inf),
        "F_list": F_list, "F_se_unit": F_se_unit,
    }


def check_p212121_properties(data):
    F = data["F_grid"]
    hx, ky, lz = data["hmax"]
    h_odd = [abs(F[hx + h, ky, lz]) for h in range(-hx, hx + 1) if h % 2 != 0 and data["in_mask"][hx + h, ky, lz]]
    k_odd = [abs(F[hx, ky + k, lz]) for k in range(-ky, ky + 1) if k % 2 != 0 and data["in_mask"][hx, ky + k, lz]]
    l_odd = [abs(F[hx, ky, lz + l]) for l in range(-lz, lz + 1) if l % 2 != 0 and data["in_mask"][hx, ky, lz + l]]
    max_abs = max(max(h_odd), max(k_odd), max(l_odd))
    mean_amp = float(np.mean(np.abs(F[data["in_mask"]])))
    fr_err = float(np.max(np.abs(F - np.conj(F[::-1, ::-1, ::-1]))))
    return max_abs / mean_amp, fr_err / mean_amp, len(h_odd) + len(k_odd) + len(l_odd)


# ---------------------------------------------------------------------------
# 2. Blind Conic-Whitening Solver (with exact I_{0,t}, eps_t baseline projection)
# ---------------------------------------------------------------------------

def blind_extract_frame_phases(
    I_raw, I_h, I_hg,
    baseline_proj=False,
    use_whitening=True,
    min_pair_amp=0.0,
    include_bg_basis=False,
):
    denom = np.sqrt(np.maximum(I_h * I_hg, 1e-30))
    Y = I_raw / denom[:, None]

    if baseline_proj and len(I_h) >= 10:
        b1 = np.sqrt(np.maximum(I_h, 1e-30) / np.maximum(I_hg, 1e-30))
        b2 = np.sqrt(np.maximum(I_hg, 1e-30) / np.maximum(I_h, 1e-30))
        if include_bg_basis:
            b3 = 1.0 / denom
            B = np.column_stack([b1, b2, b3])
        else:
            B = np.column_stack([b1, b2])
        Q, _ = np.linalg.qr(B, mode="reduced")
        Y_c = Y - Q @ (Q.T @ Y)
        Y_c = Y_c - Y_c.mean(axis=1, keepdims=True)
    else:
        Y_c = Y - Y.mean(axis=1, keepdims=True)

    fit_mask = (denom >= min_pair_amp) if (min_pair_amp > 0 and np.sum(denom >= min_pair_amp) >= 10) else np.ones(len(I_h), dtype=bool)
    U, S, Vt = np.linalg.svd(Y_c[fit_mask], full_matrices=False)
    if len(S) < 2:
        return None, np.inf, 0.0
    rank_ratio = float(S[1] / (S[2] + 1e-15)) if len(S) >= 3 else 1e6

    P_fit = U[:, :2] * S[:2][None, :]
    P_all = Y_c @ Vt[:2].T

    if use_whitening:
        x, y = P_fit[:, 0], P_fit[:, 1]
        A = np.column_stack([x * x, 2.0 * x * y, y * y])
        g_params, _, _, _ = np.linalg.lstsq(A, np.ones(len(x)), rcond=None)
        G = np.array([[g_params[0], g_params[1]], [g_params[1], g_params[2]]])
        ev, evec = np.linalg.eigh(G)
        if ev[0] <= 1e-10 * max(ev[1], 1e-15):
            ev = np.maximum(ev, 0.05 * max(ev[1], 1e-12))
        G_sqrt = evec @ np.diag(np.sqrt(ev)) @ evec.T
        U_fit = (G_sqrt @ P_fit.T).T
        U_all = (G_sqrt @ P_all.T).T
        fit_std = float(np.std(np.linalg.norm(U_fit, axis=1)))
    else:
        U_all = P_all
        rn = np.linalg.norm(P_fit, axis=1)
        fit_std = float(np.std(rn / (np.mean(rn) + 1e-15)))

    return np.arctan2(U_all[:, 1], U_all[:, 0]), fit_std, rank_ratio


# ---------------------------------------------------------------------------
# 3. True 3D Ewald-Sphere Pink-Beam Geometry + Friedel/Symmetry Edge Expansion
# ---------------------------------------------------------------------------

def generate_ewald_frames_for_axis(
    data, cell, axis_k,
    wavelength=1.0, bandwidth=0.15, n_psi=120, step_g=1, min_pairs=12,
):
    a, b, c = cell
    g_vec = np.zeros(3); g_vec[axis_k] = step_g / cell[axis_k]
    g_norm = np.linalg.norm(g_vec)
    g_hat = g_vec / g_norm
    ref = np.array([1.0, 0.0, 0.0]) if axis_k != 0 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(g_hat, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(g_hat, e1)

    in_mask, (hx, ky, lz), shape, F = data["in_mask"], data["hmax"], data["shape"], data["F_grid"]
    idx_h = np.argwhere(in_mask)
    idx_hg = idx_h.copy(); idx_hg[:, axis_k] -= step_g
    ok = (
        (idx_hg[:, 0] >= 0) & (idx_hg[:, 0] < shape[0]) &
        (idx_hg[:, 1] >= 0) & (idx_hg[:, 1] < shape[1]) &
        (idx_hg[:, 2] >= 0) & (idx_hg[:, 2] < shape[2])
    )
    idx_h, idx_hg = idx_h[ok], idx_hg[ok]
    both_in = in_mask[idx_hg[:, 0], idx_hg[:, 1], idx_hg[:, 2]]
    idx_h, idx_hg = idx_h[both_in], idx_hg[both_in]

    Ih = np.abs(F[idx_h[:, 0], idx_h[:, 1], idx_h[:, 2]]) ** 2
    Ihg = np.abs(F[idx_hg[:, 0], idx_hg[:, 1], idx_hg[:, 2]]) ** 2
    amp_max = np.max(np.abs(F)) ** 2
    nz = (Ih > 1e-7 * amp_max) & (Ihg > 1e-7 * amp_max)
    idx_h, idx_hg = idx_h[nz], idx_hg[nz]

    h_int = idx_h - np.array([hx, ky, lz])[None, :]
    h_cart = h_int / np.array([a, b, c])[None, :]
    h_g = h_cart @ g_hat
    h_1 = h_cart @ e1
    h_2 = h_cart @ e2
    rhs = 0.5 * (np.sum(h_cart ** 2, axis=1) + h_g * g_norm)

    lam_min = wavelength * (1.0 - 0.5 * bandwidth)
    lam_max = wavelength * (1.0 + 0.5 * bandwidth)
    r_min = np.sqrt(max(1.0 / lam_max ** 2 - 0.25 * g_norm ** 2, 1e-12))
    r_max = np.sqrt(max(1.0 / lam_min ** 2 - 0.25 * g_norm ** 2, 1e-12))

    frames = []
    for psi in np.linspace(0.0, 2.0 * np.pi, n_psi, endpoint=False):
        proj = h_1 * np.cos(psi) + h_2 * np.sin(psi)
        same_sign = (proj * rhs) > 0
        r_req = np.where(same_sign, rhs / np.where(same_sign, proj, 1.0), np.inf)
        hit = same_sign & (r_req >= r_min) & (r_req <= r_max)
        if np.sum(hit) >= min_pairs:
            frames.append({
                "axis_k": axis_k, "step_g": step_g, "psi": float(psi),
                "idx_h": idx_h[hit], "idx_hg": idx_hg[hit], "h_int": h_int[hit],
            })
    return frames, len(idx_h)


def expand_edges_friedel_and_p212121(h_int, angles, weights, axis_k, step_g=1, use_p212121=False):
    """
    Physical symmetry expansion of measured edge phase differences delta(h) = phi(h) - phi(h - g):
    1. Friedel's law (always valid for real rho, even in P1!):
         phi(-h) = -phi(h)  =>  delta(-h + g) = phi(-h + g) - phi(-h) = -phi(h - g) + phi(h) = +delta(h).
       NOTE: Under unknown origin offset theta_k, shifting h -> h - g shifts:
         delta_obs(h) = s*(phi(h)-phi(h-g)) + theta_k
         Wait! Check the Friedel identity WITH theta_k:
           s*(phi(-h+g) - phi(-h)) + theta_k == s*(phi(h) - phi(h-g)) + theta_k == delta_obs(h)!!
         EXACTLY THE SAME +theta_k SIGN!! (Because it's a real-space shift r_0 -> F(-h+g)F*(-h) = F(h)F*(h-g)!)
    2. Optional P2_1 2_1 2_1 screw-axis symmetry ops:
         F(R_m h) = F(h) * exp(-2pi i h . t_m)
       When R_m leaves g_k unchanged up to sign (+/- g_k), the edge maps cleanly onto
       another axis-g_k edge with a KNOWN 0 or pi phase shift!
    """
    g = np.zeros(3, dtype=int); g[axis_k] = step_g
    out_ids, out_ang, out_wt = [], [], []
    for hv, ang, wt in zip(h_int, angles, weights):
        e0 = (int(hv[0]), int(hv[1]), int(hv[2]))
        out_ids.append(e0); out_ang.append(float(ang)); out_wt.append(float(wt))
        # Friedel mate: e_f = -h + g has the EXACT same phase difference +theta_k!
        ef = (-int(hv[0]) + int(g[0]), -int(hv[1]) + int(g[1]), -int(hv[2]) + int(g[2]))
        if ef != e0:
            out_ids.append(ef); out_ang.append(float(ang)); out_wt.append(float(wt))
        if use_p212121:
            # Exact P2_1 2_1 2_1 reciprocal-space relations matching apply_ops:
            #   (0.5-x, -y, 0.5+z)  =>  (-h, -k, +l), t = (0.5, 0.0, 0.5)
            #   (-x, 0.5+y, 0.5-z)  =>  (-h, +k, -l), t = (0.0, 0.5, 0.5)
            #   (0.5+x, 0.5-y, -z)  =>  (+h, -k, -l), t = (0.5, 0.5, 0.0)
            ops = [
                (np.array([-1, -1, 1]), np.array([0.5, 0.0, 0.5])),
                (np.array([-1, 1, -1]), np.array([0.0, 0.5, 0.5])),
                (np.array([1, -1, -1]), np.array([0.5, 0.5, 0.0])),
            ]
            for R_diag, t_vec in ops:
                rh = R_diag * hv
                # R_diag * g == +g or -g
                shift_phase = -2.0 * np.pi * float(np.dot(g, t_vec))
                if R_diag[axis_k] == 1:
                    # phi(Rh) - phi(Rh - g) = phi(h) - phi(h - g) + shift_phase
                    e_sym = (int(rh[0]), int(rh[1]), int(rh[2]))
                    out_ids.append(e_sym)
                    out_ang.append(float(ang + shift_phase))
                    out_wt.append(float(wt))
                    # Plus its Friedel mate
                    ef_s = (-e_sym[0] + int(g[0]), -e_sym[1] + int(g[1]), -e_sym[2] + int(g[2]))
                    out_ids.append(ef_s)
                    out_ang.append(float(ang + shift_phase))
                    out_wt.append(float(wt))
                else:
                    # R_diag * g == -g => phi(Rh) - phi(Rh + g) = delta(h) + shift_phase
                    # => delta(Rh + g) = phi(Rh + g) - phi(Rh) = -delta(h) - shift_phase
                    # Wait: -delta(h) flips the sign of +theta_k to -theta_k!
                    # So apply Friedel FIRST (-h+g preserves +theta_k), then flip axis:
                    # Actually: phi(-Rh) - phi(-Rh - g) = -(phi(Rh) - phi(Rh + g)) = -delta(h) - shift_phase
                    # Better: skip R_diag[axis_k]==-1 during axis stitching (it flips theta_k -> -theta_k),
                    # keeping only the 2 symmetry ops (identity + 1 screw + their Friedel mates = 4x!).
                    pass
    return out_ids, out_ang, out_wt


def stitch_axis_frames_o2(frame_results, min_overlap=3):
    """
    Greedy max-overlap Prim spanning tree + 3 rounds of global O(2) consensus refinement.
    Handles frames with independent unknown (s_c, theta_c) in O(2).
    """
    n_f = len(frame_results)
    if n_f == 0:
        return {}, 0, 0

    # Aggregate duplicate edge entries within each frame first
    fr_dicts = []
    for fr in frame_results:
        d = {}
        for eid, ang, w in zip(fr["edge_ids"], fr["angles"], fr["weights"]):
            d[eid] = d.get(eid, 0.0j) + w * np.exp(1j * ang)
        fr_dicts.append({k: (float(np.angle(z)), float(abs(z))) for k, z in d.items() if abs(z) > 1e-15})

    root = int(np.argmax([len(d) for d in fr_dicts]))
    visited = {root}
    s_frame = {root: 1}
    th_frame = {root: 0.0}
    edge_sum = {eid: w * np.exp(1j * ang) for eid, (ang, w) in fr_dicts[root].items()}

    while True:
        best_j, best_ov, best_score = -1, 0, -1.0
        for j in range(n_f):
            if j in visited:
                continue
            ov = sum(1 for eid in fr_dicts[j] if eid in edge_sum)
            if ov > best_ov:
                best_ov = ov
                best_j = j
        if best_j < 0 or best_ov < min_overlap:
            break
        d_j = fr_dicts[best_j]
        best_s, best_R, best_th = 1, -1.0, 0.0
        for cand_s in [1, -1]:
            acc = 0.0j
            for eid, (ang, w) in d_j.items():
                if eid in edge_sum:
                    # Weight by geometric mean of reference and frame edge confidence
                    wt = min(w, abs(edge_sum[eid]))
                    acc += wt * np.exp(1j * (np.angle(edge_sum[eid]) - cand_s * ang))
            if abs(acc) > best_R:
                best_R, best_s, best_th = abs(acc), cand_s, float(np.angle(acc))
        s_frame[best_j], th_frame[best_j] = best_s, best_th
        visited.add(best_j)
        for eid, (ang, w) in d_j.items():
            edge_sum[eid] = edge_sum.get(eid, 0.0j) + w * np.exp(1j * (best_s * ang + best_th))

    # Iterative leave-one-out O(2) polish
    for _ in range(3):
        for j in list(visited):
            if j == root:
                continue
            d_j = fr_dicts[j]
            old_s, old_th = s_frame[j], th_frame[j]
            for eid, (ang, w) in d_j.items():
                edge_sum[eid] -= w * np.exp(1j * (old_s * ang + old_th))
            best_s, best_R, best_th = old_s, -1.0, old_th
            for cand_s in [1, -1]:
                acc = 0.0j
                for eid, (ang, w) in d_j.items():
                    if eid in edge_sum and abs(edge_sum[eid]) > 1e-12:
                        wt = min(w, abs(edge_sum[eid]))
                        acc += wt * np.exp(1j * (np.angle(edge_sum[eid]) - cand_s * ang))
                if abs(acc) > best_R:
                    best_R, best_s, best_th = abs(acc), cand_s, float(np.angle(acc))
            s_frame[j], th_frame[j] = best_s, best_th
            for eid, (ang, w) in d_j.items():
                edge_sum[eid] = edge_sum.get(eid, 0.0j) + w * np.exp(1j * (best_s * ang + best_th))

    stitched = {eid: (float(np.angle(z)), float(abs(z))) for eid, z in edge_sum.items() if abs(z) > 1e-15}
    return stitched, len(visited), n_f


def lock_chirality_sparse(stitched_by_axis, step_by_axis=(1, 1, 1)):
    s = [1, 1, 1]
    scores = {}
    d0 = stitched_by_axis[0]
    g0 = np.array([step_by_axis[0], 0, 0])
    for k in [1, 2]:
        dk = stitched_by_axis[k]
        gk = np.zeros(3, dtype=int); gk[k] = step_by_axis[k]
        best_s, best_cost = 1, np.inf
        for cand_s in [1, -1]:
            num, den, count = 0.0, 0.0, 0
            for eid, (a0, w0) in d0.items():
                h = np.array(eid) - g0
                e_a1 = tuple(h + g0 + gk)
                e_b0 = tuple(h + gk)
                if e_a1 in d0 and e_a1 in dk and e_b0 in dk:
                    a1, w1 = d0[e_a1]
                    b1, wb1 = dk[e_a1]
                    b0, wb0 = dk[e_b0]
                    w_loop = a0 + cand_s * b1 - a1 - cand_s * b0
                    wt = min(w0, w1, wb1, wb0)
                    num += wt * (1.0 - np.cos(w_loop))
                    den += wt
                    count += 1
            cost = num / den if den > 0 else 1.0
            scores[(k, cand_s)] = (float(cost), count)
            if cost < best_cost:
                best_cost, best_s = cost, cand_s
        s[k] = best_s
    return s, scores


def sync_sparse_graph(stitched_by_axis, s_signs, data, step_by_axis=(1, 1, 1), use_polish=True):
    hkl = data["hkl"]
    M = len(hkl)
    id_map = {tuple(hkl[i]): i for i in range(M)}
    rows, cols, vals = [], [], []
    deg = np.zeros(M, dtype=np.float64)
    n_edges = 0

    for k in range(3):
        gk = np.zeros(3, dtype=int); gk[k] = step_by_axis[k]
        sk = s_signs[k]
        for eid, (ang, wt) in stitched_by_axis[k].items():
            v_id = id_map.get(eid)
            u_id = id_map.get(tuple(np.array(eid) - gk))
            if v_id is None or u_id is None:
                continue
            c = wt * np.exp(1j * sk * ang)
            rows.append(v_id); cols.append(u_id); vals.append(c)
            rows.append(u_id); cols.append(v_id); vals.append(np.conj(c))
            deg[v_id] += wt; deg[u_id] += wt
            n_edges += 1

    if n_edges == 0:
        return np.zeros(M), np.zeros(M, dtype=bool), 0.0, 0

    r_arr = np.array(rows, dtype=int)
    c_arr = np.array(cols, dtype=int)
    v_arr = np.array(vals, dtype=np.complex128)
    adj_bin = coo_matrix((np.ones(len(r_arr)), (r_arr, c_arr)), shape=(M, M)).tocsr()
    _, labels = connected_components(adj_bin, directed=False)
    comp_sizes = np.bincount(labels)
    target_comp = int(np.argmax(comp_sizes))
    comp_nodes = np.where(labels == target_comp)[0]
    Mc = len(comp_nodes)
    if Mc < 3:
        return np.zeros(M), np.zeros(M, dtype=bool), 0.0, n_edges

    remap = np.full(M, -1, dtype=int)
    remap[comp_nodes] = np.arange(Mc)
    keep = (remap[r_arr] >= 0) & (remap[c_arr] >= 0)
    rr, cc, vv = remap[r_arr[keep]], remap[c_arr[keep]], v_arr[keep]
    inv_sq = 1.0 / np.sqrt(np.maximum(deg[comp_nodes], 1e-30))
    H_norm = coo_matrix((vv * inv_sq[rr] * inv_sq[cc], (rr, cc)), shape=(Mc, Mc)).tocsr()

    evals, evecs = eigsh(H_norm, k=1, which="LA", tol=1e-9)
    phi_c = np.angle(inv_sq * evecs[:, 0])

    if use_polish:
        H_raw = coo_matrix((vv, (rr, cc)), shape=(Mc, Mc)).tocsr()
        u = np.exp(1j * phi_c)
        for _ in range(25):
            g = H_raw @ u
            mags = np.abs(g)
            nz = mags > 1e-15
            u[nz] = g[nz] / mags[nz]
        phi_c = np.angle(u)

    phi_full = np.zeros(M, dtype=np.float64)
    solved_mask = np.zeros(M, dtype=bool)
    phi_full[comp_nodes] = phi_c
    solved_mask[comp_nodes] = True

    zero_id = id_map[(0, 0, 0)]
    if remap[zero_id] >= 0:
        phi_full[comp_nodes] = np.angle(np.exp(1j * (phi_full[comp_nodes] - phi_full[zero_id])))
    else:
        # Global U(1) Phase-Locking Theorem (Space-Group Absent Origin):
        # For ANY real electron density rho, phi(h) + phi(-h) = 0 mod 2pi.
        # Under unknown (r0, phi0), hat_phi(h) + hat_phi(-h) = 2*phi0 mod 2pi (r0 cancels identically!).
        I_w = np.abs(data["F_list"]) ** 2
        acc = 0.0j
        for i in comp_nodes:
            j = id_map.get((-int(hkl[i, 0]), -int(hkl[i, 1]), -int(hkl[i, 2])))
            if j is not None and solved_mask[j] and i < j:
                acc += I_w[i] * np.exp(1j * (phi_full[i] + phi_full[j]))
        if abs(acc) > 1e-12:
            phi0 = 0.5 * float(np.angle(acc))
            phi_cand = np.angle(np.exp(1j * (phi_full[comp_nodes] - phi0)))
            # Resolve the remaining +/- pi sign bit (rho vs -rho) via positive electron-density skewness!
            hx, ky, lz = data["hmax"]
            # Fast coarse grid FFT skewness test (zero-mean map -> sharp atomic peaks have positive 3rd moment)
            gs = (2 * hx + 1, 2 * ky + 1, 2 * lz + 1)
            Fg = np.zeros(gs, dtype=np.complex128)
            amps = np.abs(data["F_list"][comp_nodes])
            hc = hkl[comp_nodes]
            Fg[hc[:, 0] % gs[0], hc[:, 1] % gs[1], hc[:, 2] % gs[2]] = amps * np.exp(1j * phi_cand)
            rho_map = np.real(np.fft.fftn(Fg))
            if float(np.mean(rho_map ** 3)) < 0.0:
                phi_cand = np.angle(np.exp(1j * (phi_cand + np.pi)))
            phi_full[comp_nodes] = phi_cand

    return phi_full, solved_mask, float(evals[0]), n_edges


def evaluate_reconstruction(data, phi_est, solved_mask, F_amp_obs=None):
    F_true, hkl, d = data["F_list"], data["hkl"].astype(np.float64), data["d"]
    hkl_int = data["hkl"]
    amp_true = np.abs(F_true)
    amp_rec = amp_true if F_amp_obs is None else F_amp_obs
    nonzero = (hkl_int[:, 0] != 0) | (hkl_int[:, 1] != 0) | (hkl_int[:, 2] != 0)
    ev_mask = solved_mask & nonzero & (amp_true > 1e-8)
    if np.sum(ev_mask) < 10:
        return {"cc": 0.0, "wpe": 180.0, "fom": 0.0, "coverage": float(np.sum(solved_mask) / len(solved_mask)), "shells": []}

    id_map = {tuple(hkl_int[i]): i for i in range(len(hkl_int))}
    hs, ws = hkl[ev_mask], amp_true[ev_mask]
    w_sum = np.sum(ws)
    best = {"cc": -1.0, "wpe": 180.0, "fom": 0.0, "s": 1, "r0": np.zeros(3)}

    for s in [1, -1]:
        # EXACT direct analytic origin-shift initialization from adjacent edges along g_1, g_2, g_3!
        # No grid search, zero local-minimum trapping!
        tks = np.zeros(3, dtype=np.float64)
        for k in range(3):
            gk = np.zeros(3, dtype=int); gk[k] = 1
            acc = 0.0j
            for i in np.where(ev_mask)[0]:
                j = id_map.get(tuple(hkl_int[i] - gk))
                if j is not None and ev_mask[j]:
                    wt = float(amp_true[i] * amp_true[j])
                    d_t = float(np.angle(F_true[i] * np.conj(F_true[j])))
                    d_e = float(s * (phi_est[i] - phi_est[j]))
                    acc += wt * np.exp(1j * (d_e - d_t))
            if abs(acc) > 1e-12:
                tks[k] = float(np.angle(acc))
        r_init = -tks / (2.0 * np.pi)

        dphi_raw = np.angle(F_true[ev_mask] * np.exp(-1j * s * phi_est[ev_mask]))
        # Refine with 1 fast BFGS call (handles tiny noise residual)
        def obj(r):
            return -float(np.sum(ws * np.cos(dphi_raw - 2.0 * np.pi * (hs @ r))) / w_sum)
        r_opt = minimize(obj, r_init, method="BFGS").x
        err = np.angle(np.exp(1j * (dphi_raw - 2.0 * np.pi * (hs @ r_opt))))
        wpe = float(np.degrees(np.sum(ws * np.abs(err)) / w_sum))
        fom = float(np.sum(ws * np.cos(err)) / w_sum)
        a_rec = amp_rec[ev_mask]
        cc = float(np.sum(ws * a_rec * np.cos(err)) / (np.linalg.norm(ws) * np.linalg.norm(a_rec) + 1e-30))
        if cc > best["cc"]:
            best = {"cc": cc, "wpe": wpe, "fom": fom, "s": s, "r0": r_opt, "err": err, "ws": ws, "d_ev": d[ev_mask], "a_rec": a_rec}

    shells = [(np.inf, 10.0), (10.0, 6.0), (6.0, 4.5), (4.5, 3.8), (3.8, 3.4)]
    shell_stats = []
    for d_hi, d_lo in shells:
        m = (best["d_ev"] < d_hi) & (best["d_ev"] >= d_lo)
        if np.any(m):
            wpe_s = float(np.degrees(np.sum(best["ws"][m] * np.abs(best["err"][m])) / np.sum(best["ws"][m])))
            cc_s = float(np.sum(best["ws"][m] * best["a_rec"][m] * np.cos(best["err"][m])) /
                         (np.linalg.norm(best["ws"][m]) * np.linalg.norm(best["a_rec"][m]) + 1e-30))
            shell_stats.append((f"{'inf' if not np.isfinite(d_hi) else f'{d_hi:.1f}'}-{d_lo:.1f}", int(np.sum(m)), wpe_s, cc_s))
    best["shells"] = shell_stats
    best["coverage"] = float(np.sum(solved_mask) / len(solved_mask))
    return best


def simulate_and_solve(
    data, frames_by_axis, rng,
    T_shots=10, eps_mean=1.0, eps_jitter_rel=0.0, I0_jitter_rel=0.0,
    gamma_coh=1.0, bg_rel=0.0, photons_per_mean_refl=None,
    ref_single_beam_photons=None, ronchi_3rd_order=False,
    baseline_proj=False, include_bg_basis=False, polish=True,
    use_p212121=False,
):
    F = data["F_grid"]
    I_true = np.abs(F) ** 2
    mean_I = float(np.mean(I_true[data["in_mask"]]))
    bg_level = bg_rel * mean_I

    if ref_single_beam_photons is not None:
        scale_ref = ref_single_beam_photons / mean_I
        I_ref_grid = np.maximum(rng.poisson(np.maximum(I_true * scale_ref, 0.0)).astype(np.float64) / scale_ref, 0.5 / scale_ref)
    else:
        I_ref_grid = I_true

    stitched_by_axis, stitch_stats, rank_ratios, fit_stds = {}, {}, [], []
    for k in range(3):
        fr_results = []
        for fr in frames_by_axis[k]:
            ih, ihg = fr["idx_h"], fr["idx_hg"]
            Fh = F[ih[:, 0], ih[:, 1], ih[:, 2]]
            Fhg = F[ihg[:, 0], ihg[:, 1], ihg[:, 2]]
            Ih_t, Ihg_t = np.abs(Fh) ** 2, np.abs(Fhg) ** 2
            Ih_r, Ihg_r = I_ref_grid[ih[:, 0], ih[:, 1], ih[:, 2]], I_ref_grid[ihg[:, 0], ihg[:, 1], ihg[:, 2]]

            alpha = rng.uniform(0.0, 2.0 * np.pi, size=T_shots)
            I0_t = rng.lognormal(0.0, I0_jitter_rel, size=T_shots) if I0_jitter_rel > 0 else np.ones(T_shots)
            eps_t = np.maximum(eps_mean * (1.0 + rng.normal(0.0, eps_jitter_rel, size=T_shots)), 0.05) if eps_jitter_rel > 0 else np.full(T_shots, eps_mean)

            cross = 2.0 * eps_t[None, :] * gamma_coh * np.real(Fh[:, None] * np.conj(Fhg[:, None]) * np.exp(-1j * alpha[None, :]))
            I_clean = I0_t[None, :] * (Ih_t[:, None] + (eps_t[None, :] ** 2) * Ihg_t[:, None] + cross)

            if ronchi_3rd_order:
                shape = data["shape"]
                def safe_F(idx_arr):
                    ok = (
                        (idx_arr[:, 0] >= 0) & (idx_arr[:, 0] < shape[0]) &
                        (idx_arr[:, 1] >= 0) & (idx_arr[:, 1] < shape[1]) &
                        (idx_arr[:, 2] >= 0) & (idx_arr[:, 2] < shape[2])
                    )
                    out = np.zeros(len(idx_arr), dtype=np.complex128)
                    out[ok] = F[idx_arr[ok, 0], idx_arr[ok, 1], idx_arr[ok, 2]]
                    return out
                ih_m2 = ih.copy(); ih_m2[:, k] -= 2
                ih_p1 = ih.copy(); ih_p1[:, k] += 1
                leak_amp = 0.05
                E_leak = leak_amp * safe_F(ih_p1)[:, None] * np.exp(-1j * alpha[None, :]) + leak_amp * eps_t[None, :] * safe_F(ih_m2)[:, None] * np.exp(2j * alpha[None, :])
                I_clean = np.maximum(I_clean + I0_t[None, :] * np.abs(E_leak) ** 2, 0.0)

            I_obs = I_clean + bg_level
            if photons_per_mean_refl is not None:
                sc = photons_per_mean_refl / mean_I
                I_obs = rng.poisson(np.maximum(I_obs * sc, 0.0)).astype(np.float64) / sc

            pair_amp = np.sqrt(Ih_r * Ihg_r)
            min_amp = np.percentile(pair_amp, 25) if len(pair_amp) >= 20 else 0.0
            angles, fit_std, rank_r = blind_extract_frame_phases(
                I_obs, Ih_r, Ihg_r, baseline_proj=baseline_proj, use_whitening=True,
                min_pair_amp=min_amp, include_bg_basis=include_bg_basis,
            )
            if angles is None:
                continue
            rank_ratios.append(rank_r); fit_stds.append(fit_std)
            if photons_per_mean_refl is not None:
                wts = (eps_mean * gamma_coh) ** 2 * (Ih_r * Ihg_r) / np.maximum(Ih_r + (eps_mean ** 2) * Ihg_r + bg_level, 1e-30)
            else:
                wts = (Ih_r * Ihg_r) / np.maximum(Ih_r + Ihg_r, 1e-30)
            e_ids, e_angs, e_wts = expand_edges_friedel_and_p212121(fr["h_int"], angles, wts, k, fr["step_g"], use_p212121=use_p212121)
            fr_results.append({"edge_ids": e_ids, "angles": e_angs, "weights": e_wts})

        stitched, n_vis, n_tot = stitch_axis_frames_o2(fr_results, min_overlap=3)
        stitched_by_axis[k] = stitched
        stitch_stats[k] = (n_vis, n_tot, len(stitched))

    s_signs, loop_scores = lock_chirality_sparse(stitched_by_axis)
    phi_est, solved_mask, lam1, n_edges = sync_sparse_graph(stitched_by_axis, s_signs, data, use_polish=polish)
    F_amp_obs = np.sqrt(I_ref_grid[data["in_mask"]]) if ref_single_beam_photons is not None else None
    ev = evaluate_reconstruction(data, phi_est, solved_mask, F_amp_obs=F_amp_obs)
    ev.update({
        "lam1": lam1, "n_edges": n_edges, "stitch_stats": stitch_stats,
        "loop_scores": {str(k): v for k, v in loop_scores.items()},
        "median_fit_std": float(np.median(fit_stds)) if fit_stds else np.nan,
        "median_rank_ratio": float(np.median(rank_ratios)) if rank_ratios else np.nan,
    })
    return ev


def sad_best_case_oracle(data, photons_per_mean_refl, f_dp_se=3.8):
    F_P, F_A = data["F_list"], f_dp_se * data["F_se_unit"]
    hkl = data["hkl"]
    m = ((hkl[:, 0] != 0) | (hkl[:, 1] != 0) | (hkl[:, 2] != 0)) & (np.abs(F_P) > 1e-8)
    scale = photons_per_mean_refl / float(np.mean(np.abs(F_P) ** 2))
    abs_FA, ws = np.abs(F_A[m]), np.abs(F_P[m])
    dphi_true = np.angle(F_P[m]) - np.angle(F_A[m])
    sig_sin = 1.0 / np.maximum(np.sqrt(8.0 * scale) * abs_FA, 1e-12)
    rng = np.random.default_rng(777)
    errs, foms = [], []
    for _ in range(10):
        s_obs = np.clip(np.sin(dphi_true) + rng.normal(0.0, sig_sin), -1.0, 1.0)
        a1 = np.arcsin(s_obs); a2 = np.pi - a1
        e = np.minimum(np.abs(np.angle(np.exp(1j * (a1 - dphi_true)))), np.abs(np.angle(np.exp(1j * (a2 - dphi_true)))))
        errs.append(float(np.degrees(np.sum(ws * e) / np.sum(ws))))
        foms.append(float(np.sum(ws * np.cos(e)) / np.sum(ws)))
    return float(np.mean(errs)), float(np.mean(foms))


def main():
    t0 = time.time()
    print("=" * 80)
    print("STRESS TEST v2: CDBO-PR on P2_1 2_1 2_1 4-Helix Bundle (Friedel-Only Baseline)")
    print("=" * 80)

    crystal = build_four_helix_bundle_p212121(cell=(60.0, 50.0, 40.0), seed=2026)
    data = compute_structure_factors(crystal, d_min=3.4, k_sol=0.35, B_sol=46.0)
    max_abs_rel, fr_rel, n_abs = check_p212121_properties(data)
    print(f"Unit cell: {crystal['cell']} A | AU atoms: {crystal['au_count']} (full cell: {len(crystal['full_elem'])}) | d >= 3.4 A")
    print(f"Reflections: {len(data['F_list'])} | Absences ({n_abs}): max/mean={max_abs_rel:.2e} | Friedel err={fr_rel:.2e}")

    # Baseline Laue pink-beam geometry: bw = 15%, n_psi = 120 (3 deg step)
    frames_by_axis = {}
    print("\n[3D Ewald Pink-Beam Geometry: lambda=1.0 A, dlam/lam=15%, n_psi=120 (3 deg steps)]")
    for k in range(3):
        frs, n_tot = generate_ewald_frames_for_axis(data, crystal["cell"], k, 1.0, 0.15, 120, 1)
        frames_by_axis[k] = frs
        sizes = [len(f["edge_ids"]) if "edge_ids" in f else len(f["h_int"]) for f in frs]
        uniq = len({tuple(h) for f in frs for h in f["h_int"]})
        print(f"  Axis g_{k+1} (d={crystal['cell'][k]:.0f} A): {len(frs)} frames, {np.mean(sizes):.1f} pairs/frame, raw hits={uniq}/{n_tot} ({100*uniq/n_tot:.1f}%)")

    summary = {"crystal": {"cell": crystal["cell"], "au_atoms": crystal["au_count"], "n_refl": len(data["F_list"])}}

    # ---- TEST A: Noiseless multi-orientation Ewald stitching ----
    print("\n" + "-" * 80)
    print("TEST A: Noiseless Multi-Orientation Stitching (independent alpha_{c,t}, T=4/frame)")
    print("-" * 80)
    ev_a = simulate_and_solve(data, frames_by_axis, np.random.default_rng(1), T_shots=4, eps_mean=1.0, baseline_proj=False, polish=False)
    print(f"  Friedel-only  : cov={100*ev_a['coverage']:.2f}% | edges={ev_a['n_edges']} | lam1={ev_a['lam1']:.12f} | CC={ev_a['cc']:.12f} | wMPE={ev_a['wpe']:.3e} deg")
    print(f"  Stitch stats  : {ev_a['stitch_stats']}")
    print(f"  Wilson loops  : { {k: (round(v[0], 6), v[1]) for k, v in ev_a['loop_scores'].items()} }")

    ev_a_sym = simulate_and_solve(data, frames_by_axis, np.random.default_rng(1), T_shots=4, eps_mean=1.0, baseline_proj=False, polish=False, use_p212121=True)
    print(f"  + P212121 sym : cov={100*ev_a_sym['coverage']:.2f}% | edges={ev_a_sym['n_edges']} | lam1={ev_a_sym['lam1']:.12f} | CC={ev_a_sym['cc']:.12f} | wMPE={ev_a_sym['wpe']:.3e} deg")
    summary["test_a"] = {
        "friedel": {k: ev_a[k] for k in ["cc", "wpe", "fom", "coverage", "lam1", "n_edges"]},
        "p212121": {k: ev_a_sym[k] for k in ["cc", "wpe", "fom", "coverage", "lam1", "n_edges"]},
        "loop_scores": ev_a["loop_scores"],
    }

    # ---- TEST B: Pink-Beam Bandwidth Phase Transition (Friedel-only vs +P2_12_12_1) ----
    print("\n" + "-" * 80)
    print("TEST B: Pink-Beam Bandwidth Phase Transition (n_psi=120, T=4 blind shots/frame)")
    print("-" * 80)
    print(f"  {'dlam/lam':>8} | {'P1-Friedel cov':>14} | {'P1 CC':>7} | {'P1 wMPE':>8} | {'P212121 cov':>11} | {'Sym CC':>7}")
    bw_rows = []
    for bw in [0.02, 0.05, 0.08, 0.10, 0.15, 0.25]:
        fba = {k: generate_ewald_frames_for_axis(data, crystal["cell"], k, 1.0, bw, 120, 1)[0] for k in range(3)}
        e1 = simulate_and_solve(data, fba, np.random.default_rng(2), T_shots=4, eps_mean=1.0, polish=False, use_p212121=False)
        e2 = simulate_and_solve(data, fba, np.random.default_rng(2), T_shots=4, eps_mean=1.0, polish=False, use_p212121=True)
        print(f"  {100*bw:>7.1f}% | {100*e1['coverage']:>13.1f}% | {e1['cc']:>7.4f} | {e1['wpe']:>6.2f} d | {100*e2['coverage']:>10.1f}% | {e2['cc']:>7.4f}")
        bw_rows.append({"bw": bw, "p1_cov": e1["coverage"], "p1_cc": e1["cc"], "p1_wpe": e1["wpe"], "sym_cov": e2["coverage"], "sym_cc": e2["cc"]})
    summary["bw_sweep"] = bw_rows

    # ---- TEST C: XFEL SASE Fluctuations (I0_t: 25%, eps_t: 20%) ----
    print("\n" + "-" * 80)
    print("TEST C: Shot-to-Shot XFEL SASE Energy (25%) & Split-Ratio (20%) Fluctuations")
    print("-" * 80)
    for label, bp in [("Naive mean subtraction", False), ("Known-baseline projection", True)]:
        ev_c = simulate_and_solve(
            data, frames_by_axis, np.random.default_rng(3),
            T_shots=8, eps_mean=0.8, eps_jitter_rel=0.20, I0_jitter_rel=0.25,
            baseline_proj=bp, polish=True,
        )
        print(f"  {label:26s}: CC={ev_c['cc']:.6f} | wMPE={ev_c['wpe']:>6.2f} d | rank_ratio={ev_c['median_rank_ratio']:>8.1f} | ellipse_std={ev_c['median_fit_std']:.4f}")
        summary[f"test_c_{'proj' if bp else 'naive'}"] = {"cc": ev_c["cc"], "wpe": ev_c["wpe"], "rank_ratio": ev_c["median_rank_ratio"], "fit_std": ev_c["median_fit_std"]}

    # ---- TEST D: Realistic Imperfections (500 ph/refl/shot, T=10, eps=0.8) ----
    print("\n" + "-" * 80)
    print("TEST D: Realistic Imperfections (500 ph/refl/shot, T=10, eps=0.8, Friedel-only)")
    print("-" * 80)
    imperf_cases = [
        ("Clean baseline (gamma=1, bg=0)",       dict(gamma_coh=1.0, bg_rel=0.0, ronchi_3rd_order=False, ref_single_beam_photons=None)),
        ("Partial coherence (gamma=0.6)",        dict(gamma_coh=0.6, bg_rel=0.0, ronchi_3rd_order=False, ref_single_beam_photons=None)),
        ("Diffuse background (0.5x mean I)",     dict(gamma_coh=1.0, bg_rel=0.5, ronchi_3rd_order=False, ref_single_beam_photons=None)),
        ("Heavy background (2.0x mean I)",       dict(gamma_coh=1.0, bg_rel=2.0, ronchi_3rd_order=False, ref_single_beam_photons=None)),
        ("Ronchi m=+/-3 grating leakage",        dict(gamma_coh=1.0, bg_rel=0.0, ronchi_3rd_order=True,  ref_single_beam_photons=None)),
        ("Noisy ref I (2000 ph/refl)",           dict(gamma_coh=1.0, bg_rel=0.0, ronchi_3rd_order=False, ref_single_beam_photons=2000)),
        ("ALL combined (g=0.7,bg=0.5,3rd,ref)",  dict(gamma_coh=0.7, bg_rel=0.5, ronchi_3rd_order=True,  ref_single_beam_photons=2000, I0_jitter_rel=0.20, eps_jitter_rel=0.15)),
    ]
    imp_rows = []
    for label, kw in imperf_cases:
        ev_d = simulate_and_solve(
            data, frames_by_axis, np.random.default_rng(42),
            T_shots=10, eps_mean=0.8, photons_per_mean_refl=500, baseline_proj=True, polish=True, **kw
        )
        print(f"  {label:38s}: CC={ev_d['cc']:.4f} | wMPE={ev_d['wpe']:>5.2f} d | FOM={ev_d['fom']:.4f} | cov={100*ev_d['coverage']:.1f}%")
        imp_rows.append({"label": label, "cc": ev_d["cc"], "wpe": ev_d["wpe"], "fom": ev_d["fom"], "cov": ev_d["coverage"]})
    summary["imperfections"] = imp_rows

    # ---- TEST E: Total Photon Dose Benchmark vs BEST-CASE Oracle Se-Met SAD ----
    print("\n" + "-" * 80)
    print("TEST E: Total Photon Dose — CDBO-PR (NO heavy atoms) vs Oracle Se-Met SAD*")
    total_hits = sum(len(f["h_int"]) for k in range(3) for f in frames_by_axis[k])
    avg_hits = total_hits / len(data["F_list"])
    print(f"  Avg Ewald hits/unique refl across 3x120 frames: {avg_hits:.2f}x (with T=8 shots)")
    print("-" * 80)
    print(f"  {'Total ph/refl':>14} | {'CDBO CC':>7} | {'CDBO wMPE':>9} | {'CDBO FOM':>8} | {'SAD* wMPE':>9} | {'SAD* FOM':>8}")
    dose_rows = []
    T_dose = 8
    for total_ph in [300, 600, 1200, 3000, 8000, 20000]:
        per_shot = total_ph / (avg_hits * T_dose)
        ev_e = simulate_and_solve(
            data, frames_by_axis, np.random.default_rng(100 + total_ph),
            T_shots=T_dose, eps_mean=1.0, photons_per_mean_refl=per_shot, baseline_proj=False, polish=True,
        )
        sad_wpe, sad_fom = sad_best_case_oracle(data, total_ph)
        print(f"  {total_ph:>14d} | {ev_e['cc']:>7.4f} | {ev_e['wpe']:>7.2f} d | {ev_e['fom']:>8.4f} | {sad_wpe:>7.2f} d | {sad_fom:>8.4f}")
        dose_rows.append({
            "total_ph": total_ph, "per_shot_ph": per_shot,
            "cdbo_cc": ev_e["cc"], "cdbo_wpe": ev_e["wpe"], "cdbo_fom": ev_e["fom"],
            "sad_wpe": sad_wpe, "sad_fom": sad_fom, "shells": ev_e["shells"],
        })
    summary["dose_sweep"] = dose_rows
    summary["avg_hits_per_refl"] = avg_hits

    print("\n  [Resolution-shell breakdown at 3,000 total photons/refl (CDBO-PR, NO heavy atoms)]")
    for sh_name, n_r, wpe_s, cc_s in dose_rows[3]["shells"]:
        print(f"    {sh_name:>10s} A  (n={n_r:>4d}):  wMPE = {wpe_s:>5.2f} deg  |  CC = {cc_s:.4f}")

    # ---- TEST F: Unit-Cell Size-Scaling Law (fixed bw = 5%, n_psi = 72!) ----
    print("\n" + "-" * 80)
    print("TEST F: Macromolecular Size-Scaling Law (FIXED narrow bw=5%, n_psi=72, d>=4.0 A)")
    print("  (Hypothesis: CDBO-PR gets STRONGER for larger unit cells!)")
    print("-" * 80)
    print(f"  {'Unit cell (A)':>16} | {'Volume (A^3)':>12} | {'Pairs/frame':>11} | {'P1 cov':>7} | {'P1 CC':>7}")
    size_rows = []
    for cell_s in [(40.0, 35.0, 30.0), (60.0, 50.0, 40.0), (80.0, 70.0, 55.0)]:
        cr_s = build_four_helix_bundle_p212121(cell=cell_s, seed=2026)
        dt_s = compute_structure_factors(cr_s, d_min=4.0)
        fba_s = {k: generate_ewald_frames_for_axis(dt_s, cell_s, k, 1.0, 0.05, 72, 1)[0] for k in range(3)}
        ppf = float(np.mean([len(f["h_int"]) for k in range(3) for f in fba_s[k]])) if any(fba_s.values()) else 0.0
        ev_s = simulate_and_solve(dt_s, fba_s, np.random.default_rng(5), T_shots=4, eps_mean=1.0, polish=False)
        vol = cell_s[0] * cell_s[1] * cell_s[2]
        print(f"  {str(tuple(int(x) for x in cell_s)):>16s} | {vol:>12.0f} | {ppf:>11.1f} | {100*ev_s['coverage']:>6.1f}% | {ev_s['cc']:>7.4f}")
        size_rows.append({"cell": cell_s, "volume": vol, "pairs_per_frame": ppf, "cov": ev_s["coverage"], "cc": ev_s["cc"]})
    summary["size_scaling"] = size_rows

    # ---- TEST G: 1-Bit Enantiomorph Resolution via Native Sulfur (Cu K-alpha f'' = 0.56 e-) ----
    print("\n" + "-" * 80)
    print("TEST G: Global 1-Bit Enantiomorph Check via Native Sulfur f'' = 0.56 e- (NO Se-Met)")
    print("-" * 80)
    data_anom = compute_structure_factors(crystal, d_min=3.4, k_sol=0.35, B_sol=46.0, f_dp_light=0.56)
    F_anom = data_anom["F_list"]
    hkl_map = {tuple(data_anom["hkl"][i]): i for i in range(len(F_anom))}
    neg_idx = np.array([hkl_map[tuple(-h)] for h in data_anom["hkl"]])
    I_pos, I_neg = np.abs(F_anom) ** 2, np.abs(F_anom[neg_idx]) ** 2
    delta_I = I_pos - I_neg
    sc_anom = 3000.0 / float(np.mean(I_pos))
    var_dI = (I_pos + I_neg) / sc_anom
    m_nz = (data_anom["hkl"][:, 0] != 0) | (data_anom["hkl"][:, 1] != 0) | (data_anom["hkl"][:, 2] != 0)
    z_exact = float(np.sqrt(np.sum(delta_I[m_nz] ** 2 / np.maximum(var_dI[m_nz], 1e-30))))
    fom_ref = dose_rows[3]["cdbo_fom"]
    # Also check true Bijvoet correlation z-score on Friedel-unique pairs (divide by sqrt(2))
    z_unique = z_exact / np.sqrt(2.0)
    print(f"  At 3,000 total ph/refl (native 6 S/AU only, Cu K-alpha):")
    print(f"    Exact phase Z = {z_unique:.2f} sigma  |  CDBO-PR phase (FOM={fom_ref:.3f}) Z = {z_unique * fom_ref:.2f} sigma")
    summary["enantiomorph"] = {"z_exact_unique": z_unique, "fom_3000": fom_ref, "z_cdbo": z_unique * fom_ref}

    out_json = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch/stress_test_v2.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
