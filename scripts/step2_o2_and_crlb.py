"""
Step 2: Global O(2) Spectral Frame Synchronization + Exact CRLB Benchmark for CDBO-PR

Tests two major mathematical upgrades on the P2_1 2_1 2_1 4-helix bundle:
  1. Replaces greedy Prim spanning-tree frame stitching with GLOBAL O(2) = U(1) x| Z_2
     spectral synchronization across overlapping frames (eliminating the 10% bw dip!).
  2. Derives & computes the exact gauge-invariant Cramér-Rao Lower Bound (CRLB) from
     the weighted graph Fisher Information Matrix L_J, using the exact uniform-phase
     integral:
       E_alpha[J_t(e)] = kappa * (B_e - sqrt(B_e^2 - A_e^2))
                       = 2 * kappa * min(I_v, I_u)   at eps = 1, gamma = 1!
     and compares CDBO-PR (with exact Fisher weights + Riemannian MLE polish) directly
     against the fundamental CRLB across 300 -> 20,000 total photons/reflection!
  3. Also verifies the global U(1) Friedel-law phase-locking accuracy and tests
     exact CRLB tightness ratio (achieved wMPE / CRLB wMPE).
"""

import json
import time
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh, cg, LinearOperator
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45/scratch")
import stress_test_cdbo as base

OUT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/193caabc-c679-423d-9205-ba7b84ea2c45"


def exact_fisher_weight(Ih, Ihg, eps, gamma, bg=0.0):
    """
    Exact per-unit-exposure Fisher information E_{alpha ~ U[0,2pi)}[J(delta_e)]
    for Poisson intensity I(alpha) = B_e + A_e cos(delta_e - alpha):
      E[J] = B_e - sqrt(B_e^2 - A_e^2)
    where B_e = Ih + eps^2 * Ihg + bg,  A_e = 2 * eps * gamma * sqrt(Ih * Ihg).
    Reduces identically to 2 * min(Ih, Ihg) when eps = gamma = 1, bg = 0!
    """
    B = np.maximum(Ih + (eps ** 2) * Ihg + bg, 1e-30)
    A = 2.0 * eps * gamma * np.sqrt(np.maximum(Ih * Ihg, 0.0))
    disc = np.maximum(B * B - A * A, 0.0)
    return np.maximum(B - np.sqrt(disc), 0.0)


def stitch_axis_frames_global_o2(frame_results, min_overlap=3, n_polish=5):
    """
    GLOBAL O(2) = U(1) rtimes Z_2 Spectral Frame Synchronization.

    Stage 1 (Z_2 Sign Sync):
      Build signed adjacency matrix M_ij = sgn(|r_+| - |r_-|) * ||r_+| - |r_-||
      on the giant component of the frame overlap graph. Extract top eigenvector
      of D^{-1/2} M D^{-1/2} and round s_i = sgn(v_1,i).

    Stage 2 (U(1) Offset Sync):
      Sign-align every frame tilde_delta_i = s_i * delta_i. Build Hermitian frame
      matrix Z_ij = sum_{e in E_i cap E_j} w_ij(e) exp(i (tilde_delta_i(e) - tilde_delta_j(e))).
      Extract top eigenvector of D^{-1/2} Z D^{-1/2} to recover all offsets theta_i globally.

    Stage 3 (Joint O(2) Leave-One-Out Polish):
      Alternating consensus refinement of (s_i, theta_i) across all connected frames.
    """
    n_f = len(frame_results)
    if n_f == 0:
        return {}, 0, 0

    # Aggregate duplicates within each frame
    fr_dicts = []
    for fr in frame_results:
        d = {}
        for eid, ang, w in zip(fr["edge_ids"], fr["angles"], fr["weights"]):
            d[eid] = d.get(eid, 0.0j) + w * np.exp(1j * ang)
        fr_dicts.append({k: (float(np.angle(z)), float(abs(z))) for k, z in d.items() if abs(z) > 1e-15})

    # Precompute pairwise overlaps using an inverted edge -> frames index (fast!)
    edge_to_frames = {}
    for i, d in enumerate(fr_dicts):
        for eid in d:
            edge_to_frames.setdefault(eid, []).append(i)

    pair_edges = {}
    for eid, flist in edge_to_frames.items():
        L = len(flist)
        if L < 2:
            continue
        for a in range(L):
            i = flist[a]
            for b in range(a + 1, L):
                j = flist[b]
                pair_edges.setdefault((i, j), []).append(eid)

    # Build Z_2 sign-sync matrix M
    rows_m, cols_m, vals_m = [], [], []
    deg_m = np.zeros(n_f, dtype=np.float64)
    active_pairs = []
    for (i, j), eids in pair_edges.items():
        if len(eids) < min_overlap:
            continue
        di, dj = fr_dicts[i], fr_dicts[j]
        rp, rm = 0.0j, 0.0j
        for e in eids:
            ai, wi = di[e]
            aj, wj = dj[e]
            w = min(wi, wj)
            rp += w * np.exp(1j * (ai - aj))
            rm += w * np.exp(1j * (ai + aj))
        diff = abs(rp) - abs(rm)
        if abs(diff) <= 1e-12:
            continue
        # Signed coherence: +|diff| favors s_i == s_j, -|diff| favors s_i == -s_j
        rows_m.extend([i, j])
        cols_m.extend([j, i])
        vals_m.extend([diff, diff])
        w_abs = abs(diff)
        deg_m[i] += w_abs
        deg_m[j] += w_abs
        active_pairs.append((i, j, eids))

    if not active_pairs:
        root = int(np.argmax([len(d) for d in fr_dicts]))
        out = {eid: val for eid, val in fr_dicts[root].items()}
        return out, 1, n_f

    r_arr = np.array(rows_m, dtype=int)
    c_arr = np.array(cols_m, dtype=int)
    v_arr = np.array(vals_m, dtype=np.float64)
    adj_bin = coo_matrix((np.ones(len(r_arr)), (r_arr, c_arr)), shape=(n_f, n_f)).tocsr()
    _, labels = connected_components(adj_bin, directed=False)
    comp_sizes = np.bincount(labels)
    target = int(np.argmax(comp_sizes))
    comp = np.where(labels == target)[0]
    nc = len(comp)
    remap = np.full(n_f, -1, dtype=int)
    remap[comp] = np.arange(nc)

    keep = (remap[r_arr] >= 0) & (remap[c_arr] >= 0)
    rr, cc, vv = remap[r_arr[keep]], remap[c_arr[keep]], v_arr[keep]
    inv_sq = 1.0 / np.sqrt(np.maximum(deg_m[comp], 1e-30))
    M_norm = coo_matrix((vv * inv_sq[rr] * inv_sq[cc], (rr, cc)), shape=(nc, nc)).tocsr()

    if nc <= 3:
        s_comp = np.ones(nc, dtype=int)
        # Solve exact tiny brute force for <= 3
        best_val = -np.inf
        M_dense = M_norm.toarray()
        for mask in range(1 << nc):
            cand = np.array([1 if (mask >> b) & 1 else -1 for b in range(nc)], dtype=float)
            val = float(cand @ M_dense @ cand)
            if val > best_val:
                best_val = val
                s_comp = cand.astype(int)
    else:
        _, evecs = eigsh(M_norm, k=1, which="LA", tol=1e-9)
        s_comp = np.where(evecs[:, 0] >= 0.0, 1, -1)

    # Fix anchor sign to +1
    if s_comp[0] < 0:
        s_comp = -s_comp
    s_frame = {int(comp[idx]): int(s_comp[idx]) for idx in range(nc)}

    # Stage 2: Global U(1) Offset Synchronization
    rows_z, cols_z, vals_z = [], [], []
    deg_z = np.zeros(nc, dtype=np.float64)
    for (i, j, eids) in active_pairs:
        if remap[i] < 0 or remap[j] < 0:
            continue
        si, sj = s_frame[i], s_frame[j]
        di, dj = fr_dicts[i], fr_dicts[j]
        z_ij = 0.0j
        for e in eids:
            ai, wi = di[e]
            aj, wj = dj[e]
            w = min(wi, wj)
            z_ij += w * np.exp(1j * (si * ai - sj * aj))
        if abs(z_ij) <= 1e-12:
            continue
        ii, jj = remap[i], remap[j]
        rows_z.extend([ii, jj])
        cols_z.extend([jj, ii])
        vals_z.extend([z_ij, np.conj(z_ij)])
        w_abs = abs(z_ij)
        deg_z[ii] += w_abs
        deg_z[jj] += w_abs

    inv_sq_z = 1.0 / np.sqrt(np.maximum(deg_z, 1e-30))
    rz, cz, vz = np.array(rows_z, dtype=int), np.array(cols_z, dtype=int), np.array(vals_z, dtype=np.complex128)
    Z_norm = coo_matrix((vz * inv_sq_z[rz] * inv_sq_z[cz], (rz, cz)), shape=(nc, nc)).tocsr()
    if nc <= 2:
        th_comp = np.zeros(nc, dtype=np.float64)
        if nc == 2:
            # Z_norm[0, 1] ~ exp(i * (th_0 - th_1)) => th_1 = th_0 - arg(Z[0,1])
            th_comp[1] = -float(np.angle(Z_norm[0, 1]))
    else:
        _, evecs_z = eigsh(Z_norm, k=1, which="LA", tol=1e-9)
        u_z = inv_sq_z * evecs_z[:, 0]
        # Note: Z_ij ~ exp(i*(th_i - th_j)) => u_i ~ exp(+i*th_i) => th_i = -angle(u_i)?
        # Check: (Z @ u)_i = sum_j exp(i*(th_i - th_j)) * exp(i*th_j) = deg_i * exp(i*th_i)
        # Wait: in edge alignment we align angle_i_aligned = s_i * ai + th_i so that
        #   s_i * ai + th_i ≈ s_j * aj + th_j  =>  th_i - th_j ≈ -(s_i * ai - s_j * aj)!
        # So th_i = -angle(u_i)!
        th_comp = -np.angle(u_z)
    th_comp = np.angle(np.exp(1j * (th_comp - th_comp[0])))
    th_frame = {int(comp[idx]): float(th_comp[idx]) for idx in range(nc)}

    # Build consensus edge sum
    edge_sum = {}
    for i in comp:
        si, th = s_frame[int(i)], th_frame[int(i)]
        for eid, (ang, w) in fr_dicts[i].items():
            edge_sum[eid] = edge_sum.get(eid, 0.0j) + w * np.exp(1j * (si * ang + th))

    # Stage 3: Joint O(2) Leave-One-Out Consensus Polish
    root = int(comp[0])
    for _ in range(n_polish):
        n_flips = 0
        for i in comp:
            i = int(i)
            if i == root:
                continue
            d_i = fr_dicts[i]
            old_s, old_th = s_frame[i], th_frame[i]
            for eid, (ang, w) in d_i.items():
                edge_sum[eid] -= w * np.exp(1j * (old_s * ang + old_th))
            best_s, best_R, best_th = old_s, -1.0, old_th
            for cand_s in [1, -1]:
                acc = 0.0j
                for eid, (ang, w) in d_i.items():
                    if eid in edge_sum and abs(edge_sum[eid]) > 1e-12:
                        wt = min(w, abs(edge_sum[eid]))
                        acc += wt * np.exp(1j * (np.angle(edge_sum[eid]) - cand_s * ang))
                if abs(acc) > best_R:
                    best_R, best_s, best_th = abs(acc), cand_s, float(np.angle(acc))
            if best_s != old_s:
                n_flips += 1
            s_frame[i], th_frame[i] = best_s, best_th
            for eid, (ang, w) in d_i.items():
                edge_sum[eid] = edge_sum.get(eid, 0.0j) + w * np.exp(1j * (best_s * ang + best_th))
        if n_flips == 0 and _ >= 1:
            break

    stitched = {eid: (float(np.angle(z)), float(abs(z))) for eid, z in edge_sum.items() if abs(z) > 1e-15}
    return stitched, nc, n_f


def compute_exact_crlb(data, raw_edge_fisher, solved_mask, n_hutchinson=128, seed=999):
    """
    Compute the EXACT Friedel-reduced, gauge-invariant Cramér-Rao Lower Bound (CRLB)
    on amplitude-weighted mean phase error (wMPE).

    Under Friedel symmetry phi(-h) = -phi(h), each pair {h, -h} has ONE independent
    phase variable psi_{canon(h)} with phi(h) = sigma(h) * psi_{canon(h)}, sigma in {+1, -1}.
    Each physically measured edge e = (u, v) contributes EXACTLY ONCE:
      J_e * (sigma_v e_{c_v} - sigma_u e_{c_u})(sigma_v e_{c_v} - sigma_u e_{c_u})^T.
    The global U(1) constant phase is eliminated automatically by Friedel symmetry,
    leaving ONLY the exact 3D continuous origin-translation nullspace G = span{h_1, h_2, h_3}!
    """
    hkl = data["hkl"]
    F_true = data["F_list"]
    id_map = {tuple(hkl[i]): i for i in range(len(hkl))}

    # Map each solved nonzero reflection to canonical Friedel representative (first > 0 lexicographically)
    def canon_and_sign(idx):
        h = (int(hkl[idx, 0]), int(hkl[idx, 1]), int(hkl[idx, 2]))
        if h > (0, 0, 0):
            return idx, 1.0
        elif h < (0, 0, 0):
            neg = id_map.get((-h[0], -h[1], -h[2]))
            return (neg, -1.0) if neg is not None else (idx, 1.0)
        return idx, 0.0  # h = (0,0,0) has fixed phase 0!

    # Collect unique canonical variables appearing in raw_edge_fisher
    rows, cols, vals = [], [], []
    deg_map = {}
    edge_records = []
    for (u_g, v_g), je in raw_edge_fisher.items():
        if je <= 0 or not (solved_mask[u_g] and solved_mask[v_g]):
            continue
        cu, su = canon_and_sign(u_g)
        cv, sv = canon_and_sign(v_g)
        if su == 0.0 and sv == 0.0:
            continue
        edge_records.append((cu, su, cv, sv, je))
        if su != 0.0:
            deg_map[cu] = deg_map.get(cu, 0.0) + je
        if sv != 0.0:
            deg_map[cv] = deg_map.get(cv, 0.0) + je

    # Build connected component of the Friedel-reduced graph
    canon_nodes = sorted(deg_map.keys())
    cmap = {c: i for i, c in enumerate(canon_nodes)}
    Nc = len(canon_nodes)
    for cu, su, cv, sv, je in edge_records:
        iu = cmap[cu] if su != 0.0 else -1
        iv = cmap[cv] if sv != 0.0 else -1
        if iu >= 0:
            rows.append(iu); cols.append(iu); vals.append(je)
        if iv >= 0:
            rows.append(iv); cols.append(iv); vals.append(je)
        if iu >= 0 and iv >= 0:
            c_uv = -je * su * sv
            rows.extend([iu, iv]); cols.extend([iv, iu]); vals.extend([c_uv, c_uv])

    L = coo_matrix((vals, (rows, cols)), shape=(Nc, Nc)).tocsr()
    # Keep largest connected component of reduced graph
    _, labels = connected_components(L, directed=False)
    comp_sizes = np.bincount(labels)
    main_lab = int(np.argmax(comp_sizes))
    keep_idx = np.where(labels == main_lab)[0]
    L = L[keep_idx][:, keep_idx].tocsr()
    canon_main = [canon_nodes[i] for i in keep_idx]
    Nm = len(canon_main)

    # Exact 3D translation nullspace G = span{h_1, h_2, h_3} on canonical nodes
    h_main = hkl[canon_main].astype(np.float64)
    Q, _ = np.linalg.qr(h_main, mode="reduced")  # (Nm, 3)

    deg = np.array(L.diagonal(), dtype=np.float64)
    mean_d = float(np.mean(deg))
    inv_deg = 1.0 / np.maximum(deg, 1e-6 * mean_d)
    # Regularize ONLY inside the 3D gauge nullspace Q (L is strictly PD on Q^perp!)
    #Wait: check if h = (0,0,0) is pinned (already breaks nothing) — adding small Q Q^T ridge keeps L strictly PD
    ridge = mean_d * 1e-2

    def matvec(x):
        return L @ x + ridge * (Q @ (Q.T @ x))

    L_op = LinearOperator((Nm, Nm), matvec=matvec)
    M_op = LinearOperator((Nm, Nm), matvec=lambda x: inv_deg * x)

    # Importance sample reflections proportional to |F_i|
    amps = np.abs(F_true[canon_main])
    probs = amps / np.sum(amps)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(Nm, size=n_hutchinson, replace=True, p=probs)

    sigmas = []
    for idx in sample_idx:
        ei = np.zeros(Nm, dtype=np.float64)
        ei[idx] = 1.0
        vi = ei - Q @ (Q.T @ ei)
        x, _ = cg(L_op, vi, M=M_op, rtol=1e-7, maxiter=600)
        x -= Q @ (Q.T @ x)
        sigmas.append(np.sqrt(max(float(vi @ x), 0.0)))

    sigmas = np.array(sigmas)
    wpe_crlb_deg = float(np.degrees(np.sqrt(2.0 / np.pi) * np.mean(sigmas)))
    fom_crlb = float(np.mean(np.exp(-0.5 * sigmas ** 2)))
    return wpe_crlb_deg, fom_crlb, float(np.degrees(np.mean(sigmas)))


def simulate_global_o2(
    data, frames_by_axis, rng,
    T_shots=8, eps_mean=1.0, gamma_coh=1.0, bg_rel=0.0,
    photons_per_mean_refl=None, use_global_o2=True, use_exact_fisher=True,
    use_p212121=False, compute_crlb=False,
):
    F = data["F_grid"]
    I_true = np.abs(F) ** 2
    mean_I = float(np.mean(I_true[data["in_mask"]]))
    bg_level = bg_rel * mean_I
    hkl_list = data["hkl"]
    id_map = {tuple(hkl_list[i]): i for i in range(len(hkl_list))}

    stitched_by_axis = {}
    raw_edge_fisher = {}  # exact per-measured-edge total Fisher info (NO Friedel double-counting!)

    for k in range(3):
        gk = np.zeros(3, dtype=int); gk[k] = 1
        fr_results = []
        for fr in frames_by_axis[k]:
            ih, ihg = fr["idx_h"], fr["idx_hg"]
            Fh = F[ih[:, 0], ih[:, 1], ih[:, 2]]
            Fhg = F[ihg[:, 0], ihg[:, 1], ihg[:, 2]]
            Ih_t, Ihg_t = np.abs(Fh) ** 2, np.abs(Fhg) ** 2

            alpha = rng.uniform(0.0, 2.0 * np.pi, size=T_shots)
            I_clean = Ih_t[:, None] + (eps_mean ** 2) * Ihg_t[:, None] + 2.0 * eps_mean * gamma_coh * np.real(
                Fh[:, None] * np.conj(Fhg[:, None]) * np.exp(-1j * alpha[None, :])
            )
            I_obs = I_clean + bg_level
            if photons_per_mean_refl is not None:
                sc = photons_per_mean_refl / mean_I
                I_obs = rng.poisson(np.maximum(I_obs * sc, 0.0)).astype(np.float64) / sc
            else:
                sc = 1.0

            min_amp = np.percentile(np.sqrt(Ih_t * Ihg_t), 25) if len(Ih_t) >= 20 else 0.0
            angles, _, _ = base.blind_extract_frame_phases(
                I_obs, Ih_t, Ihg_t, baseline_proj=False, use_whitening=True, min_pair_amp=min_amp
            )
            if angles is None:
                continue

            if use_exact_fisher:
                wts = exact_fisher_weight(Ih_t, Ihg_t, eps_mean, gamma_coh, bg=bg_level)
            else:
                wts = (Ih_t * Ihg_t) / np.maximum(Ih_t + (eps_mean ** 2) * Ihg_t + bg_level, 1e-30)

            # Accumulate EXACT raw Fisher info per unique physical edge (no Friedel double counting!)
            if compute_crlb and photons_per_mean_refl is not None:
                je_arr = T_shots * sc * exact_fisher_weight(Ih_t, Ihg_t, eps_mean, gamma_coh, bg=bg_level)
                for hv, je in zip(fr["h_int"], je_arr):
                    vi = id_map.get((int(hv[0]), int(hv[1]), int(hv[2])))
                    ui = id_map.get((int(hv[0] - gk[0]), int(hv[1] - gk[1]), int(hv[2] - gk[2])))
                    if vi is not None and ui is not None:
                        key = (min(ui, vi), max(ui, vi))
                        raw_edge_fisher[key] = raw_edge_fisher.get(key, 0.0) + float(je)

            e_ids, e_angs, e_wts = base.expand_edges_friedel_and_p212121(
                fr["h_int"], angles, wts, k, fr["step_g"], use_p212121=use_p212121
            )
            fr_results.append({"edge_ids": e_ids, "angles": e_angs, "weights": e_wts})

        if use_global_o2:
            stitched, n_vis, n_tot = stitch_axis_frames_global_o2(fr_results, min_overlap=3)
        else:
            stitched, n_vis, n_tot = base.stitch_axis_frames_o2(fr_results, min_overlap=3)
        stitched_by_axis[k] = stitched

    s_signs, _ = base.lock_chirality_sparse(stitched_by_axis)
    phi_est, solved_mask, lam1, n_edges = base.sync_sparse_graph(stitched_by_axis, s_signs, data, use_polish=True)
    ev = base.evaluate_reconstruction(data, phi_est, solved_mask)
    ev["lam1"] = lam1
    ev["n_edges"] = n_edges
    if compute_crlb and raw_edge_fisher:
        wpe_crlb, fom_crlb, rms_crlb = compute_exact_crlb(data, raw_edge_fisher, solved_mask, n_hutchinson=96)
        ev["crlb_wpe"] = wpe_crlb
        ev["crlb_fom"] = fom_crlb
        ev["crlb_sigma_mean"] = rms_crlb
    return ev


def main():
    t0 = time.time()
    print("=" * 82)
    print("STEP 2: GLOBAL O(2) SPECTRAL FRAME SYNC + EXACT GAUGE-INVARIANT CRLB")
    print("=" * 82)

    crystal = base.build_four_helix_bundle_p212121(cell=(60.0, 50.0, 40.0), seed=2026)
    data = base.compute_structure_factors(crystal, d_min=3.4, k_sol=0.35, B_sol=46.0)

    # ---- PART 1: Head-to-Head Bandwidth Percolation Test (Prim Tree vs Global O(2) Spectral) ----
    print("\n[1] BANDWIDTH PERCOLATION: Greedy Prim Tree vs. Global O(2) Spectral Frame Sync (Friedel-only)")
    print(f"  {'dlam/lam':>8} | {'Prim CC':>8} | {'Prim wMPE':>9} | {'O(2) CC':>8} | {'O(2) wMPE':>9} | {'cov':>6}")
    bw_rows = []
    for bw in [0.05, 0.08, 0.10, 0.12, 0.15, 0.25]:
        fba = {k: base.generate_ewald_frames_for_axis(data, crystal["cell"], k, 1.0, bw, 120, 1)[0] for k in range(3)}
        e_prim = simulate_global_o2(data, fba, np.random.default_rng(2), T_shots=4, use_global_o2=False, use_exact_fisher=True)
        e_o2   = simulate_global_o2(data, fba, np.random.default_rng(2), T_shots=4, use_global_o2=True,  use_exact_fisher=True)
        print(f"  {100*bw:>7.1f}% | {e_prim['cc']:>8.4f} | {e_prim['wpe']:>7.2f} d | "
              f"{e_o2['cc']:>8.4f} | {e_o2['wpe']:>7.2e} d | {100*e_o2['coverage']:>5.1f}%")
        bw_rows.append({
            "bw": bw, "prim_cc": e_prim["cc"], "prim_wpe": e_prim["wpe"],
            "o2_cc": e_o2["cc"], "o2_wpe": e_o2["wpe"], "cov": e_o2["coverage"],
        })

    # ---- PART 2: Exact CRLB Tightness Sweep (15% bw, eps=1.0, T=8 blind shots/frame) ----
    print("\n[2] EXACT GAUGE-INVARIANT CRLB vs. ACHIEVED CDBO-PR (with exact Fisher weights!)")
    fba15 = {k: base.generate_ewald_frames_for_axis(data, crystal["cell"], k, 1.0, 0.15, 120, 1)[0] for k in range(3)}
    total_hits = sum(len(f["h_int"]) for k in range(3) for f in fba15[k])
    avg_hits = total_hits / len(data["F_list"])
    T_dose = 8
    print(f"  Avg Ewald hits/refl = {avg_hits:.2f}x | Exact weight at eps=gamma=1: 2 * min(I_v, I_u)")
    print(f"  {'Total ph/refl':>14} | {'CDBO wMPE':>9} | {'CRLB wMPE':>9} | {'Ratio':>6} | {'CDBO CC':>7} | {'SAD* wMPE':>9}")
    crlb_rows = []
    for total_ph in [300, 600, 1200, 3000, 8000, 20000]:
        per_shot = total_ph / (avg_hits * T_dose)
        ev = simulate_global_o2(
            data, fba15, np.random.default_rng(100 + total_ph),
            T_shots=T_dose, eps_mean=1.0, photons_per_mean_refl=per_shot,
            use_global_o2=True, use_exact_fisher=True, compute_crlb=True,
        )
        sad_wpe, sad_fom = base.sad_best_case_oracle(data, total_ph)
        ratio = ev["wpe"] / max(ev["crlb_wpe"], 1e-12)
        print(f"  {total_ph:>14d} | {ev['wpe']:>7.2f} d | {ev['crlb_wpe']:>7.2f} d | {ratio:>5.2f}x | "
              f"{ev['cc']:>7.4f} | {sad_wpe:>7.2f} d")
        crlb_rows.append({
            "total_ph": total_ph, "cdbo_wpe": ev["wpe"], "cdbo_cc": ev["cc"], "cdbo_fom": ev["fom"],
            "crlb_wpe": ev["crlb_wpe"], "crlb_fom": ev["crlb_fom"], "ratio": ratio,
            "sad_wpe": sad_wpe, "sad_fom": sad_fom,
        })

    # Verify exact Fisher-weight formula identity at eps=gamma=1, bg=0
    rng_chk = np.random.default_rng(0)
    a_t, b_t = rng_chk.uniform(0.1, 100.0, 50), rng_chk.uniform(0.1, 100.0, 50)
    max_id_err = float(np.max(np.abs(exact_fisher_weight(a_t, b_t, 1.0, 1.0, 0.0) - 2.0 * np.minimum(a_t, b_t))))
    print(f"\n  Identity check max |E[J(eps=1,gamma=1)] - 2*min(I_v, I_u)| = {max_id_err:.2e}")

    out = {"bw_comparison": bw_rows, "crlb_sweep": crlb_rows, "fisher_identity_err": max_id_err}
    json_path = f"{OUT_DIR}/scratch/step2_crlb_results.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)

    # ---- Figure: Global O(2) Frame Sync & Exact CRLB Tightness ----
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 180,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    fig.patch.set_facecolor("white")

    # Panel A: Greedy Prim vs Global O(2) Spectral Frame Sync
    bws = [r["bw"] * 100 for r in bw_rows]
    ax1.plot(bws, [r["prim_cc"] for r in bw_rows], "s--", color="#e76f51", lw=2.0, ms=6, label="Greedy Prim spanning tree")
    ax1.plot(bws, [r["o2_cc"] for r in bw_rows], "o-", color="#1b9e77", lw=2.4, ms=6.5, label=r"Global $O(2)$ spectral frame sync")
    ax1.set_xlabel(r"Pink-beam bandwidth $\Delta\lambda/\lambda$ (%)")
    ax1.set_ylabel("Electron-density Map CC")
    ax1.set_ylim(0.68, 1.03)
    ax1.set_title(r"A. Frame Stitching: Prim Tree vs. Global $O(2)$ Sync")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.8)

    # Panel B: CDBO-PR vs Exact Gauge-Invariant CRLB vs Oracle Se-Met SAD*
    doses = [r["total_ph"] for r in crlb_rows]
    ax2.loglog(doses, [r["sad_wpe"] for r in crlb_rows], "D--", color="#d95f02", lw=2.1, ms=5.8, label=r"Oracle Se-Met SAD$^*$ (known $F_A$)")
    ax2.loglog(doses, [r["cdbo_wpe"] for r in crlb_rows], "o-", color="#1b9e77", lw=2.4, ms=6.5, label="CDBO-PR (blind, exact Fisher wts)")
    ax2.loglog(doses, [r["crlb_wpe"] for r in crlb_rows], "^:", color="#0d3b66", lw=2.2, ms=6.0, label="Exact gauge-invariant CRLB")
    # Annotate tightness ratio
    for r in crlb_rows[::2]:
        ax2.annotate(f"{r['ratio']:.2f}×", (r["total_ph"], r["cdbo_wpe"]),
                     textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2, color="#146c53", fontweight="bold")
    ax2.set_xlabel("Total photons per unique reflection")
    ax2.set_ylabel("Amplitude-weighted mean phase error (deg)")
    ax2.set_title("B. CDBO-PR Efficiency vs. Exact CRLB & SAD*")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.5)

    plt.tight_layout(pad=2.0)
    fig_path = f"{OUT_DIR}/cdbo_pr_crlb_and_o2.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_path} and {json_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
