"""Independent checks for the AI peer review of CDBO-PR (see REVIEW.md).

Reuses the authors' own functions from ../../scripts and changes one assumption
at a time.  Usage:  python review_checks.py <check> [<check> ...]   (or "all")
Each check writes results/<check>.json next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import stress_test_cdbo as base  # noqa: E402
import step2_o2_and_crlb as s2  # noqa: E402

CELL = (60.0, 50.0, 40.0)
DOSES = (300, 1200, 3000, 20000)
LAM0 = 1.0  # Angstrom, as in the authors' benchmark


def setup(bw=0.15, cell=CELL, d_min=3.4, n_psi=120):
    cr = base.build_four_helix_bundle_p212121(cell=cell, seed=2026)
    data = base.compute_structure_factors(cr, d_min=d_min)
    fba = {k: base.generate_ewald_frames_for_axis(data, cell, k, LAM0, bw, n_psi, 1)[0] for k in range(3)}
    return data, fba


def reflection_wavelengths(fr, cell, k):
    """Wavelength selected by each pair in a frame (inverts the authors' geometry)."""
    g = np.zeros(3); g[k] = 1.0 / cell[k]
    gn = np.linalg.norm(g); gh = g / gn
    ref = np.array([1.0, 0, 0]) if k != 0 else np.array([0, 1.0, 0])
    e1 = np.cross(gh, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(gh, e1)
    hc = fr["h_int"] / np.array(cell)
    rhs = 0.5 * (np.sum(hc ** 2, axis=1) + (hc @ gh) * gn)
    r = rhs / ((hc @ e1) * np.cos(fr["psi"]) + (hc @ e2) * np.sin(fr["psi"]))
    return 1.0 / np.sqrt(r ** 2 + 0.25 * gn ** 2)


def run(data, fba, seed, T=8, eps=1.0, ph=None, ref_ph=None, proj=False, I0j=0.0, epsj=0.0,
        chrom_z_um=0.0, chrom_L_um=0.0, gain_sd=0.0, leak=0.0, leak_coherent=True,
        spec_sd=0.0, prim=False, cell=CELL, extractor=None):
    """Authors' global-O(2) pipeline with optional extra physics."""
    rng = np.random.default_rng(seed)
    F = data["F_grid"]; I = np.abs(F) ** 2; mI = float(I[data["in_mask"]].mean())
    Iref = I
    if ref_ph is not None:
        sc = ref_ph / mI
        Iref = np.maximum(rng.poisson(I * sc) / sc, 0.5 / sc)

    def at(ix):
        ok = np.all((ix >= 0) & (ix < np.array(F.shape)), axis=1)
        o = np.zeros(len(ix), complex); o[ok] = F[tuple(ix[ok].T)]
        return o
    st = {}
    for k in range(3):
        res = []
        for fr in fba[k]:
            a, b = fr["idx_h"], fr["idx_hg"]
            Fh, Fg = F[tuple(a.T)], F[tuple(b.T)]
            al = rng.uniform(0, 2 * np.pi, T)
            I0 = rng.lognormal(0, I0j, T) if I0j else np.ones(T)
            ep = np.maximum(eps * (1 + rng.normal(0, epsj, T)), 0.05) if epsj else np.full(T, eps)
            dl = reflection_wavelengths(fr, cell, k) - LAM0                     # Angstrom
            chi = np.pi * chrom_z_um * 1e4 * dl / cell[k] ** 2                  # rad
            damp = np.sinc(chrom_L_um * 1e4 * dl / (2 * cell[k] ** 2))          # sin(x)/x, x = dqz L/2
            c = np.exp(1j * chi)[:, None] * np.exp(-1j * al)[None]
            X = np.abs(Fh)[:, None] ** 2 + ep ** 2 * np.abs(Fg)[:, None] ** 2 \
                + 2 * ep * damp[:, None] * np.real((Fh * np.conj(Fg))[:, None] * c)
            if leak:
                p1 = a.copy(); p1[:, k] += 1
                m2 = a.copy(); m2[:, k] -= 2
                # orders relative to U: 0 -> h, 1 -> h-g, -1 -> h+g, 2 -> h-2g
                E0 = Fh[:, None] + ep * Fg[:, None] * np.exp(1j * al)[None]
                El = leak * (at(p1)[:, None] * np.exp(-1j * al)[None] + ep * at(m2)[:, None] * np.exp(2j * al)[None])
                X = np.abs(E0 + El) ** 2 if leak_coherent else np.abs(E0) ** 2 + np.abs(El) ** 2
            X = X * I0
            if gain_sd:
                X = X * rng.lognormal(0, gain_sd, len(a))[:, None]
            if spec_sd:
                X = X * rng.lognormal(0, spec_sd, X.shape)
            if ph is not None:
                sc = ph / mI
                X = rng.poisson(np.maximum(X * sc, 0)) / sc
            Ih, Ig = Iref[tuple(a.T)], Iref[tuple(b.T)]
            if extractor is not None:
                ang = extractor(X, Ih, Ig)
            else:
                ang = base.blind_extract_frame_phases(X, Ih, Ig, baseline_proj=proj,
                                                      min_pair_amp=np.percentile(np.sqrt(Ih * Ig), 25))[0]
            w = s2.exact_fisher_weight(Ih, Ig, eps, 1.0)
            e = base.expand_edges_friedel_and_p212121(fr["h_int"], ang, w, k)
            res.append(dict(edge_ids=e[0], angles=e[1], weights=e[2]))
        st[k] = (base.stitch_axis_frames_o2 if prim else s2.stitch_axis_frames_global_o2)(res, min_overlap=3)[0]
    s, _ = base.lock_chirality_sparse(st)
    phi, mask, _, _ = base.sync_sparse_graph(st, s, data)
    ev = base.evaluate_reconstruction(data, phi, mask)
    return dict(cc=round(ev["cc"], 4), wmpe_deg=float(f"{ev['wpe']:.4g}"), coverage=round(ev["coverage"], 4))


def augmented_conic(X, Ih, Ig):
    """Bias-free variant of Theorems 1+2: u_m = A p_m + C q_m, solve |u_m| = 1 for A AND C.

    q_m are the two baseline coordinates that the published projection discards."""
    d = np.sqrt(Ih * Ig); Y = X / d[:, None]
    Q, _ = np.linalg.qr(np.column_stack([np.sqrt(Ih / Ig), np.sqrt(Ig / Ih)]))
    Yc = Y - Q @ (Q.T @ Y); Yc -= Yc.mean(1, keepdims=True)
    fit = d >= np.percentile(d, 25)
    # subspace from all rows, so that col(P) = col((I - QQ^T) U) exactly
    U, S, _ = np.linalg.svd(Yc, full_matrices=False)
    P = U[:, :2] * np.sqrt(len(d))
    Z = np.column_stack([P, Q * np.sqrt(len(d))])
    x, y = P[fit].T
    g = np.linalg.lstsq(np.column_stack([x * x, 2 * x * y, y * y]), np.ones(fit.sum()), rcond=None)[0]
    ev, V = np.linalg.eigh([[g[0], g[1]], [g[1], g[2]]])
    A0 = V @ np.diag(np.sqrt(np.maximum(ev, 0.05 * ev.max()))) @ V.T
    # The published solution is the C = 0 start; a few small random C guard against local minima.
    rng = np.random.default_rng(0); best = None
    for i in range(6):
        B0 = np.vstack([A0, np.zeros((2, 2)) if i == 0 else rng.normal(0, 0.4, (2, 2))])
        r = least_squares(lambda b: np.sum((Z[fit] @ b.reshape(4, 2)) ** 2, 1) - 1, B0.ravel())
        if best is None or r.cost < best.cost:
            best = r
        if best.cost < 1e-18:
            break
    u = Z @ best.x.reshape(4, 2)
    return np.arctan2(u[:, 1], u[:, 0])


# ------------------------------------------------------------------ checks
def projection_bias():
    """Theorem 1 -> 2: is the projected pipeline exact?  All cases noiseless."""
    data, fba = setup()
    kw = dict(T=8, eps=0.8)
    return {
        "no_jitter_row_centering": run(data, fba, 3, **kw),
        "no_jitter_projection": run(data, fba, 3, proj=True, **kw),
        "jitter_projection": run(data, fba, 3, proj=True, I0j=0.25, epsj=0.2, **kw),
        "jitter_augmented_conic_FIX": run(data, fba, 3, I0j=0.25, epsj=0.2, extractor=augmented_conic, **kw),
        "rank_after_projection_by_K": {K: _rank(K) for K in (3, 4, 5, 6)},
    }


def _rank(K):
    r = np.random.default_rng(K)
    b1 = np.exp(r.normal(size=K)); d = r.uniform(0, 6.28, K); a = r.uniform(0, 6.28, 8)
    Q, _ = np.linalg.qr(np.column_stack([b1, 1 / b1]))
    Y = np.cos(d[:, None] - a[None]); Y = Y - Q @ (Q.T @ Y); Y -= Y.mean(1, keepdims=True)
    return int(np.linalg.matrix_rank(Y, tol=1e-9))


def chromatic_table():
    """Fringe-phase spread for a COLLIMATED pink beam: k1 direction is the same for all wavelengths."""
    lam0 = 12.39841984 / 17.5; out = []
    for name, d, bw in [("lysozyme c", 38, .10), ("lysozyme a", 79, .10), ("membrane protein", 150, .08), ("virus", 300, .03)]:
        th0 = np.arcsin(lam0 / (2 * d)); lam = lam0 * (1 + bw / 2); K = 2 * np.pi / lam
        kx1 = K * np.sin(th0); kx2 = kx1 - 2 * np.pi / d
        dkz = abs(np.sqrt(K ** 2 - kx1 ** 2) - np.sqrt(K ** 2 - kx2 ** 2))      # rad / Angstrom
        out.append(dict(target=name, d_A=d, bandwidth=bw, dkz_rad_per_um=round(dkz * 1e4, 4),
                        approx_pi_dlam_over_d2=round(np.pi * (lam - lam0) / d ** 2 * 1e4, 4),
                        **{f"band_edge_phase_rad_z{z}um": round(dkz * z * 1e4, 2) for z in (25, 50, 100)},
                        **{f"band_edge_visibility_L{L}um": round(abs(np.sinc(dkz * L * 1e4 / 2 / np.pi)), 3) for L in (10, 25)}))
    return out


def chromatic_pipeline():
    """Inject that phase / damping into the authors' own benchmark (noiseless, T=8)."""
    data, fba = setup(); out = {}
    for z in (0, 0.5, 1, 2, 5, 25):
        out[f"gap_or_gap_error_{z}um"] = run(data, fba, 5, chrom_z_um=z)
    for L in (5, 10):
        out[f"crystal_depth_{L}um_perfect_gap_correction"] = run(data, fba, 5, chrom_L_um=L)
    return out


def dose_fairness():
    """Photon accounting.  A pair exposure records I(h)+I(h-g), i.e. 2x the per-reflection budget
    the SAD arm is given, and the published sweep uses noise-free I(h)."""
    data, fba = setup(); hits = sum(len(f["h_int"]) for k in fba for f in fba[k]) / len(data["F_list"])
    out = {"hits_per_full_sphere_reflection": round(hits, 3), "rows": []}
    for N in DOSES:
        p = N / (hits * 8); r = dict(total_ph=N, sad_oracle_deg=round(base.sad_best_case_oracle(data, N)[0], 2))
        for nm, kw in dict(as_published=dict(ph=p), matched_photons=dict(ph=p / 2),
                           matched_and_noisy_reference=dict(ph=p / 4, ref_ph=N / 2)).items():
            r[nm] = float(np.round(np.mean([run(data, fba, 100 + N + j, **kw)["wmpe_deg"] for j in range(6)]), 2))
        out["rows"].append(r)
    return out


def leakage():
    """The published leakage test adds |E_leak|^2 only; amplitudes from one coherent beam add before squaring."""
    data, fba = setup(); kw = dict(T=10, eps=0.8, proj=True, ph=500)
    out = {"none": run(data, fba, 42, **kw)}
    for a in (0.05, 0.10, 1 / 3):
        out[f"amp_{a:.2f}_incoherent"] = run(data, fba, 42, leak=a, leak_coherent=False, **kw)
        out[f"amp_{a:.2f}_coherent"] = run(data, fba, 42, leak=a, **kw)
    return out


def gain():
    """Per-reflection scale mismatch between reference I(h) and dual-beam data (spectrum, partiality, absorption)."""
    data, fba = setup()
    return {f"sd_{g:.2f}": run(data, fba, 7, gain_sd=g) for g in (0, .02, .05, .10, .20)}


def sase_spectrum():
    """Shot-varying spectrum: each reflection sees its own I0(lambda_h, t), so I0,t is not common to the frame.
    Independent per reflection and shot (narrow SASE spikes); uses the published projection."""
    data, fba = setup()
    return {f"sd_{g:.2f}": run(data, fba, 7, eps=0.8, proj=True, spec_sd=g) for g in (0, .05, .10, .25)}


def homometric():
    """Does the committed scorer (integer shifts, then Re[]) penalise a PERFECT phase set carrying an
    arbitrary gauge ramp theta*h on h = 0..11, as test_crl_pl.py's open-chain solver returns?"""
    N = 12; h = np.arange(N); out = {}
    for name, S in (("S1", (0, 1, 2, 3, 4, 7)), ("S2", (0, 1, 2, 3, 5, 6))):
        x = np.zeros(N); x[list(S)] = 1; F = np.fft.ifft(x) * N; out[name] = {}
        for th in (0.0, 0.1, 0.25, 0.5):       # ramp, in pixels
            G = F * np.exp(2j * np.pi * h * th / N)
            out[name][f"ramp_{th}px"] = round(max(np.corrcoef(x, np.roll(np.real(np.fft.fft(G)), s))[0, 1] for s in range(N)), 4)
    return out


def seeds():
    """Seed robustness of the noiseless percolation figure (T=4), Prim vs global O(2)."""
    out = {}
    for bw in (0.05, 0.08, 0.10, 0.12, 0.15):
        data, fba = setup(bw)
        out[f"bw_{bw:.2f}"] = {n: [run(data, fba, s, T=4, prim=p)["cc"] for s in range(2, 8)] for n, p in (("prim", True), ("o2", False))}
    return out


def size_scaling():
    """Published 'size scaling' at 5% bandwidth: same 1,952 atoms in every cell; CC next to coverage."""
    out = []
    for c in ((40., 35., 30.), (60., 50., 40.), (80., 70., 55.)):
        data, fba = setup(0.05, c, 4.0, 72)
        out.append(dict(cell=c, atoms_per_cell=1952, prim=[run(data, fba, s, T=4, prim=True, cell=c) for s in (5, 6, 7)],
                        o2=[run(data, fba, s, T=4, cell=c) for s in (5, 6, 7)]))
    return out


def crlb():
    """CRLB with 96 probes (published) and 1,000 probes."""
    data, fba = setup(); F = np.abs(data["F_grid"]) ** 2; mI = F[data["in_mask"]].mean()
    ids = {tuple(h): i for i, h in enumerate(data["hkl"])}
    hits = sum(len(f["h_int"]) for k in fba for f in fba[k]) / len(ids); J = {}
    for k in fba:
        for f in fba[k]:
            je = 8 * s2.exact_fisher_weight(F[tuple(f["idx_h"].T)], F[tuple(f["idx_hg"].T)], 1, 1) / mI * 300 / (hits * 8)
            for h, j in zip(f["h_int"], je):
                g = h.copy(); g[k] -= 1; a, b = sorted((ids[tuple(h)], ids[tuple(g)])); J[a, b] = J.get((a, b), 0) + j
    mask = np.ones(len(ids), bool)
    out = {"n96_five_seeds_deg": [round(s2.compute_exact_crlb(data, J, mask, 96, s)[0], 3) for s in (999, 1, 2, 3, 4)],
           "n1000_three_seeds_deg": [round(s2.compute_exact_crlb(data, J, mask, 1000, s)[0], 3) for s in (0, 1, 2)]}
    out["achieved_at_300ph_deg"] = [run(data, fba, s, ph=300 / (hits * 8))["wmpe_deg"] for s in (1, 2, 3)]
    r = np.mean(out["achieved_at_300ph_deg"]) / np.mean(out["n1000_three_seeds_deg"])
    out["ratio"] = round(r, 2); out["photon_inefficiency_ratio_squared"] = round(r ** 2, 2)
    return out


def sulfur():
    """Enantiomorph Z at Cu K-alpha (published) vs at the paper's own 17.5 keV, with systematic error."""
    cr = base.build_four_helix_bundle_p212121(); out = {}
    for lab, f in (("CuKa_f''0.56", .56), ("17.5keV_f''0.12", .12)):
        d = base.compute_structure_factors(cr, f_dp_light=f); G = np.abs(d["F_grid"]) ** 2
        ok = d["in_mask"].copy(); ok[d["hmax"]] = False
        p, m = G[ok], G[::-1, ::-1, ::-1][ok]; sc = 3000 / G[d["in_mask"]].mean()
        for e in (0, .01, .03):
            out[f"{lab}_syst{e:.0%}"] = round(float(np.sqrt(np.sum((p - m) ** 2 / ((p + m) / sc + e ** 2 * (p ** 2 + m ** 2))) / 2)), 1)
    return out


def bragg_regime():
    """Is an MLG at each period in the thick (pure two-beam) regime?  rho = lam^2/(d^2 n1) should be >> 1 (>~10)."""
    lam = 12.39841984 / 17.5e0; T = 5e4; n1 = lam / (4 * T)   # n1 for a 50/50 split at 5 um
    return [dict(d_nm=d, klein_cook_Q=round(2 * np.pi * lam * T / (d * 10) ** 2, 1), rho=round(lam ** 2 / ((d * 10) ** 2 * n1), 1))
            for d in (2.5, 5, 7.9, 10, 15, 30)]


def sheet_beam():
    """Published 9.21 MGy needs the full 25 um cube lit; the period-tolerance fix lights a 1-2 um slab."""
    return dict(full_cube_um3=25 ** 3, dose_full_MGy=9.21, tolerance_full_25um_pct=round(100 * 79 / (4 * 25e4), 4),
                slabs=[dict(w_um=w, lit_um3=w * 625, fraction=w / 25, tolerance_pct=round(100 * 79 / (4 * w * 1e4), 3),
                            dose_if_one_slab_MGy=round(9.21 * 25 / w, 1)) for w in (1, 2)])


CHECKS = [projection_bias, chromatic_table, chromatic_pipeline, dose_fairness, leakage, gain, sase_spectrum, homometric, seeds,
          size_scaling, crlb, sulfur, bragg_regime, sheet_beam]
if __name__ == "__main__":
    want = sys.argv[1:] or ["all"]
    (HERE / "results").mkdir(exist_ok=True)
    for c in CHECKS:
        if "all" in want or c.__name__ in want:
            r = c()
            (HERE / "results" / f"{c.__name__}.json").write_text(json.dumps(r, indent=1) + "\n")
            print(c.__name__, json.dumps(r), flush=True)
