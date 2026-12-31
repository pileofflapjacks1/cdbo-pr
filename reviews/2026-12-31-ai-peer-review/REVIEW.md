# AI peer review: Coherent Dual-Beam Offset Phase Retrieval (CDBO-PR)

- **Reviewer:** Claude (Anthropic), at the repository owner's request. This is an AI review, not a substitute for review by a crystallographer and an X-ray optics specialist.
- **Date:** 2026-12-31
- **Reviewed:** commit `4510e86`: `preprint/main.pdf` (12 pp.), `scripts/`, `results/`, `reports/`
- **How:** read the paper and code, re-derived the theorems, re-ran the four simulation scripts, checked the references against Crossref, and ran new tests that change one assumption at a time ([`review_checks.py`](review_checks.py), outputs in [`results/`](results/)).

> **Update after `6d859ec`:** that commit, made during this review, adds the missing authors for [9] and [10] (resolves that item in F11) and cites Weckert & Hümmer (1997) and Shen (1986). F7 stays open: Shen's 1998 and 2002 reference-beam papers, the closest precedent, are still not cited. The other findings are unaffected. Reference numbers below follow `4510e86`.

## Verdict: major revision

The reconstruction mathematics is mostly sound, and the simulations largely reproduce. **What is shown is that the algorithm inverts its own idealised forward model. That the experiment would work as described is not shown.** The largest gap is that the "achromatic" claim fails for a collimated pink beam, which is the case the cited grating bandwidth describes. When I add that effect to the paper's own benchmark, reconstruction fails (F1). The dose advantage, the "GO" feasibility verdicts and the "exact" and "near-CRLB" wording also need correcting.

## What the paper claims

Two coherent X-ray beams, offset by one reciprocal-lattice vector **g**, make neighbouring Bragg reflections **h** and **h−g** interfere. The fringe encodes φ(**h**) − φ(**h−g**). A pipeline (baseline projection, conic whitening, O(2) frame synchronisation, Wilson-loop sign locking, Friedel phase locking) turns these differences into phases without knowing the per-shot beam phase. On a simulated 1,952-atom P2₁2₁2₁ crystal at 3.4 Å the paper reports CC = 1.000000 without noise, phase error 1.70–2.17× the Cramér–Rao bound, 4.3–9.5× lower error than an idealised Se-Met SAD, and feasibility at 17.5 keV with a multilayer Laue grating (MLG).

## What holds up

- **Theorems 2–6 are essentially correct** as stated (small corrections in F11). I re-derived the Fisher integral, Eq. 9, the Vieta identity and the plaquette identity.
- **Global O(2) synchronisation is a real improvement.** CC = 1.0000 in all 30 runs (5 bandwidths × 6 seeds); the greedy tree fell below 0.999 in 11 of the 30 ([`seeds.json`](results/seeds.json)).
- **Robust to static scale errors.** A 10% per-reflection scale mismatch costs only 0.5° ([`gain.json`](results/gain.json)).
- **Reproducible in the main.** Of 254 numeric values in `stress_test_v2.json`, 5 differ by more than 1%; all 624 in `feasibility_results.json` agree. Exceptions are in F9.
- **References are real.** All twelve exist in Crossref. I read only the abstract of [12], so its 38%/38% split figure is not verified here (the abstract gives 57% efficiency at 17.5 keV).
- **The scope note and Section 7 are candid**, and state plainly that the classical phase problem is not solved.

## Findings

| # | Severity | Finding |
|---|---|---|
| F1 | **Critical** | Beam phase depends on wavelength for a collimated pink beam; this breaks the "achromatic" claim |
| F2 | **Critical** | "GO" verdicts rest on dose, sheet-beam and serial-XFEL assumptions that conflict |
| F3 | Major | SAD comparison gives CDBO-PR twice the photons and noise-free reference intensities |
| F4 | Major | Theorem 1 followed by Theorem 2 is biased, not exact (fix supplied) |
| F5 | Major | Size-scaling claim omits an unfavourable result and does not test larger molecules |
| F6 | Major | One pulse energy per frame is assumed; SASE spectra violate this |
| F7 | Major | Closest X-ray precedent (reference-beam diffraction) is not cited |
| F8 | Major | Two-beam grating behaviour is assumed at periods where it is doubtful |
| F9 | Moderate | Some published numbers do not reproduce; scripts fail on a clean machine |
| F10 | Moderate | "Near-CRLB" and the grating-leakage test are overstated |
| F11 | Minor | Smaller corrections |

### F1. The scheme is not achromatic for a collimated pink beam (critical)

Section 3.2 sets k_z,1 = k_z,2 "identically for all λ" at the symmetric Bragg angle. That angle is λ/2d, so it differs for each wavelength. A collimated beam has one direction and can meet the condition at only one wavelength, λ₀. The cited 6.6% bandwidth at 5 nm is itself a fixed-direction figure: 0.47 mrad rocking width ÷ 7.08 mrad Bragg angle = 6.6%.

Elsewhere in the band, elastic scattering forces

> Δk_z = π(λ − λ₀)/d²

`beamline_feasibility.py` hides this by placing every wavelength symmetrically (`kx = k sinθ ∓ q/2`), so its γ(z) curves omit the effect. Each Laue reflection selects its own λ, which has two consequences:

1. **An extra phase for each reflection**, Δk_z·z. "One unknown α_t per frame" (Eq. 3, Theorems 1–3) no longer holds.
2. **Lost visibility within the crystal**, about sinc(Δk_z·L/2). The paper's δq_z = 0 is true only at λ₀.

At 17.5 keV, at the band edge ([`chromatic_table.json`](results/chromatic_table.json)):

| Shear axis | Bandwidth | Extra phase, z = 50 µm | Visibility, 10 µm deep | Visibility, 25 µm deep |
|---|---:|---:|---:|---:|
| Lysozyme *c*, 38 Å | 10% | 38.5 rad | 0.17 | 0.02 |
| Lysozyme *a*, 79 Å | 10% | 8.9 rad | 0.87 | 0.36 |
| Membrane protein, 150 Å | 8% | 2.0 rad | 0.99 | 0.96 |
| Virus, 300 Å | 3% | 0.19 rad | 1.00 | 1.00 |

Injected into the authors' **noiseless** benchmark (60×50×40 Å, 1 Å, 15% bandwidth; [`chromatic_pipeline.json`](results/chromatic_pipeline.json)):

| Condition | CC | Phase error |
|---|---:|---:|
| As published | 1.0000 | ~10⁻⁶° |
| 0.5 µm uncorrected gap | 0.956 | 13° |
| 1 µm | 0.626 | 47° |
| 2 µm | 0.076 | 86° |
| Gap corrected perfectly, 5 µm deep crystal | 0.670 | 34° |
| Gap corrected perfectly, 10 µm deep crystal | 0.095 | 87° |

**This may be fixable.** λ is known for each indexed reflection, so the gap phase can in principle be modelled. The gap must then be known well (about 0.5 µm or better in this benchmark; looser as d²/(λ₀·bandwidth) grows), and the unknown per-frame sign in Theorem 2 complicates the correction. The alternative is an incident beam dispersed so that every wavelength does arrive at its own Bragg angle. The effect favours cells of about 150 Å and above. The visibility estimate is first order; a full wave-optical calculation should replace it.

### F2. The feasibility verdicts conflict with each other (critical)

- **Dose against period matching.** The headline 9.21 MGy assumes a fully lit 25 µm lysozyme cube. By the paper's own formula that needs δd/d ≤ 0.008%. The proposed remedy, a 1–2 µm sheet beam, lights 4–8% of that cube, so it does not "preserve full scattering volume". The same photons from one slab cost about 115–230 MGy. Scanning fresh slabs restores the volume but splits the signal among 12–25 times more blind frames, which is not simulated.
- **The "sweet spot" exceeds the dose limit.** The paper's own single-crystal values are 44.5–696 MGy for the membrane protein and 815 MGy for the virus, against a 30 MGy limit. These two "GO" rows therefore rely entirely on serial XFEL.
- **Serial XFEL needs pre-aligned crystals.** **g** must match the grating within roughly a/(4L) ≈ 0.4 mrad (150 Å, 10 µm). Only about 1 in 10⁷ randomly oriented crystals has a given axis that well aligned. It also needs T ≈ 8 shots per crystal in one orientation. Fixed-target, pre-oriented delivery would be required and should be costed.
- **The reference dataset is not in the dose.** The method needs I(**h**) for every reflection.

Table 3 should read "not yet established" until these are resolved together in one consistent configuration.

### F3. The SAD comparison is not at matched dose (major)

In `step2_o2_and_crlb.py`, `total_ph` sets the count per *single-beam* reflection. Each dual-beam spot records I(**h**) + I(**h−g**), so CDBO-PR detects twice the SAD arm's photons. The dose sweep also uses noise-free true I(**h**), without charging for measuring it. With the budget matched, and half of it spent on the reference data (mean of 6 seeds; [`dose_fairness.json`](results/dose_fairness.json)):

| Photons/reflection | SAD* | CDBO-PR, published setup | Photons matched | Matched, with measured reference |
|---:|---:|---:|---:|---:|
| 300 | 29.5° | 6.8° | 14.9° | **31.6°** |
| 1,200 | 18.4° | 3.0° | 4.3° | **7.5°** |
| 3,000 | 13.1° | 1.9° | 2.7° | **3.9°** |
| 20,000 | 6.3° | 0.7° | 0.9° | **1.4°** |

An advantage remains at 1,200 photons and above (2.5–4.4×), but it **disappears at 300**. The 50/50 budget split is my choice and may not be optimal. In fairness, SAD* is itself an idealised arm. The dual-beam arm also has γ = 1, no background and none of the F1 effects. "Per unique reflection" should read "per full-sphere reflection": 12,765 counts Friedel mates and symmetry copies.

### F4. The "exact" projection leaves a bias (major, fix supplied)

Theorem 2 needs rows of U on the unit circle. Theorem 1 returns (I − QQᵀ)U, whose rows are not. Remark 1 mentions an O(K^−½) perturbation, but the abstract and conclusion claim exactness under fluctuating energy and split ratio. The published Test C is **noiseless**, so its 1.26° is this bias. It is identical with no jitter at all ([`projection_bias.json`](results/projection_bias.json)):

| Noiseless case | Phase error | CC |
|---|---:|---:|
| No jitter, row-centring only | 8×10⁻⁷° | 1.0000 |
| No jitter, with projection | 1.265° | 0.9934 |
| 25% / 20% jitter, with projection (published method) | 1.265° | 0.9934 |
| 25% / 20% jitter, **augmented conic fit** | **7×10⁻⁷°** | **1.0000** |

**Fix:** keep the two discarded baseline coordinates q_m and solve |A p_m + C q_m| = 1 for both A and C. See `augmented_conic()` in [`review_checks.py`](review_checks.py). I tested it without noise only. Also, K ≥ 3 in Theorem 1 is too weak: projection removes two dimensions, so K = 3 leaves rank 1 and Theorem 2 cannot be applied.

### F5. The size-scaling claim is not supported (major)

- **Omitted result.** The paper reports coverage rising from 0.3% to 45.3%. The committed JSON also gives **CC = 0.607** for that 45.3% case, which neither the paper nor the reports mention.
- **Not a larger molecule.** All three cells hold the same 1,952 atoms. Only the empty volume grows.
- **Not monotonic.** The middle cell has the lowest coverage (0.1%, visible in Fig. 3B, absent from the text).
- With global O(2) sync the largest cell reconstructs correctly (CC 1.0 for 3 seeds), but coverage falls to 26% ([`size_scaling.json`](results/size_scaling.json)).

"Reversing the unfavorable scaling of direct methods and SAD" should be removed, or tested at constant solvent content. The paper's own dose figures get worse with cell size.

### F6. Pulse energy is not common to a frame (major)

Theorem 1 cancels one I₀,t per shot. In Laue geometry each reflection samples a different wavelength, and SASE spectra fluctuate spike by spike, so the factor becomes I₀(λ_h, t). Independent fluctuations through the published projection give ([`sase_spectrum.json`](results/sase_spectrum.json)):

| Fluctuation | 0% | 5% | 10% | 25% |
|---|---:|---:|---:|---:|
| Phase error | 1.3° | 2.0° | 3.4° | 13.9° |

Fully independent noise is a pessimistic simplification; a real SASE spectrum model or a per-shot spectrometer is needed.

### F7. Key prior art is missing (major)

Table 1 omits **reference-beam X-ray diffraction**, which also records many **h** / **h−g** interferences at once, using a crystal reflection as the second beam:

- Q. Shen, *Phys. Rev. Lett.* **80**, 3268 (1998), [doi:10.1103/PhysRevLett.80.3268](https://doi.org/10.1103/PhysRevLett.80.3268)
- Q. Shen *et al.*, *Rev. Sci. Instrum.* **73**, 1646 (2002), [doi:10.1063/1.1445828](https://doi.org/10.1063/1.1445828)

Also relevant is E. Wolf, *Phys. Rev. Lett.* **103**, 075501 (2009), [doi:10.1103/PhysRevLett.103.075501](https://doi.org/10.1103/PhysRevLett.103.075501), on measuring crystal phases with coherent beams. The defensible novelty is probably the external grating, the blind-phase algebra and the gauge synchronisation, not multi-reflection two-beam phasing itself. I did not do an exhaustive search.

### F8. "Pure two-beam" splitting is doubtful at long periods (major)

A 50/50 split at 5 µm thickness gives a thick-grating parameter ρ = λ²/(d²n₁) of 57 at 5 nm, 14 at 10 nm, **6 at 15 nm and 1.6 at 30 nm** ([`bragg_regime.json`](results/bragg_regime.json)). Clean two-beam behaviour usually needs ρ well above 1, with about 10 a common rule of thumb. The virus case ("Best Margin") would probably produce extra orders, and the paper cites demonstrations only at 2.5, 5 and 10 nm. F1 favours long periods and this favours short ones, so the usable window may be narrow, roughly 100–150 Å. That needs a coupled-wave or Takagi–Taupin calculation.

### F9. Reproducibility (moderate)

- **Scripts fail on a clean machine.** `stress_test_cdbo.py`, `step2_o2_and_crlb.py`, `beamline_feasibility.py` and `make_figures.py` use a hard-coded `/home/antigravity/...` path. The reports' links and images use it too.
- **Homometric twins do not reproduce.** The paper gives CC = 0.99999996 and 0.99999309. The committed script gives **0.783 and 0.996**, and never prints the quoted "Friedel error". The likely cause is its scorer, which allows only whole-pixel shifts and marks down even perfect phases with a fractional origin shift ([`homometric.json`](results/homometric.json)). The method is probably fine, but the script behind the published numbers is not in the repo.
- **Greedy-tree "dips" are unstable.** My rerun gave CC 0.895 at 5% (published 0.779) and 1.000 at 12% (published 0.815). Fig. 2A should show several seeds.
- **CRLB values differ.** The rerun gives ratios of 1.77–2.26× against the published 1.70–2.17×. The committed `crlb_fom` values are all 0.0 while the current code gives about 0.997 or higher, so the results came from a different code version.

### F10. Overstated efficiency and robustness (moderate)

- **"Near-CRLB".** Photon cost scales as the square of the error ratio, so 1.70–2.17× means **2.9–4.7× more photons** than an efficient estimator. The "exact" CRLB is a 96-sample estimate: across seeds it ranges from 2.9° to 4.9° at 300 photons, against 3.3–3.4° with 1,000 samples ([`crlb.json`](results/crlb.json)). "Constant" is not supported.
- **Leakage is added incorrectly.** The m = ±3 test adds |E_leak|² to the intensity. Leakage from the same coherent beam must be added to the *amplitude*. At the paper's 5% amplitude the error becomes 3.2° rather than 1.6°. At 1/3, the ideal π-phase Ronchi value, reconstruction fails with CC = 0.32 ([`leakage.json`](results/leakage.json)). This matters for F8.
- **CC covers solved reflections only.** CC = 1.0000 at 5% bandwidth excludes the 16% of reflections not solved. Report coverage alongside, or a whole-map CC.

### F11. Minor

- **Enantiomorph test uses the wrong energy.** Z = 49σ assumes Cu Kα (f″ = 0.56). At the paper's 17.5 keV, f″ for sulphur is about 0.12, giving about **11σ**, or 8σ with 3% systematic error ([`sulfur.json`](results/sulfur.json)). Still usable, but the sulphur positions are taken as known.
- **Theorem 3 proof.** The wrong-sign loop vanishes "if and only if φ is additive" misses centrosymmetric crystals, where phases are 0 or π. The hand is then meaningless, so this affects only the wording.
- **Theorem 6.** I(**h−g**) = I(**h+g**) is not a rare coincidence: in P2₁2₁2₁ symmetry forces it whenever the index along **g** is zero.
- **"Resolution flatness".** Shell errors run from 1.67° to 3.38°, a factor of two. "No systematic growth" would be accurate.
- **Model realism.** The backbone is random scatter around helical positions, not a real protein. Use deposited PDB structures.
- **References.** [9] and [10] lack authors (Gan, Kogar & Abbamonte; Civita *et al.*).

## Recommended order of work

1. Put Δk_z = π(λ−λ₀)/d² into the forward model and show recovery with a realistic gap error and crystal depth, or design a dispersed-beam geometry. Everything else depends on this.
2. Recompute dose, tolerance, alignment and orders in **one** configuration near 100–150 Å.
3. Re-run the SAD comparison with matched photons and a measured reference set.
4. Adopt the augmented conic fit, then test it with noise.
5. Report CC = 0.607, repeat size scaling with proportionally larger proteins, and cite Shen.
6. Use relative paths, commit the exact scripts behind every number, and add multi-seed error bars.
7. Do the table-top optical test. It suits the algorithm well, but a single-wavelength laser **will not** test F1; use at least two wavelengths.

**Suggested framing now:** "a gauge-synchronisation algorithm for blind dual-beam Bragg interferometry, with an idealised simulation study". That claim is supported today.

## Limits of this review

No experimental data were examined. F1's depth term, F6's noise model and F8's criterion are estimates that show a problem exists, not final predictions. Chromatic, spectral and dose effects were tested separately, not together. Most new tests use one random seed unless stated.

## Reproduce

```bash
pip install -r requirements.txt
python reviews/2026-12-31-ai-peer-review/review_checks.py all
```

Single checks can be run by name, for example `review_checks.py projection_bias`.
