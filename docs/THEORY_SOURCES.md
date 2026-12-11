# Theory sources (verified locations only)

| Source | Location | Verified how | Used for |
|---|---|---|---|
| Richards, *Fundamentals of Radar Signal Processing*, 2nd ed. | `C:/Users/rojas/Downloads/FRSPMR.pdf` (894 PDF pp., no printed page numbers) | text search, 2026-11-08 | — |
| R §4.6.1 Linear Frequency Modulation | PDF p. 265 | **VISUALLY VERIFIED 2026-11-08** (review 1.3 R10; images extracted with pypdf and viewed by the reviewer and by the main session): (4.83) x(t) = cos(π(β/τ)t²), 0 ≤ t ≤ τ; (4.84) x(t) = e^{jπβt²/τ} = e^{jθ(t)}; (4.85) F_i(t) = (1/2π) dθ/dt = (β/τ)t Hz. Single baseband pulse, β signed (positive = upchirp, Fig. 4.22 sweeps 0→β). Mapping: β ↔ B (>0), τ ↔ T_c, β/τ ↔ S. The f0 offset, repetition, idle time and triangle are this simulator's extensions | NB-A f = (1/2π)dφ/dt, S = B/T_c |
| R §4.6.4 Range-Doppler Coupling | TOC PDF p. 10; term found on PDF pp. 228, 239, 276, 281, 282 | text search | Stage 5/8 (planned; old numbering 5/7) |
| R §4.6.5 Stretch Processing | PDF pp. 277–283 (FMCW mentioned p. 277; "beat frequency" pp. 279–282) | text search | Stage 5 (planned) |
| R §3.4 / §3.4.3 Digital I/Q | TOC PDF p. 10 | TOC only | Stage 5 (planned; I/Q moved from old Stage 4 by the 2026-11-16 amendment) |

| R §4.8 The Stepped Frequency Waveform | PDF pp. 294–300 (TOC PDF p. 10) | **TEXT READ 2026-11-09** (increment 1.5, pypdf, python -I); equation images extracted and **VISUALLY VERIFIED**: (4.125) x(t) = Σ_{m=0}^{M−1} x_p(t − mT) e^{j2πmΔF(t − mT)} (baseband, starting RF factored out, step term referenced to each pulse start); (4.131) ΔR = c/(2M·ΔF) = c/(2β); (4.132) δR = c/(2K·ΔF) = (M/K)ΔR. Text: SF = pulse burst of M constant-frequency pulses (length τ < PRI T), RF raised by ΔF per pulse; total bandwidth M·ΔF; transceiver instantaneous bandwidth ~1/τ; range profile periodic in δt with period 1/ΔF, i.e. range-profile periodicity c/(2ΔF); avoiding range ambiguities *in the range profile* requires c/(2ΔF) > target length L_t (p. 297; the text does not call c/(2ΔF) the radar's unambiguous range); ΔF > 1/τ gives grating lobes (p. 300). Cites Keel & Baden (2012), Levanon & Mozeson (2004) (not read) | NB-A §9d: context, Richards β = M·ΔF ↔ `synthetic_bandwidth`; SFCW phase equations DERIVED (continuous model, no off-time); range relations reserved for later stages, UNVERIFIED for this model |
| R §4.12 Continuous Wave Radar | PDF p. 319 (TOC PDF p. 10) | **TEXT READ 2026-11-08** (increment 1.4, pypdf extraction, python -I). Descriptive section, **no equations**: CW radar transmits and receives continuously; average power = peak power; no eclipsing; CW waveforms include constant frequency and linear/nonlinear FM; linear FM ("FMCW") is the most common. Cites Piper (2014), Rohling & Kronauge (2012) (not read). Re-checked by the 1.4 skeptic review | NB-A §9c CW context only; CW equations are DERIVED, not attributed to R |

Relations derived from the model, with NO textbook reference: f = f0 + K_v(v − V0), V_pp = B/K_v,
φ0-invariance of f, Φ_rep formula.

Stage 2 sources (Richards, 2nd ed.; added 2026-11-11, review 2.4 G-12; details and exact readings in the
validation records `docs/reviews/2.1_…`, `2.2_…`, `2.3_…`):

| Section | PDF page | Verification | Used in |
|---|---|---|---|
| R §1.4.1 (average power of a real cosine of amplitude A is A²/2) | 58–59 | text read (2.1) | 2.1 power convention |
| R §2.2.1 radar range equation, eqs. (2.8), (2.11): P_r = P_t G² λ² σ / ((4π)³ R⁴ …), one monostatic antenna, symbol G | 90–93 | equation images read by both 2.1 reviewers | naming G_PA / G_t only; the equation itself is NOT used (Stage 3) |
| R p. 44, 93 ("peak power") | 44, 93 | text read; "carrier-cycle average while the pulse is on" is this project's reading | 2.1 wording |
| R §4.1 eqs. (4.1)–(4.3): waveform, complex equivalent, **complex envelope** x = a e^{jθ} | 226–227 | **VISUALLY VERIFIED 2026-11-11** (developer and two reviewers) | 2.2 |
| R §1.3.3 eqs. (1.17)–(1.21), (2.1) (sine form; cosine alternative on p. 54) | 53–55, 89 | **VISUALLY VERIFIED 2026-11-11** | 2.2 |
| R §1.3.2: definition of antenna power gain (text, p. 48); eq. (1.10) G ≈ 26,000/(θ₃φ₃) [deg] = 7.9/(θ₃φ₃) [rad]; eqs. (1.9), (1.11), (1.12) read, not used | 45–49 | **VISUALLY VERIFIED 2026-11-11** (developer and two reviewers) | 2.3 |

NOT in Richards (standard definitions used, source not consulted, UNVERIFIED source): directivity and radiation
efficiency (named once on p. 49 without definition), EIRP (absent from the book's text layer).
DERIVED in this project, no textbook reference: s = Re{ŝ e^{j2πf_c t}} for the cosine form; G_t = ηD; the bound on the
finite-record power deviation; X_RF(f) = ½[Ê(f−f_c) + Ê*(−f−f_c)]; the top-hat solid angle θ·2 sin(φ/2);
p(t) = |ŝ|²/(2R) + Re{ŝ² e^{j4πf_c t}}/(2R).

Not yet located (do not cite until verified): sampling chapter, quantization/SQNR, Doppler shift derivation. The
radar range equation is located (R §2.2.1) but not yet used.
## Stage 3, increment 3.1 (2026-11-11)
Visually verified in the PDF (equation images): R §2.1 eq. (2.2), PDF p. 90 (echo = delayed, scaled transmitted
signal with an extra phase and noise; R0 = c t0/2); text PDF p. 93 (delay 2R/c); R §2.6.2 eq. (2.98), PDF p. 152
(delay 2R(t)/c, phase −4πR/λ). Richards writes both for a pulse.
DERIVED in this project: the delayed replica of a continuous FMCW/SFCW waveform; Δf = Sτ and the phase lag inside
a ramp; the piecewise offsets outside the overlap; the SFCW step lag 2πf_kτ (echo on the transmitter's step) and the c/(2Δf) periodicity of its increments (sufficient condition τ < T_step at instants later than both delays in the dwell; convention dependent between the delays and beyond the dwell; review 3.2 R-11); the
cT_rep/2 periodicity of the echo frequency law; Γ as a constant complex reflection factor (educational).

## Stage 3, increment 3.2 (2026-11-11)
Visually verified in the PDF (equation images): R §2.2.1 eq. (2.3)–(2.6), PDF p. 91 (isotropic density, density
with gain, backscattered power σQ_t, backscattered density); eq. (2.7)–(2.10), PDF p. 92 (received power with
A_e; range equation (2.8) with the same antenna; losses); eq. (2.11), (2.12), PDF p. 93 (worked example,
3.07×10⁻⁹ W); eq. (1.11), (1.12), PDF p. 49 (effective aperture, G = 4πA_e/λ²); §2.2.3 eq. (2.33)–(2.36), PDF
p. 101–102 (definition of the radar cross section); far-field text PDF p. 45.
Defined or DERIVED in this project (not in Richards): σ = |Γ|²σ_ref; the wave amplitudes √(2Q) in W^½/m; the echo
wave a_b cos φ_echo for continuous waveforms; the statement that nothing up to Q_b depends on the wavelength; the
range R_x below which (2.8) returns P_r > P_t; the fixed-gain versus fixed-aperture comparison over a sweep.
Not taken: Richards' closed form (2.8) as the model of this simulator (it assumes that the transmit antenna also
receives; the receive side is Stage 4). It is provided as a stand-alone reference function only.
Final verification of 3.2 (F-08): aspect and frequency dependence of the cross section are in Richards §2.2.5
(PDF p. 106 onwards) according to the verifier; cited for effects NOT modelled; not re-read by the author.

## Stage 3, increment 3.3 (2026-11-11)

Richards §2.6.1 (PDF p. 147–151) and §2.6.2 (PDF p. 152–153), equations read visually as images: (2.86)–(2.88)
p. 148 (echo of a moving target, reflection instant h(t), quasi-stationary approximation); (2.89)–(2.94) p. 149
(constant velocity: α_v = (1+β_v)/(1−β_v), F_D = 2v/((1−β_v)λ)); (2.95)–(2.96) p. 150, (2.97) and Table 2.8
p. 151 (first order, F_D ≈ 2v/λ; 6.67, 40.0, 66.7, 233, 633 Hz for 1 m/s); (2.98) p. 152, (2.99) p. 153
(stop approximation and phase history; (2.100)–(2.101), p. 153, are the range of a crossing target, not used). Richards takes v > 0 for an approaching target; this project takes v > 0
receding, so f_D = −2v/λ to first order.
DERIVED in this project (not in Richards): the application to continuous waveforms (CW, sawtooth, triangle,
SFCW); offsets Sτ + D and −Sτ + D; SFCW step phases; "stop-and-hop" per repetition of a continuous modulation
(with the carrier phase frozen too, which Richards' (2.98) does not do; review 3.3 S-13);
the repetition-local formulation ψ = P(x) − P(x − τ) and its error bound; power at the range of reflection cτ/2.
Record: `docs/reviews/3.3_moving_target_validation.md`.

## Stage 3, increment 3.4 (2026-11-12)

Richards, 2nd ed. (`FRSPMR.pdf`), read visually as images on 2026-11-12: PDF p. 95 (coherent vs noncoherent
addition); §2.2.5 eq. (2.46) p. 107, (2.47)-(2.48) and Fig. 2.6 p. 108 (two-scatterer "dumbbell"; (2.46) as printed
is inconsistent by a factor 2 with (2.47)/(2.48)/Fig. 2.6: recorded, not resolved, not used numerically);
(2.49) p. 110 (echo of several scatterers), (2.50)-(2.51) p. 111 (composite RCS zeta^2); §2.7.6 p. 166-167
("the superposition of electric fields is a valid assumption"; multipath, multiple bounce).
DERIVED in this project: the transmitter-referenced phasor z with amplitudes at the aperture plane (each with its
own 1/R^2) and reflection phases; Q_coh as a short-time mean square and its validity; the chirp cross-term rate
S dtau and its ramp mean; the error bound and the uncertainty mask.
Record: `docs/reviews/3.4_multi_target_validation.md`.
## Stage 3, increment 3.5 (2026-11-12)

No new pages read: Richards §2.6.1-2.6.2 (PDF p. 147-153, read visually 2026-11-11 for 3.3) and p. 95, (2.49)-(2.51),
§2.7.6 (read visually 2026-11-12 for 3.4). Richards treats one moving scatterer or several stationary ones.
DERIVED in this project: several targets each with its own time-dependent delay and amplitude at one reception
instant; the split of the pair rate into delay and Doppler parts; the mask with per-target delay rounding; the
bound with the range-rounding terms. Record: `docs/reviews/3.5_multi_moving_target_validation.md`.

## Stage 4 (increment 4.1)

| Source | Location | Verified how | Used for |
|---|---|---|---|
| Richards (1.11) A_e = P/W, (1.12) G = 4πA_e/λ² | `referencias_fmcw/literature/09_Books/FRSPMR.pdf`, PDF p. 49 | **VISUALLY VERIFIED** (plan 4.0; re-checked by review 4.1) | A_e0 of the receive antenna; "efficiency included" in G_r is a PROJECT CONVENTION (review R4.1-11) |
| Richards (2.7)–(2.8) | PDF p. 92 | **VISUALLY VERIFIED** | identity test with the same antenna (T9) |
| Richards far-field text (D²/λ or 2D²/λ, "aperture size D") | PDF p. 45 | text read | far-field threshold; D read as the LARGEST dimension (PROJECT CONVENTION, review R4.1-11) |
| Mahafza 2022 §2.5.8 (2.110)–(2.111), ρ ≈ 0.7 referred to the gain | PDF p. 89–90 | TEXT READ | EXAMPLE aperture size (ASSUMED) |
| Balanis general A_e with (1 − \|Γ\|²) and PLF | not in the library | **UNVERIFIED SOURCE** | not used; q_m, q_p are a project convention |

## Stage 4 (increment 4.2)

| Source | Location | Verified how | Used for |
|---|---|---|---|
| Stage 2 peak convention P = A²/(2R) | `fmcwsim/transmitter.py` (accepted Stage 2) | accepted project convention | V_peak = √(2PR); ṽ = √R_ref·b_del |
| Richards (2.78) G_s = max\|H\|² as a power gain | `referencias_fmcw/literature/09_Books/FRSPMR.pdf`, PDF p. 144 | VISUALLY VERIFIED (plan 4.0 §2.3) | stage power gain G_k |
| Power waves with a real reference impedance (Kurokawa) | not in the library | **UNVERIFIED SOURCE** | not relied on; the magnitude follows from the peak convention, the phase is the 4.1 zero-phase convention |
| Receiver delay | DERIVED (record 4.2 §3.4; corrected by resolution R4.2-03) | derivation, reviewed | not implemented; plan shortcut recorded as incorrect |

## Stage 4 (increment 4.3)

| Source | Location | Verified how | Used for |
|---|---|---|---|
| Richards (2.76)–(2.84) | `referencias_fmcw/literature/09_Books/FRSPMR.pdf`, PDF p. 142–146 | VISUALLY VERIFIED | Planck density, kT, B_n, T_e, F, SNR form; printed constants h = 6.6254e-34, k = 1.38e-23 (SI values used) |
| Mahafza 2022 (3.14)–(3.20), (5.126)–(5.133) | `referencias_fmcw/literature/09_Books/` (Mahafza 2022), PDF p. 106–110, 237–241 | TEXT READ; (5.134)–(5.136) garbled in extraction | F, T_e, T_sys, Friis; four-stage example: printed 5.3629 from G3 rounded to 0.158 (resolution R4.3-01) |
| Jankiraman 2018 (4.9)–(4.12) | `referencias_fmcw/literature/09_Books/` (Jankiraman, Artech), PDF p. 95–100 | TEXT READ | NF, Friis, attenuator NF; printed slips kept (list not exhaustive, review R4.3-10) |
| T_a = e_r T_ext + (1 − e_r) T_p | not in the extractable library (Skolnik, Charvat no text) | DERIVED | antenna-port temperature helper |
| Lowpass-equivalent reading of Richards (2.78)–(2.79) | Richards p. 144 "two-sided bandwidth" | DERIVED (interpretation) | B_n one-sided convention |

## Stage 4 (increment 4.4)

| Source | Location | Verified how | Used for |
|---|---|---|---|
| (no new library source) | — | — | composition of the 4.1–4.3 sources |
| Cross-term window mean A1A2[sin(psi0 + W) - sin psi0]/W | record 4.4 section 2.2 | DERIVED (checked by both 4.4 reviewers) | C2 limiting case |

## Stage 5 (plan 5.0, planning only)

| Source | Location | Verified how | Used for |
|---|---|---|---|
| Richards, Fundamentals of Radar Signal Processing 2nd ed. | (1.17)-(1.21), PDF p. 53-55 | VISUALLY VERIFIED | product-to-sum, I/Q = e^{j theta}, real hardware vs complex model |
| Richards | Fig. 3.18, (3.34)-(3.48), PDF p. 208-214 | VISUALLY VERIFIED | I/Q imbalance, image ratio, DC offsets (correction = Stage 8) |
| Richards | (4.107)-(4.110), (4.114)-(4.116), PDF p. 277-282 | VISUALLY VERIFIED | stretch/beat sign F_b = -beta dt_b/tau, residual video phase, Doppler in the beat |
| Jankiraman, FMCW Radar Design (2018) | (2.23), (2.24), (2.86); triangle discussion | TEXT READ | beat definitions, triangle pairing ambiguity |
| Jankiraman | sec. 6.5.6 (Fig. 6.28-6.31, book p. 172-173), sec. 7.2.3.1-7.2.3.2 (Fig. 7.10, book p. 189-190; book page = PDF page - 19) | TEXT READ (figures NEEDS_VISUAL_VERIFICATION) | LO feedthrough, self-mixing, DC offset |
| Mixer equations (1.2)-(1.4), (2.1), (3.1), (4.1)-(4.2) | docs/reviews/5.0_stage5_plan.md | DERIVED (to be re-derived by the increment reviews) | Stage 5 plan |

## Stage 5 (increment 5.1, ideal real mixer)

| Source | Location | Verified how | Used for |
|---|---|---|---|
| Richards | (1.18)-(1.19), PDF p. 53-54 | VISUALLY VERIFIED (plan 5.0) | product-to-sum identity cos a cos b = [cos(a-b) + cos(a+b)]/2 |
| Richards | (4.108)-(4.109), (4.115), PDF p. 278-282 | VISUALLY VERIFIED (plan 5.0) | complex beat convention f_b = -S tau + f_D (project: f_b = -Delta f) |
| Jankiraman | (2.23) | TEXT READ | his "beat" f(t) - f_r(t) - f_D = project Delta f |
| 5.1 record (2.3)-(2.7), (3.1)-(3.3), (4.1)-(4.2), (5.1), (6.1)-(6.3) | docs/reviews/5.1_ideal_real_mixer_validation.md | DERIVED; (2.5) corrected (E1, section 10.2); e_phi (6.2) an ESTIMATE (section 11.3) | mixer.py |
| 5.1 record (3.4'') finite-window bound | record sections 11.2 and 11.7 | DERIVED (review R5.1-01, re-review RR5.1-01; independently re-derived by the re-reviewer) | carrier_averaged_power_w scope, T33, T39 |

## Stage 5 (increment 5.2, ideal and imbalanced quadrature mixing)

| Source | Location | Verified how | Used for |
|---|---|---|---|
| Richards | (1.17)-(1.21), Fig. 1.9, PDF p. 53-55 | VISUALLY VERIFIED 2026-11-18 (PyMuPDF render, read; re-read by the independent reviewer) | I/Q demodulator, I + jQ representation, sign of Q |
| Richards | Fig. 3.18, (3.34)-(3.42), Fig. 3.19, PDF p. 208-212 | VISUALLY VERIFIED 2026-11-18 (same) | imbalance model (1+eps), phi; alpha, beta; P_r = image-to-signal ratio; 0.1 dB -> 44.7 dB and 1 deg -> 41.2 dB printed (approximations (3.39), (3.41)); DC term as a false zero-Doppler signal |
| 5.4 record (2.1)-(2.18), §2.9, §3, §4.1-4.5, §10.1-10.3 | docs/reviews/5.4_leakage_validation.md | DERIVED; independently re-derived by the derivation reviewer (5.4_derivation_review.md, PROCEED WITH CHANGES 0/5/8/3, amendments A1-A16); feedthrough placement at P_IF is a PROJECT ASSUMPTION (§10.2), not a source result; Jankiraman used qualitatively only | mixer_leakage.py |
| 5.3 record (2.4)-(2.16), (3.1), (4.1)-(4.5) | docs/reviews/5.3_delay_validation.md | DERIVED; independently re-derived by the derivation reviewer (5.3_derivation_review.md items 1-7, incl. the rejection of D' = t - u_hat); (4.4) amended in record 10.6 (phi0/theta_TX rounding, code review R5.3C-01); no textbook source used | mixer_delay.py |
| 5.2 record (2.1)-(2.7), (3.1)-(3.10), (4.1)-(4.3) | docs/reviews/5.2_iq_mixer_validation.md | DERIVED; independently re-derived by the reviewer (5.2_review.md A1-A6); (4.3) derivation added in record 10.6 (R5.2-08); "\|z\|^2 no power meaning" corrected (R5.2-03) | iq.py |

## Stage 5 (increments 5.5 mixer noise and 5.6 integration)

| Source | Location | Verified how | Used for |
|---|---|---|---|
| Jankiraman, FMCW Radar Design (2018), sec. 6.5.5 "Mixer properties" | book p. 168-172 (PDF p. 187-191) | TEXT READ; Fig. 6.25-6.27 VISUALLY VERIFIED (rendered to scratch, not committed) | qualitative only: both sidebands reach the IF, image-band noise, SSB vs DSB noise figure, LO-harmonic folding |
| Richards 2nd ed., sec. 2.4 | (2.76)-(2.79), PDF p. 142-144 | (2.76)/(2.77) VISUALLY VERIFIED in 4.3; I/Q paragraph TEXT READ | white thermal density kT; equal, uncorrelated I and Q noise for a white input |
| 5.5 record sections 3-7 and 10 (PSD of the mixed noise, Stage 4 bridge, additive noise, DSB/SSB, I/Q spectral matrix) | docs/reviews/5.5_mixer_noise_validation.md | DERIVED (no textbook equation for the PSD of a mixed stochastic process was found); independently re-derived by the derivation reviewer (5.5_derivation_review.md, PROCEED WITH CHANGES 0/4/6/4, amendments section 10); bound (10.1') amended in section 11.3 | mixer_noise.py |
| 5.6 record sections 2-5 (composition, rules C1-C8, P19 power identity) | docs/reviews/5.6_stage5_integration_validation.md | composition of accepted blocks, no new equation; reviewed in 5.6_integration_review.md; rules amended in section 10.3 | stage5.py |

## Stage 6 (increment 6.1, filter primitives)

| Source | Location | Status | Used for |
|---|---|---|---|
| Richards 2nd ed. §4.6.5 | footnote 5, p. 281 | TEXT READ | group delay tau_g = -dPhi/dw |
| Skolnik §2.3 | (2.2)-(2.3) | VISUALLY VERIFIED | noise bandwidth referred to the maximum response |
| Jankiraman §4.2.2 | (4.2) | VISUALLY VERIFIED | same definition (reference frequency unstated) |
| Mahafza §6.1.2 | (6.13); (6.12) mislabels PSD as ACF (errata recorded) | VISUALLY VERIFIED | output noise power (eta0/2) int|H|^2 df |
| Boric-Lubecke et al. §5.2.1 | (5.21)-(5.23) | TEXT READ | first-order step response, 2.3 tau / 4.6 tau |
| Butterworth / Chebyshev-I / Bessel-Thomson pole formulas | no local source (source-map gap) | STANDARD RESULT, verified numerically against scipy (T6.1-01) | `if_filter.py` design |
| LP-HP transform, residue forms, settling algorithm, log-pole evaluation, realization | `docs/reviews/6.1_filter_primitives_preregistration.md` §2 | DERIVED (derivation review bc6a4bc, re-checks ad53f44, 8bf37a8) | `if_filter.py` |

## Stage 7, increment 7.1 (2026-11-26): ideal ADC quantizer (`fmcwsim/adc.py`)
| Source | Item | Status | Used for |
|---|---|---|---|
| Richards §B.2.2 "Quantization", PDF pp. 846-847 | value = step Delta x binary code; two's complement range -2^(b-1) Delta ... (2^(b-1)-1) Delta; sign-magnitude range; rounding error within +- Delta/2, commonly modelled as uniform, uncorrelated, signal-independent | TEXT READ (2026-11-26, text layer) | code ranges, level v_q = c Delta, uniform-error MODEL assumption |
| Richards §B.2.2, quantization-noise power sigma_q^2 = Delta^2/12 and (B.27)-(B.32), PDF pp. 847-849 | equations are raster images, absent from the text layer (status as of 2026-11-26: NEEDS_VISUAL_VERIFICATION); read visually 2026-11-27, see the Stage 7 literature rows below | UPDATED 2026-11-27: sigma_q^2 = Delta^2/12, (B.27), Fig. B.6, (B.28)-(B.31) CONFIRMED visually; (B.32) confirmed AS PRINTED with an unresolved sign discrepancy (below) | model statements only; formulas of the code stay DERIVED |
| Delta^2/12; SQNR of a full-scale sine 10 log10(1.5 * 4^N) = 6.0206 N + 1.7609 dB (roadmap's 6.02 N + 1.76) | variance of a uniform variable on [-Delta/2, Delta/2]; P_s = A^2/2 with A = 2^(N-1) Delta | DERIVED in this project (MODEL prediction under the uniform-error assumption) | `uniform_noise_power_v2`, `full_scale_sine_sqnr_db`, `sine_sqnr_db` |
| Mid-tread rounding with ties up, saturation to the code range, unipolar straight binary | project conventions (`adc.CONVENTIONS`) | PROJECT CONVENTION | quantizer definition |

## Stage 7, literature verification (2026-11-27; `build_stage7/lit/LITERATURE_STATUS.md`; paraphrase and page numbers only, no book text or images stored)
Method: Richards PDF (894 pages) pp. 847-849 carry the equations as embedded raster images; they were extracted, up-scaled outside the repo and read visually, and matched to the labels of the text layer.
| Source | Item (own words) | Status | Used for |
|---|---|---|---|
| Richards §B.2.2, PDF p. 847 | error under rounding within +- Delta/2, commonly assumed uniform and uncorrelated; variance sigma_q^2 = Delta^2/12 (inline, unnumbered; repeated p. 849) | CONFIRMED (text layer + visual) | 7.1, 7.3 model statement |
| Richards (B.27) and Fig. B.6, PDF pp. 847-848 | output/input noise-power ratio of a white input of power sigma_n^2 and step Delta = alpha sigma_n is 1 + alpha^2/12; figure plots it for alpha 0.25..2 (by-eye agreement about 0.01 dB; 1 dB at alpha = 1.7627) | CONFIRMED (visual + arithmetic) | 7.3 noise increase 10 log10(1 + alpha^2/12) |
| Richards (B.28), PDF p. 848 | dynamic range of a two's-complement quantizer as a ratio of representable magnitudes, 2^(b-1), i.e. 6.02 b - 6.02 dB (uses 2^(b-1), not 2^(b-1) - 1) | CONFIRMED (visual) | 7.4 dynamic range (one-LSB difference stated) |
| Richards (B.29)-(B.30), PDF p. 849 | full scale equated to k sigma_s of a Gaussian input (k typically 3-4, qualitative); input SNR 2^(2b-2) alpha^2 / k^2 | CONFIRMED (visual; algebra re-derived) | 7.4 |
| Richards (B.31), PDF p. 849 | bits for a given input SNR, b = ceil[(SNR_dB + 20 log10(2k/alpha))/6.02]; two text examples reproduce; the "0 dB needs 4 bits" case is constant-sensitive (6.02 vs 6.0206) | CONFIRMED (visual); constant-sensitivity note | 7.4, NB-C3 F4.4 |
| Richards (B.32), PDF p. 849 | Gaussian-input SQNR: the ratio 12 * 2^(2b-2) / k^2 is followed by a dB form printed with constant -4.77, whereas the ratio gives +4.77 (9.54 dB internal discrepancy; zoomed 10x, unambiguous; Monte Carlo agrees with +4.77) | CONFIRMED AS PRINTED; DISCREPANCY unresolved: erratum of the book or artefact of this PDF copy is UNKNOWN (no errata source consulted) | printed constant NOT adopted; derived +4.77 form used, Richards cited only for the ratio |
| Richards §B.2.2 (all) | closed-form saturation probability erfc(k/sqrt 2); "6.02 N + 1.76" full-scale sine SQNR | NOT in these pages | DERIVED in this project (7.1, 7.4) |
| Jankiraman, FMCW Radar Design (2018), PDF p. 220 (printed 201) and p. 222 (printed 203) | Nyquist theorem in words, Fs/2, first Nyquist zone; folding about Fs/2 with a worked example; a channel filter ahead of the ADC removes other-zone content | CONFIRMED (text layer, prose) | 7.2 qualitative support |
| Jankiraman PDF p. 160 (printed 141); p. 159; p. 218 (printed 199) | IF filters act as anti-aliasing filters before the ADCs; example fs = 2 fb,max; ADC dynamic range must cover signal-strength variation | CONFIRMED (text layer, prose), qualitative | 7.2, 7.4 context |
| Jankiraman p. 220 eq. (7.24) (aperture-limited f_max) | garbled in the text layer | NEEDS_VISUAL_VERIFICATION; out of scope (aperture not in Stage 7), not used | none |
| Mahafza, Radar Systems Analysis and Design Using MATLAB (2022), PDF p. 155 (Sec. 3.9.6.3) | A/D noise level q^2/12 (q the quantization level) as a radar loss, prose | CONFIRMED (text layer, prose) | corroborates Delta^2/12 |
| Mahafza PDF p. 223 (Eq. 5.76 area) | spectrum replicas overlap if Ts > 1/(2B) (aliasing) | prose CONFIRMED; equation glyphs mangled: NEEDS_VISUAL_VERIFICATION, not read | 7.2 qualitative |
| Charvat PDF pp. 321-323 | Nyquist and anti-aliasing statements for an automotive FMCW example | CONFIRMED (prose, context only); the "64x oversampling gives about 6 bits" claim is REJECTED for citation | context only |
| Skolnik (2000) | scanned, no text layer | UNKNOWN / NEEDS_VISUAL_VERIFICATION; not used | none |

## Stage 8 (2026-11-27; `build_stage8/lit/LITERATURE_STATUS.md`; library root `E:\FMCW_EduSim_Backups\literature`, read-only; paraphrase, PDF page numbers and independently derived equations only, no book text or images stored)
Status vocabulary: CONFIRMED = read on a rendered page image and checked; CONFIRMED AS PRINTED = read as printed, not independently re-derived or known to be inconsistent; NEEDS_VISUAL_VERIFICATION = equation image not looked at; NOT FOUND; DERIVED = derived in-project.
| Source | Item (own words) | Status | Used for |
|---|---|---|---|
| Richards 3.1.3, 3.2.1, 5.3.1-5.3.3, Table 5.2, PDF pp. 188-197, 369-377 | slow-time Doppler aliasing, DTFT of a sampled tone, window gain and processing loss, DFT bin spacing and straddle loss, noise in the DFT | CONFIRMED (images); Table 5.2 reproduces SYMMETRIC windows, the project uses PERIODIC ones | 8.3-8.5, 8.7-8.8 |
| Richards 4.6.4-4.6.5, PDF pp. 276-283 | range-Doppler coupling of the LFM, stretch processing beat and its resolution | CONFIRMED (images p. 276, 279, 282); 4.110-4.111 NEEDS_VISUAL_VERIFICATION | 8.6, 8.9 sign conventions |
| Richards 7.2.2 eq. 7.57-7.64, PDF pp. 573-575 | frequency CRB of a complex tone, exact | CONFIRMED and reproduced by the exact Fisher inverse | 8.2, 8.8 |
| Richards 6.5.2-6.5.4 eq. 6.134-6.137, PDF pp. 499-510 | CA-CFAR threshold, P_fa, P_d, assumptions, masking | CONFIRMED (images p. 504, 508); 6.143, 6.144, 6.147-6.148 NEEDS_VISUAL_VERIFICATION | 8.11 |
| Jankiraman 2.5, PDF pp. 43, 48-49 | triangular pairing, two-target ambiguity | CONFIRMED (image); printed (2.9) is inconsistent with (2.7)-(2.8) by a factor 2 and is not used | 8.9, 8.11 |
| Mahafza 13.7; Rohling 1983 | CA-CFAR corroboration | CONFIRMED AS PRINTED (text level); Mahafza 13.75 NEEDS_VISUAL_VERIFICATION | corroboration only |
| Real-tone frequency CRB, windows with ENBW and Blackman | not in the library | NOT FOUND | DERIVED (exact Fisher matrix; closed forms; scripts in build_stage8/lit/scripts) |
| Skolnik (scanned, no text layer) | not searchable | UNVERIFIED | not used |
