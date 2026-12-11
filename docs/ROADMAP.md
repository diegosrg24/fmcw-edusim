# Roadmap — educational FMCW radar simulator

**Principle:** UNDERSTAND ONE BLOCK → VALIDATE IT → CONNECT THE NEXT BLOCK → VALIDATE THE CHAIN → CONTINUE.
The simulator may grow over weeks or months. The 2026-11-23 date is Diego's reading-program target
(Richards / MIT LL / TI), **not** a simulator deadline. One validated increment per day is the goal;
a stage may take several days. Never advance just to reach the next named block.

Current state: see `docs/STAGE_STATE.json` (machine-readable, authoritative) and `docs/DEV_LOG.md`.

## Stage gate (mandatory before advancing; criteria A–J)

A stage is complete only when ALL hold:

| | Criterion |
|---|---|
| A | Mathematical model documented (notebook + module docstring) |
| B | Variables, units and assumptions specified |
| C | Analytical predictions derived |
| D | Synthetic numerical tests pass (none weakened to pass; a tolerance change needs a written analytic justification) |
| E | Important limiting cases tested |
| F | Integration tests with every preceding block pass |
| G | Every figure has a stated question, axes/units, expected behaviour and interpretation |
| H | Limitations and numerical artifacts documented, including the valid parameter domain |
| I | scientific-skeptic (or validation-scientist) reviewed significant claims; findings resolved or recorded |
| J | Reproducible version committed (git tag `stage-N-complete`) and synced to Drive |

If a stage fails, stay on it and investigate. Record the gate status in `STAGE_STATE.json`.

## Stages

### Stage 1 — Waveform generator / VCO (NB-A) — COMPLETE (accepted by the researcher 2026-11-10, tag `stage-1-complete`)
Control voltage, K_v, f(t), B, T_c, S = B/T_c, amplitude, phase evolution, sawtooth/triangle,
repetition and phase continuity, f = (1/2π) dφ/dt, continuous vs sampled, Colab interactivity.
Sub-increments (each one a daily task):
1.1 Core model + tests (done 2026-11-08)
1.2 Skeptic review of NB-A claims (gate I) (done 2026-11-08)
1.3 Waveform-interface refactor (`Waveform` ABC) + deterministic boundary classification on sampled
    grids (half-open segments, right-continuous f, coincidence tol 16·eps·max(|t|,T_rep), T_rep never
    modified; integer vs non-integer fs·T_rep) + independent re-review of the 1.2 MAJORs (done 2026-11-08;
    1.3b audit: per-test records for Hilbert tests, erratum, main-session re-verification of the 1.3 fixes: numbers re-measured, pre-1.3 tests re-run 29/29; NOT an independent agent review)
1.4 CW reference waveform as its own class (constant f, linear phase, zero swept bandwidth; NOT ChirpConfig
    with B = 0, which the model rejects) + tests (done 2026-11-08: `CWWaveform`, 26 tests, NB-A §9c; Richards §4.12
    read by the main session (descriptive, no equation) and re-checked by the skeptic review; B -> 0 comparison:
    pointwise, non-uniform; reset convention converges only where n f0 T_rep is an integer; docs/reviews/1.4_*)
1.5 SFCW waveform (piecewise-constant frequency steps Δf, dwell T_step, N steps; phase continuous VCO
    vs. per-step coherent synthesizer) + tests. NOT a chirp approximation. (Implemented 2026-11-09:
    `SteppedFrequencyWaveform`, continuous/coherent/reset conventions, single-level boundary classification,
    shared `sampling_guard`, 36 tests, NB-A §9d incl. comparison with the sawtooth of equal B; Richards §4.8 read:
    pulsed burst, eqs. 4.125/4.131/4.132 visually verified; skeptic review PASS_WITH_FINDINGS, all findings fixed or
    recorded in docs/reviews/1.5_resolution.md; ready for acceptance. Also: 1.4 closed after post-resolution
    corrections P1-P9.)
(2026-11-09: 1.5 corrective closure after the independent acceptance review; 1.5 ACCEPTED by the researcher
    on 2026-11-09 with documented limitations. 1.6 is the next authorized NB-A increment.)
1.6a Unify `phi0` and the sampling guard across the chirp API (1.4 S9, P10). (Implemented 2026-11-10:
    `tx_signal` and base `Waveform.signal` take `phi0` and use `sampling_guard`; 10 tests, 12 after the
    corrective closure of the final verification W1-W10; split from 1.6 so the
    API change is validated before the comparison section uses it.)
1.6b Waveform comparison section in NB-A (sawtooth vs triangle vs SFCW vs CW: f(t), φ(t), bandwidth,
    sweep time, continuity, sampling needs) with analytical predictions. (Implemented 2026-11-10: NB-A §9e
    (Q11), 7 tests in tests/test_nb_a_comparison.py, §11 W8 spot checks. Skeptic review PASS_WITH_FINDINGS,
    1 MAJOR S1 = 2 f_max called a sufficient sampling condition; S1-S10 resolved, 9 tests; focused re-check
    PASS_WITH_FINDINGS, no blocker, R1-R5 fixed; 1.6b CLOSED 2026-11-10.)
1.7 Stage-1 gate review and tag (Implemented 2026-11-10: input domain W7/W10, guard/aliasing audit,
    alias identity, convergence, F9; two independent reviews, 0 open MAJOR; A-J matrix in
    docs/reviews/1.7_gate_evaluation.md. Stage 1 ACCEPTED by the researcher 2026-11-10; tag
    stage-1-complete.)

### Stage 2 — Transmitter (NB-B1) — COMPLETE (accepted by the researcher 2026-11-11, tag `stage-2-complete`)
Amplitude/power (P_t = A²/2R_load convention stated), gain G_t, ideal antenna (gain, no pattern
first; isotropic → directive at an educational level), signal representations: real RF, complex
envelope s(t) = Re{ŝ(t) e^{j2πf_c t}}. Tests: TX preserves f(t), φ(t) up to a known constant
phase/gain; power bookkeeping; complex-envelope ↔ real-signal equivalence on scaled cases.
Integration: Generator → TX.

### Stage 3 — Propagation and target (NB-B2) — COMPLETE (accepted by the researcher 2026-11-16, tag `stage-3-complete` on `ab982c8`)
3a single stationary point target: R, τ = 2R/c, reflection coefficient Γ, attenuation
(radar equation, amplitude ∝ 1/R² stated as one-way field 1/R each way), received phase −2πf τ.
3b moving target: R(t) = R0 + v t, exact τ(t) from the round-trip implicit equation vs. first-order
approximation; Doppler f_D = −2v/λ (sign convention stated); measurement-duration effects.
3c multiple stationary targets (coherent superposition), 3d multiple moving targets.
Integration: Generator → TX → Target. No clutter/multipath until 3a–3d pass.

### Roadmap amendment 2026-11-16 — eight stages (authorized by the researcher)

Authorized in the brief "Formal Stage 3 Closure, Eight-Stage Roadmap Amendment, and Authorization of Stage 4.1".
Proposal and independent-review corrections: `docs/reviews/4.0_roadmap_amendment_proposal.md` (§2, §5) and
`docs/reviews/4.0_plan_review.md` (P-08).

* Stages 1–3 and their evidence and tags are unchanged.
* Only stages that were NOT_STARTED are restructured.
* The text before the amendment is in git, at commit `05732c9` and earlier.

**Old to new mapping.** Accepted notebooks, builders, reviews, daily reports and DEV_LOG entries keep the old
numbers. They are not edited; read them through this table.

| Old (before 2026-11-16) | New |
|---|---|
| Stage 4 Receiver, without its I/Q items | Stage 4 Receiver (RX) |
| Stage 4 I/Q items (real vs complex I/Q, non-ideal I/Q) | Stage 5 Mixer |
| Stage 5 Mixer | Stage 5 Mixer |
| Stage 6 "LPF and acquisition": LPF, analog gain, anti-alias filter | Stage 6 IF and Filtering |
| Stage 6 "LPF and acquisition": sampling, quantization | Stage 7 ADC Conversion |
| Stage 7 DSP (7.1–7.11) | Stage 8 DSP and Scientific Visualization (8.1–8.11) |
| "Stages 5–7" (mixer … DSP) in the old texts | Stages 5–8 |

Old references found by grep:
* `build_nb_a.py` l. 376, 960, 1381, 1408;
* `build_nb_b1.py` l. 630;
* `build_nb_b2.py` l. 989, 1114, 1551 ("Stages 5–7"), and l. 1838 (I/Q "Stage 4 onward", now Stage 5).

They are left unchanged. The final NB-B2 is Colab-verified and is not rewritten for this.

Scenario IDs are stable: RX-02 and RX-03 (I/Q) keep their IDs and now require Stage 5.

### Stage 4 — Receiver (RX) (NB-B3) — COMPLETE (accepted by the researcher 2026-11-17, tag `stage-4-complete` on `cc66ec0`)
Receive antenna and port: effective aperture A_e(f), available and delivered power, coherent port power-wave
phasor, physical-domain indicators. Then the port signal representation: reference impedance, voltage, peak/RMS,
receive-chain gain and losses, optional insertion phase (increment 4.2). The optional fixed receiver delay is
**deferred** (record `docs/reviews/4.2_rx_chain_validation.md` §3.4.5; the plan's shortcut L_i + 2πf_echo τ_rx is
incorrect, review 4.2 R4.2-03/05); it needs a separately approved design (possibly with the Stage 5 LO path,
R4.2-11). Then thermal noise: kT, noise
temperature, noise figure, cascade, noise bandwidth, RF-port SNR as defined quantities.

Not in Stage 4: LO, mixing or I/Q, filter shaping, sampling, noise sample paths (deferred to Stage 6).

Plan: `docs/reviews/4.0_stage4_plan.md` (with addendum §8). Integration: Generator → TX → Target → RX.

Status 2026-11-17: increments 4.1–4.4 implemented and reviewed (SYNTHETIC); A–J evaluation `docs/reviews/4.4_stage4_gate_evaluation.md` (§6: all MET); **accepted by the researcher 2026-11-17**; Stage 5 plan `docs/reviews/5.0_stage5_plan.md` (implementation not authorized).

### Stage 5 — Mixer (NB-C1)

Status 2026-11-17: increment 5.1 (ideal real mixer) implemented and reviewed (review and re-review resolved,
SYNTHETIC; `docs/reviews/5.1_*`); NB-C1 Part 1 executed locally (Colab pending).
Status 2026-11-18: increment 5.2 (ideal and imbalanced quadrature mixing, image, DC offsets; `fmcwsim/iq.py`)
implemented and reviewed (SYNTHETIC; `docs/reviews/5.2_*`); NB-C1 Part 2 executed locally (Colab pending);
5.3 (RX/LO delays) NOT authorized at that date; no `stage-5-complete`.
Status 2026-11-19: increment 5.3 (exact receiver-path and LO-path delays; `fmcwsim/mixer_delay.py`) implemented and
reviewed (derivation review and code review; resolution not re-reviewed; SYNTHETIC; `docs/reviews/5.3_*`); NB-C1
Part 3 executed locally (Colab pending); 5.4 (leakage, self-mixing, feedthrough) NOT authorized; no `stage-5-complete`.
Status 2026-11-19 (later): increment 5.4 (TX-RX coupling, LO self-mixing, LO/RF feedthrough; `fmcwsim/mixer_leakage.py`)
implemented and reviewed (derivation review and code review; resolution not re-reviewed; SYNTHETIC, coefficients
ASSUMED; `docs/reviews/5.4_*`); NB-C1 Part 4 executed locally (Colab Parts 1-4 pending); 5.5 NOT authorized; no
`stage-5-complete`.
Status 2026-11-20: increments 5.5 (mixer noise, time-averaged; `fmcwsim/mixer_noise.py`; NB-C1 Part 5) and 5.6
(integration `fmcwsim/stage5.py`; NB-C1 Part 6) implemented and reviewed (5.5 derivation and code reviews; 5.6
integration review; resolutions not re-reviewed; SYNTHETIC). Stage 5 A-J evaluation:
`docs/reviews/5.6_stage5_gate_evaluation.md` (G PARTIAL: Colab NB-C1 PENDING; J PENDING). Stage 5 AWAITING
researcher acceptance; no `stage-5-complete`; Stage 6 NOT started.
Status 2026-11-20 (later): Stage 5 ACCEPTED by the researcher (Colab NB-C1 Parts 1-6 evidence in
`evidence/colab/`); tag `stage-5-complete`. Stage 6 planning started (planning
only; implementation NOT authorized).

Real mixing (sum and difference terms), beat frequency f_b = S τ (stationary, linear ramp, τ ≪ T_c), residual
video phase, range and slope dependence, motion (f_b ± f_D), real vs complex mixing, what is and is not estimable
at this point.

Architecture comparison, moved from the old Stage 4: real single channel vs complex I/Q; non-ideal I/Q (gain and
phase mismatch, DC offset, LO leakage, image rejection).

SFCW branch: per-step phase measurement, NOT beat processing.

Carry-over from Stage 1 (reviews 1.2 F2, 1.3 R8):
* test the homodyne cancellation of a per-repetition phase constant separately for the same-repetition and the
  cross-boundary cases;
* compute delayed phases φ(t − τ_d) in repetition-local time. Boundary snapping can shift an off-grid delayed
  instant by up to tol: 0.059 rad at a 2.65 GHz carrier for |t| = 1000 s.

Carry-over from Stage 3: use the stable lags (S-02); masked instants stay masked (S-01, echo-snap zone).

### Stage 6 — IF and Filtering (NB-C2)
* The IF (beat) signal.
* LPF purpose; cutoff too low or too high; amplitude, phase and transient (group delay) effects.
* Analog IF gain; bandwidth and its effect on information.
* The anti-alias filter as an analog filter.
* Noise sample paths of the receiver noise, with the IF bandwidth defining them (deferred from Stage 4).

Explicit: the LPF isolates beat components; it does not measure Doppler.

Status 2026-11-21: G0 approved by the researcher (2026-11-20). Increment 6.1 (ideal filter primitives, `fmcwsim/if_filter.py`, NB-C2 Part 1) IMPLEMENTED, VALIDATED LOCALLY, INDEPENDENTLY REVIEWED (review `ca662b8`, re-review `4fbe1d7` ACCEPT); ACCEPTED by the researcher 2026-11-21 within its SYNTHETIC scope (Colab execution confirmed by the researcher; evidence levels in `docs/reviews/6.1_acceptance_record.md`). Increment 6.2a: pre-registration written, independently reviewed (`93a94f5` NO-GO) and re-checked (`9f28e20` READY FOR RESEARCHER AUTHORIZATION, 0 BLOCKER / 0 MAJOR); revision 3 (`76dfe65`, author) independently reviewed on the researcher's conditional authorization of 2026-11-21: NOT SUITABLE FOR IMPLEMENTATION (`3d5479a`, 0 BLOCKER / 1 MAJOR R6.2aP3-01 / 5 MINOR / 4 NOTE); Phase A gate NOT PASSED. Revision 4 (`fcca492`, author, researcher brief of 2026-11-21) independently reviewed (`55dfd50`): NOT SUITABLE FOR IMPLEMENTATION, 0 BLOCKER / 0 MAJOR / 5 MINOR (4 test-critical, R6.2aP4-01…04) / 2 NOTE; gate NOT PASSED again, implementation NOT started, BLOCKED pending a researcher decision (no fifth revision authorized). Increments 6.2b-6.6 NOT authorized. No `stage-6-complete` tag.

### Stage 7 — ADC Conversion (NB-C3)
* Sampling and aliasing against the Stage 6 output.
* Quantization (SQNR ≈ 6.02N + 1.76 dB for a full-scale sine), resolution.
* Voltage reference and full scale; input range; quantization noise.

Status 2026-11-26: Stage 7 AUTHORIZED by the researcher (Stage 6 gate J for 6.2b-6.6 still open). Increment 7.1 (ideal uniform quantizer, `fmcwsim/adc.py`, tests `tests/test_stage7_adc.py`) IMPLEMENTED, TESTED, INDEPENDENTLY VERIFIED; NOT formally accepted. NB-C3 not started.

### Stage 8 — DSP and Scientific Visualization (NB-D...), one operation at a time
* 8.1 inspect sampled IF;
* 8.2 frequency estimation on simple signals;
* 8.3 DFT/FFT;
* 8.4 resolution (1/T_obs) and leakage (zero padding never improves resolution);
* 8.5 windows;
* 8.6 stationary range;
* 8.7 repeated chirps, slow-time phase;
* 8.8 Doppler;
* 8.9 range-Doppler coupling (triangle up/down pairing);
* 8.10 range-Doppler maps;
* 8.11 multiple targets, clutter, CFAR (much later).

Every representation is physically interpretable: units, uncertainty and validity domain on each figure.

The desktop application (later, separately authorized) reuses the validated modules of Stages 1–8. No GUI or
packaging before that.

## Long-term comparison framework (design now, implement only when blocks are validated)
* Scenario catalog with stable IDs: `docs/SCENARIOS.md`.
* Traceability matrix: `docs/TRACEABILITY.md`.
* Planned code: `fmcwsim/scenario.py` — a baseline config (dataclass, JSON-serializable), `vary(param,
  values)` for one-at-a-time sweeps with the held-constant set recorded automatically, `compare(a, b)`
  that runs only the VALIDATED blocks listed in `STAGE_STATE.json` and reports per-block input,
  transformation, output, change vs baseline, analytical prediction, numerical check.
  No full Cartesian product; representative, boundary and pairwise cases only.
* Results of blocks that are not validated are never displayed.
* The simulator is sensor-agnostic: lab values appear only as labelled examples.
