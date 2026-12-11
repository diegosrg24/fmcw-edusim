"""Extension PB3-1 - OSCILLATORY TARGET DISPLACEMENT from a digitalized I/Q STEPPED-FREQUENCY (SFCW) record. SYNTHETIC / educational.

Record: build_ext/PB3/IMPLEMENTATION_NOTES.md. Reuses (read-only): dsp_sfcw (dwell selection, step vector, windowed IDFT, profile peaks, range-Doppler
coupling), dsp_slowtime (slow-time series, bin noise variance), dsp_motion (explicit unwrap, DC policy, displacement, sinusoid fit, spectrum,
uncertainty, observation conditions), dsp_tone (Stage 7.3 noise variance), dsp_window, dsp_record. Nothing of Stages 1-7 is touched and no ground-truth
module is imported.

CRITICAL ESTIMATOR RULE. `displacement_from_sfcw` consumes ONLY a `dsp_record.SampledRecord` (digitalized samples, an I/Q pair) and the DECLARED design of the
waveform (`dsp_sfcw.SfcwPlan`: f0, df, N, T_step, phase convention, settle policy, R_max) plus an optional idle time. It never receives the true range,
displacement, velocity, trajectory or scene; the ADC reference arrays `x_ref_v` are not even copied into the per-sweep records it builds. Ground truth is used only
by the tests, after the estimate.

SIGNED CONVENTIONS (project; verified against the accepted Stage 5 and the E5 mixer, see the tests). R(t) radar-target range, v = dR/dt > 0 RECEDING; the settled
dwell value of step k is z_k = a_k exp(-j 4 pi f_k R / c + j theta_c), f_k = f0 + k df (E8b, DERIVED and tested for the 'continuous', 'coherent' and 'reset' phase
models: the settled value does not depend on the model); the IDFT of E8b is p[m] = sum_k w_k z_k exp(+j 2 pi k m / M) / sum w.

DERIVATION OF THE PHASE LAW OF THE PROFILE (DERIVED here; oracle in the tests: direct summation, Stage 5 constant-velocity scene, E5 oscillating scene).
With x = 2 M df R / c (the target position on the padded range grid, in bins) and w_k symmetric about its centroid k_w (rectangular: (N-1)/2; the PERIODIC Hann /
Hamming / Blackman of dsp_window: N/2), sum_k w_k exp(-j 2 pi k (x - m) / M) = exp(-j 2 pi k_w (x - m) / M) K(x - m) with K REAL (the symmetric-weight kernel). Hence
    (a) FIXED BIN m (what this module reads):  arg p[m] = theta_c - 4 pi (f0 + k_w df) R / c + 2 pi k_w m / M     (+ pi where K < 0)
        i.e. the phase sensitivity is d(arg p[m]) / dR = -4 pi f_w / c with f_w = f0 + k_w df, the frequency of the CENTROID of the weights (NOT f0, and NOT the
        band centre f0 + (N - 1) df / 2 for the periodic windows: they differ by df / 2). lambda_eff = c / f_w. It does not depend on the straddle x - m of the
        target between bins as long as K(x - m) > 0, i.e. the target is inside the main lobe (|x - m| N / M < first null: 1 cell rectangular, 2 cells Hann); the straddle only
        changes the AMPLITUDE |p[m]| = A |K| / sum w. The additive constant 2 pi k_w m / M is the bin's phase reference (constant for the fixed bin, removed with the mean).
        EXACT for weights symmetric about their centroid: rectangular, and the periodic Hann and Blackman (w[0] = 0 pairs with the absent w[N]); the periodic Hamming has an
        unpaired w[0] = 0.08, its third central moment mu3 does not vanish and the law then holds with the phase error (alpha^3 / 6) mu3 / K (alpha = 2 pi (x - m) / M; DERIVED, first
        non-vanishing order of the cumulant expansion; 1.6e-6 rad at 0.3 bins for N = 100, tested): use Hann (the default) for an exact law.
    (b) PEAK-TRACKING readout (the bin follows the target, x = m): arg p = theta_c - 4 pi f0 R / c: the sensitivity is that of the FIRST step f0 (the profile-peak
        phase reference is the band start, not f_w). NOT used by the estimator (it would need the target position); stated and tested so that a reader of the peak
        phase is not misled: the difference f_w / f0 - 1 = k_w df / f0 (laboratory-like example: 0.116) is a gross scale error.
    (c) AMPLITUDE TAPER: if |z_k| = a_k is not flat across the band (the radar equation gives a_k ~ 1 / f_k for the laboratory-like example: -19 % over the band), the
        weights that matter for the phase are g_k = w_k a_k, whose centroid k_g = sum k g / sum g replaces k_w to first order (cumulant expansion; the next term
        is O(alpha^3) in the straddle and negligible inside the main lobe). `centroid='measured_taper'` evaluates k_g from the mean |z_k| of the record itself
        (digitalized data only; a second strong target contaminates it); the default 'weights' uses k_w and REPORTS the relative scale error df (k_g - k_w) / f_w.
    (d) INTRA-SWEEP MOTION (first order; the sweep lasts N T_step). With R(t_k) = R_c + v T_step (k - k_g) the step phase is -4 pi/c [f_w R_c + (k - k_g)(f_w v T + df R_c) +
        df v T (k - k_g)^2]: the linear term shifts the apparent range of the line by f_w v T_step / df (E8b `range_doppler_coupling_bias_m`; it changes the amplitude, not
        the phase, inside the main lobe) and the quadratic term adds the phase -4 pi df v T sigma_g^2 / c at the bin (sigma_g^2 = variance of g about k_g), i.e. the
        reading belongs to the instant t_c + dt with dt = df T_step sigma_g^2 / f_w (>0: x_hat(t_c) = R(t_c + dt); applied by default, `time_correction=True`, DERIVED,
        verified against the exact retarded-time truth). t_c = the g-weighted centroid of the MEASURED mean sample times of the dwell windows (not an assumed window centre).
    The echo belongs to the REFLECTION instant (quasi-static model of E8c): the recovered series is delayed by about R / c (not corrected; an estimate of R would be needed).

WHAT EACH STATEMENT IS.
  exact relation            the symmetric-kernel identity (a) and (b); the unwrap speed limit lambda_eff / (4 T_sweep); the sweep interval T_sweep = N T_step + idle.
  model approximation       constant z_k per settled dwell (E8b), stationary-bin model per sweep, first order in v T / cell (the coupling term), quasi-static echo, the
                            first-order taper centroid, the first-order time correction (c), point targets, a_k not calibrated.
  numerical discretization  the per-sweep windowed IDFT (E8b), explicit unwrap rounding ~ N eps rad, the NLS / spectrum of E8c.
  educational simplification  one radial point target in the selected bin (a second line is only the leakage of the window: bounded, stated), no clutter, no hardware claim.

INFERENCE CONDITIONS (stated in every result). T_obs of several mechanical periods (>= 3 INSUFFICIENT boundary, 5 recommended: E8c policy); frequency resolution
1 / T_obs; sweep sampling f_sw = 1 / (N T_step + idle) > 2 f_m; the phase increment between consecutive sweeps below pi, i.e. |dR/dt|max T_sweep < lambda_eff / 4
BEFORE unwrapping (for the sinusoid: 2 x_r sin(pi f_m T_sweep) < lambda_eff / 4; the data cannot prove it, the observed margin is reported); intra-sweep motion small:
|v|max T_step f_w / df (coupling bias) and 4 pi df |v| T_step (N / 2)^2 / c (edge defocus) small against the cell / 1 rad (E8b), and |f_D| N T_step < 1/4; the target
inside ONE range bin main lobe (straddle indicator; range migration against the cell); settled dwell windows (`SfcwPlan.settle_s >= 2 R_max / c + receiver / LO
delays + filter settling`, REFUSED otherwise by the plan); a REAL record is REFUSED ('record'): its profile is conjugate-symmetric and the sign of the step phase slope
(hence of the displacement) is lost; the static complex component of the bin (second line leakage, offsets) is not identifiable from the small arc of the
laboratory case (dsp_motion policy: `dc='fit'` is REFUSED there; declare `dc='none'` as a HYPOTHESIS or a calibrated complex offset).
Laboratory case (EXAMPLE numbers except the researcher's 0.2 Hz): f_m = 0.2 Hz (period 5 s) needs T_obs >= 15 s (3 periods) / 25 s (5 periods); a laboratory-like
sweep (N = 100, T_step = 0.5 ms: 50 ms) gives 100 sweeps per period and a phase step per sweep of at most 4 pi (2 pi f_m x_r) T_sweep / lambda_eff = 6.32 rad per metre of x_r
(lambda_eff = 0.1249 m), i.e. 0.019 rad for x_r = 3 mm (the example of the PB3 tests; 0.0075 rad for x_r = 1.2 mm) << pi.
AMPLITUDE LOSS OF THE SWEEP AVERAGE (DERIVED; the reading is the g-weighted average of the sinusoid over the sweep, whose time variance is sigma_t^2 = sigma_g^2 T_step^2): the
recovered sinusoid has the amplitude x_r (1 - L), L = 1 - sum g cos(2 pi f u) / sum g <= (1/2)(2 pi f sigma_t)^2 (1 - cos x <= x^2 / 2; symmetric weights about the centroid).
(The step phase -4 pi f_k x / c also weights the sinusoid by f_k / f_w: a SMALLER positive second-order term (1/2)(df 2 pi f T sigma_g^2 / f_w)^2 raises the amplitude, 5.5e-4 in the
scaled test scene against L = 1.05e-2: the net factor is 1 - L + that term, and L is the bound of the loss.) L depends on f_m ONLY (proportional to f_m^2, independent of x_r) and is NOT limited by the intra-sweep SMALL / LARGE status (which depends on the speed): laboratory-like
sweep (Hann, sigma_t = 9.0 ms) 6.4e-5 at 0.2 Hz; a slow-stepping sweep with sigma_t = 0.1156 s gives 2.6e-3 at 0.1 Hz while intra_sweep_status is 'SMALL'. It is reported
(`sweep_average_sigma_t_s`, `sweep_average_amplitude_loss_nyquist_rel`, method `sweep_average_amplitude_loss_rel(f_hz)`, and at the fitted f in `SfcwOscillation`) and NOT corrected:
a correction would divide by the unknown f before it is fitted (an iteration the caller can do with the reported bound).

NO certified accuracy bound is produced: every numerical statement is DERIVED beside its use (or labelled MODEL / EMPIRICAL). Everything is SYNTHETIC; no hardware claim.

REAL RECORD ROUTE (PB6c; `displacement_from_sfcw_real`; `displacement_from_sfcw` still REFUSES a real record). DERIVED here, oracles in tests/test_ext_b6c_*.py.
(R1) MODEL. A real record carries y_k = Re z_k = (z_k + z_k*) / 2 with z_k = a exp(-j 4 pi f_k R / c + j theta_c) (the settled dwell value; exact in the E5 mixer: the real channel IS the
     I channel, tested bit for bit). The IDFT bin m of the sweep, p[m] = sum_k w_k y_k exp(+j 2 pi k m / M) / sum w, is the sum of two terms: the DIRECT one D = (1/2) a e^{j theta}
     e^{-j 4 pi f_0 R / c} e^{-j 2 pi k_w (x - m) / M} K(x - m) (the I/Q law (a) above, halved) and the MIRROR one Mi = (1/2) a e^{-j theta} e^{+j 4 pi f_0 R / c} e^{+j 2 pi k_w (x + m) / M}
     K(x + m), with x = 2 M df R / c and K(u) = sum_k w_k exp(-j 2 pi (k - k_w) u / M) / sum w REAL for weights symmetric about k_w (|K| is used otherwise). Mi is the conjugate image
     of the line at c/(2 df) - R. Their ratio is mu = Mi / D = (K(x + m) / K(x - m)) exp(-2 j theta + j 8 pi R / lambda_eff), lambda_eff = c / (f_0 + k_w df): the mirror component rotates at TWICE
     the Doppler of the direct one (it carries the opposite phase slope).
(R2) COST OF THE MIRROR. arg p = arg D + arg(1 + mu) (EXACT identity). For |mu| < 1: |arg(1 + mu)| <= arcsin |mu| (EXACT bound), first order Im mu = rho sin(8 pi R / lambda_eff - 2 theta + const),
     rho = |K(x + m)| / |K(x - m)|. With R = R_mean + d(t), d = x_r sin(omega t + phi_m) and beta = 4 pi x_r / lambda_eff the error of the displacement is the sinusoid series
     sin(Phi_0 + 2 beta sin psi) = sin(Phi_0) [J_0(2 beta) + 2 sum J_2n(2 beta) cos 2n psi] + cos(Phi_0) 2 sum J_2n+1(2 beta) sin((2n + 1) psi), psi = omega t + phi_m: a constant (removed with the
     mean), a FUNDAMENTAL 2 rho J1(2 beta) cos(Phi_0) sin(psi) rad (IN PHASE with the direct phase -beta sin(psi): it changes the recovered AMPLITUDE by the relative amount 2 rho J1(2 beta) cos(Phi_0) / beta,
     |.| <= 2 rho, and, to first order, not the phase; the factor 2 is the doubled Doppler of the image; Phi_0 = 8 pi R_mean / lambda_eff - 2 theta is unknown) and harmonics 2 rho J_n(2 beta) (n >= 2).
     The series error is bounded by 2 (lambda_eff / 4 pi) arcsin(rho). rho is a property of the WINDOW and of the geometry only (flat |z_k|; the amplitude taper changes it at second order); it is
     small when R + R_bin is several cells from 0 and from c/(2 df) (Hann sidelobes), large in the main lobe: the route REFUSES a band whose worst case within half a cell of the bin exceeds
     `max_mirror_ratio` (POLICY 1 %), and a band for which R + R_bin comes within the main-lobe edge of 0 or c/(2 df). When the mirror falls IN the main lobe (R + R_bin ~ 0 or ~ c/(2 df),
     i.e. R ~ 0 or R ~ c/(4 df) at the bin) rho reaches 1 and the bin phase is the phase of a SUM of two counter-rotating phasors: d(arg p)/dR = -4 pi / lambda_eff + Im(mu' / (1 + mu)) (EXACT),
     mu' = (s'/s + 8 j pi / lambda_eff) mu, s = K(x + m) / K(x - m) (signed): for s' = 0 the second term is (4 pi / lambda_eff) 2 rho (rho + cos Phi) / (1 + rho^2 + 2 rho cos Phi) (Phi = 8 pi R /
     lambda_eff - 2 theta), so the slope is -(4 pi / lambda_eff)(1 - that) = 0 at rho = 1 (the sensitivity to the displacement VANISHES, exactly at R = c/(4 df) where s = 1) and has the MIRROR's
     sign for rho > 1. The s'/s term is NOT small near a null of K(x + m) (the lab case, 10.05 cells: log-derivative of K 20 per cell): it is part of the exact slope, tested. REFUSED: that is the
     bias the module cannot remove.
(R3) THE SIGN IS A DECLARATION. For a real record the data are identical for a target at R and one at c/(2 df) - R with the opposite sign of the velocity: a real profile is
     conjugate-symmetric, so no estimator of one channel can tell them apart. The route is sign-safe ONLY under the declared band: a receding target inside the declared band gives a POSITIVE
     displacement (tested against the exact retarded-time truth and against the I/Q route of the same scene); the band must lie in (0, c/(4 df)), not exceed plan.max_range_m, and the plan must
     declare max_range_m < c/(4 df): the conjugate image of ANY target beyond c/(4 df) lands in the lower half, where it is indistinguishable from a target (and, if it falls next to the selected
     bin, contaminates it; the tests show a silent -1.5 % amplitude error of a scene that violates the premise: a premise violation CANNOT be detected from one real channel). This is the
     analogue of the declared beat_sign of the real FMCW route; a WRONG declaration is not detectable from the record and flips the sign (the test shows it with the mirror band).
(R4) WAVELENGTH. The phase sensitivity of the direct term is the I/Q one, lambda_eff = c / (f_0 + k_g df) (law (a)); the mirror term rotates the opposite way (above). With a real record the
     amplitude taper cannot be measured (the mean |y_k| = a |cos alpha_k| is not a_k): centroid 'measured_taper' does not exist; 'weights' ignores it (relative scale error df sigma_g^2 s / f_w for
     a log-amplitude slope s per step, first order, NOT_EVALUATED here) and 'declared_taper' takes a DECLARED a_k (instrument calibration).
(R5) NOISE (MODEL). White Gaussian real-channel noise of variance v gives the bin variance v sum(w^2) / (n_d sum(w)^2) (the same mapping as the I/Q route with the real-channel variance in place
     of the total I + Q variance); the quadrature component that carries the phase has half of it only ON AVERAGE over the rotation of the step phase (checked by simulation in the tests). Labelled MODEL.
(R6) DOMINANT LINE (review fix F1; MODEL, single reference sweep, point lines). The mirror bounds above assume the target within half a cell of the selected bin and inside the declared band. The
     straddle indicator therefore locates the line that DOMINATES the bin, `_dominant_line_offset`: the refined maxima of the reference-sweep profile (<= STRADDLE_MAX_PEAKS, within 40 dB of the
     largest) are visited from the strongest; one farther than the main-lobe edge from an accepted line and not above SIDELOBE_FACTOR x (that line's amplitude x the envelope of the window kernel
     |K| over +-0.5 cell of the distance) is a window SIDELOBE of it and is discarded; among the accepted lines the dominant one has the largest contribution A_j |K(x_j - m)| to the bin. (The earlier
     'maximum nearest to the bin' took the first sidelobe of a line 2.5 .. 4 cells away for the line: WITHIN_MAINLOBE with a bound falsified 5 .. 12 times.) The real route REFUSES ('range_band_m') a
     dominant line more than OUT_OF_BAND_TOL_CELLS = half a cell outside the band, takes `mirror_ratio_band_max` as the maximum of the half-cell neighbourhood of the bin, the ratio at the located line and
     the ratio over the located line +- (the recovered excursion + the E8b range-Doppler coupling bias), and reports `dominant_line_range_m` / `dominant_line_band_margin_m`. LIMITS: a line more than 40 dB below the strongest one is not seen
     (then the bin is attributed to a stronger line, typically refused as out of band); a genuine line at the sidelobe level of a stronger one more than the main-lobe edge away is not separable from its
     leakage; the located position is an ESTIMATE of the reference sweep. The I/Q route shares the locator (its straddle indicator is the true offset even when the declared bin is a sidelobe of the line).
Status: IMPLEMENTED and VERIFIED against independent oracles (tests/test_ext_b6c_real_sfcw.py, tests/test_ext_b6c_fix.py), NOT formally accepted; Phase B error statements stay DERIVED_CONDITIONAL.

LITERATURE (read-only; nothing copied; build_ext/lit_b/LITERATURE_STATUS.md and build_ext/E8b, E8c notes). SFCW processing by IDFT across the steps, resolution
c / (2 N df), unambiguous range c / (2 df): Richards 4.8, PDF pp. 294-300 (CONFIRMED AS PRINTED / images, as recorded in E8b). Echo phase -4 pi R / lambda and the
slow-time phase chain (range-profile peak -> phase over repetitions -> unwrap -> displacement): Richards 2.98-2.104, PDF p.152-154 and Wang et al. PDF p.3-4 (CONFIRMED, E8c).
The phase law of the profile bin (a)-(d), the taper centroid and the time correction are DERIVED in-project with independent oracles; no source states them for SFCW
(NOT FOUND in the library as recorded by lit_b for the range-Doppler coupling); none was reconstructed from memory as a citation.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import dsp_motion as _mo
from . import dsp_phase as _ph
from . import dsp_record as _rec
from . import dsp_sfcw as _sf
from . import dsp_slowtime as _st
from . import dsp_tone as _tone
from . import dsp_window as _win

__all__ = ["SfcwMotionRefusal", "SfcwDisplacementResult", "SfcwOscillation", "displacement_from_sfcw", "analyze_sfcw_oscillation", "effective_wavelength_sfcw",
           "weight_centroid_step", "bin_phase_law_rad"]            # the pinned PB3 API (test_ext_b3_api); `sweep_average_amplitude_loss` (PB3 fix) is a module attribute outside __all__

LABEL = "SYNTHETIC"
SCOPE = ("PB3 oscillatory target displacement from a digitalized I/Q SFCW record: per-sweep range profile (dsp_sfcw) -> complex amplitude of one range bin -> "
         "slow-time phase over the sweeps -> explicit unwrap -> displacement with the DERIVED effective wavelength of the stepped band (dsp_motion chain) -> "
         "sinusoid fit / spectrum / uncertainty; real record refused; no clutter, no calibration of the chain, no hardware claim")
CENTROID_MODES = ("weights", "measured_taper")
REAL_CENTROID_MODES = ("weights", "declared_taper")      # PB6c: |Re z_k| is not the line amplitude, so 'measured_taper' does not exist for a real record
MAX_MIRROR_RATIO = 1.0e-2                               # POLICY (PB6c): the real route REFUSES a band whose worst-case mirror / direct kernel ratio exceeds 1 % (first-order relative amplitude bias <= 2 rho = 2 %)
PAD_SAMPLES = 2                         # POLICY: samples of the neighbouring time added on each side of a sweep so that the whole settled window of its first and last
#                                         dwell lies inside the per-sweep record (the dsp_sfcw coverage rule); they never enter a dwell of the sweep itself
STRADDLE_PEAK_THRESHOLD_DB = -40.0      # POLICY: peaks of the reference profile considered when locating the target relative to the selected bin
STRADDLE_MAX_PEAKS = 16                 # POLICY (PB6c fix F1): maxima of the reference profile examined (window sidelobes and conjugate lines of a real profile also take slots)
SIDELOBE_FACTOR = 1.25                  # POLICY (PB6c fix F1): a maximum farther than the main-lobe edge from a stronger accepted line and not above SIDELOBE_FACTOR x (line amplitude x the window kernel
#                                         envelope at that distance) is a SIDELOBE of that line, not a line (25 % covers noise / quantization of a single reference sweep)
OUT_OF_BAND_TOL_CELLS = 0.5             # POLICY (PB6c fix F1): the real route REFUSES a dominant line lying more than half a resolution cell outside the declared band (the scope of the mirror bounds)
TAPER_WARN_REL = 1.0e-3                 # POLICY: warn when the relative scale error of ignoring the amplitude taper exceeds 0.1 %
SWEEP_AVERAGE_LOSS_WARN_REL = 1.0e-3    # POLICY: the statement of an oscillation analysis flags a sweep-average amplitude-loss bound above 0.1 %
JITTER_WARN_FRACTION = 1.0e-3          # POLICY: warn when the sweep reference instant (g-weighted mean of the measured sample times) varies by more than 0.1 % of T_step over the record
UNITS = MappingProxyType({
    "z_bin_v": "V (complex amplitude of the selected range bin of every sweep)", "t_s": "s (reference instant of each sweep, see CONVENTIONS['time'])",
    "sweep_interval_s": "s", "wavelength_m": "m", "bin_range_m": "m", "straddle_cells": "resolution cells c / (2 N df)",
    "coupling_bias_max_m": "m", "defocus_edge_phase_rad": "rad", "time_correction_s": "s", "taper_scale_error_rel": "1",
    "displacement_m": "m (R - mean R of the recovered series, > 0 receding)", "frequency_resolution_hz": "Hz", "mean_magnitude_profile_v": "V",
    "sweep_average_sigma_t_s": "s (standard deviation of the sample times of the g weights inside a sweep)",
    "sweep_average_amplitude_loss_nyquist_rel": "1 (relative amplitude loss of a sinusoid at f = 1 / (2 T_sweep), upper bound)",
    "sweep_average_amplitude_loss_rel": "1 (relative amplitude loss of the recovered sinusoid at the fitted f, upper bound)"})
KINDS = MappingProxyType({
    "z_bin_v": "estimate", "t_s": "coordinate", "sweep_interval_s": "parameter", "wavelength_m": "deterministic_value", "bin_range_m": "coordinate",
    "straddle_cells": "estimate", "coupling_bias_max_m": "model_prediction", "defocus_edge_phase_rad": "model_prediction", "time_correction_s": "model_prediction",
    "taper_scale_error_rel": "indicator", "sweep_average_sigma_t_s": "deterministic_value", "sweep_average_amplitude_loss_nyquist_rel": "bound",
    "sweep_average_amplitude_loss_rel": "bound", "displacement": "estimate", "bin_selection": "indicator", "conditions": "indicator", "mean_magnitude_profile_v": "representation",
    "fit": "estimate", "spectrum": "representation", "uncertainty": "model_prediction"})
CONVENTIONS = MappingProxyType({
    "sign": "z_k = a_k exp(-j 4 pi f_k R / c + j theta_c); arg p[m] decreases when R increases; x_hat = -(lambda_eff / 4 pi)(phi_u - mean phi_u); v > 0 receding",
    "wavelength": "lambda_eff = c / (f0 + k_g df): FIXED-bin readout, k_g = centroid of the weights actually used (N/2 for the periodic Hann / Hamming / Blackman, (N-1)/2 "
                  "rectangular; measured_taper: of w |z|); a PEAK-tracking readout would give c / f0 (DERIVED, not used)",
    "time": "t_n = start of sweep n + sum_k g_k (k T_step + mean in-window u_k) / sum g_k (the g-weighted centroid of the MEASURED sample times of the dwell windows) + the "
            "first-order intra-sweep correction df T_step sigma_g^2 / f_w (time_correction=True); sweeps are uniform with interval N T_step + idle",
    "reference": "the mean of the recovered series: absolute range and constants are not recoverable from a phase",
    "echo": "quasi-static: the echo carries R at the reflection instant (delay about R / c, not corrected)",
    "sweeps": "a sweep is used iff all its N dwells are usable (dsp_sfcw selection); incomplete sweeps at the ends are dropped and counted; an incomplete interior sweep "
              "REFUSES ('sweeps'): the slow-time series must be uniform and nothing is filled or interpolated"})
HYPOTHESES = MappingProxyType({
    "unwrap": "every TRUE phase step between consecutive sweeps is < pi (|dR/dt|max T_sweep < lambda_eff / 4); the data cannot prove it, the observed margin is reported",
    "single_bin_target": "one point target (plus static leakage) inside the main lobe of the selected bin; a second line adds a complex constant to the bin (bounded by the "
                         "window sidelobe level x the amplitude ratio) that the small arc of the laboratory case cannot identify",
    "stationary_sweep": "first order in v T_step f_w / df (coupling), quadratic phase corrected to first order (time_correction); |f_D| N T_step < 1/4 (E8b criterion); the "
                        "sweep average of the sinusoid loses the relative amplitude L <= (1/2)(2 pi f sigma_t)^2 (sigma_t = sqrt(sigma_g^2) T_step, DERIVED, reported, NOT corrected; "
                        "independent of x_r, proportional to f^2, not limited by intra_sweep_status)",
    "quasi_static": "echo delay R / c ignored (phase error 2 pi f_m R / c)",
    "taper": "weights w_k (flat |z_k|) unless centroid='measured_taper'; the first-order cumulant centroid",
    "noise": "white Gaussian circular noise of KNOWN per-sample variance, independent samples; dwell mean over n_d samples; NOT_EVALUATED otherwise"})
VALIDITY_NOTE = ("x_hat = -(lambda_eff / 4 pi)(phi_u - mean) of the complex amplitude of ONE range bin over the sweeps; valid under the unwrap, single-bin, stationary-sweep and "
                 "quasi-static hypotheses (see `hypotheses`); the reference is the mean of the series; results are ESTIMATES on a finite, quantized record; laboratory "
                 "values UNKNOWN; every number is an EXAMPLE")


class SfcwMotionRefusal(ValueError):
    """A case dsp_sfcw_motion does not support or an invalid parameter. `parameter` names the offending parameter (refusals of dsp_sfcw / dsp_motion / dsp_phase /
    dsp_slowtime / dsp_record are lifted with their own parameter name)."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


_LOWER = tuple({_sf.SfcwRefusal, _mo.MotionRefusal, _ph.PhaseRefusal, _st.Stage8SlowTimeRefusal, _rec.Stage8Refusal, _win.Stage8WindowRefusal})


def _lift(exc, parameter=None):
    return SfcwMotionRefusal(parameter or getattr(exc, "parameter", "input"), str(exc))


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _num(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise SfcwMotionRefusal(name, f"must be a finite real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise SfcwMotionRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise SfcwMotionRefusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise SfcwMotionRefusal(name, f"must be >= 0, got {x!r}")
    return v


_TRUTH_MODULES = ("fmcwsim.motion_target", "fmcwsim.motion_scene", "fmcwsim.ext_mixer", "fmcwsim.ext_chain", "fmcwsim.ext_if", "fmcwsim.stage3", "fmcwsim.stage4",
                  "fmcwsim.stage5")


def _record(obj, name="record"):
    t = type(obj)
    if t.__module__ in _TRUTH_MODULES or "GroundTruth" in t.__name__ or "Trajectory" in t.__name__:
        raise SfcwMotionRefusal(name, f"{t.__name__} is a simulation-side / ground-truth object and must never reach an estimator (digitalized signals only)")
    if not isinstance(obj, _rec.SampledRecord):
        raise SfcwMotionRefusal(name, f"must be a dsp_record.SampledRecord (ADC / Stage 7 levels, an I/Q pair), got {t.__name__}")
    if not obj.is_iq:
        raise SfcwMotionRefusal("record", "a REAL record carries Re z_k only: its range profile is conjugate-symmetric (a mirror at c/(2 df) - R) and the sign of the "
                                          "step-phase slope, hence of the signed displacement, is lost. REFUSED (an I/Q record is required)")
    return obj


# ---------------------------------------------------------------------------------------------------------------------------- helpers
def _window_weights(window, n):
    if window not in _win.WINDOW_NAMES:
        raise SfcwMotionRefusal("window", f"must be one of {_win.WINDOW_NAMES}, got {window!r}")
    if window == "rectangular":
        return np.ones(n)
    if n < _win.MIN_WINDOW_LENGTH:
        raise SfcwMotionRefusal("window", f"a {window!r} window needs N >= {_win.MIN_WINDOW_LENGTH} steps (N = {n}); use 'rectangular'")
    return np.asarray(_win.make_window(window, n), dtype=float)


def weight_centroid_step(window, n_steps, step_amplitudes=None) -> float:
    """k_g = sum_k k g_k / sum_k g_k with g_k = w_k (the window of `dsp_window`, periodic form: N/2 for hann / hamming / blackman, (N-1)/2 for rectangular) or
    g_k = w_k a_k when `step_amplitudes` (a_k > 0, length N) is given (the first-order amplitude-taper centroid, see the module docstring (c))."""
    n = int(n_steps)
    g = _window_weights(window, n)
    if step_amplitudes is not None:
        a = np.asarray(step_amplitudes, dtype=float)
        if a.shape != (n,) or not np.all(np.isfinite(a)) or not np.all(a > 0.0):
            raise SfcwMotionRefusal("step_amplitudes", f"must be a positive finite array of length N = {n}")
        g = g * a
    return float(np.sum(np.arange(n) * g) / np.sum(g))


def effective_wavelength_sfcw(plan, window="hann", *, weight_centroid=None) -> float:
    """lambda_eff = c / (f0 + k_g df) [m]: the wavelength to declare for the slow-time phase of ONE FIXED bin of the SFCW profile (DERIVED in the module docstring (a);
    d arg p[m] / dR = -4 pi / lambda_eff). k_g = `weight_centroid` or the centroid of the window weights. Independent of the straddle of the target between bins inside the main lobe."""
    if not isinstance(plan, _sf.SfcwPlan):
        raise SfcwMotionRefusal("plan", "must be a dsp_sfcw.SfcwPlan")
    kg = weight_centroid_step(window, plan.n_steps) if weight_centroid is None else _num(weight_centroid, "weight_centroid")
    return float(plan.c_mps / (plan.f0_hz + kg * plan.df_hz))


def bin_phase_law_rad(plan, range_m, bin_index, n_fft, window="hann") -> float:
    """The DERIVED phase of the fixed bin m of a flat-amplitude step vector of a stationary target at `range_m`, up to the chain constant theta_c:
    -4 pi (f0 + k_w df) R / c + 2 pi k_w m / M (module docstring (a); valid while the target is inside the main lobe of the bin). Exposed for validation."""
    if not isinstance(plan, _sf.SfcwPlan):
        raise SfcwMotionRefusal("plan", "must be a dsp_sfcw.SfcwPlan")
    kw = weight_centroid_step(window, plan.n_steps)
    return float(-4.0 * math.pi * (plan.f0_hz + kw * plan.df_hz) * _num(range_m, "range_m") / plan.c_mps + 2.0 * math.pi * kw * int(bin_index) / int(n_fft))


def _slice_record(rec, i0, i1):
    """The sub-record rec[i0:i1] of a SampledRecord for one sweep: samples, instants, validity, codes and saturation flags are cut; the pre-quantization reference `x_ref_v`
    is NOT carried (an estimator never receives it); the warm-up count is re-based on the slice (None stays UNKNOWN); no flag is promoted."""
    n = int(i1 - i0)
    sl = slice(i0, i1)
    nw = rec.input_status.n_warm_up
    st = rec.input_status if nw is None else dataclasses.replace(rec.input_status, n_warm_up=int(min(max(int(nw) - i0, 0), n)))
    cut = lambda mp: MappingProxyType({k: _ro(np.asarray(v)[sl]) for k, v in mp.items()})          # noqa: E731
    return dataclasses.replace(rec, samples=_ro(np.asarray(rec.samples)[sl]), t_s=_ro(np.asarray(rec.t_s)[sl]), N=n, T_obs=n / float(rec.fs),
                               bin_spacing=float(rec.fs) / n, valid=_ro(np.asarray(rec.valid)[sl]), codes=cut(rec.codes), saturated=cut(rec.saturated),
                               x_ref_v=MappingProxyType({}), input_status=st)


def _dwell_mean_u(t, plan_n):
    """Mean dwell-local time u of the samples inside the settled window of every dwell (the dsp_sfcw selection rule, instants only), NaN where a dwell has no sample."""
    T, n = plan_n.t_step_s, plan_n.n_steps
    rel = np.asarray(t, dtype=float) - plan_n.t_origin_s
    jf = np.floor(rel / T)
    u = rel - jf * T
    eps = float(np.finfo(float).eps)
    tol = _sf.BOUNDARY_TOL_EPS * eps * np.maximum(np.abs(t), T)
    ok = (u >= plan_n.settle_s) & (u < T - plan_n.tail_guard_s) & ~((u < tol) | (T - u < tol)) & (jf >= 0) & (jf < n)
    j = jf[ok].astype(np.int64)
    cnt = np.bincount(j, minlength=n).astype(float)
    sm = np.bincount(j, weights=u[ok], minlength=n)
    return np.where(cnt > 0, sm / np.maximum(cnt, 1.0), np.nan)


def sweep_average_amplitude_loss(sigma_t_s, f_hz) -> float:
    """(1/2)(2 pi f sigma_t)^2: the UPPER BOUND of the relative amplitude loss of a sinusoid of frequency f read through a weighted average over the sweep whose sample times have
    the standard deviation sigma_t (module docstring, 'AMPLITUDE LOSS OF THE SWEEP AVERAGE'; DERIVED from 1 - cos x <= x^2 / 2, symmetric weights; first order in the phase of the
    bin). Meaningful for 2 pi f sigma_t << 1; independent of the amplitude of the oscillation."""
    return 0.5 * (2.0 * math.pi * _num(f_hz, "f_hz", nonneg=True) * _num(sigma_t_s, "sigma_t_s", nonneg=True)) ** 2


def _dominant_line_offset(peaks, weights, n_fft, bin_index, edge_cells):
    """Offset (padded bins, circular, signed) from the selected bin to the line that DOMINATES the bin value, or None (PB6c fix F1; replaces the 'nearest refined maximum', which
    picks a window SIDELOBE of a line a few cells away). `peaks` = refined maxima of the reference-sweep profile. (1) Lines: the maxima are visited from the strongest; one farther than
    `edge_cells` (the main-lobe edge) from an already accepted line and not above SIDELOBE_FACTOR x (that line's amplitude x the envelope of the window kernel |K| within +-0.5 cell of the
    distance) is a SIDELOBE of it and is discarded (POLICY factor; a genuine line at the sidelobe level of a stronger one is not separable from its leakage). (2) The dominant line is the
    one with the largest contribution A_j |K(x_j - m)| to the bin m (A_j = refined amplitude, K the window kernel of the profile weights, the same function as `mirror_ratio`): a
    strong line far away contributes its far sidelobe, which is below that of a weaker line on the bin. MODEL (single reference sweep, point lines); no ground truth is used."""
    w = np.asarray(weights, dtype=float)
    n, m_fft = w.size, int(n_fft)

    def circ(a):
        return (a + m_fft / 2.0) % m_fft - m_fft / 2.0

    lines = []
    for p in sorted(peaks, key=lambda q: -q.amplitude_v):
        side = False
        for q in lines:
            d_cells = abs(circ(p.refined_bin - q.refined_bin)) * n / m_fft
            if d_cells > edge_cells:
                env = float(np.max(_mirror_kernel_mag(w, (d_cells + np.linspace(-0.5, 0.5, 21)) * m_fft / n, m_fft)))
                if p.amplitude_v <= SIDELOBE_FACTOR * q.amplitude_v * env:
                    side = True
                    break
        if not side:
            lines.append(p)
    if not lines:
        return None
    offs = [circ(q.refined_bin - bin_index) for q in lines]
    contrib = [q.amplitude_v * float(_mirror_kernel_mag(w, [o], m_fft)[0]) for q, o in zip(lines, offs)]
    return float(offs[int(np.argmax(contrib))])


def _intra_status(bias_m, cell_m, ddr, defocus_rad) -> str:
    """SMALL iff the three E8b criteria hold: coupling bias < 0.1 cell, |f_D| N T_step < 1/4, edge defocus < 1 rad (else LARGE). Under the plan geometry the first criterion
    implies the other two (bias / cell = ddr f_w / f_c, defocus = (pi / 2) ddr N df / f_c: DERIVED, tested), which are kept as independent guards."""
    return "SMALL" if (bias_m < 0.1 * cell_m and ddr < 0.25 and defocus_rad < 1.0) else "LARGE"


# ------------------------------------------------------------------------------------------------------------------------------ result
@dataclass(frozen=True, eq=False)
class SfcwDisplacementResult:
    """Signed displacement x_hat(t) [m] of a target recovered from the per-sweep complex amplitude of ONE range bin of the SFCW profile (see the module docstring).
    displacement: the `dsp_motion.DisplacementResult` of the slow-time chain (explicit unwrap with its report: `unwrap.n_corrections`, `step_margin_rad` = pi - max|step|,
    DC policy, noise model, ...). Sweeps: sweep_numbers (absolute n of every used sweep), t_s (reference instants), sweep_interval_s = N T_step + idle_s,
    n_sweeps_attempted / used / dropped_leading / dropped_trailing, unwrap_n_corrections, unwrap_margin_rad. Bin: bin_index, bin_range_m, bin_selection (how it was
    chosen from the data or declared), mean_magnitude_profile_v (sweep-averaged |profile|, the selection evidence), n_fft, window, z_bin_v (complex bin series),
    selected_is_local_maximum, near_dc_guard. Wavelength: wavelength_m = c / (f0 + k_g df), weight_centroid_step k_g, weight_centroid_mode, band_centre_hz = f0 + (N-1) df / 2
    (NOT the phase reference), phase_reference_hz = f_w (fixed bin) and peak_tracking_reference_hz = f0, taper_centroid_shift_steps (k from the mean |z_k| minus k_w) and
    taper_scale_error_rel = df (shift) / f_w (the scale error of ignoring the taper). Straddle: straddle_cells (refined peak minus bin, reference sweep, ESTIMATE; NaN when not
    found), straddle_status WITHIN_MAINLOBE / OUTSIDE_MAINLOBE / NOT_EVALUATED against mainlobe_edge_cells. Intra-sweep motion: peak_speed_estimate_mps (from the recovered
    series), coupling_bias_max_m = |v| T_step f_w / df (E8b), coupling_bias_over_cell, doppler_distortion_ratio |f_D| N T_step (< 1/4 criterion, `velocity_limit_mps`),
    defocus_edge_phase_rad, intra_sweep_status SMALL / LARGE, time_correction_s (dt, applied iff time_correction), time_correction_offbin_loss_max, sigma_g2_steps2, sweep_average_sigma_t_s
    (sqrt(sigma_g2) T_step), sweep_average_amplitude_loss_nyquist_rel (upper bound of the relative amplitude loss of the sweep average at f = 1 / (2 T_sweep), the highest resolvable
    frequency) and the method `sweep_average_amplitude_loss_rel(f_hz)` (the same bound at any f; NOT corrected).
    Range migration: excursion_pp_m, excursion_over_cell, migration_status. dwell_samples_min / max, selection_counts, settle_s, tau_max_s, dwell_time_mismatch_s (largest
    |mean in-window u - window centre| of the reference sweep). conditions (tuple of statements), warnings, input_status / input_certified of the SOURCE record (never
    promoted). SYNTHETIC."""
    displacement: object
    plan: object
    window: str
    n_fft: int
    sweep_numbers: np.ndarray
    t_s: np.ndarray
    sweep_interval_s: float
    idle_s: float
    n_sweeps_attempted: int
    n_sweeps_used: int
    n_sweeps_dropped_leading: int
    n_sweeps_dropped_trailing: int
    unwrap_n_corrections: int
    unwrap_margin_rad: float
    bin_index: int
    bin_range_m: float
    bin_selection: str
    mean_magnitude_profile_v: np.ndarray
    z_bin_v: np.ndarray
    selected_is_local_maximum: bool
    near_dc_guard: bool
    wavelength_m: float
    weight_centroid_step: float
    weight_centroid_mode: str
    band_centre_hz: float
    phase_reference_hz: float
    peak_tracking_reference_hz: float
    taper_centroid_shift_steps: float
    taper_scale_error_rel: float
    straddle_cells: float
    straddle_status: str
    mainlobe_edge_cells: float
    peak_speed_estimate_mps: float
    coupling_bias_max_m: float
    coupling_bias_over_cell: float
    doppler_distortion_ratio: float
    velocity_limit_mps: float
    defocus_edge_phase_rad: float
    intra_sweep_status: str
    time_correction_s: float
    time_correction_applied: bool
    time_correction_offbin_loss_max: float
    sigma_g2_steps2: float
    excursion_pp_m: float
    excursion_over_cell: float
    migration_status: str
    dwell_samples_min: int
    dwell_samples_max: int
    selection_counts: MappingProxyType
    settle_s: float
    tau_max_s: float
    dwell_time_mismatch_s: float
    resolution_cell_m: float
    unambiguous_range_m: float
    t_obs_s: float
    conditions: tuple
    input_status: object
    input_certified: bool
    warnings: tuple
    sweep_average_sigma_t_s: float
    sweep_average_amplitude_loss_nyquist_rel: float
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    hypotheses: MappingProxyType = HYPOTHESES

    @property
    def displacement_m(self) -> np.ndarray:
        return self.displacement.displacement_m

    def sweep_average_amplitude_loss_rel(self, f_hz) -> float:
        """Upper bound (1/2)(2 pi f sigma_t)^2 of the relative amplitude loss of an oscillation of frequency f_hz in the recovered series (module docstring)."""
        return sweep_average_amplitude_loss(self.sweep_average_sigma_t_s, f_hz)


# --------------------------------------------------------------------------------------------------------------------------- estimator
def _select_bin(mean_mag, plan, n_fft, bin_index, range_m, search_range_m):
    n = mean_mag.size
    spacing = plan.c_mps / (2.0 * n_fft * plan.df_hz)
    if bin_index is not None and range_m is not None:
        raise SfcwMotionRefusal("bin_index", "declare at most one of bin_index and range_m")
    if bin_index is not None:
        if isinstance(bin_index, bool) or not isinstance(bin_index, (int, np.integer)) or not 0 <= int(bin_index) < n:
            raise SfcwMotionRefusal("bin_index", f"must be an integer in [0, {n - 1}], got {bin_index!r}")
        m = int(bin_index)
        return m, f"DECLARED bin_index = {m} (range {m * spacing:.6g} m)"
    if range_m is not None:
        r = _num(range_m, "range_m", nonneg=True)
        if r >= plan.unambiguous_range_m:
            raise SfcwMotionRefusal("range_m", f"{r:g} m >= c/(2 df) = {plan.unambiguous_range_m:g} m (the profile is periodic)")
        m = int(round(r / spacing)) % n
        return m, f"DECLARED range_m = {r:.6g} m -> nearest grid bin {m} (range {m * spacing:.6g} m)"
    lo, hi = (0.0, plan.max_range_m) if search_range_m is None else (_num(search_range_m[0], "search_range_m", nonneg=True), _num(search_range_m[1], "search_range_m", positive=True))
    if not lo < hi:
        raise SfcwMotionRefusal("search_range_m", f"need 0 <= lo < hi, got ({lo!r}, {hi!r})")
    rr = spacing * np.arange(n)
    ok = (rr > lo) & (rr <= hi) if lo == 0.0 else (rr >= lo) & (rr <= hi)
    ok &= np.arange(n) >= 1
    if not np.any(ok):
        raise SfcwMotionRefusal("search_range_m", f"no profile bin in the search interval ({lo:g}, {hi:g}] m")
    idx = np.flatnonzero(ok)
    m = int(idx[int(np.argmax(mean_mag[idx]))])
    return m, (f"strongest bin of the sweep-averaged |profile| in ({lo:g}, {hi:g}] m: bin {m} (range {m * spacing:.6g} m, mean |p| {mean_mag[m]:.6g} V); "
               "chosen from the digitalized data")


def _displacement_impl(rec, plan, *, window, n_fft, bin_index, range_m, search_range_m, idle_s, centroid, time_correction, dc, dc_method, min_arc_rad,
                       min_radius_over_noise, strict_dc, on_ambiguous, min_margin_fraction, declared_max_speed_mps, noise_variance_v2, real=None, step_amplitudes=None):
    """Oscillatory displacement from a digitalized I/Q SFCW record (see the module docstring). Per sweep n (start = t_origin + n (N T_step + idle_s)): the sub-record of the
    sweep (plus PAD_SAMPLES samples of the neighbouring time, so that the settled windows of the first and last dwell are covered) -> `dsp_sfcw.range_profile` (dwell
    selection, step vector, windowed IDFT, zero padded to n_fft >= N; NOT re-implemented) -> the complex value of ONE range bin: the strongest bin of the sweep-averaged
    |profile| inside `search_range_m` (default (0, plan.max_range_m], bin 0 excluded) chosen from the data and reported, or a DECLARED `bin_index` / `range_m`. The series over
    the sweeps (uniform interval N T_step + idle_s; incomplete sweeps at the ends are dropped and counted, an incomplete interior sweep REFUSES, nothing is filled) goes to the
    `dsp_motion.displacement_from_slow_time` chain with lambda_eff = c / (f0 + k_g df): explicit unwrap (count and margin reported), DC policy (dc='fit' is REFUSED for the small
    arc of the laboratory case; dc='none' is a HYPOTHESIS; a complex number is a calibrated offset), displacement, noise model. centroid 'weights' (default) or 'measured_taper'
    (module docstring (c)); time_correction applies the first-order intra-sweep time shift (d). noise_variance_v2 = per-sample TOTAL complex variance of the ADC samples (I + Q,
    V^2), mapped to the bin value as v sum(w^2) / (n_d sum(w)^2) (independent samples, dwell mean over n_d; with unequal counts n_d = the MINIMUM samples per dwell over the first, the
    middle and the last sweep: the largest variance, conservative); without it the record's Stage 7.3 information is used when VALID,
    else NOT_EVALUATED. REFUSED, naming the parameter: a real record ('record'), a non-SampledRecord or a ground-truth object ('record'), a plan that is not an SfcwPlan ('plan'),
    window / centroid / idle_s / bin selection / dc arguments, no complete sweep or fewer than 8 ('sweeps'), a gap in the interior sweeps ('sweeps'). Consumes only the digitalized
    record: the estimate is bit-identical for any ground truth. Several periods of the oscillation are needed to fit it (see `analyze_sfcw_oscillation`)."""
    if not isinstance(plan, _sf.SfcwPlan):
        raise SfcwMotionRefusal("plan", "must be a dsp_sfcw.SfcwPlan (the declared design of the waveform)")
    idle = _num(idle_s, "idle_s", nonneg=True)
    modes = CENTROID_MODES if real is None else REAL_CENTROID_MODES
    if centroid not in modes:
        raise SfcwMotionRefusal("centroid", f"must be one of {modes}, got {centroid!r}")
    iq_policy = "require_iq" if real is None else "real_mirror"
    if not isinstance(time_correction, bool):
        raise SfcwMotionRefusal("time_correction", "must be a bool")
    N, T = plan.n_steps, plan.t_step_s
    M = N if n_fft is None else n_fft
    if isinstance(M, bool) or not isinstance(M, (int, np.integer)) or int(M) < N:
        raise SfcwMotionRefusal("n_fft", f"must be an integer >= N = {N}, got {n_fft!r}")
    M = int(M)
    w_full = _window_weights(window, N)
    t = np.asarray(rec.t_s, dtype=float)
    fs = float(rec.fs)
    period = N * T + idle
    sweep_len = N * T
    origin = plan.t_origin_s
    n_first = int(math.floor((t[0] - origin) / period))
    n_last = int(math.floor((t[-1] - origin) / period))
    pad = PAD_SAMPLES / fs
    profiles, zsteps, ubar, nums, reasons = [], [], [], [], {}
    rep_profiles = {}
    state = []                                   # per attempted sweep: used True / False
    for n in range(n_first, n_last + 1):
        start = origin + n * period
        i0 = int(np.searchsorted(t, start - pad, side="left"))
        i1 = int(np.searchsorted(t, start + sweep_len + pad, side="left"))
        if i1 - i0 < 2:
            state.append(False)
            reasons.setdefault("no_samples", []).append(n)
            continue
        sub = _slice_record(rec, i0, i1)
        plan_n = dataclasses.replace(plan, t_origin_s=start)
        try:
            prof = _sf.range_profile(sub, plan_n, window=window, n_fft=M, combine="sweep_index", sweep_index=0, allow_gapped=False, iq_policy=iq_policy)
        except _sf.SfcwRefusal as exc:
            if exc.parameter in ("steps", "sweep_index"):
                state.append(False)
                reasons.setdefault(exc.parameter, []).append(n)
                continue
            raise _lift(exc) from exc
        except _LOWER as exc:
            raise _lift(exc) from exc
        state.append(True)
        profiles.append(np.asarray(prof.profile))
        zsteps.append(np.asarray(prof.step_vector.z))
        ubar.append(_dwell_mean_u(sub.t_s, plan_n))
        nums.append(n)
        rep_profiles[n] = prof
    used = np.array(state, dtype=bool)
    if not used.any():
        raise SfcwMotionRefusal("sweeps", f"no complete sweep in the record (every one of the {used.size} attempted sweeps has an unusable dwell: {dict((k, len(v)) for k, v in reasons.items())}); "
                                          "the record is too short, the dwells are excluded (warm-up / partial / saturated / too few samples) or the plan does not match the record")
    first_ok = int(np.flatnonzero(used)[0])
    last_ok = int(np.flatnonzero(used)[-1])
    if not used[first_ok:last_ok + 1].all():
        bad = [n_first + i for i in range(first_ok, last_ok + 1) if not used[i]]
        raise SfcwMotionRefusal("sweeps", f"{len(bad)} incomplete sweep(s) INSIDE the record (first: sweep {bad[0]}; reasons {dict((k, len(v)) for k, v in reasons.items())}): the slow-time "
                                          "series would not be uniform and nothing is filled or interpolated; exclude the corrupted part of the record explicitly")
    ns = len(nums)
    if ns < 8:
        raise SfcwMotionRefusal("sweeps", f"only {ns} complete sweeps (< 8): too few for any oscillation inference")
    drop_lead, drop_trail = first_ok, used.size - 1 - last_ok
    P = np.array(profiles)
    Z = np.array(zsteps)
    U = np.array(ubar)
    mean_mag = np.mean(np.abs(P), axis=0)
    m_sel, how = _select_bin(mean_mag, plan, M, bin_index, range_m, search_range_m if real is None else real["band"])
    spacing = plan.c_mps / (2.0 * M * plan.df_hz)
    if real is not None and not real["band"][0] - 1e-9 * spacing <= m_sel * spacing <= real["band"][1] + 1e-9 * spacing:
        raise SfcwMotionRefusal("bin_index" if bin_index is not None else "range_m",
                                f"the declared bin / range ({m_sel * spacing:.6g} m) lies outside the declared positive range band {real['band']}: the band is the declaration that "
                                "fixes the sign (a real record cannot tell a target from its mirror)")
    cell = plan.resolution_cell_m
    ref_n = nums[ns // 2]
    ref = rep_profiles[ref_n]
    weights = np.asarray(ref.weights, dtype=float)
    if not np.array_equal(weights, w_full):
        raise SfcwMotionRefusal("window", "internal inconsistency: the profile weights differ from the window weights (a gapped aperture is not accepted)")
    sw = float(np.sum(weights))
    kw = float(np.sum(np.arange(N) * weights) / sw)
    a_mean = np.mean(np.abs(Z), axis=0)
    g_taper = weights * a_mean
    k_meas = float(np.sum(np.arange(N) * g_taper) / np.sum(g_taper)) if np.all(a_mean > 0.0) else math.nan
    if real is not None:
        k_meas = math.nan                          # |Re z_k| = a_k |cos alpha_k|: the mean |y_k| is NOT the amplitude of the line, the taper cannot be measured from a real record
    shift = k_meas - kw
    if centroid == "declared_taper":
        kg = weight_centroid_step(window, N, step_amplitudes)
        g = weights * np.asarray(step_amplitudes, dtype=float)
    elif centroid == "measured_taper":
        if not math.isfinite(k_meas):
            raise SfcwMotionRefusal("centroid", "the mean |z_k| has a zero step: the measured taper centroid is undefined")
        g, kg = g_taper, k_meas
    else:
        g, kg = weights, kw
    f_w = plan.f0_hz + kg * plan.df_hz
    lam = plan.c_mps / f_w
    scale_err = plan.df_hz * shift / (plan.f0_hz + kw * plan.df_hz) if math.isfinite(shift) else math.nan
    # reference instants: g-weighted centroid of the measured mean sample times
    kk = np.arange(N)
    ok_u = np.all(np.isfinite(U), axis=1)
    if not np.all(ok_u):
        raise SfcwMotionRefusal("sweeps", "a used sweep has a dwell without a sample inside the settled window (internal inconsistency)")
    t_local = kk[None, :] * T + U
    t_c0 = float(np.sum(g * t_local[0]) / np.sum(g))
    starts = origin + np.asarray(nums, dtype=float) * period
    t_axis = starts[0] + t_c0 + (np.arange(ns) * period)               # uniform by construction; the per-sweep jitter of the sample grid is below
    jitter = np.array([float(np.sum(g * t_local[i]) / np.sum(g)) - t_c0 for i in range(ns)])
    sigma_g2 = float(np.sum(g * (kk - kg) ** 2) / np.sum(g))
    dt_corr = plan.df_hz * T * sigma_g2 / f_w
    sigma_t = math.sqrt(sigma_g2) * T
    loss_ny = sweep_average_amplitude_loss(sigma_t, 0.5 / period)
    off_loss = float(_mo._offbin_time_correction_loss(g, kg, M))
    t_corr = t_axis + (dt_corr if time_correction else 0.0)
    z_bin = P[:, m_sel]
    mid = int(np.argmin(np.abs(np.asarray(nums) - ref_n)))
    # noise variance of the bin value
    n_dmin = min(int(rep_profiles[k].step_vector.selection.samples_per_dwell_min) for k in (nums[0], ref_n, nums[-1]))
    n_dmax = max(int(rep_profiles[k].step_vector.selection.samples_per_dwell_max) for k in (nums[0], ref_n, nums[-1]))
    nv_bin, nv_note = None, ""
    if noise_variance_v2 is not None:
        v = _num(noise_variance_v2, "noise_variance_v2", positive=True)
        nv_bin, nv_note = float(_st.range_bin_noise_variance(v / max(n_dmin, 1), weights, N)), "declared per-sample variance"
    else:
        nv = _tone.effective_noise_variance(rec)
        if nv.status == "EVALUATED":
            nv_bin, nv_note = float(_st.range_bin_noise_variance(nv.variance_v2 / max(n_dmin, 1), weights, N)), "Stage 7.3 information of the record"
    series = _st.slow_time_series_from_array(z_bin, period, source="SFCW range-profile bin over the sweeps (dsp_sfcw_motion)")
    try:
        disp = _mo.displacement_from_slow_time(series, wavelength_m=lam, time_s=t_corr, dc=dc, dc_method=dc_method, min_arc_rad=min_arc_rad,
                                               min_radius_over_noise=min_radius_over_noise, strict_dc=strict_dc, on_ambiguous=on_ambiguous,
                                               min_margin_fraction=min_margin_fraction, declared_max_speed_mps=declared_max_speed_mps,
                                               noise_variance_v2=nv_bin)
    except _LOWER as exc:
        raise _lift(exc) from exc
    x = np.asarray(disp.displacement_m)
    vpk = float(disp.peak_speed_estimate_mps)
    bias = abs(_sf.range_doppler_coupling_bias_m(vpk, plan, centroid_step=kg))
    ddr = float(_sf.doppler_distortion_ratio(vpk, plan))
    defocus = float(_sf.defocus_edge_phase_rad(vpk, plan))
    intra = _intra_status(bias, cell, ddr, defocus)
    exc_pp = float(np.max(x) - np.min(x))
    migr = "MIGRATES" if exc_pp > cell else "WITHIN_CELL"
    # straddle of the line relative to the selected bin (reference sweep)
    edge = float(_win.mainlobe_edge_bins(weights))
    strad, sst = math.nan, "NOT_EVALUATED"
    x_hat_bin = math.nan
    try:
        pk = _sf.profile_peaks(ref, threshold_db=STRADDLE_PEAK_THRESHOLD_DB, max_peaks=STRADDLE_MAX_PEAKS, refine=True)
        best = _dominant_line_offset(pk, weights, M, m_sel, edge)
        if best is not None:
            x_hat_bin = float(m_sel + best)
            strad = float(best * N / M)
            sst = "WITHIN_MAINLOBE" if abs(strad) < edge else "OUTSIDE_MAINLOBE"
    except _LOWER:
        pass
    # reference-sweep window mismatch
    cw = 0.5 * (plan.settle_s + T - plan.tail_guard_s)
    mism = float(np.max(np.abs(U[mid] - cw)))
    sel0 = rep_profiles[ref_n].step_vector.selection
    sel_counts = MappingProxyType(dict(sel0.counts))
    near_dc = bool(m_sel * N / M < edge)
    loc_max = bool(mean_mag[m_sel] >= mean_mag[(m_sel - 1) % M] and mean_mag[m_sel] >= mean_mag[(m_sel + 1) % M])
    t_obs = ns * period
    warns = list(disp.warnings)
    if sst == "OUTSIDE_MAINLOBE":
        warns.append(f"the line of the reference sweep is {strad:+.3g} cells from the selected bin, outside the main lobe edge ({edge:g} cells): the symmetric-kernel phase law "
                     "does not hold there (K < 0 flips the phase by pi); choose the bin of the line (bin_index / range_m)")
    if near_dc:
        warns.append(f"the selected bin lies within the DC main lobe ({edge:g} cells): a static offset or leakage is indistinguishable from the line")
    if not loc_max:
        warns.append("the selected bin is not a local maximum of the sweep-averaged |profile|")
    if intra == "LARGE":
        warns.append(f"intra-sweep motion is LARGE: coupling bias {bias:.3g} m ({bias / cell:.3g} cells), |f_D| N T_step = {ddr:.3g} (< 0.25 needed), edge defocus {defocus:.3g} rad: "
                     "the stationary-sweep model and the first-order time correction are not valid; shorten the sweep or the dwell")
    if migr == "MIGRATES":
        warns.append(f"the recovered excursion {exc_pp:.3g} m exceeds the range cell {cell:.3g} m: the target leaves the selected bin (range migration)")
    if math.isfinite(scale_err) and abs(scale_err) > TAPER_WARN_REL and centroid == "weights":
        warns.append(f"amplitude taper across the band: the weight centroid is shifted by {shift:+.3g} steps (measured from the mean |z_k|) => relative scale error "
                     f"{scale_err:+.3g} of the displacement if ignored (centroid='measured_taper' corrects it to first order)")
    if time_correction and off_loss > _mo.OFFBIN_LOSS_WARN:
        warns.append(f"time correction exact only with the line on the selected bin: up to {off_loss:.3g} of {dt_corr:.6g} s is lost at half a grid step (n_fft = {M})")
    if jitter.size and float(np.max(np.abs(jitter))) > JITTER_WARN_FRACTION * T:
        warns.append(f"the sweep reference instant varies by up to {float(np.max(np.abs(jitter))):.3g} s over the record (sample grid not periodic in the sweep); the "
                     "uniform axis uses the first sweep's offset (error stated, not corrected)")
    if nv_bin is None:
        warns.append("noise variance unknown: the CRB-type values are NOT_EVALUATED unless noise_std_m is declared in the fit")
    warns = tuple(dict.fromkeys(warns))
    vlim_sw = lam / (4.0 * period)
    conds = (f"T_obs = {t_obs:.6g} s over {ns} sweeps of {period:.6g} s (N T_step = {sweep_len:.6g} s + idle {idle:g} s): the oscillation needs >= {_mo.PERIODS_MIN:g} periods "
             f"({_mo.PERIODS_RECOMMENDED:g} recommended); frequency resolution 1/T_obs = {1.0 / t_obs:.6g} Hz; sweep rate {1.0 / period:.6g} Hz > 2 f_m",
             f"unwrap valid iff every TRUE phase step between sweeps is < pi: |dR/dt|max T_sweep < lambda_eff / 4, i.e. |v|max < {vlim_sw:.6g} m/s with lambda_eff = {lam:.6g} m "
             f"(observed max step {disp.max_step_rad:.6g} rad, margin {disp.step_margin_rad:.6g} rad, {disp.unwrap.n_corrections} 2 pi correction(s); the data cannot prove it)",
             f"effective wavelength lambda_eff = c / (f0 + k_g df) = c / {f_w:.9g} Hz with k_g = {kg:.6g} ({centroid}); band centre f0 + (N-1) df / 2 = {plan.f_centre_hz:.9g} Hz is "
             f"NOT the phase reference; a peak-tracking readout would give c / f0",
             f"intra-sweep motion at the estimated peak speed {vpk:.3g} m/s: coupling bias {bias:.3g} m = {bias / cell:.3g} cell (E8b), |f_D| N T_step = {ddr:.3g} (limit 0.25, "
             f"|v| < {plan.velocity_limit_mps:.4g} m/s), edge defocus {defocus:.3g} rad ({intra}); time correction {dt_corr:.3g} s ({'applied' if time_correction else 'NOT applied'}); the sweep average "
             f"(sigma_t = {sigma_t:.4g} s) lowers the recovered amplitude by L <= (1/2)(2 pi f sigma_t)^2 = {loss_ny:.3g} at f = 1/(2 T_sweep) (L = {sweep_average_amplitude_loss(sigma_t, 1.0):.3g} f^2 "
             "with f in Hz, independent of x_r, NOT corrected)",
             f"the target inside ONE range bin main lobe: straddle {strad:+.3g} cells vs edge {edge:g} ({sst}); recovered excursion {exc_pp:.3g} m vs cell {cell:.3g} m ({migr}); "
             f"cell c/(2 N df) = {cell:.6g} m, bin spacing {spacing:.6g} m (zero padding does not improve resolution), unambiguous range {plan.unambiguous_range_m:.6g} m",
             f"settled dwell windows: settle_s = {plan.settle_s:g} s >= tau_max = {plan.tau_max_s:g} s (2 R_max/c + delays + any filter settling, declared; REFUSED by the plan otherwise); "
             f"{n_dmin}-{n_dmax} sample(s) per dwell; {drop_lead} leading / {drop_trail} trailing incomplete sweep(s) dropped, none filled",
             ("a REAL record is REFUSED ('record'); the static complex component of the bin (second line leakage, offset) is a complex constant that the small arc of the "
              "laboratory case cannot identify: dc='fit' is REFUSED there, dc='none' is a HYPOTHESIS, a declared complex offset is a calibration") if real is None else
             ("REAL record (PB6c route): the bin is (D + mirror) / 2 of the conjugate pair; the sign of the displacement is the DECLARATION of the positive range band; the static complex "
              "component of the bin is a complex constant that the small arc of the laboratory case cannot identify (dc='fit' REFUSED there, dc='none' a HYPOTHESIS)"))
    base = SfcwDisplacementResult(
        disp, plan, window, M, _ro(np.asarray(nums, dtype=np.int64)), _ro(t_corr), float(period), float(idle), int(used.size), int(ns), int(drop_lead), int(drop_trail),
        int(disp.unwrap.n_corrections), float(disp.step_margin_rad), int(m_sel), float(m_sel * spacing), how, _ro(mean_mag), _ro(z_bin), loc_max, near_dc, float(lam), float(kg),
        centroid, float(plan.f_centre_hz), float(f_w), float(plan.f0_hz), float(shift), float(scale_err), strad, sst, edge, vpk, float(bias), float(bias / cell), ddr,
        float(plan.velocity_limit_mps), defocus, intra, float(dt_corr), bool(time_correction), off_loss, sigma_g2, exc_pp, float(exc_pp / cell), migr, n_dmin, n_dmax, sel_counts,
        float(plan.settle_s), float(plan.tau_max_s), mism, float(cell), float(plan.unambiguous_range_m), float(t_obs), conds, rec.input_status, bool(rec.input_certified), warns, float(sigma_t), float(loss_ny))
    if real is None:
        return base
    return _real_result(base, weights, plan, M, m_sel, x_hat_bin, real, centroid)


def displacement_from_sfcw(record, plan, *, window="hann", n_fft=None, bin_index=None, range_m=None, search_range_m=None, idle_s=0.0, centroid="weights",
                           time_correction=True, dc="fit", dc_method="circle_geometric", min_arc_rad=_ph.MIN_ARC_RAD,
                           min_radius_over_noise=_ph.MIN_RADIUS_OVER_NOISE, strict_dc=True, on_ambiguous="refuse", min_margin_fraction=_ph.EDGE_FRACTION,
                           declared_max_speed_mps=None, noise_variance_v2=None) -> SfcwDisplacementResult:
    rec = _record(record, "record")
    return _displacement_impl(rec, plan, window=window, n_fft=n_fft, bin_index=bin_index, range_m=range_m, search_range_m=search_range_m, idle_s=idle_s, centroid=centroid,
                              time_correction=time_correction, dc=dc, dc_method=dc_method, min_arc_rad=min_arc_rad, min_radius_over_noise=min_radius_over_noise,
                              strict_dc=strict_dc, on_ambiguous=on_ambiguous, min_margin_fraction=min_margin_fraction, declared_max_speed_mps=declared_max_speed_mps,
                              noise_variance_v2=noise_variance_v2)


displacement_from_sfcw.__doc__ = _displacement_impl.__doc__


# ======================================================================================================================== PB6c: REAL record
# The real-record route. DERIVATION (module docstring, 'REAL RECORD ROUTE'); oracles in tests/test_ext_b6c_*.py.
def _mirror_kernel_mag(weights, x_bins, n_fft):
    """|sum_k w_k exp(j 2 pi k x / M)| / sum w for x in padded bins: the magnitude of the (symmetric-weight) kernel K(x) of the module docstring (periodic in x with period M)."""
    k = np.arange(weights.size)
    x = np.atleast_1d(np.asarray(x_bins, dtype=float))
    return np.abs(np.exp(2j * math.pi * np.outer(x, k) / float(n_fft)) @ weights) / float(np.sum(weights))


def mirror_ratio(weights, plan, n_fft, bin_index, range_m) -> np.ndarray:
    """rho(R) = |K(x + m)| / |K(x - m)| with x = 2 M df R / c (the target position on the padded grid, bins) and m the selected bin: the amplitude of the MIRROR component of a real
    SFCW profile bin relative to the direct one (DERIVED, module docstring (R2); flat |z_k|). `weights` are the N weights of the profile. inf where the direct kernel vanishes."""
    w = np.asarray(weights, dtype=float)
    x = 2.0 * int(n_fft) * plan.df_hz * np.atleast_1d(np.asarray(range_m, dtype=float)) / plan.c_mps
    d = _mirror_kernel_mag(w, x - int(bin_index), n_fft)
    m = _mirror_kernel_mag(w, x + int(bin_index), n_fft)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0.0, m / d, np.inf)


def _record_real(obj, name="record"):
    t = type(obj)
    if t.__module__ in _TRUTH_MODULES or "GroundTruth" in t.__name__ or "Trajectory" in t.__name__:
        raise SfcwMotionRefusal(name, f"{t.__name__} is a simulation-side / ground-truth object and must never reach an estimator (digitalized signals only)")
    if not isinstance(obj, _rec.SampledRecord):
        raise SfcwMotionRefusal(name, f"must be a dsp_record.SampledRecord (ADC / Stage 7 levels, one real channel), got {t.__name__}")
    if obj.is_iq:
        raise SfcwMotionRefusal("record", "an I/Q record has a one-sided profile and needs no declared range: use displacement_from_sfcw (the real route would discard Q)")
    return obj


REAL_UNITS = MappingProxyType({
    "band_m": "m (declared positive range band [R_lo, R_hi])", "mirror_s_min_distance_cells": "resolution cells (min over the band of the distance of R + R_bin to 0 and to c/(2 df))",
    "mirror_ratio_band_max": "1 (max over the target positions within half a cell of the bin of |K(x + m)| / |K(x - m)|)", "mirror_ratio_at_estimate": "1 (same ratio at the refined peak of the reference sweep)",
    "mirror_phase_bound_rad": "rad (arcsin of the band maximum: bound of the phase error of the bin)", "mirror_displacement_bound_m": "m (peak-to-peak bound of the series error from the mirror)",
    "mirror_amplitude_bias_bound_rel": "1 (first-order bound 2 rho of the relative amplitude error of the fundamental)", "max_mirror_ratio": "1",
    "dominant_line_range_m": "m (refined position of the line that dominates the selected bin in the reference sweep; NaN = NOT_EVALUATED)",
    "dominant_line_band_margin_m": "m (min(R_line - R_lo, R_hi - R_line): > 0 inside the declared band, < 0 outside)"})
REAL_KINDS = MappingProxyType({
    "band_m": "parameter", "mirror_s_min_distance_cells": "indicator", "mirror_ratio_band_max": "bound", "mirror_ratio_at_estimate": "estimate", "mirror_phase_bound_rad": "bound",
    "mirror_displacement_bound_m": "bound", "mirror_amplitude_bias_bound_rel": "bound", "max_mirror_ratio": "parameter",
    "dominant_line_range_m": "estimate", "dominant_line_band_margin_m": "estimate"})
VALIDITY_NOTE_REAL = ("x_hat = -(lambda_eff / 4 pi)(phi_u - mean) of the complex amplitude of ONE range bin of a REAL record, over the sweeps: the sign is the DECLARATION of the positive range band "
                      "(a real record cannot tell a target at R from one at c/(2 df) - R); valid under the unwrap, single-bin, stationary-sweep and quasi-static hypotheses of the I/Q route AND the "
                      "mirror hypothesis (the conjugate image is outside the main lobe of the bin; its cost is reported as a DERIVED bound); results are ESTIMATES on a finite, quantized "
                      "record; laboratory values UNKNOWN; every number is an EXAMPLE")
HYPOTHESES_REAL = MappingProxyType({**HYPOTHESES, "declared_band": "the target lies in the DECLARED band [R_lo, R_hi] inside (0, min(R_max, c/(4 df))) and NOT in its mirror image; a wrong declaration "
                                                                    "(the target really at c/(2 df) - R) flips the sign of the recovered displacement and cannot be detected from a real record",
                                    "mirror": "the conjugate image of the line (the second term of Re z = (z + z*)/2) contributes the amplitude ratio rho = |K(x + m)| / |K(x - m)| < 1 to the bin; flat |z_k| "
                                              "(amplitude taper changes the ratio at second order); first-order phase error rho sin(8 pi R / lambda_eff - 2 theta), bounded by arcsin(rho)",
                                    "noise": "white Gaussian REAL-channel noise of KNOWN per-sample variance, independent samples; bin variance v sum(w^2) / (n_d sum(w)^2); the in-phase / quadrature "
                                             "split is equal only on average over the step-phase rotation (MODEL, not certified)"})
CONVENTIONS_REAL = MappingProxyType({**CONVENTIONS, "sign": "record = Re z_k, z_k = a_k exp(-j 4 pi f_k R / c + j theta_c): the profile bin at the DECLARED band is (D + mirror) / 2; x_hat = -(lambda_eff / 4 pi)"
                                                            "(phi_u - mean phi_u); v > 0 receding; the sign holds only for a target in the declared band",
                                     "wavelength": CONVENTIONS["wavelength"] + "; real record: 'measured_taper' does not exist (|Re z_k| is not the amplitude), 'declared_taper' takes a DECLARED a_k"})


@dataclass(frozen=True, eq=False)
class SfcwRealDisplacementResult(SfcwDisplacementResult):
    """`SfcwDisplacementResult` of the real-record route (every inherited field has the meaning stated there; it is accepted by `analyze_sfcw_oscillation`) plus: band_m (the DECLARED band),
    band_basis, mirror_s_min_distance_cells, mirror_ratio_band_max (rho of the module docstring, the worst case within half a cell of the bin: DERIVED), mirror_ratio_at_estimate (the same at
    the refined peak of the reference sweep: ESTIMATE), mirror_phase_bound_rad = arcsin(rho_band_max) (bound |arg(1 + mu)| of the bin phase), mirror_displacement_bound_m = 2 (lambda_eff / 4 pi)
    arcsin(rho_band_max) (bound of the peak-to-peak error of the series), mirror_amplitude_bias_bound_rel = 2 rho_band_max (first-order bound of the relative AMPLITUDE error of the
    fundamental: 2 rho J1(2 beta) / beta <= 2 rho), max_mirror_ratio (the POLICY limit that was passed), the method `mirror_fundamental_bias_rel(amplitude_m)`. taper_centroid_shift_steps /
    taper_scale_error_rel are NaN (the taper cannot be measured from a real record, NOT_EVALUATED). SYNTHETIC."""
    band_m: tuple = ()
    band_basis: str = ""
    mirror_s_min_distance_cells: float = math.nan
    mirror_ratio_band_max: float = math.nan
    mirror_ratio_at_estimate: float = math.nan
    mirror_phase_bound_rad: float = math.nan
    mirror_displacement_bound_m: float = math.nan
    mirror_amplitude_bias_bound_rel: float = math.nan
    max_mirror_ratio: float = math.nan
    dominant_line_range_m: float = math.nan
    dominant_line_band_margin_m: float = math.nan
    validity_note: str = VALIDITY_NOTE_REAL
    units: MappingProxyType = MappingProxyType({**UNITS, **REAL_UNITS})
    kinds: MappingProxyType = MappingProxyType({**KINDS, **REAL_KINDS})
    conventions: MappingProxyType = CONVENTIONS_REAL
    hypotheses: MappingProxyType = HYPOTHESES_REAL

    def mirror_fundamental_bias_rel(self, amplitude_m) -> float:
        """The first-order bound 2 rho J1(2 beta) / beta of the relative amplitude error of the fundamental caused by the mirror (rho = the band maximum), beta = 4 pi x_r / lambda_eff,
        evaluated with the series of J1 (DERIVED, module docstring R2; |J1(2 beta)| <= beta so it never exceeds 2 rho). Meaningful for rho << 1."""
        beta = 4.0 * math.pi * _num(amplitude_m, "amplitude_m", nonneg=True) / self.wavelength_m
        z = 2.0 * beta
        if beta == 0.0:
            return float(2.0 * self.mirror_ratio_band_max)
        j1 = sum((-1.0) ** i * (z / 2.0) ** (2 * i + 1) / (math.factorial(i) * math.factorial(i + 1)) for i in range(40))
        return float(2.0 * self.mirror_ratio_band_max * abs(j1) / beta)


def _real_result(base, weights, plan, M, m_sel, x_hat_bin, real, centroid):
    lo, hi = real["band"]
    spacing = plan.c_mps / (2.0 * M * plan.df_hz)
    cell = plan.resolution_cell_m
    r_bin = m_sel * spacing
    r_grid = np.linspace(max(lo, r_bin - 0.5 * cell), min(hi, r_bin + 0.5 * cell), 201)
    rho_max = float(np.max(mirror_ratio(weights, plan, M, m_sel, r_grid)))
    rho_hat, r_line, margin = math.nan, math.nan, math.nan
    if math.isfinite(x_hat_bin):
        r_line = float(x_hat_bin * spacing)
        rho_hat = float(mirror_ratio(weights, plan, M, m_sel, np.array([r_line]))[0])
        margin = float(min(r_line - lo, hi - r_line))                          # > 0 inside the declared band, < 0 outside
        if margin < -OUT_OF_BAND_TOL_CELLS * cell:
            raise SfcwMotionRefusal("range_band_m", f"the line that dominates the selected bin ({r_bin:.6g} m) lies at {r_line:.6g} m, {-margin:.6g} m = {-margin / cell:.3g} cells OUTSIDE the declared band "
                                                    f"({lo:g}, {hi:g}) m (tolerance {OUT_OF_BAND_TOL_CELLS:g} cell): the band is the declaration that fixes the sign and the mirror bounds are derived "
                                                    "only for a target inside it (within half a cell of the bin); the selected bin sees that line only through the window kernel. Declare the band that contains "
                                                    "the target (the dominant line is located from the digitalized reference sweep only)")
        # the bounds are conditional on the line position: add the positions the line actually takes (located line +- the recovered excursion; the centre point of the grid IS the located line,
        # so the former 'rho_hat > limit' warning is replaced by the refusal on rho_max) that the half-cell grid above does not cover
        # half-width: the recovered peak-to-peak excursion (the located line is the reference-sweep position, within the excursion of the mean) + the range-Doppler coupling bias of the
        # located position (E8b: the profile line of a moving target is displaced by f_w v T_step / df; at the estimated peak speed), both conservative (DERIVED, first order)
        e = float(base.excursion_pp_m) + float(base.coupling_bias_max_m)
        r_line_grid = np.linspace(r_line - e, r_line + e, 21)
        lo_cov, hi_cov = float(r_grid[0]), float(r_grid[-1])
        r_extra = r_line_grid[(r_line_grid < lo_cov) | (r_line_grid > hi_cov)]
        if r_extra.size:
            rho_max = max(rho_max, float(np.max(mirror_ratio(weights, plan, M, m_sel, r_extra))))
    if not rho_max <= real["max_ratio"]:
        raise SfcwMotionRefusal("range_band_m", f"the mirror (conjugate) image of a target within half a cell of the selected bin ({r_bin:.6g} m) reaches {rho_max:.3g} of the direct amplitude in the "
                                                f"bin, above max_mirror_ratio = {real['max_ratio']:g} (the first-order relative amplitude / phase error of the recovered oscillation); narrow or "
                                                "move the band away from 0 and from c/(2 df) / 2, or use a longer step aperture (more steps N, a larger N df), or raise the limit knowingly")
    s_min = min(2.0 * lo, plan.unambiguous_range_m - 2.0 * hi) / cell
    phi_b = math.asin(min(1.0, rho_max))
    disp_b = 2.0 * (base.wavelength_m / (4.0 * math.pi)) * phi_b
    warns = list(base.warnings)
    if centroid == "weights":
        warns.append("the amplitude taper across the band cannot be MEASURED from a real record (|Re z_k| = a_k |cos alpha_k|): taper_scale_error_rel is NOT_EVALUATED; ignoring a taper whose log-amplitude "
                     "slope is s per step shifts the weight centroid by sigma_g^2 s (first order) and the displacement scale by df sigma_g^2 s / f_w (e.g. a -19 % amplitude across the lab-like band: "
                     "about -1.3e-3); declare the step amplitudes (centroid='declared_taper') when they are known")
    if base.straddle_status != "WITHIN_MAINLOBE":
        warns.append("straddle of the dominant line relative to the selected bin is not WITHIN_MAINLOBE (or not evaluated): the single-bin phase law and the mirror ratio are not established")
    if math.isfinite(r_line) and abs(r_line - r_bin) > 0.5 * cell:
        warns.append(f"the dominant line ({r_line:.6g} m) is {abs(r_line - r_bin) / cell:.3g} cells from the selected bin: the mirror bounds are evaluated at the located line (and over the recovered "
                     "excursion) in addition to the half-cell neighbourhood of the bin")
    if not math.isfinite(r_line):
        warns.append("the dominant line could not be located in the reference sweep (NOT_EVALUATED): whether it lies inside the declared band is NOT checked and the bounds assume it does")
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(SfcwDisplacementResult) if f.name not in ("validity_note", "units", "kinds", "conventions", "hypotheses")}
    fields["warnings"] = tuple(dict.fromkeys(warns))
    fields["conditions"] = tuple(base.conditions) + (
        f"mirror image: S = R + R_bin lies {s_min:.3g} cells from 0 and c/(2 df) (band {lo:g} .. {hi:g} m); worst-case mirror / direct amplitude in the bin rho = {rho_max:.3g} (limit {real['max_ratio']:g}); "
        f"first-order phase error rho sin(8 pi R / lambda_eff - 2 theta), at most arcsin(rho) = {phi_b:.3g} rad = {disp_b:.3g} m peak to peak (DERIVED); the sign of x_hat is the DECLARATION of the band",)
    return SfcwRealDisplacementResult(**fields, band_m=(float(lo), float(hi)), band_basis="DECLARED by the caller (positive range band; fixes the sign)", mirror_s_min_distance_cells=float(s_min),
                                      mirror_ratio_band_max=rho_max, mirror_ratio_at_estimate=rho_hat, mirror_phase_bound_rad=float(phi_b), mirror_displacement_bound_m=float(disp_b),
                                      mirror_amplitude_bias_bound_rel=2.0 * rho_max, max_mirror_ratio=float(real["max_ratio"]), dominant_line_range_m=r_line, dominant_line_band_margin_m=margin)


def displacement_from_sfcw_real(record, plan, *, range_band_m, window="hann", n_fft=None, bin_index=None, range_m=None, idle_s=0.0, centroid="weights", step_amplitudes=None,
                                time_correction=True, dc="fit", dc_method="circle_geometric", min_arc_rad=_ph.MIN_ARC_RAD, min_radius_over_noise=_ph.MIN_RADIUS_OVER_NOISE,
                                strict_dc=True, on_ambiguous="refuse", min_margin_fraction=_ph.EDGE_FRACTION, declared_max_speed_mps=None, noise_variance_v2=None,
                                max_mirror_ratio=MAX_MIRROR_RATIO) -> SfcwRealDisplacementResult:
    """PB6c: signed oscillatory displacement from a digitalized REAL (one-channel, Re z_k) SFCW record when the positive range of the target is DECLARED as a band
    `range_band_m = (R_lo, R_hi)` [m] (module docstring, 'REAL RECORD ROUTE'). Same chain as `displacement_from_sfcw` (per-sweep `dsp_sfcw.range_profile` with the 'real_mirror' policy of
    the accepted E8b module, one profile bin -> slow-time phase -> explicit unwrap -> displacement with lambda_eff = c / (f0 + k_g df), dsp_motion chain), with: the bin chosen from the
    digitalized data INSIDE the band (or a declared `bin_index` / `range_m` inside it); the SIGN supplied by the declaration (a receding target in the band gives a positive displacement; a
    target actually at c/(2 df) - R gives the opposite sign and cannot be detected); the mirror (conjugate) component of the bin bounded and reported (`mirror_*` fields) and REFUSED
    ('range_band_m') when the band is not 0 < R_lo < R_hi <= plan.max_range_m < c/(4 df), when R + R_bin comes within the main-lobe edge of 0 or c/(2 df), or when the worst-case mirror /
    direct ratio exceeds `max_mirror_ratio` (POLICY 1 %), or when the line that DOMINATES the selected bin in the reference sweep (the maximum with the largest A |K(x - m)| after the window
    sidelobes of stronger lines are discarded: fix F1, `dominant_line_range_m`) lies more than OUT_OF_BAND_TOL_CELLS (half a cell) outside the declared band: the mirror bounds are evaluated at
    that line (and over the recovered excursion + coupling bias) as well as within half a cell of the bin, and the located position is reported (ESTIMATE; if it cannot be located the check is NOT_EVALUATED and
    warned). centroid 'weights' or 'declared_taper' (+ `step_amplitudes`, DECLARED a_k); there is no 'measured_taper' (REFUSED 'centroid'). An I/Q
    record is REFUSED ('record'; use displacement_from_sfcw), as is a ground-truth object. Consumes only the digitalized record + the declared plan / band; bit-identical for any ground
    truth. noise_variance_v2 = per-sample variance of the REAL channel (V^2). The result is an `SfcwRealDisplacementResult` (a subclass of `SfcwDisplacementResult`): pass it to
    `analyze_sfcw_oscillation`. Everything else (conditions, hypotheses, refusals) as the I/Q route."""
    rec = _record_real(record, "record")
    if not isinstance(plan, _sf.SfcwPlan):
        raise SfcwMotionRefusal("plan", "must be a dsp_sfcw.SfcwPlan (the declared design of the waveform)")
    if not (isinstance(range_band_m, (tuple, list)) and len(range_band_m) == 2):
        raise SfcwMotionRefusal("range_band_m", "must be a pair (R_lo, R_hi) [m]: the declared POSITIVE range band of the target (the declaration that fixes the sign of a real record)")
    lo, hi = _num(range_band_m[0], "range_band_m", positive=True), _num(range_band_m[1], "range_band_m", positive=True)
    if not plan.max_range_m < 0.5 * plan.unambiguous_range_m:
        raise SfcwMotionRefusal("plan", f"plan.max_range_m = {plan.max_range_m:g} m is not below c/(4 df) = {0.5 * plan.unambiguous_range_m:g} m: the real route is sign-safe only when EVERY target of the "
                                        "scene is declared to lie in the lower half (0, c/(4 df)) of the unambiguous range (the conjugate image of any target beyond it falls in the lower half and is "
                                        "indistinguishable from a target there); declare a plan with max_range_m < c/(4 df) if that is true of the scene")
    if not lo < hi:
        raise SfcwMotionRefusal("range_band_m", f"need 0 < R_lo < R_hi, got ({lo!r}, {hi!r})")
    u_amb = plan.unambiguous_range_m
    if hi > plan.max_range_m:
        raise SfcwMotionRefusal("range_band_m", f"R_hi = {hi:g} m exceeds plan.max_range_m = {plan.max_range_m:g} m: the settled-window rule of the plan does not cover the band")
    # (R_hi < plan.max_range_m < c/(4 df) = u_amb / 2 is implied by the two checks above: the band cannot reach its own mirror image)
    maxr = _num(max_mirror_ratio, "max_mirror_ratio", positive=True)
    if maxr > 0.5:
        raise SfcwMotionRefusal("max_mirror_ratio", f"must be in (0, 0.5], got {max_mirror_ratio!r}: a mirror comparable to the direct component destroys the phase")
    if step_amplitudes is not None and centroid != "declared_taper":
        raise SfcwMotionRefusal("step_amplitudes", "given but centroid is not 'declared_taper' (it would be ignored)")
    if centroid == "declared_taper" and step_amplitudes is None:
        raise SfcwMotionRefusal("step_amplitudes", "required with centroid='declared_taper' (positive finite array of length N)")
    N = plan.n_steps
    edge = float(_win.mainlobe_edge_bins(_window_weights(window, N)))
    cell = plan.resolution_cell_m
    if 2.0 * lo < edge * cell or u_amb - 2.0 * hi < edge * cell:
        raise SfcwMotionRefusal("range_band_m", f"the mirror image of the band falls within the main-lobe edge ({edge:g} cells = {edge * cell:.6g} m) of the bin: R + R_bin spans {2.0 * lo:.6g} .. {2.0 * hi:.6g} m, "
                                                f"which must stay at least that far from 0 and from c/(2 df) = {u_amb:.6g} m (a target this close to 0 or to c/(4 df) is not separable from its conjugate)")
    if range_m is not None and not lo <= _num(range_m, "range_m", nonneg=True) <= hi:
        raise SfcwMotionRefusal("range_m", f"the declared range {range_m!r} m lies outside the declared band ({lo:g}, {hi:g}) m")
    return _displacement_impl(rec, plan, window=window, n_fft=n_fft, bin_index=bin_index, range_m=range_m, search_range_m=None, idle_s=idle_s, centroid=centroid,
                              time_correction=time_correction, dc=dc, dc_method=dc_method, min_arc_rad=min_arc_rad, min_radius_over_noise=min_radius_over_noise,
                              strict_dc=strict_dc, on_ambiguous=on_ambiguous, min_margin_fraction=min_margin_fraction, declared_max_speed_mps=declared_max_speed_mps,
                              noise_variance_v2=noise_variance_v2, real={"band": (lo, hi), "max_ratio": maxr}, step_amplitudes=step_amplitudes)


# ------------------------------------------------------------------------------------------------------------------- oscillation analysis
@dataclass(frozen=True, eq=False)
class SfcwOscillation:
    """Oscillation analysis of a recovered SFCW displacement: `fit` (dsp_motion.OscillationFit: f, x_r, phi_m, constant, beta, peak speed, residual, CRB-type MODEL),
    `spectrum` (dsp_motion.MotionSpectrum, amplitude spectrum in metres), `uncertainty` (dsp_motion.MotionUncertainty: resolution, wrap ambiguity, grid, interpolation and
    leakage bias bounds, CRB-type MODEL values: different quantities, never merged), `conditions` (dsp_motion.ObservationConditions at the estimated f and x_r with the SWEEP
    interval as the sample interval and lambda_eff) and `statement`; `sweep_average_amplitude_loss_rel` = the UPPER BOUND (1/2)(2 pi f sigma_t)^2 of the relative amplitude loss
    of the sweep average at the FITTED f (the fitted amplitude is low by up to this fraction; NOT corrected). SYNTHETIC; the numbers are ESTIMATES conditional on the hypotheses of
    `displacement`."""
    displacement: object
    fit: object
    spectrum: object
    uncertainty: object
    conditions: object
    statement: str
    sweep_average_amplitude_loss_rel: float
    label: str = LABEL
    scope: str = SCOPE
    kinds: MappingProxyType = KINDS


def analyze_sfcw_oscillation(result, *, f_bracket_hz=None, n_params=4, noise_std_m=None, window="hann", n_fft=None, t_ref_s=None) -> SfcwOscillation:
    """Frequency, amplitude, phase, spectrum and uncertainty of the recovered displacement by REUSING `dsp_motion.fit_oscillation`, `motion_spectrum`, `motion_uncertainty` and
    `observation_conditions` (nothing is re-implemented). `f_bracket_hz` = a DECLARED NLS search interval (e.g. (0.1, 0.4) Hz for the 0.2 Hz laboratory case) or None (the
    interpolated spectral peak +- 1.5 bins). noise_std_m = declared displacement noise std (else the MODEL value of the recovered series when evaluated, else the CRB-type values
    are NOT_EVALUATED). The phase is that of R = R_mean + x_r sin(2 pi f (t - t_ref) + phi_m) at t_ref_s (default the first sweep instant). REFUSED ('result') for anything but an
    `SfcwDisplacementResult`."""
    if not isinstance(result, SfcwDisplacementResult):
        raise SfcwMotionRefusal("result", "must be an SfcwDisplacementResult (the recovered displacement; never a ground-truth object)")
    try:
        fit = _mo.fit_oscillation(result.displacement, n_params=n_params, f_bracket_hz=f_bracket_hz, t_ref_s=t_ref_s, noise_std_m=noise_std_m)
        spec = _mo.motion_spectrum(result.displacement, window=window, n_fft=n_fft)
        unc = _mo.motion_uncertainty(fit, spec)
        cond = _mo.observation_conditions(result.t_obs_s, result.sweep_interval_s, fit.f_hz, wavelength_m=result.wavelength_m, amplitude_m=fit.amplitude_m)
    except _LOWER as exc:
        raise _lift(exc) from exc
    loss = result.sweep_average_amplitude_loss_rel(fit.f_hz)
    loss_txt = (f"; the sweep average lowers the fitted amplitude by up to {loss:.3g} of itself (sigma_t = {result.sweep_average_sigma_t_s:.4g} s, f = {fit.f_hz:.6g} Hz, upper bound, NOT corrected)"
                + (f": ABOVE {SWEEP_AVERAGE_LOSS_WARN_REL:g}: the fitted amplitude is biased low by up to that fraction" if loss > SWEEP_AVERAGE_LOSS_WARN_REL else ""))
    stmt = (f"f = {fit.f_hz:.6g} Hz, x_r = {fit.amplitude_m:.6g} m, phi_m = {fit.phase_rad:.6g} rad at t_ref = {fit.t_ref_s:.6g} s, from {result.n_sweeps_used} sweeps; "
            f"{cond.statement}; estimates conditional on the unwrap / single-bin / stationary-sweep / quasi-static hypotheses; the recovered series lags the reception "
            f"instants by about R / c; CRB-type values are MODEL (white Gaussian displacement noise of the stated std), never a certified bound{loss_txt}")
    return SfcwOscillation(result.displacement, fit, spec, unc, cond, stmt, float(loss))

