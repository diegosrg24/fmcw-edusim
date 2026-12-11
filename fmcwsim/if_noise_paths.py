"""Stage 6 - IF and filtering, increment 6.4b: Gaussian noise sample paths and the filtered SNR. SYNTHETIC.

Plan (binding): docs/reviews/6.0_stage6_plan.md D4.4 and D4.5 with the addendum of section 11 (R6.0-06 SNR per case,
R6.0-12 sides, R6.0-14 Gaussianity and refusals, R6.0-18 Monte Carlo rules) and the researcher decisions of section 12
(D-2 labelled partial SNR, D-6 sides explicit, D-9 default "rest" start with a warm-up mask). Contracts:
build_stage6/CONTRACTS.md. Implementation record: build_stage6/6.4b/IMPLEMENTATION_NOTES.md.

WHAT IT DOES.
* `sample_path`: exact Gaussian sample paths (kind `realization`, always with the seed of
  numpy.random.Generator(PCG64(seed))) of a white input noise of ONE-SIDED density e (V/sqrt(Hz)) injected at a plane
  of an `if_cascade.IFChain` and observed at the chain output. The SDE dx = A x dt + B dW, E[dW dW] = S0 dt with the
  two-sided intensity S0 = e^2/2 (R6.0-12), y = C x, is discretized EXACTLY at arbitrary increasing instants (any,
  non-uniform spacing): x_{k+1} = Phi_k x_k + w_k, Phi_k = e^{A Delta_k}, w_k ~ N(0, Q_d(Delta_k)),
  Q_d(Delta) = int_0^Delta e^{As} B S0 B^T e^{A^T s} ds by the Van Loan block exponential (on a sub-step h = Delta/2^m
  with ||A||_1 h <= 1/2, then m exact doublings Q_d(2h) = Phi_h Q_d(h) Phi_h^T + Q_d(h)). (A, B, C, D) is the ONE
  realization `if_cascade.combined_state_space(chain, plane)` (no other realization is built). Start "stationary"
  (x_0 ~ N(0, P), A P + P A^T + B S0 B^T = 0), "rest" (x_0 = 0, D-9 default) with a `warm_up` indicator, or
  "explicit" (x_0 = a given state, e.g. a previous final_state: continuation of a realization). The exact
  output variance sigma_out^2 = C P C^T (kind expected_value) and, for a declared input-band edge f_e, the
  white-approximation error fraction int_{f_e}^inf |H|^2 df / int_0^inf |H|^2 df (D4.4; quadrature, kind estimate)
  are reported alongside.
* `iq_sample_paths`: joint I/Q paths for two chains driven by white inputs with a DECLARED REAL CONSTANT two-sided
  spectral matrix [[S_II, S_IQ], [S_IQ, S_QQ]] (R6.0-14: refused for a complex or frequency-dependent S_IQ).
* `discretize`: the exact (Phi, Q_d) pair of one step (the mechanism of `sample_path`, exposed for checks).
* `white_output_variance`: sigma_out^2 = sum_sources e_s^2 int_0^inf |H_s|^2 df by Lyapunov (white sources).
* `observable_if`: one realization of (deterministic filtered signal) + (filtered noise) at the chain output; the
  deterministic part keeps its own kind and masks (masked stays masked: NaN); the white-approximation fraction of
  every source is carried.
* `estimated_footprint_bytes`: the conservative peak-memory estimate used by the memory guard.
* `filtered_snr`: the filtered SNR of R6.0-06 per case (tone, DC, I/Q per branch and pair, NOT EVALUATED for CW
  respiration and for swept-LO converted RF noise) with `included_noise`, `excluded_noise` and the plane in every
  result (D-2: a partial SNR is never presented as the total receiver SNR).

CONVENTIONS (also in CONVENTIONS below).
* Sides (D-6, R6.0-12): `density_v_per_sqrt_hz` e is ONE-SIDED (V/sqrt(Hz), integrated over f in [0, inf)); the SDE
  white intensity is two-sided S0 = e^2/2 (V^2/Hz = V^2 s); sigma_out^2 = S0 int_{-inf}^{inf} |H|^2 df =
  e^2 int_0^inf |H|^2 df. I/Q spectral matrices are TWO-SIDED, S_xy = FT E[x(t+tau) y(t)].
* Planes (R6.0-15): "amplifier_input" = the plane of the amplifier input-referred e_n (HPF excluded); "mixer" = the
  mixer IF port (Stage 5 node, HPF included). Every output is at the chain output (after the last section).
* Gaussianity is a PROJECT ASSUMPTION (R6.0-14). A non-strictly-proper chain (D != 0) is refused: white input through
  a direct feed-through has infinite output variance; a band-limited input model is not implemented.

WHAT IT IS NOT. No swept-LO converted RF noise (OQ-5.5-1, increment 6.4c, D-2), no 1/f noise (D-4), no TX/LO phase
noise or leakage-path noise (L5-09), no coloured input spectra other than a declared white band, no sampling or
quantization (Stage 7), no detection probability or estimator variance (Stage 8), no laboratory values (UNKNOWN).
A realization is one random draw: its sample statistics fluctuate around the expected values reported with it.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import scipy
from scipy.integrate import IntegrationWarning, quad
from scipy.linalg import expm, solve_continuous_lyapunov

from . import if_cascade as _ic
from . import if_filter as _f

# ----------------------------------------------------------------------------------------------------------- constants
LABEL = "SYNTHETIC"
PLANES = _ic.PLANES                       # ("mixer", "amplifier_input")
STARTS = ("rest", "stationary", "explicit")
OBSERVABLE_STARTS = ("rest", "stationary")  # observable_if: several sources, no single state to continue
DEFAULT_START = "rest"                    # researcher decision D-9 (plan section 12)
WARM_UP_TOLERANCE = 1.0e-3                # default eps_w of the warm-up indicator (DECISIONS_PENDING)
VAN_LOAN_STEP_NORM = 0.5                  # sub-step rule ||A||_1 h <= 1/2 of the Van Loan block exponential
PSD_CLIP_MAX = 1.0e-6                     # refuse a covariance whose negative eigenvalues exceed this fraction
MAX_OUTPUT_ELEMENTS = 10_000_000          # guard 1: n_paths * N * outputs output values per call
MAX_FOOTPRINT_BYTES = 256 * 1024 * 1024   # guard 2: estimated peak working memory of one call (R6.4b-02)
MAX_CACHED_STEPS = 256                    # at most this many per-step (Phi, Q_d, L) sets are kept (R6.4b-02)
NORMAL_CHUNK = 1 << 18                    # normals drawn per chunk (stream order independent of the chunking)
QUAD_EPSREL = 1.0e-10                     # requested relative accuracy of the white-approximation tail quadrature
NOISE_CATEGORIES = ("additive_if", "amplifier", "converted_rf")
CATEGORY_PLANE = MappingProxyType({       # R6.0-15: where each noise category is injected (R6.4b-06)
    "additive_if": "mixer", "converted_rf": "mixer", "amplifier": "amplifier_input"})
LO_KINDS = ("cw", "swept")
SNR_CASES = ("tone", "dc", "cw_respiration", "swept_lo_converted")
CASE_LO = MappingProxyType({"cw_respiration": "cw", "swept_lo_converted": "swept"})  # R6.4b-06
DETERMINISTIC_KINDS = ("deterministic_value", "estimate")
RNG_NAME = "numpy.random.Generator(numpy.random.PCG64(seed))"
ALWAYS_EXCLUDED = (
    "TX/LO phase noise (L5-09)",
    "leakage-path noise (L5-09)",
    "1/f (flicker) noise (D-4)",
)
SWEPT_CONVERTED_EXCLUDED = "converted RF noise for a swept LO (OQ-5.5-1; increment 6.4c; D-2)"
NOT_EVALUATED = "NOT EVALUATED"
EVALUATED = "EVALUATED"
REASON_CW_RESPIRATION = ("slow modulation (CW respiration): a phase-domain SNR belongs to Stage 8; a tone/DC power "
                         "ratio does not describe it (R6.0-06)")
REASON_SWEPT_CONVERTED = ("swept-LO converted RF noise is not derived in Stage 6 (OQ-5.5-1, optional increment 6.4c, "
                          "decision D-2); an SNR that includes it is NOT EVALUATED")
FULL_G_CONVENTION = ("I/Q per-branch convention: each branch converts with the FULL 5.1 conversion gain g (PROJECT "
                     "ASSUMPTION R5.2-04 / R5.6-B5; pair signal and converted-noise powers +3.01 dB over one 5.1 "
                     "mixer for eps = 0); a passive RF split (g/sqrt(2) per branch) is NOT modelled; the pair SNR is "
                     "(S_I + S_Q) / (N_I + N_Q) with N_x = sigma_x^2 / R_IF; additive and amplifier noise do not "
                     "scale with g, so the convention changes the pair SNR when they are included")

UNITS = MappingProxyType({
    "t_s": "s", "noise_v": "V (chain output, instantaneous)", "i_v": "V (chain output, I branch)",
    "q_v": "V (chain output, Q branch)", "deterministic_v": "V (chain output)", "observable_v": "V (chain output)",
    "density_v_per_sqrt_hz": "V/sqrt(Hz) (ONE-SIDED, at the stated plane)",
    "intensity_s0_v2_per_hz": "V^2/Hz (TWO-SIDED white intensity, = V^2 s)",
    "s_ii_v2_per_hz": "V^2/Hz (two-sided)", "s_qq_v2_per_hz": "V^2/Hz (two-sided)",
    "s_iq_v2_per_hz": "V^2/Hz (two-sided, real)", "variance_v2": "V^2", "instantaneous_variance_v2": "V^2",
    "variance_i_v2": "V^2", "variance_q_v2": "V^2", "covariance_iq_v2": "V^2", "correlation_iq": "1",
    "instantaneous_covariance_v2": "V^2", "stationary_state_covariance": "(6.1 state coordinates)^2",
    "final_state": "6.1 state coordinates of combined_state_space (not volts in general)",
    "phi": "1", "q_d": "(6.1 state coordinates)^2", "delta_s": "s", "band_edge_hz": "Hz",
    "white_approximation_error_fraction": "1", "white_approximation_quadrature_error": "1",
    "warm_up": "1", "masked": "1", "warm_up_tolerance": "1", "seed": "1", "n_paths": "1",
    "r_if_ohm": "ohm", "f_b_hz": "Hz", "amplitude_v": "V (peak, complex phasor)", "dc_v": "V",
    "signal_power_w": "W (referred to R_IF)", "noise_power_w": "W (referred to R_IF)", "noise_variance_v2": "V^2",
    "snr": "1 (power ratio)", "snr_db": "dB", "leakage_dc_output_v": "V", "leakage_dc_power_w": "W (R_IF)",
    "h_signal": "1 (voltage ratio, mixer plane to chain output)",
})

CONVENTIONS = MappingProxyType({
    "label": "SYNTHETIC: computed from the stated model and declared inputs; nothing is measured",
    "sides": "density_v_per_sqrt_hz e is ONE-SIDED (integrated over f >= 0); SDE white intensity S0 = e^2/2 is "
             "TWO-SIDED (R6.0-12); sigma_out^2 = S0 int_R |H|^2 df = e^2 int_0^inf |H|^2 df; I/Q spectral matrix "
             "TWO-SIDED with S_xy = FT E[x(t+tau) y(t)]; B_n one-sided, beta_n = 2 B_n (D-6)",
    "sde": "dx = A x dt + B dW, E[dW(t) dW(t)] = S0 dt (white input w = dW/dt, E[w(t) w(s)] = S0 delta(t - s)); "
           "y = C x; (A, B, C, D) = if_cascade.combined_state_space(chain, plane), the ONE series realization; "
           "D != 0 refused (infinite variance for a white input)",
    "discretization": "exact: x_{k+1} = Phi_k x_k + w_k, Phi_k = expm(A Delta_k), w_k ~ N(0, Q_d(Delta_k)) "
                      "independent; Q_d(Delta) = int_0^Delta e^{As} B S0 B^T e^{A^T s} ds by the Van Loan block "
                      "exponential expm([[-A, Q], [0, A^T]] h) on h = Delta / 2^m (||A||_1 h <= 1/2) followed by m "
                      "exact doublings Q_d(2h) = Phi_h Q_d(h) Phi_h^T + Q_d(h); any increasing instants",
    "start": "'rest': x(t_0) = 0 (D-9 default), output variance grows as C P_k C^T; 'stationary': x(t_0) ~ N(0, P), "
             "A P + P A^T + B S0 B^T = 0 (scipy.linalg.solve_continuous_lyapunov); 'explicit': x(t_0) = x0 given "
             "(e.g. the final_state of a previous call, to CONTINUE a realization: t_s[0] must be the previous last "
             "instant and the seed a NEW integer distinct from every previous segment's seed (PCG64 seeds each "
             "integer through numpy.random.SeedSequence; distinct seeds are treated as independent streams, a "
             "property of the generator design, not a mathematical guarantee); by the Markov property the "
             "concatenation is one realization of the started process; the caller records every segment's seed); "
             "for 'explicit' instantaneous_variance_v2 is the variance CONDITIONAL on x0 and warm_up is all False "
             "(the warm-up is that of the record x0 came from)",
    "warm_up": "indicator for a 'rest' start: True on the prefix of samples up to the LAST sample whose output "
               "variance deficit (sigma^2 - C P_k C^T) / sigma^2 exceeds warm_up_tolerance; outside it every output "
               "second moment E[y_j y_k] (j, k outside) is within warm_up_tolerance * sigma^2 of its stationary "
               "value (Cauchy-Schwarz on the PSD deficit e^{At} P e^{A^T t}); the deficit is non-increasing "
               "(d/dt = -S0 h(t)^2 per output), so the prefix equals the set of samples above the tolerance up to "
               "rounding; it masks nothing",
    "masks": "masked stays masked: NaN in a deterministic input stays NaN in observable_v (never interpolated)",
    "gaussianity": "Gaussian input and output processes: PROJECT ASSUMPTION (R6.0-14)",
    "white_model": "the input is modelled white over all frequencies; with a declared band edge f_e the variance "
                   "overestimate of the white model relative to a white-on-[0, f_e] input is the reported fraction "
                   "int_{f_e}^inf |H|^2 / int_0^inf |H|^2 (adaptive quadrature, kind estimate); it is reported per "
                   "source in SamplePath, IQSamplePaths, OutputVariance and ObservableIF, and per branch, per source "
                   "and as the variance-weighted aggregate F = sum_s f_s sigma_s^2 / sum_s sigma_s^2 in FilteredSNR "
                   "(stated in snr_label; a white-on-[0, f_e] input has noise variance sigma^2 (1 - F), i.e. an SNR "
                   "larger by 1 / (1 - F)); a source without a band edge is white to infinity by declaration "
                   "(f_s = 0); a DeclaredNoiseVariance without a declared fraction gives an UNKNOWN aggregate",
    "category_plane": "R6.0-15: additive_if and converted_rf noise are injected at the mixer IF port ('mixer'), the "
                      "amplifier e_n at 'amplifier_input'; any other (category, plane) pair is refused (R6.4b-06)",
    "accuracy": "floating-point accuracy is ABSOLUTE, relative to sigma^2 or ||P||; the relative accuracy of very "
                "small early-time variances (rest start or Q_d at steps Delta << 1/|p|_max, values of order "
                "Delta^(2r-1)) is not claimed (R6.4b-07); the Phi doubling deviation is chain-dependent",
    "planes": "'amplifier_input': plane of e_n (HPF excluded); 'mixer': mixer IF port (HPF included); outputs at the "
              "chain output; SNR signal referred from the mixer IF port; powers referred to R_IF",
    "rng": "numpy.random.Generator(PCG64(seed)); draw order: stationary initial normals (n_paths, n) first, then "
           "the step normals (N - 1, n_paths, n) in C order; observable_if draws its sources in the given order "
           "from the one generator",
    "snr": "R6.0-06: tone S = |H(f_b) c|^2 / (2 R_IF); DC S = (H(0) d_DC)^2 / R_IF; N = sigma_out^2 / R_IF; I/Q per "
           "branch and pair (S_I + S_Q) / (N_I + N_Q) with the FULL-g convention; leakage DC reported separately, "
           "never as signal; CW respiration and swept-LO converted noise NOT EVALUATED",
})

SCOPE = ("Gaussian sample paths of white noise through an IFChain (exact discretization, any spacing), joint I/Q "
         "paths with a real constant cross-spectrum, one observable realization (deterministic signal + noise) and "
         "the filtered SNR of R6.0-06; no swept-LO converted noise (6.4c), no 1/f noise (D-4), no phase noise or "
         "leakage-path noise (L5-09), no sampling or quantization (Stage 7), no detection or estimation (Stage 8); "
         "laboratory values UNKNOWN")

VALIDITY_NOTE = ("Gaussianity is a PROJECT ASSUMPTION (R6.0-14); the input is white over all frequencies (see "
                 "white_approximation_error_fraction when a band edge is declared); the discretization is exact in "
                 "exact arithmetic, floating-point residuals are reported in `numerical` (estimates, no guarantee); "
                 "the floating-point accuracy is absolute, relative to sigma^2 or ||P||: the relative accuracy of "
                 "very small early-time variances (rest start, t << 1/|p|) is not claimed; "
                 "a realization is one draw and its sample statistics fluctuate around the expected values")

PATH_KINDS = MappingProxyType({
    "t_s": "coordinate", "noise_v": "realization", "seed": "parameter", "n_paths": "parameter",
    "start": "parameter", "plane": "parameter", "density_v_per_sqrt_hz": "parameter",
    "intensity_s0_v2_per_hz": "parameter", "variance_v2": "expected_value",
    "instantaneous_variance_v2": "expected_value", "stationary_state_covariance": "expected_value",
    "warm_up": "indicator", "warm_up_tolerance": "parameter", "final_state": "realization",
    "band_edge_hz": "parameter", "white_approximation_error_fraction": "estimate",
    "white_approximation_quadrature_error": "estimate", "numerical": "estimate",
})
IQ_KINDS = MappingProxyType({
    "t_s": "coordinate", "i_v": "realization", "q_v": "realization", "seed": "parameter", "n_paths": "parameter",
    "start": "parameter", "plane": "parameter", "s_ii_v2_per_hz": "parameter", "s_qq_v2_per_hz": "parameter",
    "s_iq_v2_per_hz": "parameter", "variance_i_v2": "expected_value", "variance_q_v2": "expected_value",
    "covariance_iq_v2": "expected_value", "correlation_iq": "expected_value",
    "instantaneous_covariance_v2": "expected_value", "stationary_state_covariance": "expected_value",
    "warm_up": "indicator", "warm_up_tolerance": "parameter", "final_state": "realization",
    "band_edge_hz": "parameter", "white_approximation_error_fraction": "estimate",
    "white_approximation_quadrature_error": "estimate", "numerical": "estimate",
})
DISCRETIZATION_KINDS = MappingProxyType({
    "phi": "deterministic_transfer", "q_d": "expected_value", "delta_s": "parameter", "doublings": "parameter",
    "intensity_s0_v2_per_hz": "parameter", "density_v_per_sqrt_hz": "parameter", "plane": "parameter",
})
VARIANCE_KINDS = MappingProxyType({
    "variance_v2": "expected_value", "per_source_v2": "expected_value", "unit_integral_hz": "expected_value",
    "white_approximation_error_fraction": "estimate", "white_approximation_quadrature_error": "estimate",
    "included_noise": "parameter", "categories": "parameter",
})
SNR_KINDS = MappingProxyType({
    "snr": "deterministic_value", "snr_db": "deterministic_value", "signal_power_w": "deterministic_value",
    "noise_power_w": "expected_value", "noise_variance_v2": "expected_value", "per_branch": "deterministic_value",
    "leakage_dc_output_v": "deterministic_value", "leakage_dc_power_w": "deterministic_value",
    "h_signal": "deterministic_transfer", "status": "indicator", "included_noise": "parameter",
    "excluded_noise": "parameter", "r_if_ohm": "parameter", "f_b_hz": "parameter",
    "white_approximation_error_fraction": "estimate", "white_approximation_quadrature_error": "estimate",
})


# ---------------------------------------------------------------------------------------------------------- dataclasses
def _ro_array(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _ro_own(a):
    """Read-only WITHOUT a copy, for arrays (or views of arrays) created inside this module and not referenced
    elsewhere (R6.4b-02: no duplicate of the large outputs)."""
    a = a.view()
    a.setflags(write=False)
    return a


def _ro(mapping):
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class WhiteNoiseSource:
    """A white noise source of ONE-SIDED density `density_v_per_sqrt_hz` (V/sqrt(Hz)) at `plane` ("mixer" or
    "amplifier_input"); `category` in NOISE_CATEGORIES ("additive_if": Stage 5 additive mixer noise; "amplifier": IF
    amplifier e_n; "converted_rf": Stage 5 converted RF noise, CW LO only); `band_edge_hz`: declared upper edge f_e of
    the white input band (None: white to infinity, fraction not reported). SYNTHETIC; EXAMPLE values."""
    name: str
    plane: str
    density_v_per_sqrt_hz: float
    category: str
    band_edge_hz: float | None = None
    label: str = LABEL

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("WhiteNoiseSource.name must be a non-empty string")
        _check_plane(self.plane)
        _check_density(self.density_v_per_sqrt_hz)
        if self.category not in NOISE_CATEGORIES:
            raise ValueError(f"WhiteNoiseSource.category must be one of {NOISE_CATEGORIES}, got {self.category!r}")
        if self.plane != CATEGORY_PLANE[self.category]:
            raise ValueError(f"WhiteNoiseSource {self.name!r}: category {self.category!r} is injected at plane "
                             f"{CATEGORY_PLANE[self.category]!r} (R6.0-15), got plane {self.plane!r}: an "
                             "inconsistent (category, plane) pair gives a wrong variance under a correct-looking "
                             "label; refused (R6.4b-06)")
        _check_band_edge(self.band_edge_hz)


@dataclass(frozen=True)
class DeclaredNoiseVariance:
    """A noise variance sigma_out^2 (V^2) at the chain output supplied by the caller (e.g. from 6.4a), with a
    non-empty provenance string, the included source names and their categories (subset of NOISE_CATEGORIES), and
    optionally the caller's white-approximation error fraction of that variance (None: not declared, UNKNOWN in the
    SNR label). SYNTHETIC; kind expected_value (as declared by the caller; not recomputed here)."""
    variance_v2: float
    provenance: str
    included_noise: tuple
    categories: tuple
    plane: str = "chain_output"
    white_approximation_error_fraction: float | None = None
    label: str = LABEL

    def __post_init__(self):
        v = self.variance_v2
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(
                float(v)) or float(v) < 0.0:
            raise ValueError(f"DeclaredNoiseVariance.variance_v2 must be a finite real >= 0, got {v!r}")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("DeclaredNoiseVariance.provenance must be a non-empty string (where sigma^2 comes from)")
        if not isinstance(self.included_noise, tuple) or not self.included_noise or not all(
                isinstance(s, str) and s.strip() for s in self.included_noise):
            raise ValueError("DeclaredNoiseVariance.included_noise must be a non-empty tuple of names")
        if not isinstance(self.categories, tuple) or not self.categories or any(
                c not in NOISE_CATEGORIES for c in self.categories):
            raise ValueError(f"DeclaredNoiseVariance.categories must be a non-empty tuple from {NOISE_CATEGORIES}")
        if self.plane != "chain_output":
            raise ValueError("DeclaredNoiseVariance.plane must be 'chain_output' (variance at the chain output)")
        f = self.white_approximation_error_fraction
        if f is not None:
            f = _real_scalar(f, "DeclaredNoiseVariance.white_approximation_error_fraction")
            if not 0.0 <= f <= 1.0:
                raise ValueError("DeclaredNoiseVariance.white_approximation_error_fraction must be in [0, 1] or None")


@dataclass(frozen=True, eq=False)
class ExactDiscretization:
    """Exact one-step discretization (Phi, Q_d) of the white-noise SDE of `chain` at `plane` for the step delta_s,
    in the coordinates of if_cascade.combined_state_space. q_d includes the intensity S0 = e^2/2. SYNTHETIC."""
    phi: np.ndarray
    q_d: np.ndarray
    delta_s: float
    doublings: int
    intensity_s0_v2_per_hz: float
    density_v_per_sqrt_hz: float
    plane: str
    kinds: MappingProxyType = DISCRETIZATION_KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


@dataclass(frozen=True, eq=False)
class SamplePath:
    """Gaussian sample path(s) of filtered white noise at the chain output. SYNTHETIC; noise_v kind `realization`
    (seed recorded), shape (N,) for n_paths = 1 else (n_paths, N). variance_v2 = C P C^T (stationary, kind
    expected_value); instantaneous_variance_v2 (N,): C P_k C^T of the started process (constant for 'stationary').
    warm_up: indicator (see CONVENTIONS['warm_up']). Every array is read-only."""
    t_s: np.ndarray
    noise_v: np.ndarray
    seed: int
    n_paths: int
    start: str
    plane: str
    density_v_per_sqrt_hz: float
    intensity_s0_v2_per_hz: float
    variance_v2: float
    instantaneous_variance_v2: np.ndarray
    stationary_state_covariance: np.ndarray
    warm_up: np.ndarray
    warm_up_tolerance: float
    final_state: np.ndarray
    band_edge_hz: float | None
    white_approximation_error_fraction: float | None
    white_approximation_quadrature_error: float | None
    numerical: MappingProxyType
    rng: str = RNG_NAME
    provenance: MappingProxyType = MappingProxyType({})
    kinds: MappingProxyType = PATH_KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


@dataclass(frozen=True, eq=False)
class IQSamplePaths:
    """Joint Gaussian I/Q sample paths at the outputs of two chains with a declared real constant two-sided input
    spectral matrix. SYNTHETIC; i_v, q_v kind `realization` (seed recorded). covariance_iq_v2 = E[y_I(t) y_Q(t)]
    (stationary, zero lag) = C_I P_IQ C_Q^T = S_IQ int_R H_I H_Q* df. instantaneous_covariance_v2 (N, 2, 2): output
    covariance matrix of the started process. Every array is read-only."""
    t_s: np.ndarray
    i_v: np.ndarray
    q_v: np.ndarray
    seed: int
    n_paths: int
    start: str
    plane: str
    s_ii_v2_per_hz: float
    s_qq_v2_per_hz: float
    s_iq_v2_per_hz: float
    variance_i_v2: float
    variance_q_v2: float
    covariance_iq_v2: float
    correlation_iq: float
    instantaneous_covariance_v2: np.ndarray
    stationary_state_covariance: np.ndarray
    warm_up: np.ndarray
    warm_up_tolerance: float
    final_state: np.ndarray
    band_edge_hz: float | None
    white_approximation_error_fraction: MappingProxyType
    white_approximation_quadrature_error: MappingProxyType
    numerical: MappingProxyType
    rng: str = RNG_NAME
    provenance: MappingProxyType = MappingProxyType({})
    kinds: MappingProxyType = IQ_KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


@dataclass(frozen=True, eq=False)
class OutputVariance:
    """sigma_out^2 at the chain output for independent white sources (Lyapunov), kind expected_value. per_source_v2
    and unit_integral_hz (int_0^inf |H_plane|^2 df, Hz) per source name. SYNTHETIC."""
    variance_v2: float
    per_source_v2: MappingProxyType
    unit_integral_hz: MappingProxyType
    white_approximation_error_fraction: MappingProxyType
    white_approximation_quadrature_error: MappingProxyType
    included_noise: tuple
    categories: tuple
    plane: str = "chain_output"
    provenance: str = "if_noise_paths.white_output_variance (Lyapunov on if_cascade.combined_state_space)"
    kinds: MappingProxyType = VARIANCE_KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


@dataclass(frozen=True, eq=False)
class ObservableIF:
    """One observable realization at the chain output: observable_v = deterministic_v + noise_v (kind realization,
    seed recorded); deterministic_v keeps its own kind (`kinds['deterministic_v']`) and masks; masked (indicator) =
    non-finite deterministic samples, NaN in observable_v. white_approximation_error_fraction (and its quadrature
    error): per source name (None for a source without band edge); white_approximation_error_fraction_total: the
    variance-weighted aggregate (None when no source declares a band edge). SYNTHETIC; read-only arrays."""
    t_s: np.ndarray
    deterministic_v: np.ndarray
    noise_v: np.ndarray
    observable_v: np.ndarray
    masked: np.ndarray
    noise_warm_up: np.ndarray
    deterministic_warm_up: np.ndarray | None
    noise_variance_v2: float
    per_source_v2: MappingProxyType
    white_approximation_error_fraction: MappingProxyType
    white_approximation_quadrature_error: MappingProxyType
    white_approximation_error_fraction_total: float | None
    sources: tuple
    seed: int
    start: str
    deterministic_provenance: str
    kinds: MappingProxyType
    rng: str = RNG_NAME
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


@dataclass(frozen=True, eq=False)
class FilteredSNR:
    """Filtered SNR of R6.0-06 at the chain output (signal from the mixer IF port, powers referred to R_IF).
    status EVALUATED or NOT EVALUATED (then snr is None and `reason` says why). snr: real-channel SNR or the I/Q pair
    SNR (S_I + S_Q)/(N_I + N_Q); per_branch: read-only {branch: {signal_power_w, noise_variance_v2, noise_power_w,
    snr, h_signal, leakage_dc_output_v, leakage_dc_power_w, noise_provenance, per_source_v2, band_edges_hz,
    white_approximation_error_fraction (branch aggregate), white_approximation_error_fraction_per_source,
    white_approximation_quadrature_error}}. white_approximation_error_fraction: variance-weighted aggregate F over
    every included source (None when no band edge is declared or when a declared variance has no fraction: UNKNOWN,
    stated in snr_label). included_noise / excluded_noise are always stated; snr_label says what the SNR is, the
    white-input model and F when a band edge is declared, and that it is NOT the total receiver SNR (D-2).
    SYNTHETIC."""
    status: str
    reason: str | None
    case: str
    lo: str
    branches: str
    snr: float | None
    snr_db: float | None
    signal_power_w: float | None
    noise_power_w: float | None
    noise_variance_v2: float | None
    per_branch: MappingProxyType
    included_noise: tuple
    included_categories: tuple
    excluded_noise: tuple
    snr_label: str
    r_if_ohm: float
    f_b_hz: float | None
    white_approximation_error_fraction: float | None = None
    white_approximation_quadrature_error: float | None = None
    plane: str = "chain_output"
    signal_input_plane: str = "mixer"
    iq_convention: str | None = None
    sides: str = CONVENTIONS["sides"]
    kinds: MappingProxyType = SNR_KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = ("SNR defined only at the stated plane, as a ratio of a deterministic steady-state power "
                          "(the caller states steady state; not checked here) to the time-averaged noise variance "
                          "(R6.0-06, D4.5); not a detection probability, not an estimator variance (Stage 8); "
                          "a partial SNR: the excluded noise sources are listed and it is NOT the total receiver "
                          "SNR (D-2)")


# ---------------------------------------------------------------------------------------------------------- validation
def _check_plane(plane):
    if not isinstance(plane, str) or plane not in PLANES:
        raise ValueError(f"plane must be one of {PLANES}, got {plane!r}")
    return plane


def _real_scalar(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return x


def _check_density(e):
    e = _real_scalar(e, "density_v_per_sqrt_hz")
    if e < 0.0:
        raise ValueError(f"density_v_per_sqrt_hz must be >= 0 (one-sided V/sqrt(Hz)), got {e!r}")
    return e


def _check_band_edge(fe):
    if fe is None:
        return None
    fe = _real_scalar(fe, "band_edge_hz")
    if not fe > 0.0:
        raise ValueError(f"band_edge_hz must be > 0 Hz or None, got {fe!r}")
    return fe


def _check_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be a non-negative integer (a seed is always recorded), got {seed!r}")
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed!r}")
    return seed


def _check_start(start):
    if not isinstance(start, str) or start not in STARTS:
        raise ValueError(f"start must be one of {STARTS}, got {start!r}")
    return start


def _check_n_paths(n_paths):
    if isinstance(n_paths, bool) or not isinstance(n_paths, (int, np.integer)) or int(n_paths) < 1:
        raise ValueError(f"n_paths must be an integer >= 1, got {n_paths!r}")
    return int(n_paths)


def _check_tolerance(x, name):
    x = _real_scalar(x, name)
    if not 0.0 < x < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {x!r}")
    return x


def _check_times(t_s):
    if np.iscomplexobj(t_s):
        raise ValueError("t_s must be real (complex refused)")
    try:
        t = np.array(t_s, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"t_s must be a 1-D array of real instants: {exc}") from None
    if t.ndim != 1 or t.size < 1:
        raise ValueError("t_s must be a non-empty 1-D array of instants (s)")
    if not np.all(np.isfinite(t)):
        raise ValueError("t_s must be finite")
    if t.size > 1 and not np.all(np.diff(t) > 0.0):
        raise ValueError("t_s must be strictly increasing (repeated or decreasing instants refused)")
    return t


def _as_chain(chain, name="chain"):
    """IFChain, or a bare 6.1 AnalogFilter wrapped as IFChain(lpf=f) / IFChain(hpf=f) (convenience, CONTRACTS 2)."""
    if isinstance(chain, _ic.IFChain):
        return chain
    if isinstance(chain, _f.AnalogFilter):
        return _ic.IFChain(lpf=chain) if chain.kind == "lowpass" else _ic.IFChain(hpf=chain)
    raise ValueError(f"{name} must be an if_cascade.IFChain or a 6.1 AnalogFilter, got {type(chain).__name__}")


def _realization(chain, plane):
    """The ONE realization (if_cascade.combined_state_space); refuse D != 0 (R6.0-14)."""
    ss = _ic.combined_state_space(chain, plane)
    if ss.A.shape[0] == 0 or not ss.D == 0.0:
        raise ValueError(
            f"the chain from plane {plane!r} to its output is not strictly proper (D = {ss.D!r}, "
            f"{ss.A.shape[0]} states): a white input through a direct feed-through has infinite output variance; "
            "add a low-pass section after the injection plane (a band-limited input model is not implemented, "
            "R6.0-14)")
    A = np.asarray(ss.A, float)
    B = np.asarray(ss.B, float).reshape(-1)
    C = np.asarray(ss.C, float).reshape(-1)
    return A, B, C


# ---------------------------------------------------------------------------------------------- exact discretization
def _psd_factor(S, what):
    """L with L L^T = S for a symmetric PSD S (eigendecomposition, negative rounding eigenvalues clipped). Returns
    (L, clipped fraction = max(-lambda_min, 0) / lambda_max). Refuses beyond PSD_CLIP_MAX."""
    S = 0.5 * (S + S.T)
    if S.size == 0:
        return np.zeros_like(S), 0.0
    w, V = np.linalg.eigh(S)
    top = max(float(w[-1]), 0.0)
    neg = max(-float(w[0]), 0.0)
    rel = (neg / top) if top > 0.0 else (0.0 if neg == 0.0 else math.inf)
    if not rel <= PSD_CLIP_MAX:
        raise ValueError(f"{what} is not positive semidefinite within {PSD_CLIP_MAX:g} (negative eigenvalue "
                         f"fraction {rel:.3e}): numerical failure, refused")
    return V * np.sqrt(np.clip(w, 0.0, None)), rel


def _van_loan(A, Q, h):
    """Van Loan (1978) block exponential: expm([[-A, Q], [0, A^T]] h) = [[F11, F12], [0, F22]];
    Phi_h = F22^T, Q_d(h) = Phi_h F12."""
    n = A.shape[0]
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = -A * h
    M[:n, n:] = Q * h
    M[n:, n:] = A.T * h
    E = expm(M)
    phi_h = E[n:, n:].T
    qd = phi_h @ E[:n, n:]
    return phi_h, 0.5 * (qd + qd.T)


def _discretize(A, Q, delta):
    """(Phi, Q_d, m, doubling deviation) for one step delta (> 0): Van Loan on h = delta / 2^m with
    ||A||_1 h <= VAN_LOAN_STEP_NORM, then m exact doublings; Phi = expm(A delta)."""
    a_norm = float(np.linalg.norm(A, 1))
    m = 0
    if a_norm * delta > VAN_LOAN_STEP_NORM:
        m = int(math.ceil(math.log2(a_norm * delta / VAN_LOAN_STEP_NORM)))
    h = delta / (2.0 ** m)
    phi_h, qd = _van_loan(A, Q, h)
    for _ in range(m):
        qd = phi_h @ qd @ phi_h.T + qd
        qd = 0.5 * (qd + qd.T)
        phi_h = phi_h @ phi_h
    phi = expm(A * delta)
    scale = max(float(np.max(np.abs(phi))), 1e-300)
    dev = float(np.max(np.abs(phi_h - phi))) / scale
    return phi, qd, m, dev


def _lyapunov(A, Q):
    P = solve_continuous_lyapunov(A, -Q)
    P = 0.5 * (P + P.T)
    qn = float(np.linalg.norm(Q))
    res = float(np.linalg.norm(A @ P + P @ A.T + Q)) / qn if qn > 0.0 else 0.0
    return P, res


def _simulate(A, Bm, W, Cm, t, rng, start, n_paths, x0=None):
    """Core of the exact discretization for p outputs y = Cm x driven by m white inputs of two-sided intensity
    matrix W (m x m) through Bm (n x m). Returns a dict (y (n_paths, N, p), final state, P, covariances, numerics).

    Memory (R6.4b-02): the per-step matrices (Phi, Q_d, Phi^T, L^T) are computed when a step value first occurs and
    kept for at most MAX_CACHED_STEPS distinct step values (bitwise-equal steps reuse them); every other step is
    computed and dropped (streamed). The rest/explicit covariance recursion runs in the same loop."""
    n = A.shape[0]
    p = Cm.shape[0]
    N = t.size
    Q = Bm @ W @ Bm.T
    Q = 0.5 * (Q + Q.T)
    P, lyap_res = _lyapunov(A, Q)
    d = np.diff(t)
    num = {"lyapunov_residual": lyap_res, "unique_steps": int(np.unique(d).size) if d.size else 0,
           "doublings_max": 0, "psd_clip_max": 0.0, "discretization_residual_max": 0.0,
           "phi_doubling_deviation_max": 0.0, "cached_steps": 0}
    pn = float(np.linalg.norm(P))
    cache = {}

    def step(dl):
        hit = cache.get(dl)
        if hit is not None:
            return hit
        phi, qd, m, dev = _discretize(A, Q, dl)
        L, clip = _psd_factor(qd, f"Q_d(delta = {dl:.6e} s)")
        num["doublings_max"] = max(num["doublings_max"], m)
        num["psd_clip_max"] = max(num["psd_clip_max"], clip)
        num["phi_doubling_deviation_max"] = max(num["phi_doubling_deviation_max"], dev)
        if pn > 0.0:
            r = float(np.linalg.norm(phi @ P @ phi.T + qd - P)) / pn
            num["discretization_residual_max"] = max(num["discretization_residual_max"], r)
        item = (phi, qd, np.ascontiguousarray(phi.T), np.ascontiguousarray(L.T))
        if len(cache) < MAX_CACHED_STEPS:
            cache[dl] = item
        return item

    if start == "stationary":
        LP, clipP = _psd_factor(P, "the stationary covariance P")
        num["psd_clip_max"] = max(num["psd_clip_max"], clipP)
        X = rng.standard_normal((n_paths, n)) @ LP.T
    elif start == "explicit":
        X = np.array(x0, dtype=float, copy=True)
    else:
        X = np.zeros((n_paths, n))
    y = np.empty((n_paths, N, p))
    CT = np.ascontiguousarray(Cm.T)
    y[:, 0, :] = X @ CT
    cov_stat = Cm @ P @ Cm.T
    cov_stat = 0.5 * (cov_stat + cov_stat.T)
    track = start != "stationary"
    if track:
        cov_inst = np.empty((N, p, p))
        cov_inst[0] = 0.0
        Pk = np.zeros((n, n))
    else:
        cov_inst = np.broadcast_to(cov_stat, (N, p, p)).copy()
    rows = N - 1
    chunk = max(1, NORMAL_CHUNK // max(1, n_paths * n))
    for a in range(0, rows, chunk):
        b = min(rows, a + chunk)
        Z = rng.standard_normal((b - a, n_paths, n))
        for k in range(a, b):
            phi, qd, phiT, LT = step(float(d[k]))
            X = X @ phiT + Z[k - a] @ LT
            y[:, k + 1, :] = X @ CT
            if track:
                Pk = phi @ Pk @ phi.T + qd
                Pk = 0.5 * (Pk + Pk.T)
                ck = Cm @ Pk @ Cm.T
                cov_inst[k + 1] = 0.5 * (ck + ck.T)
        del Z
    num["cached_steps"] = len(cache)
    return {"y": y, "x_final": X, "P": P, "cov_stat": cov_stat, "cov_inst": cov_inst, "numerical": num}


def _warm_up(cov_inst, cov_stat, tol, start):
    """Prefix indicator up to the last sample whose largest relative output-variance deficit exceeds tol."""
    N = cov_inst.shape[0]
    wu = np.zeros(N, dtype=bool)
    if start != "rest":
        return wu
    vs = np.diag(cov_stat).copy()
    pos = vs > 0.0
    if not np.any(pos):
        return wu
    vi = np.diagonal(cov_inst, axis1=1, axis2=2)[:, pos]
    deficit = np.max((vs[pos][None, :] - vi) / vs[pos][None, :], axis=1)
    viol = np.nonzero(~(deficit <= tol))[0]          # accepting form: NaN counts as a violation
    if viol.size:
        wu[:viol[-1] + 1] = True
    return wu


def _unit_integral(A, B, C):
    """int_0^inf |H|^2 df (Hz) = C P_u C^T with A P_u + P_u A^T + B B^T / 2 = 0 (e = 1, S0 = 1/2)."""
    Pu, _ = _lyapunov(A, 0.5 * np.outer(B, B))
    return float(C @ Pu @ C)


def _white_fraction(chain, plane, band_edge_hz, unit_integral_hz):
    """(int_{f_e}^inf |H|^2 df / int_0^inf |H|^2 df, quadrature error estimate / integral); tail by adaptive
    quadrature (scipy.integrate.quad) of the log-domain chain_response with f = f_e / u, u in (0, 1]."""
    if band_edge_hz is None:
        return None, None
    fe = float(band_edge_hz)
    if not unit_integral_hz > 0.0:
        raise ValueError("the white-approximation fraction needs int_0^inf |H|^2 df > 0")
    corners = sorted({float(flt.fc_hz) for _, flt in _ic.sections(chain, plane)})
    pts = sorted({fe / fc for fc in corners if 0.0 < fe / fc < 1.0})

    def g(u):
        f = fe / u
        m = float(_ic.chain_response(chain, np.array([f]), plane).mag_db[0])
        return 10.0 ** (m / 10.0) * fe / (u * u)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        val, err = quad(g, 0.0, 1.0, points=pts or None, epsabs=0.0, epsrel=QUAD_EPSREL, limit=500)
    return float(val) / unit_integral_hz, float(err) / unit_integral_hz


def _check_white(fraction, white_tolerance, what):
    if white_tolerance is None or fraction is None:
        return
    if not fraction <= white_tolerance:
        raise ValueError(f"{what}: white-approximation error fraction {fraction:.3e} exceeds white_tolerance "
                         f"{white_tolerance:.3e} (the declared input band edge is too close to the chain band; "
                         "R6.0-12: refused)")


def _provenance():
    return MappingProxyType({"numpy": np.__version__, "scipy": scipy.__version__,
                             "realization": "fmcwsim.if_cascade.combined_state_space"})


SPLIT_ADVICE = ("split the record: continue the SAME realization with start='explicit', x0 = the previous "
                "final_state, t_s starting at the previous last instant and a NEW integer seed distinct from every "
                "previous segment's seed, recording every segment's seed (a fresh 'rest' or 'stationary' call per "
                "segment would give INDEPENDENT segments, not one realization); or reduce n_paths")


def estimated_footprint_bytes(n_samples, *, n_paths=1, outputs=1, states=1, unique_steps=None):
    """Conservative estimate (bytes) of the peak working memory of one sample_path / iq_sample_paths call, or of one
    source of observable_if (R6.4b-02). Per sample: the instants and steps (t, diff, np.unique), the outputs
    (n_paths * outputs), the instantaneous covariances (outputs^2, plus their read-only copy), the warm-up
    temporaries and the returned copies; fixed: one chunk of normals, at most MAX_CACHED_STEPS cached step sets
    (Phi, Q_d, Phi^T, L^T) and the discretization workspace. Calibrated against tracemalloc peaks in the tests
    (it must not under-count)."""
    N = int(n_samples)
    npth, p, n = int(n_paths), int(outputs), int(states)
    u = N - 1 if unique_steps is None else int(unique_steps)
    per_sample = 64 + 24 * npth * p + 24 * p * p + 24 * p
    chunk_rows = min(max(N, 1), max(1, NORMAL_CHUNK // max(1, npth * n)))
    fixed = (8 * chunk_rows * npth * n + min(max(u, 0), MAX_CACHED_STEPS) * (32 * n * n + 512)
             + 64 * npth * n + 4096 * n * n + (1 << 20))
    return int(N * per_sample + fixed)


def _check_elements(n_paths, N, p, n=1, t=None, extra_per_sample=0):
    if n_paths * N * p > MAX_OUTPUT_ELEMENTS:
        raise ValueError(f"n_paths * N * outputs = {n_paths * N * p} exceeds MAX_OUTPUT_ELEMENTS = "
                         f"{MAX_OUTPUT_ELEMENTS} (memory guard): {SPLIT_ADVICE}")
    u = None if t is None or t.size < 2 else int(np.unique(np.diff(t)).size)
    est = estimated_footprint_bytes(N, n_paths=n_paths, outputs=p, states=n, unique_steps=u) + extra_per_sample * N
    if est > MAX_FOOTPRINT_BYTES:
        raise ValueError(f"estimated peak working memory {est / 2**20:.1f} MiB exceeds MAX_FOOTPRINT_BYTES = "
                         f"{MAX_FOOTPRINT_BYTES / 2**20:.0f} MiB (memory guard): {SPLIT_ADVICE}")
    return est


def _check_x0(x0, start, n, n_paths):
    if start != "explicit":
        if x0 is not None:
            raise ValueError("x0 is used only with start='explicit'")
        return None
    if x0 is None:
        raise ValueError("start='explicit' needs x0 (e.g. the final_state of a previous call)")
    if np.iscomplexobj(x0):
        raise ValueError("x0 must be real")
    try:
        x = np.array(x0, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"x0 must be a real array: {exc}") from None
    if x.shape == (n,):
        x = np.broadcast_to(x, (n_paths, n)).copy()
    elif x.shape != (n_paths, n):
        raise ValueError(f"x0 must have shape ({n},) or ({n_paths}, {n}) (states of combined_state_space), "
                         f"got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x0 must be finite")
    return x


# ------------------------------------------------------------------------------------------------------- public API
def discretize(chain, delta_s, *, density_v_per_sqrt_hz, plane="amplifier_input") -> ExactDiscretization:
    """Exact (Phi, Q_d) of one step delta_s (s, > 0) for a white input of ONE-SIDED density e at `plane`:
    Phi = expm(A delta), Q_d = int_0^delta e^{As} B S0 B^T e^{A^T s} ds with S0 = e^2/2 (Van Loan + doublings), in
    the coordinates of if_cascade.combined_state_space(chain, plane). SYNTHETIC."""
    chain = _as_chain(chain)
    _check_plane(plane)
    e = _check_density(density_v_per_sqrt_hz)
    dl = _real_scalar(delta_s, "delta_s")
    if not dl > 0.0:
        raise ValueError(f"delta_s must be > 0, got {delta_s!r}")
    A, B, _C = _realization(chain, plane)
    s0 = 0.5 * e * e
    phi, qd, m, _dev = _discretize(A, s0 * np.outer(B, B), dl)
    return ExactDiscretization(phi=_ro_array(phi), q_d=_ro_array(qd), delta_s=dl, doublings=m,
                               intensity_s0_v2_per_hz=s0, density_v_per_sqrt_hz=e, plane=plane)


def sample_path(chain, t_s, *, density_v_per_sqrt_hz, seed, plane="amplifier_input", start=DEFAULT_START,
                band_edge_hz=None, n_paths=1, warm_up_tolerance=WARM_UP_TOLERANCE,
                white_tolerance=None, x0=None) -> SamplePath:
    """Exact Gaussian sample path(s) at the chain output of a white input noise of ONE-SIDED density
    `density_v_per_sqrt_hz` (V/sqrt(Hz)) injected at `plane` ("amplifier_input" default: the plane of e_n; "mixer":
    the mixer IF port), at the strictly increasing instants t_s (any spacing). start "rest" (D-9 default, warm_up
    indicator), "stationary", or "explicit" with x0 (shape (n,) or (n_paths, n), coordinates of
    combined_state_space; e.g. a previous final_state to continue a realization, see CONVENTIONS['start']).
    seed: non-negative integer, numpy.random.Generator(PCG64(seed)). band_edge_hz: the
    declared edge f_e of the white input band (reports the white-approximation error fraction; refused above
    white_tolerance when that is given). n_paths: independent realizations from the one generator. Refuses a chain
    that is not strictly proper from `plane` (D != 0). SYNTHETIC; noise_v kind realization."""
    chain = _as_chain(chain)
    _check_plane(plane)
    e = _check_density(density_v_per_sqrt_hz)
    seed = _check_seed(seed)
    start = _check_start(start)
    fe = _check_band_edge(band_edge_hz)
    n_paths = _check_n_paths(n_paths)
    tol = _check_tolerance(warm_up_tolerance, "warm_up_tolerance")
    wt = None if white_tolerance is None else _check_tolerance(white_tolerance, "white_tolerance")
    t = _check_times(t_s)
    A, B, C = _realization(chain, plane)
    xs = _check_x0(x0, start, A.shape[0], n_paths)
    _check_elements(n_paths, t.size, 1, A.shape[0], t)
    unit = _unit_integral(A, B, C)
    frac, ferr = _white_fraction(chain, plane, fe, unit)
    _check_white(frac, wt, "sample_path")
    rng = np.random.Generator(np.random.PCG64(seed))
    s0 = 0.5 * e * e
    r = _simulate(A, B[:, None], np.array([[s0]]), C[None, :], t, rng, start, n_paths, xs)
    y = r["y"].reshape(n_paths, t.size)              # view of the owned output (no copy, R6.4b-02)
    xf = r["x_final"]
    if n_paths == 1:
        y = y[0]
        xf = xf[0]
    var = float(r["cov_stat"][0, 0])
    inst = r["cov_inst"].reshape(t.size)
    wu = _warm_up(r["cov_inst"], r["cov_stat"], tol, start)
    num = dict(r["numerical"])
    num["unit_integral_hz"] = unit
    return SamplePath(t_s=_ro_own(t), noise_v=_ro_own(y), seed=seed, n_paths=n_paths, start=start, plane=plane,
                      density_v_per_sqrt_hz=e, intensity_s0_v2_per_hz=s0, variance_v2=var,
                      instantaneous_variance_v2=_ro_own(inst), stationary_state_covariance=_ro_array(r["P"]),
                      warm_up=_ro_own(wu), warm_up_tolerance=tol, final_state=_ro_array(xf), band_edge_hz=fe,
                      white_approximation_error_fraction=frac, white_approximation_quadrature_error=ferr,
                      numerical=_ro(num), provenance=_provenance())


def _check_iq_spectrum(s_ii, s_qq, s_iq):
    s_ii = _real_scalar(s_ii, "s_ii_v2_per_hz")
    s_qq = _real_scalar(s_qq, "s_qq_v2_per_hz")
    if s_ii < 0.0 or s_qq < 0.0:
        raise ValueError("s_ii_v2_per_hz and s_qq_v2_per_hz must be >= 0 (two-sided V^2/Hz)")
    if np.ndim(s_iq) != 0:
        raise ValueError("s_iq_v2_per_hz must be ONE constant value: a frequency-dependent cross-spectrum is refused "
                         "(joint white generation needs S_IQ real and constant over the band, R6.0-14)")
    if isinstance(s_iq, (complex, np.complexfloating)):
        if complex(s_iq).imag != 0.0:
            raise ValueError("s_iq_v2_per_hz must be REAL: a non-zero imaginary part (asymmetric RF band) has an "
                             "odd-in-f cross-spectrum with a Hilbert-kernel cross-correlation and no joint white SDE "
                             "realization; refused (R6.0-14)")
        s_iq = complex(s_iq).real
    s_iq = _real_scalar(s_iq, "s_iq_v2_per_hz")
    if not s_iq * s_iq <= s_ii * s_qq:
        raise ValueError(f"the declared spectral matrix [[S_II, S_IQ], [S_IQ, S_QQ]] is not positive semidefinite "
                         f"(S_IQ^2 = {s_iq * s_iq:.3e} > S_II S_QQ = {s_ii * s_qq:.3e})")
    return s_ii, s_qq, s_iq


def iq_sample_paths(chain_i, chain_q, t_s, *, s_ii_v2_per_hz, s_qq_v2_per_hz, s_iq_v2_per_hz, seed, plane="mixer",
                    start=DEFAULT_START, band_edge_hz=None, n_paths=1, warm_up_tolerance=WARM_UP_TOLERANCE,
                    white_tolerance=None, x0=None) -> IQSamplePaths:
    """Joint exact Gaussian I/Q sample paths at the outputs of chain_i and chain_q driven at `plane` ("mixer"
    default: the plane of the Stage 5 I/Q spectral matrix) by white inputs with the declared REAL CONSTANT
    TWO-SIDED spectral matrix [[S_II, S_IQ], [S_IQ, S_QQ]] (V^2/Hz; S_xy = FT E[x(t+tau) y(t)]). Refused for a complex
    (non-zero imaginary part) or frequency-dependent S_IQ and for a non-PSD matrix (R6.0-14). NOTE the sides: this
    function takes the TWO-SIDED Stage 5 matrix, whereas sample_path / WhiteNoiseSource take ONE-SIDED densities
    e = sqrt(2 S) (R6.4b-10). start 'explicit' with x0 (combined I-then-Q state, e.g. a previous final_state)
    continues a realization (CONVENTIONS['start']). SYNTHETIC."""
    chain_i = _as_chain(chain_i, "chain_i")
    chain_q = _as_chain(chain_q, "chain_q")
    _check_plane(plane)
    s_ii, s_qq, s_iq = _check_iq_spectrum(s_ii_v2_per_hz, s_qq_v2_per_hz, s_iq_v2_per_hz)
    seed = _check_seed(seed)
    start = _check_start(start)
    fe = _check_band_edge(band_edge_hz)
    n_paths = _check_n_paths(n_paths)
    tol = _check_tolerance(warm_up_tolerance, "warm_up_tolerance")
    wt = None if white_tolerance is None else _check_tolerance(white_tolerance, "white_tolerance")
    t = _check_times(t_s)
    Ai, Bi, Ci = _realization(chain_i, plane)
    Aq, Bq, Cq = _realization(chain_q, plane)
    ni, nq = Ai.shape[0], Aq.shape[0]
    xs = _check_x0(x0, start, ni + nq, n_paths)
    _check_elements(n_paths, t.size, 2, ni + nq, t)
    A = np.zeros((ni + nq, ni + nq))
    A[:ni, :ni] = Ai
    A[ni:, ni:] = Aq
    Bm = np.zeros((ni + nq, 2))
    Bm[:ni, 0] = Bi
    Bm[ni:, 1] = Bq
    Cm = np.zeros((2, ni + nq))
    Cm[0, :ni] = Ci
    Cm[1, ni:] = Cq
    W = np.array([[s_ii, s_iq], [s_iq, s_qq]])
    fracs, ferrs = {}, {}
    for br, ch, (Ax, Bx, Cx) in (("I", chain_i, (Ai, Bi, Ci)), ("Q", chain_q, (Aq, Bq, Cq))):
        fr, er = _white_fraction(ch, plane, fe, _unit_integral(Ax, Bx, Cx))
        _check_white(fr, wt, f"iq_sample_paths branch {br}")
        fracs[br], ferrs[br] = fr, er
    rng = np.random.Generator(np.random.PCG64(seed))
    r = _simulate(A, Bm, W, Cm, t, rng, start, n_paths, xs)
    yi = np.ascontiguousarray(r["y"][:, :, 0])
    yq = np.ascontiguousarray(r["y"][:, :, 1])
    del r["y"]
    xf = r["x_final"]
    if n_paths == 1:
        yi, yq, xf = yi[0], yq[0], xf[0]
    cs = r["cov_stat"]
    vi, vq, cv = float(cs[0, 0]), float(cs[1, 1]), float(0.5 * (cs[0, 1] + cs[1, 0]))
    corr = cv / math.sqrt(vi * vq) if vi > 0.0 and vq > 0.0 else math.nan
    wu = _warm_up(r["cov_inst"], cs, tol, start)
    return IQSamplePaths(t_s=_ro_own(t), i_v=_ro_own(yi), q_v=_ro_own(yq), seed=seed, n_paths=n_paths,
                         start=start, plane=plane, s_ii_v2_per_hz=s_ii, s_qq_v2_per_hz=s_qq, s_iq_v2_per_hz=s_iq,
                         variance_i_v2=vi, variance_q_v2=vq, covariance_iq_v2=cv, correlation_iq=corr,
                         instantaneous_covariance_v2=_ro_own(r["cov_inst"]),
                         stationary_state_covariance=_ro_array(r["P"]), warm_up=_ro_own(wu),
                         warm_up_tolerance=tol, final_state=_ro_array(xf), band_edge_hz=fe,
                         white_approximation_error_fraction=_ro(fracs), white_approximation_quadrature_error=_ro(ferrs),
                         numerical=_ro(r["numerical"]), provenance=_provenance())


def amplifier_source(chain, name="IF amplifier e_n") -> WhiteNoiseSource:
    """The amplifier input-referred noise of an IFChain as a WhiteNoiseSource (plane 'amplifier_input', density
    chain.e_n_v_per_sqrt_hz, category 'amplifier'). SYNTHETIC; EXAMPLE value."""
    chain = _as_chain(chain)
    return WhiteNoiseSource(name=name, plane="amplifier_input", density_v_per_sqrt_hz=chain.e_n_v_per_sqrt_hz,
                            category="amplifier")


def _check_sources(sources):
    if isinstance(sources, WhiteNoiseSource):
        sources = (sources,)
    if not isinstance(sources, (tuple, list)) or not sources or not all(
            isinstance(s, WhiteNoiseSource) for s in sources):
        raise ValueError("sources must be a non-empty tuple of WhiteNoiseSource")
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        raise ValueError(f"source names must be unique, got {names}")
    return tuple(sources)


def white_output_variance(chain, sources, *, white_tolerance=None) -> OutputVariance:
    """sigma_out^2 (V^2) at the chain output of independent white sources: sum_s e_s^2 int_0^inf |H_{plane_s}|^2 df
    by Lyapunov on if_cascade.combined_state_space (kind expected_value), per source, with the white-approximation
    error fraction of every source that declares a band edge (refused above white_tolerance when given). SYNTHETIC."""
    chain = _as_chain(chain)
    sources = _check_sources(sources)
    wt = None if white_tolerance is None else _check_tolerance(white_tolerance, "white_tolerance")
    per, units_, fr, fe_ = {}, {}, {}, {}
    for s in sources:
        A, B, C = _realization(chain, s.plane)
        u = _unit_integral(A, B, C)
        per[s.name] = float(s.density_v_per_sqrt_hz) ** 2 * u
        units_[s.name] = u
        f, er = _white_fraction(chain, s.plane, s.band_edge_hz, u)
        _check_white(f, wt, f"white_output_variance source {s.name!r}")
        fr[s.name], fe_[s.name] = f, er
    cats = tuple(sorted({s.category for s in sources}))
    return OutputVariance(variance_v2=float(sum(per.values())), per_source_v2=_ro(per), unit_integral_hz=_ro(units_),
                          white_approximation_error_fraction=_ro(fr), white_approximation_quadrature_error=_ro(fe_),
                          included_noise=tuple(s.name for s in sources), categories=cats)


def observable_if(chain, t_s, deterministic, *, sources, seed, deterministic_provenance, deterministic_kind=None,
                  start=DEFAULT_START, warm_up_tolerance=WARM_UP_TOLERANCE, white_tolerance=None) -> ObservableIF:
    """ONE observable realization at the chain output: deterministic filtered signal + filtered noise of the
    independent white `sources` (drawn in order from numpy.random.Generator(PCG64(seed))). `deterministic`: a real
    (N,) array at t_s (kind `deterministic_kind`, default 'deterministic_value'), or a result object with `output_v`
    (and `t_s`, which must equal t_s; its kinds['output_v'] and warm_up are carried). The caller states that the
    deterministic signal is at the same chain output (`deterministic_provenance`, required). Non-finite deterministic
    samples stay masked (NaN). SYNTHETIC; observable_v kind realization."""
    chain = _as_chain(chain)
    sources = _check_sources(sources)
    seed = _check_seed(seed)
    if not isinstance(start, str) or start not in OBSERVABLE_STARTS:
        raise ValueError(f"observable_if start must be one of {OBSERVABLE_STARTS}, got {start!r} (several sources "
                         "have several states; split calls give INDEPENDENT realizations)")
    tol = _check_tolerance(warm_up_tolerance, "warm_up_tolerance")
    wt = None if white_tolerance is None else _check_tolerance(white_tolerance, "white_tolerance")
    t = _check_times(t_s)
    n_max = max(_realization(chain, s.plane)[0].shape[0] for s in sources)
    _check_elements(1, t.size, 1, n_max, t, extra_per_sample=48)   # + noise sum, det, obs, masks
    if not isinstance(deterministic_provenance, str) or not deterministic_provenance.strip():
        raise ValueError("deterministic_provenance must be a non-empty string (which result, which chain, which plane)")
    det_wu = None
    obj_kind = None
    if hasattr(deterministic, "output_v"):
        if hasattr(deterministic, "t_s") and not np.array_equal(np.asarray(deterministic.t_s, float), t):
            raise ValueError("the deterministic result's t_s differs from t_s")
        kinds = getattr(deterministic, "kinds", None)
        if kinds is not None and "output_v" in kinds:
            obj_kind = kinds["output_v"]
        if hasattr(deterministic, "warm_up"):
            det_wu = _ro_array(np.asarray(deterministic.warm_up, dtype=bool))
        det = deterministic.output_v
    else:
        det = deterministic
    if np.iscomplexobj(det):
        raise ValueError("the deterministic signal must be a REAL voltage array (one branch); complex refused")
    try:
        det = np.array(det, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"the deterministic signal must be a real array: {exc}") from None
    if det.shape != t.shape:
        raise ValueError(f"the deterministic signal has shape {det.shape}, expected {t.shape} (one value per t_s)")
    kind = deterministic_kind if deterministic_kind is not None else (obj_kind or "deterministic_value")
    if kind not in DETERMINISTIC_KINDS:
        raise ValueError(f"deterministic kind must be one of {DETERMINISTIC_KINDS}, got {kind!r}")
    if obj_kind is not None and deterministic_kind is not None and obj_kind != deterministic_kind:
        raise ValueError(f"deterministic_kind {deterministic_kind!r} contradicts the result's kind {obj_kind!r}")
    rng = np.random.Generator(np.random.PCG64(seed))
    noise = np.zeros(t.size)
    wu = np.zeros(t.size, dtype=bool)
    per, fr, fq = {}, {}, {}
    for s in sources:
        A, B, C = _realization(chain, s.plane)
        f, er = _white_fraction(chain, s.plane, s.band_edge_hz, _unit_integral(A, B, C))
        _check_white(f, wt, f"observable_if source {s.name!r}")
        fr[s.name], fq[s.name] = f, er
    for s in sources:                                  # all refusals before any draw
        A, B, C = _realization(chain, s.plane)
        s0 = 0.5 * float(s.density_v_per_sqrt_hz) ** 2
        r = _simulate(A, B[:, None], np.array([[s0]]), C[None, :], t, rng, start, 1)
        noise += r["y"][0, :, 0]
        per[s.name] = float(r["cov_stat"][0, 0])
        wu |= _warm_up(r["cov_inst"], r["cov_stat"], tol, start)
        del r
    f_tot, _q_tot = _aggregate_fraction(per, fr, fq)
    masked = ~np.isfinite(det)
    obs = det + noise
    obs[masked] = np.nan
    kinds = dict(deterministic_v=kind, noise_v="realization", observable_v="realization", masked="indicator",
                 noise_warm_up="indicator", deterministic_warm_up="indicator", noise_variance_v2="expected_value",
                 per_source_v2="expected_value", seed="parameter", t_s="coordinate",
                 white_approximation_error_fraction="estimate", white_approximation_quadrature_error="estimate",
                 white_approximation_error_fraction_total="estimate")
    return ObservableIF(t_s=_ro_own(t), deterministic_v=_ro_own(det), noise_v=_ro_own(noise),
                        observable_v=_ro_own(obs), masked=_ro_own(masked), noise_warm_up=_ro_own(wu),
                        deterministic_warm_up=det_wu, noise_variance_v2=float(sum(per.values())), per_source_v2=_ro(per),
                        white_approximation_error_fraction=_ro(fr), white_approximation_quadrature_error=_ro(fq),
                        white_approximation_error_fraction_total=f_tot,
                        sources=sources, seed=seed, start=start, deterministic_provenance=deterministic_provenance,
                        kinds=MappingProxyType(kinds))


def _aggregate_fraction(per, fr, fq):
    """Variance-weighted white-approximation fraction F = sum_s f_s v_s / sum_s v_s (f_s = 0 for a source white to
    infinity by declaration) and its quadrature error; (None, None) when no source declares a band edge."""
    if all(f is None for f in fr.values()):
        return None, None
    tot = float(sum(per.values()))
    if not tot > 0.0:
        return None, None
    F = sum(fr[k] * per[k] for k in per if fr[k] is not None) / tot
    E = sum(fq[k] * per[k] for k in per if fq.get(k) is not None) / tot
    return float(F), float(E)


# ------------------------------------------------------------------------------------------------------- filtered SNR
def _noise_variance(chain, noise, white_tolerance, branch):
    """dict(var, included, cats, prov, per_source, band_edges, fractions, quad errors, F, F_err, known) from
    WhiteNoiseSources (Lyapunov here) or a DeclaredNoiseVariance (R6.4b-01: the fractions are carried)."""
    if isinstance(noise, DeclaredNoiseVariance):
        f = noise.white_approximation_error_fraction
        f = None if f is None else float(f)
        _check_white(f, white_tolerance, f"filtered_snr branch {branch} declared variance")
        return dict(var=float(noise.variance_v2), included=tuple(noise.included_noise),
                    cats=tuple(noise.categories), prov=noise.provenance, per_source=None, band_edges=None,
                    fractions=None, quad=None, F=f, F_err=None, known=f is not None, declared=True)
    if noise is None:
        raise ValueError(f"noise for branch {branch} is required (WhiteNoiseSource tuple or DeclaredNoiseVariance)")
    ov = white_output_variance(chain, noise, white_tolerance=white_tolerance)
    srcs = _check_sources(noise)
    F, E = _aggregate_fraction(dict(ov.per_source_v2), dict(ov.white_approximation_error_fraction),
                               dict(ov.white_approximation_quadrature_error))
    return dict(var=ov.variance_v2, included=ov.included_noise, cats=ov.categories, prov=ov.provenance,
                per_source=ov.per_source_v2, band_edges=_ro({s.name: s.band_edge_hz for s in srcs}),
                fractions=ov.white_approximation_error_fraction, quad=ov.white_approximation_quadrature_error,
                F=F, F_err=E, known=True, declared=False)


def _white_summary(named_infos):
    """(label text, F, F_err) over the branches: F = sum_b F_b v_b / sum_b v_b (F_b = 0 for a branch whose sources
    are all white to infinity); UNKNOWN (None) when a declared variance has no fraction."""
    has_edge = any(i["F"] is not None for _, i in named_infos)
    unknown = [br for br, i in named_infos if not i["known"]]
    if not has_edge and not unknown:
        return ("white-input model: every included source is white over all frequencies by declaration (no band "
                "edge declared)"), None, None
    per_txt = []
    for br, i in named_infos:
        if i["declared"]:
            per_txt.append(f"{br}: declared variance, fraction "
                           + ("UNKNOWN (not declared)" if i["F"] is None else f"{i['F']:.6g} (declared)"))
        else:
            items = [f"{k} f_e = {i['band_edges'][k]:.6g} Hz -> {i['fractions'][k]:.6g}"
                     for k in i["fractions"] if i["fractions"][k] is not None]
            per_txt.append(f"{br}: " + ("; ".join(items) if items else "no band edge (white to infinity)"))
    if unknown:
        return ("white-input model over all frequencies with declared band edges; variance-weighted "
                f"white-approximation error fraction UNKNOWN (declared variance without fraction: "
                f"{', '.join(unknown)}); per branch: {' | '.join(per_txt)}"), None, None
    tot = sum(i["var"] for _, i in named_infos)
    if not tot > 0.0:
        return "white-input model; total noise variance 0 (fraction undefined)", None, None
    F = sum((i["F"] or 0.0) * i["var"] for _, i in named_infos) / tot
    E = sum((i["F_err"] or 0.0) * i["var"] for _, i in named_infos) / tot
    gain = (1.0 / (1.0 - F)) if F < 1.0 else math.inf
    return (f"white-input model over all frequencies: the noise variance OVERESTIMATES a white-on-[0, f_e] input "
            f"by the variance-weighted white-approximation error fraction F = {F:.6g} (quadrature error {E:.2g}); "
            f"with white-on-[0, f_e] inputs the SNR would be larger by 1/(1 - F) = {gain:.6g} "
            f"({_db(gain) if math.isfinite(gain) else math.inf:.3f} dB); per branch: {' | '.join(per_txt)}"), \
        float(F), float(E)


def _complex_scalar(x, name):
    if isinstance(x, bool) or np.ndim(x) != 0:
        raise ValueError(f"{name} must be one number, got {x!r}")
    try:
        c = complex(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {x!r}") from None
    if not (math.isfinite(c.real) and math.isfinite(c.imag)):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return c


def _excluded(lo, included_categories, extra):
    out = list(ALWAYS_EXCLUDED)
    if lo == "swept":
        out.append(SWEPT_CONVERTED_EXCLUDED)
    for c in NOISE_CATEGORIES:
        if c not in included_categories and not (lo == "swept" and c == "converted_rf"):
            out.append(f"{c} noise (not supplied)")
    for x in extra:
        if not isinstance(x, str) or not x.strip():
            raise ValueError("excluded_noise entries must be non-empty strings")
        if x not in out:
            out.append(x)
    return tuple(out)


def _snr_label(lo, case, branches, included, excluded, white_text):
    head = "additive-noise-only FMCW (swept LO) filtered SNR" if lo == "swept" else "filtered SNR (CW LO)"
    what = {"tone": "beat tone in steady state", "dc": "DC component"}.get(case, case)
    br = "I/Q pair (S_I + S_Q)/(N_I + N_Q), FULL-g convention" if branches == "iq" else "real channel"
    return (f"{head}, {what}, {br}, at the chain output (signal from the mixer IF port, powers referred to R_IF); "
            f"includes: {'; '.join(included)}; excludes: {'; '.join(excluded)}; {white_text}; partial SNR, NOT the "
            f"total receiver SNR (D-2)")


def _not_evaluated(case, lo, branches, reason, r_if, f_b, included, cats, excluded, iq_conv):
    label = (f"{NOT_EVALUATED}: {reason}; excludes: {'; '.join(excluded)}")
    return FilteredSNR(status=NOT_EVALUATED, reason=reason, case=case, lo=lo, branches=branches, snr=None,
                       snr_db=None, signal_power_w=None, noise_power_w=None, noise_variance_v2=None,
                       per_branch=MappingProxyType({}), included_noise=tuple(included), included_categories=tuple(cats),
                       excluded_noise=tuple(excluded), snr_label=label, r_if_ohm=r_if, f_b_hz=f_b,
                       iq_convention=iq_conv)


def _db(x):
    return 10.0 * math.log10(x) if x > 0.0 else -math.inf


def filtered_snr(chain, *, case, lo, r_if_ohm, noise=None, f_b_hz=None, amplitude_v=None, dc_v=None,
                 leakage_dc_v=None, chain_q=None, amplitude_q_v=None, dc_q_v=None, leakage_dc_q_v=None, noise_q=None,
                 excluded_noise=(), white_tolerance=None) -> FilteredSNR:
    """Filtered SNR at the chain output (R6.0-06, D4.5), powers referred to R_IF (r_if_ohm > 0).

    case 'tone' (f_b_hz != 0, steady state stated by the caller): S = |H(|f_b|) c|^2 / (2 R_IF), c = amplitude_v the
    complex peak phasor at the mixer IF port; case 'dc': S = (H(0) d_DC)^2 / R_IF, d_DC = dc_v (the Stage 5 DC value);
    leakage_dc_v (optional) is filtered and reported separately (leakage_dc_output_v), NEVER as signal. N = sigma^2 /
    R_IF with sigma^2 from `noise`: a tuple of WhiteNoiseSource (Lyapunov here) or a DeclaredNoiseVariance (caller's
    value with provenance). I/Q: give chain_q, amplitude_q_v / dc_q_v and noise_q: per-branch SNR and the pair
    (S_I + S_Q)/(N_I + N_Q), FULL-g convention stated. case 'cw_respiration' and 'swept_lo_converted', and lo = 'swept'
    with converted_rf noise included: NOT EVALUATED with the reason. lo in ('cw', 'swept'). SYNTHETIC."""
    if not isinstance(case, str) or case not in SNR_CASES:
        raise ValueError(f"case must be one of {SNR_CASES}, got {case!r}")
    if not isinstance(lo, str) or lo not in LO_KINDS:
        raise ValueError(f"lo must be one of {LO_KINDS}, got {lo!r}")
    if case in CASE_LO and lo != CASE_LO[case]:
        raise ValueError(f"case {case!r} implies lo = {CASE_LO[case]!r}, got lo = {lo!r}: contradictory inputs "
                         "refused (R6.4b-06)")
    r_if = _real_scalar(r_if_ohm, "r_if_ohm")
    if not r_if > 0.0:
        raise ValueError(f"r_if_ohm must be > 0, got {r_if_ohm!r}")
    if not isinstance(excluded_noise, (tuple, list)):
        raise ValueError("excluded_noise must be a tuple of strings")
    chain = _as_chain(chain)
    iq = chain_q is not None
    branches = "iq" if iq else "real"
    iq_conv = FULL_G_CONVENTION if iq else None
    if iq:
        chain_q = _as_chain(chain_q, "chain_q")
    elif any(x is not None for x in (amplitude_q_v, dc_q_v, leakage_dc_q_v, noise_q)):
        raise ValueError("amplitude_q_v, dc_q_v, leakage_dc_q_v and noise_q need chain_q (I/Q)")
    wt = None if white_tolerance is None else _check_tolerance(white_tolerance, "white_tolerance")
    f_b = None
    if f_b_hz is not None:
        f_b = _real_scalar(f_b_hz, "f_b_hz")
    if case in ("cw_respiration", "swept_lo_converted"):
        reason = REASON_CW_RESPIRATION if case == "cw_respiration" else REASON_SWEPT_CONVERTED
        exc = _excluded(lo, (), excluded_noise)
        return _not_evaluated(case, lo, branches, reason, r_if, f_b, (), (), exc, iq_conv)
    # signal parameters
    if case == "tone":
        if f_b is None or f_b == 0.0:
            raise ValueError("case 'tone' needs f_b_hz != 0 (a beat tone; use case 'dc' for f_b = 0)")
        if dc_v is not None or dc_q_v is not None:
            raise ValueError("dc_v / dc_q_v apply to case 'dc' only")
        sig_i = _complex_scalar(amplitude_v, "amplitude_v") if amplitude_v is not None else None
        if sig_i is None:
            raise ValueError("case 'tone' needs amplitude_v (complex peak phasor c at the mixer IF port, V)")
        sig_q = None
        if iq:
            if amplitude_q_v is None:
                raise ValueError("I/Q case 'tone' needs amplitude_q_v")
            sig_q = _complex_scalar(amplitude_q_v, "amplitude_q_v")
    else:  # dc
        if f_b is not None and f_b != 0.0:
            raise ValueError("case 'dc' has f_b_hz = 0 (or None)")
        if amplitude_v is not None or amplitude_q_v is not None:
            raise ValueError("amplitude_v / amplitude_q_v apply to case 'tone' only")
        if dc_v is None:
            raise ValueError("case 'dc' needs dc_v (the Stage 5 DC value d_DC at the mixer IF port, V)")
        sig_i = _real_scalar(dc_v, "dc_v")
        sig_q = None
        if iq:
            if dc_q_v is None:
                raise ValueError("I/Q case 'dc' needs dc_q_v")
            sig_q = _real_scalar(dc_q_v, "dc_q_v")
    lk_i = None if leakage_dc_v is None else _real_scalar(leakage_dc_v, "leakage_dc_v")
    lk_q = None if leakage_dc_q_v is None else _real_scalar(leakage_dc_q_v, "leakage_dc_q_v")
    # noise
    ni_ = _noise_variance(chain, noise, wt, "I" if iq else "real")
    var_i, prov_i = ni_["var"], ni_["prov"]
    included = list(ni_["included"])
    cats = set(ni_["cats"])
    infos = [("I" if iq else "real", ni_)]
    if iq:
        nq_ = _noise_variance(chain_q, noise_q, wt, "Q")
        var_q, prov_q = nq_["var"], nq_["prov"]
        included += [x for x in nq_["included"] if x not in included]
        cats |= set(nq_["cats"])
        infos.append(("Q", nq_))
    cats = tuple(sorted(cats))
    exc = _excluded(lo, cats, excluded_noise)
    if lo == "swept" and "converted_rf" in cats:
        return _not_evaluated(case, lo, branches, REASON_SWEPT_CONVERTED, r_if, f_b, included, cats, exc, iq_conv)
    white_text, F_all, F_err = _white_summary(infos)
    if wt is not None and F_all is not None:
        _check_white(F_all, wt, "filtered_snr aggregate")

    def wfields(info):
        return {"per_source_v2": info["per_source"], "band_edges_hz": info["band_edges"],
                "white_approximation_error_fraction": info["F"],
                "white_approximation_error_fraction_per_source": info["fractions"],
                "white_approximation_quadrature_error": info["F_err"]}

    def branch(ch, sig, var, lk, prov):
        if case == "tone":
            h = complex(_ic.chain_response(ch, np.array([abs(f_b)]), "mixer").h[0])
            s_w = abs(h * sig) ** 2 / (2.0 * r_if)
        else:
            h = complex(_ic.chain_response(ch, np.array([0.0]), "mixer").h[0])
            s_w = (h.real * sig) ** 2 / r_if
        h0 = complex(_ic.chain_response(ch, np.array([0.0]), "mixer").h[0]).real
        lk_out = None if lk is None else h0 * lk
        n_w = var / r_if
        snr = (s_w / n_w) if n_w > 0.0 else (math.inf if s_w > 0.0 else math.nan)
        return {"signal_power_w": s_w, "noise_variance_v2": var, "noise_power_w": n_w, "snr": snr,
                "h_signal": h, "leakage_dc_output_v": lk_out,
                "leakage_dc_power_w": None if lk_out is None else lk_out * lk_out / r_if,
                "noise_provenance": prov}

    per = {}
    if iq:
        bi = branch(chain, sig_i, var_i, lk_i, prov_i)
        bq = branch(chain_q, sig_q, var_q, lk_q, prov_q)
        bi.update(wfields(ni_))
        bq.update(wfields(nq_))
        per = {"I": MappingProxyType(bi), "Q": MappingProxyType(bq)}
        s_tot = bi["signal_power_w"] + bq["signal_power_w"]
        n_tot = bi["noise_power_w"] + bq["noise_power_w"]
        v_tot = var_i + var_q
    else:
        b = branch(chain, sig_i, var_i, lk_i, prov_i)
        b.update(wfields(ni_))
        per = {"real": MappingProxyType(b)}
        s_tot, n_tot, v_tot = b["signal_power_w"], b["noise_power_w"], var_i
    snr = (s_tot / n_tot) if n_tot > 0.0 else (math.inf if s_tot > 0.0 else math.nan)
    return FilteredSNR(status=EVALUATED, reason=None, case=case, lo=lo, branches=branches, snr=snr,
                       snr_db=_db(snr) if math.isfinite(snr) else (math.inf if snr == math.inf else math.nan),
                       signal_power_w=s_tot, noise_power_w=n_tot, noise_variance_v2=v_tot,
                       per_branch=MappingProxyType(per), included_noise=tuple(included), included_categories=cats,
                       excluded_noise=exc, snr_label=_snr_label(lo, case, branches, included, exc, white_text),
                       r_if_ohm=r_if, f_b_hz=f_b, white_approximation_error_fraction=F_all,
                       white_approximation_quadrature_error=F_err, iq_convention=iq_conv)
