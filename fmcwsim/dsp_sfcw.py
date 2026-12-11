"""Stage 8 extension E8b-1 - SFCW (stepped-frequency) RANGE PROCESSING from the DIGITALIZED record. SYNTHETIC.

Notes: build_ext/E8b/IMPLEMENTATION_NOTES.md. Consumes ONLY a `dsp_record.SampledRecord` (an I/Q pair z = level_i + j level_q, or a
real channel under an explicit policy) and a declared `SfcwPlan` (the waveform DESIGN: f0, df, N, T_step, phase convention, the
dwell-selection policy and the maximum range of interest). It never receives a true range, velocity or displacement; ground truth
is used only by the tests, after the estimate.

SIGNED CONVENTIONS (verified against the Stage 5 I/Q output of the existing `waveform.SteppedFrequencyWaveform`; pinned by tests).
    Stationary target at range R (round trip tau = 2 R / c), same-dwell echo (u >= tau after the dwell start): the complex mixer
    output of step k is the constant  z_k = a_k exp(-j 2 pi f_k tau + j theta_c) = a_k exp(-j 4 pi f_k R / c + j theta_c),
    f_k = f0 + k df, theta_c = the constant phase of the chain (insertion phase, reflection, ...). The step-to-step phase
    increment is -4 pi df R / c (NEGATIVE: the phase of z_k decreases with k for R > 0; measured as the slope of the unwrapped
    phase across steps, independent of any range formula). With
        p[m] = (1 / sum w) sum_k w_k z_k exp(+j 2 pi k m / M)       (IDFT across steps, window w, M >= N, zero padding at the END)
    a target gives its peak at  m / M = 2 df R / c, i.e.  R_m = c m / (2 M df), m = 0 .. M-1  (a bin-centred target of amplitude A reads A).
    IDFT_SIGN = +1, STEP_PHASE_SIGN = -1 are the constants pinned by the tests.
The CONVENTION OF THE GENERATOR ('continuous' / 'coherent' / 'reset') DOES NOT change the settled value of a dwell: in the part of a
dwell where the echo comes from the SAME dwell (u >= tau + the net receiver delay), phi_echo - phi_TX = -2 pi f_k tau for the three
conventions (DERIVED: all of them make the phase within a dwell 2 pi f_k times a time plus a dwell constant, and the constant
cancels in the difference; confirmed on the Stage 5 output to rounding). The convention matters only in the first tau of each dwell
(echo of the PREVIOUS dwell): `cross_dwell_phase_rad` gives the three DERIVED transition phases, which contain a beat at -df and are
NOT a per-dwell constant. Hence the declared convention is used (i) to validate the plan, (ii) in the REFUSAL when the declared
settle time does not clear the transition (the dwell phase offset is then not removable, whatever the convention), (iii) to
state the transition phase. A processor for another receiver architecture (a reference not derived from the transmitted dwell) would
need a convention-dependent offset: REFUSED here as not modelled.

DWELL SELECTION POLICY (explicit, reported, never silent). For every dwell j (step k = j mod N, sweep n = j div N) the settled window is
u in [settle_s, T_step - tail_guard_s) with u = t - t_origin - j T_step (declared t_origin: the generator's t = 0 is the start of step 0 of
sweep 0). settle_s must clear the settled-window start of the chain, DERIVED from the two paths: the echo seen at the mixer at dwell-local time u
left the transmitter at u - tau - tau_rx and the LO is the transmitter delayed by tau_lo, so both belong to the SAME dwell only for
u >= max(2 R_max / c + tau_rx, tau_lo). With the pair declared (`rx_delay_s`, `lo_delay_s`) that maximum is the rule; with only the NET
|tau_rx - tau_lo| declared (`extra_delay_s`) the rule is 2 R_max / c + extra_delay_s, which is sufficient only when one of the two
delays is zero (the other equals extra_delay_s); declare the pair when both are non-zero (+ the settling time of any IF filter,
declared by the caller inside settle_s): otherwise REFUSED (`settle_s`). A net delay offsets every reported range by
c (tau_rx - tau_lo) / 2 (NOT corrected; stated in the conditions of every profile). A dwell is USED iff its whole window lies inside the record (window start >= t_first and window end <=
t_last + 1/f_s), it has >= min_samples_per_dwell samples, it does not overlap the leading `n_warm_up` samples of the record (the
Stage 6 chain at rest at t0; UNKNOWN count -> reported, nothing excluded), and it holds no saturated sample. Samples within 16 eps of a
dwell boundary are ambiguous and are dropped from every dwell (counted). z_k = the mean of the samples of the window (complex); the
within-window rms scatter is reported (an indicator: a settling remnant, a moving target or quantization). Excluded dwells are NEVER
filled or interpolated: with `allow_gapped=True` they get weight 0 (a gapped aperture: higher sidelobes, reported); otherwise REFUSED
(`steps`). Several sweeps: 'first_complete' (default) uses the first sweep with all steps; 'sweep_index'; 'mean' (coherent mean over
the sweeps: only for a declared stationary scene, `assume_stationary=True`).

RESOLUTION AND AMBIGUITY (exact relations of the DFT across steps): synthetic bandwidth B_s = N df; resolution CELL c / (2 N df)
(Rayleigh-type spacing = bin spacing of the unpadded IDFT); BIN SPACING of the padded profile c / (2 M df) (a grid, NOT a
resolution); window-broadened -3 dB WIDTH = (window width in bins of 1/N) x c / (2 N df); unambiguous range c / (2 df) (a target
beyond it folds). Zero padding never improves resolution (`zero_padding_improves_resolution` is False in every result).
RANGE-DOPPLER COUPLING (first order in v/c, DERIVED; tested on Stage 5): a target with R(t) = R0 + v t (v > 0 receding) seen in the dwell
at time t_k = t_ref + k T_step gives z_k ~ exp(-j 4 pi f_k R(t_k) / c); the peak sits at
    R_peak = R(t_c) + v T_step (f0 + k_w df) / df,   t_c = reference time of the centroid step k_w of the window weights,
(k_w = (N - 1)/2 for a symmetric window of the N steps, N/2 for the PERIODIC Hann / Hamming / Blackman of dsp_window; f0 + k_w df is
the step frequency there, f_c = f0 + (N - 1) df / 2 for k_w = (N - 1)/2), i.e. a bias  v T_step f_c / df  (a receding target looks
FARTHER; the lab-like example 0.1 m per m/s), plus a quadratic phase -4 pi df v T_step (k - k_w)^2 / c that defocuses the profile
(`defocus_edge_phase_rad`). Neglected in the formula (tested to the stated budget): the exact delay 2R/(c + v) (relative v/c) and the
amplitude taper a_k ~ 1/R(t_k)^2 along the sweep, which moves the centroid by (dln a/dk) Var_w(k) steps. Neither the bias nor the
defocus is corrected: velocity is not an input of the processor.
REAL CHANNEL: a real record is x_k = Re z_k = a_k cos(.): its profile is conjugate-symmetric, p[M - m] = conj(p[m]); every target
at R has a mirror at c/(2 df) - R and the sign of the phase slope is lost. REFUSED by default (`record`); `iq_policy='real_mirror'` returns the
two-sided profile with `ghost_free_range_m` = c / (4 df): only R < that is interpretable AND only if no target lies beyond it.

CLASSIFICATION. exact relation: z_k algebra, DFT bin / cell relations, conjugate symmetry of a real record; model approximation: point
targets, a_k independent of the dwell content, first order in v/c; numerical discretization: floating-point FFT, golden-section peak
refinement of the exact windowed sum; educational simplification: no per-step amplitude / phase calibration of the chain (a_k
variation with f_k and the constant theta_c stay in the profile), stop-and-go within a dwell for moving targets.
Everything is SYNTHETIC; no hardware claim; laboratory values UNKNOWN.

LITERATURE. Richards 2nd ed. Section 4.8, PDF pp. 294-300 (as cited in waveform.SteppedFrequencyWaveform): the resolution
c / (2 M dF) of a stepped-frequency burst, eq. (4.131) VERIFIED visually in project notes; the processing here is DERIVED in-project and
checked against the Stage 5 output; no text is copied.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import dsp_radar as _rad
from . import dsp_record as _rec
from . import dsp_spectrum as _sp
from . import dsp_window as _win

LABEL = "SYNTHETIC"
C0 = _rad.C0
PHASE_CONVENTIONS = ("continuous", "coherent", "reset")
IDFT_SIGN = +1
STEP_PHASE_SIGN = -1
COMBINE_POLICIES = ("first_complete", "sweep_index", "mean")
IQ_POLICIES = ("require_iq", "real_mirror")
BOUNDARY_TOL_EPS = 16.0
SCATTER_FLOOR_RATIO = 6.0               # EMPIRICAL: scatter > ratio x quantization floor -> `scatter_exceeds_floor`
STATUS = ("used", "partial_coverage", "too_few_samples", "warm_up", "saturated", "not_covered")
SCOPE = ("Stage 8 extension E8b-1: SFCW range processing of the digitalized I/Q record (dwell selection, step vector, windowed "
         "IDFT across steps, resolution / ambiguity / range-Doppler coupling); stationary-scene model with a first-order moving "
         "target bias; no clutter, no detection threshold, no calibration of the chain")
VALIDITY_NOTE = ("model: constant z_k per settled dwell (stationary point targets, echo from the same dwell); a_k carries the chain "
                 "amplitude / phase vs frequency (not calibrated); results are ESTIMATES on a finite, quantized, windowed record; "
                 "input_certified is carried from the record and never promoted; a net receiver / LO delay offsets every range by "
                 "c (tau_rx - tau_lo) / 2 and is never corrected (see the conditions); laboratory values UNKNOWN")
CONVENTIONS = MappingProxyType({
    "step_value": "z_k = a_k exp(-j 4 pi f_k R / c + j theta_c) per settled dwell; phase slope across steps = -4 pi df R / c",
    "idft": "p[m] = sum_k w_k z_k exp(+j 2 pi k m / M) / sum w; R_m = c m / (2 M df); amplitude of a bin-centred target reads A",
    "convention": "'continuous' / 'coherent' / 'reset' give the SAME settled z_k; they differ only in the first tau of a dwell",
    "dwell_window": "u in [settle_s, T_step - tail_guard_s); settle_s >= max(2 R_max / c + tau_rx, tau_lo) with the pair declared, "
                    "else 2 R_max / c + extra_delay_s (net; exact only if one delay is 0); declared incl. filter settling",
    "delay_offset": "a net receiver / LO delay offsets every range by c (tau_rx - tau_lo) / 2; declared, never corrected",
    "resolution": "cell c/(2 N df); bin spacing c/(2 M df) (grid); -3 dB width window dependent; unambiguous c/(2 df)",
    "coupling": "R_peak = R(t_c) + v T_step f_c / df (first order); v > 0 receding appears farther",
    "real_channel": "conjugate-symmetric profile: mirror at c/(2 df) - R; refused unless iq_policy='real_mirror'",
    "missing_dwells": "weight 0, never filled or interpolated; counted and reported"})
UNITS = MappingProxyType({
    "profile": "same unit as the record samples (V), complex amplitude of a bin-centred target", "range_axis_m": "m",
    "signed_range_axis_m": "m (ranges beyond c/(4 df) wrapped to negative: ambiguity of the periodic profile)",
    "bin_spacing_m": "m (grid of the padded IDFT)", "resolution_cell_m": "m (c / (2 N df))",
    "mainlobe_width_3db_m": "m", "unambiguous_range_m": "m (c / (2 df))", "ghost_free_range_m": "m",
    "coupling_bias_m_per_mps": "m per (m/s) (T_step f_c / df)", "z_steps": "V (complex), NaN where excluded",
    "dwell_scatter": "V (rms about the dwell mean)", "weights": "1"})
KINDS = MappingProxyType({
    "profile": "estimate", "range_axis_m": "coordinate", "signed_range_axis_m": "coordinate",
    "bin_spacing_m": "parameter", "resolution_cell_m": "parameter", "mainlobe_width_3db_m": "indicator",
    "unambiguous_range_m": "parameter", "ghost_free_range_m": "parameter", "coupling_bias_m_per_mps": "model_prediction",
    "z_steps": "estimate", "dwell_scatter": "indicator", "weights": "parameter", "selection": "indicator",
    "peak_range_m": "estimate", "peak_amplitude_v": "estimate"})


class SfcwRefusal(ValueError):
    """A case dsp_sfcw does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _num(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise SfcwRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise SfcwRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise SfcwRefusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise SfcwRefusal(name, f"must be >= 0, got {x!r}")
    return v


def _int(x, name, minimum):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < minimum:
        raise SfcwRefusal(name, f"must be an integer >= {minimum}, got {x!r}")
    return int(x)


# ----------------------------------------------------------------------------------------------------------------- plan
@dataclass(frozen=True)
class SfcwPlan:
    """Declared design and policy of the SFCW processing. f0_hz, df_hz, n_steps, t_step_s: the waveform; phase_convention: the
    generator's ('continuous' [alias 'vco'], 'coherent', 'reset'); max_range_m: the largest range of interest (R_max);
    settle_s: start of the settled window after the dwell start (must clear `tau_max_s`, the instant from which both the echo and the
    LO belong to the present dwell: any IF-filter settling is to be INCLUDED in settle_s by the caller); tail_guard_s: unused end of
    the dwell; extra_delay_s: NET |tau_rx - tau_lo| of the receiver (Stage 5.3), >= 0 (rule 2 R_max / c + extra_delay_s: sufficient
    only if one of the two delays is zero); rx_delay_s, lo_delay_s: the declared receiver-path and LO-path delays (>= 0; Stage 5.3
    `DelayConfig`), either of them non-zero selects the exact rule settle_s >= max(2 R_max / c + tau_rx, tau_lo) and the signed range
    offset c (tau_rx - tau_lo) / 2 (extra_delay_s then defaults to |tau_rx - tau_lo| and, if given, must equal it: REFUSED otherwise,
    naming `extra_delay_s`); t_origin_s: time of the start of step 0 of sweep 0 on the record time axis (the generator: 0);
    min_samples_per_dwell: >= 1. Derived rules (REFUSED naming the parameter): settle_s >= tau_max_s, settle_s + tail_guard_s < t_step_s,
    R_max < c / (2 df). The delays are DECLARED design / calibration values: nothing in a record verifies them."""
    f0_hz: float
    df_hz: float
    n_steps: int
    t_step_s: float
    phase_convention: str
    settle_s: float
    max_range_m: float
    c_mps: float = C0
    tail_guard_s: float = 0.0
    extra_delay_s: float = 0.0
    t_origin_s: float = 0.0
    min_samples_per_dwell: int = 2
    rx_delay_s: float = 0.0
    lo_delay_s: float = 0.0

    def __post_init__(self):
        s = lambda k, v: object.__setattr__(self, k, v)
        s("f0_hz", _num(self.f0_hz, "f0_hz", positive=True))
        s("df_hz", _num(self.df_hz, "df_hz", positive=True))
        s("n_steps", _int(self.n_steps, "n_steps", 2))
        s("t_step_s", _num(self.t_step_s, "t_step_s", positive=True))
        pc = "continuous" if self.phase_convention == "vco" else self.phase_convention
        if pc not in PHASE_CONVENTIONS:
            raise SfcwRefusal("phase_convention", f"must be one of {PHASE_CONVENTIONS} (or 'vco'), got {self.phase_convention!r}: a "
                              "declared convention is required")
        s("phase_convention", pc)
        s("c_mps", _num(self.c_mps, "c_mps", positive=True))
        s("settle_s", _num(self.settle_s, "settle_s", nonneg=True))
        s("max_range_m", _num(self.max_range_m, "max_range_m", nonneg=True))
        s("tail_guard_s", _num(self.tail_guard_s, "tail_guard_s", nonneg=True))
        s("extra_delay_s", _num(self.extra_delay_s, "extra_delay_s", nonneg=True))
        s("t_origin_s", _num(self.t_origin_s, "t_origin_s"))
        s("min_samples_per_dwell", _int(self.min_samples_per_dwell, "min_samples_per_dwell", 1))
        s("rx_delay_s", _num(self.rx_delay_s, "rx_delay_s", nonneg=True))
        s("lo_delay_s", _num(self.lo_delay_s, "lo_delay_s", nonneg=True))
        if self.pair_declared:
            net = abs(self.rx_delay_s - self.lo_delay_s)
            if self.extra_delay_s != 0.0 and not math.isclose(self.extra_delay_s, net, rel_tol=1e-12, abs_tol=0.0):
                raise SfcwRefusal("extra_delay_s", f"extra_delay_s = {self.extra_delay_s:g} s is not the net |tau_rx - tau_lo| = {net:g} s of "
                                  "the declared rx_delay_s / lo_delay_s: declare the pair, or the net value, not two different things")
            s("extra_delay_s", net)
        if self.max_range_m >= self.unambiguous_range_m:
            raise SfcwRefusal("max_range_m", f"R_max = {self.max_range_m:g} m >= c/(2 df) = {self.unambiguous_range_m:g} m: the profile "
                              "is periodic in range and a target beyond the unambiguous range folds onto a nearer one")
        if self.settle_s < self.tau_max_s:
            how = (f"max(2 R_max/c + tau_rx, tau_lo) = max({2.0 * self.max_range_m / self.c_mps + self.rx_delay_s:g}, "
                   f"{self.lo_delay_s:g}) s" if self.pair_declared else "2 R_max/c + extra_delay_s")
            raise SfcwRefusal("settle_s", f"settle_s = {self.settle_s:g} s < {how} = {self.tau_max_s:g} s: for part "
                              f"of the window the echo (or the LO) comes from the PREVIOUS dwell, whose product with the present reference beats "
                              f"at df and is not a per-dwell constant ({_cross_dwell_text(self.phase_convention)}); the dwell phase "
                              "offset is NOT removable for the declared convention. Increase settle_s, reduce max_range_m or declare "
                              "a longer dwell")
        if not self.settle_s + self.tail_guard_s < self.t_step_s:
            raise SfcwRefusal("settle_s", "settle_s + tail_guard_s must be < t_step_s (no settled window is left)")

    @property
    def pair_declared(self) -> bool:
        """True when rx_delay_s and / or lo_delay_s is non-zero (the exact settled-window rule and the signed offset apply)."""
        return bool(self.rx_delay_s > 0.0 or self.lo_delay_s > 0.0)

    @property
    def tau_max_s(self) -> float:
        """Earliest dwell-local time from which the echo AND the LO belong to the present dwell (the settled window may start there):
        max(2 R_max / c + tau_rx, tau_lo) with the delays declared as a pair (DERIVED: echo transmitted at u - tau - tau_rx, LO at
        u - tau_lo), else 2 R_max / c + extra_delay_s (exact only if one of the two delays is zero)."""
        rt = 2.0 * self.max_range_m / self.c_mps
        if self.pair_declared:
            return max(rt + self.rx_delay_s, self.lo_delay_s)
        return rt + self.extra_delay_s

    @property
    def range_offset_m(self):
        """c (tau_rx - tau_lo) / 2 [m] added to every reported range by the declared delays (SIGNED, only with the pair declared; 0.0
        when no delay is declared; None when only the net extra_delay_s is known: the size c extra / 2 is known, the sign is not).
        Declared, never corrected."""
        if self.pair_declared:
            return self.c_mps * (self.rx_delay_s - self.lo_delay_s) / 2.0
        return 0.0 if self.extra_delay_s == 0.0 else None

    @property
    def unambiguous_range_m(self) -> float:
        return self.c_mps / (2.0 * self.df_hz)

    @property
    def synthetic_bandwidth_hz(self) -> float:
        return self.n_steps * self.df_hz

    @property
    def resolution_cell_m(self) -> float:
        return self.c_mps / (2.0 * self.n_steps * self.df_hz)

    @property
    def t_sweep_s(self) -> float:
        return self.n_steps * self.t_step_s

    @property
    def f_centre_hz(self) -> float:
        return self.f0_hz + (self.n_steps - 1) * self.df_hz / 2.0

    @property
    def window_s(self) -> float:
        return self.t_step_s - self.tail_guard_s - self.settle_s

    @property
    def coupling_bias_m_per_mps(self) -> float:
        return self.t_step_s * self.f_centre_hz / self.df_hz

    @property
    def velocity_limit_mps(self) -> float:
        """|v| below which the Doppler distortion of the profile is small: |f_D| N T_step < 1/4 with f_D = 2 v f_c / c (first order),
        i.e. |v| < c / (8 f_c N T_step) (criterion verified by simulation in build_ext/lit_b: a model criterion, not a proof)."""
        return self.c_mps / (8.0 * self.f_centre_hz * self.n_steps * self.t_step_s)

    @classmethod
    def from_waveform(cls, waveform, *, phase_convention, settle_s, max_range_m, c_mps=C0, tail_guard_s=0.0,
                      extra_delay_s=0.0, t_origin_s=0.0, min_samples_per_dwell=2, rx_delay_s=0.0, lo_delay_s=0.0):
        """Plan from the design parameters of a `waveform.SteppedFrequencyWaveform` (duck-typed: f0, df, N, T_step). Only the
        DESIGN is read; no target or scene information exists in a waveform."""
        for a in ("f0", "df", "N", "T_step"):
            if not hasattr(waveform, a):
                raise SfcwRefusal("waveform", f"must be a stepped-frequency waveform (missing attribute {a!r})")
        return cls(waveform.f0, waveform.df, waveform.N, waveform.T_step, phase_convention, settle_s, max_range_m, c_mps,
                   tail_guard_s, extra_delay_s, t_origin_s, min_samples_per_dwell, rx_delay_s, lo_delay_s)


def _cross_dwell_text(conv):
    return {"continuous": "'continuous': phase -2 pi [df u + f_prev tau], beat df in the dwell-local time u",
            "coherent": "'coherent': phase -2 pi [df t + f_prev tau], beat df in the ABSOLUTE time t",
            "reset": "'reset': phase 2 pi [-df u + f_prev (T_step - tau)], beat df in u"}[conv]


def cross_dwell_phase_rad(convention, f_prev_hz, f_cur_hz, u_s, tau_s, t_step_s, t_abs_s=None) -> float:
    """DERIVED phase of z = exp(j(phi_echo - phi_TX)) in the first tau of a dwell (u < tau: the echo is that of the PREVIOUS dwell,
    frequency f_prev, while the reference is the present dwell, f_cur), valid also at a sweep wrap (f_prev = f_{N-1}):
        'continuous': -2 pi [(f_cur - f_prev) u + f_prev tau]
        'coherent'  : -2 pi [(f_cur - f_prev) t + f_prev tau]            (t = absolute time; t_abs_s required)
        'reset'     : -2 pi [(f_cur - f_prev) u - f_prev (T_step - tau)]
    (unwrapped value up to a common constant phase of the chain). Contrast with the settled phase -2 pi f_cur tau."""
    c = "continuous" if convention == "vco" else convention
    if c not in PHASE_CONVENTIONS:
        raise SfcwRefusal("convention", f"must be one of {PHASE_CONVENTIONS}")
    fp, fc = _num(f_prev_hz, "f_prev_hz"), _num(f_cur_hz, "f_cur_hz")
    u, tau, T = _num(u_s, "u_s"), _num(tau_s, "tau_s"), _num(t_step_s, "t_step_s", positive=True)
    if c == "continuous":
        return -2.0 * math.pi * ((fc - fp) * u + fp * tau)
    if c == "coherent":
        if t_abs_s is None:
            raise SfcwRefusal("t_abs_s", "the 'coherent' convention needs the absolute time of the instant")
        return -2.0 * math.pi * ((fc - fp) * _num(t_abs_s, "t_abs_s") + fp * tau)
    return -2.0 * math.pi * ((fc - fp) * u - fp * (T - tau))


def _centroid(plan, centroid_step):
    return (plan.n_steps - 1) / 2.0 if centroid_step is None else _num(centroid_step, "centroid_step")


def range_doppler_coupling_bias_m(velocity_mps, plan, centroid_step=None) -> float:
    """First-order range-Doppler coupling of the SFCW profile: R_peak - R(t_c) = v T_step (f0 + k_w df) / df  (v > 0 receding appears
    farther), k_w = the centroid step of the window weights (default (N-1)/2: a symmetric window of the N steps; the PERIODIC
    Hann / Hamming / Blackman of dsp_window are symmetric about N/2: use SfcwRangeProfile.weight_centroid_step). With the default
    this is v T_step f_c / df. MODEL (first order in v/c, stop-and-go inside a dwell); DERIVED in-project, tested against Stage 5."""
    p = _plan(plan)
    return _num(velocity_mps, "velocity_mps") * p.t_step_s * (p.f0_hz + _centroid(p, centroid_step) * p.df_hz) / p.df_hz


def doppler_distortion_ratio(velocity_mps, plan) -> float:
    """|f_D| N T_step with f_D = 2 v f_c / c (first order): the distortion of the profile is small for a ratio < 1/4 (`SfcwPlan.velocity_limit_mps`);
    above it the peak is shifted (coupling bias) and defocused. A MODEL criterion; the processor does not know v and never refuses on it."""
    p = _plan(plan)
    return abs(2.0 * _num(velocity_mps, "velocity_mps") * p.f_centre_hz / p.c_mps) * p.n_steps * p.t_step_s


def reference_time_s(plan, sweep_index: int = 0, centroid_step=None) -> float:
    """t_c of the centroid of the aperture of sweep n: t_origin + (n N + k_w) T_step + (settle + T_step - tail) / 2 [s] (the dwell mean is
    centred in the settled window)."""
    p = _plan(plan)
    n = _int(sweep_index, "sweep_index", -10 ** 9)
    return p.t_origin_s + (n * p.n_steps + _centroid(p, centroid_step)) * p.t_step_s + (p.settle_s + p.t_step_s - p.tail_guard_s) / 2.0


def defocus_edge_phase_rad(velocity_mps, plan) -> float:
    """|quadratic phase| of a moving target at the edge of the N-step aperture relative to its centre: 4 pi df |v| T_step (N/2)^2 / c [rad]
    (first order). Values >~ 1 rad broaden the profile peak (DERIVED)."""
    p = _plan(plan)
    return 4.0 * math.pi * p.df_hz * abs(_num(velocity_mps, "velocity_mps")) * p.t_step_s * (p.n_steps / 2.0) ** 2 / p.c_mps


def _plan(plan):
    if not isinstance(plan, SfcwPlan):
        raise SfcwRefusal("plan", "must be an SfcwPlan")
    return plan


# ------------------------------------------------------------------------------------------------------ dwell selection
@dataclass(frozen=True)
class DwellSelection:
    """What the dwell-selection policy did (counts are of dwells of the sweeps spanned by the record). `status` is the (n_sweeps, N)
    array of STATUS strings, `sweep_numbers` the sweep index n of each row. n_boundary_samples: samples dropped for being within 16
    eps of a dwell boundary. warm_up_assumption states how the warm-up count was applied."""
    status: np.ndarray
    sweep_numbers: np.ndarray
    counts: MappingProxyType
    n_dwells: int
    n_used: int
    n_excluded: int
    n_boundary_samples: int
    samples_per_dwell_min: int
    samples_per_dwell_max: int
    n_warm_up_applied: object
    warm_up_assumption: str
    policy: str
    label: str = LABEL


@dataclass(frozen=True)
class StepVector:
    """The complex step-frequency vector z_k (k = 0 .. N-1), NaN where a step has no valid dwell (weight 0, never filled).
    used (N,) bool; n_rows (N,) number of sweeps averaged per step ('mean') or 1/0; scatter (N,) rms about the dwell mean (averaged over
    the rows used); combine / sweep_number: how the sweep was chosen; selection: the DwellSelection. SYNTHETIC."""
    z: np.ndarray
    used: np.ndarray
    n_rows: np.ndarray
    scatter: np.ndarray
    scatter_floor_v: object
    scatter_exceeds_floor: bool
    combine: str
    sweep_number: object
    is_iq: bool
    selection: DwellSelection
    plan: SfcwPlan
    input_status: object
    input_certified: bool
    reasons_not_certified: tuple
    label: str = LABEL


def _check_record(record):
    if not isinstance(record, _rec.SampledRecord):
        raise SfcwRefusal("record", "must be a dsp_record.SampledRecord (digitalized samples only; no ground truth accepted)")
    return record


def extract_step_vector(record, plan, *, combine: str = "first_complete", sweep_index=None, assume_stationary: bool = False,
                        allow_gapped: bool = False, iq_policy: str = "require_iq") -> StepVector:
    """Select the settled part of every dwell of the digitalized record and build z_k (see the module docstring). Refusals name
    the parameter: record, plan, iq_policy, combine, sweep_index, assume_stationary, steps (missing dwells without allow_gapped)."""
    rec = _check_record(record)
    p = _plan(plan)
    if iq_policy not in IQ_POLICIES:
        raise SfcwRefusal("iq_policy", f"must be one of {IQ_POLICIES}")
    if not rec.is_iq and iq_policy != "real_mirror":
        raise SfcwRefusal("record", "a REAL record carries Re z_k only: its range profile is conjugate-symmetric (a mirror target at "
                          "c/(2 df) - R, the sign of the step-phase slope lost). Refused; pass iq_policy='real_mirror' to accept the "
                          "two-sided profile with that ambiguity")
    if combine not in COMBINE_POLICIES:
        raise SfcwRefusal("combine", f"must be one of {COMBINE_POLICIES}")
    if combine == "mean" and assume_stationary is not True:
        raise SfcwRefusal("assume_stationary", "the coherent mean over sweeps is valid only for a stationary scene; declare "
                          "assume_stationary=True (a moving target decorrelates the sweeps)")
    if combine == "sweep_index":
        sweep_index = _int(sweep_index, "sweep_index", -10 ** 9) if sweep_index is not None else None
        if sweep_index is None:
            raise SfcwRefusal("sweep_index", "required with combine='sweep_index'")
    elif sweep_index is not None:
        raise SfcwRefusal("sweep_index", "given but combine is not 'sweep_index' (it would be ignored)")
    t = np.asarray(rec.t_s, dtype=float)
    x = np.asarray(rec.samples)
    fs, n_rec = float(rec.fs), int(t.size)
    T, N = p.t_step_s, p.n_steps
    rel = t - p.t_origin_s
    jf = np.floor(rel / T)
    u = rel - jf * T
    eps = float(np.finfo(float).eps)
    tol = BOUNDARY_TOL_EPS * eps * np.maximum(np.abs(t), T)
    ambiguous = (u < tol) | (T - u < tol)
    j = jf.astype(np.int64)
    in_win = (u >= p.settle_s) & (u < T - p.tail_guard_s) & ~ambiguous
    j_lo, j_hi = int(j[0]), int(j[-1])
    n_lo, n_hi = j_lo // N, j_hi // N
    rows = n_hi - n_lo + 1
    status = np.full((rows, N), "not_covered", dtype=object)
    z = np.full((rows, N), complex(math.nan, math.nan))
    scat = np.full((rows, N), math.nan)
    ns = np.zeros((rows, N), dtype=np.int64)
    nwarm = rec.input_status.n_warm_up
    if nwarm is None:
        warm_assumption = "n_warm_up UNKNOWN: no dwell excluded for warm-up; the record is NOT certified"
        nw = 0
    else:
        nw = int(nwarm)
        warm_assumption = ("the first n_warm_up samples of the record are the warm-up (Stage 6 chain at rest at t0, assumption)"
                           if nw else "no warm-up samples")
    sat = np.zeros(n_rec, dtype=bool)
    for s in rec.saturated.values():
        sat |= np.asarray(s, dtype=bool)
    idx = np.arange(n_rec)
    t_first, t_last_end = float(t[0]), float(t[-1]) + 1.0 / fs
    for jj in range(j_lo, j_hi + 1):
        n_, k_ = jj // N, jj % N
        r_ = n_ - n_lo
        w_lo = p.t_origin_s + jj * T + p.settle_s
        w_hi = p.t_origin_s + (jj + 1) * T - p.tail_guard_s
        sel = in_win & (j == jj)
        cnt = int(np.count_nonzero(sel))
        ns[r_, k_] = cnt
        if not (w_lo >= t_first and w_hi <= t_last_end):
            status[r_, k_] = "partial_coverage"
            continue
        if cnt < p.min_samples_per_dwell:
            status[r_, k_] = "too_few_samples"
            continue
        ii = idx[sel]
        if nw and int(ii[0]) < nw:
            status[r_, k_] = "warm_up"
            continue
        if np.any(sat[sel]):
            status[r_, k_] = "saturated"
            continue
        xs = x[sel]
        mu = np.mean(xs)
        status[r_, k_] = "used"
        z[r_, k_] = mu
        scat[r_, k_] = math.sqrt(float(np.mean(np.abs(xs - mu) ** 2)))
    counts = {s: int(np.count_nonzero(status == s)) for s in STATUS}
    used_m = status == "used"
    floor = None
    if rec.delta_v:
        floor = math.sqrt(sum((float(d) ** 2) / 12.0 for d in rec.delta_v.values()))
    # ---- combine over sweeps
    rows_with = np.flatnonzero(used_m.all(axis=1))
    sweep_number = None
    if combine == "first_complete":
        if rows_with.size:
            r_ = int(rows_with[0])
        elif allow_gapped and used_m.any():
            r_ = int(np.argmax(used_m.sum(axis=1)))
        else:
            raise SfcwRefusal("steps", "no sweep with all N dwells usable; per-status counts " + str(counts) + "; the record is too "
                              "short or its dwells are excluded (warm-up / partial / saturated). Excluded dwells are never filled: "
                              "pass allow_gapped=True to process the best sweep as a GAPPED aperture")
        zz, uu, sc = z[r_].copy(), used_m[r_].copy(), scat[r_].copy()
        sweep_number = int(n_lo + r_)
    elif combine == "sweep_index":
        r_ = sweep_index - n_lo
        if not 0 <= r_ < rows:
            raise SfcwRefusal("sweep_index", f"sweep {sweep_index} is not covered by the record (sweeps {n_lo} .. {n_hi})")
        if not used_m[r_].all() and not allow_gapped:
            raise SfcwRefusal("steps", f"sweep {sweep_index} has {int((~used_m[r_]).sum())} unusable dwell(s): " + str(counts))
        if not used_m[r_].any():
            raise SfcwRefusal("steps", f"sweep {sweep_index} has no usable dwell")
        zz, uu, sc = z[r_].copy(), used_m[r_].copy(), scat[r_].copy()
        sweep_number = sweep_index
    else:
        nr = used_m.sum(axis=0)
        if not allow_gapped and not (nr > 0).all():
            raise SfcwRefusal("steps", "some step has no usable dwell in any sweep: " + str(counts))
        if not (nr > 0).any():
            raise SfcwRefusal("steps", "no usable dwell")
        zz = np.where(nr > 0, np.nansum(np.where(used_m, z, 0), axis=0) / np.maximum(nr, 1), complex(math.nan, math.nan))
        uu = nr > 0
        sc = np.where(nr > 0, np.nansum(np.where(used_m, scat, 0.0), axis=0) / np.maximum(nr, 1), math.nan)
    nrow = used_m.sum(axis=0) if combine == "mean" else uu.astype(np.int64)
    zz = np.where(uu, zz, complex(math.nan, math.nan))
    if not rec.is_iq:
        zz = np.where(uu, zz.real + 0j, zz)
    exceeds = bool(floor is not None and np.any(np.nan_to_num(sc[uu]) > SCATTER_FLOOR_RATIO * floor))
    npd = ns[status == "used"]
    nb = int(np.count_nonzero(ambiguous))
    sel_rep = DwellSelection(
        status=_ro(status.astype("U20")), sweep_numbers=_ro(np.arange(n_lo, n_hi + 1)), counts=MappingProxyType(counts),
        n_dwells=int(status.size), n_used=counts["used"], n_excluded=int(status.size) - counts["used"], n_boundary_samples=nb,
        samples_per_dwell_min=int(npd.min()) if npd.size else 0, samples_per_dwell_max=int(npd.max()) if npd.size else 0,
        n_warm_up_applied=(nw if nwarm is not None else None), warm_up_assumption=warm_assumption,
        policy=(f"window u in [{p.settle_s:g}, {T - p.tail_guard_s:g}) s of each dwell; whole window inside the record; >= "
                f"{p.min_samples_per_dwell} samples; no warm-up overlap; no saturated sample; excluded dwells never filled"))
    return StepVector(
        z=_ro(zz), used=_ro(uu), n_rows=_ro(nrow), scatter=_ro(sc), scatter_floor_v=floor, scatter_exceeds_floor=exceeds,
        combine=combine, sweep_number=sweep_number, is_iq=bool(rec.is_iq), selection=sel_rep, plan=p,
        input_status=rec.input_status, input_certified=rec.input_certified,
        reasons_not_certified=tuple(rec.input_status.reasons_not_certified))


# --------------------------------------------------------------------------------------------------------------- profile
@dataclass(frozen=True)
class SfcwRangeProfile:
    """Range profile p[m] (complex, amplitude units of the record) on R_m = c m / (2 M df). bin_spacing_m is a GRID (M = n_fft);
    resolution_cell_m = c / (2 N df); mainlobe_width_3db_m depends on the window and on the weights actually used (NaN if not found);
    zero_padding_improves_resolution is always False. step_vector: the StepVector used. SYNTHETIC."""
    profile: np.ndarray
    range_axis_m: np.ndarray
    signed_range_axis_m: np.ndarray
    n_fft: int
    n_steps: int
    n_steps_used: int
    window: str
    weights: np.ndarray
    sum_weights: float
    step_vector: StepVector
    plan: SfcwPlan
    iq_policy: str
    bin_spacing_m: float
    resolution_cell_m: float
    mainlobe_width_3db_m: float
    enbw_cells: float
    unambiguous_range_m: float
    ghost_free_range_m: object
    zero_padding_factor: float
    zero_padding_improves_resolution: bool
    coupling_bias_m_per_mps: float
    weight_centroid_step: float
    is_gapped: bool
    input_status: object
    input_certified: bool
    reasons_not_certified: tuple
    conditions: tuple
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    scope: str = SCOPE
    label: str = LABEL

    @property
    def magnitude(self) -> np.ndarray:
        return np.abs(self.profile)


@dataclass(frozen=True)
class ProfilePeak:
    """A local maximum of |p|: bin_index m, refined position x (fractional bin) and range_m (ESTIMATE; refinement by golden-section
    on the exact windowed sum), amplitude_v = |windowed sum| / sum(w) at the refined position, ghost_candidate (real_mirror policy:
    beyond the ghost-free range)."""
    bin_index: int
    refined_bin: float
    range_m: float
    amplitude_v: float
    magnitude_db_re_max: float
    ghost_candidate: bool
    label: str = LABEL


def range_profile(record, plan, *, window: str = "hann", n_fft=None, combine: str = "first_complete", sweep_index=None,
                  assume_stationary: bool = False, allow_gapped: bool = False, iq_policy: str = "require_iq") -> SfcwRangeProfile:
    """SFCW range profile of a digitalized record: extract_step_vector -> window across steps -> IDFT (zero padded at the end to n_fft
    >= N; default n_fft = N) -> range axis R_m = c m / (2 n_fft df). The window is applied BEFORE padding. input_status /
    input_certified come from the record; the selection report, the gaps and the conditions of the result are listed."""
    sv = extract_step_vector(record, plan, combine=combine, sweep_index=sweep_index, assume_stationary=assume_stationary,
                             allow_gapped=allow_gapped, iq_policy=iq_policy)
    p = sv.plan
    N = p.n_steps
    if window not in _win.WINDOW_NAMES:
        raise SfcwRefusal("window", f"must be one of {_win.WINDOW_NAMES}, got {window!r}")
    if n_fft is None:
        M = N
    else:
        M = _int(n_fft, "n_fft", 1)
        if M < N:
            raise SfcwRefusal("n_fft", f"n_fft = {M} < N = {N}: truncation is refused (zero padding needs n_fft >= N)")
    if window == "rectangular":
        w = np.ones(N)
    else:
        if N < _win.MIN_WINDOW_LENGTH:
            raise SfcwRefusal("window", f"a {window!r} window needs N >= {_win.MIN_WINDOW_LENGTH} steps (N = {N}); use 'rectangular'")
        w = np.asarray(_win.make_window(window, N), dtype=float)
    weights = np.where(sv.used, w, 0.0)
    sw = float(np.sum(weights))
    if not sw > 0.0:
        raise SfcwRefusal("window", "the window weights of the used steps sum to <= 0 (the window must be positive on the steps used)")
    zw = np.where(sv.used, sv.z, 0.0) * weights
    spec = _sp.fft(zw, M)
    prof = spec[(-np.arange(M)) % M] / sw
    m = np.arange(M)
    rng = p.c_mps * m / (2.0 * M * p.df_hz)
    signed = np.where(m > M // 2, rng - p.unambiguous_range_m, rng)
    try:
        w3 = float(_win.mainlobe_width_3db_bins(weights, pad_factor=64, refine=True)) * p.resolution_cell_m
    except Exception:
        w3 = math.nan
    gapped = bool(not sv.used.all())
    enbw = float(N * np.sum(weights ** 2) / sw ** 2) if sw > 0 else math.nan
    kw = float(np.sum(np.arange(N) * weights) / sw)
    bias_per_mps = p.t_step_s * (p.f0_hz + kw * p.df_hz) / p.df_hz
    conds = [f"stationary point targets (a moving target is shifted by +v T_step (f0 + k_w df)/df = {bias_per_mps:.4g} m per m/s and "
             f"defocused by 4 pi df v T_step (N/2)^2/c rad at the edge; small distortion only for |v| < {p.velocity_limit_mps:.4g} m/s, "
             "i.e. |f_D| N T_step < 1/4)",
             f"targets within R_max = {p.max_range_m:g} m < c/(2 df) = {p.unambiguous_range_m:g} m (beyond it the profile folds)",
             f"resolution cell {p.resolution_cell_m:g} m needs the whole N = {N} step aperture; zero padding (x{M / N:g}) only samples it more densely",
             "dwell echo from the SAME dwell (settle_s clears the round trip and any filter settling), convention-independent"]
    conds.append(_delay_condition(p))
    if gapped:
        conds.append(f"GAPPED aperture: {N - int(sv.used.sum())} of {N} steps missing (weight 0, not filled): higher sidelobes, wider peak")
    if sv.combine == "mean":
        conds.append("coherent mean over sweeps: valid only for the declared stationary scene")
    ghost_free = None
    if not sv.is_iq:
        ghost_free = p.unambiguous_range_m / 2.0
        conds.append(f"REAL record: conjugate-symmetric profile; targets beyond c/(4 df) = {ghost_free:g} m are indistinguishable from "
                     "mirrors of nearer ones; the sign of the step-phase slope is lost")
    if sv.scatter_exceeds_floor:
        conds.append("dwell scatter exceeds 6x the quantization floor (EMPIRICAL ratio): settling remnant, motion or noise inside the dwell")
    reasons = list(sv.reasons_not_certified)
    if sv.selection.n_excluded:
        reasons.append(f"{sv.selection.n_excluded} dwell(s) excluded by the selection policy "
                       f"{ {k: v for k, v in sv.selection.counts.items() if v and k != 'used'} }")
    return SfcwRangeProfile(
        profile=_ro(prof), range_axis_m=_ro(rng), signed_range_axis_m=_ro(signed), n_fft=M, n_steps=N,
        n_steps_used=int(sv.used.sum()), window=window, weights=_ro(weights), sum_weights=sw, step_vector=sv, plan=p,
        iq_policy=iq_policy, bin_spacing_m=p.c_mps / (2.0 * M * p.df_hz), resolution_cell_m=p.resolution_cell_m,
        mainlobe_width_3db_m=w3, enbw_cells=enbw, unambiguous_range_m=p.unambiguous_range_m, ghost_free_range_m=ghost_free,
        zero_padding_factor=M / N, zero_padding_improves_resolution=False, coupling_bias_m_per_mps=bias_per_mps,
        weight_centroid_step=kw, is_gapped=gapped, input_status=sv.input_status, input_certified=sv.input_certified,
        reasons_not_certified=tuple(reasons), conditions=tuple(conds))


def _delay_condition(p: SfcwPlan) -> str:
    """The statement about the receiver / LO delay offset carried by every profile (exact relation: a net delay tau_rx - tau_lo
    shifts the beat phase by -2 pi f_k (tau_rx - tau_lo), i.e. every range by c (tau_rx - tau_lo) / 2; the processor cannot remove it)."""
    fold = (f"; a target whose range plus the offset leaves [0, c/(2 df)) = [0, {p.unambiguous_range_m:g}) m folds by c/(2 df) "
            "(a negative offset moves nearby targets to the far end of the profile)")
    if p.pair_declared:
        return (f"receiver / LO delays DECLARED tau_rx = {p.rx_delay_s:g} s, tau_lo = {p.lo_delay_s:g} s: every reported range is offset by "
                f"c (tau_rx - tau_lo) / 2 = {p.range_offset_m:+.6g} m, NOT corrected (declared, not verified by the record){fold}")
    if p.extra_delay_s > 0.0:
        return (f"net receiver / LO delay |tau_rx - tau_lo| = {p.extra_delay_s:g} s DECLARED: every reported range is offset by "
                f"+-c extra_delay_s / 2 = +-{p.c_mps * p.extra_delay_s / 2.0:.6g} m, sign and size not known to the processor, NOT corrected{fold}; "
                "extra_delay_s alone clears the settled window only if one of the two delays is zero (declare rx_delay_s and lo_delay_s "
                "when both are non-zero)")
    return ("no receiver / LO delay declared (net 0): an undeclared net delay tau_rx - tau_lo would offset every range by "
            "c (tau_rx - tau_lo) / 2 and cannot be detected from the record")


def profile_peaks(profile, *, threshold_db: float = -20.0, max_peaks: int = 8, refine: bool = True) -> tuple:
    """Local maxima of |p| (circular in range) within threshold_db (<= 0) of the largest, strongest first, at most max_peaks. refine=True
    maximizes the exact windowed sum |sum_k w_k z_k exp(+j 2 pi k x / M)| / sum(w) over x in [m - 1, m + 1] (golden section, 40 steps):
    ESTIMATE, no accuracy claim beyond the profile's own bias (two close targets bias each other: separability is a property of the scene)."""
    if not isinstance(profile, SfcwRangeProfile):
        raise SfcwRefusal("profile", "must be an SfcwRangeProfile")
    thr = _num(threshold_db, "threshold_db")
    if thr > 0.0:
        raise SfcwRefusal("threshold_db", "must be <= 0 (dB below the largest peak)")
    mp = _int(max_peaks, "max_peaks", 1)
    mag = np.abs(profile.profile)
    M = mag.size
    left, right = np.roll(mag, 1), np.roll(mag, -1)
    cand = np.flatnonzero((mag > left) & (mag >= right))
    peak = float(np.max(mag))
    if not peak > 0.0:
        return ()
    keep = [int(i) for i in cand if 20.0 * math.log10(max(mag[i], 1e-300) / peak) >= thr]
    keep.sort(key=lambda i: -mag[i])
    p = profile.plan
    sv = profile.step_vector
    zw = np.where(sv.used, sv.z, 0.0) * profile.weights
    out = []
    g = (math.sqrt(5.0) - 1.0) / 2.0

    def val(x):
        return float(abs(_sp.dtft_direct(zw, np.array([-x / M]), 1.0)[0]) / profile.sum_weights)
    for i in keep[:mp]:
        x = float(i)
        if refine:
            a, b = i - 1.0, i + 1.0
            c, d = b - g * (b - a), a + g * (b - a)
            fc, fd = val(c), val(d)
            for _ in range(40):
                if fc > fd:
                    b, d, fd = d, c, fc
                    c = b - g * (b - a)
                    fc = val(c)
                else:
                    a, c, fc = c, d, fd
                    d = a + g * (b - a)
                    fd = val(d)
            x = 0.5 * (a + b)
        amp = val(x)
        rng = p.c_mps * x / (2.0 * M * p.df_hz)
        gh = bool(profile.ghost_free_range_m is not None and rng > profile.ghost_free_range_m)
        out.append(ProfilePeak(i, x, rng, amp, 20.0 * math.log10(max(mag[i], 1e-300) / peak), gh))
    return tuple(out)
