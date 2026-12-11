"""Stage 5 - Mixer, increment 5.5: mixer noise as EXPECTED (time-averaged) second-order statistics. SYNTHETIC.

Record (derivation, conventions, validity, amendments): docs/reviews/5.5_mixer_noise_validation.md (sections 1-9 and
the pre-implementation amendments of section 10, which prevail).

WHAT IT DOES.
* Converts a declared, band-limited RF noise spectrum at the mixer RF port (`RFNoiseSpectrum`, rectangular white,
  zero-mean WSS; Gaussianity is NOT assumed) through the ideal CW mixer of 5.1 / 5.2. With g the 5.1 voltage
  conversion, A(f) = S_n(f - f0) and B(f) = S_n(f + f0) (two-sided RF voltage PSD S_n(x) = s(|x|)/2, s0 = N0 R_RF):
      real one-sided  S+(f) = g^2 [s(f0+f) + s(f0-f) 1{f<f0}] + rho^2 g^2 s(f-f0) 1{f>f0}        (record (3.6), 3.5)
      I/Q two-sided   S_II = g^2 (A+B),  S_QQ = (1+eps)^2 g^2 (A+B),
                      S_IQ = (1+eps) g^2 [e^{-j Delta} A + e^{+j Delta} B],  Delta = pi/2 + phi_e     (7.2)-(7.4)
                      S_z = 4 g^2 (|a|^2 B + |b|^2 A),  C_z = 4 g^2 a b (A+B)                         (7.7)
  rho^2 weights the SUM contributions (A for f > f0, B for f < -f0).
* Adds an optional output-referred additive mixer noise (one-sided density e^2 per branch over a DECLARED band
  [0, f_add]; undefined (NaN) beyond it unless e^2 = 0; I/Q zero-lag correlation c declared).
* Bridges the accepted Stage 4 noise budget to an equivalent-rectangle spectrum (`rf_noise_from_stage4`, record 4.2
  and 10.5) without adding any noise term.

EVERY STATISTIC IS TIME-AVERAGED. The output of a mixer driven by WSS noise is cyclostationary with period 1/(2 f0);
the instantaneous I/Q covariance oscillates at 2 f0 and only its average is reported (record 10.1). Unfiltered I and
Q are never independent: in the sum region they are a Hilbert pair (coherence 1).

VALIDITY (record section 6). Converted noise is evaluated for CW only. Linear FM (sawtooth, triangle) and SFCW: NOT
EVALUATED (NaN, converted_evaluated False, reason) - this is NOT zero. Additive noise is evaluated for every
waveform. Delays (tau_rx, tau_lo) and the LO phase do not change CW time-averaged statistics (record 6, 10.3 T26).

WHAT IT IS NOT. No noise sample path, no IF filter, no SNR, no signal power, no LO phase noise, flicker, reciprocal
mixing, harmonic folding or RF-noise feedthrough (declaring rf_feedthrough_present refuses the bands that overlap the
RF noise band). The deterministic mixers (mixer.py, iq.py, mixer_delay.py, mixer_leakage.py) are not called and not
changed.

NUMERICS (record 10.2). Band integrals are closed-form overlap lengths. The reported absolute bound
    band_error_bound_v2 = 32 u V + 3 u S g^2 s0 (2 + rho^2),  S = f0 + f_a + f_b + f_1 + f_2,  u = 2^-53   (10.1)
covers float rounding of the stated model only (never model error); every reported bound also carries the absolute
underflow allowance 64 x smallest subnormal (record (10.1'), section 11), and inputs whose g^2 s0 could underflow or
overflow are refused. Phase factors avoid pi/2:
e^{-j Delta} = -sin(phi_e) - j cos(phi_e).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from . import iq as iqm
from . import mixer as mx
from . import provenance as pv
from . import stage4 as s4
from . import waveform as wf

U = float(np.finfo(float).eps) / 2.0
TINY = float(np.finfo(float).tiny)          # smallest normal float64
SUB = float(np.finfo(float).smallest_subnormal)
ABS_TERM = 64.0 * SUB                       # absolute underflow allowance of every reported bound (record (10.1'))
GUARD = TINY * 2.0 ** 53                   # g^2 s0 (and rho^2 g^2 s0) must exceed this (record 11, R5.5C-02)
K_B = 1.380649e-23            # J/K (exact SI value)
T0_K = 290.0                  # K, reference temperature of the noise-factor definitions (record 5.2)
F_MAX_HZ = 1.0e12
KINDS_ALLOWED = ("expected_value", "parameter", "indicator", "coordinate", "bound")
BRIDGE_SOURCE = "stage4_equivalent_rectangle"
SOURCES = ("declared", BRIDGE_SOURCE)

CONVENTIONS = {
    "time_average": "every PSD, variance, covariance and correlation is a TIME AVERAGE over the LO period of a "
                    "(jointly) cyclostationary output; instantaneous values oscillate at 2 f0 (record 10.1)",
    "real_psd": "one-sided V^2/Hz across R_IF, f >= 0",
    "iq_psd": "two-sided V^2/Hz, f in R; S_xy = FT of E[x(t+tau) y(t)]; S_QI = conj(S_IQ)",
    "complex": "z = I + jQ; S_z = S_II + S_QQ + j(S_QI - S_IQ); C_z = S_II - S_QQ + j(S_IQ + S_QI) (record 7.5, 7.6)",
    "band": "one-sided band [f1, f2]: variance = integral of the one-sided PSD = 2 x integral of the two-sided PSD "
            "over f1 <= f <= f2; band_cross_spectrum_iq_v2 = integral of S_IQ over POSITIVE f in [f1, f2]",
    "sidebands": "difference region |f| < f0 (upper and lower RF sidebands); sum region |f| > f0 (sum products); "
                 "rho^2 weights the sum contributions only",
    "independence": "no independence is assumed; with ideal quadrature and an RF spectrum symmetric about f0, "
                    "S_IQ = 0 in the difference region only; I and Q are coherent (Hilbert pair) in the sum region",
    "noise_factor": "helpers for ONE real branch; F_DSB = 1 + T_DSB/T0; F_SSB = 2 F_DSB counts the image-band "
                    "source noise at T0 (a noiseless mixer has F_SSB = 2); no T_SSB helper (record 10.5)",
}
REFERENCE_PLANES = {
    "rf": "mixer RF port across R_RF (= Stage 4 output plane R_M for the bridge spectrum)",
    "if": "mixer IF port across R_IF (per branch for I/Q)",
}
SCOPE = ("expected second-order statistics of mixer output noise (converted RF noise for CW, additive mixer noise "
         "for every waveform); no sample path, no filter, no SNR, NOT detection performance")


# ----------------------------------------------------------------------------- validation helpers
def _real(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number (got {type(x).__name__})")
    return float(x)


def _finite(x, name):
    v = _real(x, name)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (got {v})")
    return v


def _positive(x, name, hi=None):
    v = _finite(x, name)
    if not v > 0.0:
        raise ValueError(f"{name} must be > 0 (got {v})")
    if hi is not None and v > hi:
        raise ValueError(f"{name} must be <= {hi:g} (got {v})")
    return v


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


# ----------------------------------------------------------------------------- RF noise spectrum
@dataclass(frozen=True)
class RFNoiseSpectrum:
    """Band-limited RF noise at the mixer RF port (record 4.1). kind 'rectangular_white' only: one-sided POWER
    density density_w_hz [W/Hz] referred to impedance_ohm over [f_low_hz, f_high_hz], zero outside BY DECLARATION
    (never an unlimited white spectrum). Zero-mean WSS; Gaussianity is not assumed. source: 'declared' (a spectrum at
    the mixer RF port) or 'stage4_equivalent_rectangle' (built by rf_noise_from_stage4; ASSUMED shape)."""
    density_w_hz: float
    f_low_hz: float
    f_high_hz: float
    impedance_ohm: float
    kind: str = "rectangular_white"
    source: str = "declared"

    def __post_init__(self):
        if self.kind != "rectangular_white":
            raise ValueError("only kind='rectangular_white' is implemented in 5.5 (record 4.1); any other shape is "
                             "refused, never inferred")
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        d = _finite(self.density_w_hz, "density_w_hz")
        if d < 0.0:
            raise ValueError(f"density_w_hz must be >= 0 (got {d})")
        fl = _positive(self.f_low_hz, "f_low_hz", F_MAX_HZ)
        fh = _positive(self.f_high_hz, "f_high_hz", F_MAX_HZ)
        if not fh > fl:
            raise ValueError(f"f_high_hz must exceed f_low_hz (got [{fl}, {fh}])")
        r = _positive(self.impedance_ohm, "impedance_ohm", 1e12)
        s0 = d * r
        if d > 0.0 and not (math.isfinite(s0) and s0 >= TINY):
            raise ValueError(f"s0 = density_w_hz * impedance_ohm = {s0!r} V^2/Hz underflows or overflows the normal "
                             "float64 range (record 11, R5.5C-02)")
        for k, v in (("density_w_hz", d), ("f_low_hz", fl), ("f_high_hz", fh), ("impedance_ohm", r)):
            object.__setattr__(self, k, v + 0.0)

    @property
    def voltage_density_v2_hz(self) -> float:
        """s0 = N0 R [V^2/Hz, one-sided]."""
        return self.density_w_hz * self.impedance_ohm


def rf_noise_from_stage4(stage4_result, passband_center_hz=None) -> RFNoiseSpectrum:
    """Equivalent rectangle of the accepted Stage 4 noise budget (record 4.2, amended 10.5 / R5.5D-08):
    density = matched_source_noise_budget.output_noise_psd_w_hz over [f_c - B_n/2, f_c + B_n/2], impedance =
    output_impedance_ohm (R_M). Nothing is added (no double counting). Refusals (ValueError): noise not configured;
    matched-source predicate false (noise_result.matched_source False or output_noise_power_w not finite - the budget
    density alone is never trusted because it keeps matched-source values under q_m != 1); no passband centre (or two
    different centres); B_n = 0; f_c - B_n/2 <= 0. The rectangle preserves the Stage 4 total noise power, NOT the
    |H(f)|^2 shape (ASSUMED)."""
    if not isinstance(stage4_result, s4.Stage4Result):
        raise TypeError("stage4_result must be a stage4.Stage4Result")
    r = stage4_result
    b = r.matched_source_noise_budget
    if r.noise_result is None or b is None:
        raise ValueError("Stage 4 noise is not configured: no noise budget to bridge (record 4.2)")
    P = r.output_noise_power_w
    if not r.noise_result.matched_source or P is None or not math.isfinite(P):
        raise ValueError("matched-source assumption false (q_m != 1 or output noise power undefined): the "
                         "matched-source budget does not describe the noise delivered to the mixer (record 4.2, 10.5)")
    fc_cfg = b.noise.passband_center_hz
    if passband_center_hz is None and fc_cfg is None:
        raise ValueError("no passband centre (center) in the Stage 4 noise configuration and none given: the spectral "
                         "position is UNDEFINED (record 4.2)")
    if passband_center_hz is not None:
        fc = _positive(passband_center_hz, "passband_center_hz", F_MAX_HZ)
        if fc_cfg is not None and fc != fc_cfg:
            raise ValueError(f"passband centre given ({fc}) differs from the Stage 4 configuration ({fc_cfg})")
    else:
        fc = float(fc_cfg)
    B = float(b.noise_bandwidth_hz)
    if not B > 0.0:
        raise ValueError(f"B_n = {B} Hz: a zero-width equivalent rectangle is refused (record 4.2)")
    fl, fh = fc - B / 2.0, fc + B / 2.0
    if not fl > 0.0:
        raise ValueError(f"f_c - B_n/2 = {fl} Hz <= 0: the rectangle would extend to non-positive frequencies")
    return RFNoiseSpectrum(density_w_hz=float(b.output_noise_psd_w_hz), f_low_hz=fl, f_high_hz=fh,
                           impedance_ohm=float(r.output_impedance_ohm), source=BRIDGE_SOURCE)


# ----------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class MixerNoiseConfig:
    """Noise at the mixer (record 4, 5, 10.5). rf_noise: RFNoiseSpectrum or None. additive_density_v2_hz e_I^2
    (one-sided V^2/Hz across R_IF, per branch; I branch and the real mixer), additive_density_q_v2_hz e_Q^2 (None:
    equal to e_I^2), white over the DECLARED band [0, additive_band_hz] (required when any density > 0),
    additive_iq_correlation c in [-1, 1] (zero-lag I/Q correlation of the additive noise; default 0 = independent
    branch noise, PROJECT ASSUMPTION). stage4_includes_mixer_noise: the Stage 4 chain already represents the mixer;
    then additive noise AND the Stage 4 bridge spectrum are refused (double counting; record 4.3, 10.5 R5.5D-09).
    rf_feedthrough_present: an RF-noise feedthrough path exists (not modelled); bands overlapping the RF noise band are
    refused (record 5.3)."""
    rf_noise: RFNoiseSpectrum | None = None
    additive_density_v2_hz: float = 0.0
    additive_density_q_v2_hz: float | None = None
    additive_band_hz: float | None = None
    additive_iq_correlation: float = 0.0
    stage4_includes_mixer_noise: bool = False
    rf_feedthrough_present: bool = False

    def __post_init__(self):
        s = lambda k, v: object.__setattr__(self, k, v)
        if self.rf_noise is not None and not isinstance(self.rf_noise, RFNoiseSpectrum):
            raise TypeError("rf_noise must be an RFNoiseSpectrum or None")
        for k in ("stage4_includes_mixer_noise", "rf_feedthrough_present"):
            if not isinstance(getattr(self, k), bool):
                raise TypeError(f"{k} must be a bool")
        eI = _finite(self.additive_density_v2_hz, "additive_density_v2_hz")
        eQ = eI if self.additive_density_q_v2_hz is None else _finite(self.additive_density_q_v2_hz,
                                                                        "additive_density_q_v2_hz")
        if eI < 0.0 or eQ < 0.0:
            raise ValueError("additive densities must be >= 0")
        c = _finite(self.additive_iq_correlation, "additive_iq_correlation")
        if abs(c) > 1.0:
            raise ValueError(f"additive_iq_correlation must lie in [-1, 1] (got {c})")
        for k, e in (("additive_density_v2_hz", eI), ("additive_density_q_v2_hz", eQ)):
            if e > 0.0 and not (e >= TINY and math.isfinite(e * F_MAX_HZ)):
                raise ValueError(f"{k} = {e!r} underflows or its band integral overflows float64 (R5.5C-02)")
        if self.additive_band_hz is not None:
            s("additive_band_hz", _positive(self.additive_band_hz, "additive_band_hz", F_MAX_HZ))
        elif eI > 0.0 or eQ > 0.0:
            raise ValueError("a nonzero additive density needs a declared band additive_band_hz (never an unlimited "
                             "white spectrum; record 5.1)")
        if self.stage4_includes_mixer_noise:
            if eI > 0.0 or eQ > 0.0:
                raise ValueError("double counting: stage4_includes_mixer_noise=True and a nonzero additive mixer "
                                 "noise (record 4.3)")
            if self.rf_noise is not None and self.rf_noise.source == BRIDGE_SOURCE:
                raise ValueError("double counting: stage4_includes_mixer_noise=True and an RF spectrum bridged from "
                                 "that Stage 4 output (its gain and T_e would be applied/folded twice; record 10.5)")
        s("additive_density_v2_hz", eI + 0.0)
        s("additive_density_q_v2_hz", eQ + 0.0)
        s("additive_iq_correlation", c + 0.0)


# ----------------------------------------------------------------------------- noise-temperature helpers (5.2)
def additive_density_from_dsb_temperature(T_dsb_k, conversion_gain, if_impedance_ohm) -> float:
    """e^2 = 2 k T_DSB G_c R_IF [V^2/Hz, one-sided] for ONE real branch (record 5.2; equal sideband gains, input plane
    = RF port, source at T0 in both sidebands, difference region)."""
    T = _finite(T_dsb_k, "T_dsb_k")
    if T < 0.0:
        raise ValueError("T_dsb_k must be >= 0")
    return 2.0 * K_B * T * _positive(conversion_gain, "conversion_gain") * _positive(if_impedance_ohm,
                                                                                         "if_impedance_ohm")


def dsb_noise_factor(T_dsb_k) -> float:
    """F_DSB = 1 + T_DSB / T0 (record 5.2; one real branch)."""
    T = _finite(T_dsb_k, "T_dsb_k")
    if T < 0.0:
        raise ValueError("T_dsb_k must be >= 0")
    return 1.0 + T / T0_K


def ssb_noise_factor_from_dsb(F_dsb) -> float:
    """F_SSB = 2 F_DSB (record 5.2, 10.5): counts the image-band source noise at T0 (noiseless mixer: F_SSB = 2,
    3.01 dB). Equal sideband gains, image band open, one real branch; not for an image-separating I/Q output."""
    F = _finite(F_dsb, "F_dsb")
    if F < 1.0:
        raise ValueError("F_dsb must be >= 1")
    return 2.0 * F


# ----------------------------------------------------------------------------- core
def _conversion(mixer, R_RF):
    """5.1 voltage conversion g and conversion gain G_c (record 5.1 section 2.3, same formulas as mixer.mix_real)."""
    R_IF = mixer.if_impedance_ohm
    if mixer.model == "multiplier":
        g = mixer.k_m_per_v * mixer.lo_amplitude_v / 2.0
        Gc = g * g * R_RF / R_IF
    else:
        Gc = 10.0 ** (mixer.conversion_gain_db / 10.0)
        g = math.sqrt(Gc * R_IF / R_RF)
    if not (math.isfinite(Gc) and Gc > 0.0 and math.isfinite(g) and g * g > 0.0):
        raise ValueError(f"conversion parameters overflow or underflow float64 (g = {g!r}, G_c = {Gc!r})")
    rho = 1.0 if mixer.sum_to_difference_ratio is None else float(mixer.sum_to_difference_ratio)
    return g, Gc, rho


def _ov(a, b, c, d):
    """Overlap length of [a, b] and [c, d] (0 when disjoint)."""
    return np.maximum(0.0, np.minimum(b, d) - np.maximum(a, c))


class _Ctx:
    """Shared evaluation of the inputs (one place for validation and the converted-noise decision)."""

    def __init__(self, mixer, waveform, rf_impedance_ohm, noise):
        if not isinstance(mixer, mx.MixerConfig):
            raise TypeError("mixer must be a mixer.MixerConfig")
        if not isinstance(waveform, wf.Waveform):
            raise TypeError("waveform must be a waveform.Waveform")
        if not isinstance(noise, MixerNoiseConfig):
            raise TypeError("noise must be a MixerNoiseConfig")
        R_RF = _positive(rf_impedance_ohm, "rf_impedance_ohm", 1e12)
        sp = noise.rf_noise
        if sp is not None and sp.impedance_ohm != R_RF:
            raise ValueError(f"impedance mismatch: rf_noise.impedance_ohm = {sp.impedance_ohm} ohm but "
                             f"rf_impedance_ohm = {R_RF} ohm; one source of truth is required (record 10.4)")
        self.g, self.Gc, self.rho = _conversion(mixer, R_RF)
        self.g2, self.rho2 = self.g * self.g, self.rho * self.rho
        self.R_RF, self.R_IF = R_RF, mixer.if_impedance_ohm
        self.source = "none" if sp is None else sp.source
        if sp is not None and sp.density_w_hz == 0.0:
            sp = None                     # zero RF noise converts to exactly zero for any LO (record 11, R5.5C-08)
        if sp is not None:
            gs = self.g2 * sp.voltage_density_v2_hz
            if not (gs >= GUARD and (self.rho == 0.0 or self.rho2 * gs >= GUARD)):
                raise ValueError(f"g^2 s0 = {gs!r} V^2/Hz (rho^2 g^2 s0 = {self.rho2 * gs!r}) is below {GUARD:.3g}: "
                                 "band integrals could underflow; refused (record 11, R5.5C-02)")
            if not math.isfinite(gs * (2.0 + self.rho2) * 1.0e4 * 4.0 * F_MAX_HZ):
                raise ValueError(f"g^2 s0 = {gs!r} V^2/Hz: band integrals could overflow float64; refused (R5.5C-02)")
        self.noise, self.sp = noise, sp
        self.cw = isinstance(waveform, wf.CWWaveform)
        self.f0 = float(waveform.f0) if self.cw else float("nan")
        self.waveform_kind = type(waveform).__name__
        self.evaluated, self.reason, self.rho_split = True, "", self.rho != 1.0
        if sp is None:
            self.s0, self.fa, self.fb = 0.0, 0.0, 0.0
        else:
            self.s0, self.fa, self.fb = sp.voltage_density_v2_hz, sp.f_low_hz, sp.f_high_hz
            if not self.cw:
                self.evaluated = False
                self.reason = (f"converted RF noise NOT EVALUATED for {self.waveform_kind}: the LO is not one "
                               "sinusoid (record section 6); this is not zero")
            elif self.rho != 1.0 and self.fb - self.fa >= 2.0 * self.f0:
                self.evaluated = False
                self.reason = ("sum and difference images overlap (f_b - f_a >= 2 f0) with rho != 1: the rho split is "
                               "undefined (record 3.5, 10.6)")
        eI, eQ = noise.additive_density_v2_hz, noise.additive_density_q_v2_hz
        self.eI2, self.eQ2, self.c = eI, eQ, noise.additive_iq_correlation
        self.fadd = noise.additive_band_hz

    # -- point helpers
    def add_mask(self, fabs, e2):
        """Per-branch domain of the additive density e2 (record 5.1, 11 / R5.5C-04): defined everywhere when e2 = 0."""
        if e2 == 0.0:
            return np.ones(fabs.shape, bool)
        return fabs <= self.fadd

    def feed_mask(self, fabs):
        """True where an RF-noise feedthrough would add unmodelled content (record 5.3)."""
        if not (self.noise.rf_feedthrough_present and self.sp is not None):
            return np.zeros(fabs.shape, bool)
        return (fabs >= self.fa) & (fabs <= self.fb)

    def sn(self, x):
        """Two-sided RF voltage PSD of the rectangle, S_n(x) = s0/2 on fa <= |x| <= fb."""
        ax = np.abs(x)
        return np.where((ax >= self.fa) & (ax <= self.fb), self.s0 / 2.0, 0.0) if self.sp is not None else \
            np.zeros(np.shape(x))

    def AB(self, f):
        """A = S_n(f - f0), B = S_n(f + f0) with rho^2 on the SUM contributions (record 3.5, 7.2)."""
        A = self.sn(f - self.f0)
        B = self.sn(f + self.f0)
        A = np.where(f - self.f0 > 0.0, self.rho2 * A, A)
        B = np.where(f + self.f0 < 0.0, self.rho2 * B, B)
        return A, B

    # -- band helpers
    def bands(self, bands_hz):
        b = np.array(bands_hz, dtype=float).reshape(-1, 2) if len(bands_hz) else np.zeros((0, 2))
        if not np.all(np.isfinite(b)):
            raise ValueError("bands must be finite")
        f1, f2 = b[:, 0], b[:, 1]
        if np.any(f1 < 0.0) or np.any(f2 <= f1) or np.any(f2 > F_MAX_HZ):
            raise ValueError("every band needs 0 <= f1 < f2 <= 1e12 Hz")
        return b, f1, f2

    def lengths(self, f1, f2):
        """Overlap lengths (upper, lower, sum) of record (3.6) (O1 algebra, record 10.2 error model)."""
        f0, fa, fb = self.f0, self.fa, self.fb
        up = _ov(f0 + f1, f0 + f2, fa, fb)
        lo = _ov(f0 - np.minimum(f2, f0), f0 - np.minimum(f1, f0), fa, fb)
        sm = _ov(np.maximum(f1, f0) - f0, np.maximum(f2, f0) - f0, fa, fb)
        return up, lo, sm

    def conv_band(self, f1, f2):
        """One-sided converted band variance g^2 s0 (L_up + L_lo + rho^2 L_sum) and the edge-rounding part of (10.1)."""
        n = f1.size
        if self.sp is None:
            return np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        if not self.evaluated:
            nan = np.full(n, np.nan)
            return nan, nan, nan, nan, nan, nan
        up, lo, sm = self.lengths(f1, f2)
        gs = self.g2 * self.s0
        V = gs * (up + lo) + self.rho2 * gs * sm
        S = self.f0 + self.fa + self.fb + f1 + f2
        edge = 3.0 * U * S * gs * (2.0 + self.rho2)
        return V, edge, up, lo, sm, np.full(n, gs)

    def add_band(self, e2, f1, f2):
        if e2 == 0.0:
            return np.zeros(f1.size), np.zeros(f1.size)
        ok = f2 <= self.fadd
        L = np.where(ok, f2 - f1, np.nan)
        return e2 * L, L

    def band_ok(self, f1, f2):
        ok = np.ones(f1.size, bool)
        if self.noise.rf_feedthrough_present and self.sp is not None:
            ok &= ~((f2 > self.fa) & (f1 < self.fb))
        return ok


def _freqs(frequencies_hz, nonnegative):
    f = np.asarray(frequencies_hz, dtype=float).reshape(-1)
    if not np.all(np.isfinite(f)):
        raise ValueError("frequencies must be finite")
    if nonnegative and np.any(f < 0.0):
        raise ValueError("the real one-sided PSD is defined for f >= 0 only")
    if np.any(np.abs(f) > F_MAX_HZ):
        raise ValueError("|f| must be <= 1e12 Hz")
    return f


def _meta(units, kinds):
    """Read-only metadata mappings (record 11, R5.5C-11)."""
    P = MappingProxyType
    return dict(units=P(dict(units)), kinds=P(dict(kinds)), conventions=P(dict(CONVENTIONS)),
                reference_planes=P(dict(REFERENCE_PLANES)), provenance=P(dict(pv.describe())))


# ----------------------------------------------------------------------------- real mixer
REAL_UNITS = {
    "frequencies_hz": "Hz", "psd_v2_hz": "V^2/Hz (one-sided, across R_IF, time-averaged)",
    "converted_difference_psd_v2_hz": "V^2/Hz (one-sided)", "converted_sum_psd_v2_hz": "V^2/Hz (one-sided)",
    "additive_psd_v2_hz": "V^2/Hz (one-sided)", "bands_hz": "Hz", "band_variance_v2": "V^2",
    "band_converted_variance_v2": "V^2", "band_additive_variance_v2": "V^2", "band_power_w": "W (across R_IF)",
    "band_error_bound_v2": "V^2 (absolute, record (10.1))", "voltage_conversion": "1 (g)",
    "conversion_gain": "1 (G_c, power ratio)", "rf_impedance_ohm": "ohm", "if_impedance_ohm": "ohm",
    "lo_frequency_hz": "Hz",
}
REAL_KINDS = {
    "frequencies_hz": "coordinate", "bands_hz": "coordinate", "psd_v2_hz": "expected_value",
    "converted_difference_psd_v2_hz": "expected_value", "converted_sum_psd_v2_hz": "expected_value",
    "additive_psd_v2_hz": "expected_value", "additive_defined": "indicator", "band_variance_v2": "expected_value",
    "band_converted_variance_v2": "expected_value", "band_additive_variance_v2": "expected_value",
    "band_power_w": "expected_value", "band_defined": "indicator", "band_error_bound_v2": "bound",
    "converted_evaluated": "indicator", "rho_split_applied": "indicator", "voltage_conversion": "parameter",
    "conversion_gain": "parameter", "sum_to_difference_ratio": "parameter", "rf_impedance_ohm": "parameter",
    "if_impedance_ohm": "parameter", "lo_frequency_hz": "parameter",
}


@dataclass(frozen=True)
class RealNoiseResult:
    """Time-averaged noise statistics at the IF port of the real mixer (record 3, 5, 10). SYNTHETIC."""
    frequencies_hz: np.ndarray
    psd_v2_hz: np.ndarray
    converted_difference_psd_v2_hz: np.ndarray
    converted_sum_psd_v2_hz: np.ndarray
    additive_psd_v2_hz: np.ndarray
    additive_defined: np.ndarray
    bands_hz: np.ndarray
    band_variance_v2: np.ndarray
    band_converted_variance_v2: np.ndarray
    band_additive_variance_v2: np.ndarray
    band_power_w: np.ndarray
    band_defined: np.ndarray
    band_error_bound_v2: np.ndarray
    converted_evaluated: bool
    converted_reason: str
    rho_split_applied: bool
    voltage_conversion: float
    conversion_gain: float
    sum_to_difference_ratio: float
    rf_impedance_ohm: float
    if_impedance_ohm: float
    lo_frequency_hz: float
    waveform_kind: str
    rf_noise_source: str
    units: dict = field(default_factory=lambda: dict(REAL_UNITS))
    kinds: dict = field(default_factory=lambda: dict(REAL_KINDS))
    conventions: dict = field(default_factory=dict)
    reference_planes: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = SCOPE


def mixer_noise_real(mixer, waveform, rf_impedance_ohm, noise, frequencies_hz=(), bands_hz=()) -> RealNoiseResult:
    """Time-averaged one-sided IF noise PSD (at frequencies_hz >= 0) and band statistics (bands_hz, one-sided
    [f1, f2]) of the real mixer (record (3.6), 5.1, 10). rf_impedance_ohm is R_RF of the 5.1 conversion and must equal
    rf_noise.impedance_ohm (record 10.4). Converted noise: CW only (NaN + reason otherwise); additive noise: every
    waveform, NaN beyond its declared band unless zero. Bands overlapping the RF noise band are refused when
    rf_feedthrough_present. No sample path, no SNR."""
    c = _Ctx(mixer, waveform, rf_impedance_ohm, noise)
    f = _freqs(frequencies_hz, True)
    # PSD points
    if c.sp is None:
        cd, cs = np.zeros(f.size), np.zeros(f.size)
    elif not c.evaluated:
        cd, cs = np.full(f.size, np.nan), np.full(f.size, np.nan)
    else:
        s0, f0, g2 = c.s0, c.f0, c.g2
        inband = lambda x: (x >= c.fa) & (x <= c.fb)
        cd = g2 * (np.where(inband(f0 + f), s0, 0.0) + np.where((f < f0) & inband(f0 - f), s0, 0.0))
        cs = c.rho2 * g2 * np.where((f > f0) & inband(f - f0), s0, 0.0)
    amask = c.add_mask(f, c.eI2)
    ad = np.where(amask, c.eI2, np.nan)
    tot = cd + cs + ad
    tot = np.where(c.feed_mask(f), np.nan, tot)
    # bands
    b, f1, f2 = c.bands(bands_hz)
    Vc, edge, *_ = c.conv_band(f1, f2)
    Va, _L = c.add_band(c.eI2, f1, f2)
    V = Vc + Va
    ok = c.band_ok(f1, f2) & np.isfinite(V)
    V = np.where(ok, V, np.nan)
    bound = np.where(ok, 32.0 * U * V + edge + ABS_TERM, np.nan)
    return RealNoiseResult(
        frequencies_hz=_ro(f), psd_v2_hz=_ro(tot), converted_difference_psd_v2_hz=_ro(cd),
        converted_sum_psd_v2_hz=_ro(cs), additive_psd_v2_hz=_ro(ad), additive_defined=_ro(amask), bands_hz=_ro(b),
        band_variance_v2=_ro(V), band_converted_variance_v2=_ro(np.where(ok, Vc, np.nan)),
        band_additive_variance_v2=_ro(Va), band_power_w=_ro(V / c.R_IF), band_defined=_ro(ok),
        band_error_bound_v2=_ro(bound), converted_evaluated=c.evaluated, converted_reason=c.reason,
        rho_split_applied=c.rho_split, voltage_conversion=c.g, conversion_gain=c.Gc, sum_to_difference_ratio=c.rho,
        rf_impedance_ohm=c.R_RF, if_impedance_ohm=c.R_IF, lo_frequency_hz=c.f0, waveform_kind=c.waveform_kind,
        rf_noise_source=c.source, **_meta(REAL_UNITS, REAL_KINDS))


# ----------------------------------------------------------------------------- I/Q mixer
IQ_UNITS = {
    "frequencies_hz": "Hz", "s_ii_v2_hz": "V^2/Hz (two-sided, time-averaged)", "s_qq_v2_hz": "V^2/Hz (two-sided)",
    "s_iq_v2_hz": "V^2/Hz (two-sided, complex)", "s_z_v2_hz": "V^2/Hz (two-sided, representation)",
    "c_z_v2_hz": "V^2/Hz (two-sided, complex pseudo-PSD)", "bands_hz": "Hz", "band_variance_i_v2": "V^2",
    "band_variance_q_v2": "V^2", "band_covariance_iq_v2": "V^2", "band_correlation_iq": "1",
    "band_cross_spectrum_iq_v2": "V^2 (complex; integral of S_IQ over positive f)", "band_power_i_w": "W",
    "band_power_q_w": "W", "band_error_bound_i_v2": "V^2", "band_error_bound_q_v2": "V^2",
    "band_covariance_error_bound_v2": "V^2", "a": "1", "b": "1", "voltage_conversion": "1 (g)",
    "conversion_gain": "1 (G_c)", "lo_frequency_hz": "Hz", "sum_to_difference_ratio": "1 (rho)",
    "rf_impedance_ohm": "ohm", "if_impedance_ohm": "ohm",
}
IQ_KINDS = {
    "frequencies_hz": "coordinate", "bands_hz": "coordinate", "s_ii_v2_hz": "expected_value",
    "s_qq_v2_hz": "expected_value", "s_iq_v2_hz": "expected_value", "s_z_v2_hz": "expected_value",
    "c_z_v2_hz": "expected_value", "additive_defined": "indicator", "band_variance_i_v2": "expected_value",
    "band_variance_q_v2": "expected_value", "band_covariance_iq_v2": "expected_value",
    "band_correlation_iq": "expected_value", "band_cross_spectrum_iq_v2": "expected_value",
    "band_power_i_w": "expected_value", "band_power_q_w": "expected_value", "band_defined": "indicator",
    "band_error_bound_i_v2": "bound", "band_error_bound_q_v2": "bound", "band_covariance_error_bound_v2": "bound",
    "a": "parameter", "b": "parameter", "proper": "indicator", "converted_evaluated": "indicator",
    "voltage_conversion": "parameter", "conversion_gain": "parameter", "lo_frequency_hz": "parameter",
    "rho_split_applied": "indicator", "sum_to_difference_ratio": "parameter", "rf_impedance_ohm": "parameter",
    "if_impedance_ohm": "parameter",
}


@dataclass(frozen=True)
class IQNoiseResult:
    """Time-averaged noise statistics of the I/Q branches and of z = I + jQ (record 7, 10). SYNTHETIC."""
    frequencies_hz: np.ndarray
    s_ii_v2_hz: np.ndarray
    s_qq_v2_hz: np.ndarray
    s_iq_v2_hz: np.ndarray
    s_z_v2_hz: np.ndarray
    c_z_v2_hz: np.ndarray
    additive_defined: np.ndarray
    bands_hz: np.ndarray
    band_variance_i_v2: np.ndarray
    band_variance_q_v2: np.ndarray
    band_covariance_iq_v2: np.ndarray
    band_correlation_iq: np.ndarray
    band_cross_spectrum_iq_v2: np.ndarray
    band_power_i_w: np.ndarray
    band_power_q_w: np.ndarray
    band_defined: np.ndarray
    band_error_bound_i_v2: np.ndarray
    band_error_bound_q_v2: np.ndarray
    band_covariance_error_bound_v2: np.ndarray
    a: complex
    b: complex
    proper: bool | None
    converted_evaluated: bool
    converted_reason: str
    voltage_conversion: float
    conversion_gain: float
    lo_frequency_hz: float
    waveform_kind: str
    rf_noise_source: str
    rho_split_applied: bool
    sum_to_difference_ratio: float
    rf_impedance_ohm: float
    if_impedance_ohm: float
    units: dict = field(default_factory=lambda: dict(IQ_UNITS))
    kinds: dict = field(default_factory=lambda: dict(IQ_KINDS))
    conventions: dict = field(default_factory=dict)
    reference_planes: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = SCOPE


def mixer_noise_iq(mixer, iq, waveform, rf_impedance_ohm, noise, frequencies_hz=(), bands_hz=()) -> IQNoiseResult:
    """Time-averaged two-sided spectral matrix [[S_II, S_IQ], [S_QI, S_QQ]] (S_QI = conj S_IQ), S_z and C_z of the
    I/Q mixer (record (7.2)-(7.7), 10) at frequencies_hz (any sign), and band statistics over one-sided bands
    (variances, zero-lag covariance and correlation, integral of S_IQ over positive f). Both branches see the SAME RF
    noise: no independence is assumed. The 5.2 gain error eps and phase error phi_e enter; the DC offsets are
    deterministic and do not enter. The LO phase theta_LO and the 5.3 delays (tau_lo shifts the LO phase only, tau_rx
    delays a stationary process) do not change these CW time averages, so no delay argument exists (record 6).
    Converted noise: CW only; additive noise: every waveform."""
    if not isinstance(iq, iqm.IQConfig):
        raise TypeError("iq must be an iq.IQConfig")
    c = _Ctx(mixer, waveform, rf_impedance_ohm, noise)
    eps, pe = float(iq.gain_error), float(iq.phase_error_rad)
    oe = 1.0 + eps
    sp_, cp_ = math.sin(pe), math.cos(pe)
    a, b = iqm.iq_coefficients(eps, pe)[:2]       # accepted 5.2 coefficients (record O3; R5.5C-03)
    f = _freqs(frequencies_hz, False)
    fabs = np.abs(f)
    # converted part
    if c.sp is None:
        A = B = np.zeros(f.size)
    elif not c.evaluated:
        A = B = np.full(f.size, np.nan)
    else:
        A, B = c.AB(f)
    g2, k = c.g2, oe * c.g2
    sii = g2 * (A + B)
    sqq = oe * oe * sii
    re = -k * sp_ * (A + B)                       # Re S_IQ = (1+eps) g^2 cos(Delta) (A+B), cos(Delta) = -sin(phi_e)
    im = k * cp_ * (B - A)                        # Im S_IQ = (1+eps) g^2 sin(Delta) (B-A), sin(Delta) = cos(phi_e)
    sz = 4.0 * g2 * (abs(a) ** 2 * B + abs(b) ** 2 * A)
    cz = 4.0 * g2 * (a * b) * (A + B)
    # additive part, per-branch domains (record 5.1, 11 / R5.5C-04)
    mI, mQ = c.add_mask(fabs, c.eI2), c.add_mask(fabs, c.eQ2)
    mIQ = mI & mQ                                 # cross terms, S_z and C_z need both branches
    eI, eQ = math.sqrt(c.eI2), math.sqrt(c.eQ2)
    aI = np.where(mI, c.eI2 / 2.0, np.nan)
    aQ = np.where(mQ, c.eQ2 / 2.0, np.nan)
    aIQ = np.where(mIQ, c.c * eI * eQ / 2.0, np.nan)
    sii, sqq, re = sii + aI, sqq + aQ, re + aIQ
    sz = sz + aI + aQ
    cz = cz + (aI - aQ) + 1j * (2.0 * aIQ)
    fm = c.feed_mask(fabs)
    bad = fm | ~mIQ                                # a complex value is either fully defined or fully NaN
    siq = np.empty(f.size, complex)
    siq.real, siq.imag = np.where(bad, np.nan, re), np.where(bad, np.nan, im)
    cz = np.where(bad, complex(np.nan, np.nan), cz)
    sz = np.where(bad, np.nan, sz)
    # bands
    bb, f1, f2 = c.bands(bands_hz)
    Vc, edge, up, lo, sm, gs = c.conv_band(f1, f2)
    VaI, L = c.add_band(c.eI2, f1, f2)
    VaQ, LQ = c.add_band(c.eQ2, f1, f2)
    feed_ok = c.band_ok(f1, f2)
    vI = Vc + VaI
    vQ = oe * oe * Vc + VaQ
    cadd = c.c * eI * eQ * L if (c.c != 0.0 and c.eI2 > 0.0 and c.eQ2 > 0.0) else np.zeros(f1.size)
    cov = -(oe * sp_) * Vc + cadd
    if c.sp is None:
        xs = np.zeros(f1.size, complex)
    elif not c.evaluated:
        xs = np.full(f1.size, complex(np.nan, np.nan))
    else:
        half = c.s0 / 2.0
        Aint = half * (lo + c.rho2 * sm)          # integral of A over positive f in [f1, f2]
        Bint = half * up                          # integral of B over positive f in [f1, f2]
        xs = k * ((-sp_ * (Aint + Bint)) + 1j * (cp_ * (Bint - Aint)))
    xs = xs + cadd / 2.0
    okI = feed_ok & np.isfinite(vI)
    okQ = feed_ok & np.isfinite(vQ)
    ok = okI & okQ & np.isfinite(cov)
    vI, vQ, cov = np.where(okI, vI, np.nan), np.where(okQ, vQ, np.nan), np.where(ok, cov, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        den = np.sqrt(vI * vQ)
        corr = np.where(ok & (den > 0.0), cov / np.where(den > 0.0, den, 1.0), np.nan)
    xs = np.where(ok, xs, complex(np.nan, np.nan))
    bI = np.where(okI, 32.0 * U * vI + edge + ABS_TERM, np.nan)
    bQ = np.where(okQ, 32.0 * U * vQ + oe * oe * edge + oe * oe * ABS_TERM, np.nan)
    s_abs = abs(oe * sp_)
    bC = np.where(ok, s_abs * (32.0 * U * Vc + edge) * (1.0 + 8.0 * U) + 16.0 * U * (s_abs * Vc + np.abs(cadd))
                  + (1.0 + s_abs) * ABS_TERM, np.nan)
    if c.sp is not None and not c.evaluated:
        proper = None
    else:
        conv_proper = c.sp is None or a * b == 0
        add_proper = c.eI2 == c.eQ2 and c.c == 0.0
        proper = bool(conv_proper and add_proper)
    nanf = lambda x: np.where(fm, np.nan, x)
    return IQNoiseResult(
        frequencies_hz=_ro(f), s_ii_v2_hz=_ro(nanf(sii)), s_qq_v2_hz=_ro(nanf(sqq)), s_iq_v2_hz=_ro(siq),
        s_z_v2_hz=_ro(sz), c_z_v2_hz=_ro(cz), additive_defined=_ro(mIQ),
        bands_hz=_ro(bb), band_variance_i_v2=_ro(vI), band_variance_q_v2=_ro(vQ), band_covariance_iq_v2=_ro(cov),
        band_correlation_iq=_ro(corr), band_cross_spectrum_iq_v2=_ro(xs), band_power_i_w=_ro(vI / c.R_IF),
        band_power_q_w=_ro(vQ / c.R_IF), band_defined=_ro(ok), band_error_bound_i_v2=_ro(bI),
        band_error_bound_q_v2=_ro(bQ), band_covariance_error_bound_v2=_ro(bC), a=complex(a), b=complex(b),
        proper=proper, converted_evaluated=c.evaluated, converted_reason=c.reason, voltage_conversion=c.g,
        conversion_gain=c.Gc, lo_frequency_hz=c.f0, waveform_kind=c.waveform_kind, rf_noise_source=c.source,
        rho_split_applied=c.rho_split, sum_to_difference_ratio=c.rho, rf_impedance_ohm=c.R_RF,
        if_impedance_ohm=c.R_IF, **_meta(IQ_UNITS, IQ_KINDS))
