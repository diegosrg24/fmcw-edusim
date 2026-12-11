"""Extension E4 - seeded TIME-DOMAIN REALIZATIONS of the Stage 4 receiver noise. SYNTHETIC.

Record: build_ext/E4/IMPLEMENTATION_NOTES.md (derivations, hypotheses, reuse map, limits).

WHAT IT ADDS. Stage 4.3 (rx_noise) and Stage 5.5 (mixer_noise) define EXPECTED-VALUE noise quantities only: a system
noise temperature, a noise bandwidth B_n, a noise power N = k T_sys B_n G, and the peak-envelope statistics
E|n_v|^2 = 2 R_M N_out (quadrature variance R_M N_out). This module draws ONE seeded sample path that has exactly those
second-order statistics:

    FlatBandNoisePSD         one-sided VOLTAGE PSD s0 [V^2/Hz] across an impedance R, flat on [f_lo, f_hi]
                             (s0 = N0 R with N0 the available power density; the same convention as
                             mixer_noise.RFNoiseSpectrum.voltage_density_v2_hz)
    realize_rf_noise         real zero-mean Gaussian WSS waveform at the RF rate fs > 2 f_hi (kind 'realization')
    realize_envelope_noise   circular complex Gaussian envelope z = I + jQ about a reference carrier f_ref (fs >= B_n)
    NoiseSource / NoiseRegistry
                             one physical noise contribution per source, an insertion point ('antenna_port' = source-
                             referred T_sys noise into a noiseless chain, 'receiver_output' = the budget noise already
                             at the receiver output), and the REFUSAL of every double-counted contribution (rules N1-N3,
                             mirrors stage5 rules C1 / C8)

BUDGET vs REALIZATION. The Stage 4/5.5 numbers are STATISTICAL BUDGETS (expected values, kind 'model_prediction'). A
realization object holds ONE draw (kind 'realization'); its sample variance differs from the budget by the chi-square
sampling error DERIVED below. The budget numbers are never recomputed here: sources are built from
rx_noise.NoiseBudget / mixer_noise.rf_noise_from_stage4.

CONSTRUCTION (exact relation for the model, numerical discretization of the record, educational simplification of the
physics). A record of N samples is the PERIODIC EXTENSION of a trigonometric sum (the DFT grid df = fs / N):
    x[n] = sum_k ( a_k cos(2 pi k n / N) + b_k sin(2 pi k n / N) ),   a_k, b_k ~ N(0, sigma_k^2) independent,
    sigma_k^2 = s0 * overlap_k,  overlap_k = |[(k - 1/2) df, (k + 1/2) df] n [f_lo, f_hi]|  [Hz]
so the ENSEMBLE variance is sum_k sigma_k^2 = s0 (f_hi - f_lo) EXACTLY (to float rounding), also for band edges that are
not on the DFT grid (edge bins carry the fractional overlap). The process is zero-mean, Gaussian, wide-sense stationary
and PERIODIC with period N / fs: its covariance is the periodic one, C[L] = sum_k sigma_k^2 cos(2 pi k L / N)
(`rf_covariance_v2`), which approximates the continuous band-limited covariance s0 [sin(2 pi f_hi tau) - sin(2 pi f_lo tau)]
/ (2 pi tau) with |error| <= pi |tau| df var (Lipschitz bound, DERIVED) and is exact on the DFT grid. A white-in-band PSD is
therefore a PIXELATED spectrum at resolution df; the record must contain >= MIN_BAND_BINS bins of the band. For the
real RF waveform the DC and Nyquist bins are empty by construction, so the sample mean is zero to rounding; the complex
ENVELOPE band contains the f_ref (baseband DC) bin, so its sample mean is random, O(rms / sqrt(M_eff)) (see
ASSUMPTIONS_ENVELOPE).

SAMPLE-VARIANCE STATISTICS (DERIVED, Parseval). mean(x^2) = sum_k (a_k^2 + b_k^2) / 2 (exactly), so E mean(x^2) = var and
Var(mean(x^2)) = sum_k sigma_k^4: relative standard error 1 / sqrt(M_eff), M_eff = (sum sigma_k^2)^2 / sum sigma_k^4 (the
effective number of bins; 2 M_eff = 2 B T Nyquist-rate independent samples, i.e. chi-square with 2 M_eff degrees of
freedom). The same holds for mean |z|^2 of the envelope.

ENVELOPE CONVENTION (project 'peak complex envelope', rx_noise CONVENTIONS['envelope']). v(t) = Re{ z(t) e^{j 2 pi f_ref t} },
P = E|z|^2 / (2 R). For a real passband waveform of variance s0 B_n the envelope is circular with E|z|^2 = 2 s0 B_n and
Var(I) = Var(Q) = s0 B_n (I, Q uncorrelated at equal time; independent for Gaussian). With s0 = R N_out / B_n this is the
budget's output_envelope_mean_square_v2 = 2 R_M N_out and output_quadrature_variance_v2 = R_M N_out. I and Q are
uncorrelated at ALL lags when the band is centred on f_ref (symmetric spectrum), and uncorrelated only at equal time otherwise.

INSERTION POINTS AND CORRELATION. A source is DRAWN at its insertion plane. Propagation to another plane is the exact linear
map of the receive chain (rx_chain.CONVENTIONS['cascade']): voltage factor sqrt(G R_M / R_ref) and a constant phase LAG theta
(the chain's total insertion phase; envelope: z -> z e^{-j theta}; real waveform: every positive-frequency bin times e^{-j theta}).
Noise at two planes of the SAME source is therefore completely coherent (|correlation| = 1; the real-waveform zero-lag
correlation is cos theta, the envelope correlation e^{j theta}). Different physical sources are drawn from different
numpy SeedSequence streams (spawn key = SHA-256 of the physical-source id) and are independent. The stream of numpy default_rng
is version dependent (the seed is recorded; bit identity holds only for the same numpy version and platform byte order).

NOT HERE. Mixing (E5), IF filtering (E6), phase noise, 1/f noise, clutter, mismatched sources (the matched-source predicate of
the Stage 4 bridge is inherited), non-flat shapes (the Stage 4 equivalent rectangle preserves the total power, NOT the |H(f)|^2
shape: ASSUMED). Gaussianity, whiteness in band, independence of bins, zero mean and stationarity are MODEL ASSUMPTIONS of
the synthesis, not measured properties of hardware. Laboratory noise values are UNKNOWN; every number is an EXAMPLE.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from . import mixer_noise as mn
from . import provenance as pv
from . import rx_chain as rc
from . import stage4 as s4
from . import stage5 as s5

PHYSICAL_STAGE4_THERMAL = "stage4_receiver_thermal"
PLANES = ("antenna_port", "receiver_output")
MIN_BAND_BINS = 8                 # PROJECT POLICY (not derived): fewer DFT bins in the band is a few sinusoids, not noise
MAX_SAMPLES = 1 << 24
MIN_SAMPLES = 16
F_MAX_HZ = 1.0e12
_DROP = 1.0e-12                   # bin overlaps below _DROP * df are rounding residue of aligned edges and are dropped
_EPS = float(np.finfo(float).eps)

UNITS = MappingProxyType({
    "samples_v": "V (real RF waveform across the plane impedance)",
    "samples_envelope_v": "V (complex peak envelope z = I + jQ across the plane impedance; v = Re{z e^{j 2 pi f_ref t}})",
    "t_s": "s", "fs_hz": "Hz", "n": "1", "seed": "1", "df_hz": "Hz", "n_band_bins": "1", "n_effective_bins": "1",
    "expected_variance_v2": "V^2 (ensemble variance of the construction, = s0 B_n)",
    "expected_rms_v": "V", "expected_mean_square_v2": "V^2 (E|z|^2 = 2 s0 B_n)",
    "expected_quadrature_variance_v2": "V^2 (per quadrature, = s0 B_n)",
    "sample_power_relative_se": "1 (relative standard error of the sample mean power, DERIVED, = 1 / sqrt(M_eff))",
    "density_v2_hz": "V^2/Hz (one-sided, across impedance_ohm)", "impedance_ohm": "ohm", "f_ref_hz": "Hz",
    "f_low_hz": "Hz", "f_high_hz": "Hz",
})
KINDS = MappingProxyType({
    "samples_v": "realization", "samples_envelope_v": "realization", "t_s": "coordinate", "fs_hz": "parameter",
    "n": "parameter", "seed": "parameter", "df_hz": "parameter", "n_band_bins": "parameter",
    "n_effective_bins": "model_prediction", "expected_variance_v2": "model_prediction",
    "expected_rms_v": "model_prediction", "expected_mean_square_v2": "model_prediction",
    "expected_quadrature_variance_v2": "model_prediction", "sample_power_relative_se": "model_prediction",
    "density_v2_hz": "parameter", "impedance_ohm": "parameter", "f_ref_hz": "parameter", "f_low_hz": "parameter",
    "f_high_hz": "parameter",
})
ASSUMPTIONS = MappingProxyType({
    "gaussianity": "every sample is a sum of independent Gaussian bin amplitudes (exactly Gaussian by construction); real thermal noise is Gaussian only as a model",
    "zero_mean": "RF waveform: DC and Nyquist bins are empty, so the sample mean = 0 to rounding (the envelope has its own text, ASSUMPTIONS_ENVELOPE)",
    "stationarity": "wide-sense stationary and PERIODIC with period n / fs (periodic extension of the finite record)",
    "whiteness_in_band": "flat one-sided PSD s0 on [f_lo, f_hi], zero outside by declaration (pixelated at df = fs / n)",
    "independence": "bins independent; I and Q independent at equal time (circular); different physical sources independent; the same source at two planes coherent",
    "classical_psd": "classical k T density (Stage 4.3 convention); no Planck factor, no zero-point term",
})
# The complex envelope keeps every RF assumption except the zero mean: its band contains the f_ref bin (baseband DC), so the
# sample mean of ONE draw is a random variable (DERIVED: mean(z) = bin-0 amplitude, E|mean z|^2 = 2 s0 w_0, w_0 = overlap of
# the baseband DC bin with the band; zero only when the band does not contain f_ref).
ASSUMPTIONS_ENVELOPE = MappingProxyType({
    **ASSUMPTIONS,
    "zero_mean": ("E z = 0 (ensemble); the sample mean of ONE draw is NOT zero when the band contains f_ref: "
                  "E|mean z|^2 = 2 s0 w_0 (w_0 = overlap of the baseband DC bin with the band), i.e. O(rms / sqrt(M_eff)); "
                  "it is zero to rounding only when the band does not contain f_ref"),
})
CONVENTIONS = MappingProxyType({
    "psd": "one-sided voltage PSD s0 = N0 R [V^2/Hz]; variance of the real waveform s0 (f_hi - f_lo) = R N",
    "envelope": ("peak convention v = Re{z e^{j 2 pi f_ref t}}: E|z|^2 = 2 R N, Var(I) = Var(Q) = R N (rx_noise "
                 "CONVENTIONS['envelope']; budget output_envelope_mean_square_v2, output_quadrature_variance_v2)"),
    "planes": ("antenna_port: voltage across R_ref, N_in = k T_sys B_n; receiver_output: across R_M, N_out = G N_in; "
               "v_out = sqrt(G R_M / R_ref) e^{-j theta} v_in (rx_chain cascade law)"),
    "covariance": "periodic: C[L] = sum_k sigma_k^2 cos(2 pi k L / n); envelope E[z[m+L] conj z[m]] = 2 s0 sum_m w_m e^{j 2 pi m L / n}",
    "rng": "numpy default_rng(seed) (standalone) or default_rng(SeedSequence(seed, spawn_key=stream)); NUMPY-VERSION DEPENDENT",
    "budget_vs_realization": "budget = expected value (model_prediction); realization = one draw (realization)",
    "tolerances": "sample power: relative standard error 1 / sqrt(M_eff) (DERIVED, Parseval); no certified bound",
})
SCOPE = ("seeded time-domain realization of the Stage 4 receiver noise (RF waveform or complex envelope) with exactly the "
         "budget second-order statistics; NOT mixing, NOT filtering, NOT phase / 1/f noise, NOT clutter, NOT a "
         "measured spectrum")
VALIDITY_NOTE = ("valid for a matched source and a flat in-band PSD at the record resolution df = fs / n; the sample "
                 "power of one draw fluctuates by 1 / sqrt(M_eff) around the budget (not a defect); inference from a "
                 "record needs observation time T >= several / B_n and a band of >= MIN_BAND_BINS bins; the stream is "
                 "numpy-version dependent")


class NoiseTimeRefusal(ValueError):
    """An unsupported or invalid request. `parameter` names the offending parameter (pattern of stage7.Stage7Refusal)."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


class NoiseDoubleCountingRefusal(NoiseTimeRefusal):
    """One physical noise contribution would be inserted or carried twice (rules N1, N2, N3)."""


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _real(x, name, *, positive=False, nonneg=False, hi=None):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise NoiseTimeRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise NoiseTimeRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise NoiseTimeRefusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise NoiseTimeRefusal(name, f"must be >= 0, got {x!r}")
    if hi is not None and v > hi:
        raise NoiseTimeRefusal(name, f"must be <= {hi:g}, got {x!r}")
    return v + 0.0


def _seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2 ** 128:
        raise NoiseTimeRefusal("seed", f"must be an integer in [0, 2**128), got {seed!r}")
    return int(seed)


def _n(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise NoiseTimeRefusal("n", f"must be an integer, got {n!r}")
    n = int(n)
    if not (MIN_SAMPLES <= n <= MAX_SAMPLES) or n % 2:
        raise NoiseTimeRefusal("n", f"must be an EVEN integer in [{MIN_SAMPLES}, {MAX_SAMPLES}], got {n}")
    return n


def _stream(stream) -> tuple:
    """Validated SeedSequence spawn key: None or a tuple / list of integers in [0, 2**32) (bool, float, str refused)."""
    if stream is None:
        return ()
    if not isinstance(stream, (tuple, list)):
        raise NoiseTimeRefusal("stream", f"must be a tuple of non-negative integers < 2**32, got {stream!r}")
    for s in stream:
        if isinstance(s, bool) or not isinstance(s, (int, np.integer)) or not 0 <= int(s) < 2 ** 32:
            raise NoiseTimeRefusal("stream", f"every element must be an integer in [0, 2**32), got {s!r}")
    return tuple(int(s) for s in stream)


def _flat_psd(psd) -> "FlatBandNoisePSD":
    """FlatBandNoisePSD, or a mixer_noise.RFNoiseSpectrum converted to one; anything else is refused ('psd')."""
    if isinstance(psd, mn.RFNoiseSpectrum):
        psd = FlatBandNoisePSD.from_rf_spectrum(psd)
    if not isinstance(psd, FlatBandNoisePSD):
        raise NoiseTimeRefusal("psd", "must be a FlatBandNoisePSD or a mixer_noise.RFNoiseSpectrum")
    return psd


def _lags(lags) -> np.ndarray:
    """1-D array of finite real lags [samples] (NaN, inf, complex, non-numeric and N-d input refused)."""
    try:
        a = np.atleast_1d(np.asarray(lags))
    except (ValueError, TypeError) as e:
        raise NoiseTimeRefusal("lags", f"must be a finite real number or a 1-D sequence of them: {e}") from e
    if a.ndim != 1 or a.dtype.kind not in "iuf" or not np.all(np.isfinite(a)):
        raise NoiseTimeRefusal("lags", "must be a finite real number or a 1-D sequence of finite real numbers")
    return a.astype(float)


def _rng(seed, stream):
    if len(stream) == 0:
        return np.random.default_rng(seed)
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=stream))


def stream_key(physical_source: str) -> tuple:
    """SeedSequence spawn key of a physical source: four 32-bit words of SHA-256(physical_source). Different physical
    sources therefore never share a stream for the same seed (independence); the same id always gives the same key."""
    if not isinstance(physical_source, str) or not physical_source:
        raise NoiseTimeRefusal("physical_source", "must be a non-empty str")
    d = hashlib.sha256(physical_source.encode("utf-8")).digest()
    return tuple(int.from_bytes(d[4 * i:4 * i + 4], "little") for i in range(4))


# ----------------------------------------------------------------------------------------------------------- PSD
@dataclass(frozen=True)
class FlatBandNoisePSD:
    """One-sided voltage PSD s0 [V^2/Hz] across impedance_ohm, flat on [f_low_hz, f_high_hz] and ZERO outside by
    declaration (never unlimited white noise). s0 = N0 R with N0 the one-sided available power density [W/Hz]."""
    density_v2_hz: float
    f_low_hz: float
    f_high_hz: float
    impedance_ohm: float

    def __post_init__(self):
        s0 = _real(self.density_v2_hz, "density_v2_hz", nonneg=True)
        fl = _real(self.f_low_hz, "f_low_hz", positive=True, hi=F_MAX_HZ)
        fh = _real(self.f_high_hz, "f_high_hz", positive=True, hi=F_MAX_HZ)
        if not fh > fl:
            raise NoiseTimeRefusal("f_high_hz", f"must exceed f_low_hz (got [{fl}, {fh}])")
        r = _real(self.impedance_ohm, "impedance_ohm", positive=True, hi=1e12)
        for k, v in (("density_v2_hz", s0), ("f_low_hz", fl), ("f_high_hz", fh), ("impedance_ohm", r)):
            object.__setattr__(self, k, v)

    @property
    def bandwidth_hz(self) -> float:
        return self.f_high_hz - self.f_low_hz

    @property
    def center_hz(self) -> float:
        return 0.5 * (self.f_low_hz + self.f_high_hz)

    @property
    def variance_v2(self) -> float:
        """s0 B_n = R N [V^2]: variance of the real waveform = quadrature variance of the envelope."""
        return self.density_v2_hz * self.bandwidth_hz

    @property
    def available_power_w(self) -> float:
        """N = s0 B_n / R [W] (the budget noise power in B_n at this plane)."""
        return self.variance_v2 / self.impedance_ohm

    @classmethod
    def from_rf_spectrum(cls, spectrum: "mn.RFNoiseSpectrum") -> "FlatBandNoisePSD":
        """Reuse of mixer_noise.RFNoiseSpectrum (its voltage_density_v2_hz = N0 R)."""
        if not isinstance(spectrum, mn.RFNoiseSpectrum):
            raise NoiseTimeRefusal("spectrum", "must be a mixer_noise.RFNoiseSpectrum")
        return cls(spectrum.voltage_density_v2_hz, spectrum.f_low_hz, spectrum.f_high_hz, spectrum.impedance_ohm)

    def scaled(self, voltage_factor: float, impedance_ohm: float) -> "FlatBandNoisePSD":
        """The same noise referred to another plane: s0 -> s0 g_v^2 and the new impedance (exact linear map)."""
        g = _real(voltage_factor, "voltage_factor", positive=True)
        return FlatBandNoisePSD(self.density_v2_hz * g * g, self.f_low_hz, self.f_high_hz, impedance_ohm)


def _bins(psd: FlatBandNoisePSD, fs, n, *, rel_to=None, complex_baseband=False):
    """(bin indices, overlaps [Hz], df). Real: band [f_lo, f_hi] on bins 1 .. n/2 - 1. Complex baseband: band
    [f_lo - f_ref, f_hi - f_ref] on bins -(n/2 - 1) .. n/2 - 1 (DFT index modulo n)."""
    df = fs / n
    lo, hi = psd.f_low_hz, psd.f_high_hz
    if complex_baseband:
        lo, hi = lo - rel_to, hi - rel_to
        edge_lo, edge_hi = -(fs / 2.0 - df / 2.0), fs / 2.0 - df / 2.0
        if lo < edge_lo or hi > edge_hi:
            raise NoiseTimeRefusal("fs_hz", f"envelope band [{lo:g}, {hi:g}] Hz relative to f_ref does not fit in the "
                                            f"sampled band [{edge_lo:g}, {edge_hi:g}] Hz: fs must exceed B_n + df "
                                            f"(complex sampling needs fs >= B_n, here fs = {fs:g}, B_n = {hi - lo:g})")
    else:
        if not fs > 2.0 * hi:
            raise NoiseTimeRefusal("fs_hz", f"fs = {fs:g} Hz must exceed 2 f_high = {2 * hi:g} Hz (RF-rate sampling)")
        if lo < df / 2.0:
            raise NoiseTimeRefusal("f_low_hz", f"{lo:g} Hz < df / 2 = {df / 2:g} Hz: the band would overlap the DC bin")
        if hi > fs / 2.0 - df / 2.0:
            raise NoiseTimeRefusal("fs_hz", f"f_high = {hi:g} Hz exceeds fs / 2 - df / 2 = {fs / 2 - df / 2:g} Hz: the "
                                            "band would overlap the Nyquist bin; raise fs or lower n")
    k0 = int(math.floor(lo / df + 0.5))
    k1 = int(math.floor(hi / df + 0.5))
    k = np.arange(k0 - 1, k1 + 2)
    ov = np.minimum(hi, (k + 0.5) * df) - np.maximum(lo, (k - 0.5) * df)
    keep = ov > _DROP * df
    k, ov = k[keep], ov[keep]
    if k.size < MIN_BAND_BINS:
        raise NoiseTimeRefusal("n", f"the band holds {k.size} DFT bins (df = {df:g} Hz) < MIN_BAND_BINS = {MIN_BAND_BINS}: "
                                    "the record is too short for the band (raise n or lower fs)")
    return k, ov, df


def _m_eff(ov):
    return float(np.sum(ov) ** 2 / np.sum(ov * ov))


# ------------------------------------------------------------------------------------------------- result objects
@dataclass(frozen=True)
class RFNoiseRealization:
    """ONE draw of a real zero-mean Gaussian WSS RF noise waveform at plane `plane` (kind 'realization'). The expected_*
    and relative-SE fields are the BUDGET side (kind 'model_prediction') of the same noise. SYNTHETIC."""
    samples_v: np.ndarray
    t_s: np.ndarray
    fs_hz: float
    n: int
    seed: int
    stream: tuple
    plane: str
    psd: FlatBandNoisePSD          # the PSD at `plane`
    source_ids: tuple
    physical_sources: tuple
    df_hz: float
    n_band_bins: int
    n_effective_bins: float
    expected_variance_v2: float
    expected_rms_v: float
    sample_power_relative_se: float
    phase_lag_rad: float
    numpy_version: str
    covariance: str = ("periodic extension of the record (period n / fs): C[L] = sum_k sigma_k^2 cos(2 pi k L / n), "
                       "see rx_noise_time.rf_covariance_v2; zero mean; Gaussian")
    assumptions: MappingProxyType = ASSUMPTIONS
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = SCOPE


@dataclass(frozen=True)
class EnvelopeNoiseRealization:
    """ONE draw of a circular complex Gaussian envelope z = I + jQ about f_ref_hz at plane `plane` (kind 'realization').
    v(t) = Re{z e^{j 2 pi f_ref t}}. SYNTHETIC."""
    samples_envelope_v: np.ndarray
    t_s: np.ndarray
    fs_hz: float
    n: int
    seed: int
    stream: tuple
    plane: str
    psd: FlatBandNoisePSD
    f_ref_hz: float
    source_ids: tuple
    physical_sources: tuple
    df_hz: float
    n_band_bins: int
    n_effective_bins: float
    expected_mean_square_v2: float
    expected_quadrature_variance_v2: float
    sample_power_relative_se: float
    phase_lag_rad: float
    numpy_version: str
    covariance: str = ("periodic extension (period n / fs); circular (E[z z] = 0); E[z[m+L] conj z[m]] = 2 s0 sum_m w_m "
                       "e^{j 2 pi m L / n}, see "
                       "rx_noise_time.envelope_covariance_v2; I, Q uncorrelated at equal time")
    assumptions: MappingProxyType = ASSUMPTIONS_ENVELOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = SCOPE

    @property
    def i_v(self) -> np.ndarray:
        return _ro(self.samples_envelope_v.real)

    @property
    def q_v(self) -> np.ndarray:
        return _ro(self.samples_envelope_v.imag)


# ---------------------------------------------------------------------------------------------------- synthesis
def _synth_real(psd, fs, n, rng, scale, phase_lag):
    k, ov, df = _bins(psd, fs, n)
    g = rng.standard_normal((2, k.size))
    sig = np.sqrt(psd.density_v2_hz * ov)
    spec = np.zeros(n // 2 + 1, dtype=complex)
    spec[k] = (n / 2.0) * sig * (g[0] - 1j * g[1]) * (scale * np.exp(-1j * phase_lag))
    return np.fft.irfft(spec, n=n), k, ov, df


def _synth_env(psd, fs, n, f_ref, rng, scale, phase_lag):
    k, ov, df = _bins(psd, fs, n, rel_to=f_ref, complex_baseband=True)
    g = rng.standard_normal((2, k.size))
    sig = np.sqrt(psd.density_v2_hz * ov)
    spec = np.zeros(n, dtype=complex)
    spec[k % n] = n * sig * (g[0] + 1j * g[1]) * (scale * np.exp(-1j * phase_lag))
    return np.fft.ifft(spec), k, ov, df


def _t(n, fs, t0):
    return _ro(_real(t0, "t0_s") + np.arange(n) / fs)


def realize_rf_noise(psd, fs_hz, n, seed, *, t0_s=0.0, plane="receiver_output", stream=()) -> RFNoiseRealization:
    """Real RF noise waveform [V] with one-sided PSD `psd` (FlatBandNoisePSD, or mixer_noise.RFNoiseSpectrum) at sampling
    rate fs > 2 f_high, n (even) samples, seeded with numpy default_rng(seed) (or SeedSequence(seed, spawn_key=stream) when
    `stream` is given). Exact ensemble variance s0 (f_high - f_low); periodic extension of the record; see the module
    docstring. `plane` only labels the reference plane of the PSD (no propagation here: use NoiseRegistry)."""
    psd = _flat_psd(psd)
    if plane not in PLANES:
        raise NoiseTimeRefusal("plane", f"must be one of {PLANES}, got {plane!r}")
    fs, n, seed, stream = _real(fs_hz, "fs_hz", positive=True, hi=1e15), _n(n), _seed(seed), _stream(stream)
    x, k, ov, df = _synth_real(psd, fs, n, _rng(seed, stream), 1.0, 0.0)
    return _rf_result(x, fs, n, seed, stream, plane, psd, k, ov, df, t0_s, ("rf",), ("rf",), 0.0)


def _rf_result(x, fs, n, seed, stream, plane, psd, k, ov, df, t0, ids, phys, lag):
    me = _m_eff(ov)
    var = psd.variance_v2
    return RFNoiseRealization(
        samples_v=_ro(x), t_s=_t(n, fs, t0), fs_hz=fs, n=n, seed=seed, stream=stream, plane=plane, psd=psd,
        source_ids=ids, physical_sources=phys, df_hz=df, n_band_bins=int(k.size), n_effective_bins=me,
        expected_variance_v2=var, expected_rms_v=math.sqrt(var), sample_power_relative_se=1.0 / math.sqrt(me),
        phase_lag_rad=lag, numpy_version=np.__version__, provenance=pv.describe())


def realize_envelope_noise(psd, fs_hz, n, seed, *, f_ref_hz=None, t0_s=0.0, plane="receiver_output",
                           stream=()) -> EnvelopeNoiseRealization:
    """Circular complex Gaussian envelope z = I + jQ [V] of the band `psd` about the reference carrier f_ref (default: the
    band centre), n (even) complex samples at fs >= B_n (the band must fit in +-(fs/2 - df/2) after the shift). Each
    quadrature has variance s0 B_n, E|z|^2 = 2 s0 B_n. Aliasing: the envelope spectrum is synthesized inside the sampled
    band, so the samples are an exact Nyquist sampling of the continuous band-limited envelope (no aliasing by
    construction); for fs > B_n the samples are correlated (flat in band, zero outside); independent only when fs = B_n
    (the decimation by fs / B_n of an aligned-edge band gives exactly uncorrelated samples, see tests)."""
    psd = _flat_psd(psd)
    if plane not in PLANES:
        raise NoiseTimeRefusal("plane", f"must be one of {PLANES}, got {plane!r}")
    fs, n, seed, stream = _real(fs_hz, "fs_hz", positive=True, hi=1e15), _n(n), _seed(seed), _stream(stream)
    f_ref = psd.center_hz if f_ref_hz is None else _real(f_ref_hz, "f_ref_hz", positive=True, hi=F_MAX_HZ)
    z, k, ov, df = _synth_env(psd, fs, n, f_ref, _rng(seed, stream), 1.0, 0.0)
    return _env_result(z, fs, n, seed, stream, plane, psd, f_ref, k, ov, df, t0_s, ("env",), ("env",), 0.0)


def _env_result(z, fs, n, seed, stream, plane, psd, f_ref, k, ov, df, t0, ids, phys, lag):
    me = _m_eff(ov)
    var = psd.variance_v2
    return EnvelopeNoiseRealization(
        samples_envelope_v=_ro(z), t_s=_t(n, fs, t0), fs_hz=fs, n=n, seed=seed, stream=stream, plane=plane, psd=psd,
        f_ref_hz=f_ref, source_ids=ids, physical_sources=phys, df_hz=df, n_band_bins=int(k.size),
        n_effective_bins=me, expected_mean_square_v2=2.0 * var, expected_quadrature_variance_v2=var,
        sample_power_relative_se=1.0 / math.sqrt(me), phase_lag_rad=lag, numpy_version=np.__version__,
        provenance=pv.describe())


def rf_covariance_v2(psd, fs_hz, n, lags) -> np.ndarray:
    """Exact periodic covariance C[L] = sum_k sigma_k^2 cos(2 pi k L / n) [V^2] of realize_rf_noise (integer lags)."""
    psd = _flat_psd(psd)
    fs, n = _real(fs_hz, "fs_hz", positive=True), _n(n)
    k, ov, _ = _bins(psd, fs, n)
    L = _lags(lags)
    return _ro(np.cos(2.0 * np.pi * np.outer(L, k) / n) @ (psd.density_v2_hz * ov))


def envelope_covariance_v2(psd, fs_hz, n, f_ref_hz, lags) -> np.ndarray:
    """E[z[m + L] conj z[m]] = 2 s0 sum_j w_j e^{j 2 pi k_j L / n} [V^2] of realize_envelope_noise (integer lags)."""
    psd = _flat_psd(psd)
    fs, n = _real(fs_hz, "fs_hz", positive=True), _n(n)
    k, ov, _ = _bins(psd, fs, n, rel_to=_real(f_ref_hz, "f_ref_hz", positive=True), complex_baseband=True)
    L = _lags(lags)
    return _ro(np.exp(2j * np.pi * np.outer(L, k) / n) @ (2.0 * psd.density_v2_hz * ov))


def sample_noise_power_w(realization) -> float:
    """ESTIMATE (kind 'estimate') of the noise power N [W] from ONE draw: mean(v^2) / R for the real waveform,
    mean|z|^2 / (2 R) for the envelope (peak convention). Compare with psd.available_power_w (budget); the relative
    deviation is of order sample_power_relative_se."""
    if isinstance(realization, RFNoiseRealization):
        s = realization.samples_v
        return float(np.mean(s * s) / realization.psd.impedance_ohm)
    if isinstance(realization, EnvelopeNoiseRealization):
        z = realization.samples_envelope_v
        return float(np.mean(z.real ** 2 + z.imag ** 2) / (2.0 * realization.psd.impedance_ohm))
    raise NoiseTimeRefusal("realization", "must be an RFNoiseRealization or an EnvelopeNoiseRealization")


# --------------------------------------------------------------------------------------------- sources / registry
@dataclass(frozen=True)
class ChainLink:
    """Voltage map between the antenna port and the receiver output, taken from a rx_chain.ReceiverChainConfig (no
    recomputation of the chain): factor sqrt(G R_M / R_ref) and phase lag theta."""
    total_gain: float
    reference_impedance_ohm: float
    output_impedance_ohm: float
    insertion_phase_rad: float

    @classmethod
    def from_chain(cls, chain) -> "ChainLink":
        if not isinstance(chain, rc.ReceiverChainConfig):
            raise NoiseTimeRefusal("chain", "must be a rx_chain.ReceiverChainConfig")
        return cls(chain.total_gain, chain.reference_impedance_ohm, chain.output_impedance_ohm,
                   chain.total_insertion_phase_rad)

    @property
    def voltage_factor(self) -> float:
        return math.sqrt(self.total_gain * self.output_impedance_ohm / self.reference_impedance_ohm)


@dataclass(frozen=True)
class NoiseSource:
    """One physical noise contribution, drawn at its insertion point. `physical_source` identifies the PHYSICAL
    contribution (two sources with the same id are the same noise: rule N1). `psd` is at the insertion plane. `link`
    (optional) allows propagation to the other plane. `budget_signature` identifies the Stage 4 budget it was built from."""
    source_id: str
    physical_source: str
    insertion_point: str
    psd: FlatBandNoisePSD
    link: ChainLink | None = None
    origin: str = "declared"
    budget_signature: tuple | None = None

    def __post_init__(self):
        for k in ("source_id", "physical_source"):
            if not isinstance(getattr(self, k), str) or not getattr(self, k):
                raise NoiseTimeRefusal(k, "must be a non-empty str")
        if self.insertion_point not in PLANES:
            raise NoiseTimeRefusal("insertion_point", f"must be one of {PLANES}, got {self.insertion_point!r}")
        if not isinstance(self.psd, FlatBandNoisePSD):
            raise NoiseTimeRefusal("psd", "must be a FlatBandNoisePSD")
        if self.link is not None and not isinstance(self.link, ChainLink):
            raise NoiseTimeRefusal("link", "must be a ChainLink or None")
        if self.origin not in ("declared", "stage4_budget"):
            raise NoiseTimeRefusal("origin", "must be 'declared' or 'stage4_budget'")

    def propagation(self, plane):
        """(PSD at `plane`, voltage factor, phase lag) of the exact linear map from the insertion plane to `plane`."""
        if plane not in PLANES:
            raise NoiseTimeRefusal("plane", f"must be one of {PLANES}, got {plane!r}")
        if plane == self.insertion_point:
            return self.psd, 1.0, 0.0
        if self.link is None:
            raise NoiseTimeRefusal("plane", f"source {self.source_id!r} has no receive-chain link: it cannot be referred "
                                            f"from {self.insertion_point!r} to {plane!r}")
        gv = self.link.voltage_factor
        if self.insertion_point == "antenna_port":      # forward: antenna port -> receiver output
            return self.psd.scaled(gv, self.link.output_impedance_ohm), gv, self.link.insertion_phase_rad
        # backward: input-referred equivalent of a receiver-output source (exact inverse map)
        return self.psd.scaled(1.0 / gv, self.link.reference_impedance_ohm), 1.0 / gv, -self.link.insertion_phase_rad


def _signature(spec):
    return (spec.density_w_hz, spec.f_low_hz, spec.f_high_hz, spec.impedance_ohm)


def source_from_stage4(stage4_result, insertion_point, *, source_id=None, passband_center_hz=None) -> NoiseSource:
    """The Stage 4 budget noise as ONE physical source (PHYSICAL_STAGE4_THERMAL). 'receiver_output': reuse of
    mixer_noise.rf_noise_from_stage4 (density = budget output PSD, band = [f_c -+ B_n/2], R_M); 'antenna_port': the
    source-referred noise k T_sys of the same budget (input_noise_psd_w_hz) across R_ref over the same band, feeding a
    noiseless chain. Refusals of the bridge (no noise block, q_m != 1, no centre, B_n = 0, ...) are propagated as
    NoiseTimeRefusal('stage4_result')."""
    if not isinstance(stage4_result, s4.Stage4Result):
        raise NoiseTimeRefusal("stage4_result", "must be a stage4.Stage4Result")
    if insertion_point not in PLANES:
        raise NoiseTimeRefusal("insertion_point", f"must be one of {PLANES}, got {insertion_point!r}")
    try:
        spec = mn.rf_noise_from_stage4(stage4_result, passband_center_hz)
    except ValueError as e:
        raise NoiseTimeRefusal("stage4_result", str(e)) from e
    b = stage4_result.matched_source_noise_budget
    link = ChainLink.from_chain(stage4_result.config.chain)
    if insertion_point == "receiver_output":
        psd = FlatBandNoisePSD.from_rf_spectrum(spec)
    else:
        psd = FlatBandNoisePSD(b.input_noise_psd_w_hz * link.reference_impedance_ohm, spec.f_low_hz, spec.f_high_hz,
                               link.reference_impedance_ohm)
    sid = source_id if source_id is not None else f"stage4_thermal@{insertion_point}"
    return NoiseSource(sid, PHYSICAL_STAGE4_THERMAL, insertion_point, psd, link, "stage4_budget", _signature(spec))


def source_from_rf_spectrum(spectrum, *, source_id, physical_source, insertion_point="receiver_output",
                            chain=None) -> NoiseSource:
    """A DECLARED mixer_noise.RFNoiseSpectrum as a source. physical_source is REQUIRED (no default: a default could
    collide with another contribution). A spectrum bridged from Stage 4 (source 'stage4_equivalent_rectangle') must use
    source_from_stage4 instead (else it is the same physical noise under another name)."""
    if not isinstance(spectrum, mn.RFNoiseSpectrum):
        raise NoiseTimeRefusal("spectrum", "must be a mixer_noise.RFNoiseSpectrum")
    if spectrum.source == mn.BRIDGE_SOURCE:
        raise NoiseTimeRefusal("spectrum", "a spectrum bridged from Stage 4 must be built with source_from_stage4 "
                                           "(physical source PHYSICAL_STAGE4_THERMAL)")
    if physical_source == PHYSICAL_STAGE4_THERMAL:
        raise NoiseTimeRefusal("physical_source", "PHYSICAL_STAGE4_THERMAL is reserved for source_from_stage4")
    link = None if chain is None else ChainLink.from_chain(chain)
    return NoiseSource(source_id, physical_source, insertion_point, FlatBandNoisePSD.from_rf_spectrum(spectrum), link)


class NoiseRegistry:
    """The set of noise sources of one receive path. REFUSES (NoiseDoubleCountingRefusal, `.parameter`):
      N1  the same physical_source inserted twice (e.g. the Stage 4 budget at the antenna port AND at the receiver
          output) - the equivalent of stage5 rule C1; a duplicate source_id is a plain NoiseTimeRefusal('source_id');
      N2  a Stage 4 thermal source while `stage5` (a stage5.Stage5Config) carries the same budget to the mixer through
          the Stage 5.5 bridge (noise_from_stage4=True), unless allow_stage5_bridge_overlap=True (the caller declares that
          the Stage 5 statistics are only an expected-value reference and are never combined with this realization);
      N3  (equivalent of rule C8) `stage4` with a noise block whose budget is realized by NO source, unless
          allow_unrealized_stage4_noise=True (a Stage 4 noise budget is never dropped silently).
    A flag that has no effect is refused (equivalent of rule C6). A source built from another Stage 4 budget than `stage4`
    is refused (parameter 'stage4_result')."""

    def __init__(self, *, stage4=None, stage5=None, allow_stage5_bridge_overlap=False,
                 allow_unrealized_stage4_noise=False):
        if stage4 is not None and not isinstance(stage4, s4.Stage4Result):
            raise NoiseTimeRefusal("stage4", "must be a stage4.Stage4Result or None")
        if stage5 is not None and not isinstance(stage5, s5.Stage5Config):
            raise NoiseTimeRefusal("stage5", "must be a stage5.Stage5Config or None")
        for k, v in (("allow_stage5_bridge_overlap", allow_stage5_bridge_overlap),
                     ("allow_unrealized_stage4_noise", allow_unrealized_stage4_noise)):
            if not isinstance(v, bool):
                raise NoiseTimeRefusal(k, "must be a bool")
        self._stage4, self._stage5 = stage4, stage5
        self._allow_s5, self._allow_unreal = allow_stage5_bridge_overlap, allow_unrealized_stage4_noise
        self._sources: list = []
        if allow_stage5_bridge_overlap and not (stage5 is not None and stage5.noise_from_stage4):
            raise NoiseTimeRefusal("allow_stage5_bridge_overlap", "has no effect: no Stage 5 configuration with "
                                   "noise_from_stage4=True was given (a flag that changes nothing is refused)")

    @property
    def sources(self) -> tuple:
        return tuple(self._sources)

    def add(self, source) -> "NoiseRegistry":
        if not isinstance(source, NoiseSource):
            raise NoiseTimeRefusal("source", "must be a NoiseSource")
        for s in self._sources:
            if s.source_id == source.source_id:
                raise NoiseTimeRefusal("source_id", f"duplicate source id {source.source_id!r}")
            if s.physical_source == source.physical_source:
                raise NoiseDoubleCountingRefusal(
                    "physical_source", f"rule N1: the physical contribution {source.physical_source!r} is already "
                    f"inserted as {s.source_id!r} at {s.insertion_point!r}; inserting it again as "
                    f"{source.source_id!r} at {source.insertion_point!r} would count it twice (one physical noise has "
                    "ONE insertion point; observe it at another plane with propagate / realize(plane=...))")
        if source.physical_source == PHYSICAL_STAGE4_THERMAL:
            if self._stage5 is not None and self._stage5.noise_from_stage4 and not self._allow_s5:
                raise NoiseDoubleCountingRefusal(
                    "allow_stage5_bridge_overlap", "rule N2: the Stage 5.5 bridge (noise_from_stage4=True) already "
                    "carries the Stage 4 budget noise to the mixer; adding its realization too counts it twice; "
                    "set allow_stage5_bridge_overlap=True to declare that the Stage 5 statistics are a reference only")
            if self._stage4 is not None:
                try:
                    ref = _signature(mn.rf_noise_from_stage4(self._stage4))
                except ValueError as e:
                    raise NoiseTimeRefusal("stage4", str(e)) from e
                if source.budget_signature != ref:
                    raise NoiseTimeRefusal("stage4_result", "the Stage 4 thermal source was built from another Stage 4 "
                                                            "budget than the one of this registry")
        self._sources.append(source)
        return self

    def validate(self):
        """Rule N3 and the no-effect checks; called by every realize_*."""
        if not self._sources:
            raise NoiseTimeRefusal("sources", "the registry is empty")
        has4 = any(s.physical_source == PHYSICAL_STAGE4_THERMAL for s in self._sources)
        budget = self._stage4 is not None and self._stage4.noise_result is not None
        if budget and not has4 and not self._allow_unreal:
            raise NoiseDoubleCountingRefusal(
                "allow_unrealized_stage4_noise", "rule N3: Stage 4 has a noise budget but no source realizes it: the "
                "Stage 4 noise would be dropped silently; add source_from_stage4(...) or set "
                "allow_unrealized_stage4_noise=True to set it aside on purpose")
        if self._allow_unreal and not (budget and not has4):
            raise NoiseTimeRefusal("allow_unrealized_stage4_noise", "has no effect in this configuration")
        if self._allow_s5 and not has4:
            raise NoiseTimeRefusal("allow_stage5_bridge_overlap", "has no effect: no Stage 4 thermal source is registered")

    def realize_rf(self, fs_hz, n, seed, *, plane="receiver_output", t0_s=0.0) -> tuple:
        """One RFNoiseRealization per source, at `plane` (each drawn at its insertion plane from its own stream, then
        propagated by the exact chain map)."""
        self.validate()
        fs, n, seed = _real(fs_hz, "fs_hz", positive=True, hi=1e15), _n(n), _seed(seed)
        out = []
        for s in self._sources:
            psd_p, gv, lag = s.propagation(plane)
            key = stream_key(s.physical_source)
            x, k, ov, df = _synth_real(s.psd, fs, n, _rng(seed, key), gv, lag)
            out.append(_rf_result(x, fs, n, seed, key, plane, psd_p, k, ov, df, t0_s, (s.source_id,),
                                  (s.physical_source,), lag))
        return tuple(out)

    def realize_envelope(self, fs_hz, n, seed, *, f_ref_hz, plane="receiver_output", t0_s=0.0) -> tuple:
        """One EnvelopeNoiseRealization per source about the COMMON reference carrier f_ref_hz (required: independent
        sources must share one carrier to be summed)."""
        self.validate()
        fs, n, seed = _real(fs_hz, "fs_hz", positive=True, hi=1e15), _n(n), _seed(seed)
        f_ref = _real(f_ref_hz, "f_ref_hz", positive=True, hi=F_MAX_HZ)
        out = []
        for s in self._sources:
            psd_p, gv, lag = s.propagation(plane)
            key = stream_key(s.physical_source)
            z, k, ov, df = _synth_env(s.psd, fs, n, f_ref, _rng(seed, key), gv, lag)
            out.append(_env_result(z, fs, n, seed, key, plane, psd_p, f_ref, k, ov, df, t0_s, (s.source_id,),
                                   (s.physical_source,), lag))
        return tuple(out)


def sum_realizations(realizations):
    """Sum of independent realizations at the SAME plane, fs, n, t0 (and f_ref for envelopes): the samples add, the budget
    variances add (distinct physical sources are independent). Refuses a repeated physical source (it would not be
    independent: rule N1), mixed kinds / planes / grids and elements whose band or impedance differ (the summed PSD is
    the sum of the densities of ONE common band; unequal bands are not summed, never approximated). Returns an object of
    the same class (seed / stream of the first element are not meaningful for a sum: stream = (), phase_lag = NaN)."""
    rs = tuple(realizations)
    if not rs:
        raise NoiseTimeRefusal("realizations", "empty")
    cls = type(rs[0])
    if cls not in (RFNoiseRealization, EnvelopeNoiseRealization) or any(type(r) is not cls for r in rs):
        raise NoiseTimeRefusal("realizations", "must all be RFNoiseRealization or all EnvelopeNoiseRealization")
    r0 = rs[0]
    phys = [p for r in rs for p in r.physical_sources]
    if len(set(phys)) != len(phys):
        raise NoiseDoubleCountingRefusal("physical_source", "rule N1: the same physical source appears twice in the sum")
    for r in rs[1:]:
        if (r.plane, r.n, r.fs_hz) != (r0.plane, r0.n, r0.fs_hz) or r.t_s[0] != r0.t_s[0]:
            raise NoiseTimeRefusal("realizations", "plane, n, fs_hz and t0 must agree")
        if (r.psd.f_low_hz, r.psd.f_high_hz, r.psd.impedance_ohm) != (r0.psd.f_low_hz, r0.psd.f_high_hz,
                                                                       r0.psd.impedance_ohm):
            raise NoiseTimeRefusal("psd", "summation needs the same band and impedance (the summed PSD is the sum of "
                                          "densities); different bands are not summed")
        if cls is EnvelopeNoiseRealization and r.f_ref_hz != r0.f_ref_hz:
            raise NoiseTimeRefusal("f_ref_hz", "must agree")
    psd = FlatBandNoisePSD(sum(r.psd.density_v2_hz for r in rs), r0.psd.f_low_hz, r0.psd.f_high_hz, r0.psd.impedance_ohm)
    ids = tuple(i for r in rs for i in r.source_ids)
    me = r0.n_effective_bins
    var = psd.variance_v2
    if cls is RFNoiseRealization:
        x = sum(r.samples_v for r in rs)
        return RFNoiseRealization(
            samples_v=_ro(x), t_s=r0.t_s, fs_hz=r0.fs_hz, n=r0.n, seed=r0.seed, stream=(), plane=r0.plane, psd=psd,
            source_ids=ids, physical_sources=tuple(phys), df_hz=r0.df_hz, n_band_bins=r0.n_band_bins,
            n_effective_bins=me, expected_variance_v2=var, expected_rms_v=math.sqrt(var),
            sample_power_relative_se=1.0 / math.sqrt(me), phase_lag_rad=math.nan, numpy_version=np.__version__,
            provenance=pv.describe())
    z = sum(r.samples_envelope_v for r in rs)
    return EnvelopeNoiseRealization(
        samples_envelope_v=_ro(z), t_s=r0.t_s, fs_hz=r0.fs_hz, n=r0.n, seed=r0.seed, stream=(), plane=r0.plane, psd=psd,
        f_ref_hz=r0.f_ref_hz, source_ids=ids, physical_sources=tuple(phys), df_hz=r0.df_hz, n_band_bins=r0.n_band_bins,
        n_effective_bins=me, expected_mean_square_v2=2.0 * var, expected_quadrature_variance_v2=var,
        sample_power_relative_se=1.0 / math.sqrt(me), phase_lag_rad=math.nan, numpy_version=np.__version__,
        provenance=pv.describe())
