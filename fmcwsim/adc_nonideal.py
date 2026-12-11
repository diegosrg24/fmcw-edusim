"""Extension E7 - ADC non-idealities layered on the ideal Stage 7 quantizer. SYNTHETIC.

The ideal ADC (adc.ADCConfig, adc.quantize, stage7.simulate) stays the REFERENCE: with every impairment disabled the codes,
levels, errors and saturation flags of this module are those of adc.quantize BIT FOR BIT (the ideal path literally calls
adc.quantize; nothing of the 7.1 quantizer is re-implemented). Everything is MODEL / SYNTHETIC: the laboratory ADC is UNKNOWN
and every parameter here is an EXAMPLE or a synthetic stress value, never a laboratory specification.

IMPAIRMENT ORDER (binding; ORDER below). For a real channel:
    analog input x(t)
      -> sampler: instants t_k' = t_k + delta_k (jitter), then the boxcar aperture average of width T_a around/before t_k'
      -> gain / offset:  v' = (1 + eps) v + o            [o is added AFTER the gain, i.e. at the quantizer input]
      -> dither:         v'' = v' + d_k                  [additive, before the transfer curve, in volts]
      -> transfer curve: ideal mid-tread (adc.quantize) or a table of perturbed transition levels (static DNL / INL),
                         saturation (clipping) at the nominal no-overload range of the ADCConfig
      -> codes; reconstructed level = code * Delta (minus d_k when the dither is SUBTRACTIVE)
Units: volts, seconds, hertz, LSB = Delta = adc.ADCConfig.step_v (the NOMINAL step; DNL / INL are given in nominal LSB unless
the endpoint / best-fit LSB is named). Statistical hypotheses are listed in HYPOTHESES and in every result.

WHAT IS EXACT, WHAT IS A MODEL, WHAT IS NUMERICAL (the docstring vocabulary of the project).
* Exact relations: the aperture gain of a TONE, sin(pi f T_a) / (pi f T_a) (boxcar mean of A cos(2 pi f t + phi), centred: zero
  phase; trailing: the same gain with an extra delay T_a / 2); the Gaussian-jitter error power of a tone, A^2 (1 -
  exp(-w^2 sigma_t^2 / 2)) with w = 2 pi f (DERIVED here: characteristic function of the Gaussian); the INL / DNL identities
  INL_{k+1} - INL_k = DNL_k (endpoint, best-fit and absolute definitions each with its own LSB); the conditional error moments of
  dithered quantization (zero of the dither characteristic function at multiples of 1/Delta).
* Model approximations: first-order jitter error e_k ~ delta_k x'(t_k), SNR = -20 log10(2 pi f sigma_t) (valid for 2 pi f sigma_t
  << 1); white / independent / Gaussian jitter; the uniform-error power Delta^2 / 12 (Stage 7.1 MODEL) under the ENOB
  characterization; ENOB itself.
* Numerical discretization: the aperture integral is a Gauss-Legendre rule with n_nodes nodes (exact for polynomials of degree
  <= 2 n_nodes - 1; for a tone the error is bounded by 2 A sum_{k >= m} a^(2k) / (2k)!, a = pi f T_a, DERIVED); the sine fit
  is a least-squares / Gauss-Newton solution in float64.
* Educational simplification: the sampler is memoryless (no track-and-hold droop, no bandwidth), the transfer curve is static
  (no dynamic INL / DNL, no hysteresis), the gain / offset are constants, the dither is signal independent and white.

LITERATURE STATUS (build_ext/E7/IMPLEMENTATION_NOTES.md has the table; paraphrase only). The scientific library (Richards,
Jankiraman, Mahafza, Charvat) contains NO text on aperture jitter, dither, DNL / INL, offset / gain errors or the sine fit:
a text-layer scan found none. Richards App. B.2.3 (PDF pp. 850-851) states that ENOB is inferred from MEASURED SQNRs
(Walden 1999 is cited there; not read): CONFIRMED (prose). IEEE Std 1241, Kester (Analog Devices tutorials), Lipshitz /
Wannamaker / Vanderkooy (dither) and Walden are NOT in the library and were NOT read: they are UNVERIFIED here and never cited
as confirmed. Every relation above is DERIVED in-project and has an independent oracle in tests/test_ext_e7_*.py.

ENOB. ENOB is a SYNTHETIC conditional characterization of the SIMULATED impairments (conditions: input amplitude relative to
full scale, frequency, record length, coherence, active impairments), computed from a sine-fit SINAD. It is NEVER a measured
hardware property and the laboratory ADC remains UNKNOWN.

NOT MODELLED. Thermal ADC noise (Stage 7.3 MODEL, adc_noise), track-and-hold droop and finite input bandwidth, dynamic
nonlinearity (INL depending on frequency), clock phase noise spectra (the jitter here is white), reference noise, temperature
and aging, metastability, digital filtering / decimation, and any laboratory ADC value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import adc as _adc
from . import if_aaf as _aaf
from . import stage6 as _s6
from . import stage7 as _s7

LABEL = "SYNTHETIC"
ORDER = ("analog input x(t)",
         "sampler: instants t_k' = t_k + delta_k (jitter), boxcar aperture average (centred or trailing)",
         "gain / offset: v' = (1 + eps) v + o (o added after the gain)",
         "dither: v'' = v' + d_k (additive, seeded, before the transfer curve)",
         "transfer curve: ideal mid-tread or perturbed transitions (DNL / INL), saturation at the nominal range",
         "codes; level = code * Delta (minus d_k for SUBTRACTIVE dither)")
JITTER_KINDS = ("none", "gaussian", "deterministic")
DITHER_KINDS = ("none", "rpdf", "tpdf", "gaussian")
APERTURE_POSITIONS = ("centered", "trailing")
CLOCKS = ("common", "independent")
FIT_PARAMETERS = (3, 4)
MAX_SAMPLES = 1 << 22            # modelling / memory bound on the record length (not a hardware statement)
MAX_TABLE_BITS = 20              # a transition table holds 2^N - 1 floats: memory bound, not a hardware statement
MAX_APERTURE_NODES = 1024
MAX_APERTURE_EVALUATIONS = 1 << 25   # n * nodes (times 3 with the convergence check): memory bound
SINE_FIT_MAX_ITERATIONS = 100
SINE_FIT_TOLERANCE = 1.0e-9      # |d omega| <= tol * (2 pi / T_obs) stops the Gauss-Newton iteration (numerical)
SINE_FIT_MAX_SHIFT_BINS = 1.0     # a 4-parameter fit must end within 1 FFT bin (f_s / n) of the Hann-windowed spectral peak (guard against spurious minima)
COHERENCE_TOLERANCE = 1.0e-9     # |f n / f_s - M| <= tol (cycles): the leakage phase error is <= 2 pi tol (numerical)
ENOB_SINAD_OFFSET_DB = 10.0 * math.log10(1.5)     # 1.7609 dB, DERIVED (full-scale sine, uniform error)
ENOB_DB_PER_BIT = 20.0 * math.log10(2.0)          # 6.0206 dB per bit

SCOPE = ("E7 ADC non-idealities on top of the ideal Stage 7 quantizer: sampling jitter, finite aperture, gain / offset error, "
         "static DNL / INL, dither and a conditional sine-fit ENOB characterization; real channel or two independent real "
         "ADCs (I / Q); reduces bit for bit to adc.quantize when every impairment is off; laboratory ADC UNKNOWN")
VALIDITY_NOTE = ("SYNTHETIC. Every impairment is a MODEL with the statistical hypotheses listed in HYPOTHESES (white zero-mean "
                 "Gaussian jitter independent of the signal, boxcar aperture, constant gain / offset, static transfer curve, "
                 "signal-independent white dither). Parameters are EXAMPLES / synthetic stress values; the laboratory ADC is "
                 "UNKNOWN; ENOB is a conditional characterization of the SIMULATED impairments, never a hardware property.")
UNITS = MappingProxyType({
    "t_nominal_s": "s", "t_actual_s": "s", "delta_s": "s", "sigma_s": "s", "t_a_s": "s", "x_v": "V", "v_sampler_v": "V",
    "v_input_v": "V", "dither_v": "V", "level_v": "V", "error_v": "V", "sampling_error_v": "V", "quantizer_error_v": "V",
    "codes": "1 (integer code)", "gain_error": "1 (relative, v' = (1 + eps) v + o)", "offset_v": "V",
    "transitions_v": "V", "dnl_lsb": "LSB", "inl_lsb": "LSB", "lsb_v": "V", "amplitude_lsb": "LSB (dither)",
    "sinad_db": "dB", "enob": "bit", "frequency_hz": "Hz", "fs_hz": "Hz", "amplitude_v": "V",
    "noise_power_v2": "V^2", "signal_power_v2": "V^2"})
KINDS = MappingProxyType({
    "codes": "realization (deterministic given the seeds)", "level_v": "realization", "error_v": "realization",
    "saturated": "realization", "t_actual_s": "realization (seeded jitter) / parameter (deterministic)",
    "delta_s": "realization / parameter", "dither_v": "realization", "transitions_v": "parameter",
    "dnl_lsb": "deterministic_value (of the transition table)", "inl_lsb": "deterministic_value (of the transition table)",
    "gain_offset_fit": "estimate", "sine_fit": "estimate", "sinad_db": "estimate (SYNTHETIC conditional)",
    "enob": "estimate (SYNTHETIC conditional characterization; not a hardware property)",
    "jitter_snr_db_first_order": "model_prediction", "aperture_gain": "deterministic_value (exact for a tone)",
    "dither_total_error_power_v2": "model_prediction (exact for the stated dither, DERIVED)",
    "aperture_convergence_v": "estimate"})
CONVENTIONS = MappingProxyType({
    "order": " -> ".join(ORDER),
    "jitter": "t_k' = t_k + delta_k; delta_k white zero-mean Gaussian (std sigma_s, seeded) or a deterministic array; the "
              "ANALOG signal is evaluated at t_k'; the recorded instants are t_nominal_s (t_k) and t_actual_s (t_k'); "
              "downstream DSP receives the NOMINAL grid (the estimator does not know delta_k)",
    "aperture": "boxcar mean over T_a: 'centered' = [t' - T_a/2, t' + T_a/2], 'trailing' = [t' - T_a, t']; Gauss-Legendre "
                "quadrature with n_nodes nodes; T_a = 0 is the ideal instantaneous sampler",
    "gain_offset": "v' = (1 + eps) v + o with eps the relative gain error and o (V) added at the quantizer input after the "
                   "gain; 'offset-corrected' = subtract o; 'gain-corrected' = divide by (1 + eps); both = (level - o) / "
                   "(1 + eps) (the exact inverse of the analog stage, offset first)",
    "dither": "RPDF: uniform on [-a, a] LSB; TPDF: sum of two independent uniforms on [-a/2, a/2] LSB (triangular on [-a, a] "
              "LSB, a = 1 is the 1-LSB-peak TPDF); gaussian: std a LSB; non-subtractive: the code is that of v'' and level = "
              "code Delta; subtractive: level = code Delta - d_k",
    "transitions": "T_k, k = 1 ... 2^N - 1, is the input at which the output goes from code c_min + k - 1 to c_min + k; the ideal "
                   "T_k = (c_min + k - 1/2) Delta; code = c_min + #{k : T_k <= v} (ties round UP, as adc.quantize); the table "
                   "must be non-decreasing (a zero-width code is a MISSING code, a decrease is refused)",
    "dnl_inl": "DNL_k = (T_{k+1} - T_k) / LSB - 1 (code c_min + k), INL_k = (T_k - line_k) / LSB with LSB / line = nominal "
               "Delta / the ideal transitions (absolute), or the ENDPOINT line through T_1, T_M (LSB = (T_M - T_1) / (M - 1)), "
               "or the least-squares BEST-FIT line over T_1 ... T_M (LSB = its slope)",
    "saturation": "decided on the quantizer input against the NOMINAL no-overload range of the ADCConfig (the end codes have no "
                  "defined width in a transition table)",
    "enob": "ENOB = (SINAD_dB - 1.76) / 6.02 (exact constants 10 log10 1.5 and 20 log10 2), the full-scale-referred formula; "
            "enob_noise_equivalent = log2(FS / sqrt(12 P_noise)) is the amplitude-independent form (the two coincide for a "
            "full-scale sine); SINAD = fundamental power (A^2 / 2 of the fit) over the residual noise power sum r^2 / (n - p)",
    "sine_fit": "x_k ~ a cos(w tau_k) + b sin(w tau_k) + c, tau_k = t_k - t_0; A = hypot(a, b), phi = atan2(-b, a) so that "
                "x = A cos(w tau + phi) + c; 3-parameter: w known, 4-parameter: Gauss-Newton on (a, b, c, w)",
})
HYPOTHESES = MappingProxyType({
    "jitter": "MODEL: delta_k zero-mean, white (independent from sample to sample), Gaussian, independent of the signal; the "
              "first-order SNR -20 log10(2 pi f sigma_t) needs 2 pi f sigma_t << 1; the exact Gaussian tone error power "
              "A^2 (1 - exp(-w^2 sigma_t^2 / 2)) holds for any w sigma_t (tone, uniform phase average). The independence of the "
              "jitter from the dither and between channels is CONDITIONAL on DISTINCT seeds (numpy default_rng: equal seeds give "
              "identical or correlated streams); a coincidence is reported in `warnings`, never hidden.",
    "aperture": "MODEL: memoryless boxcar average (rectangular aperture of width T_a); no droop, no finite input bandwidth.",
    "gain_offset": "MODEL: constant gain and offset errors, independent of the signal and of time.",
    "transfer": "MODEL: static, memoryless, monotone (non-decreasing) transfer curve; DNL / INL do not depend on frequency.",
    "dither": "MODEL: independent of the signal, white, seeded; the first two total-error moments are signal independent for "
              "non-subtractive TPDF of 1 LSB peak (zeros of order 2 of its characteristic function at multiples of 1 / "
              "Delta) and all moments of the error are signal independent for subtractive RPDF of width Delta; the Gaussian "
              "dither is only approximately so (Poisson-sum tail). Independence from the jitter and between the I and Q channels is "
              "CONDITIONAL on distinct seeds (equal seeds give identical / correlated streams; reported in `warnings`); "
              "convert_iq with impairments_q=None derives the Q seeds (see derive_q_seed). SUBTRACTIVE dither makes level_v = "
              "code Delta - d_k, so the Stage 7 invariant level_v = codes Delta no longer holds (a `warnings` entry; Stage 8 "
              "dsp_record level statistics rebuild levels as codes Delta and then describe the CODES only).",
    "enob": "ESTIMATE under the stated conditions (amplitude / full scale, frequency, n, coherence, active impairments); the "
            "uniform-error 6.02 N + 1.76 dB law is a MODEL (Stage 7.1); a finite coherent record has a deterministic, "
            "signal-dependent quantization-noise power.",
})
_ENOB_SOURCE_NOTE = ("Richards App. B.2.3 (PDF pp. 850-851): ENOB is inferred from measured SQNRs (prose, CONFIRMED); the "
                     "SINAD / sine-fit definition used here is IN-PROJECT (IEEE 1241 not in the library: UNVERIFIED).")


class ADCNonidealRefusal(ValueError):
    """A case E7 does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


# ------------------------------------------------------------------------------------------------------------ helpers
def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _real(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ADCNonidealRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ADCNonidealRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise ADCNonidealRefusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise ADCNonidealRefusal(name, f"must be >= 0, got {x!r}")
    return v


def _seed(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < 0:
        raise ADCNonidealRefusal(name, f"a seeded realization needs an explicit integer seed >= 0, got {x!r}")
    return int(x)


Q_SEED_STREAM = 1      # SeedSequence spawn key of the derived Q-channel seed (documented, fixed)


def derive_q_seed(seed) -> int:
    """The seed of the Q channel derived from the I seed when convert_iq is given impairments_q=None: the first 64-bit word of
    numpy.random.SeedSequence([seed, Q_SEED_STREAM]). Deterministic, an integer >= 0, statistically independent of
    default_rng(seed) (distinct SeedSequence entropy; independence of the streams is a property of numpy's generator design, not
    proved here), and different from `seed` except with probability 2^-64."""
    s = _seed(seed, "seed")
    return int(np.random.SeedSequence([s, Q_SEED_STREAM]).generate_state(1, dtype=np.uint64)[0])


def _vec(x, name, *, size=None):
    try:
        a = np.asarray(x)
    except Exception as exc:  # pragma: no cover - defensive
        raise ADCNonidealRefusal(name, f"not array-like: {exc}") from exc
    if a.dtype == bool or np.iscomplexobj(a) or not np.issubdtype(a.dtype, np.number):
        raise ADCNonidealRefusal(name, "must be a real numeric array")
    a = np.asarray(a, dtype=float)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ADCNonidealRefusal(name, "must be a non-empty 1-D array of finite values")
    if size is not None and a.size != size:
        raise ADCNonidealRefusal(name, f"must have {size} elements, got {a.size}")
    return a


def _config(config, name="config"):
    if not isinstance(config, _adc.ADCConfig):
        raise ADCNonidealRefusal(name, "must be an adc.ADCConfig")
    return config


# ------------------------------------------------------------------------------------------------------ impairment specs
@dataclass(frozen=True, eq=False)
class JitterSpec:
    """Sampling-instant jitter. kind 'none' (default), 'gaussian' (sigma_s > 0 and an explicit integer seed: delta_k ~ N(0,
    sigma_s^2) white, drawn by numpy.random.default_rng(seed).normal) or 'deterministic' (delta_s: the offsets in seconds,
    one per sample). Inconsistent combinations are REFUSED (nothing is ignored silently). MODEL."""
    kind: str = "none"
    sigma_s: float = 0.0
    delta_s: object = None
    seed: object = None

    def __post_init__(self):
        if self.kind not in JITTER_KINDS:
            raise ADCNonidealRefusal("jitter.kind", f"must be one of {JITTER_KINDS}, got {self.kind!r}")
        sigma = _real(self.sigma_s, "jitter.sigma_s", nonneg=True)
        object.__setattr__(self, "sigma_s", sigma)
        if self.kind == "none":
            if sigma != 0.0 or self.delta_s is not None or self.seed is not None:
                raise ADCNonidealRefusal("jitter.kind", "'none' takes no sigma_s, delta_s or seed (nothing is ignored silently)")
        elif self.kind == "gaussian":
            if not sigma > 0.0:
                raise ADCNonidealRefusal("jitter.sigma_s", "gaussian jitter needs sigma_s > 0")
            if self.delta_s is not None:
                raise ADCNonidealRefusal("jitter.delta_s", "gaussian jitter takes no deterministic delta_s")
            object.__setattr__(self, "seed", _seed(self.seed, "jitter.seed"))
        else:
            if sigma != 0.0 or self.seed is not None:
                raise ADCNonidealRefusal("jitter.kind", "deterministic jitter takes delta_s only (no sigma_s / seed)")
            object.__setattr__(self, "delta_s", _ro(_vec(self.delta_s, "jitter.delta_s")))

    @property
    def active(self) -> bool:
        return self.kind != "none"

    def realize(self, n: int) -> np.ndarray:
        """delta_k (s), shape (n,). Deterministic offsets must have exactly n elements."""
        if self.kind == "none":
            return np.zeros(n)
        if self.kind == "gaussian":
            return np.random.default_rng(self.seed).normal(0.0, self.sigma_s, n)
        if self.delta_s.size != n:
            raise ADCNonidealRefusal("jitter.delta_s", f"has {self.delta_s.size} elements but the record has {n} samples")
        return np.array(self.delta_s)

    def same_as(self, other) -> bool:
        if not isinstance(other, JitterSpec) or self.kind != other.kind or self.sigma_s != other.sigma_s:
            return False
        if self.seed != other.seed:
            return False
        if self.kind == "deterministic":
            return bool(np.array_equal(self.delta_s, other.delta_s))
        return True


@dataclass(frozen=True, eq=False)
class ApertureSpec:
    """Finite aperture: the sampler returns the boxcar mean of the analog signal over a window of width t_a_s (0 = ideal
    instantaneous sampler). position 'centered' = [t' - T_a/2, t' + T_a/2], 'trailing' = [t' - T_a, t']. n_nodes: Gauss-Legendre
    nodes of the numerical integral (exact for polynomials of degree <= 2 n_nodes - 1). MODEL."""
    t_a_s: float = 0.0
    position: str = "centered"
    n_nodes: int = 32

    def __post_init__(self):
        object.__setattr__(self, "t_a_s", _real(self.t_a_s, "aperture.t_a_s", nonneg=True))
        if self.position not in APERTURE_POSITIONS:
            raise ADCNonidealRefusal("aperture.position", f"must be one of {APERTURE_POSITIONS}, got {self.position!r}")
        if (isinstance(self.n_nodes, bool) or not isinstance(self.n_nodes, (int, np.integer))
                or not 2 <= int(self.n_nodes) <= MAX_APERTURE_NODES):
            raise ADCNonidealRefusal("aperture.n_nodes", f"must be an integer in [2, {MAX_APERTURE_NODES}], got {self.n_nodes!r}")
        object.__setattr__(self, "n_nodes", int(self.n_nodes))

    @property
    def active(self) -> bool:
        return self.t_a_s > 0.0


@dataclass(frozen=True, eq=False)
class GainOffsetSpec:
    """v' = (1 + gain_error) v + offset_v (V, added after the gain), applied to the sampled analog value before the quantizer.
    gain_error > -1 (relative). MODEL."""
    gain_error: float = 0.0
    offset_v: float = 0.0

    def __post_init__(self):
        g = _real(self.gain_error, "gain_offset.gain_error")
        if not g > -1.0:
            raise ADCNonidealRefusal("gain_offset.gain_error", f"must be > -1 (1 + eps > 0), got {self.gain_error!r}")
        object.__setattr__(self, "gain_error", g)
        object.__setattr__(self, "offset_v", _real(self.offset_v, "gain_offset.offset_v"))

    @property
    def active(self) -> bool:
        return self.gain_error != 0.0 or self.offset_v != 0.0


@dataclass(frozen=True, eq=False)
class DitherSpec:
    """Seeded additive dither added to the quantizer input. kind 'none' / 'rpdf' / 'tpdf' / 'gaussian'; amplitude_lsb a > 0 (RPDF:
    uniform on [-a, a] LSB; TPDF: triangular on [-a, a] LSB = two uniforms of width a; gaussian: std a LSB); an explicit integer
    seed; subtractive False (the code is that of v + d, level = code Delta) or True (level = code Delta - d). MODEL."""
    kind: str = "none"
    amplitude_lsb: float = 0.0
    subtractive: bool = False
    seed: object = None

    def __post_init__(self):
        if self.kind not in DITHER_KINDS:
            raise ADCNonidealRefusal("dither.kind", f"must be one of {DITHER_KINDS}, got {self.kind!r}")
        if not isinstance(self.subtractive, (bool, np.bool_)):
            raise ADCNonidealRefusal("dither.subtractive", "must be a bool")
        object.__setattr__(self, "subtractive", bool(self.subtractive))
        a = _real(self.amplitude_lsb, "dither.amplitude_lsb", nonneg=True)
        object.__setattr__(self, "amplitude_lsb", a)
        if self.kind == "none":
            if a != 0.0 or self.seed is not None or self.subtractive:
                raise ADCNonidealRefusal("dither.kind", "'none' takes no amplitude, seed or subtractive flag")
        else:
            if not a > 0.0:
                raise ADCNonidealRefusal("dither.amplitude_lsb", "an active dither needs amplitude_lsb > 0")
            object.__setattr__(self, "seed", _seed(self.seed, "dither.seed"))

    @property
    def active(self) -> bool:
        return self.kind != "none"

    def generate(self, n: int, step_v: float) -> np.ndarray:
        """d_k in volts, shape (n,) (numpy.random.default_rng(seed); TPDF = two sequential uniform draws)."""
        rng = np.random.default_rng(self.seed)
        a = self.amplitude_lsb
        if self.kind == "rpdf":
            u = rng.uniform(-a, a, n)
        elif self.kind == "tpdf":
            u = rng.uniform(-0.5 * a, 0.5 * a, n)
            u = u + rng.uniform(-0.5 * a, 0.5 * a, n)
        else:
            u = rng.normal(0.0, a, n)
        return u * step_v


# ------------------------------------------------------------------------------------------------------ transfer curve
def _table_size(config):
    c = _config(config)
    if c.n_bits > MAX_TABLE_BITS:
        raise ADCNonidealRefusal("config.n_bits", f"a transition table of 2^{c.n_bits} - 1 entries exceeds the memory bound "
                                 f"MAX_TABLE_BITS = {MAX_TABLE_BITS}")
    return c.code_max - c.code_min          # M = 2^N - 1 transitions


def ideal_transitions_v(config) -> np.ndarray:
    """Ideal transition levels T_k = (c_min + k - 1/2) Delta, k = 1 ... 2^N - 1 (V)."""
    m = _table_size(config)
    return _ro((config.code_min + np.arange(1, m + 1, dtype=float) - 0.5) * config.step_v)


@dataclass(frozen=True, eq=False)
class TransferCurve:
    """Static transfer curve of an ADCConfig given by its transition levels (non-decreasing, length 2^N - 1, V). `kind`
    names the constructor, `notes` its parameters (seed, clipped DNL entries ...). Build it with ideal_transfer /
    transfer_from_transitions / transfer_from_dnl / transfer_from_inl / transfer_random_dnl."""
    config: _adc.ADCConfig
    transitions_v: np.ndarray
    kind: str
    notes: MappingProxyType

    def __post_init__(self):
        c = _config(self.config)
        t = _vec(self.transitions_v, "transitions_v", size=_table_size(c))
        if np.any(np.diff(t) < 0.0):
            raise ADCNonidealRefusal("transitions_v", "non-monotonic transfer curve (a transition below its predecessor, "
                                     "DNL < -1): not modelled; zero-width codes (DNL = -1, missing codes) are allowed")
        object.__setattr__(self, "transitions_v", _ro(t))
        object.__setattr__(self, "notes", MappingProxyType(dict(self.notes)))

    @property
    def n_transitions(self) -> int:
        return int(self.transitions_v.size)

    def quantize(self, v):
        """codes (int64) and the saturation flag for the quantizer-input values v (V): code = c_min + #{k: T_k <= v};
        saturated = outside the NOMINAL no-overload range of the config."""
        v = np.asarray(v, dtype=float)
        codes = np.searchsorted(self.transitions_v, v, side="right").astype(np.int64) + self.config.code_min
        lo, hi = self.config.no_overload_range_v
        return codes, (v < lo) | (v >= hi)


def ideal_transfer(config) -> TransferCurve:
    """The ideal mid-tread transitions as a table (DNL = INL = 0)."""
    return TransferCurve(config, ideal_transitions_v(config), "ideal", {})


def transfer_from_transitions(config, transitions_v) -> TransferCurve:
    """A deterministic table of transition levels (V); length 2^N - 1, non-decreasing (else refused)."""
    return TransferCurve(config, transitions_v, "table", {})


def transfer_from_dnl(config, dnl_lsb, *, first_transition_offset_lsb=0.0) -> TransferCurve:
    """Transitions from a DNL list in nominal LSB (length 2^N - 2, each >= -1): T_1 = ideal T_1 + offset Delta, T_{k+1} = T_k +
    Delta (1 + DNL_k). The INL then follows by accumulation (no gain / offset correction)."""
    c = _config(config)
    m = _table_size(c)
    d = _vec(dnl_lsb, "dnl_lsb", size=m - 1)
    if np.any(d < -1.0):
        raise ADCNonidealRefusal("dnl_lsb", "DNL < -1 means a negative code width (non-monotonic): not modelled")
    off = _real(first_transition_offset_lsb, "first_transition_offset_lsb")
    t1 = ideal_transitions_v(c)[0] + off * c.step_v
    t = t1 + c.step_v * np.concatenate(([0.0], np.cumsum(1.0 + d)))
    return TransferCurve(c, t, "dnl", {"first_transition_offset_lsb": off})


def transfer_from_inl(config, inl_lsb) -> TransferCurve:
    """Transitions T_k = ideal T_k + INL_k Delta from an ABSOLUTE INL list in nominal LSB (length 2^N - 1); refused when the
    result is not non-decreasing."""
    c = _config(config)
    m = _table_size(c)
    inl = _vec(inl_lsb, "inl_lsb", size=m)
    return TransferCurve(c, ideal_transitions_v(c) + inl * c.step_v, "inl", {})


def transfer_random_dnl(config, sigma_lsb, seed) -> TransferCurve:
    """Seeded random static DNL: DNL_k ~ N(0, sigma_lsb^2) i.i.d. (numpy default_rng(seed)), CLIPPED at -1 (a clipped entry is
    a zero-width, i.e. MISSING, code; their count is in notes['n_clipped']), T_1 ideal. The INL is the random walk of the DNL
    (no gain / offset correction): std INL_k ~ sigma sqrt(k) while no clipping occurs. MODEL."""
    c = _config(config)
    m = _table_size(c)
    s = _real(sigma_lsb, "sigma_lsb", positive=True)
    sd = _seed(seed, "seed")
    raw = np.random.default_rng(sd).normal(0.0, s, m - 1)
    clipped = int(np.count_nonzero(raw < -1.0))
    curve = transfer_from_dnl(c, np.maximum(raw, -1.0))
    return TransferCurve(c, curve.transitions_v, "random_dnl",
                         {"sigma_lsb": s, "seed": sd, "n_clipped": clipped})


@dataclass(frozen=True, eq=False)
class StaticLinearity:
    """DNL / INL of a transition table, three definitions (convention in CONVENTIONS['dnl_inl']). Arrays are read-only. Index k
    of the arrays is transition T_{k+1} (inl_*, length M = 2^N - 1) or the code c_min + k + 1 between T_{k+1} and T_{k+2} (dnl_*,
    length M - 1). absolute: nominal LSB, ideal transitions; endpoint / bestfit: the line's own LSB. Identities (exact up to
    float rounding): inl[k+1] - inl[k] = dnl[k] in each definition; inl_endpoint[0] = inl_endpoint[-1] = 0; sum(dnl_endpoint) =
    0; sum(dnl_absolute) = inl_absolute[-1] - inl_absolute[0]."""
    config: _adc.ADCConfig
    transitions_v: np.ndarray
    dnl_absolute_lsb: np.ndarray
    inl_absolute_lsb: np.ndarray
    dnl_endpoint_lsb: np.ndarray
    inl_endpoint_lsb: np.ndarray
    lsb_endpoint_v: float
    intercept_endpoint_v: float
    dnl_bestfit_lsb: np.ndarray
    inl_bestfit_lsb: np.ndarray
    lsb_bestfit_v: float
    intercept_bestfit_v: float
    missing_codes: np.ndarray
    monotonic: bool
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    validity_note: str = VALIDITY_NOTE

    @property
    def gain_error_endpoint(self) -> float:
        """lsb_endpoint / Delta - 1 (relative gain error of the endpoint line)."""
        return self.lsb_endpoint_v / self.config.step_v - 1.0

    @property
    def gain_error_bestfit(self) -> float:
        return self.lsb_bestfit_v / self.config.step_v - 1.0

    @property
    def offset_endpoint_lsb(self) -> float:
        """(T_1 - ideal T_1) / Delta."""
        return (self.intercept_endpoint_v - ideal_transitions_v(self.config)[0]) / self.config.step_v

    @property
    def peak_inl_endpoint_lsb(self) -> float:
        return float(np.max(np.abs(self.inl_endpoint_lsb)))

    @property
    def peak_dnl_absolute_lsb(self) -> float:
        return float(np.max(np.abs(self.dnl_absolute_lsb)))


def static_linearity(curve: TransferCurve) -> StaticLinearity:
    """DNL / INL of a TransferCurve with the absolute, ENDPOINT and BEST-FIT definitions (see StaticLinearity). Needs at least
    3 transitions (N >= 2); smaller tables are refused."""
    if not isinstance(curve, TransferCurve):
        raise ADCNonidealRefusal("curve", "must be a TransferCurve")
    t = np.asarray(curve.transitions_v, dtype=float)
    m = t.size
    if m < 3:
        raise ADCNonidealRefusal("config.n_bits", "the endpoint / best-fit lines need >= 3 transitions (N >= 2)")
    d = curve.config.step_v
    k = np.arange(m, dtype=float)
    dt = np.diff(t)
    dnl_abs = dt / d - 1.0
    inl_abs = (t - ideal_transitions_v(curve.config)) / d
    b_e = (t[-1] - t[0]) / (m - 1)
    if not b_e > 0.0:
        raise ADCNonidealRefusal("transitions_v", "the endpoint line has zero slope (T_M == T_1)")
    line_e = t[0] + k * b_e
    inl_e = (t - line_e) / b_e
    dnl_e = dt / b_e - 1.0
    kc, tc = k - k.mean(), t - t.mean()
    b_f = float(np.dot(kc, tc) / np.dot(kc, kc))
    a_f = float(t.mean() - b_f * k.mean())
    line_f = a_f + b_f * k
    inl_f = (t - line_f) / b_f
    dnl_f = dt / b_f - 1.0
    missing = curve.config.code_min + 1 + np.nonzero(dt <= 0.0)[0]
    return StaticLinearity(curve.config, _ro(t), _ro(dnl_abs), _ro(inl_abs), _ro(dnl_e), _ro(inl_e), float(b_e), float(t[0]),
                           _ro(dnl_f), _ro(inl_f), b_f, a_f, _ro(missing.astype(np.int64)), True)


# ----------------------------------------------------------------------------------------------------- impairment bundle
@dataclass(frozen=True, eq=False)
class Impairments:
    """One channel's impairment set (all default to OFF). transfer: a TransferCurve of the SAME ADCConfig, or None (ideal path:
    adc.quantize itself)."""
    jitter: JitterSpec = JitterSpec()
    aperture: ApertureSpec = ApertureSpec()
    gain_offset: GainOffsetSpec = GainOffsetSpec()
    dither: DitherSpec = DitherSpec()
    transfer: object = None

    def __post_init__(self):
        for name, cls in (("jitter", JitterSpec), ("aperture", ApertureSpec), ("gain_offset", GainOffsetSpec),
                          ("dither", DitherSpec)):
            if not isinstance(getattr(self, name), cls):
                raise ADCNonidealRefusal(f"impairments.{name}", f"must be a {cls.__name__}")
        if self.transfer is not None and not isinstance(self.transfer, TransferCurve):
            raise ADCNonidealRefusal("impairments.transfer", "must be a TransferCurve or None")

    @property
    def active(self) -> tuple:
        return tuple(n for n, on in (("jitter", self.jitter.active), ("aperture", self.aperture.active),
                                     ("gain_offset", self.gain_offset.active), ("dither", self.dither.active),
                                     ("transfer", self.transfer is not None)) if on)


# ------------------------------------------------------------------------------------------------------------- results
@dataclass(frozen=True, eq=False)
class NonidealADCOutput:
    """One real channel. adc_output is an ordinary adc.ADCOutput (x_v = the IDEAL reference sample x(t_nominal), codes, level_v,
    error_v = level_v - x_v (the TOTAL deviation from the ideal sampler + ideal infinite-resolution converter), saturated, t_s
    = the NOMINAL instants), consumable by dsp_record.from_adc_output; the actual instants are NOT its t_s (they are not on the
    uniform grid; dsp_record would refuse them). t_nominal_s / t_actual_s (s); delta_s (jitter realization, None when off);
    v_sampler_v (after jitter + aperture); v_input_v (quantizer input: after gain / offset and dither); dither_v (V, None when
    off); records (per active impairment: parameters and realized statistics); aperture_convergence_v (V, ESTIMATE: max
    |mean_n - mean_2n| of the Gauss-Legendre rule; NaN = NOT_EVALUATED, with aperture_status); analog_error_bound_max_v (Stage 6
    certified bound at the evaluated instants, NaN = UNKNOWN / not a Stage 6 source); warnings. SYNTHETIC."""
    adc_output: _adc.ADCOutput
    t_nominal_s: np.ndarray
    t_actual_s: np.ndarray
    delta_s: object
    v_sampler_v: np.ndarray
    v_input_v: np.ndarray
    dither_v: object
    impairments: Impairments
    records: MappingProxyType
    active: tuple
    analog_source: str
    aperture_status: str
    aperture_convergence_v: float
    analog_error_bound_max_v: float
    warnings: tuple
    order: tuple = ORDER
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    hypotheses: MappingProxyType = HYPOTHESES
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE

    @property
    def config(self):
        return self.adc_output.config

    @property
    def x_v(self):
        return self.adc_output.x_v

    @property
    def codes(self):
        return self.adc_output.codes

    @property
    def level_v(self):
        return self.adc_output.level_v

    @property
    def error_v(self):
        return self.adc_output.error_v

    @property
    def saturated(self):
        return self.adc_output.saturated

    @property
    def t_s(self):
        return self.adc_output.t_s

    @property
    def n_saturated(self) -> int:
        return self.adc_output.n_saturated

    @property
    def sampling_error_v(self) -> np.ndarray:
        """v_sampler - x_ref: the jitter + aperture contribution (V)."""
        return self.v_sampler_v - self.adc_output.x_v

    @property
    def quantizer_error_v(self) -> np.ndarray:
        """level - v_input: what the quantizer + dither (+ DNL / INL) did on top of the quantizer input (V). total = this +
        (v_input - x_ref)."""
        return self.adc_output.level_v - self.v_input_v


@dataclass(frozen=True, eq=False)
class NonidealIQOutput:
    """Two independent real ADCs (I and Q), each with its own ADCConfig and impairment set. clock 'common': ONE jitter
    realization (from the I impairment set) is applied to both channels; 'independent': each channel its own."""
    i: NonidealADCOutput
    q: NonidealADCOutput
    clock: str
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE

    @property
    def adc_pair(self) -> tuple:
        """(I, Q) adc.ADCOutput pair for dsp_record.from_adc_output."""
        return (self.i.adc_output, self.q.adc_output)

    @property
    def z_level_v(self) -> np.ndarray:
        """Complex levels z = level_i + j level_q (V)."""
        return self.i.level_v + 1j * self.q.level_v


# -------------------------------------------------------------------------------------------------- analog source adapters
class Stage6Analog:
    """Adapter: a Stage 6 deterministic channel as a callable t -> x(t) (V). The chain is not pointwise (filters carry state), so
    each call sorts and de-duplicates the requested instants, runs stage6.simulate on that strictly increasing grid (the chain
    at rest at its first instant) and returns the output at the requested positions. Evaluating at the nominal grid with every
    impairment off is therefore the SAME stage6.simulate call as stage7.simulate (bit for bit). channel: 'real' or 'i' / 'q' for
    a Stage 5 I/Q scene. Non-finite (masked) outputs are refused by convert (parameter 'analog'). pointwise = False: the
    aperture convergence check is NOT_EVALUATED (the grid of a second evaluation would change the chain integration)."""
    pointwise = False

    def __init__(self, cfg6, channel="real"):
        if not isinstance(cfg6, _s6.Stage6Config):
            raise ADCNonidealRefusal("cfg6", "must be a stage6.Stage6Config")
        if cfg6.realization is not None:
            raise ADCNonidealRefusal("cfg6.realization", "a seeded noisy realization is not an analog callable here "
                                     "(deterministic Stage 6 output only)")
        plan = _s6.plan_route(cfg6)
        route = "iq" if plan["deterministic"] == _s6.ROUTE_63_IQ else "real"
        if channel not in (("real",) if route == "real" else ("i", "q")):
            raise ADCNonidealRefusal("channel", f"{channel!r} is not a channel of the {route!r} route of this scene")
        self.cfg6, self.channel, self.route, self._plan = cfg6, channel, route, plan
        self.bound_max_v = math.nan

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        tu, inv = np.unique(t, return_inverse=True)
        r6 = _s6.simulate(self.cfg6, tu)
        det = r6.deterministic
        if self.route == "real":
            out, block = r6.output_v, _s7._block(self._plan["deterministic"], det)
        else:
            block = det.i if self.channel == "i" else det.q
            out = block.output_v
        b = getattr(block, "output_error_bound_v", None)
        if b is not None:
            bv = np.asarray(b, dtype=float)
            bv = bv[~np.isnan(bv)]
            if bv.size:
                self.bound_max_v = float(np.max(bv)) if math.isnan(self.bound_max_v) else max(self.bound_max_v, float(np.max(bv)))
        return np.asarray(out, dtype=float)[inv.reshape(t.shape)]


def _eval(analog, t, what="analog"):
    x = np.asarray(analog(t))
    if np.iscomplexobj(x) or x.dtype == bool or not np.issubdtype(x.dtype, np.number):
        raise ADCNonidealRefusal(what, "the analog source must return real numeric values (I / Q: two real callables)")
    x = np.asarray(x, dtype=float)
    if x.shape != t.shape:
        raise ADCNonidealRefusal(what, f"returned shape {x.shape}, expected {t.shape}")
    bad = int(np.count_nonzero(~np.isfinite(x)))
    if bad:
        raise ADCNonidealRefusal(what, f"{bad} of {x.size} analog values are non-finite (masked / out of domain): refused, "
                                 "never interpolated or replaced")
    return x


def _aperture_mean(analog, t_c, ap: ApertureSpec, m: int):
    u, w = np.polynomial.legendre.leggauss(m)
    half = 0.5 * ap.t_a_s
    off = half * u if ap.position == "centered" else half * (u - 1.0)
    ts = t_c[:, None] + off[None, :]
    x = _eval(analog, ts.ravel()).reshape(ts.shape)
    return 0.5 * (x * w).sum(axis=1)


def _sample(analog, t_act, ap: ApertureSpec):
    """The analog value seen by the sampler at the (jittered) instants: instantaneous or the aperture mean. Returns (v,
    convergence estimate, status)."""
    if not ap.active:
        return _eval(analog, t_act), math.nan, "NOT_APPLICABLE (aperture off)"
    m = ap.n_nodes
    if t_act.size * m * 3 > MAX_APERTURE_EVALUATIONS:
        raise ADCNonidealRefusal("aperture.n_nodes", f"{t_act.size} samples x {m} nodes exceeds the evaluation bound "
                                 f"{MAX_APERTURE_EVALUATIONS} (memory bound, not a hardware statement)")
    v = _aperture_mean(analog, t_act, ap, m)
    if getattr(analog, "pointwise", True) and 2 * m <= MAX_APERTURE_NODES:
        v2 = _aperture_mean(analog, t_act, ap, 2 * m)
        return v, float(np.max(np.abs(v - v2))), "EVALUATED (ESTIMATE: |mean_n - mean_2n|, not a bound)"
    return v, math.nan, "NOT_EVALUATED (the analog source is not pointwise, or 2 n_nodes exceeds the node bound)"


# ------------------------------------------------------------------------------------------------------------ conversion
def _times(t_s):
    t = np.asarray(t_s)
    if t.dtype == bool or np.iscomplexobj(t) or not np.issubdtype(t.dtype, np.number):
        raise ADCNonidealRefusal("t_s", "must be real numeric instants (s)")
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size == 0 or t.size > MAX_SAMPLES or not np.all(np.isfinite(t)):
        raise ADCNonidealRefusal("t_s", f"must be a non-empty 1-D array of finite instants with at most {MAX_SAMPLES} samples")
    return t


def _convert(analog, t, config, imp: Impairments, delta, source_label, extra_warnings=()):
    n = t.size
    cfg = _config(config)
    if imp.transfer is not None and imp.transfer.config != cfg:
        raise ADCNonidealRefusal("impairments.transfer", "the transfer curve belongs to another ADCConfig")
    is_callable = callable(analog)
    t_act = t if delta is None else t + delta
    if is_callable:
        x_ref = _eval(analog, t)
        if delta is None and not imp.aperture.active:
            v_s, conv, ap_status = x_ref, math.nan, "NOT_APPLICABLE (aperture off)"
        else:
            v_s, conv, ap_status = _sample(analog, t_act, imp.aperture)
    else:
        if delta is not None or imp.aperture.active:
            raise ADCNonidealRefusal("analog", "jitter and aperture need the analog signal as a callable t -> x(t) (an array "
                                     "of samples cannot be re-sampled at other instants; no silent interpolation)")
        x_ref = _vec(analog, "analog", size=n)
        v_s, conv, ap_status = x_ref, math.nan, "NOT_APPLICABLE (aperture off)"
    go = imp.gain_offset
    dsp = imp.dither
    with np.errstate(over="ignore", invalid="ignore"):         # an overflow is detected and refused below, never clipped silently
        v1 = (1.0 + go.gain_error) * v_s + go.offset_v if go.active else v_s
        d = dsp.generate(n, cfg.step_v) if dsp.active else None
        v2 = v1 + d if dsp.active else v1
    if not np.all(np.isfinite(v2)):
        raise ADCNonidealRefusal("analog", "the quantizer input is non-finite after gain / offset / dither (overflow)")
    if imp.transfer is None:
        q = _adc.quantize(v2, cfg, t_s=t)                     # the IDEAL path: adc.quantize itself, unchanged
        codes, sat, level = q.codes, q.saturated, q.level_v
    else:
        codes, sat = imp.transfer.quantize(v2)
        level = codes.astype(float) * cfg.step_v
    if dsp.active and dsp.subtractive:
        level = level - d
    out = _adc.ADCOutput(cfg, _ro(x_ref), _ro(codes), _ro(level), _ro(level - x_ref), _ro(sat), _ro(t))
    warns = []
    if out.n_saturated:
        warns.append(f"{out.n_saturated} saturated sample(s): the Delta^2/12 MODEL and the dither moment properties do not hold")
    if delta is not None and n > 1 and not np.all(np.diff(t_act) > 0.0):
        warns.append("the jittered instants are not strictly increasing (|delta| exceeds the sampling period): the actual "
                     "sampling order differs from the record order")
    if imp.aperture.active and math.isnan(conv):
        warns.append("aperture convergence NOT_EVALUATED: " + ap_status)
    if dsp.active and dsp.subtractive:
        warns.append("subtractive dither: level_v = code Delta - d_k, NOT code Delta; the Stage 7 invariant level_v = codes Delta "
                     "does not hold and Stage 8 level statistics (dsp_record rebuilds the levels as codes Delta) describe the "
                     "codes only")
    if imp.jitter.kind == "gaussian" and dsp.active and imp.jitter.seed == dsp.seed:
        warns.append(f"the jitter and the dither of this channel share the seed {dsp.seed}: their random streams are identical "
                     "or correlated (the independence hypothesis does not hold); give them distinct seeds")
    warns.extend(extra_warnings)
    rec = {}
    if delta is not None:
        rec["jitter"] = {"kind": imp.jitter.kind, "sigma_s": imp.jitter.sigma_s, "seed": imp.jitter.seed,
                         "rms_realized_s": float(np.sqrt(np.mean(delta ** 2))), "n": n, "clock_note": source_label}
    if imp.aperture.active:
        rec["aperture"] = {"t_a_s": imp.aperture.t_a_s, "position": imp.aperture.position, "n_nodes": imp.aperture.n_nodes,
                           "status": ap_status, "convergence_v": conv}
    if go.active:
        rec["gain_offset"] = {"gain_error": go.gain_error, "offset_v": go.offset_v,
                              "convention": CONVENTIONS["gain_offset"]}
    if dsp.active:
        rec["dither"] = {"kind": dsp.kind, "amplitude_lsb": dsp.amplitude_lsb, "subtractive": dsp.subtractive,
                         "seed": dsp.seed, "rms_v": float(np.sqrt(np.mean(d ** 2)))}
    if imp.transfer is not None:
        lin = static_linearity(imp.transfer) if imp.transfer.n_transitions >= 3 else None
        rec["transfer"] = {"kind": imp.transfer.kind, "notes": dict(imp.transfer.notes),
                           "n_transitions": imp.transfer.n_transitions,
                           "n_missing_codes": None if lin is None else int(lin.missing_codes.size),
                           "peak_inl_endpoint_lsb": None if lin is None else lin.peak_inl_endpoint_lsb}
    bound = float(getattr(analog, "bound_max_v", math.nan)) if is_callable else math.nan
    if not math.isnan(bound) and bound > 0.5 * cfg.step_v:
        warns.append(f"the certified Stage 6 bound {bound:.6g} V exceeds Delta/2 = {0.5 * cfg.step_v:.6g} V: individual "
                     "codes are NOT certified")
    return NonidealADCOutput(out, _ro(t), _ro(t_act), None if delta is None else _ro(delta), _ro(v_s), _ro(v2),
                             None if d is None else _ro(d), imp, MappingProxyType(rec), imp.active,
                             "callable" if is_callable else "array", ap_status, conv, bound, tuple(warns))


def convert(analog, t_s, config, impairments=None) -> NonidealADCOutput:
    """Sample and quantize ONE real channel through the impairment chain (ORDER). analog: a vectorized callable t -> x(t) (V), or
    a real array of the ideal samples at t_s (then jitter and aperture are REFUSED: an array cannot be re-sampled). t_s: the
    NOMINAL instants (s, 1-D finite). impairments: Impairments (default: all off = adc.quantize bit for bit). Refusals name the
    parameter (ADCNonidealRefusal). SYNTHETIC."""
    t = _times(t_s)
    imp = Impairments() if impairments is None else impairments
    if not isinstance(imp, Impairments):
        raise ADCNonidealRefusal("impairments", "must be an Impairments")
    delta = imp.jitter.realize(t.size) if imp.jitter.active else None
    return _convert(analog, t, config, imp, delta, "own clock")


def convert_iq(analog_i, analog_q, t_s, config_i, config_q=None, impairments_i=None, impairments_q=None, *,
               clock="common") -> NonidealIQOutput:
    """Two independent real ADCs for an I / Q pair (two real callables or two real arrays; complex input is refused), each with its
    own ADCConfig (config_q defaults to config_i) and Impairments.
    impairments_q=None: the Q set is the I set (same parameters, aperture, gain / offset, transfer curve) with the RANDOM
    streams made independent: the dither seed is replaced by derive_q_seed(I dither seed) and, with clock='independent', a
    Gaussian jitter seed by derive_q_seed(I jitter seed); with clock='common' the jitter is the shared I jitter (one clock).
    A deterministic jitter (explicit delta_s) is a parameter, not a random stream: it is copied unchanged, and under
    clock='independent' that coincidence is reported in `warnings`.
    clock 'common': one jitter realization, taken from impairments_i.jitter, is applied to both channels (impairments_q.jitter
    must be off or the same spec, else REFUSED); 'independent': each channel uses its own JitterSpec.
    Explicit impairments_q: nothing is altered; equal dither seeds on the two channels (and, with clock='independent', equal
    Gaussian jitter seeds or identical deterministic jitter) give identical / correlated streams, which the caller may want
    (a deliberate common-mode test) but which is REPORTED in the `warnings` of both channels, not hidden. SYNTHETIC."""
    if clock not in CLOCKS:
        raise ADCNonidealRefusal("clock", f"must be one of {CLOCKS}, got {clock!r}")
    t = _times(t_s)
    imp_i = Impairments() if impairments_i is None else impairments_i
    if impairments_q is None and isinstance(imp_i, Impairments):
        jq = imp_i.jitter
        if clock == "independent" and jq.kind == "gaussian":
            jq = JitterSpec("gaussian", jq.sigma_s, seed=derive_q_seed(jq.seed))
        dq = imp_i.dither
        if dq.active:
            dq = DitherSpec(dq.kind, dq.amplitude_lsb, dq.subtractive, derive_q_seed(dq.seed))
        imp_q = Impairments(jq, imp_i.aperture, imp_i.gain_offset, dq, imp_i.transfer)
    else:
        imp_q = impairments_q
    if not isinstance(imp_i, Impairments) or not isinstance(imp_q, Impairments):
        raise ADCNonidealRefusal("impairments_i", "impairments must be Impairments")
    cfg_i = _config(config_i, "config_i")
    cfg_q = cfg_i if config_q is None else _config(config_q, "config_q")
    n = t.size
    shared = []                       # coincidences of random streams between the two channels (reported in both)
    if clock == "common":
        if imp_q.jitter.active and not imp_q.jitter.same_as(imp_i.jitter):
            raise ADCNonidealRefusal("impairments_q.jitter", "with clock='common' the clock jitter is impairments_i.jitter; "
                                     "a different jitter on the Q set is refused (use clock='independent')")
        delta_i = imp_i.jitter.realize(n) if imp_i.jitter.active else None
        delta_q = None if delta_i is None else np.array(delta_i)
        # the Q set carries the shared clock jitter so that its record and `active` tuple describe what was applied
        imp_q = Impairments(imp_i.jitter, imp_q.aperture, imp_q.gain_offset, imp_q.dither, imp_q.transfer)
        note_i = note_q = "common clock (same realization on I and Q)"
    else:
        delta_i = imp_i.jitter.realize(n) if imp_i.jitter.active else None
        delta_q = imp_q.jitter.realize(n) if imp_q.jitter.active else None
        note_i = note_q = "independent clock"
        if imp_i.jitter.active and imp_q.jitter.active and imp_i.jitter.same_as(imp_q.jitter):
            note_q = "independent clock but IDENTICAL jitter spec / seed: the two realizations coincide"
        ji, jq_ = imp_i.jitter, imp_q.jitter
        if ji.active and jq_.active and ji.kind == jq_.kind and (
                (ji.kind == "gaussian" and ji.seed == jq_.seed) or
                (ji.kind == "deterministic" and np.array_equal(ji.delta_s, jq_.delta_s))):
            shared.append("clock='independent' but the I and Q jitter realizations are identical / perfectly correlated "
                          "(same Gaussian seed or identical deterministic delta_s)")
    if imp_i.dither.active and imp_q.dither.active and imp_i.dither.seed == imp_q.dither.seed:
        shared.append(f"the I and Q dither share the seed {imp_i.dither.seed}: the dither realizations are identical or "
                      "correlated (not independent); give distinct seeds or use impairments_q=None (derived Q seed)")
    oi = _convert(analog_i, t, cfg_i, imp_i, delta_i, note_i, shared)
    oq = _convert(analog_q, t, cfg_q, imp_q, delta_q, note_q, shared)
    return NonidealIQOutput(oi, oq, clock)


def simulate_stage6(cfg6, fs, n, t0, adc_cfg, impairments=None, *, clock="common"):
    """The Stage 7.2 composition (t_k = t0 + k / f_s, the expression of if_aaf.ideal_sample) with the E7 impairments: the Stage 6
    output is evaluated at the (possibly jittered / aperture) instants by stage6.simulate through Stage6Analog. Real route:
    one ADCConfig and one Impairments -> NonidealADCOutput. I/Q route (Stage 5 I/Q scene): ADCConfig or a pair, Impairments
    or a pair -> NonidealIQOutput, `clock` as in convert_iq. With every impairment off the codes equal stage7.simulate's
    bit for bit. Not supported (REFUSED): cfg6.realization, masked (non-finite) Stage 6 samples."""
    if not isinstance(cfg6, _s6.Stage6Config):
        raise ADCNonidealRefusal("cfg6", "must be a stage6.Stage6Config")
    fs = _real(fs, "fs", positive=True)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= int(n) <= _s7.MAX_SAMPLES:
        raise ADCNonidealRefusal("n", f"must be an integer in [1, {_s7.MAX_SAMPLES}], got {n!r}")
    n = int(n)
    t0 = _real(t0, "t0")
    t = t0 + np.arange(n, dtype=float) / fs
    if not (np.all(np.isfinite(t)) and (n == 1 or np.all(np.diff(t) > 0.0))):
        raise ADCNonidealRefusal("t0", "the instants t0 + k / f_s are not finite and strictly increasing in float64")
    plan = _s6.plan_route(cfg6)
    iq = plan["deterministic"] == _s6.ROUTE_63_IQ
    if not iq:
        if not isinstance(adc_cfg, _adc.ADCConfig):
            raise ADCNonidealRefusal("adc_cfg", "a real-channel Stage 6 route needs ONE adc.ADCConfig")
        if impairments is not None and not isinstance(impairments, Impairments):
            raise ADCNonidealRefusal("impairments", "a real-channel route needs ONE Impairments")
        return convert(Stage6Analog(cfg6, "real"), t, adc_cfg, impairments)
    if isinstance(adc_cfg, _adc.ADCConfig):
        ci = cq = adc_cfg
    elif isinstance(adc_cfg, (tuple, list)) and len(adc_cfg) == 2 and all(isinstance(a, _adc.ADCConfig) for a in adc_cfg):
        ci, cq = adc_cfg
    else:
        raise ADCNonidealRefusal("adc_cfg", "an I/Q scene needs one ADCConfig or a pair (adc_i, adc_q)")
    if impairments is None or isinstance(impairments, Impairments):
        ii = iq_ = impairments
    elif (isinstance(impairments, (tuple, list)) and len(impairments) == 2
          and all(isinstance(a, Impairments) for a in impairments)):
        ii, iq_ = impairments
    else:
        raise ADCNonidealRefusal("impairments", "an I/Q scene needs one Impairments or a pair (impairments_i, impairments_q)")
    return convert_iq(Stage6Analog(cfg6, "i"), Stage6Analog(cfg6, "q"), t, ci, cq, ii,
                      iq_ if isinstance(impairments, (tuple, list)) else None, clock=clock)


# ------------------------------------------------------------------------------------ closed-form model helpers (MODEL)
def jitter_snr_db_first_order(f_hz, sigma_s) -> float:
    """MODEL: the jitter-limited SNR of a full-amplitude tone, -20 log10(2 pi f sigma_t) dB. FIRST ORDER (error e_k ~ delta_k x'(t_k));
    valid for 2 pi f sigma_t << 1; white zero-mean jitter independent of the signal (HYPOTHESES['jitter'])."""
    f = _real(f_hz, "f_hz", positive=True)
    s = _real(sigma_s, "sigma_s", positive=True)
    return -20.0 * math.log10(2.0 * math.pi * f * s)


def jitter_error_power_gaussian_v2(amplitude_v, f_hz, sigma_s) -> float:
    """EXACT (DERIVED) mean-square error of a tone A cos(w t + phi), phase-averaged, sampled at t + delta, delta ~ N(0, sigma^2):
    E[(x(t + delta) - x(t))^2] = A^2 (1 - exp(-w^2 sigma^2 / 2)), w = 2 pi f. Its small-argument limit is A^2 w^2 sigma^2 / 2."""
    a = _real(amplitude_v, "amplitude_v", nonneg=True)
    w = 2.0 * math.pi * _real(f_hz, "f_hz", positive=True)
    s = _real(sigma_s, "sigma_s", nonneg=True)
    return a * a * (-math.expm1(-0.5 * (w * s) ** 2))


def aperture_gain(f_hz, t_a_s) -> float:
    """EXACT amplitude gain sin(pi f T_a) / (pi f T_a) (signed; 1 at T_a = 0 or f = 0) of the boxcar aperture on a tone: the
    mean of A cos(2 pi f t + phi) over a window of width T_a centred at t is aperture_gain * A cos(2 pi f t + phi); a TRAILING
    window adds the delay T_a / 2 (phase -pi f T_a)."""
    f = _real(f_hz, "f_hz", nonneg=True)
    ta = _real(t_a_s, "t_a_s", nonneg=True)
    x = math.pi * f * ta
    return 1.0 if x == 0.0 else math.sin(x) / x


def aperture_tone_error_bound(amplitude_v, f_hz, t_a_s, n_nodes) -> float:
    """DERIVED bound (V) on the Gauss-Legendre error of the aperture mean of a tone A cos(2 pi f t + phi): the rule is exact for
    polynomials of degree <= 2 m - 1 and its weights are positive with sum 1, so the Taylor terms of degree >= 2 m of the mean
    contribute at most 2 A sum_{k >= m} a^(2k) / (2k)! with a = pi f T_a (both the exact mean and the rule are bounded by
    a^(2k) / (2k)! per term). Truncated at 200 terms (the tail is far below float64 resolution for the arguments used)."""
    a = math.pi * _real(f_hz, "f_hz", nonneg=True) * _real(t_a_s, "t_a_s", nonneg=True)
    amp = _real(amplitude_v, "amplitude_v", nonneg=True)
    m = int(n_nodes)
    if not 1 <= m <= MAX_APERTURE_NODES:
        raise ADCNonidealRefusal("n_nodes", "out of range")
    total = 0.0
    for k in range(m, m + 2000):
        term = math.exp(2 * k * math.log(a) - math.lgamma(2 * k + 1)) if a > 0.0 else 0.0
        total += term
        if term < 1e-300:
            break
    return 2.0 * amp * total


def dither_total_error_power_v2(kind, amplitude_lsb, subtractive, config) -> float:
    """EXACT (DERIVED) total error power E[(level - v)^2] (V^2), signal independent, for the dither cases whose characteristic function
    has zeros at the non-zero multiples of 1 / Delta: RPDF with 2 a an integer j (width j Delta): subtractive Delta^2 / 12;
    non-subtractive: the error moments are signal independent only up to the FIRST order (variance depends on v): refused. A
    vanishing width (2 a < 1, i.e. round(2 a) = 0) is REFUSED too: the zero of the characteristic function at 1 / Delta needs an
    integer width j >= 1 (as for the TPDF branch). TPDF with a an integer j: subtractive Delta^2 / 12; non-subtractive Delta^2 / 12 + j^2 Delta^2 / 6 (j = 1: Delta^2 / 4).
    Everything else (Gaussian, non-integer widths) is REFUSED (parameter named): only approximate or v-dependent there."""
    c = _config(config)
    a = _real(amplitude_lsb, "amplitude_lsb", positive=True)
    d2 = c.step_v ** 2
    if kind == "rpdf" and subtractive and abs(2.0 * a - round(2.0 * a)) < 1e-12 and round(2.0 * a) >= 1:
        return d2 / 12.0
    if kind == "tpdf" and abs(a - round(a)) < 1e-12 and round(a) >= 1:
        j = round(a)
        return d2 / 12.0 if subtractive else d2 / 12.0 + j * j * d2 / 6.0
    raise ADCNonidealRefusal("dither", f"no exact signal-independent total error power for kind={kind!r}, amplitude_lsb={a!r}, "
                             f"subtractive={subtractive!r}: NOT_EVALUATED")


# ---------------------------------------------------------------------------------- gain / offset calibration and recovery
def correct_gain_offset(level_v, gain_error, offset_v, *, offset=True, gain=True) -> np.ndarray:
    """Calibration convention: 'offset-corrected' = level - o; 'gain-corrected' = level / (1 + eps); both = (level - o) / (1 + eps)
    (the exact inverse of v' = (1 + eps) v + o, offset first). Gain-only correction leaves the residual offset o / (1 + eps)."""
    lv = np.asarray(level_v, dtype=float)
    g = _real(gain_error, "gain_error")
    if not g > -1.0:
        raise ADCNonidealRefusal("gain_error", "must be > -1")
    o = _real(offset_v, "offset_v")
    out = lv - o if offset else lv
    return out / (1.0 + g) if gain else out


@dataclass(frozen=True, eq=False)
class GainOffsetFit:
    """Least-squares line level = (1 + eps) stimulus + o over a KNOWN stimulus (a DC ramp). gain_error_hat, offset_v_hat (V),
    n_used, n_excluded (flagged saturated samples dropped), rms_residual_v; gain_error_bound / offset_bound_v: DERIVED worst
    cases (|e_i| <= Delta/2 per sample, linearity of the estimator) valid ONLY for an ideal static quantizer with no dither and
    no saturation among the samples used; NaN = NOT_EVALUATED (see bound_status: no config given, no `path_active` given, or a
    dither / transfer curve / jitter / aperture active on the path). kind 'estimate'."""
    gain_error_hat: float
    offset_v_hat: float
    n_used: int
    n_excluded: int
    rms_residual_v: float
    gain_error_bound: float
    offset_bound_v: float
    label: str = LABEL
    note: str = ("estimate from a KNOWN calibration stimulus; the bound is exact for an ideal static quantizer without dither "
                 "or saturation, NOT_EVALUATED otherwise")
    bound_status: str = "NOT_EVALUATED (no bound_config)"


_BOUND_DOMAIN = frozenset({"gain_offset"})     # the only impairment active on the path of the derived recovery bound


def fit_gain_offset(stimulus_v, level_v, *, saturated=None, bound_config=None, path_active=None) -> GainOffsetFit:
    """Recover (eps, o) of v' = (1 + eps) v + o from a KNOWN stimulus (V) and the ADC levels by ordinary least squares. Samples
    flagged `saturated` are EXCLUDED and counted (never silently used). bound_config: the ADCConfig whose Delta gives the DERIVED
    worst-case bounds |eps_hat - eps| <= (Delta/2) sum |w_i|, |o_hat - o| <= (Delta/2) sum |1/n - x_bar w_i|, w_i = (x_i - x_bar) /
    sum (x - x_bar)^2 (valid for an ideal static quantizer, no dither, no saturation).
    path_active: the `.active` tuple of the NonidealADCOutput that produced `level_v` (the impairments active on the path). The
    bound is DERIVED only for an ideal static quantizer without dither, jitter or aperture (the only active impairment may be
    'gain_offset', the quantity being estimated); it is returned only when bound_config is given AND path_active is given and
    contained in ('gain_offset',). Otherwise the bounds are NaN (NOT_EVALUATED, reason in bound_status): a DNL / INL transfer
    curve or a dither moves the levels by more than Delta/2 or makes them random, so the worst-case argument does not apply."""
    x = _vec(stimulus_v, "stimulus_v")
    y = _vec(level_v, "level_v", size=x.size)
    keep = np.ones(x.size, dtype=bool)
    if saturated is not None:
        sat = np.asarray(saturated)
        if sat.dtype != bool or sat.shape != x.shape:
            raise ADCNonidealRefusal("saturated", "must be a boolean array of the same length")
        keep = ~sat
    xs, ys = x[keep], y[keep]
    if xs.size < 3 or not np.ptp(xs) > 0.0:
        raise ADCNonidealRefusal("stimulus_v", "needs >= 3 unsaturated samples with distinct stimulus values")
    xb = xs.mean()
    sxx = float(np.sum((xs - xb) ** 2))
    w = (xs - xb) / sxx
    g = float(np.dot(w, ys - ys.mean()))
    o = float(ys.mean() - g * xb)
    res = ys - (g * xs + o)
    gb = ob = math.nan
    status = "NOT_EVALUATED (no bound_config)"
    if path_active is not None:
        if (isinstance(path_active, (str, bytes)) or not isinstance(path_active, (tuple, list))
                or not all(isinstance(p, str) for p in path_active)):
            raise ADCNonidealRefusal("path_active", "must be the `.active` tuple of the conversion (a tuple of impairment names)")
    if bound_config is not None:
        h = 0.5 * _config(bound_config, "bound_config").step_v
        if path_active is None:
            status = "NOT_EVALUATED (path_active not given: the active impairments of the path are unknown)"
        elif not set(path_active) <= _BOUND_DOMAIN:
            status = ("NOT_EVALUATED (active impairments " + repr(tuple(sorted(set(path_active) - _BOUND_DOMAIN))) +
                      " are outside the derivation domain: ideal static quantizer, no dither / jitter / aperture)")
        else:
            gb = h * float(np.sum(np.abs(w)))
            ob = h * float(np.sum(np.abs(1.0 / xs.size - xb * w)))
            status = "EVALUATED (DERIVED worst case, ideal static quantizer, no dither, saturated samples excluded)"
    return GainOffsetFit(g - 1.0, o, int(xs.size), int(x.size - xs.size), float(np.sqrt(np.mean(res ** 2))), gb, ob,
                         bound_status=status)


# ---------------------------------------------------------------------------------------------- sine fit and ENOB
@dataclass(frozen=True, eq=False)
class SineFit:
    """Least-squares sine fit x_k ~ A cos(w tau_k + phi) + c, tau_k = t_k - t_0 (CONVENTIONS['sine_fit']). n_parameters 3 (w known)
    or 4 (w fitted by Gauss-Newton, iterations, converged). signal_power_v2 = A^2 / 2 (the fundamental, DC excluded);
    noise_power_v2 = sum r^2 / (n - p) (unbiased for white residuals; contains quantization, harmonics, jitter, dither,
    everything that is not the fitted sine); residual_rms_v = sqrt(sum r^2 / n); sinad_db = 10 log10(signal / noise) (+inf
    for a zero residual). kind 'estimate'; SYNTHETIC."""
    n_parameters: int
    n: int
    frequency_hz: float
    amplitude_v: float
    phase_rad: float
    offset_v: float
    residual_v: np.ndarray
    residual_rms_v: float
    noise_power_v2: float
    signal_power_v2: float
    sinad_db: float
    iterations: int
    converged: bool
    cycles: float
    main_lobe_check: str
    label: str = LABEL
    note: str = "in-project definition (IEEE 1241 not in the library: UNVERIFIED); " + _ENOB_SOURCE_NOTE


def _lin_fit(x, tau, w):
    d = np.column_stack((np.cos(w * tau), np.sin(w * tau), np.ones_like(tau)))
    coef, _, rank, _ = np.linalg.lstsq(d, x, rcond=None)
    return coef, rank, d


def fit_sine(levels_v, t_s, *, frequency_hz=None, n_parameters=3) -> SineFit:
    """Sine fit of digitized levels at their NOMINAL instants (the estimator never sees the jitter). 3 parameters: frequency_hz
    required (known stimulus). 4 parameters: frequency_hz is the initial estimate (default: the Hann-windowed FFT peak, which
    needs a uniform grid). Refuses fewer than 8 samples, a rank-deficient design (f at 0 or f_s / 2), a non-converged iteration and, on a
    uniform grid, a 4-parameter fit whose frequency lies more than one FFT bin f_s / n from the Hann-windowed spectral peak: the cost surface of
    a sine fit has spurious local minima (sidelobes of the Dirichlet kernel, nulls at +-1 / T_obs) away from the main lobe, so a 'converged'
    value there is NOT the fundamental (observed: a start 8 bins off converged to a sidelobe with 4 % of the true amplitude). On a
    non-uniform grid that check is NOT_EVALUATED (main_lobe_check says so): the caller must supply a trustworthy initial frequency."""
    p = n_parameters
    if p not in FIT_PARAMETERS:
        raise ADCNonidealRefusal("n_parameters", f"must be one of {FIT_PARAMETERS}")
    t = _times(t_s)
    x = _vec(levels_v, "levels_v", size=t.size)
    n = t.size
    if n < 8:
        raise ADCNonidealRefusal("levels_v", "a sine fit needs at least 8 samples")
    tau = t - t[0]
    t_obs = float(tau[-1])
    if not t_obs > 0.0:
        raise ADCNonidealRefusal("t_s", "the record has zero duration")
    dt = np.diff(t)
    uniform = bool(np.all(dt > 0.0) and np.ptp(dt) <= 1e-9 * dt.mean())
    f_peak, bin_hz = math.nan, math.nan
    if uniform and p == 4:
        spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n)))
        spec[0] = 0.0
        bin_hz = 1.0 / (n * float(dt.mean()))
        f_peak = int(np.argmax(spec)) * bin_hz
    if frequency_hz is None:
        if p == 3:
            raise ADCNonidealRefusal("frequency_hz", "the 3-parameter fit needs the known frequency")
        if not uniform:
            raise ADCNonidealRefusal("frequency_hz", "the FFT initial estimate needs a uniform grid; give frequency_hz")
        w0 = 2.0 * math.pi * f_peak
    else:
        w0 = 2.0 * math.pi * _real(frequency_hz, "frequency_hz", positive=True)
    coef, rank, d = _lin_fit(x, tau, w0)
    if rank < 3:
        raise ADCNonidealRefusal("frequency_hz", "rank-deficient design (frequency at 0 or at f_s / 2, or a degenerate grid)")
    its, ok = 0, True
    w = w0
    lobe = "NOT_APPLICABLE (3-parameter fit: the frequency is the known stimulus)"
    if p == 4:
        ok = False
        theta = np.array([coef[0], coef[1], coef[2], w0])
        cost = float(np.sum((x - d @ coef) ** 2))
        for its in range(1, SINE_FIT_MAX_ITERATIONS + 1):
            a, b, c, w = theta
            cs, sn = np.cos(w * tau), np.sin(w * tau)
            r = x - (a * cs + b * sn + c)
            jac = np.column_stack((cs, sn, np.ones_like(tau), tau * (-a * sn + b * cs)))
            step, *_ = np.linalg.lstsq(jac, r, rcond=None)
            lam = 1.0
            for _ in range(30):
                cand = theta + lam * step
                cc = float(np.sum((x - (cand[0] * np.cos(cand[3] * tau) + cand[1] * np.sin(cand[3] * tau) + cand[2])) ** 2))
                if cc <= cost:
                    break
                lam *= 0.5
            theta, cost = cand, cc
            if abs(lam * step[3]) <= SINE_FIT_TOLERANCE * (2.0 * math.pi / t_obs):
                ok = True
                break
        if not ok:
            raise ADCNonidealRefusal("frequency_hz", f"the 4-parameter fit did not converge in {SINE_FIT_MAX_ITERATIONS} iterations")
        w = float(theta[3])
        if uniform:
            if abs(w / (2.0 * math.pi) - f_peak) > SINE_FIT_MAX_SHIFT_BINS * bin_hz:
                raise ADCNonidealRefusal("frequency_hz", f"the 4-parameter fit converged to {w / (2.0 * math.pi):.9g} Hz, more than "
                                         f"{SINE_FIT_MAX_SHIFT_BINS:g} FFT bin ({bin_hz:.6g} Hz) from the spectral peak {f_peak:.9g} Hz: the initial "
                                         "frequency is outside the main lobe, where the cost surface has spurious minima (not the fundamental)")
            lobe = f"EVALUATED (|f_fit - f_peak| = {abs(w / (2.0 * math.pi) - f_peak):.3g} Hz <= {SINE_FIT_MAX_SHIFT_BINS:g} bin = {bin_hz:.3g} Hz)"
        else:
            lobe = "NOT_EVALUATED (non-uniform grid: the caller's initial frequency is trusted)"
        coef, rank, d = _lin_fit(x, tau, w)
        if rank < 3 or not w > 0.0:
            raise ADCNonidealRefusal("frequency_hz", "the 4-parameter fit left the valid domain (w <= 0 or rank deficient)")
    a, b, c = (float(v) for v in coef)
    res = x - d @ coef
    amp = math.hypot(a, b)
    ps = 0.5 * amp * amp
    pn = float(np.sum(res ** 2) / (n - p))
    sinad = math.inf if pn == 0.0 else 10.0 * math.log10(ps / pn)
    return SineFit(p, n, w / (2.0 * math.pi), amp, math.atan2(-b, a), c, _ro(res), float(np.sqrt(np.mean(res ** 2))), pn, ps,
                   sinad, its, ok, (w / (2.0 * math.pi)) * t_obs, lobe)


def enob_from_sinad_db(sinad_db) -> float:
    """ENOB = (SINAD_dB - 10 log10 1.5) / (20 log10 2) = (SINAD_dB - 1.76) / 6.02 (exact constants): the full-scale-referred
    formula (a SYNTHETIC conditional characterization, valid as a bit count only for a near full-scale sine)."""
    s = float(sinad_db)
    return (s - ENOB_SINAD_OFFSET_DB) / ENOB_DB_PER_BIT


def enob_noise_equivalent(noise_power_v2, config) -> float:
    """Amplitude-independent ENOB = log2(FS / sqrt(12 P_noise)): the bit count of an IDEAL ADC of the same full scale whose
    Delta_eff^2 / 12 equals the measured noise power (DERIVED; equal to enob_from_sinad_db for a full-scale sine)."""
    p = _real(noise_power_v2, "noise_power_v2", positive=True)
    return math.log2(_config(config).full_scale_v / math.sqrt(12.0 * p))


def coherent_frequency(fs_hz, n, target_hz):
    """The coherent tone frequency f = M f_s / n nearest to target_hz with integer M coprime to n and 0 < M < n / 2 (every sample
    then falls on a distinct phase of the n equispaced phases, no spectral leakage). Returns (f_hz, M)."""
    fs = _real(fs_hz, "fs_hz", positive=True)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 8:
        raise ADCNonidealRefusal("n", "must be an integer >= 8")
    n = int(n)
    tg = _real(target_hz, "target_hz", positive=True)
    x = tg * n / fs                                  # the (real) cycle count of the target
    m0 = min(max(int(round(x)), 1), (n - 1) // 2)
    best = None
    for dm in range(0, n):
        if best is not None and dm - 0.5 > abs(best - x):
            break                                    # every farther integer is at least dm - 1/2 from x
        for m in (m0 + dm, m0 - dm):
            if 1 <= m < n / 2 and math.gcd(m, n) == 1 and (best is None or abs(m - x) < abs(best - x)):
                best = m
    if best is None:
        raise ADCNonidealRefusal("n", "no coherent frequency exists for this record length")
    return best * fs / n, best


@dataclass(frozen=True, eq=False)
class EnobResult:
    """SYNTHETIC conditional ENOB characterization of the SIMULATED impairments. fit (SineFit of the levels at the nominal
    instants); sinad_db; enob (full-scale-referred formula); enob_noise_equivalent (amplitude independent); conditions (amplitude
    absolute and relative to the half full scale, frequency, f_s, n, coherent / cycles, fit type, ADC N / V_ref / range, active
    impairments with their parameters, n_saturated); output (the NonidealADCOutput). NEVER a hardware property."""
    fit: SineFit
    sinad_db: float
    enob: float
    enob_noise_equivalent: float
    conditions: MappingProxyType
    output: NonidealADCOutput
    warnings: tuple
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE + " " + _ENOB_SOURCE_NOTE


def characterize_enob(config, impairments=None, *, fs_hz, n, amplitude_v, frequency_hz, dc_offset_v=0.0, phase_rad=0.0,
                      coherent=True, n_parameters=3) -> EnobResult:
    """Drive the impaired ADC with the closed-form tone dc + A cos(2 pi f t + phi) (if_aaf.tone_signal), t_k = k / f_s, fit a sine
    to the digitized levels and report SINAD / ENOB with their conditions. coherent=True REFUSES a frequency that is not M f_s / n
    (M integer, coprime to n, 0 < M < n / 2, within COHERENCE_TOLERANCE cycles) and names coherent_frequency() as the remedy;
    coherent=False accepts any f (leakage is then absorbed by the residual: the SINAD is a conservative non-coherent value).
    The 3-parameter fit uses the stimulus frequency, the 4-parameter fit starts from it."""
    cfg = _config(config)
    fs = _real(fs_hz, "fs_hz", positive=True)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 8 <= int(n) <= MAX_SAMPLES:
        raise ADCNonidealRefusal("n", f"must be an integer in [8, {MAX_SAMPLES}]")
    n = int(n)
    a = _real(amplitude_v, "amplitude_v", positive=True)
    f = _real(frequency_hz, "frequency_hz", positive=True)
    dc = _real(dc_offset_v, "dc_offset_v")
    ph = _real(phase_rad, "phase_rad")
    if not 2.0 * f < fs:
        raise ADCNonidealRefusal("frequency_hz", "must be below f_s / 2 (the fit would alias)")
    cycles = f * n / fs
    m = round(cycles)
    if coherent:
        if not (abs(cycles - m) <= COHERENCE_TOLERANCE and 1 <= m < n / 2 and math.gcd(int(m), n) == 1):
            fc, mc = coherent_frequency(fs, n, f)
            raise ADCNonidealRefusal("frequency_hz", f"not coherent with the record (f n / f_s = {cycles!r} must be an integer "
                                     f"coprime to n = {n}); the nearest coherent frequency is {fc!r} Hz (M = {mc}); or pass "
                                     "coherent=False")
    tone = _aaf.tone_signal(f, a, ph)

    def analog(t):
        return dc + tone(t)
    t = np.arange(n, dtype=float) / fs
    imp = Impairments() if impairments is None else impairments
    out = convert(analog, t, cfg, imp)
    fit = fit_sine(out.level_v, out.t_s, frequency_hz=f, n_parameters=n_parameters)
    half_fs = 0.5 * cfg.full_scale_v
    cond = {"amplitude_v": a, "amplitude_over_half_full_scale": a / half_fs, "dc_offset_v": dc, "frequency_hz": f, "fs_hz": fs,
            "n": n, "cycles": cycles, "coherent": bool(coherent), "fit_parameters": n_parameters,
            "adc": f"N={cfg.n_bits}, V_ref={cfg.v_ref_v!r} V, {cfg.input_range}", "active_impairments": out.active,
            "impairment_records": dict(out.records), "n_saturated": out.n_saturated,
            "reference": "SYNTHETIC simulation; laboratory ADC UNKNOWN"}
    warns = list(out.warnings)
    if a / half_fs < 0.9:
        warns.append(f"the amplitude is {a / half_fs:.3g} of half the full scale: the full-scale-referred 'enob' understates "
                     "the converter (use enob_noise_equivalent, or compare at the same amplitude)")
    if not coherent:
        warns.append("non-coherent record: the residual contains leakage of the fit and the SINAD is conservative")
    enob_ne = math.nan if fit.noise_power_v2 == 0.0 else enob_noise_equivalent(fit.noise_power_v2, cfg)
    return EnobResult(fit, fit.sinad_db, enob_from_sinad_db(fit.sinad_db), enob_ne, MappingProxyType(cond), out, tuple(warns))


