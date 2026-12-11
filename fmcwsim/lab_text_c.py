"""Pedagogical content (DATA) of the laboratory scopes 7-9: IF filters (B7), ADC (B8), digital processing (B9). SYNTHETIC. Phase A, task A1c_text.

WHAT THIS MODULE IS. The teaching text of the three scopes as `lab_ui.ScopeText` / `PlotText` objects (objective, scientific question, equations, stepwise derivations,
units, assumptions, validity conditions, correspondence with the scientific notebooks and with fmcwsim functions, interpretation of changes, limitations, references, and the
SEVEN-item explanation of every plot), plus two machine-checkable layers that let a view show the text EVALUATED for the learner's current `LabState`:

* `Condition` / `evaluate_conditions(scope_id, state, extras)`: the validity conditions of each scope as named predicates (id, formula, state fields read, severity, basis),
  evaluated to a `ConditionResult` (SATISFIED | VIOLATED | NOT_APPLICABLE | NOT_EVALUATED). The validity strings of the ScopeText are generated from the same objects, so the
  displayed text and the evaluated predicate cannot drift apart.
* `equation_values(scope_id, state, extras)`: the key quantities of the scope equations (LSB, Nyquist frequency, range cell, ...), every one of them obtained through an
  fmcwsim function (the module holds no estimator, no filter, no quantizer, no signal processing; only display arithmetic such as c / f or a ratio of two numbers).

SEVERITY. 'hard' = when VIOLATED the quantity the plot displays is wrong or unsupported (an aliased beat, a saturated converter, a route the waveform cannot support, a refused
filter design); 'advisory' = the displayed quantity is valid but degraded, or the model that explains it is only approximate. BASIS: EXACT (a definition or an exact relation),
DERIVED (a consequence of the project model), POLICY (a pedagogical threshold chosen here, never a certified bound), EMPIRICAL.

WHAT IT IS NOT. No laboratory value (every number quoted in the text is an EXAMPLE; the 10-bit ADC with 5 V and 1.1 V references is a synthetic educational example), no
hardware or calibration claim, no clutter (DEFERRED, REFUSED by name), no certified bound. Nothing here changes a block: the module only reads a `LabState`.

EXTRAS (optional mapping with the values the compute layer holds and the state does not): 'segment_length' (view STFT segment, samples), 'range_v' ((min_v, max_v) of the QUANTIZER
INPUT: the ideal samples after the declared gain error and DC offset), 'amplitude_v' and 'offset_v' (the sine used for the conditional SQNR), 'noise_sigma_v' (analog noise rms at the quantizer input), 'n_train',
'n_guard', 'pfa' (CA-CFAR). A missing extra gives NOT_EVALUATED with the reason; nothing is invented.
"""
from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from types import MappingProxyType

from . import adc as _adc
from . import adc_noise as _an
from . import adc_nonideal as _ani
from . import adc_range as _ar
from . import dsp_cfar as _cf
from . import dsp_motion as _dm
from . import dsp_phase as _dph
from . import dsp_radar as _dr
from . import dsp_sfcw as _sf
from . import dsp_slowtime as _st
from . import dsp_spectrum as _dsp
from . import dsp_tf as _tf
from . import dsp_window as _dw
from . import if_aaf as _aaf
from . import if_filter as _flt
from . import lab_core as L
from . import waveform as _wf
from .lab_ui import Correspondence, Derivation, Equation, PlotText, Reference, ScopeText, UnitRow, validate_scope_text

LABEL = "SYNTHETIC"
CONDITION_STATUSES = ("SATISFIED", "VIOLATED", "NOT_APPLICABLE", "NOT_EVALUATED")
SEVERITIES = ("hard", "advisory")
BASES = ("EXACT", "DERIVED", "POLICY", "EMPIRICAL")

# pedagogical thresholds (POLICY, never certified)
SETTLE_FRACTION_OF_CHIRP = 0.1           # the LPF 1 % settling time should be below this fraction of one chirp for the quasi-static reading of the beat
Q_MAX = 0.5                              # quasi-stationarity ratio q = |df/dt| T_seg^2 above which a spectrogram line is smeared (the default of dsp_tf.track_ridge / fit_segments)
HALF_POWER_DB = 10.0 * math.log10(0.5)   # -3.0103 dB
MIN_KEPT_SAMPLES = 8                     # fewer samples than this per kept chirp window leave no usable range profile (POLICY)
APERTURE_NULL = 1.0                      # f T_a = 1 is the first null of the aperture sinc
CFAR_EXCESS_DB_WARN = 3.0                # threshold factor excess over the known-noise factor above which the CA-CFAR estimate of the noise level is poor (POLICY)
ENOB_AMPLITUDE_FRACTION = 0.5            # the SINAD form of ENOB is a full-scale statement: A / A_fs >= this fraction (POLICY)

# route / waveform pairing of the laboratory (the engine routes each waveform supports; lab_core.validate refuses the others, parameter 'dsp.route')
ROUTES_BY_WAVEFORM = MappingProxyType({
    "cw": ("cw_displacement", "cw_sidebands", "stft_ridge", "iq_identifiability"),
    "sawtooth": ("fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "iq_identifiability"),
    "triangle": ("fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "iq_identifiability"),
    "sfcw": ("sfcw_profile", "sfcw_displacement", "stft_ridge", "iq_identifiability"),
})
DISPLACEMENT_ROUTES = ("cw_displacement", "fmcw_displacement", "sfcw_displacement")
KEEP_ROUTES = ("fmcw_displacement", "range_time", "range_doppler")


# ====================================================================================================== results and the condition registry
@dataclass(frozen=True)
class ConditionResult:
    """One evaluated validity condition. `value` / `limit` are numbers in `unit` (None when not applicable); `message` is a sentence for the learner."""
    cid: str
    scope_id: str
    name: str
    formula: str
    reads: tuple
    severity: str
    basis: str
    status: str
    value: object
    limit: object
    unit: str
    message: str
    label: str = LABEL

    @property
    def violated(self) -> bool:
        return self.status == "VIOLATED"


@dataclass(frozen=True)
class Condition:
    """A named validity predicate: `formula` (plain text with the symbols of the scope), `reads` (the LabState field paths and 'extra:<key>' items it reads),
    `explanation` (what a violation means), `fn(state, extras) -> (status, value, limit, unit, message)`."""
    cid: str
    scope_id: str
    name: str
    formula: str
    reads: tuple
    severity: str
    basis: str
    explanation: str
    fn: object = field(compare=False, repr=False, default=None)

    def evaluate(self, state, extras=None) -> ConditionResult:
        ex = {} if extras is None else dict(extras)
        status, value, limit, unit, message = self.fn(state, ex)
        if status not in CONDITION_STATUSES:
            raise ValueError(f"condition {self.cid}: bad status {status!r}")
        return ConditionResult(self.cid, self.scope_id, self.name, self.formula, self.reads, self.severity, self.basis, status, value, limit, unit, message)

    def text(self) -> str:
        """The validity sentence shown in the scope header (generated from the predicate itself)."""
        return f"{self.cid} ({self.severity}, {self.basis}) {self.name}: {self.formula}. {self.explanation}"


def _sat(value=None, limit=None, unit="", message="") -> tuple:
    return ("SATISFIED", value, limit, unit, message)


def _vio(value=None, limit=None, unit="", message="") -> tuple:
    return ("VIOLATED", value, limit, unit, message)


def _na(message: str) -> tuple:
    return ("NOT_APPLICABLE", None, None, "", message)


def _ne(message: str) -> tuple:
    return ("NOT_EVALUATED", None, None, "", message)


def _ok(flag: bool, value, limit, unit, msg_ok: str, msg_bad: str) -> tuple:
    return _sat(value, limit, unit, msg_ok) if flag else _vio(value, limit, unit, msg_bad)


# ====================================================================================================== display arithmetic of the scene (engine functions do the physics)
def _targets(st):
    return st.targets.enabled


def _lam_min_m(st) -> float:
    """Shortest wavelength of the generator, c / f_max (the conservative one for Doppler and unwrap limits)."""
    return float(_dr.wavelength(st.generator.f_max_hz, st.propagation.c_mps))


def _lam_f0_m(st) -> float:
    return float(_dr.wavelength(st.generator.f0_hz, st.propagation.c_mps))


def _v_peak_mps(st) -> float:
    return max((t.peak_speed_mps for t in _targets(st)), default=0.0)


def _r_max_m(st) -> float:
    rec = st.record
    out = 0.0
    for t in _targets(st):
        if t.motion == "constant_velocity":
            out = max(out, t.range_m + t.velocity_mps * rec.t0_s, t.range_m + t.velocity_mps * (rec.t0_s + rec.t_obs_s))
        else:
            out = max(out, t.max_range_m)
    return out


def _fd_max_hz(st) -> float:
    return abs(float(_dr.doppler_from_velocity(_v_peak_mps(st), _lam_min_m(st))))


def _fb_max_hz(st):
    """Nominal largest beat |-2 S R_max / c| + max |f_D| (chirp waveforms), or the largest Doppler line (CW, SFCW: the step phasor is constant within a dwell). None without targets."""
    if not _targets(st):
        return None
    g = st.generator
    fd = _fd_max_hz(st)
    if g.kind in ("sawtooth", "triangle"):
        return abs(float(_dr.beat_frequency(_r_max_m(st), 0.0, g.slope_hz_per_s, _lam_f0_m(st), st.propagation.c_mps))) + fd
    return fd


def _slow_time_s(st) -> float:
    """Interval between slow-time samples: the repetition period of a chirp / SFCW sweep, 1 / f_s for CW."""
    t_rep = st.generator.t_rep_s
    return 1.0 / st.record.fs_hz if math.isinf(t_rep) else t_rep


def record_geometry(st) -> MappingProxyType:
    """Display arithmetic of the record: T_obs, repetition period, complete repetitions, samples per repetition and per kept window (None where undefined)."""
    g, r, d = st.generator, st.record, st.dsp
    t_rep = g.t_rep_s
    finite = not math.isinf(t_rep)
    n_rep = int(math.floor(r.t_obs_s / t_rep + 1e-9)) if finite else None
    kept = None
    if d.keep_start_s is not None and d.keep_stop_s is not None and d.keep_stop_s > d.keep_start_s:
        kept = int(math.floor((d.keep_stop_s - d.keep_start_s) * r.fs_hz + 1e-9))
    return MappingProxyType({"t_obs_s": r.t_obs_s, "t_rep_s": t_rep if finite else None, "n_repetitions": n_rep,
                             "samples_per_repetition": int(round(t_rep * r.fs_hz)) if finite else None, "samples_per_kept_window": kept})


def _atten_db(filt, f_hz: float) -> float:
    return float(_flt.response(filt, [f_hz]).mag_db[0])


def _design(st):
    ip = st.if_chain
    return ip.design_filters()


def _fmt(x, nd=4) -> str:
    return f"{x:.{nd}g}"


# ====================================================================================================== S7 conditions (IF filters)
def _c7_design(st, ex):
    ip = st.if_chain
    if not ip.enabled:
        return _na("the IF chain is disabled (the signal passes unchanged to the ADC)")
    try:
        _design(st)
    except ValueError as exc:
        return _vio(message=f"the filter design is refused by the engine: {exc}")
    return _sat(message=f"{ip.lpf_family} order {ip.lpf_order} designed" + (f" with an {ip.hpf_family} order {ip.hpf_order} high-pass" if ip.hpf_enabled else ""))


def _c7_hp_below_lp(st, ex):
    ip = st.if_chain
    if not (ip.enabled and ip.hpf_enabled):
        return _na("no high-pass section")
    return _ok(ip.hpf_fc_hz < ip.lpf_fc_hz, ip.hpf_fc_hz, ip.lpf_fc_hz, "Hz", "the high-pass corner is below the low-pass corner: a pass band exists",
               "the high-pass corner is not below the low-pass corner: the chain has no pass band")


def _c7_beat_in_band(st, ex):
    ip = st.if_chain
    if not ip.enabled:
        return _na("the IF chain is disabled")
    fb = _fb_max_hz(st)
    if fb is None:
        return _ne("no enabled target: there is no beat to compare with the cutoff")
    try:
        lp, _ = _design(st)
    except ValueError as exc:
        return _ne(f"filter design refused: {exc}")
    att = _atten_db(lp, fb) if fb > 0.0 else 0.0
    msg = f"largest nominal beat {_fmt(fb)} Hz; low-pass magnitude there {att:.3g} dB"
    return _ok(fb <= ip.lpf_fc_hz, fb, ip.lpf_fc_hz, "Hz", msg, msg + " (the farthest targets are attenuated and phase-shifted)")


def _c7_settle_in_record(st, ex):
    ip = st.if_chain
    if not ip.enabled:
        return _na("the IF chain is disabled")
    try:
        lp, hp = _design(st)
    except ValueError as exc:
        return _ne(f"filter design refused: {exc}")
    ts = [float(_flt.settling(lp).t_s_1pct_s)] + ([float(_flt.settling(hp).t_s_1pct_s)] if hp is not None else [])
    worst = max(ts)
    t_obs = st.record.t_obs_s
    msg = f"1 % settling time of the slowest section {_fmt(worst)} s; record {_fmt(t_obs)} s"
    return _ok(worst <= t_obs, worst, t_obs, "s", msg, msg + ": the start-up transient fills the record")


def _c7_quasi_static(st, ex):
    ip = st.if_chain
    if not ip.enabled:
        return _na("the IF chain is disabled")
    if st.generator.kind not in ("sawtooth", "triangle"):
        return _na("only the repeated chirps have a reset every repetition")
    try:
        lp, _ = _design(st)
    except ValueError as exc:
        return _ne(f"filter design refused: {exc}")
    ts = float(_flt.settling(lp).t_s_1pct_s)
    lim = SETTLE_FRACTION_OF_CHIRP * st.generator.chirp_s
    msg = f"low-pass 1 % settling {_fmt(ts)} s against {SETTLE_FRACTION_OF_CHIRP:g} x chirp = {_fmt(lim)} s"
    return _ok(ts <= lim, ts, lim, "s", msg, msg + ": a large part of every chirp is transient")


DENSE_OVERSAMPLE = 4           # the dense analog grid that jitter / aperture need (engine refusal adc.oversample) and that makes aliasing visible in the lab views
ALIAS_ATTENUATION_MIN_DB = 20.0  # POLICY: the analog filter should attenuate the component that folds onto the largest beat by at least this much more than the beat itself (a teaching threshold, never certified)


def _oversample_note(st) -> str:
    """The conditional caveat of every statement about analog filtering before the sampler: at record.oversample = 1 the E5 samples ARE the ADC samples."""
    if st.record.oversample < DENSE_OVERSAMPLE:
        return (f"; record oversample = {st.record.oversample}: the chain acts on samples already at the ADC rate, so this lab cannot show aliasing or anti-aliasing "
                f"(set the record oversample to {DENSE_OVERSAMPLE} or more to have an analog grid between the samples)")
    return ""


def _c7_sampler_protection(st, ex):
    ip = st.if_chain
    if not (ip.enabled and st.adc.enabled):
        return _na("needs the IF chain and the ADC")
    fs2 = 0.5 * st.record.fs_hz
    try:
        lp, _ = _design(st)
        att = f"; low-pass magnitude at f_s/2 = {_atten_db(lp, fs2):.3g} dB (necessary condition only: see S7-C9 for the attenuation of the folding component)"
    except ValueError:
        att = ""
    att += _oversample_note(st)
    return _ok(ip.lpf_fc_hz <= fs2, ip.lpf_fc_hz, fs2, "Hz", "the low-pass corner is not above f_s/2 (necessary, NOT sufficient, for anti-alias protection)" + att,
               "the low-pass corner is above f_s/2: the analog filter is not an anti-alias filter for this f_s" + att)


def _c7_alias_source(st, ex):
    ip = st.if_chain
    if not (ip.enabled and st.adc.enabled):
        return _na("needs the IF chain and the ADC")
    fb = _fb_max_hz(st)
    if fb is None or fb <= 0.0:
        return _ne("no enabled target with a nonzero beat")
    fs = st.record.fs_hz
    if fb >= 0.5 * fs:
        return _na(f"the largest beat {_fmt(fb)} Hz is itself at or above f_s/2 = {_fmt(0.5 * fs)} Hz (condition S8-C1)")
    try:
        lp, _ = _design(st)
    except ValueError as exc:
        return _ne(f"filter design refused: {exc}")
    f_src = fs - fb                                         # the component that folds onto the largest beat: |f_src - f_s| = f_b
    rel = _atten_db(lp, f_src) - _atten_db(lp, fb)          # magnitude at the alias SOURCE minus magnitude at the beat itself (negative = the source is attenuated)
    msg = f"the component at f_s - f_b,max = {_fmt(f_src)} Hz, which folds onto the largest beat {_fmt(fb)} Hz, is attenuated {-rel:.3g} dB more than the beat"
    return _ok(-rel >= ALIAS_ATTENUATION_MIN_DB, -rel, ALIAS_ATTENUATION_MIN_DB, "dB", msg + _oversample_note(st),
               msg + f" (policy threshold {ALIAS_ATTENUATION_MIN_DB:g} dB): the analog chain protects the sampler only weakly there" + _oversample_note(st))


def _c7_ac_motion(st, ex):
    ip = st.if_chain
    if not (ip.enabled and ip.hpf_enabled):
        return _na("no high-pass section")
    osc = [t for t in _targets(st) if t.motion == "oscillating"]
    if not osc:
        return _na("no oscillating target")
    try:
        _, hp = _design(st)
    except ValueError as exc:
        return _ne(f"filter design refused: {exc}")
    fm = min(t.osc_frequency_hz for t in osc)
    g = st.generator
    if g.kind == "sfcw":
        # the motion of an SFCW record rides on the stepped waveform, which repeats at the sweep rate 1/(N T_step): it is NOT a baseband DC phasor, so |H_HP(f_m)| is the wrong number.  The lab has no
        # derived rule for the attenuation of the stepped-waveform lines by a high-pass (the engine, driven with and without the high-pass, is the only check: build_lab/A1c_text/scripts/sfcw_hp_sweep.py)
        f_sw = 1.0 / (g.sfcw_n_steps * g.sfcw_t_step_s)
        return _ne(f"SFCW: the motion is carried by the stepped waveform repeated at the sweep rate 1/(N T_step) = {_fmt(f_sw)} Hz, not at a baseband DC phasor, so the CW reading |H_HP(f_m)| does not apply "
                   f"and this lab derives no rule for it (f_m = {_fmt(fm)} Hz); compare the displacement estimate with and without the high-pass (the engine decides)")
    if g.kind in ("sawtooth", "triangle"):
        # a swept waveform carries the motion as PHASE modulation of the beat at f_b: the lines sit at f_b +- k f_m, not at k f_m, so the high-pass acts on |f_b| - f_m
        lam, c = _lam_f0_m(st), st.propagation.c_mps
        fbs = [abs(float(_dr.beat_frequency(t.range_m, 0.0, g.slope_hz_per_s, lam, c))) for t in osc]
        f_low = max(min(fb - t.osc_frequency_hz for fb, t in zip(fbs, osc)), 0.0)
        if f_low <= 0.0:
            return _na("a target at (almost) zero beat: its first motion line falls at baseband, where a CW-like reading applies; see the spectrum plot")
        att = _atten_db(hp, f_low)
        msg = (f"swept waveform: the motion is phase modulation of the beat, lines at f_b +- k f_m; the lowest first line is at {_fmt(f_low)} Hz (f_b - f_m) where the high-pass magnitude is {att:.3g} dB "
               f"(at f_m = {_fmt(fm)} Hz it would be {_atten_db(hp, fm):.3g} dB, but no line is there)")
        return _ok(att >= HALF_POWER_DB, att, HALF_POWER_DB, "dB", msg, msg + ": the beat itself is attenuated by the AC coupling, so the motion lines are too")
    att = _atten_db(hp, fm)
    msg = f"{g.kind} (CW): the motion sits at baseband, as phase modulation of a DC phasor with lines at k f_m; high-pass magnitude at f_m = {_fmt(fm)} Hz is {att:.3g} dB"
    return _ok(att >= HALF_POWER_DB, att, HALF_POWER_DB, "dB", msg, msg + ": the motion lines are suppressed (AC coupling removes the static line and slow motion)")


def _c7_stft(st, ex):
    seg = ex.get("segment_length")
    if seg is None:
        return _ne("needs the STFT segment length of the view (extra 'segment_length')")
    osc = [t for t in _targets(st) if t.motion == "oscillating"]
    if not osc:
        return _na("no oscillating target: the Doppler lines are stationary")
    lam = _lam_min_m(st)
    rate = max(2.0 * (2.0 * math.pi * t.osc_frequency_hz) ** 2 * t.osc_amplitude_m / lam for t in osc)
    q = float(_tf.quasi_stationarity_ratio(rate, float(seg) / st.record.fs_hz))
    msg = f"peak |df/dt| = {_fmt(rate)} Hz/s over a {_fmt(float(seg) / st.record.fs_hz)} s segment gives q = {_fmt(q)}"
    return _ok(q <= Q_MAX, q, Q_MAX, "1", msg, msg + ": the line is smeared inside one segment")


# ====================================================================================================== S8 conditions (ADC)
def _adc_config(st):
    a = st.adc
    return _adc.ADCConfig(a.n_bits, a.v_ref_v, a.input_range)


def _c8_nyquist(st, ex):
    if not st.adc.enabled:
        return _na("the ADC is disabled")
    fb = _fb_max_hz(st)
    if fb is None:
        return _ne("no enabled target")
    fs2 = 0.5 * st.record.fs_hz
    msg = f"nominal largest beat {_fmt(fb)} Hz; Nyquist frequency {_fmt(fs2)} Hz"
    return _ok(fb < fs2, fb, fs2, "Hz", msg, msg + ": components at or above f_s/2 fold into the band (exactly at f_s/2 a real tone's sampled amplitude depends on its phase and can vanish) "
               "and cannot be told from true low beats")


def _c8_saturation(st, ex):
    if not st.adc.enabled:
        return _na("the ADC is disabled")
    rng = ex.get("range_v")
    if rng is None:
        return _ne("needs the extremes of the analog samples at the quantizer input (extra 'range_v')")
    lo_v, hi_v = float(rng[0]), float(rng[1])
    m = _ar.saturation_margin(_adc_config(st), hi_v, lo_v)
    msg = f"extremes {_fmt(lo_v)} V ... {_fmt(hi_v)} V; headroom {m.headroom_db:.3g} dB on the {m.limiting_side} side"
    return _ok(m.no_overload_nominal, float(m.headroom_db), 0.0, "dB", msg, msg + ": samples are clipped and the quantization-noise model does not apply")


def _c8_noise_model(st, ex):
    if not st.adc.enabled:
        return _na("the ADC is disabled")
    sig = st.adc.analog_noise_sigma_v if st.adc.analog_noise_sigma_v is not None else ex.get("noise_sigma_v")
    if sig is None:
        return _ne("needs an analog noise rms at the quantizer input (declared in the ADC block or extra 'noise_sigma_v')")
    cfg = _adc_config(st)
    alpha = float(_an.alpha_ratio(float(sig), cfg))
    lim = float(_an.validity_alpha_threshold())
    msg = f"alpha = LSB / sigma = {_fmt(alpha)}; the 5 % validity threshold of the uniform-error model is {_fmt(lim)}"
    return _ok(alpha <= lim, alpha, lim, "1", msg, msg + ": the noise is too small to dither the quantizer; the error is correlated with the signal")


def _c8_sine_regime(st, ex):
    if not st.adc.enabled:
        return _na("the ADC is disabled")
    amp = ex.get("amplitude_v")
    if amp is None:
        return _ne("needs the sine amplitude of the conditional SQNR (extra 'amplitude_v')")
    if not (math.isfinite(float(amp)) and float(amp) > 0.0):       # VAL fix ui-VAL-F01: no echo at the quantizer input, the conditional SQNR is undefined (never raised into the view)
        return _ne(f"the sine amplitude at the quantizer input is {_fmt(float(amp))} V: with no echo the conditional SQNR is undefined (NOT_EVALUATED, not an error)")
    off =float(ex.get("offset_v", _ar.nominal_centre_v(_adc_config(st))))
    m = _an.sine_sqnr_model(float(amp), _adc_config(st), offset_v=off)
    msg = f"regime {m.regime}, status {m.status}, conditional SQNR {m.sqnr_db:.4g} dB"
    return _ok(m.status == "VALID" and m.regime == "no_overload", float(m.sqnr_db), None, "dB", msg, msg + ": the closed-form 6.02 N + 1.76 dB reading does not apply")


def _c8_jitter_grid(st, ex):
    a, r = st.adc, st.record
    if not (a.enabled and a.sampling_impairments_active):
        return _na("no jitter or aperture impairment is active")
    if r.oversample < 4:
        return _vio(float(r.oversample), 4.0, "1", "jitter and aperture need a dense analog record: set the oversampling factor to 4 or more (engine refusal adc.oversample)")
    t_min = float(L.min_t0_for_guard_s(st))
    return _ok(r.t0_s >= t_min, float(r.t0_s), t_min, "s", f"first sample at t0 = {_fmt(r.t0_s)} s; the guard samples need t0 >= {_fmt(t_min)} s",
               f"first sample at t0 = {_fmt(r.t0_s)} s is earlier than the guard time {_fmt(t_min)} s (engine refusal t0_s)")


def _c8_aperture(st, ex):
    a = st.adc
    if not (a.enabled and a.aperture_t_a_s > 0.0):
        return _na("no aperture time")
    fb = _fb_max_hz(st)
    if fb is None:
        return _ne("no enabled target")
    x = fb * a.aperture_t_a_s
    g = float(_ani.aperture_gain(fb, a.aperture_t_a_s))
    msg = f"f_b,max T_a = {_fmt(x)}; amplitude gain sinc = {g:.4g}"
    return _ok(x < APERTURE_NULL, x, APERTURE_NULL, "1", msg, msg + ": the aperture average reaches the first null of the sinc")


def _c8_unipolar_bias(st, ex):
    a = st.adc
    if not (a.enabled and a.input_range == "unipolar"):
        return _na("the converter is bipolar (or disabled)")
    half = 0.5 * a.v_ref_v
    return _ok(a.offset_v > 0.0, float(a.offset_v), half, "V", f"input offset {_fmt(a.offset_v)} V lifts the signal into [0, V_ref); mid-range is {_fmt(half)} V",
               "a zero-mean beat enters a unipolar converter with no DC offset: the negative half is clipped at code 0 (a bias near V_ref/2 is needed)")


def _c8_enob_reference(st, ex):
    if not st.adc.enabled:
        return _na("the ADC is disabled")
    amp = ex.get("amplitude_v")
    if amp is None:
        return _ne("needs the sine amplitude (extra 'amplitude_v')")
    a_fs = 0.5 * _adc_config(st).full_scale_v
    frac = float(amp) / a_fs
    return _ok(frac >= ENOB_AMPLITUDE_FRACTION, frac, ENOB_AMPLITUDE_FRACTION, "1", f"A / A_fs = {_fmt(frac)}",
               f"A / A_fs = {_fmt(frac)}: the SINAD form of ENOB understates the converter for a small sine; use the amplitude-independent noise-equivalent value")


# ====================================================================================================== S9 conditions (digital processing)
def _c9_route_waveform(st, ex):
    r, k = st.dsp.route, st.generator.kind
    if r == "none":
        return _na("route 'none': the record is shown without an estimator")
    ok = r in ROUTES_BY_WAVEFORM[k]
    return _ok(ok, None, None, "", f"route {r} is defined for the {k} waveform",
               f"route {r} is not defined for the {k} waveform; routes available: {', '.join(ROUTES_BY_WAVEFORM[k])}")


def _c9_range_band(st, ex):
    g = st.generator
    if g.kind not in ("sawtooth", "triangle") or st.dsp.route not in KEEP_ROUTES:
        return _na("only the chirp range routes map a beat to a range")
    if not _targets(st):
        return _ne("no enabled target")
    r_lim = float(_dr.max_range(st.record.fs_hz, g.slope_hz_per_s, iq=(st.mixer.architecture == "iq"), c=st.propagation.c_mps).range_m)
    r_t = _r_max_m(st)
    msg = f"largest target range {_fmt(r_t)} m; largest range whose beat fits the record band {_fmt(r_lim)} m"
    return _ok(r_t <= r_lim, r_t, r_lim, "m", msg, msg + ": that echo folds to a wrong range")


def _c9_doppler_unambiguous(st, ex):
    if st.dsp.route == "none" or not _targets(st):
        return _na("no estimator route or no target")
    t_s = _slow_time_s(st)
    v_lim = float(_dr.doppler_nyquist_velocity(_lam_min_m(st), t_s))
    v = _v_peak_mps(st)
    msg = f"peak speed {_fmt(v)} m/s; slow-time Nyquist speed lambda/(4 T) = {_fmt(v_lim)} m/s (T = {_fmt(t_s)} s)"
    return _ok(v < v_lim, v, v_lim, "m/s", msg, msg + ": the Doppler / phase increment wraps")


def _c9_migration(st, ex):
    g = st.generator
    if g.kind not in ("sawtooth", "triangle") or st.dsp.route not in ("range_doppler", "range_time", "fmcw_displacement"):
        return _na("only repeated chirps integrate over several repetitions")
    geo = record_geometry(st)
    n = geo["n_repetitions"]
    if not n or not _targets(st):
        return _ne("fewer than one complete repetition or no target")
    t_keep = (geo["samples_per_kept_window"] or geo["samples_per_repetition"]) / st.record.fs_hz
    cell = float(_dr.range_resolution(g.slope_hz_per_s, t_keep, st.propagation.c_mps))
    # the excursion of the range during the interval M T_rep: v M T_rep for a constant velocity; for an oscillating target the speed is NOT constant, so the excursion is bounded by the
    # smaller of (peak speed x interval) and the peak-to-peak 2 x_r (the 5.7 cells the old formula printed for a 0.36-cell oscillation was a falsehood, pedagogical blocker ped-A1c-B1)
    span = n * g.t_rep_s
    worst, what = 0.0, "static target"
    for t in _targets(st):
        if t.motion == "constant_velocity":
            exc, how = abs(t.velocity_mps) * span, f"{t.id}: |v| M T_rep"
        elif t.motion == "oscillating":
            exc, how = min(t.peak_speed_mps * span, 2.0 * t.osc_amplitude_m), f"{t.id}: min(v_peak M T_rep, 2 x_r), x_r = {_fmt(t.osc_amplitude_m)} m"
        else:
            exc, how = 0.0, ""
        if exc > worst:
            worst, what = exc, how
    ratio = float(_dr.range_migration_ratio(worst / span, n, g.t_rep_s, cell)) if worst > 0.0 else 0.0     # = worst / cell
    msg = f"{n} repetitions of {_fmt(g.t_rep_s)} s: the largest range excursion in that interval is {_fmt(worst)} m ({what}), {_fmt(ratio)} range cells of {_fmt(cell)} m"
    return _ok(ratio <= 1.0, ratio, 1.0, "cells", msg, msg + ": the target changes range bin during the interval (stop-and-hop slow-time model fails)")


def _c9_unwrap(st, ex):
    if st.dsp.route not in DISPLACEMENT_ROUTES:
        return _na("only the displacement routes unwrap a phase")
    if not _targets(st):
        return _ne("no enabled target")
    t_s = _slow_time_s(st)
    v_lim = float(_dph.max_unwrap_speed_mps(_lam_min_m(st), t_s))
    v = _v_peak_mps(st)
    msg = f"peak speed {_fmt(v)} m/s; unwrap limit lambda/(4 T_s) = {_fmt(v_lim)} m/s (T_s = {_fmt(t_s)} s)"
    return _ok(v < v_lim, v, v_lim, "m/s", msg, msg + ": the phase steps by more than pi per sample and the unwrapped displacement is wrong by whole cycles")


def _c9_observation(st, ex):
    if st.dsp.route not in DISPLACEMENT_ROUTES + ("cw_sidebands", "stft_ridge"):
        return _na("no oscillation estimator on this route")
    osc = [t for t in _targets(st) if t.motion == "oscillating"]
    if not osc:
        return _na("no oscillating target")
    t = min(osc, key=lambda x: x.osc_frequency_hz)
    if t.osc_frequency_hz <= 0.0:
        return _na("zero oscillation frequency")
    o = _dm.observation_conditions(st.record.t_obs_s, _slow_time_s(st), t.osc_frequency_hz, wavelength_m=_lam_min_m(st), amplitude_m=t.osc_amplitude_m)
    msg = f"{_fmt(o.periods)} periods of f_m = {_fmt(t.osc_frequency_hz)} Hz in the record ({o.periods_status}); frequency resolution 1/T_obs = {_fmt(o.frequency_resolution_hz)} Hz"
    return _ok(o.periods_status == "ADEQUATE", float(o.periods), float(_dm.PERIODS_RECOMMENDED), "periods", msg,
               msg + f": needs at least {_dm.PERIODS_MIN:g} periods and recommends {_dm.PERIODS_RECOMMENDED:g}")


def _c9_sfcw_distortion(st, ex):
    g = st.generator
    if g.kind != "sfcw" or st.dsp.route not in ("sfcw_profile", "sfcw_displacement"):
        return _na("only the SFCW profile has the range-Doppler distortion")
    if not _targets(st):
        return _ne("no enabled target")
    lam = _lam_f0_m(st)
    fd = abs(float(_dr.doppler_from_velocity(_v_peak_mps(st), lam)))
    ratio = fd * g.sfcw_n_steps * g.sfcw_t_step_s
    msg = f"|f_D| N T_step = {_fmt(ratio)} against the 1/4 criterion"
    return _ok(ratio < 0.25, ratio, 0.25, "1", msg, msg + ": the profile peak is shifted and defocused by the motion during the sweep")


def _c9_cfar(st, ex):
    if st.dsp.route != "range_doppler":
        return _na("CA-CFAR on the map needs the range_doppler route")
    n_t, n_g, pfa = ex.get("n_train"), ex.get("n_guard"), ex.get("pfa")
    if n_t is None or pfa is None:
        return _ne("needs the CFAR parameters (extras 'n_train', 'n_guard', 'pfa')")
    pair = (lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v, v))
    tr, gd = pair(n_t), pair(0 if n_g is None else n_g)
    n_cells = (2 * (tr[0] + gd[0]) + 1) * (2 * (tr[1] + gd[1]) + 1) - (2 * gd[0] + 1) * (2 * gd[1] + 1)
    try:
        ex_db = float(_cf.threshold_excess_db(n_cells, float(pfa)))
    except (ValueError, TypeError) as exc:
        return _vio(message=f"CA-CFAR refused: {exc}")
    msg = f"{n_cells} training cells, P_fa = {float(pfa):g}: threshold factor exceeds the known-noise factor by {ex_db:.3g} dB"
    return _ok(ex_db <= CFAR_EXCESS_DB_WARN, ex_db, CFAR_EXCESS_DB_WARN, "dB", msg, msg + ": too few training cells for a stable noise estimate")


def _c9_stft(st, ex):
    seg = ex.get("segment_length", st.dsp.stft_segment_length)
    if st.dsp.route != "stft_ridge" and "segment_length" not in ex:
        return _na("the spectrogram route is not selected")
    if seg is None:
        return _ne("needs the STFT segment length (dsp.stft_segment_length or extra 'segment_length')")
    osc = [t for t in _targets(st) if t.motion == "oscillating"]
    if not osc:
        return _na("no oscillating target: the Doppler lines are stationary")
    lam = _lam_min_m(st)
    rate = max(2.0 * (2.0 * math.pi * t.osc_frequency_hz) ** 2 * t.osc_amplitude_m / lam for t in osc)
    seg_s = float(seg) / st.record.fs_hz
    q = float(_tf.quasi_stationarity_ratio(rate, seg_s))
    msg = f"peak |df/dt| = {_fmt(rate)} Hz/s over {_fmt(seg_s)} s gives q = {_fmt(q)}"
    return _ok(q <= Q_MAX, q, Q_MAX, "1", msg, msg + ": the time-frequency line is smeared inside one segment")


def _c9_ac_motion(st, ex):
    """The scope-9 view of S7-C7: a badly wrong displacement (the amplitude estimated behind a 10 Hz high-pass of a 0.2 Hz oscillation was 5.6 mm for 3 mm) was shown CURRENT with every predicate
    satisfied (fix pass, ui-A1c-F08)."""
    if st.dsp.route not in DISPLACEMENT_ROUTES + ("cw_sidebands", "stft_ridge"):
        return _na("no oscillation estimator on this route")
    return _c7_ac_motion(st, ex)


def _c9_keep_window(st, ex):
    d, g = st.dsp, st.generator
    if g.kind not in ("sawtooth", "triangle") or d.route not in KEEP_ROUTES:
        return _na("only the repeated-chirp routes keep a window of each repetition")
    if d.keep_start_s is None or d.keep_stop_s is None:
        return _vio(message="the kept window of each repetition is not declared (engine parameters t_keep_start_s, t_keep_stop_s)")
    if not (0.0 <= d.keep_start_s < d.keep_stop_s <= g.t_rep_s):
        return _vio(message=f"the kept window [{_fmt(d.keep_start_s)}, {_fmt(d.keep_stop_s)}] s must satisfy 0 <= start < stop <= T_rep = {_fmt(g.t_rep_s)} s")
    n = record_geometry(st)["samples_per_kept_window"]
    return _ok(n >= MIN_KEPT_SAMPLES, float(n), float(MIN_KEPT_SAMPLES), "samples", f"{n} samples per kept window", f"{n} samples per kept window leave no usable range profile")


# the registry; the order is the display order
CONDITIONS = MappingProxyType({
    "S7": (
        Condition("S7-C1", "S7", "filter design accepted", "the family / order / ripple / corner combination is designable by if_filter.design",
                  ("if_chain.enabled", "if_chain.lpf_family", "if_chain.lpf_order", "if_chain.lpf_fc_hz", "if_chain.lpf_ripple_db", "if_chain.hpf_enabled", "if_chain.hpf_family",
                   "if_chain.hpf_order", "if_chain.hpf_fc_hz"), "hard", "EXACT",
                  "A refused design is not shown: the engine names the offending parameter and the plots stay disabled.", _c7_design),
        Condition("S7-C2", "S7", "pass band exists", "f_c,HP < f_c,LP", ("if_chain.hpf_enabled", "if_chain.hpf_fc_hz", "if_chain.lpf_fc_hz"), "advisory", "EXACT",
                  "With the high-pass corner at or above the low-pass corner the cascade attenuates every frequency.", _c7_hp_below_lp),
        Condition("S7-C3", "S7", "beat inside the pass band", "f_b,max <= f_c,LP (f_b,max = |2 S R_max / c| + |f_D|max)",
                  ("if_chain.lpf_fc_hz", "generator.*", "targets", "record.*", "propagation.c_mps"), "advisory", "DERIVED",
                  "Beats above the corner are attenuated by the filter slope and shifted in phase; a far target can disappear on purpose (experiment) or by mistake.", _c7_beat_in_band),
        Condition("S7-C4", "S7", "start-up transient shorter than the record", "t_1%(slowest section) <= T_obs",
                  ("if_chain.*", "record.fs_hz", "record.n_samples"), "advisory", "DERIVED",
                  "The 1 % settling time of the step response is a descriptive metric of if_filter.settling; a record shorter than it is dominated by the initial state.", _c7_settle_in_record),
        Condition("S7-C5", "S7", "filter settles inside one chirp", f"t_1%(LPF) <= {SETTLE_FRACTION_OF_CHIRP:g} T_c",
                  ("if_chain.*", "generator.chirp_s", "generator.kind"), "advisory", "POLICY",
                  "At every chirp reset the beat restarts; a filter slower than a fraction of the chirp makes the quasi-static reading |H(f_b)| inaccurate.", _c7_quasi_static),
        Condition("S7-C6", "S7", "analog corner not above f_s / 2 (necessary, not sufficient)", "f_c,LP <= f_s / 2", ("if_chain.lpf_fc_hz", "record.fs_hz", "adc.enabled", "record.oversample"), "advisory", "EXACT",
                  "A corner above f_s/2 cannot be an anti-alias filter (necessary condition); a corner just below it protects little: the attenuation of the folding component is S7-C9. "
                  "Aliasing needs an analog grid between the samples: it can be demonstrated only with record oversample >= 4.", _c7_sampler_protection),
        Condition("S7-C7", "S7", "AC coupling keeps the motion lines", "CW: |H_HP(f_m)| >= -3 dB; sawtooth / triangle: |H_HP(|f_b| - f_m)| >= -3 dB; SFCW: NOT_EVALUATED (no derived rule)",
                  ("if_chain.hpf_enabled", "if_chain.hpf_family", "if_chain.hpf_order", "if_chain.hpf_fc_hz", "targets", "generator.*"), "advisory", "DERIVED",
                  "For a CW record the motion is phase modulation of a baseband DC phasor: a high-pass above the mechanical frequency removes the oscillation lines together with the static line. "
                  "For a sawtooth or triangle the same motion is phase modulation of the beat at f_b (lines at f_b +- k f_m): a corner below the beat leaves them unchanged. "
                  "For SFCW the motion rides on the stepped waveform, which repeats at the sweep rate 1/(N T_step): it is not a baseband DC phasor and the CW reading would be wrong, so the condition is NOT_EVALUATED (the engine estimate with and without the high-pass is the check).", _c7_ac_motion),
        Condition("S7-C8", "S7", "spectrogram segment is quasi-stationary", f"q = |df/dt|max T_seg^2 <= {Q_MAX:g}", ("extra:segment_length", "record.fs_hz", "targets", "generator.f0_hz"),
                  "advisory", "DERIVED", "Longer segments sharpen the frequency cell but average a moving line over its excursion.", _c7_stft),
        Condition("S7-C9", "S7", "the folding component is attenuated", f"A(f_s - f_b,max) - A(f_b,max) <= -{ALIAS_ATTENUATION_MIN_DB:g} dB (A = |H_LP| in dB)",
                  ("if_chain.*", "record.fs_hz", "record.oversample", "generator.*", "targets", "adc.enabled"), "advisory", "POLICY",
                  "The component at f_s - f_b folds onto the beat f_b (for f_b < f_s/2). How much the low-pass attenuates it relative to the beat is the real measure of anti-alias protection; "
                  "the threshold is a teaching POLICY value, never a certified bound.", _c7_alias_source),
    ),
    "S8": (
        Condition("S8-C1", "S8", "sampling rate above twice the beat", "f_b,max < f_s / 2", ("record.fs_hz", "generator.*", "targets", "adc.enabled"), "hard", "EXACT",
                  "A beat above f_s/2 appears at a wrong frequency (folding); the digital estimators cannot undo it. At exactly f_s/2 a real tone is the boundary of the sampling theorem: its sampled "
                  "amplitude depends on the phase (it can be zero), so equality is not accepted.", _c8_nyquist),
        Condition("S8-C2", "S8", "no saturation", "v_min >= (c_min - 1/2) LSB and v_max < (c_max + 1/2) LSB", ("adc.n_bits", "adc.v_ref_v", "adc.input_range", "extra:range_v"),
                  "hard", "EXACT", "Clipped samples have an error larger than LSB/2 and the quantization-noise model, the SQNR and the spectra of this scope no longer apply.", _c8_saturation),
        Condition("S8-C3", "S8", "analog noise dithers the quantizer", "alpha = LSB / sigma <= alpha_5%", ("adc.n_bits", "adc.v_ref_v", "adc.analog_noise_sigma_v", "extra:noise_sigma_v"),
                  "advisory", "DERIVED", "Below the threshold the uniform, uncorrelated error model holds within 5 %; above it the error is correlated with the input.", _c8_noise_model),
        Condition("S8-C4", "S8", "conditional SQNR regime", "sine amplitude spans many LSB and stays inside the range", ("adc.*", "extra:amplitude_v", "extra:offset_v"),
                  "advisory", "DERIVED", "The closed-form SQNR is a conditional model: valid, out of validity, or overloaded.", _c8_sine_regime),
        Condition("S8-C5", "S8", "dense grid for jitter and aperture", "oversample >= 4 and t0 >= guard time", ("adc.jitter_sigma_s", "adc.aperture_t_a_s", "record.oversample", "record.t0_s"),
                  "hard", "EXACT", "Sampling-instant impairments need the analog waveform between the nominal samples; the engine refuses a coarser or earlier grid.", _c8_jitter_grid),
        Condition("S8-C6", "S8", "aperture below its first null", "f_b,max T_a < 1", ("adc.aperture_t_a_s", "targets", "generator.*"), "advisory", "EXACT",
                  "The aperture average multiplies each tone by sinc(f T_a); at f T_a = 1 the tone is removed.", _c8_aperture),
        Condition("S8-C7", "S8", "unipolar range needs a bias", "offset_v > 0 for a zero-mean input", ("adc.input_range", "adc.offset_v", "adc.v_ref_v"), "advisory", "EXACT",
                  "A unipolar converter has no code for negative voltages: a zero-mean beat is clipped at code 0 unless a DC bias lifts it.", _c8_unipolar_bias),
        Condition("S8-C8", "S8", "ENOB reference amplitude", f"A / A_fs >= {ENOB_AMPLITUDE_FRACTION:g}", ("adc.*", "extra:amplitude_v"), "advisory", "POLICY",
                  "ENOB from SINAD is a full-scale statement; for a small sine use the amplitude-independent noise-equivalent value.", _c8_enob_reference),
    ),
    "S9": (
        Condition("S9-C1", "S9", "route defined for the waveform", "route in ROUTES_BY_WAVEFORM[kind]", ("dsp.route", "generator.kind"), "hard", "EXACT",
                  "CW has no range, sawtooth and triangle have a slope, SFCW has a plan: an unsupported pair produces no range map and no velocity estimate.", _c9_route_waveform),
        Condition("S9-C2", "S9", "range inside the beat band", "R_max <= c f_s / (4 |S|) (I/Q; the same number for a real channel)", ("record.fs_hz", "generator.*", "targets", "mixer.architecture"),
                  "hard", "EXACT", "A beat outside the representable band folds to a wrong range.", _c9_range_band),
        Condition("S9-C3", "S9", "Doppler unambiguous", "|v|max < lambda / (4 T_slow)", ("generator.*", "targets", "record.fs_hz", "dsp.route"), "hard", "EXACT",
                  "The slow-time phase advances by more than pi per sample: the velocity is known only modulo lambda/(2 T_slow).", _c9_doppler_unambiguous),
        Condition("S9-C4", "S9", "no range migration", "range excursion over M T_rep <= range cell (|v| M T_rep; oscillating target: min(v_peak M T_rep, 2 x_r))",
                  ("generator.*", "targets", "record.*", "dsp.keep_start_s", "dsp.keep_stop_s"), "advisory", "DERIVED",
                  "A target that leaves its range cell during the coherent interval is smeared in the map and the single-bin phase is no longer a single scatterer. "
                  "An oscillating target never travels farther than its peak-to-peak 2 x_r, however long the interval.", _c9_migration),
        Condition("S9-C5", "S9", "phase unwrap condition", "|dR/dt|max T_s < lambda / 4", ("generator.*", "targets", "record.fs_hz", "dsp.route"), "hard", "EXACT",
                  "More than pi of phase per sample cannot be unwrapped from the data alone: the displacement is wrong by whole cycles and nothing flags it.", _c9_unwrap),
        Condition("S9-C6", "S9", "enough periods observed", f"T_obs f_m >= {_dm.PERIODS_RECOMMENDED:g} (minimum {_dm.PERIODS_MIN:g})", ("record.fs_hz", "record.n_samples", "targets", "dsp.route"),
                  "advisory", "POLICY", "The frequency resolution is 1/T_obs; a fit of frequency and amplitude needs several periods.", _c9_observation),
        Condition("S9-C7", "S9", "SFCW sweep short enough for the motion", "|f_D| N T_step < 1/4", ("generator.*", "targets", "dsp.route"), "advisory", "DERIVED",
                  "A moving target during the sweep gives a shifted and defocused profile peak.", _c9_sfcw_distortion),
        Condition("S9-C8", "S9", "CA-CFAR training cells", f"threshold excess over the known-noise factor <= {CFAR_EXCESS_DB_WARN:g} dB", ("dsp.route", "extra:n_train", "extra:n_guard", "extra:pfa"),
                  "advisory", "POLICY", "With few training cells the noise level is poorly estimated and the threshold is raised to keep the false-alarm rate.", _c9_cfar),
        Condition("S9-C9", "S9", "spectrogram segment is quasi-stationary", f"q = |df/dt|max T_seg^2 <= {Q_MAX:g}", ("dsp.stft_segment_length", "extra:segment_length", "targets", "record.fs_hz"),
                  "advisory", "DERIVED", "A longer segment gives a finer frequency cell and a smeared line.", _c9_stft),
        Condition("S9-C10", "S9", "kept window declared and inside the repetition", f"0 <= start < stop <= T_rep and at least {MIN_KEPT_SAMPLES} samples", ("dsp.keep_start_s", "dsp.keep_stop_s", "generator.*", "record.fs_hz"),
                  "hard", "EXACT", "The repeated-chirp routes analyse only this window of each repetition (the flyback and the filter start-up are left out, never interpolated).", _c9_keep_window),
        Condition("S9-C11", "S9", "AC coupling keeps the motion lines", "CW: |H_HP(f_m)| >= -3 dB; sawtooth / triangle: |H_HP(|f_b| - f_m)| >= -3 dB; SFCW: NOT_EVALUATED (no derived rule)",
                  ("if_chain.hpf_enabled", "if_chain.hpf_fc_hz", "if_chain.hpf_order", "if_chain.hpf_family", "targets", "generator.*", "dsp.route"), "advisory", "DERIVED",
                  "Upstream of the digital processing, a high-pass above the mechanical frequency suppresses the oscillation lines of a CW record and the displacement amplitude / frequency are then wrong "
                  "without any other flag; a sawtooth or triangle carries the motion on the beat and is not affected by a low corner; an SFCW record carries it on the stepped waveform (NOT_EVALUATED here).", _c9_ac_motion),
    ),
})


def conditions(scope_id: str) -> tuple:
    """The validity predicates of a scope ('S7' | 'S8' | 'S9')."""
    try:
        return CONDITIONS[scope_id]
    except KeyError:
        raise L.LabRefusal("scope_id", f"unknown scope {scope_id!r} (known: {tuple(CONDITIONS)})") from None


def evaluate_conditions(scope_id: str, state, extras=None) -> tuple:
    """Evaluate every validity predicate of the scope for `state` (a lab_core.LabState). Never raises for a legal state: a missing extra is NOT_EVALUATED with the reason."""
    if not isinstance(state, L.LabState):
        raise L.LabRefusal("state", f"must be a LabState, got {type(state).__name__}")
    return tuple(c.evaluate(state, extras) for c in conditions(scope_id))


def conditions_html(results) -> str:
    """A small table of evaluated conditions (id, status, message); escaped text only."""
    colour = {"SATISFIED": "#1b7f3b", "VIOLATED": "#b3261e", "NOT_APPLICABLE": "#6b6b6b", "NOT_EVALUATED": "#8a5a00"}
    rows = "".join(f"<tr><td>{html.escape(r.cid)}</td><td>{html.escape(r.name)}</td><td style='color:{colour[r.status]}'><b>{html.escape(r.status)}</b></td>"
                   f"<td>{html.escape(r.severity)}</td><td>{html.escape(r.message)}</td></tr>" for r in results)
    return f"<table class='lab-conditions'><tr><th>id</th><th>condition</th><th>status</th><th>severity</th><th>value</th></tr>{rows}</table>"


# ====================================================================================================== H1 (G-01 display part): the engine's far-field flag in scopes 8 / 9
# The learner-facing meaning of lab_chain's B8 / B9 indicator `out_of_domain_unmasked_n` (the engine's Stage 4.1 `out_of_domain_any`, left unmasked by the no-IF route). Paraphrased,
# no claim beyond the model: the samples are computed by the accepted engine; only the far-field MODEL they rest on is used outside its stated domain. Nothing is masked or refused.
OUT_OF_DOMAIN_EXPLANATION = (
    "What this flag means: the antenna patterns and the point-target echo of the simulator are far-field models, stated only from R >= max(2 d^2 / lambda, 10 lambda) of the "
    "declared apertures on. Here a target is closer than that (near field). The simulator still computes the echo, the ADC codes and the estimates, but they rest on a model used "
    "outside its domain: read them as an exercise on the model, not as what a real radar would measure there. Nothing is masked or refused here. With the IF chain enabled the "
    "engine masks these instants instead: for a chirp they stay in the ADC record as an explicit 0 V placeholder (never interpolated, never the echo) and the run warns "
    "that the kept DSP window must not contain them; a CW / SFCW run with masked instants is refused.")


def out_of_domain_warning(n: int, n_total=None, block: str = "B8") -> str:
    """The plot warning of scopes 8 / 9 for `n` engine-flagged out-of-domain dense analog instants that reached `block` unmasked (`n_total`: the size of the dense record, or None)."""
    where = "the ADC" if block == "B8" else "the digital processing"
    of = f" of {int(n_total)}" if n_total else ""
    return (f"OUT OF THE MODEL'S DOMAIN (near field; engine indicator out_of_domain_any): {int(n)}{of} dense analog instants are flagged by the engine as outside the far-field "
            f"domain of the declared apertures and reach {where} unmasked on the no-IF route; this plot is computed from them (shown for study only, not certified).")


# ====================================================================================================== SCOPE 7 - IF filters (block B7)
S7_PLOTS = ("s7_response", "s7_waveform", "s7_spectrum", "s7_beat", "s7_spectrogram", "s7_iq", "s7_phase_delay", "s7_impulse_step")
S7_PRIMARY = ("s7_response", "s7_waveform", "s7_spectrum", "s7_beat", "s7_spectrogram", "s7_iq")

_S7_EQUATIONS = (
    Equation("Chain transfer", r"H_{\mathrm{chain}}(s)=G\,H_{\mathrm{HP}}(s)\,H_{\mathrm{LP}}(s),\qquad |H|_{\mathrm{dB}}=20\log_{10}G+|H_{\mathrm{HP}}|_{\mathrm{dB}}+|H_{\mathrm{LP}}|_{\mathrm{dB}}",
             "Optional high-pass (AC coupling), amplifier gain G and low-pass in series, no loading between sections (project assumption). Cascade magnitudes add in dB. "
             "With N further low-pass sections identical to the LPF (control 'post low-pass sections', if_cascade.IFChain.post) the low-pass factor appears N + 1 times: "
             "its dB magnitude, phase and group delay are multiplied by N + 1."),
    Equation("Butterworth and RC magnitude", r"|H_{\mathrm{LP}}(j\omega)|^{2}=\frac{1}{1+(\omega/\omega_c)^{2n}},\qquad \omega_c=2\pi f_c",
             "n = 1 is the RC filter. The corner f_c is the -3.01 dB point; the fall far above the corner is 6n dB per octave."),
    Equation("Chebyshev I magnitude", r"|H_{\mathrm{LP}}(j\omega)|^{2}=\frac{1}{1+\varepsilon^{2}T_n^{2}(\omega/\omega_c)},\quad \varepsilon=\sqrt{10^{r/10}-1}",
             "T_n is the Chebyshev polynomial; r is the pass-band ripple in dB. Here f_c is the edge of the ripple band, where the magnitude is -r dB, not the -3 dB point."),
    Equation("Bessel-Thomson transfer", r"H(s)=\frac{\theta_n(0)}{\theta_n(s/\omega_0)},\qquad \theta_n(s)=\sum_{k=0}^{n}\frac{(2n-k)!}{2^{\,n-k}\,k!\,(n-k)!}\,s^{k}",
             "Reverse Bessel polynomial: the group delay is as flat as possible near 0. The laboratory normalisation puts the -3 dB point at f_c ('mag'); with omega_0 = omega_c the delay at 0 is 1/omega_c ('delay')."),
    Equation("High-pass from low-pass", r"H_{\mathrm{HP}}(s)=H_{\mathrm{LP}}\!\left(\frac{\omega_c^{2}}{s}\right)\;\Rightarrow\;|H_{\mathrm{HP}}(f)|=|H_{\mathrm{LP}}(f_c^{2}/f)|",
             "Same corner and the same family parameters; n zeros appear at the origin, so the DC gain is zero."),
    Equation("Tone through the chain; group delay", r"y(t)=|H(f)|\,A\cos\!\big(2\pi f t+\varphi+\angle H(f)\big),\qquad z_{\mathrm{out}}=H(f_b)\,z_{\mathrm{in}},\quad H(-f)=\overline{H(f)},\qquad \tau_g=-\frac{d\Phi}{d\omega}",
             "Steady state of a real linear time-invariant chain. I and Q go through the same chain, so the rotation sense of the I/Q phasor is preserved."),
    Equation("Beat frequency of a target", r"f_b=-S\,\tau+f_D,\qquad \tau=\frac{2R}{c},\quad f_D=-\frac{2v}{\lambda}",
             "Project signs: v > 0 receding, I/Q line at +f_b, a real channel shows |f_b|. The filter does not change f_b; it changes the amplitude and the phase of the line."),
    Equation("First-order step response and settling", r"s(t)=1-e^{-\omega_c t},\qquad t_{\delta}=\frac{\ln(1/\delta)}{\omega_c}\;\;(\delta=0.01:\;t_{1\%}=\frac{0.733}{f_c})",
             "The 1 % settling time is the last instant the step response is farther than 1 % from its final value (a descriptive metric)."),
    Equation("White-noise bandwidth", r"B_n=\frac{\int_0^{\infty}|H(f)|^{2}\,df}{\max|H|^{2}},\qquad B_n^{\mathrm{Butterworth}}=f_c\,\frac{\pi/(2n)}{\sin\!\big(\pi/(2n)\big)}",
             "One-sided noise bandwidth; the two-sided value used for complex noise is 2 B_n (project convention). n = 1 gives (pi/2) f_c."),
    Equation("Aliasing by the sampler", r"f_a=\left|\,f-f_s\,\mathrm{round}(f/f_s)\,\right|\in[0,f_s/2]",
             "Samples of a tone at f and at f_a are identical: an analog component above f_s/2 appears at f_a."),
    Equation("Digital filter after the sampler", r"y[k]=\sum_{i=0}^{N_b}b_i\,x[k-i]-\sum_{i=1}^{N_a}a_i\,y[k-i],\qquad \Omega=2\pi f/f_s",
             "A function of the sample sequence only: it cannot separate a true low frequency from an alias. Reference equation: no control or plot of this laboratory applies a digital filter "
             "(the demonstration is notebook NB-C2 F5.3, if_aaf.digital_filter / aliasing_demo)."),
    Equation("Spectrogram cell and quasi-stationarity", r"T_{\mathrm{seg}}=\frac{L}{f_s},\qquad \Delta f\sim\frac{1}{T_{\mathrm{seg}}},\qquad q=\left|\dot f\right|T_{\mathrm{seg}}^{2}\le 0.5",
             "L samples per segment. Zero padding refines the plotted grid, not the cell. q measures how many frequency cells a line crosses during one segment."),
)

_S7_DERIVATIONS = (
    Derivation("Steady-state tone through a real linear filter",
               r"Step 1. Write the real input as $x(t)=\mathrm{Re}\{Ae^{j(\omega t+\varphi)}\}$. Step 2. A complex exponential is an eigenfunction of a linear time-invariant system: "
               r"$e^{j\omega t}\to H(j\omega)e^{j\omega t}$ with $H(j\omega)=\int h(t)e^{-j\omega t}dt$. Step 3. Because $h(t)$ is real, $H(-j\omega)=\overline{H(j\omega)}$, so the real output is "
               r"$y(t)=|H|A\cos(\omega t+\varphi+\angle H)$. Step 4. For the I/Q phasor $z=Ae^{j(\omega_b t+\varphi)}$, with $\omega_b$ of either sign, both channels use the same $h$, so $z_{out}=H(j\omega_b)z$: "
               r"the sign of $\omega_b$ (the rotation sense) is kept and the phase shift $\angle H(j\omega_b)$ is odd in $\omega_b$. Step 5. A pure delay $\tau$ has $\angle H=-\omega\tau$, so the slope of the phase defines the group delay $\tau_g=-d\Phi/d\omega$."),
    Derivation("Low-pass to high-pass transformation",
               r"Step 1. Take a low-pass prototype $H_{LP}(s)$ with corner $\omega_c$. Step 2. Replace $s$ by $\omega_c^2/s$. Step 3. On the imaginary axis $s=j\omega$ the argument becomes $-j\omega_c^2/\omega$; because the "
               r"magnitude of a real filter is even, $|H(-j\Omega)|=|H(j\Omega)|$, hence $|H_{HP}(f)|=|H_{LP}(f_c^2/f)|$. Step 4. The corner maps to itself ($f=f_c\to f_c$), each pole $p_k$ moves to $\omega_c^2/p_k$ and n zeros appear at the origin, "
               r"so the DC gain is zero and the gain at very high frequency equals the low-pass DC gain."),
    Derivation("Group delay at DC of a Butterworth filter",
               r"Step 1. The poles are $p_k=\omega_c e^{j\theta_k}$ with $\theta_k=\pi/2+(2k-1)\pi/(2n)$, $k=1,\dots,n$. Step 2. For a filter with poles only, $\tau_g(\omega)=\sum_k\frac{-\mathrm{Re}\,p_k}{(\omega-\mathrm{Im}\,p_k)^2+(\mathrm{Re}\,p_k)^2}$. "
               r"Step 3. At $\omega=0$ each term is $-\mathrm{Re}\,p_k/|p_k|^2=-\cos\theta_k/\omega_c=\sin\!\big((2k-1)\pi/2n\big)/\omega_c$. Step 4. The sum of those sines over $k=1\dots n$ is $1/\sin(\pi/2n)$, so "
               r"$\tau_g(0)=1/\big(\omega_c\sin(\pi/2n)\big)$: $1/\omega_c$ for n = 1 and $\sqrt2/\omega_c$ for n = 2."),
    Derivation("First-order step response and settling time",
               r"Step 1. $H(s)=\omega_c/(s+\omega_c)$, hence $h(t)=\omega_c e^{-\omega_c t}$ for $t\ge0$. Step 2. The step response is the integral of $h$: $s(t)=1-e^{-\omega_c t}$, which reaches 63.2 % at $t=1/\omega_c$. "
               r"Step 3. The error is $e^{-\omega_c t}$; it falls to a fraction $\delta$ at $t_\delta=\ln(1/\delta)/\omega_c$. Step 4. For $\delta=0.01$ this is $4.605/\omega_c=0.733/f_c$, "
               r"so a 1 % settling needs about 4.6 time constants (not three)."),
    Derivation("White-noise bandwidth of the first-order and Butterworth low-pass",
               r"Step 1. $B_n=\int_0^\infty|H|^2df$ with $\max|H|=1$. Step 2. First order: $\int_0^\infty df/(1+(f/f_c)^2)=f_c\,\pi/2$. Step 3. Butterworth: substitute $x=f/f_c$; the integral "
               r"$\int_0^\infty dx/(1+x^{2n})=\frac{\pi/2n}{\sin(\pi/2n)}$ (beta-function identity), so $B_n=f_c\frac{\pi/2n}{\sin(\pi/2n)}$, which tends to $f_c$ as the order grows: a steep filter has a noise "
               r"bandwidth close to its corner, a first-order filter 57 % wider."),
    Derivation("Aliasing: why a digital filter cannot undo it",
               r"Step 1. The samples of a tone are $x[k]=\cos(2\pi fk/f_s+\theta)$. Step 2. For any integer m, $\cos(2\pi(f-mf_s)k/f_s+\theta)=\cos(2\pi fk/f_s+\theta-2\pi mk)=x[k]$. "
               r"Step 3. Therefore f and $f-mf_s$ give the same samples, and by the evenness of the cosine so does $|f-mf_s|$; choosing m = round$(f/f_s)$ gives the alias $f_a\in[0,f_s/2]$. Step 4. A digital filter "
               r"sees only the samples, so it treats $f_a$ as a true low frequency; only an analog filter before the sampler can attenuate $f$."),
    Derivation("Chebyshev I ripple parameter and the meaning of the corner",
               r"Step 1. Inside the band $|x|\le1$ the polynomial satisfies $T_n^2\in[0,1]$, so $|H|^2$ varies between $1/(1+\varepsilon^2)$ and 1. Step 2. The ripple in dB is $r=10\log_{10}(1+\varepsilon^2)$, "
               r"hence $\varepsilon=\sqrt{10^{r/10}-1}$. Step 3. At $x=1$, $T_n(1)=1$ and $|H|_{dB}=-r$: the stated corner is the ripple edge. For even order the DC gain is the lower ripple level $-r$ dB, for odd order it is 0 dB."),
)

_S7_UNITS = (
    UnitRow(r"f_b", "beat frequency of a target (signed for I/Q)", "Hz"), UnitRow(r"S", "sweep slope B / T_c", "Hz/s"), UnitRow(r"\tau", "round-trip delay 2R/c", "s"),
    UnitRow(r"f_D", "Doppler frequency, -2v/lambda", "Hz"), UnitRow(r"f_c", "filter corner (-3 dB; ripple edge for Chebyshev I)", "Hz"), UnitRow(r"n", "filter order (1 ... 10)", "1"),
    UnitRow(r"r", "Chebyshev I pass-band ripple (0 < r <= 20)", "dB"), UnitRow(r"G", "amplifier voltage gain", "1 (V/V)"), UnitRow(r"H(f)", "complex transfer function", "1 (voltage ratio)"),
    UnitRow(r"\Phi", "phase of H, continuous branch", "rad"), UnitRow(r"\tau_g", "group delay -dPhi/domega", "s"), UnitRow(r"B_n", "one-sided white-noise bandwidth", "Hz"),
    UnitRow(r"t_{1\%}", "1 % settling time of the step response", "s"), UnitRow(r"f_s", "sampling frequency of the ADC", "Hz"), UnitRow(r"L", "samples per spectrogram segment", "1"),
    UnitRow(r"q", "quasi-stationarity ratio |df/dt| T_seg^2", "1"),
)

_S7_PLOTS = (
    PlotText("s7_response", "Filter frequency response",
             question="How much does each section of the IF chain, and the chain as a whole, change the amplitude of a beat tone at a given frequency, and where do the beats of my targets fall on that curve?",
             axes_units="x: frequency in Hz on a logarithmic axis (SI hertz in the data, engineering prefixes in the labels). y: magnitude 20 log10|H(f)| in dB re 1 (voltage ratio): one trace per section "
                        "(low-pass, high-pass) and one for the whole chain including the amplifier gain. Vertical markers: the corner frequencies, the beat frequencies of the enabled targets and f_s/2 when the ADC is on.",
             amplitude_color="0 dB: the tone keeps its amplitude. -3.01 dB: voltage ratio 0.707 (half power). A positive level is amplifier gain. Colour only identifies the trace (the legend names it); there is no colour scale.",
             method="Exact steady-state transfer function of the designed filters (if_filter.response, a log-pole sum that stays accurate for very large attenuation) and of the cascade (if_cascade.chain_response). "
                    "Assumptions: ideal linear time-invariant analog sections, no loading between them, no component tolerance, the gain is a pure voltage gain.",
             patterns=("A low-pass is flat below its corner and falls by about 6 n dB per octave far above it (n = order). Butterworth is monotonic; Chebyshev I ripples inside the band and falls faster for the same order; "
                       "Bessel falls more slowly near the corner but keeps the delay flat; RC is first order. A high-pass mirrors the shape around its corner, and low-pass plus high-pass form a band-pass whose edges are the two corners.",
                       "Try: raise the order at a fixed corner and compare the attenuation at the beat of the farthest target; move the corner below a beat and see that line leave the pass band.",
                       "Post low-pass sections (topology): with N sections identical to the LPF after it, the low-pass part of the 'chain total' curve is N + 1 times the low-pass section in dB at every "
                       "frequency, so it falls N + 1 times as steeply; for a family whose corner is the -3.01 dB point (RC, Butterworth, Bessel) the -3.01 dB corner of the whole chain moves below f_c. "
                       "The derived row 'topology' names the evaluated sections."),
             artifacts="The corner of a Chebyshev I filter is the ripple edge, not the -3 dB point; a Bessel filter is normalised to -3 dB at its corner; an even-order Chebyshev I has DC gain below 1 equal to the ripple. "
                       "A dB axis makes irrelevant attenuations (-100 dB) look important, and the logarithmic axis cannot show 0 Hz. "
                       "This curve is the ANALOG response: the sampled IF output is the response to the first-order hold of the mixer nodes, so its amplitude at the beat can lie a few percent below |H(f_b)| "
                       "(a factor of about sinc^2(f_b / f_grid); the plot warning gives the number, and oversampling of 4 or more reduces it).",
             conclusions="Valid: the amplitude change of a steady tone at each frequency for this ideal chain, and which beats are inside the pass band. Unsupported: that a physical laboratory filter has this response "
                         "(its family, order and cutoff are UNKNOWN), and any statement about transients, noise or non-stationary beats (use the waveform and spectrogram plots)."),
    PlotText("s7_waveform", "Input and output waveform",
             question="What does the ADC see after the chain: which parts of the signal are attenuated, delayed or distorted, and how long does the start-up transient last?",
             axes_units="x: time in s (the shared time axis of the record). y: voltage in V of the I and Q channels (or the single real channel), before the chain (dashed) and after it (solid). With the chain disabled the two coincide.",
             amplitude_color="Voltage in volts, read directly: the amplitude of a beat tone is its peak value. The amplifier gain multiplies the output. Colours separate I and Q; line style separates input and output.",
             method="Input: the mixer output of the E5 result. Output: the exact first-order-hold propagation of that input through the chain (ext_if.propagate, built on if_iq.propagate_chain) from a stated initial "
                    "state ('rest' or 'periodic'). The chain is linear, so a noise realization adds linearly. Assumptions: ideal linear time-invariant chain; the chain adds no shift to the time axis, its delay appears inside the waveform.",
             patterns=("A steady tone keeps its shape, is scaled by |H(f_b)| and is delayed by about the group delay. From a rest start the output grows over the settling time. At every chirp reset of a sawtooth the beat "
                       "restarts and the filter output shows a new transient. A high-pass removes the static component and slow drift; with a low-pass only, the static line stays.",
                       "Try: put the cutoff below the beat frequency and watch the amplitude fall; lower the order and watch the transient shorten."),
             artifacts="The first part of the record shows the filter learning its initial state, not the scene; the laboratory masks such samples, it never interpolates them. A plotted waveform shows only the grid points; "
                       "with noise included it is signal plus one seeded noise realization. The output amplitude of a tone can sit a few percent below |H(f_b)| times the input (first-order hold of the mixer nodes: "
                       "a factor of about sinc^2(f_b / f_grid), given in the plot warning; oversampling of 4 or more reduces it).",
             conclusions="Valid: the amplitude, delay and transient of the specified chain for this scene. Unsupported: any claim about laboratory hardware; the output for an oscillating target on a swept waveform is "
                         "DERIVED_CONDITIONAL (explicit opt-in) and carries no certified error bound; a filtered noise realization has no bound."),
    PlotText("s7_spectrum", "Input and output spectrum",
             question="Which spectral lines does the chain keep, remove or reduce, and by how many dB does each line change?",
             axes_units="x: frequency in Hz (two-sided for I/Q, one-sided for a real channel). y: amplitude spectrum in dB re 1 V of the input and the output records on the same axes. The frequency cell is 1/T_obs; "
                       "the spacing of the plotted points is f_s/N_fft.",
             amplitude_color="A tone centred in a bin reads 20 log10 of its peak amplitude (amplitude normalisation, window gain compensated). The vertical gap between input and output at one frequency is the chain magnitude there.",
             method="Windowed FFT of the input and output analog samples with the selected window (ext_if.signal_spectra on the signal-only view, built on dsp_spectrum.amplitude_spectrum and dsp_window). "
                    "The start-up segment of the output is excluded so that the spectrum describes the steady state. Assumption: the signal is stationary inside the analysed window.",
             patterns=("A tone at f_b appears at the same frequency with its amplitude scaled by |H(f_b)|: the filter itself creates no frequency (apart from its start-up transient), so every line of the output was already in the input and a new line would be an alias or a nonlinearity. "
                       "A high-pass lowers the line at 0 Hz; the low-pass lowers the lines above its corner and the noise floor with them.",
                       "Try: place a weak target beyond the cutoff and watch its line sink toward the floor."),
             artifacts="Leakage: a tone between bins spreads over its neighbours, the window sets the sidelobe level and an off-bin tone reads low (scalloping). Two lines closer than 1/T_obs merge, and zero padding does not separate them. "
                       "A transient left in the analysed window appears as broadband content.",
             conclusions="Valid: relative changes of the lines and the pass-band behaviour of this ideal chain. Unsupported: amplitudes of lines closer than the resolution cell; statements about the noise level from one realization; "
                         "the spectrum after digitization (scope 8)."),
    PlotText("s7_beat", "Beat frequency versus time: theory and estimate",
             question="Does the frequency estimated from the filtered signal agree with the beat that the scene theoretically produces for each target, and what does the filter change in that agreement?",
             axes_units="x: time in s. y: frequency in Hz. Lines: the THEORETICAL beat of each target (f_b = -S tau + f_D; signed for I/Q, magnitude for a real channel) computed from the scene description. "
                       "Markers: the frequency ESTIMATED from the filtered signal (windowed tone fit).",
             amplitude_color="Only frequency is plotted. Line style separates theory (line) from estimate (markers); colour identifies the target. A window in which the estimator is not evaluated leaves a gap: a gap is a result, not a missing point.",
             method="Theory: ext_if.theoretical_beats (per-target arrays of the E5 result; a separate object, never given to an estimator). Estimate: ext_if.estimate_beat on the signal-only view of the analog samples after the chain "
                    "(no scene, no trajectory, no ground truth), by the Stage 8 tone fit. Comparison: ext_if.compare_beat, made after the estimate. Assumption: one tone per fitted component inside the window.",
             patterns=("A static target on a sawtooth gives a constant line; a velocity shifts it by f_D; a triangle shows different up and down values; an oscillating target adds a Doppler term that follows -2 v(t)/lambda, "
                       "a sinusoid at the mechanical frequency (which is not the Doppler frequency). Several targets give several lines: the plot never reduces a scene to one instantaneous frequency.",
                       "The filter leaves the frequency of a stationary tone unchanged and only changes its amplitude and phase, so the estimate stays on the theory line unless the line is weak, overlapped or inside a transient. "
                       "The estimate is ONE least-squares tone over the longest unmasked window, which may include the retrace of a sawtooth: compare it with the settled nominal beat (derived row 'beat_difference_settled_bins'); "
                       "the engine's unweighted window mean of the theory includes the retrace samples and overstates the gap. With several targets the single line is the strongest one: only the nearest target is compared."),
             artifacts="The estimate has its own variance (finite window, noise) and a bias inside transients; fitting the wrong number of tones is wrong without a warning; lines closer than the window resolution can make the "
                       "estimator lock onto one of them or between them; a real channel shows only |f_b|, so a negative beat reads as its mirror.",
             conclusions="Valid: agreement or disagreement between the theory and the estimate from the filtered record, for the declared window and number of tones. Unsupported: reading the theory line as a measurement, "
                         "one frequency for a multi-target scene, and treating an estimate as the truth."),
    PlotText("s7_spectrogram", "Time-frequency spectrogram of the filtered signal",
             question="How do the frequencies in the filtered signal evolve with time, and when do two lines overlap in time and frequency?",
             axes_units="x: time in s (segment centres). y: frequency in Hz. Colour: level of the windowed spectrum in dB (the colour bar names the quantity and the unit). Overlaid lines: the theoretical beats, for comparison only.",
             amplitude_color="Brighter means a stronger windowed spectrum in that time-frequency cell, in dB. The colour range is the strongest cell minus a stated dynamic range; cells below it share the floor colour.",
             method="Short-time Fourier transform of the filtered record (dsp_tf.stft / dsp_tf.spectrogram, data of ext_if.tf_data): segments of L samples, hop H, the selected window, zero padding to N_fft. Time cell T_seg = L/f_s, "
                    "frequency cell about f_s/L (times the window main-lobe factor). Assumption: a line is quasi-stationary inside a segment, q = |df/dt| T_seg^2 at most about 0.5.",
             patterns=("A static beat is a horizontal line; a sawtooth reset shows as a short vertical streak (the chain transient). An oscillating target draws a sinusoidal line at the mechanical frequency, "
                       "whose peak Doppler deviation is 2 (2 pi f_m x_r)/lambda (the peak-to-peak excursion drawn on the plot is twice that). A longer segment narrows the lines and smears the motion; a shorter one follows the motion and widens the lines.",
                       "Try: halve the segment length and watch the excursion of the sinusoid become visible while the lines widen."),
             artifacts="Sidelobes make faint ghost lines; overlapping segments make neighbouring columns correlated; the record edges have fewer overlapping segments; zero padding makes the image smoother but not sharper.",
             conclusions="Valid: the time-frequency structure of the filtered signal at the chosen resolution. Unsupported: separating components closer than the frequency cell, the precise frequency of a line while q exceeds its limit, "
                         "and any phase information (the display is a magnitude)."),
    PlotText("s7_iq", "I/Q trajectory before and after the chain",
             question="How does the I/Q trajectory change when the signal crosses the chain, and are the rotation sense and the balance of I and Q preserved?",
             axes_units="x: I in V; y: Q in V, with EQUAL scales on both axes so that a circle is drawn as a circle. One trace before the chain and one after.",
             amplitude_color="Each point is the complex sample z = I + jQ: distance from the origin is the amplitude, angle is the phase. Colour identifies the trace (legend); no colour scale.",
             method="I and Q are filtered by the same real chain. For one tone z_out = H(f_b) z_in with H(-f) = conj H(f): the circle is scaled by |H| and rotated by the phase of H, the sign of f_b (rotation sense) is kept. "
                    "Applicable only to an I/Q mixer: a real channel has no trajectory.",
             patterns=("One tone: a circle whose radius is the amplitude. Static line plus tone: a circle displaced from the origin by the static line; a high-pass moves its centre back to the origin. "
                       "Two tones: epicycles. The start-up transient draws a spiral from the origin.",
                       "Try: enable the high-pass and watch the centre of the circle move to the origin; lower the low-pass corner below the beat and watch the circle shrink."),
             artifacts="An ellipse, or a circle with a displaced centre, can also come from I/Q imbalance and DC offsets of the mixer (scope 6), not from the filter. The chain here uses identical filters in I and Q, so it cannot create "
                       "an imbalance by itself. Long records overprint many turns.",
             conclusions="Valid: amplitude change, phase shift and preserved rotation sense of each tone through the chain. Unsupported: telling mixer imbalance from the effect of the filter without the spectrum, "
                         "and any conclusion for a real channel."),
    PlotText("s7_phase_delay", "Phase response and group delay",
             question="How much phase shift and time delay does the chain impose, and is the delay the same for all frequencies of interest?",
             axes_units="x: frequency in Hz (logarithmic), shared by both panels. y, top panel: phase of H in rad, a continuous branch that is never wrapped. y, bottom panel: group delay tau_g = -dPhi/domega in s.",
             amplitude_color="Phase in radians relative to the input; group delay in seconds, positive meaning that the output lags the input. No colour scale.",
             method="if_filter.response and if_cascade.chain_response: the phase by the anchored log-pole sum, the group delay as the exact sum of the pole and zero terms. Assumption: ideal linear time-invariant sections. "
                    "The group delay is the delay of the envelope of a narrow-band signal; the phase delay -Phi/omega is a different quantity.",
             patterns=("For order 2 and above a Butterworth group delay rises toward its corner and peaks near it (for order 1, the RC filter, it is largest at DC and only falls), Chebyshev I peaks more sharply, Bessel stays flat up to about its corner. A high-pass has its largest delay below its corner. "
                       "At low frequency an n-th order Butterworth delays by 1/(omega_c sin(pi/2n)). A flat delay keeps the shape of a multi-line signal; a varying delay smears a beat whose frequency sweeps across the filter."),
             artifacts="A high-pass has undefined phase and delay at exactly 0 Hz; the continuous phase branch can differ from the principal value by whole turns; the delay of a chain is the sum of the delays of its sections.",
             conclusions="Valid: the delay of narrow-band components for this ideal chain. Unsupported: one delay value for a broadband or fast-chirping signal, and the delay of real hardware."),
    PlotText("s7_impulse_step", "Impulse response and step response",
             question="How long does the chain remember an input, and how does it respond to a sudden change?",
             axes_units="x: time in s, shared by both panels. y, top panel: impulse response h(t) in 1/s (a high-pass has an additional Dirac term of weight D, drawn as a marker, not as a finite value). y, bottom panel: step response in units of the step height.",
             amplitude_color="The area under h(t) equals H(0), the DC gain. For the step response 1 is the input level; values above the final value are overshoot, values below zero are undershoot.",
             method="Closed-form residue expansion h_sp(t) = sum r_k exp(p_k t) of the designed filters (ext_if.impulse_response, if_filter.step_response); the realization of the cascade is if_cascade.combined_state_space. Assumption: ideal linear "
                    "time-invariant chain, initial state at rest.",
             patterns=("RC: one exponential (63 % at one time constant, 1 % settling after 4.6). Butterworth of order 2 overshoots by 4.3 %; higher orders and Chebyshev I ring longer; Bessel has almost no overshoot. "
                       "A high-pass step starts at the high-frequency gain and decays to zero: this is how AC coupling removes a constant level, and why a record needs time after power-up."),
             artifacts="The settling times are descriptive (last violation of a band) and are never used as warm-up masks; the Dirac term of a high-pass cannot be drawn as a finite curve; a very long tail is cut at the end of the plotted window.",
             conclusions="Valid: time constants, overshoot and settling of this ideal chain. Unsupported: deriving warm-up or transient-mask durations from these descriptive values, and the transient of real hardware."),
)

_S7_CORRESPONDENCE = (
    Correspondence("NB-C2_if_filtering", "F1.1 Magnitude across families", ("if_filter.design", "if_filter.response", "if_cascade.IFChain", "if_cascade.chain_response")),
    Correspondence("NB-C2_if_filtering", "F1.2 Group delay", ("if_filter.response",)),
    Correspondence("NB-C2_if_filtering", "F1.3 Step response and settling", ("if_filter.step_response", "if_filter.settling", "ext_if.impulse_response")),
    Correspondence("NB-C2_if_filtering", "F1.4 Noise bandwidth", ("if_filter.noise_bandwidth",)),
    Correspondence("NB-C2_if_filtering", "F2.1 A low-pass on the mixer output", ("if_iq.propagate_chain", "ext_if.propagate")),
    Correspondence("NB-C2_if_filtering", "F2.2 Memory horizon", ("if_filter.settling",)),
    Correspondence("NB-C2_if_filtering", "F2.3 What happens at a chirp reset", ("ext_if.propagate",)),
    Correspondence("NB-C2_if_filtering", "F2.4 What the cutoff choice costs", ("if_filter.response", "if_filter.noise_bandwidth")),
    Correspondence("NB-C2_if_filtering", "F3.2 Triangle up and down beats after the filter", ("ext_if.theoretical_beats", "ext_if.estimate_beat", "ext_if.compare_beat")),
    Correspondence("NB-C2_if_filtering", "F3.4 CW respiration-like baseband", ("if_motion.cw_harmonic_prediction", "ext_if.oscillation_lines", "ext_if.signal_spectra")),
    Correspondence("NB-C2_if_filtering", "F5.1 Alias attenuation of a beyond-range echo", ("if_aaf.alias_frequency", "if_aaf.alias_table", "if_aaf.fb_max")),
    Correspondence("NB-C2_if_filtering", "F5.3 Ideal-sampler demonstration", ("if_aaf.digital_filter", "if_aaf.aliasing_demo", "if_aaf.ideal_sample")),
    Correspondence("NB-D_dsp_processing", "F2.3 Resolution is 1 / T_obs", ("dsp_tf.stft", "dsp_tf.spectrogram", "dsp_tf.quasi_stationarity_ratio", "ext_if.tf_data")),
    Correspondence("build_ext/E6/IMPLEMENTATION_NOTES.md", "E6 reuse map: impulse responses, propagation, signal-only views, theoretical beats", ("ext_if.signal_spectra", "ext_if.tf_data", "ext_chain.IFSpec")),
)

_S7_INTERPRETATION = (
    "Chain on / off: with the chain off the ADC receives the mixer output unchanged; switching it on adds the gain and the filter responses to everything downstream (scope 8 and scope 9 update and the previous results are marked stale).",
    "Family at the same corner and order: Butterworth is the flattest monotonic choice; Chebyshev I falls fastest but ripples in the band and rings; Bessel keeps the delay flat and overshoots least but attenuates least near the corner; RC is the gentlest (6 dB per octave).",
    "Order: every order adds about 6 dB per octave of attenuation above the corner and lengthens the transient; the ADC sees less out-of-band content but a longer start-up.",
    "Corner (low-pass): lowering it below a beat frequency attenuates that target by the filter slope (about 6 n dB per octave far above the corner; a first-order filter at twice its corner is only about -7 dB), so the line sinks in the range profile downstream; "
    "raising it above f_s/2 weakens the anti-alias protection (the component that folds onto a beat is then barely attenuated); the settling time scales as 1/f_c.",
    "Gain: scales the signal and the noise of the later stages; it moves the signal toward the ADC full scale (too much: saturation in scope 8; too little: quantization noise dominates).",
    "High-pass (AC coupling) on: the static line (DC) and slow baseband content are removed. For a CW record the motion is phase modulation of a baseband phasor, so a corner above the mechanical frequency (the laboratory-class 0.2 Hz case; the scaled scene oscillates at 2 Hz) "
    "suppresses the motion lines too; the DC-coupled CW displacement route is refused for an AC chain and the sideband route is the supported one. For a sawtooth or triangle the motion is phase modulation of the beat at f_b "
    "(lines at f_b +- k f_m): a corner far below the beat leaves it untouched (condition S7-C7 compares the corner with f_b - f_m). For SFCW the motion rides on the stepped waveform repeated at the sweep rate, "
    "not on a DC phasor: the CW rule does not apply, S7-C7 is NOT_EVALUATED and the way to know is to run the chain with and without the high-pass.",
    "Chebyshev ripple: more ripple gives a steeper skirt for the same order but a larger in-band amplitude error and more ringing.",
    "Post low-pass sections (the IF topology control, 0 to 3): each adds one more copy of the designed low-pass in series after it (if_cascade.IFChain.post). The response, the phase, the group delay, "
    "the propagated waveform, its error bound and the impulse / step window include every section; the steady attenuation at a beat is N + 1 times the single-section value in dB, the transient lasts longer. "
    "Only sections identical to the LPF are offered; different post filters and an HPF-only chain are not laboratory controls.",
    "Initial state: 'rest' shows the physical start-up; 'periodic' is honest only for an exactly periodic input.",
    "When the theoretical and the estimated beat disagree, check first the conditions S7-C3 and S7-C4 (beat above the corner, record shorter than the settling time), then overlap of lines and the chirp resets.",
    "IF filter, analog anti-alias filter and digital filter are different things: the IF chain shapes the analog beat band, the analog anti-alias filter is the part of the chain that must act before the sampler, a digital filter acts on samples after the ADC and cannot remove an alias.",
)

_S7_ASSUMPTIONS = (
    "Ideal linear time-invariant analog sections (RC, Butterworth, Chebyshev I, Bessel-Thomson; order 1 to 10), cascaded without loading between them (project assumption).",
    "The chain acts on the mixer output; I and Q use identical filters.",
    "Point targets, one carrier, a radar at rest; every filter, gain and noise value is an EXAMPLE; the laboratory filter (family, order, cutoff) is UNKNOWN.",
    "The propagated output is the exact first-order-hold map of the sampled input; its error bound is DERIVED for static and constant-velocity scenes, DERIVED_CONDITIONAL for an oscillating target, and absent (NOT_CERTIFIED) for filtered noise.",
    "The estimators of this scope read only the filtered analog samples (signal-only view); the theoretical beats are drawn next to them and are never fed to an estimator.",
)

_S7_LIMITATIONS = (
    "No component tolerance, op-amp bandwidth, saturation, loading or parasitic coupling; the chain is linear.",
    "No mismatched I and Q filters in this laboratory (the notebook NB-C2 F3.5 studies that case).",
    "Topology: the chain is [high-pass] -> amplifier -> low-pass -> N x post low-pass, with the N post sections IDENTICAL to the low-pass (N = 0 ... 3); post sections of another design and a chain "
    "without a low-pass are supported by the engine (if_cascade.IFChain) but are not laboratory controls.",
    "The Bessel-Thomson filter is offered with the -3 dB ('mag') normalisation only; the delay-normalised form of if_filter.design (bessel_norm = 'delay') is not a laboratory control. No digital filter is applied after the sampler (NB-C2 F5.3).",
    "The amplifier noise density e_n enters only the noise BUDGET row (rms at the chain output through if_noise.output_variance, a MODEL): the noisy view filters the E4 mixer noise realization and does NOT contain an e_n realization.",
    "The DERIVED output bound of the propagator is known only at run time; a run is REFUSED when it exceeds the declared tolerance (R-IF-BOUND-TOLERANCE); a large tolerance is not a promise that a run succeeds.",
    "An oscillating target on a swept or stepped waveform through the chain is DERIVED_CONDITIONAL and needs the explicit opt-in; the filtered noise has no bound.",
    "Settling times are descriptive metrics, not warm-up masks; the estimators exclude the start-up segment instead of interpolating it.",
    "Clutter is DEFERRED and not implemented (REFUSED by name). Everything is SYNTHETIC.",
)

_S7_REFERENCES = (
    Reference("Jankiraman, M.", "FMCW Radar Design", "Artech House, 2018", "PDF 160 (printed 141)", "States that the IF filters of the receiver also serve as the anti-aliasing filters ahead of the converters."),
    Reference("Jankiraman, M.", "FMCW Radar Design", "Artech House, 2018, Appendix C", "PDF 401-404 (printed 382-385)",
              "Gives a rule of thumb for the anti-alias bandwidth and the settling time. The worked example contains an arithmetic slip and mixes one-sided and two-sided bandwidths, so the project uses exact responses instead."),
    Reference("Jankiraman, M.", "FMCW Radar Design", "Artech House, 2018", "PDF 341", "Prefers a group delay that is constant across the sweep, because a varying delay smears the beat of the stretch processor."),
    Reference("Richards, M. A.", "Fundamentals of Radar Signal Processing, 2nd ed.", "McGraw-Hill, section 4.6.5 (footnote on group delay)", "PDF 281", "Defines the group delay of the stretch filter as minus the derivative of its phase."),
    Reference("Boric-Lubecke, O. et al.", "Doppler Radar Physiological Sensing", "Wiley, section 5.2.1", "PDF 127 (printed 113)", "Shows the first-order natural response of a high-pass and the settling of a very low corner, consistent with the closed form derived here."),
    Reference("Project record", "6.1 filter primitives preregistration (D6.1-1 to D6.1-5)", "docs/reviews/6.1_filter_primitives_preregistration.md", "section 2",
              "Pole formulas of the Butterworth, Chebyshev I and Bessel-Thomson filters are standard results with no local textbook source; they were verified numerically against scipy.signal."),
)

SCOPE_7 = validate_scope_text(ScopeText(
    scope_id="S7", block="B7", title="Scope 7: IF filters",
    objective=("Learn what the analog IF chain between the mixer and the ADC does to the beat signal: each beat tone is attenuated, phase-shifted and delayed according to its frequency, "
               "an AC-coupling high-pass removes the static line, and the chain is the last place where out-of-band content and noise can be reduced before sampling folds them into the band "
               "(that last point can be SEEN only with a dense analog grid: set the record oversample to 4 or more; at oversample = 1 the chain acts on samples already at the ADC rate)."),
    question=("For the beat tones of my targets, how much amplitude, phase and delay do the chosen family, order and corner impose, and when does that distort what the digital processing needs?"),
    equations=_S7_EQUATIONS, derivations=_S7_DERIVATIONS, units=_S7_UNITS, assumptions=_S7_ASSUMPTIONS,
    validity=tuple(c.text() for c in CONDITIONS["S7"]), correspondence=_S7_CORRESPONDENCE, interpretation=_S7_INTERPRETATION, limitations=_S7_LIMITATIONS,
    references=_S7_REFERENCES, plots=_S7_PLOTS))


# ====================================================================================================== SCOPE 8 - ADC (block B8)
S8_PLOTS = ("s8_sampling", "s8_quantized", "s8_spectra", "s8_error", "s8_transfer")
S8_PRIMARY = ("s8_sampling", "s8_quantized", "s8_spectra", "s8_error")

# the synthetic educational examples of the brief: a 10-bit converter with a 5 V or a 1.1 V reference (unipolar 0 ... V_ref); NOT laboratory measurements
S8_EXAMPLES = MappingProxyType({
    "10 bit, 5 V reference, unipolar": MappingProxyType({"n_bits": 10, "v_ref_v": 5.0, "input_range": "unipolar"}),
    "10 bit, 1.1 V reference, unipolar": MappingProxyType({"n_bits": 10, "v_ref_v": 1.1, "input_range": "unipolar"}),
})

_S8_EQUATIONS = (
    Equation("Sampling instants and Nyquist frequency", r"t_k=t_0+\frac{k}{f_s},\quad T_s=\frac1{f_s},\quad f_N=\frac{f_s}{2},\qquad f_s\gt 2f_{b,\max}",
             "The sample period T_s and the Nyquist frequency f_N follow from the sampling rate; the condition on the right (strict: at exactly f_s/2 a real tone's sampled amplitude depends on its phase and can be zero) "
             "guarantees only that the deterministic beats are not folded."),
    Equation("Aliasing by the sampler", r"f_a=\left|\,f-f_s\,\mathrm{round}(f/f_s)\,\right|\in[0,f_s/2]",
             "A component at f above f_s/2 is indistinguishable from one at f_a; this happens at the sampler, before quantization."),
    Equation("Full scale, LSB and code range", r"\mathrm{FS}=2V_{\mathrm{ref}}\ (\text{bipolar}),\quad \mathrm{FS}=V_{\mathrm{ref}}\ (\text{unipolar}),\qquad \Delta=\frac{\mathrm{FS}}{2^{N}},\qquad N_{\mathrm{codes}}=2^{N}",
             "Codes: two's complement -2^(N-1) ... 2^(N-1)-1 (bipolar) or straight binary 0 ... 2^N-1 (unipolar). The LSB is Delta."),
    Equation("Quantizer", r"c=\mathrm{clip}\!\left(\left\lfloor \frac{v}{\Delta}+\frac12\right\rfloor,\,c_{\min},\,c_{\max}\right),\quad v_q=c\,\Delta,\quad e=v_q-v,\quad |e|\le\frac{\Delta}{2}\ \text{inside}\ \big[(c_{\min}-\tfrac12)\Delta,\,(c_{\max}+\tfrac12)\Delta\big)",
             "Mid-tread rounding with ties up, then saturation. v is the QUANTIZER INPUT, that is the ideal sample after the declared gain error and DC offset (a DC bias is not part of the quantization error). "
             "Outside the no-overload range the sample is clipped and the error is larger than Delta/2."),
    Equation("Quantization noise power and floor", r"P_q=\frac{\Delta^{2}}{12},\qquad S_q=\frac{P_q}{f_s/2}=\frac{\Delta^{2}}{6f_s}\ \ \mathrm{V^{2}/Hz}\ (\text{one-sided})",
             "MODEL: the error is uniform on [-Delta/2, Delta/2], uncorrelated from sample to sample and independent of the signal. It holds for a busy, non-commensurate signal spanning many LSB."),
    Equation("SQNR of a sine", r"\mathrm{SQNR}=10\log_{10}\frac{A^{2}/2}{\Delta^{2}/12},\qquad \mathrm{SQNR}_{\mathrm{FS}}=10\log_{10}\!\big(1.5\cdot 4^{N}\big)=6.0206\,N+1.7609\ \mathrm{dB}",
             "Conditional on the model of the row above; A is the peak amplitude, a full-scale sine has A = FS/2. Under saturation or for a tiny sine the formula does not apply."),
    Equation("Effective number of bits", r"\mathrm{ENOB}=\frac{\mathrm{SINAD}_{\mathrm{dB}}-1.76}{6.02},\qquad \mathrm{ENOB}_{\mathrm{noise}}=\log_2\frac{\mathrm{FS}}{\sqrt{12\,P_n}}",
             "A synthetic conditional characterization of the simulated impairments, never a hardware property. The first form is a full-scale statement; the second does not depend on the amplitude."),
    Equation("Range use and headroom", r"u=\frac{v_{\max}-v_{\min}}{\mathrm{FS}},\qquad \mathrm{headroom}=\min\!\Big(20\log_{10}\frac{U}{v_{\max}},\ 20\log_{10}\frac{|L|}{|v_{\min}|}\Big)",
             "U and L are the upper and lower no-overload limits; v_max and v_min are the extremes of the QUANTIZER INPUT (after the gain error and DC offset: the converter clips what it receives, so a biased "
             "unipolar beat is judged at V_ref/2 + the beat, not at the beat alone). Positive headroom in dB: no saturation; zero or negative: clipping."),
    Equation("Clock jitter and aperture", r"\mathrm{SNR}_{j}=-20\log_{10}\!\big(2\pi f\sigma_t\big),\qquad g_a(f)=\frac{\sin(\pi f T_a)}{\pi f T_a}",
             "First-order jitter-limited SNR of a full-amplitude tone (valid for 2 pi f sigma_t much smaller than 1) and the amplitude gain of a boxcar aperture of width T_a. Both grow worse with frequency."),
    Equation("Gain, offset and dither", r"v'=(1+\varepsilon)\,v+v_{\mathrm{os}},\qquad v''=v'+d_k",
             "Gain error epsilon and input offset v_os act before the quantizer (offset added after the gain); the dither d_k is added before the transfer curve and, if subtractive, removed from the reconstructed level."),
)

_S8_DERIVATIONS = (
    Derivation("Quantization noise power Delta squared over twelve",
               r"Step 1. Inside the no-overload range the error $e=v_q-v$ lies in $[-\Delta/2,\Delta/2]$. Step 2. Model it as uniformly distributed with density $1/\Delta$. Step 3. Its mean is 0 and its power is "
               r"$\int_{-\Delta/2}^{\Delta/2}e^2\,\frac{de}{\Delta}=\frac{1}{\Delta}\cdot\frac{2(\Delta/2)^3}{3}=\frac{\Delta^2}{12}$. Step 4. The rms is $\Delta/\sqrt{12}=0.289\,\Delta$. "
               r"Step 5. If this power is spread uniformly over $[0,f_s/2]$ the one-sided density is $\Delta^2/(6f_s)$."),
    Derivation("SQNR of a full-scale sine",
               r"Step 1. A full-scale bipolar sine has $A=\mathrm{FS}/2=2^{N-1}\Delta$, so $P_s=A^2/2=2^{2N-3}\Delta^2$. Step 2. Dividing by $P_q=\Delta^2/12$ gives $\mathrm{SQNR}=12\cdot2^{2N-3}=1.5\cdot4^N$. "
               r"Step 3. In dB: $10\log_{10}1.5+20N\log_{10}2=1.7609+6.0206\,N$. Step 4. Each extra bit therefore adds 6.02 dB. The bipolar quantizer clips the top half LSB of such a sine, which the formula ignores."),
    Derivation("LSB, codes and the synthetic 10-bit examples",
               r"Step 1. $\Delta=\mathrm{FS}/2^N$ with $2^{10}=1024$ codes. Step 2. Unipolar, $V_{ref}=5$ V: $\mathrm{FS}=5$ V and $\Delta=5/1024=4.883$ mV. Step 3. Unipolar, $V_{ref}=1.1$ V: $\Delta=1.1/1024=1.074$ mV, "
               r"4.55 times finer, but the converter clips above 1.1 V. Step 4. The same N and $V_{ref}=5$ V bipolar would have $\mathrm{FS}=10$ V and $\Delta=9.766$ mV. Step 5. For a full-scale sine the ideal SQNR is 61.97 dB at 10 bits. "
               r"These are synthetic educational examples, not laboratory measurements."),
    Derivation("Jitter-limited SNR",
               r"Step 1. A tone $x=A\cos(2\pi ft)$ sampled at $t_k+\delta_k$ with a small zero-mean jitter $\delta_k$ (rms $\sigma_t$) has error $e_k\approx\delta_k\,x'(t_k)$. Step 2. The mean square of $x'$ is $A^2(2\pi f)^2/2$, "
               r"so $P_e=A^2(2\pi f)^2\sigma_t^2/2$. Step 3. With $P_s=A^2/2$ the ratio is $1/(2\pi f\sigma_t)^2$, that is $\mathrm{SNR}=-20\log_{10}(2\pi f\sigma_t)$. Step 4. The exact Gaussian result "
               r"$A^2\big(1-e^{-(2\pi f\sigma_t)^2/2}\big)$ reduces to the first-order one when $2\pi f\sigma_t\ll1$."),
    Derivation("Aperture average of a tone",
               r"Step 1. The sample is the mean of the signal over a window of width $T_a$ centred at $t$: $\frac1{T_a}\int_{-T_a/2}^{T_a/2}A\cos(2\pi f(t+s))\,ds$. Step 2. Integrating gives "
               r"$A\cos(2\pi ft)\,\frac{\sin(\pi fT_a)}{\pi fT_a}$. Step 3. The factor is the sinc of $fT_a$: 1 at 0, $2/\pi$ at $fT_a=1/2$, and 0 at $fT_a=1$. Step 4. A trailing window adds a delay $T_a/2$."),
    Derivation("ENOB from the SINAD of a sine",
               r"Step 1. For an ideal N-bit converter and a full-scale sine $\mathrm{SINAD}=6.0206\,N+1.7609$ dB. Step 2. Invert it for a measured SINAD: $N_{\mathrm{eff}}=(\mathrm{SINAD}-1.7609)/6.0206$. "
               r"Step 3. For an ideal converter this returns N. Step 4. The amplitude-independent form $\log_2\!\big(\mathrm{FS}/\sqrt{12P_n}\big)$ is the number of bits of an ideal converter of the same full scale whose $\Delta_{\mathrm{eff}}^2/12$ equals the measured noise power; "
               r"it equals the first form for a full-scale sine."),
    Derivation("When the uniform-error model fails",
               r"Step 1. The error is a deterministic function of the input: $e=v_q(v)-v$ is a periodic sawtooth in $v$ with period $\Delta$. Step 2. If the input is constant, the error is constant (a bias) and its power is not $\Delta^2/12$. "
               r"Step 3. If the input is a sine whose frequency is a simple fraction of $f_s$, the sampled phases repeat, the error repeats and its spectrum is a few lines (harmonics) instead of a flat floor. "
               r"Step 4. If the input spans less than a few LSB, the staircase takes few values and the error follows the signal. The model needs a busy signal, non-commensurate with the sampling, spanning many LSB."),
    Derivation("A zero-mean beat into a unipolar converter",
               r"Step 1. A unipolar converter has codes $0\dots2^N-1$ and no code for a negative voltage. Step 2. A zero-mean beat $A\cos(\omega t)$ is negative half of the time; those samples are clipped to code 0. "
               r"Step 3. Adding a DC bias $v_{os}$ moves the signal to $v_{os}+A\cos(\omega t)$; it uses the range without clipping if $A\le v_{os}$ and $v_{os}+A<V_{ref}$, so the best bias is near $V_{ref}/2$ and $A<V_{ref}/2$. "
               r"Step 4. The bias is a DC term: it appears as a line at 0 Hz in the spectrum and it is what a following AC coupling would remove."),
)

_S8_UNITS = (
    UnitRow(r"f_s", "sampling frequency", "Hz"), UnitRow(r"T_s", "sample period 1/f_s", "s"), UnitRow(r"f_N", "Nyquist frequency f_s/2", "Hz"), UnitRow(r"N", "resolution (bits)", "1"),
    UnitRow(r"V_{ref}", "reference voltage", "V"), UnitRow(r"\mathrm{FS}", "full-scale range", "V"), UnitRow(r"\Delta", "LSB, voltage step", "V"), UnitRow(r"c", "output code", "1 (integer)"),
    UnitRow(r"v_q", "quantized level c Delta", "V"), UnitRow(r"e", "quantization error v_q - v", "V"), UnitRow(r"P_q", "quantization noise power", "V^2"), UnitRow(r"A", "peak amplitude of a sine", "V"),
    UnitRow(r"\mathrm{SQNR}", "signal-to-quantization-noise ratio", "dB"), UnitRow(r"\mathrm{ENOB}", "effective number of bits", "bit"), UnitRow(r"u", "range utilisation", "1"),
    UnitRow(r"\sigma_t", "rms sampling-instant jitter", "s"), UnitRow(r"T_a", "aperture time", "s"), UnitRow(r"\varepsilon", "relative gain error", "1"), UnitRow(r"v_{os}", "input offset", "V"),
)

_S8_PLOTS = (
    PlotText("s8_sampling", "Analog waveform and sampling instants",
             question="At which instants and at which voltages does the converter capture the analog IF signal, and does the signal change slowly enough for those samples to describe it?",
             axes_units="x: time in s. y: voltage in V, with the I and the Q channel shown separately for a complex record (each has its own converter) or the single real channel. Solid line: the analog signal on the dense grid; "
                        "dots: the sampling instants t_k = t_0 + k/f_s (sample period T_s = 1/f_s). The 'converter channel' option of an I/Q receiver draws both channels, or the I or the Q converter alone "
                        "(the same B8 result, display only); a real receiver has one channel and the option is not offered.",
             amplitude_color="Voltage in volts; the dots sit on the analog curve, nothing is quantized yet. If clock jitter is on, the actual instants differ from the nominal grid and the plot states which of the two it draws.",
             method="The analog signal is the output of the E5 / E6 chain on the dense grid of ext_chain.run (the oversampling factor of the record block); the instants are t_0 + k/f_s. The sampler is an ideal point sampler by default; "
                    "aperture averaging and jitter are the supported nonidealities (adc_nonideal). Assumptions: memoryless sampler, no track-and-hold droop, no input bandwidth limit.",
             patterns=("With at least two samples per period of the fastest component the dots outline it. With fewer, the dots fall on a slower sinusoid, the alias, that was never in the analog signal "
                       "(this is visible only with a dense analog grid, record oversample >= 4: at oversample = 1 the 'analog' curve IS the samples and the alias is drawn as if it were the signal). "
                       "A sawtooth reset is a discontinuity that a sample can fall on either side of. With a DC offset or gain error the 'quantizer input' dots show what the converter really receives; "
                       "the no-overload limits apply to those dots, not to the analog curve.",
                       "Try: set the record oversample to 4, then lower f_s until the dots trace a slower wave; raise it and the samples become a dense copy of the curve."),
             artifacts="A line joining the dots suggests the signal between samples is straight, which is false; the dots do not show what happens between them. With an aperture the values are window averages and sit off the curve; "
                       "with jitter they are off in time. The dense analog grid is itself a numerical discretization.",
             conclusions="Valid: when, and at what voltage, the converter captures the signal for this configuration. Unsupported: any statement about components above f_s/2 from the dots alone, hold-circuit effects, and the sampler of the laboratory ADC (UNKNOWN)."),
    PlotText("s8_quantized", "Sampled and quantized waveform",
             question="How does the finite set of voltage levels change the samples, and how many levels does my signal use?",
             axes_units="x: time in s (or sample index). y: voltage in V, with the integer codes on a second axis. Dots: the samples before quantization; steps: the quantized levels v_q = c Delta. "
                        "Horizontal guide lines: the no-overload limits (c_min - 1/2) Delta and (c_max + 1/2) Delta.",
             amplitude_color="Voltage in volts. The vertical gap between a dot and its level is the quantization error. A level that is flat across many samples means the signal moved by less than one LSB there; clipped samples sit on the first or the last level.",
             method="adc.quantize: mid-tread rounding c = floor(v/Delta + 1/2) with ties up, saturation to the code range, two's complement for a bipolar range, straight binary for a unipolar range, applied to each channel separately; "
                    "gain / offset, aperture, jitter and dither through adc_nonideal.convert when selected. Assumption: ideal uniform static quantizer; no INL or DNL in this laboratory.",
             patterns=("A 10-bit converter with a 5 V unipolar reference has Delta = 4.88 mV, so a 1 V peak-to-peak beat spans about 200 levels and the staircase is invisible at normal zoom; with the 1.1 V reference Delta = 1.07 mV and the "
                       "same beat clips above 1.1 V. With few bits or a small signal the staircase is obvious and the reconstructed wave is visibly distorted. A zero-mean beat into a unipolar converter loses its negative half unless a DC bias is added.",
                       "Try: drop the resolution to 4 bits and watch the staircase; add an offset of V_ref/2 to a unipolar range."),
             artifacts="The staircase look depends on the horizontal zoom; joining the quantized samples by lines hides that they are values at instants. A bipolar range is asymmetric by one LSB (the most positive level is V_ref - Delta).",
             conclusions="Valid: the resolution, the codes produced and where the converter clips for this configuration. Unsupported: that the laboratory converter has this resolution, range or coding (UNKNOWN), "
                         "and statistics of the converter from one realization."),
    PlotText("s8_spectra", "Spectra before and after digitization",
             question="What does digitization add to or remove from the spectrum of the beat signal: where do the quantization floor and the aliases appear?",
             axes_units="x: frequency in Hz, within [0, f_s/2] for a real channel or (-f_s/2, f_s/2] for I/Q. y: amplitude spectrum in dB re 1 V of the analog samples at the converter instants (before) and of the quantized samples (after) "
                       "with the same window and normalisation; optionally the dense-grid analog spectrum up to the dense Nyquist frequency, which shows what will fold.",
             amplitude_color="dB re 1 V: a bin-centred tone reads 20 log10 of its peak amplitude. The flat floor of the 'after' trace is quantization noise; a reference line shows the model floor (Delta^2/12 spread over f_s/2, scaled by the bin width and the window noise bandwidth).",
             method="dsp_spectrum.amplitude_spectrum of the two sample sequences with the selected window; the model floor from dsp_spectrum.quantization_noise_psd_model and dsp_window noise bandwidth. Assumption: the error is uniform, white and uncorrelated with the signal (a MODEL).",
             patterns=("Beat lines keep their frequency and height after quantization; the floor rises to the quantization noise and drops by 6.02 dB per extra bit. A component above f_s/2 appears at its alias in both traces (the folding happens at the sampler, before quantization). "
                       "A signal whose period divides the record exactly concentrates the error in harmonics instead of a flat floor, so the model floor does not apply. "
                       "The dense-grid analog spectrum (what will fold) exists only for record oversample >= 4; a DC offset appears as the 0 Hz line of the quantizer input and of the levels, never of the error PSD.",
                       "Try: remove two bits and watch the floor rise by about 12 dB."),
             artifacts="A single periodogram scatters by several dB from bin to bin (statistics, not structure); window leakage can hide the quantization floor; the flat-floor assumption fails for a tiny signal, a constant, a commensurate sine "
                       "and under saturation (broadband distortion). With ONE channel of an I/Q receiver selected, the spectrum is that of a real sequence: it is even in f, drawn one-sided, "
                       "and cannot tell +f_b from -f_b (the I + jQ spectrum of 'both' can).",
             conclusions="Valid: where the lines and the floor lie, and how the floor moves with bits and range when the model conditions hold. Unsupported: an SQNR taken from a spectrum that violates the model, "
                         "and the floor as a hardware measurement."),
    PlotText("s8_error", "Quantization error versus time",
             question="How large is the error that quantization adds to each sample, and does it behave like random noise bounded by half an LSB?",
             axes_units="x: time in s. y: error e = v_q - v' in V, where v' is the QUANTIZER INPUT (the ideal sample after the declared gain error / DC offset); horizontal lines at +-Delta/2. "
                        "With a gain error, DC offset, dither or jitter active a second panel shows the TOTAL deviation level - ideal sample, so the offset is visible without being called quantization error.",
             amplitude_color="Voltage difference between the level and the sample the converter received: positive when the level lies above the input. An error outside +-Delta/2 marks a clipped sample.",
             method="From the B8 arrays of the converter (adc_nonideal.convert): error = level - quantizer input, with the model band +-Delta/2 and the model rms Delta/sqrt(12) as references; the total deviation "
                    "(level - ideal sample before the converter) is the B8 error_v. Assumptions: the error is a deterministic function of the input; describing it as uniform noise is a model.",
             patterns=("For a busy signal the error looks like a noisy sawtooth inside +-Delta/2 with rms near 0.289 Delta. For a slowly varying signal it is a clean sawtooth: the error follows the input and the noise model fails. "
                       "For a constant input it is a constant bias. Saturation shows long excursions beyond +-Delta/2."),
             artifacts="For n independent errors the mean square scatters by about 0.89 / sqrt(n) of its value and the rms by about 0.45 / sqrt(n). Even for a busy sine of a few hundred LSB the power differs from Delta^2/12 by a percent or two: that is a deterministic correction (a Bessel-function series), not noise. "
                       "Uncorrelatedness is not visible in a time plot; with analog noise before the ADC the plotted error is measured against the noisy input.",
             conclusions="Valid: the bound |e| <= Delta/2 inside the range (exact) and the rms observed for this signal. Unsupported: calling the error white or uniform when the plot shows structure, and an SQNR for other signals."),
    PlotText("s8_transfer", "Quantizer transfer curve",
             question="Which code and level does each input voltage produce, and where does the converter saturate?",
             axes_units="x: input voltage in V. y: output level in V with the code on a second axis. Dashed line: the ideal v_q = v. Marks: the limits of the no-overload range.",
             amplitude_color="The vertical distance between the staircase and the dashed line is the quantization error; the sawtooth of that distance repeats with period Delta.",
             method="The staircase of the ideal quantizer, adc.quantize evaluated on a fine voltage ramp (ideal transition levels: adc_nonideal.ideal_transitions_v); gain error and offset, when active, tilt and shift it. Assumption: static, ideal uniform steps.",
             patterns="Steps of width and height Delta centred on the line. Bipolar: from -V_ref to V_ref - Delta, with code 0 at zero volts. Unipolar: from 0 to V_ref - Delta. Beyond the limits the curve is flat (saturation). A positive gain error steepens the staircase, an offset shifts it sideways.",
             artifacts="The ramp resolution limits how sharp the step edges look; ties are resolved upward by convention, so an input exactly on a transition level takes the higher code.",
             conclusions="Valid: the coding, the range and the resolution of the ideal converter. Unsupported: INL, DNL, hysteresis or dynamic nonlinearity (not modelled), and the characteristics of a real converter."),
)

_S8_CORRESPONDENCE = (
    Correspondence("NB-C3_adc_conversion", "F1.1 The transfer function, the error sawtooth and the saturation range", ("adc.ADCConfig", "adc.quantize")),
    Correspondence("NB-C3_adc_conversion", "F1.2 Resolution, and the full-scale-sine SQNR", ("adc.full_scale_sine_sqnr_db", "adc.sine_sqnr_db", "adc.uniform_noise_power_v2", "adc.measured_sqnr_db")),
    Correspondence("NB-C3_adc_conversion", "F1.3 When the uniform-error model", ("adc_noise.sine_sqnr_model", "adc_noise.noise_model")),
    Correspondence("NB-C3_adc_conversion", "F2.1 Sampling an 860 Hz beat at five sampling rates", ("if_aaf.ideal_sample", "stage7.simulate")),
    Correspondence("NB-C3_adc_conversion", "F2.2 The folding map", ("if_aaf.alias_frequency",)),
    Correspondence("NB-C3_adc_conversion", r"F2.3 What $f_s\ge 2f_{b,\max}$ does **not** guarantee: out-of-band components and folded noise", ("adc_range.nyquist_statement", "if_aaf.noise_fold_fraction")),
    Correspondence("NB-C3_adc_conversion", "F2.4 The I/Q route", ("adc.quantize", "stage7.simulate")),
    Correspondence("NB-C3_adc_conversion", "F3.1 The noise increase", ("adc_noise.noise_increase_db", "adc_noise.alpha_ratio", "adc_noise.validity_alpha_threshold")),
    Correspondence("NB-C3_adc_conversion", "F3.3 Conditional SQNR of a sine", ("adc_noise.sine_sqnr_model",)),
    Correspondence("NB-C3_adc_conversion", "F4.1 Saturation margin", ("adc_range.saturation_margin", "adc_range.no_overload_sine_amplitude_v")),
    Correspondence("NB-C3_adc_conversion", "F4.3 Dynamic range and resolution against the number of bits", ("adc_range.dynamic_range", "adc_range.voltage_resolution_v", "adc_range.min_bits_for_step")),
    Correspondence("NB-D_dsp_processing", "F2.5 Noise in the spectrum", ("dsp_spectrum.amplitude_spectrum", "dsp_spectrum.quantization_noise_psd_model")),
    Correspondence("build_ext/E7/IMPLEMENTATION_NOTES.md", "E7 non-idealities: jitter, aperture, gain / offset, dither, ENOB",
                   ("adc_nonideal.convert", "adc_nonideal.convert_iq", "adc_nonideal.aperture_gain", "adc_nonideal.jitter_snr_db_first_order", "adc_nonideal.jitter_error_power_gaussian_v2",
                    "adc_nonideal.enob_from_sinad_db", "adc_nonideal.enob_noise_equivalent", "adc_nonideal.characterize_enob")),
)

_S8_INTERPRETATION = (
    "Sampling rate: raising it moves the Nyquist frequency up and the record duration down for the same number of samples (T_obs = N / f_s, so the frequency cell 1/T_obs widens); lowering it below twice the largest beat folds that beat to a wrong frequency in every downstream range or Doppler estimate.",
    "Sample count: changes T_obs and therefore the resolution cell 1/T_obs of every spectrum in scope 9; it does not change the quantization.",
    "Resolution (bits): each bit halves the LSB, lowers the quantization floor by 6.02 dB and adds 6.02 dB to the conditional SQNR; the beat lines do not move.",
    "Reference voltage: the full scale and the LSB scale with it; a small reference gives a fine LSB and clips large signals (the 1.1 V example clips above 1.1 V), a large one never clips but wastes resolution on a small signal.",
    "Input range: a bipolar range spans -V_ref ... V_ref - Delta with LSB 2 V_ref / 2^N; a unipolar range spans 0 ... V_ref with LSB V_ref / 2^N and needs a DC bias for a zero-mean beat.",
    "Gain error and offset: scale and shift the codes; an offset can push the signal into saturation or, for a unipolar range, lift it into the usable range. Range use, headroom, overload and the error statistics are judged on the "
    "QUANTIZER INPUT (after gain and offset); the offset is reported in the total deviation, not as quantization error. 'Apply example' sets the offset to V_ref / 2 with the bias box checked and to 0 V unchecked.",
    "Analog noise: a noise of the order of one LSB or more dithers the quantizer and makes the uniform-error model hold; a noise much smaller than an LSB leaves the error correlated with the signal.",
    "Dither: makes the error independent of the signal at the cost of noise; subtractive dither of a suitable width restores the Delta^2/12 power exactly, non-subtractive dither adds to it.",
    "Jitter and aperture: both act more on high-frequency beats (jitter error grows with f, the aperture gain falls with f T_a); they need the dense analog grid (oversampling of at least 4) and a first sample far enough from t = 0.",
    "I and Q: each channel has its own converter; the clock may be common or independent. Aliasing and saturation can affect them differently only through the impairments. "
    "Select the converter channel I or Q to inspect one converter alone (its samples, levels, codes, error and the derived rows of that channel); 'both' restores the two channels and the complex spectrum.",
    "Sliders and numeric entries: the sampling rate (logarithmic slider), the resolution in bits (integer slider 1 ... 16) and the reference voltage (logarithmic slider) each have a slider AND a numeric "
    "entry. They are two widgets of ONE field (same unit, same legal range, synchronised): drag the slider to explore, type in the entry for a precise value (a resolution above 16 bits is typed; "
    "the slider rail then widens). A value the field refuses is refused by name on the entry and the slider returns to the state's value.",
    "Synthetic ADC examples: one click on '10 bit, 5 V (unipolar)' or '10 bit, 1.1 V (unipolar)' WRITES the converter fields n_bits, v_ref_v, input_range and the DC offset (V_ref / 2 with the "
    "bias box checked, 0 V unchecked); the sliders and entries follow. They are SYNTHETIC educational examples, not measurements of a laboratory converter (UNKNOWN).",
)

_S8_ASSUMPTIONS = (
    "Ideal uniform mid-tread quantizer with saturation, static transfer curve, memoryless sampler (no droop, no bandwidth limit).",
    "The converter configuration (resolution, reference, range, coding) is an EXAMPLE. The 10-bit examples with 5 V and 1.1 V references are synthetic and educational, not laboratory measurements; the laboratory ADC is UNKNOWN.",
    "The quantization error is described by the uniform, uncorrelated, signal-independent model only where S8-C3 and S8-C4 allow it.",
    "Jitter is white, zero-mean and independent of the signal; the aperture is a boxcar average; gain, offset and dither are constants.",
    "I and Q are two independent real converters with the same configuration.",
)

_S8_LIMITATIONS = (
    "No INL or DNL in the laboratory state, no thermal ADC noise beyond the declared analog noise, no track-and-hold droop, no reference noise, no dynamic nonlinearity, no clock phase-noise spectrum.",
    "ENOB is a synthetic conditional characterization of the simulated impairments; it is never a measured hardware property and equals N only for an ideal converter.",
    "The conditional SQNR is a model prediction: valid only for a signal that spans many LSB, is not commensurate with the sampling and does not saturate.",
    "The Nyquist condition f_s > 2 f_b,max protects only the deterministic beats; noise, feedthrough, sum-frequency content and image components can still fold.",
    "Jitter and aperture are refused on a coarse grid (oversampling below 4) and when the first sample is too early (engine refusals); clutter is DEFERRED; everything is SYNTHETIC.",
)

_S8_REFERENCES = (
    Reference("Richards, M. A.", "Fundamentals of Radar Signal Processing, 2nd ed.", "McGraw-Hill, Appendix B.2.2 (quantization)", "PDF 846-847",
              "Describes the quantized value as the step times a binary code, the code ranges, and the rounding error within half a step that is commonly modelled as uniform, uncorrelated and signal-independent."),
    Reference("Richards, M. A.", "Fundamentals of Radar Signal Processing, 2nd ed.", "McGraw-Hill, Appendix B.2.2, equations B.27 to B.31", "PDF 847-849",
              "Gives the noise increase of a white input of known power under quantization, the dynamic range of a two's complement quantizer, and the bits needed for a required input SNR. The dB form of B.32 carries an internal sign discrepancy and is not used."),
    Reference("Richards, M. A.", "Fundamentals of Radar Signal Processing, 2nd ed.", "McGraw-Hill, Appendix B.2.3", "PDF 850-851", "States that the effective number of bits is inferred from measured SQNR values and cites Walden (1999), which is not in the library."),
    Reference("Jankiraman, M.", "FMCW Radar Design", "Artech House, 2018, Chapter 7", "PDF 220 and 222 (printed 201 and 203)", "Explains the Nyquist theorem and the folding about half the sampling rate with an example, and that a channel filter ahead of the converter removes content of other zones; clock jitter degrades large high-frequency signals."),
    Reference("Jankiraman, M.", "FMCW Radar Design", "Artech House, 2018, Appendix B", "PDF 391, 394-395 and 397", "Uses the ideal SNR of an N-bit converter, 6.02 N + 1.76 dB, and ENOB numerically; some printed arithmetic slips are not used."),
    Reference("Jankiraman, M.", "FMCW Radar Design", "Artech House, 2018, equation 7.24", "PDF 220 (printed 201)", "Bounds the largest frequency a converter of given resolution can follow with a given aperture time (a deterministic slew bound, not the random-jitter SNR)."),
    Reference("Mahafza, B. R.", "Radar Systems Analysis and Design Using MATLAB (2022)", "section 3.9.6.3", "PDF 155 (printed 130)", "Treats the converter noise level q squared over 12 as a radar loss term, in prose."),
    Reference("Project record", "Literature status LIT_A, section 3 (E7)", "build_ext/lit_a/LITERATURE_STATUS.md", "section 3",
              "Jitter SNR, aperture sinc, gain and offset and dither were not found in the library and are derived in the project with independent oracles."),
)

SCOPE_8 = validate_scope_text(ScopeText(
    scope_id="S8", block="B8", title="Scope 8: ADC (sampling and quantization)",
    objective=("Learn what the converter does to the IF signal: sampling decides which frequencies can be told apart (f_N = f_s/2), the number of bits and the reference decide the LSB and the quantization noise floor, "
               "and the input range decides what is clipped. All numbers are synthetic educational examples."),
    question=("For my beat signal, sampling rate, resolution, reference and range, which components are folded, how much of the converter range does the signal use, how large is the quantization error, "
              "and when can the closed-form SQNR and ENOB be trusted?"),
    equations=_S8_EQUATIONS, derivations=_S8_DERIVATIONS, units=_S8_UNITS, assumptions=_S8_ASSUMPTIONS,
    validity=tuple(c.text() for c in CONDITIONS["S8"]), correspondence=_S8_CORRESPONDENCE, interpretation=_S8_INTERPRETATION, limitations=_S8_LIMITATIONS,
    references=_S8_REFERENCES, plots=_S8_PLOTS))


# ====================================================================================================== SCOPE 9 - digital processing (block B9)
S9_PLOTS = ("s9_matrix", "s9_range_profile", "s9_doppler", "s9_rd_map", "s9_range_time", "s9_position", "s9_displacement", "s9_spectrogram", "s9_motion_spectrum", "s9_cfar")
S9_PRIMARY = ("s9_matrix", "s9_range_profile", "s9_doppler", "s9_rd_map", "s9_range_time", "s9_position", "s9_displacement", "s9_spectrogram", "s9_motion_spectrum")
ALL_WAVEFORMS = ("cw", "sawtooth", "triangle", "sfcw")
CHIRPS = ("sawtooth", "triangle")


@dataclass(frozen=True)
class PlotSupport:
    """Which waveforms and routes a scope-9 plot can be produced for. `why` maps an unsupported waveform to the reason the view shows next to the disabled plot."""
    plot_id: str
    waveforms: tuple
    routes: tuple
    why: object = field(compare=False)


_WHY_CW_NO_RANGE = "a CW record has no frequency sweep: its beat is not proportional to range, so there is no range profile, range-Doppler map or range-time map (a CW radar measures Doppler and displacement)"
_WHY_SFCW_NOT_FMCW = ("the SFCW steps replace the fast time of a chirp: its range profile comes from the IDFT across the steps (route sfcw_profile); the chirp matrix, the range-Doppler map and the range-time map of the "
                      "chirp processing are not provided for it")
S9_PLOT_SUPPORT = MappingProxyType({
    "s9_matrix": PlotSupport("s9_matrix", CHIRPS, KEEP_ROUTES, MappingProxyType({"cw": _WHY_CW_NO_RANGE, "sfcw": _WHY_SFCW_NOT_FMCW})),
    "s9_range_profile": PlotSupport("s9_range_profile", CHIRPS + ("sfcw",), KEEP_ROUTES + ("sfcw_profile", "sfcw_displacement"), MappingProxyType({"cw": _WHY_CW_NO_RANGE})),
    "s9_doppler": PlotSupport("s9_doppler", ALL_WAVEFORMS, ("cw_displacement", "fmcw_displacement", "range_doppler", "sfcw_displacement"), MappingProxyType({})),
    "s9_rd_map": PlotSupport("s9_rd_map", CHIRPS, ("range_doppler",), MappingProxyType({"cw": _WHY_CW_NO_RANGE, "sfcw": _WHY_SFCW_NOT_FMCW})),
    "s9_range_time": PlotSupport("s9_range_time", CHIRPS, ("range_time",), MappingProxyType({"cw": _WHY_CW_NO_RANGE, "sfcw": _WHY_SFCW_NOT_FMCW})),
    "s9_position": PlotSupport("s9_position", CHIRPS, ("range_time",), MappingProxyType({"cw": _WHY_CW_NO_RANGE, "sfcw": _WHY_SFCW_NOT_FMCW})),
    "s9_displacement": PlotSupport("s9_displacement", ALL_WAVEFORMS, DISPLACEMENT_ROUTES, MappingProxyType({})),
    "s9_spectrogram": PlotSupport("s9_spectrogram", ALL_WAVEFORMS, ("stft_ridge",), MappingProxyType({})),
    "s9_motion_spectrum": PlotSupport("s9_motion_spectrum", ALL_WAVEFORMS, DISPLACEMENT_ROUTES + ("cw_sidebands",), MappingProxyType({})),
    "s9_cfar": PlotSupport("s9_cfar", CHIRPS, ("range_doppler",), MappingProxyType({"cw": _WHY_CW_NO_RANGE, "sfcw": _WHY_SFCW_NOT_FMCW})),
})


def plot_availability(plot_id: str, state) -> tuple:
    """(available, reason) of a scope-9 plot for the waveform and the route of `state`: the static support table first (the waveform and the route must be able to produce the plot), then the laboratory validation of block B9\n    (`lab_core.validate`: declared hypotheses, real-channel refusals, upstream refusals). A plot that cannot be produced is DISABLED with the reason, never drawn empty or approximated."""
    try:
        sup = S9_PLOT_SUPPORT[plot_id]
    except KeyError:
        raise L.LabRefusal("plot_id", f"unknown scope-9 plot {plot_id!r} (known: {tuple(S9_PLOT_SUPPORT)})") from None
    kind, route = state.generator.kind, state.dsp.route
    if kind not in sup.waveforms:
        return False, f"not available for the {kind} waveform: " + str(sup.why.get(kind, "the waveform has no such processing in this laboratory"))
    if route == "none":
        return False, f"select a processing route ({', '.join(r for r in sup.routes if r in ROUTES_BY_WAVEFORM[kind])}) in the digital-processing block"
    if route not in ROUTES_BY_WAVEFORM[kind]:
        return False, f"route {route} is not defined for the {kind} waveform (REFUSED, parameter dsp.route)"
    if route not in sup.routes:
        return False, f"route {route} does not produce this plot; use one of: " + ", ".join(r for r in sup.routes if r in ROUTES_BY_WAVEFORM[kind])
    b9 = L.validate(state).blocks["B9"]                  # the laboratory's own validation of the whole block (declared hypotheses, real channel, upstream refusals ...)
    if not b9.runnable:
        why = "; ".join(f"{f.id}" + (f" [{f.parameter}]" if f.parameter else "") + f": {f.summary}" for f in b9.findings if f.status in ("REFUSED", "NOT_EVALUATED") and not f.informational)
        return False, f"block B9 is {b9.status} and cannot run: " + (why or "upstream block refused") + (f" (blocked by {', '.join(b9.blocked_by)})" if b9.blocked_by else "")
    return True, "available"


_S9_EQUATIONS = (
    Equation("Fast-time and slow-time matrix", r"s[m,n]=z\big(t_m+nT_s\big),\quad t_m=t_{\mathrm{start}}+mT_{\mathrm{rep}},\quad n=0..N-1,\ m=0..M-1",
             "n is fast time (samples inside the kept window of chirp m, spacing T_s = 1/f_s), m is slow time (one sample per repetition, spacing T_rep). z = I + jQ."),
    Equation("Beat, range and range-Doppler coupling", r"f_b=-\frac{2S}{c}R+f_D,\qquad R=-\frac{c\,f_b}{2S},\qquad R_{\mathrm{app}}=R-\frac{c\,f_D}{2S}",
             "Project signs (v > 0 receding, f_D = -2v/lambda). R is the range read from a signed I/Q beat; R_app is the apparent range of a moving target on a single sawtooth ramp (S > 0 up-ramp)."),
    Equation("Range cell, bin spacing and maximum range", r"\Delta R=\frac{c}{2|S|\,T_{\mathrm{keep}}}=\frac{c}{2B_{\mathrm{eff}}},\qquad \delta R=\frac{c\,f_s}{2|S|\,N_{\mathrm{FFT}}},\qquad R_{\max}=\frac{c\,f_s}{4|S|}",
             "T_keep = N/f_s is the duration of the kept samples of one chirp, B_eff = |S| T_keep the swept bandwidth they cover. Delta R is the resolution scale (a cell), delta R the spacing of the plotted grid; R_max keeps the beat inside (-f_s/2, f_s/2]."),
    Equation("Zero padding", r"X_{\mathrm{pad}}[k]=\sum_{n=0}^{N-1}w[n]\,x[n]\,e^{-j2\pi kn/N_{\mathrm{FFT}}},\qquad \text{cell}=\frac{f_s}{N},\quad \text{grid spacing}=\frac{f_s}{N_{\mathrm{FFT}}}",
             "The sum runs over the N data samples only: padding evaluates the same transform of the same data at more frequencies. It interpolates; it does not narrow the main lobe or separate lines."),
    Equation("Window gain and loss", r"\mathrm{CG}=\frac1N\sum_n w[n],\qquad \mathrm{ENBW}=N\,\frac{\sum_n w^{2}[n]}{\big(\sum_n w[n]\big)^{2}}\ \text{bins},\qquad L_{\mathrm{proc}}=10\log_{10}\mathrm{ENBW}",
             "Periodic windows: rectangular CG = 1, ENBW = 1; Hann CG = 0.5, ENBW = 1.5 (1.76 dB loss). A wider window main lobe is the price of lower sidelobes."),
    Equation("Doppler, velocity cell and unambiguous speed", r"f_D=-\frac{2v}{\lambda},\quad \Delta\varphi=-\frac{4\pi vT_{\mathrm{rep}}}{\lambda},\quad \Delta f_D=\frac1{MT_{\mathrm{rep}}},\quad \Delta v=\frac{\lambda}{2MT_{\mathrm{rep}}},\quad |v|\lt\frac{\lambda}{4T_{\mathrm{rep}}}",
             "M repetitions in the coherent interval. Speeds that differ by lambda/(2 T_rep) give identical slow-time samples."),
    Equation("Triangle pairing", r"f_{\mathrm{up}}=-\frac{2S}{c}R+f_D,\quad f_{\mathrm{down}}=+\frac{2S}{c}R+f_D\;\Rightarrow\;R=-\frac{c\,(f_{\mathrm{up}}-f_{\mathrm{down}})}{4S},\quad f_D=\frac{f_{\mathrm{up}}+f_{\mathrm{down}}}{2}",
             "Valid for ONE target with signed beats. With several targets the pairing of up and down lines is ambiguous and needs a declared rule."),
    Equation("CA-CFAR", r"T=\alpha\,\hat\mu,\quad \hat\mu=\frac1N\sum_{i=1}^{N}x_i,\quad \alpha=N\big(P_{fa}^{-1/N}-1\big),\quad P_{fa}=\Big(1+\frac{\alpha}{N}\Big)^{-N}",
             "x_i are the power values of the N training cells (the cell under test and the guard cells are excluded). In one dimension N = 2 n_train; in two dimensions N = (2(a1+g1)+1)(2(a2+g2)+1) - (2g1+1)(2g2+1). Exact for independent exponential cells (noise only)."),
    Equation("Displacement from the phase", r"x(t)=R(t)-R_{\mathrm{ref}}=-\frac{\lambda_{\mathrm{eff}}}{4\pi}\big(\phi(t)-\phi_{\mathrm{ref}}\big),\quad \lambda_{\mathrm{eff}}=\frac{c}{f_c-S\tau},\quad \left|\frac{dR}{dt}\right|T_s\lt\frac{\lambda}{4}",
             "The echo phase is -4 pi R/lambda. phi is the UNWRAPPED phase of the complex sample; the last condition is the unwrap condition (less than pi of phase per sample). The absolute range is not recovered, only the change."),
    Equation("Oscillation lines", r"R(t)=R_0+x_r\sin(2\pi f_mt+\phi_m),\quad z\propto\sum_{k}J_k(\beta)\,e^{-jk(2\pi f_mt+\phi_m)},\quad \beta=\frac{4\pi x_r}{\lambda},\quad |f_D|_{\max}=\frac{2\cdot2\pi f_mx_r}{\lambda}",
             "Lines at the static line plus k f_m (k an integer, here at -k f_m for the project sign), with amplitudes of magnitude |J_k(beta)|: the lines are spaced by f_m. The mechanical frequency f_m is NOT the Doppler frequency: the Doppler frequency itself oscillates at f_m."),
    Equation("Spectrogram cell and quasi-stationarity", r"T_{\mathrm{seg}}=\frac{L}{f_s},\quad \Delta f\sim\frac{1}{T_{\mathrm{seg}}},\quad q=|\dot f|\,T_{\mathrm{seg}}^{2}\le0.5",
             "L samples per segment, hop H; the product of the time cell and the frequency cell cannot be made small at the same time."),
    Equation("SFCW range profile", r"\Delta R=\frac{c}{2N\,\Delta f},\qquad R_{\mathrm{unamb}}=\frac{c}{2\Delta f},\qquad \delta R=\frac{c}{2M\,\Delta f},\qquad |f_D|\,N\,T_{\mathrm{step}}\lt\frac14",
             "N steps of size Delta f; M is the IDFT length (zero padding). The last condition keeps the Doppler distortion of the profile negligible (a MODEL criterion)."),
)

_S9_DERIVATIONS = (
    Derivation("Beat frequency, range and the range cell",
               r"Step 1. The echo is the transmitted chirp delayed by $\tau=2R/c$; with slope $S$ the difference of instantaneous frequencies is $f_b=-S\tau=-2SR/c$ (plus $f_D$ for a moving target). "
               r"Step 2. Hence $R=-cf_b/(2S)$. Step 3. A record of duration $T_{keep}$ resolves frequencies only to the cell $1/T_{keep}$. Step 4. Map the cell to range: $\Delta R=c/(2|S|T_{keep})$. "
               r"Step 5. Since $|S|T_{keep}=B_{\mathrm{eff}}$ is the bandwidth swept during the kept samples, $\Delta R=c/(2B_{\mathrm{eff}})$: resolution is bought with swept bandwidth, not with more samples at the same bandwidth."),
    Derivation("Why zero padding does not improve resolution",
               r"Step 1. The record has N samples; appending zeros to length $N_{FFT}$ gives $X_{pad}[k]=\sum_{n<N}w[n]x[n]e^{-j2\pi kn/N_{FFT}}$. Step 2. This is the discrete-time Fourier transform of the SAME N windowed samples, "
               r"$X(e^{j\omega})$, sampled at $\omega=2\pi k/N_{FFT}$. Step 3. For a tone the transform is the window kernel centred on the tone; its main-lobe width is fixed by $N$ and the window (0.886 bins at -3 dB for the rectangular window, "
               r"1.44 for Hann), not by $N_{FFT}$. Step 4. Two tones closer than about one cell $f_s/N$ add into a single lobe whatever the padding, so the merged lobe is merely drawn with more points. "
               r"Step 5. Padding helps to read the peak position (interpolation) and to avoid scalloping loss; only more data (longer $T_{keep}$, more chirps) or more bandwidth narrows the lobe."),
    Derivation("Slow-time phase, Doppler cell and unambiguous speed",
               r"Step 1. With the range frozen inside a chirp (stop-and-hop) the complex range-bin value of chirp m has phase $-4\pi R(t_m)/\lambda$. Step 2. For constant speed $R(t_m)=R_0+vmT_{rep}$ the phase advances by "
               r"$\Delta\varphi=-4\pi vT_{rep}/\lambda=2\pi f_DT_{rep}$ per chirp, so the slow-time sequence is a tone at $f_D=-2v/\lambda$ sampled every $T_{rep}$. Step 3. M samples give the cell $1/(MT_{rep})$, i.e. "
               r"$\Delta v=\lambda/(2MT_{rep})$. Step 4. The tone is determined only for $|f_D|<1/(2T_{rep})$, equivalently $|\Delta\varphi|<\pi$, equivalently $|v|<\lambda/(4T_{rep})$; speeds $\lambda/(2T_{rep})$ apart give the same samples."),
    Derivation("Range-Doppler coupling of a sawtooth",
               r"Step 1. On one up-ramp a moving target has beat $f_b=-2SR/c+f_D$. Step 2. A processor that assumes a static target converts it to range with $R_{app}=-cf_b/(2S)$. "
               r"Step 3. Substituting, $R_{app}=R-cf_D/(2S)$: a receding target ($f_D<0$) appears farther by $c|f_D|/(2S)$. Step 4. The shift is independent of the window and of the zero padding; it is removed only by a second measurement with a different slope (the triangle) "
               r"or by a Doppler estimate from the slow time."),
    Derivation("Triangle: separating range and Doppler",
               r"Step 1. On the up-ramp $f_{up}=-2SR/c+f_D$; on the down-ramp the slope is $-S$ and $f_{down}=+2SR/c+f_D$. Step 2. Adding: $f_D=(f_{up}+f_{down})/2$. Step 3. Subtracting: $R=-c(f_{up}-f_{down})/(4S)$. "
               r"Step 4. This needs the SIGNED beats (I/Q); a real channel gives magnitudes and several sign hypotheses. Step 5. With two targets there are four up/down pairings and only a declared rule selects one; the pairing is ambiguous in general."),
    Derivation("CA-CFAR threshold factor",
               r"Step 1. For noise only, the power of a cell is exponential with mean $\mu$. Step 2. The training mean $\hat\mu=\frac1N\sum x_i$ is Gamma distributed with shape N and mean $\mu$. "
               r"Step 3. A false alarm needs $x>\alpha\hat\mu$; for given $\hat\mu$ its probability is $e^{-\alpha\hat\mu/\mu}$. Step 4. Averaging over the Gamma density gives the moment-generating function "
               r"$P_{fa}=(1+\alpha/N)^{-N}$. Step 5. Solving for $\alpha$: $\alpha=N(P_{fa}^{-1/N}-1)$, which tends to $-\ln P_{fa}$ as $N\to\infty$ (known noise level); the excess is the price of estimating the level."),
    Derivation("Displacement from the phase and the unwrap condition",
               r"Step 1. The complex sample of a stationary-range bin is $a\,e^{-j4\pi R(t)/\lambda}$ up to a constant phase. Step 2. Its unwrapped phase is $\phi(t)=\phi_0-4\pi R(t)/\lambda$, so the change of range is "
               r"$R(t)-R_{ref}=-\lambda(\phi(t)-\phi_{ref})/(4\pi)$. Step 3. The principal value of the phase jumps by $2\pi$ when the range changes by $\lambda/2$. Step 4. The unwrapped value is exact only if every true sample-to-sample step is below $\pi$, "
               r"that is $|\Delta R|<\lambda/4$ per sample; the data cannot prove it (a true step of 1.2 pi looks like -0.8 pi). Step 5. For a chirp radar the wavelength is that of the window-centred bin, $\lambda_{eff}=c/(f_c-S\tau)$."),
    Derivation("Sidebands of an oscillating target",
               r"Step 1. With $R(t)=R_0+x_r\sin\theta$, $\theta=2\pi f_mt+\phi_m$, the I/Q sample is $e^{-j4\pi R_0/\lambda}e^{-j\beta\sin\theta}$ with $\beta=4\pi x_r/\lambda$. "
               r"Step 2. The Jacobi-Anger expansion $e^{-j\beta\sin\theta}=\sum_kJ_k(\beta)e^{-jk\theta}$ gives lines at $kf_m$ with amplitude $J_k(\beta)$. Step 3. For small $\beta$, $J_0\approx1$ and $J_{\pm1}\approx\pm\beta/2$: "
               r"the sidebands are small and the carrier line (at the static beat) dominates. Step 4. The instantaneous Doppler is $-2\dot R/\lambda$, a sinusoid of amplitude $2\cdot2\pi f_mx_r/\lambda$ at the frequency $f_m$; "
               r"so $f_m$ is the rate at which the Doppler oscillates, never the Doppler value itself."),
    Derivation("Time-frequency trade-off of the spectrogram",
               r"Step 1. A segment of $L$ samples lasts $T_{seg}=L/f_s$ and resolves frequencies to about $1/T_{seg}$. Step 2. A line whose frequency changes at rate $\dot f$ moves by $\dot fT_{seg}$ during the segment. "
               r"Step 3. It stays inside one frequency cell if $\dot fT_{seg}\lesssim1/T_{seg}$, i.e. $q=|\dot f|T_{seg}^2\lesssim1$ (the laboratory uses 0.5). Step 4. Shorter segments follow the motion but widen the lines; "
               r"longer segments sharpen the lines but average the motion. Step 5. Zero padding and overlap change the grid, not the cell."),
    Derivation("SFCW range profile",
               r"Step 1. At step k the settled complex sample is $z_k=a_k\,e^{-j4\pi f_kR/c}$ with $f_k=f_0+k\Delta f$. Step 2. The phase is linear in k with slope $-4\pi\Delta fR/c$. Step 3. An inverse DFT across the steps with the positive kernel "
               r"$\sum_kz_ke^{+j2\pi km/M}$ peaks at $m=2\Delta fMR/c$, i.e. at $R=cm/(2M\Delta f)$. Step 4. N steps cover $N\Delta f$: the cell is $c/(2N\Delta f)$; the profile repeats with period $c/(2\Delta f)$. "
               r"Step 5. A target that moves during the sweep adds a quadratic phase and a range shift, small when $|f_D|NT_{step}<1/4$."),
    Derivation("Window coherent gain and noise bandwidth",
               r"Step 1. A tone of amplitude A times a window $w$ gives a transform peak $A\sum w=A\,N\,\mathrm{CG}$; dividing by $N\,\mathrm{CG}$ makes an on-bin tone read A. Step 2. White noise of variance $\sigma^2$ gives bin variance $\sigma^2\sum w^2$. "
               r"Step 3. Relative to the rectangular window, the signal-to-noise ratio of the peak changes by $(\sum w)^2/(N\sum w^2)=1/\mathrm{ENBW}$. Step 4. For a periodic window with cosine-series coefficients $a_m$, $\mathrm{CG}=a_0$ and "
               r"$\mathrm{ENBW}=(a_0^2+\tfrac12\sum_{m\ge1}a_m^2)/a_0^2$: Hann $a=(0.5,0.5)$ gives 1.5."),
)

_S9_UNITS = (
    UnitRow(r"S", "sweep slope B / T_c (signed)", "Hz/s"), UnitRow(r"c", "propagation speed (1000 m/s in the scaled scenes)", "m/s"), UnitRow(r"R", "range", "m"),
    UnitRow(r"f_b", "beat frequency", "Hz"), UnitRow(r"f_D", "Doppler frequency -2v/lambda", "Hz"), UnitRow(r"v", "radial speed, > 0 receding", "m/s"),
    UnitRow(r"\lambda", "wavelength c / f", "m"), UnitRow(r"T_{rep}", "repetition period of the chirps (slow-time sample interval)", "s"), UnitRow(r"T_{keep}", "duration of the kept samples of one chirp", "s"),
    UnitRow(r"N", "kept samples per chirp", "1"), UnitRow(r"M", "chirps in the coherent interval", "1"), UnitRow(r"N_{FFT}", "FFT length (zero padding)", "1"),
    UnitRow(r"\Delta R, \delta R", "range cell, range bin spacing", "m"), UnitRow(r"\Delta v", "velocity cell", "m/s"), UnitRow(r"x_r, f_m, \phi_m", "oscillation amplitude, mechanical frequency, phase", "m, Hz, rad"),
    UnitRow(r"\beta", "phase-modulation index 4 pi x_r / lambda", "rad"), UnitRow(r"P_{fa}, \alpha, N", "false-alarm probability, CFAR threshold factor, training cells", "1"),
    UnitRow(r"\Delta f, N, T_{step}", "SFCW step size, number of steps, dwell", "Hz, 1, s"), UnitRow(r"L, q", "spectrogram segment (samples), quasi-stationarity ratio", "1"),
)

_S9_PLOTS = (
    PlotText("s9_matrix", "Fast-time versus slow-time matrix",
             question="How is the digitalized record arranged by chirp, and does this arrangement support the range and Doppler transforms that follow?",
             axes_units="x: slow time, the chirp index m (time t_m = t_start + m T_rep in s). y: fast time, the sample index n inside the kept window (time since the chirp start in s). Colour: the real part (V), the magnitude (V) or the phase (rad) of the complex sample.",
             amplitude_color="Real part or magnitude in volts, phase in radians (-pi to pi). A stripe pattern along fast time is a beat tone (its period along n is 1/f_b); a steady drift of the pattern from one column to the next is the slow-time phase, i.e. the Doppler.",
             method="dsp_slowtime.build_slow_time_matrix on the DIGITALIZED record (dsp_record.SampledRecord), using the declared kept window [t_keep_start, t_keep_stop] of each repetition; the flyback, the warm-up samples and masked or saturated samples are excluded, never interpolated. "
                    "It needs repeated chirps (sawtooth or triangle) and a declared kept window.",
             patterns=("A static target: identical columns. A target moving at v: the phase of each column rotates by -4 pi v T_rep / lambda relative to the previous one, so the stripes shift steadily. Several targets: a beating pattern along fast time. "
                       "An oscillating target: the stripes slide back and forth at the mechanical frequency."),
             artifacts="With few samples per chirp the stripes are coarse and the range cell wide; quantization shows as speckle when the signal is weak; excluded columns leave gaps; the start-up transient of the IF chain colours the first columns.",
             conclusions="Valid: what the digital processing receives and how it is laid out. Unsupported: reading ranges or speeds directly from colours, and any such matrix for CW (no fast-time structure) or SFCW (the steps are its fast time: see the range profile)."),
    PlotText("s9_range_profile", "Range profile",
             question="At which ranges does echo power appear, how sharp are the peaks, and how close can two targets be before they merge?",
             axes_units="x: range in m (R = -c f_b / (2 S) from the beat for chirps; the IDFT range axis for SFCW; ranges beyond R_max fold back). y: amplitude in dB re 1 V (or V) of the windowed range spectrum of the selected chirp or the average. "
                        "Markers: peak positions; a bar of width Delta R shows the resolution cell.",
             amplitude_color="Peak height is proportional to the target amplitude: the window gain is compensated, so a bin-centred tone reads its amplitude. The floor is noise, quantization and window sidelobes. The amplitude is not a calibrated RCS.",
             method="Chirps: dsp_slowtime.range_profiles (fast-time FFT of every chirp of the slow-time matrix, the selected window and n_fft) with the range axis of dsp_radar; peaks refined by interpolation (dsp_range) as ESTIMATES. "
                    "SFCW: dsp_sfcw.range_profile (IDFT across the steps with the positive kernel, window across steps) and dsp_sfcw.profile_peaks. Assumptions: stationary point targets inside one cell.",
             patterns=("One peak per resolved target at its range; the peak width is the window main lobe, about Delta R times the window factor; sidelobes surround strong peaks. More swept bandwidth (or more SFCW steps) narrows the peaks; "
                       "zero padding only smooths them. A moving target on a sawtooth is shifted by -c f_D / (2 S). A target beyond R_max reappears at a wrong, folded range.",
                       "Try: widen the window (Hann instead of rectangular) and see the sidelobes drop and the peak widen."),
             artifacts="Scalloping loss when a peak falls between bins; sidelobes can hide a weak neighbour; two targets about one cell apart or closer can appear as one peak or as two biased peaks depending on their relative phase (two maxima do not prove resolution); "
                       "a net receiver delay or the feedthrough line gives a range offset or a peak at zero range. "
                       "The displacement route reads the bin at the DECLARED range (dsp.declared_range_m, instrument knowledge that you keep in step with the scene): the dashed line marks it and the table gives its distance to the strongest line "
                       "of the record (record-only); a distance above one range cell means the followed bin is not the target's and the displacement amplitude is biased (a warning is raised).",
             conclusions="Valid: the range of a peak to within the interpolation and noise limits, and whether the cell criterion separates two targets (necessary, not sufficient). Unsupported: a range profile for CW, a range beyond R_max, "
                         "and the amplitude as a calibrated cross section."),
    PlotText("s9_doppler", "Doppler spectrum",
             question="At which Doppler frequencies (speeds) is there energy in the range bin of the target, and how finely can two speeds be told apart?",
             axes_units="x: Doppler frequency in Hz, over (-1/(2 T_rep), 1/(2 T_rep)] for chirps or (-f_s/2, f_s/2] for CW; a second axis gives the speed v = -lambda f_D / 2 in m/s (v > 0 receding). y: amplitude in dB re 1 V.",
             amplitude_color="Window-gain-compensated amplitude of the slow-time spectrum in dB re 1 V; a bin-centred line reads the amplitude of the slow-time tone.",
             method="Slow-time series of the selected range bin (dsp_slowtime.slow_time_series) and its spectrum (dsp_slowtime.doppler_spectrum, with the selected window and n_fft); for CW the spectrum of the I/Q record (dsp_slowtime.cw_doppler). "
                    "Assumptions: the target stays in its range bin during the coherent interval, stop-and-hop model.",
             patterns=("A static target gives a line at 0 Hz; a receding target a line at negative f_D. The cell is 1/(M T_rep). An oscillating target gives a comb: a carrier line at the static value and sidebands at carrier +- k f_m "
                       "with amplitudes |J_k(beta)| (for beta << 1, see 'beta' in the derived rows, the carrier is strong and the sidebands weak; at beta about 2.4 the carrier vanishes). The SPACING of the lines is f_m, "
                       "but f_m is not the Doppler of the target (its Doppler swings at f_m): read f_m from the spacing of resolved sidebands or, better, from the displacement fit. Speeds beyond lambda/(4 T_rep) wrap into the interval.",
                       "Try: lengthen the record (more chirps) and see the cell narrow; zero padding alone leaves it unchanged."),
             artifacts="Scalloping and window sidelobes; aliasing of fast targets (an alias is reported, not resolved); a real channel loses the sign of f_D; a range-bin choice off the target peak lowers the line and adds noise.",
             conclusions="Valid: the Doppler and speed of a line inside the unambiguous interval, with the cell as the resolution scale. Unsupported: speeds beyond the unambiguous limit, a signed speed from a real channel without a declared beat sign, "
                         "and reading the mechanical frequency as a Doppler frequency."),
    PlotText("s9_rd_map", "Range-Doppler map",
             question="Where in range and speed are the targets, and how do two targets that differ in range and speed separate?",
             axes_units="x: Doppler frequency in Hz (speed in m/s on a second axis). y: apparent range in m. Colour: amplitude in dB re 1 V, or relative to the strongest cell with a stated dynamic range.",
             amplitude_color="Brighter = stronger. The two-dimensional window gains (range and Doppler) are compensated, so an on-bin point target reads its amplitude. Cells below the stated dynamic range share the floor colour.",
             method="dsp_rdmap.range_doppler_map through the range_doppler route (stage8.process): the range FFT of each chirp with its window, the Doppler FFT over the chirps with its window, zero padding n_fft_range and n_fft_doppler, "
                    "exclusion and warm-up policies of the slow-time matrix; peaks by dsp_rdmap.find_peaks. Only the digitalized record is read. For a triangle the up and down ramps have opposite slope signs: their maps are mirrored in range and the pairing of the triangle equation is the way to separate range from Doppler.",
             patterns=("A point target is a peak at its apparent range R - c f_D/(2S) and at Doppler -2v/lambda. The peak shape is the product of the two window kernels; window sidelobes form a cross through strong peaks along the range and Doppler axes. "
                       "The cell is Delta R by Delta v. A weak target near a strong one can be hidden in its sidelobes (masking)."),
             artifacts="The coupling displaces moving targets in range; fast targets wrap in Doppler; a target that crosses range cells during the coherent interval is smeared (range migration); zero padding makes the map look sharper without changing the cell.",
             conclusions="Valid: apparent range and speed of separated point targets inside the unambiguous limits. Unsupported: the true range of a moving target on a single sawtooth map without correcting the coupling, speeds beyond lambda/(4 T_rep), "
                         "a map for CW or SFCW (not provided), and any clutter map (REFUSED, DEFERRED)."),
    PlotText("s9_range_time", "Range-time map",
             question="How does the range profile evolve with time: does the target stay in its range bin, and how does its peak move?",
             axes_units="x: time in s (the slow-time axis, chirp start times). y: range in m. Colour: amplitude in dB re 1 V. The refined peak track is drawn on top.",
             amplitude_color="Brighter = stronger range-profile amplitude at that time, window gain compensated, dB re 1 V.",
             method="dsp_tf.range_time_map: the range profile of every chirp stacked along slow time (the slow-time matrix of dsp_slowtime and its range FFT, n_fft zero padding); the peak track from dsp_tf.range_peak_track within a declared range band. "
                    "Repeated chirps only; digitalized record only.",
             patterns=("A static target is a horizontal ridge. A target moving at constant speed is a slanted ridge with slope v and crosses a range bin when |v| T exceeds Delta R. An oscillating target moves the ridge by its displacement; "
                       "for an oscillation of a few millimetres (an EXAMPLE amplitude) and a cell of tens of centimetres the ridge looks flat: that motion lives in the phase (displacement plot), not in the bin position."),
             artifacts="The ridge is quantized by the cell and refined by interpolation, which has a bias; two close ridges merge; masked or excluded chirps leave gaps that are not filled; the start-up of the IF chain affects the first columns.",
             conclusions="Valid: the coarse range history with bin-limited precision. Unsupported: millimetre displacement read from the bin position, a track drawn through gaps, and any range for CW."),
    PlotText("s9_position", "Position (range) versus time",
             question="What range does the radar report for the target over time, and how closely does that coarse position follow the simulated true range?",
             axes_units="x: time in s. y: range in m. Markers: the ESTIMATED range (refined peak of the range-time map). Dashed line: the simulated range R(t), drawn next to the estimate for comparison only.",
             amplitude_color="Range in metres; no colour scale. The estimate and the simulated truth have different line styles and the legend says which is which.",
             method="dsp_tf.range_peak_track, an estimator that reads only the digitalized record. The simulated ground truth is held in a separate object of ext_chain (RunTruth, evaluated after the estimate) and is never an input of the estimator (R-GROUND-TRUTH-ESTIMATOR).",
             patterns=("A static target: a flat track with a scatter of a fraction of a cell. An oscillation of a few millimetres (an EXAMPLE amplitude) is far below the cell, so the track shows scatter or a bias, not the motion. "
                       "A constant-velocity target: a straight line of slope v displaced by the constant coupling offset -c f_D / (2 S) (the coupling does not change the slope). "
                       "A constant offset between estimate and truth points to the receiver delay or to that range-Doppler coupling."),
             artifacts="Interpolation bias bounded by the cell and the window; coupling bias for moving targets; quantization of the track by the cell; edge effects of the declared range band.",
             conclusions="Valid: the position at the precision of the interpolated peak, with the bias sources listed. Unsupported: sub-wavelength motion (use the displacement plot), anything outside the processed band, and treating the plotted truth as input."),
    PlotText("s9_displacement", "Displacement versus time",
             question="How far did the target move, to the millimetre, according to the phase of the range bin (or of the CW record), and does it match the simulated motion?",
             axes_units="x: time in s. y: displacement in mm relative to a reference sample (positive = receding, R increasing). Solid: ESTIMATED from the unwrapped phase. Dashed: the SIMULATED displacement, drawn after the estimate. "
                        "A second panel shows the difference (estimate minus truth).",
             amplitude_color="Length in millimetres. The absolute range is not recovered, only the change: the curves are compared after removal of the mean.",
             method="x = -lambda_eff (phi - phi_ref) / (4 pi) from the unwrapped phase of the complex sample (dsp_phase.arctan_phase, dsp_phase.unwrap_phase) after the optional circle-fit removal of the static component. CW: dsp_motion.displacement_from_cw_iq; "
                    "chirps: dsp_motion.displacement_from_fmcw (window-centred bin, lambda_eff = c/(f_c - S tau)); SFCW: dsp_sfcw_motion.displacement_from_sfcw. The truth is a separate object and never feeds an estimator.",
             patterns=("The researcher's 0.2 Hz oscillation (preset ref_cw_iq_single_lab_if, with the EXAMPLE amplitude 3 mm) gives a sinusoid of 5 s period and 3 mm amplitude; the scaled presets use 2 Hz and 30 mm. "
                       "Noise appears as scatter sigma_x = lambda sigma_phi / (4 pi). A jump of lambda/2 (see 'wavelength_m' and the carrier of the preset: 6.2 cm at the laboratory-class 2.4 GHz) means that the unwrap failed. "
                       "A static component left in the signal (DC) distorts the amplitude."),
             artifacts="An unwrap error is silent when a true step exceeds pi; a wrong declared wavelength scales the whole curve; the DC fit needs an arc of the phasor circle (a small arc is not identifiable); I/Q imbalance and offsets distort the circle; "
                       "for CW and SFCW a real channel has no unique phase (REFUSED), and a real chirp record needs a declared beat sign; an AC-coupled chain removes the static component of a CW record and the DC route is refused there (an SFCW record behind the same chain was evaluated by the engine: see condition S7-C7).",
             conclusions="Valid: the relative displacement inside the unwrap limit with the stated DC hypothesis, and the estimate-versus-truth comparison for this record. Unsupported: absolute range from the phase, a displacement from a real CW or SFCW channel (REFUSED) or from a real chirp record without a declared beat sign, "
                         "and any conclusion when the unwrap condition S9-C5 is violated."),
    PlotText("s9_spectrogram", "Time-frequency spectrogram of the digital record",
             question="How does the frequency content of the digitalized record vary with time, and can a ridge follow the strongest line?",
             axes_units="x: time in s (segment centres). y: frequency in Hz. Colour: the windowed spectrum in dB (the colour bar names the quantity). Overlays: the ESTIMATED ridge and, for comparison only, the theoretical frequency of the scene.",
             amplitude_color="Brighter = stronger; the colour range is the strongest cell minus a stated dynamic range. The ridge is a line, not a colour.",
             method="dsp_tf.stft and dsp_tf.track_ridge on the digitalized record (segment length L, hop H, window, n_fft), per-segment tone fit dsp_tf.fit_segments with the quasi-stationarity condition q <= 0.5. The theoretical frequency comes from the scene "
                    "description and is never an input of the estimator. The route stft_ridge exists for every waveform.",
             patterns=("A static line is horizontal. For the 0.2 Hz CW case with the EXAMPLE amplitude 3 mm (preset ref_cw_iq_single_lab_if, 2.4 GHz) the peak Doppler deviation is only about 0.06 Hz (see the derived rows), "
                       "while a frequency cell needs a segment of tens of seconds, which spans several oscillation periods: the time-frequency view cannot show that micro-Doppler signature, and the displacement is the right tool. "
                       "A faster, larger motion (the scaled presets: 2 Hz, 30 mm) gives a visible sinusoidal ridge."),
             artifacts="Smearing when q exceeds the limit, window sidelobes and ghost lines, correlated neighbouring columns from overlap, a ridge that locks onto the strongest line only, and edge segments with fewer samples.",
             conclusions="Valid: the time-frequency structure at the chosen cell, and the ridge-versus-theory comparison for this record. Unsupported: separating lines closer than the cell, reading the mechanical frequency as the line frequency, phase information."),
    PlotText("s9_motion_spectrum", "Spectrum of the estimated oscillatory motion",
             question="At which frequencies does the estimated displacement oscillate and with what amplitude: is that the mechanical frequency f_m and the amplitude x_r of the target?",
             axes_units="x: frequency in Hz (cell 1/T_obs). y: amplitude of the displacement spectrum in mm. Markers: the fitted fundamental and harmonics (estimates). A reference mark: the simulated f_m and x_r, drawn after the estimate.",
             amplitude_color="Peak amplitude in millimetres of each sinusoidal component, window gain compensated; the fitted x_r is printed with its standard error.",
             method="dsp_motion.motion_spectrum of the estimated displacement (window, n_fft, interpolation), dsp_motion.fit_oscillation (nonlinear least squares of x_r sin(2 pi f_m t + phi) with offset and optional drift inside a declared bracket) "
                    "and dsp_motion.motion_uncertainty; for the CW sideband route dsp_motion.sideband_fit on the Bessel lines J_k(beta). Only the digitalized record is used; the simulated parameters are separate.",
             patterns=("A peak at f_m with height x_r. Harmonics at 2 f_m, 3 f_m appear when beta is large or the unwrap and DC steps distort the phasor. A low-frequency rise is drift. The frequency uncertainty is limited by 1/T_obs and by the fit; "
                       "with fewer than about 3 to 5 periods both the amplitude and the frequency are biased."),
             artifacts="Leakage when the record does not contain a whole number of periods; DC and drift near 0 Hz; harmonic generation by a wrong DC compensation; the noise floor of the displacement. "
                       "The BRACKET: the fit searches only inside the declared bracket (dsp.f_bracket_lo_hz / f_bracket_hi_hz). A bracket that misses the oscillation returns a good-looking fit (small residual) of another "
                       "line or of the bracket edge, with a wrong amplitude: when you change f_m, move the bracket. The lab compares the fit with the peak of this spectrum and with the bracket (record only) and marks the "
                       "fit DERIVED_CONDITIONAL with a warning when the peak lies outside the bracket, when the two frequencies differ by more than one cell 1/T_obs, or when the fit sits within 5 % of the bracket width "
                       "from an edge (the 5 % is an EMPIRICAL teaching policy, never a certified bound). "
                       "The SIDEBAND route assumes a CONSTANT echo amplitude: the echo of an oscillating range has the 1/R^2 amplitude modulation (relative depth 2 x_r / R), which biases x_r by about "
                       "(lambda / (2 pi R)) |cot psi0| of itself on the first harmonic of a real channel (psi0 the static phase: unbounded near its quadrature null), a few percent at metre ranges (3.8 to 4.7 % in the "
                       "synthetic probes at 1.5 m) and negligible only by chance of the phase; it is not corrected here. The quantization of a line of a few tens of ADC steps adds to it (advisory below 100 steps, EMPIRICAL).",
             conclusions="Valid: estimated f_m and x_r with their stated uncertainty when the record covers enough periods (S9-C6) and the bracket contains the spectral peak. Unsupported: f_m from a single Doppler line taken as a Doppler value (the spacing of resolved sidebands does give f_m), "
                         "amplitudes from an AC-coupled chain through the DC route (REFUSED), a fit flagged DERIVED_CONDITIONAL (bracket or peak mismatch), an x_r from the sideband route better than the constant-amplitude bias above, "
                         "and any statement about a real laboratory target."),
    PlotText("s9_cfar", "CA-CFAR detection and threshold",
             question="Which cells exceed a threshold that adapts to the local noise level, and how many false alarms should I expect?",
             axes_units="x and y as in the range-Doppler map (x: Doppler in Hz, y: range in m) with the detected cells marked; in the one-dimensional view x is range in m and y is cell power in V^2 with the threshold drawn as a line.",
             amplitude_color="Cell power in V^2 (or dB). For each cell under test the threshold is alpha times the mean of the training cells; a cell is declared a detection when its power is larger.",
             method="dsp_cfar.ca_cfar (one or two dimensions) and dsp_detect.ca_cfar_map on the power of the map: the training cells surround the cell under test beyond the guard cells; alpha = N (P_fa^(-1/N) - 1); edge cells are not evaluated unless truncation is requested. "
                    "Hypotheses: independent exponential cells (noise only), homogeneous background.",
             patterns=("In a noise-only region about P_fa of the cells exceed the threshold. The threshold follows the local floor. More training cells give a lower threshold excess (closer to -ln P_fa); more guard cells keep the leakage of the target "
                       "out of its own estimate. A strong neighbour inside the training window raises the threshold and can hide a weaker target (masking)."),
             artifacts="Window sidelobes make neighbouring cells correlated, so the measured false-alarm rate deviates from the design value; edge cells are not evaluated; a non-homogeneous background such as clutter violates the hypotheses (clutter is DEFERRED and REFUSED).",
             conclusions="Valid: detection under the stated noise model with the design P_fa. Unsupported: a probability of detection, a certified false-alarm rate, detection in clutter, and resolution of two targets from detections alone."),
)

_S9_CORRESPONDENCE = (
    Correspondence("NB-D_dsp_processing", "F2.3 Resolution is 1 / T_obs", ("dsp_spectrum.bin_spacing_hz", "dsp_window.mainlobe_width_3db_bins", "dsp_spectrum.two_tone_analysis")),
    Correspondence("NB-D_dsp_processing", "F2.4 Windows", ("dsp_window.make_window", "dsp_window.coherent_gain_closed_form", "dsp_window.enbw_bins_closed_form", "dsp_window.window_metrics")),
    Correspondence("NB-D_dsp_processing", "F3.2 Stationary range from the beat frequency", ("dsp_radar.beat_frequency", "dsp_radar.range_from_beat_signed", "dsp_radar.range_resolution", "dsp_radar.max_range", "dsp_radar.apparent_range_sawtooth")),
    Correspondence("NB-D_dsp_processing", "F3.3 Repeated chirps and slow-time phase", ("dsp_slowtime.build_slow_time_matrix", "dsp_slowtime.range_profiles", "dsp_slowtime.slow_time_series", "dsp_radar.slow_time_phase_increment")),
    Correspondence("NB-D_dsp_processing", "F3.4 Doppler estimation from the slow-time series", ("dsp_slowtime.doppler_spectrum", "dsp_slowtime.estimate_doppler", "dsp_slowtime.doppler_resolution_hz", "dsp_radar.velocity_resolution", "dsp_radar.doppler_nyquist_velocity",
                                                                                              "dsp_radar.velocity_aliases")),
    Correspondence("NB-D_dsp_processing", "F3.5 Triangle up/down pairing", ("dsp_radar.triangle_signed", "dsp_radar.triangle_pairings", "dsp_range.estimate_triangle")),
    Correspondence("NB-D_dsp_processing", "F4.1 Range-Doppler map of two moving targets", ("dsp_rdmap.range_doppler_map", "dsp_rdmap.find_peaks", "stage8.process")),
    Correspondence("NB-D_dsp_processing", "F4.4 CA-CFAR", ("dsp_cfar.ca_cfar", "dsp_cfar.ca_cfar_alpha", "dsp_cfar.ca_cfar_pfa", "dsp_cfar.threshold_excess_db")),
    Correspondence("NB-D_dsp_processing", "F4.5 CA-CFAR detection of several targets", ("dsp_detect.ca_cfar_map", "dsp_detect.masking_report")),
    Correspondence("build_ext/E8a/IMPLEMENTATION_NOTES.md", "E8a phase processing and time-frequency analysis", ("dsp_phase.arctan_phase", "dsp_phase.unwrap_phase", "dsp_phase.estimate_dc_offset", "dsp_phase.max_unwrap_speed_mps",
                                                                                                                  "dsp_tf.stft", "dsp_tf.track_ridge", "dsp_tf.fit_segments", "dsp_tf.range_time_map", "dsp_tf.range_peak_track")),
    Correspondence("build_ext/E8b/IMPLEMENTATION_NOTES.md", "E8b SFCW range processing and I/Q imbalance", ("dsp_sfcw.SfcwPlan", "dsp_sfcw.range_profile", "dsp_sfcw.profile_peaks", "dsp_iqcorr.assess_identifiability")),
    Correspondence("build_ext/E8c/IMPLEMENTATION_NOTES.md", "E8c displacement and oscillation recovery", ("dsp_motion.displacement_from_cw_iq", "dsp_motion.displacement_from_fmcw", "dsp_motion.motion_spectrum", "dsp_motion.fit_oscillation",
                                                                                                          "dsp_motion.sideband_fit", "dsp_motion.observation_conditions", "dsp_sfcw_motion.displacement_from_sfcw", "ext_chain.apply_dsp")),
    Correspondence("build_ext/PB4/IMPLEMENTATION_NOTES.md", "PB4 reference scenarios and the support matrix", ("ext_chain.run", "ext_chain.evaluate", "ext_chain.support_matrix", "ext_reference.reference_scenario")),
)

_S9_INTERPRETATION = (
    "Samples per chirp (kept window): more samples at the same sampling rate lengthen T_keep, narrow the range cell (Delta R = c / (2 |S| T_keep)) and raise the largest range only through f_s (R_max = c f_s / (4 |S|)); the number of samples alone, at a fixed bandwidth, is not what narrows the cell. "
    "(The acquisition editor 'samples per chirp' is N_c = f_s T_ramp over the WHOLE ramp; the kept samples are the part of it inside the declared kept window.)",
    "Acquisition editors: 'samples per chirp' N_c writes record.fs_hz = N_c / T_ramp (the record length n stays, so its duration n / f_s changes); 'number of chirps' K writes record.n_samples = K f_s T_chirp_period; "
    "'acquisition duration' D writes record.n_samples = D f_s. They are editors of the two authoritative record fields, not parameters of their own; a request that is not a whole number of samples is "
    "refused by name, never rounded, and a CW waveform (no chirp) offers only the duration. "
    "A dragged f_s slider generally lands on an f_s that is not commensurate with T_ramp and T_chirp_period (f_s T_chirp_period not a whole number): N_c is then shown as a non-integer and the "
    "number-of-chirps and duration editors refuse almost every request. Typing a whole N_c into 'samples per chirp' (or a round f_s) restores a commensurate f_s "
    "(f_s T_chirp_period = N_c T_chirp_period / T_ramp: whole for every N_c of a triangle or SFCW, for a sawtooth with idle time only for suitable N_c); the field is never rounded for you.",
    "Five things not to mix (the acquisition table of this scope): (1) the physical acquisition f_s, n, samples per chirp, chirps; (2) the effective observation duration (the whole record, the analysed "
    "record, the kept window of a chirp, the slow-time span M T_rep); (3) the bin spacing of the FFT grid f_s / N_FFT; (4) the physical resolution c / (2 B_eff), 1 / T_obs, 1 / (M T_rep) and the "
    "window main lobe; (5) the zero-padding factor N_FFT / N. Rows 3 and 5 move with the FFT length, rows 4 do not: zero padding interpolates, it never improves resolution.",
    "Number of chirps M and observation duration T_obs = M T_rep: more chirps narrow the Doppler cell 1/(M T_rep) and the oscillation frequency resolution 1/T_obs, and make the ambiguity-free speed lambda/(4 T_rep) depend only on T_rep.",
    "FFT size (zero padding): changes the spacing of the plotted grid, never the cell; the peak looks smoother and its position is read more precisely, but two close targets do not separate.",
    "Window: a window with lower sidelobes (Hann, Blackman) widens the main lobe (larger ENBW, more processing loss) and weakens masking; the rectangular window has the narrowest lobe and the highest sidelobes.",
    "Selected bin: choosing a bin away from the target peak lowers the line, adds noise and breaks the phase-based displacement; the declared bin is a hypothesis, not a measurement.",
    "Route and waveform: the route decides which plots exist. CW gives Doppler and displacement, no range; a sawtooth gives range, Doppler (with coupling) and displacement; a triangle adds the up/down pairing; SFCW gives a range profile from the steps and a displacement from a profile bin.",
    "CFAR parameters: more training cells lower the threshold excess and the variance of the noise estimate; more guard cells protect against the target's own leakage; a smaller P_fa raises the threshold and loses weak targets.",
    "STFT settings: a longer segment sharpens the lines and smears motion (q grows with the square of the segment); a shorter one does the opposite; the hop only changes how densely the columns are drawn.",
    "Motion estimators: the displacement from phase gives millimetres but only within the unwrap limit and with a stated static-component treatment; the sideband fit reads the Bessel lines and needs enough periods; neither can be fed with the simulated truth.",
    "Upstream: a lower IF corner or fewer ADC bits changes the line heights and the floor here; for a CW record (baseband DC phasor) a high-pass corner above f_m removes the oscillation lines, for an SFCW record the motion rides on the stepped waveform (not a DC phasor: run with and without the high-pass), while for a sawtooth or triangle the "
    "motion rides on the beat at f_b and survives a corner far below it; a sampling rate below twice the beat folds the range.",
)

_S9_ASSUMPTIONS = (
    "Point targets, stop-and-hop slow-time model (the range is frozen inside a chirp), a target that stays in its range cell during the coherent interval, one carrier, a radar at rest.",
    "The estimators read ONLY the digitalized record (dsp_record.SampledRecord). The simulated ground truth is a separate object drawn next to the estimate after it was made; it is never an input (R-GROUND-TRUTH-ESTIMATOR).",
    "Resolution is a property of the data (T_obs, bandwidth, window), never of the FFT length.",
    "CA-CFAR assumes independent exponentially distributed noise cells and a homogeneous background; clutter is DEFERRED and REFUSED by name.",
    "The 0.2 Hz oscillation is the researcher's case; every other number (ranges, amplitudes, sampling rates, chirp parameters) is an EXAMPLE and the laboratory values are UNKNOWN.",
)

_S9_LIMITATIONS = (
    "One route per run: the DSP block holds one estimator route; plots that the route does not produce get no tab and are listed under the tabs with the reason, never approximated.",
    "The range-Doppler map, the range-time map and the chirp matrix exist for repeated chirps only; CW has no range, SFCW has its own profile; no range map is created for a waveform that cannot support it.",
    "The slow-time Doppler is unambiguous only for |v| < lambda/(4 T_rep); the unwrapped displacement only for |dR/dt| T_s < lambda/4, and the data cannot prove that the unwrap was right.",
    "The displacement is relative (no absolute range). It needs the I/Q channel for CW and SFCW (a real channel is REFUSED there), a real chirp record only with a declared beat sign; the CW displacement route without a static-component treatment is REFUSED behind an AC-coupled chain (use the sideband route; dc fit behind the chain is not validated).",
    "I/Q imbalance correction inside the range-Doppler step is REFUSED; the imbalance estimators need an identifiable record.",
    "CA-CFAR gives no probability of detection and no certified false-alarm rate; the training cells of a windowed map are correlated; masking by strong neighbours is a known limitation.",
    "Everything is SYNTHETIC: no laboratory claim, no certified bound, no clutter, no formal acceptance.",
)

_S9_REFERENCES = (
    Reference("Richards, M. A.", "Fundamentals of Radar Signal Processing, 2nd ed.", "McGraw-Hill, sections 3.1.3, 3.2.1, 5.3.1 to 5.3.3", "PDF 188-197 and 369-377",
              "Slow-time Doppler aliasing, the transform of a sampled tone, window gain and processing loss, DFT bin spacing and straddle loss, and noise in the DFT."),
    Reference("Richards, M. A.", "Fundamentals of Radar Signal Processing, 2nd ed.", "McGraw-Hill, sections 4.6.4 and 4.6.5", "PDF 276-283", "Range-Doppler coupling of the linear FM waveform and stretch processing: the beat frequency, its sign and its resolution."),
    Reference("Richards, M. A.", "Fundamentals of Radar Signal Processing, 2nd ed.", "McGraw-Hill, section 4.8", "PDF 294-300", "The stepped-frequency waveform: bandwidth M times the step, range resolution and the periodicity of the range profile."),
    Reference("Richards, M. A.", "Fundamentals of Radar Signal Processing, 2nd ed.", "McGraw-Hill, sections 6.5.2 to 6.5.4", "PDF 499-510 (images 504 and 508)", "Cell-averaging CFAR: threshold factor, false-alarm and detection probabilities, assumptions and the masking problem."),
    Reference("Richards, M. A.", "Fundamentals of Radar Signal Processing, 2nd ed.", "McGraw-Hill, section 7.2.2", "PDF 573-575", "Cramer-Rao bound of the frequency of a complex tone in noise, used for the frequency uncertainty of the estimators."),
    Reference("Jankiraman, M.", "FMCW Radar Design", "Artech House, 2018, section 2.5", "PDF 43 and 48-49", "Triangular modulation and the ambiguity of pairing up and down beats with two targets; one printed relation is inconsistent and is not used."),
    Reference("Waldschmidt, C.; Bonfert, C.; Grebner, T.", "Millimeter Wave Radar", "Springer, 2025, chapter 5 (equations 5.28 to 5.38)", "PDF 115-117", "Chirp-sequence processing: range transform over fast time, Doppler transform over slow time, and the unambiguous speed lambda/(4 T)."),
    Reference("Wang, G.; Munoz-Ferreras, J.-M.; Gu, C.; Li, C.; Gomez-Garcia, R.", "Application of linear-frequency-modulated continuous-wave radars for tracking of vital signs", "IEEE Trans. Microwave Theory Tech. 62(6), 2014", "PDF 3-4",
              "Phase history of a range bin of an FMCW radar, unwrapping, and the range precision set by the phase noise; their sign convention is the conjugate of the project's."),
    Reference("Mahafza, B. R.", "Radar Systems Analysis and Design Using MATLAB (2022)", "section 3, equations 3.122 to 3.131", "PDF 161-162", "Bessel-function expansion of a sinusoidally displaced target; one sentence about the parity of the Bessel functions is reversed in the text and is not used."),
    Reference("Charvat, G. L.", "Small and Short-Range Radar Systems", "section 3.1.3.2", "PDF 115-116", "Describes the range profile as an inverse DFT of the frequency data, with a delay spacing set by the bandwidth, and zero padding as interpolation only."),
    Reference("Park, B.-K.; Boric-Lubecke, O.; Lubecke, V. M.", "Arctangent demodulation with DC offset compensation in quadrature Doppler radar receiver systems", "IEEE Trans. Microwave Theory Tech. 55(5), 2007", "PDF 3",
              "Arctangent demodulation of I/Q signals and the need to preserve the DC information while removing the offset."),
)

SCOPE_9 = validate_scope_text(ScopeText(
    scope_id="S9", block="B9", title="Scope 9: Digital processing",
    objective=("Learn how the digitalized beat record becomes range, speed, displacement and detections, and what each processing choice can and cannot deliver: resolution comes from bandwidth, observation time and window, "
               "never from zero padding; each waveform supports different products; and the motion estimates (position, displacement, oscillation) are compared with the simulated truth without ever being fed with it "
               "(the range profile, Doppler spectrum, range-Doppler map and CA-CFAR carry no truth overlay, except the marks of the map)."),
    question=("For the waveform, record and processing route I selected, what range cell, speed cell and unambiguous limits do I get, which of the nine products exist, and how well do the estimated range, displacement and oscillation "
              "agree with the simulated motion?"),
    equations=_S9_EQUATIONS, derivations=_S9_DERIVATIONS, units=_S9_UNITS, assumptions=_S9_ASSUMPTIONS,
    validity=tuple(c.text() for c in CONDITIONS["S9"]), correspondence=_S9_CORRESPONDENCE, interpretation=_S9_INTERPRETATION, limitations=_S9_LIMITATIONS,
    references=_S9_REFERENCES, plots=_S9_PLOTS))


# ====================================================================================================== registry and accessors
SCOPE_TEXTS = MappingProxyType({"S7": SCOPE_7, "S8": SCOPE_8, "S9": SCOPE_9})
BLOCK_SCOPE = MappingProxyType({"B7": "S7", "B8": "S8", "B9": "S9"})
PLOT_INFO = MappingProxyType({
    p.plot_id: MappingProxyType({"scope_id": sc.scope_id, "block": sc.block, "title": p.title,
                                 "primary": p.plot_id in {"S7": S7_PRIMARY, "S8": S8_PRIMARY, "S9": S9_PRIMARY}[sc.scope_id]})
    for sc in SCOPE_TEXTS.values() for p in sc.plots})


def scope_text(scope_id: str) -> ScopeText:
    """The ScopeText of 'S7' (IF filters), 'S8' (ADC) or 'S9' (digital processing); a block id 'B7' ... 'B9' is accepted too."""
    key = BLOCK_SCOPE.get(scope_id, scope_id)
    try:
        return SCOPE_TEXTS[key]
    except KeyError:
        raise L.LabRefusal("scope_id", f"unknown scope {scope_id!r} (known: {tuple(SCOPE_TEXTS)})") from None


def plot_text(plot_id: str) -> PlotText:
    """The seven-item PlotText of a plot id of scopes 7-9."""
    info = PLOT_INFO.get(plot_id)
    if info is None:
        raise L.LabRefusal("plot_id", f"unknown plot {plot_id!r} (known: {tuple(PLOT_INFO)})")
    return SCOPE_TEXTS[info["scope_id"]].plot(plot_id)


def plot_ids(scope_id: str, primary_only: bool = False) -> tuple:
    sc = scope_text(scope_id)
    return tuple(p.plot_id for p in sc.plots if not primary_only or PLOT_INFO[p.plot_id]["primary"])


def named_functions() -> tuple:
    """Every 'module.name' of fmcwsim cited by the correspondence tables (a test imports each one)."""
    out = []
    for sc in SCOPE_TEXTS.values():
        for c in sc.correspondence:
            out.extend(c.functions)
    return tuple(dict.fromkeys(out))


# ====================================================================================================== evaluated equation quantities
@dataclass(frozen=True)
class Quantity:
    """A key quantity of a scope equation evaluated for a state: `value` in `unit`, the equation label it belongs to, the fmcwsim function that produced it (`source`);
    `status` EVALUATED or NOT_EVALUATED (with the reason in `note`)."""
    qid: str
    symbol: str
    value: object
    unit: str
    equation: str
    source: str
    status: str = "EVALUATED"
    note: str = ""
    label: str = LABEL


def _q(qid, symbol, value, unit, eq, src, note="") -> Quantity:
    return Quantity(qid, symbol, float(value), unit, eq, src, "EVALUATED", note)


def _qne(qid, symbol, unit, eq, src, reason) -> Quantity:
    return Quantity(qid, symbol, None, unit, eq, src, "NOT_EVALUATED", reason)


def _quantities_s7(st, ex) -> tuple:
    ip = st.if_chain
    out = []
    fb = _fb_max_hz(st)
    eq_beat, eq_cd = "Beat frequency of a target", "Tone through the chain; group delay"
    out.append(_q("fb_max_hz", "f_b,max", fb, "Hz", eq_beat, "dsp_radar.beat_frequency") if fb is not None else _qne("fb_max_hz", "f_b,max", "Hz", eq_beat, "dsp_radar.beat_frequency", "no enabled target"))
    if not ip.enabled:
        for qid, sym, unit, eq, src in (("lpf_mag_db_at_fb", "|H_LP(f_b,max)|", "dB", "Chain transfer", "if_filter.response"), ("lpf_group_delay_s", "tau_g(f_b,max)", "s", eq_cd, "if_filter.response"),
                                        ("lpf_t1pct_s", "t_1%", "s", "First-order step response and settling", "if_filter.settling"), ("lpf_noise_bandwidth_hz", "B_n", "Hz", "White-noise bandwidth", "if_filter.noise_bandwidth")):
            out.append(_qne(qid, sym, unit, eq, src, "the IF chain is disabled"))
    else:
        try:
            lp, hp = _design(st)
        except ValueError as exc:
            return tuple(out) + (_qne("filter_design", "H", "1", "Chain transfer", "if_filter.design", f"design refused: {exc}"),)
        f = fb if fb else 0.0
        r = _flt.response(lp, [f if f > 0.0 else 1.0e-6 * ip.lpf_fc_hz])
        out.append(_q("lpf_mag_db_at_fb", "|H_LP(f_b,max)|", r.mag_db[0], "dB", "Chain transfer", "if_filter.response"))
        out.append(_q("lpf_group_delay_s", "tau_g(f_b,max)", r.group_delay_s[0], "s", eq_cd, "if_filter.response"))
        out.append(_q("lpf_t1pct_s", "t_1%", _flt.settling(lp).t_s_1pct_s, "s", "First-order step response and settling", "if_filter.settling"))
        out.append(_q("lpf_noise_bandwidth_hz", "B_n", _flt.noise_bandwidth(lp).one_sided_hz, "Hz", "White-noise bandwidth", "if_filter.noise_bandwidth"))
        if hp is not None:
            osc = [t for t in _targets(st) if t.motion == "oscillating"]
            if osc:
                fm = min(t.osc_frequency_hz for t in osc)
                out.append(_q("hpf_mag_db_at_fm", "|H_HP(f_m)|", _atten_db(hp, fm), "dB", "High-pass from low-pass", "if_filter.response"))
    if st.adc.enabled and fb is not None:
        out.append(_q("alias_of_fb_hz", "f_a(f_b,max)", float(_aaf.alias_frequency(fb, st.record.fs_hz).alias_hz), "Hz", "Aliasing by the sampler", "if_aaf.alias_frequency"))
    return tuple(out)


def _quantities_s8(st, ex) -> tuple:
    a, r = st.adc, st.record
    eq_s, eq_fs, eq_q, eq_n, eq_sq = "Sampling instants and Nyquist frequency", "Full scale, LSB and code range", "Quantizer", "Quantization noise power and floor", "SQNR of a sine"
    out = [_q("sample_period_s", "T_s", _dsp.observation_time_s(r.fs_hz, 1), "s", eq_s, "dsp_spectrum.observation_time_s"),
           _q("nyquist_hz", "f_N", 0.5 * r.fs_hz, "Hz", eq_s, "(display arithmetic f_s / 2)")]
    fb = _fb_max_hz(st)
    if fb is not None:
        out.append(_q("fb_max_hz", "f_b,max", fb, "Hz", eq_s, "dsp_radar.beat_frequency"))
    if not a.enabled:
        return tuple(out) + (_qne("lsb_v", "Delta", "V", eq_fs, "adc.ADCConfig", "the ADC is disabled"),)
    cfg = _adc_config(st)
    out += [_q("full_scale_v", "FS", cfg.full_scale_v, "V", eq_fs, "adc.ADCConfig.full_scale_v"), _q("lsb_v", "Delta", cfg.step_v, "V", eq_fs, "adc.ADCConfig.step_v"),
            _q("code_count", "N_codes", 2 ** cfg.n_bits, "1", eq_fs, "adc.ADCConfig.n_bits"), _q("code_min", "c_min", cfg.code_min, "1", eq_fs, "adc.ADCConfig.code_min"),
            _q("code_max", "c_max", cfg.code_max, "1", eq_fs, "adc.ADCConfig.code_max"),
            _q("no_overload_amplitude_v", "A_no-overload", _ar.no_overload_sine_amplitude_v(cfg), "V", eq_q, "adc_range.no_overload_sine_amplitude_v"),
            _q("noise_power_v2", "P_q", _adc.uniform_noise_power_v2(cfg), "V^2", eq_n, "adc.uniform_noise_power_v2"),
            _q("noise_psd_v2_per_hz", "S_q", _dsp.quantization_noise_psd_model(cfg.step_v, r.fs_hz, True), "V^2/Hz", eq_n, "dsp_spectrum.quantization_noise_psd_model"),
            _q("sqnr_full_scale_db", "SQNR_FS", _adc.full_scale_sine_sqnr_db(cfg.n_bits), "dB", eq_sq, "adc.full_scale_sine_sqnr_db")]
    rng = ex.get("range_v")
    if rng is None:
        out.append(_qne("range_utilization", "u", "1", "Range use and headroom", "adc_range.saturation_margin", "needs the extremes of the QUANTIZER INPUT (extra 'range_v', after gain error and offset)"))
    else:
        lo_v, hi_v = float(rng[0]), float(rng[1])
        m = _ar.saturation_margin(cfg, hi_v, lo_v)
        out += [_q("range_utilization", "u", (hi_v - lo_v) / cfg.full_scale_v, "1", "Range use and headroom", "adc_range.saturation_margin (limits)"),
                _q("headroom_db", "headroom", m.headroom_db, "dB", "Range use and headroom", "adc_range.saturation_margin")]
    amp = ex.get("amplitude_v")
    if amp is None:
        out.append(_qne("sqnr_sine_db", "SQNR(A)", "dB", eq_sq, "adc.sine_sqnr_db", "needs the sine amplitude (extra 'amplitude_v')"))
    elif not (math.isfinite(float(amp)) and float(amp) > 0.0):
        # VAL2 fix ui-VALF-02: a DC-only beat (CW + real mixer + a static / zero-velocity target) has ZERO swing; adc.sine_sqnr_db needs amplitude_v > 0 (the compute layer already guards it)
        why = "needs a signal with a nonzero swing (the beat of this scene has none: a CW record with a real mixer and a static target is a DC level)"
        out += [_qne("sqnr_sine_db", "SQNR(A)", "dB", eq_sq, "adc.sine_sqnr_db", why), _qne("enob_sinad_form", "ENOB", "bit", "Effective number of bits", "adc_nonideal.enob_from_sinad_db", why)]
    else:
        s_db = _adc.sine_sqnr_db(float(amp), cfg)
        out += [_q("sqnr_sine_db", "SQNR(A)", s_db, "dB", eq_sq, "adc.sine_sqnr_db"),
                _q("enob_sinad_form", "ENOB", _ani.enob_from_sinad_db(s_db), "bit", "Effective number of bits", "adc_nonideal.enob_from_sinad_db", "conditional: a full-scale statement")]
    if a.jitter_sigma_s > 0.0 and fb:
        out.append(_q("jitter_snr_db", "SNR_j", _ani.jitter_snr_db_first_order(fb, a.jitter_sigma_s), "dB", "Clock jitter and aperture", "adc_nonideal.jitter_snr_db_first_order", "first order"))
    if a.aperture_t_a_s > 0.0 and fb:
        out.append(_q("aperture_gain", "g_a(f_b,max)", _ani.aperture_gain(fb, a.aperture_t_a_s), "1", "Clock jitter and aperture", "adc_nonideal.aperture_gain"))
    return tuple(out)


def _quantities_s9(st, ex) -> tuple:
    g, r, d = st.generator, st.record, st.dsp
    c = st.propagation.c_mps
    geo = record_geometry(st)
    lam = _lam_min_m(st)
    out = []
    eq_rc, eq_dop, eq_osc, eq_win, eq_sf = "Range cell, bin spacing and maximum range", "Doppler, velocity cell and unambiguous speed", "Oscillation lines", "Window gain and loss", "SFCW range profile"
    if g.kind in CHIRPS:
        n_kept = geo["samples_per_kept_window"] or geo["samples_per_repetition"]
        t_keep = n_kept / r.fs_hz
        n_fft = d.n_fft if d.n_fft is not None else n_kept
        out.append(_q("range_cell_m", "Delta R", _dr.range_resolution(g.slope_hz_per_s, t_keep, c), "m", eq_rc, "dsp_radar.range_resolution"))
        out.append(_q("range_bin_spacing_m", "delta R", _dr.range_resolution(g.slope_hz_per_s, n_fft / r.fs_hz, c), "m", eq_rc, "dsp_radar.range_resolution", "same function with T = N_FFT / f_s"))
        out.append(_q("r_max_m", "R_max", _dr.max_range(r.fs_hz, g.slope_hz_per_s, iq=(st.mixer.architecture == "iq"), c=c).range_m, "m", eq_rc, "dsp_radar.max_range"))
        out.append(_q("bandwidth_effective_hz", "B_eff", abs(g.slope_hz_per_s) * t_keep, "Hz", eq_rc, "(display arithmetic |S| T_keep)"))
        m = geo["n_repetitions"]
        if m:
            out.append(_q("doppler_cell_hz", "Delta f_D", _st.doppler_resolution_hz(m, g.t_rep_s), "Hz", eq_dop, "dsp_slowtime.doppler_resolution_hz"))
            out.append(_q("velocity_cell_mps", "Delta v", _dr.velocity_resolution(lam, m, g.t_rep_s), "m/s", eq_dop, "dsp_radar.velocity_resolution",
                          "lambda = c / f_max, the SHORTEST wavelength of the sweep (the finest cell; the cell at f_0 is the next row)"))
            out.append(_q("velocity_cell_f0_mps", "Delta v(f_0)", _dr.velocity_resolution(_lam_f0_m(st), m, g.t_rep_s), "m/s", eq_dop, "dsp_radar.velocity_resolution",
                          "lambda = c / f_0, the LONGEST wavelength of the sweep: the cell is larger by f_max / f_0 (the speed axis of the Doppler plots uses the carrier of the kept-window centre)"))
        out.append(_q("v_unambiguous_mps", "v_ua", _dr.doppler_nyquist_velocity(lam, g.t_rep_s), "m/s", eq_dop, "dsp_radar.doppler_nyquist_velocity",
                      "lambda = c / f_max (shortest wavelength: the conservative, smallest limit)"))
        out.append(_q("f_d_unambiguous_hz", "1/(2 T_rep)", _dr.max_unambiguous_doppler_hz(g.t_rep_s), "Hz", eq_dop, "dsp_radar.max_unambiguous_doppler_hz"))
    elif g.kind == "sfcw":
        out.append(_q("sfcw_range_cell_m", "Delta R", _dr.range_resolution_bandwidth(g.sfcw_n_steps * g.sfcw_step_hz, c), "m", eq_sf, "dsp_radar.range_resolution_bandwidth", "c / (2 N Delta f)"))
        out.append(_q("sfcw_unambiguous_m", "R_unamb", _dr.range_resolution_bandwidth(g.sfcw_step_hz, c), "m", eq_sf, "dsp_radar.range_resolution_bandwidth", "c / (2 Delta f)"))
        out.append(_q("v_unambiguous_mps", "v_ua", _dr.doppler_nyquist_velocity(lam, g.t_rep_s), "m/s", eq_dop, "dsp_radar.doppler_nyquist_velocity", "slow time = one sweep"))
    else:
        out.append(_q("doppler_cell_hz", "1/T_obs", _dsp.bin_spacing_hz(r.fs_hz, r.n_samples), "Hz", eq_dop, "dsp_spectrum.bin_spacing_hz"))
        out.append(_q("v_unambiguous_mps", "v_ua", _dr.doppler_nyquist_velocity(lam, 1.0 / r.fs_hz), "m/s", eq_dop, "dsp_radar.doppler_nyquist_velocity", "slow time = one sample"))
        out.append(_qne("range_cell_m", "Delta R", "m", eq_rc, "dsp_radar.range_resolution", "a CW waveform has no sweep: no range cell, no range profile"))
    osc = [t for t in _targets(st) if t.motion == "oscillating"]
    if osc:
        t = min(osc, key=lambda x: x.osc_frequency_hz)
        out.append(_q("f_d_max_hz", "|f_D|max (lambda = c/f_max)", abs(_dr.doppler_from_velocity(t.peak_speed_mps, lam)), "Hz", eq_osc, "dsp_radar.doppler_from_velocity", "at the shortest wavelength of the generator (largest Doppler)"))
        if t.osc_frequency_hz > 0.0:
            o = _dm.observation_conditions(r.t_obs_s, _slow_time_s(st), t.osc_frequency_hz, wavelength_m=lam, amplitude_m=t.osc_amplitude_m)
            out.append(_q("beta_rad", "beta (lambda = c/f_max)", o.beta_rad, "rad", eq_osc, "dsp_motion.observation_conditions",
                       "4 pi x_r / lambda with the SHORTEST wavelength of the sweep: the largest index. For a swept radar every Doppler, wavelength and phase-index figure depends on the instantaneous carrier, "
                       "so the wavelength is stated with each number; the scope-9 plot tables use the kept-window centre"))
            out.append(_q("periods_observed", "T_obs f_m", o.periods, "1", eq_osc, "dsp_motion.observation_conditions", str(o.periods_status)))
            out.append(_q("frequency_resolution_hz", "1/T_obs", o.frequency_resolution_hz, "Hz", eq_osc, "dsp_motion.observation_conditions"))
    wname = d.window
    out.append(_q("window_coherent_gain", "CG", _dw.coherent_gain_closed_form(wname), "1", eq_win, "dsp_window.coherent_gain_closed_form", wname))
    out.append(_q("window_enbw_bins", "ENBW", _dw.enbw_bins_closed_form(wname), "bins", eq_win, "dsp_window.enbw_bins_closed_form", wname))
    out.append(_q("window_loss_db", "L_proc", 10.0 * math.log10(_dw.enbw_bins_closed_form(wname)), "dB", eq_win, "dsp_window.enbw_bins_closed_form", "10 log10 ENBW"))
    n_t, pfa = ex.get("n_train"), ex.get("pfa")
    if n_t is not None and pfa is not None and st.dsp.route == "range_doppler":
        n_g = ex.get("n_guard", 0)
        pair = (lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v, v))
        tr, gd = pair(n_t), pair(n_g)
        n_cells = (2 * (tr[0] + gd[0]) + 1) * (2 * (tr[1] + gd[1]) + 1) - (2 * gd[0] + 1) * (2 * gd[1] + 1)
        out.append(_q("cfar_training_cells", "N", n_cells, "1", "CA-CFAR", "(display arithmetic)"))
        out.append(_q("cfar_alpha", "alpha", _cf.ca_cfar_alpha(n_cells, float(pfa)), "1", "CA-CFAR", "dsp_cfar.ca_cfar_alpha"))
        out.append(_q("cfar_excess_db", "excess", _cf.threshold_excess_db(n_cells, float(pfa)), "dB", "CA-CFAR", "dsp_cfar.threshold_excess_db"))
    return tuple(out)


def equation_values(scope_id: str, state, extras=None) -> tuple:
    """The key quantities of the equations of a scope evaluated for `state` through fmcwsim (see `Quantity`). A quantity whose prerequisites are missing is NOT_EVALUATED with the reason."""
    if not isinstance(state, L.LabState):
        raise L.LabRefusal("state", f"must be a LabState, got {type(state).__name__}")
    ex = {} if extras is None else dict(extras)
    fn = {"S7": _quantities_s7, "S8": _quantities_s8, "S9": _quantities_s9}.get(BLOCK_SCOPE.get(scope_id, scope_id))
    if fn is None:
        raise L.LabRefusal("scope_id", f"unknown scope {scope_id!r} (known: {tuple(SCOPE_TEXTS)})")
    return fn(state, ex)


def quantities_html(quantities) -> str:
    rows = "".join(f"<tr><td>{html.escape(q.qid)}</td><td>{html.escape(q.symbol)}</td><td>{('%.6g' % q.value) if q.value is not None else html.escape('NOT_EVALUATED')}</td>"
                   f"<td>{html.escape(q.unit)}</td><td>{html.escape(q.equation)}</td><td>{html.escape(q.note)}</td></tr>" for q in quantities)
    return f"<table class='lab-quantities'><tr><th>id</th><th>symbol</th><th>value</th><th>unit</th><th>equation</th><th>note</th></tr>{rows}</table>"
