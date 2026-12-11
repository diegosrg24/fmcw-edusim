"""Stage 8.1 - inspection of the sampled IF record (fmcwsim/dsp_record.py). Independent tests. SYNTHETIC.

Scene (EXAMPLE, the scaled Stage 6/7 scene re-stated here as in tests/test_stage7_integration.py): c = 1000 m/s, sawtooth
f0 = 1 kHz, B = 4 kHz, Tc = 10 ms, tau_rx = 0.25 ms, tau_lo = 0.1 ms, one stationary target at 1 m: |f_b| = S (2 R / c +
tau_rx - tau_lo) = 860 Hz. With a UNITY IF chain the Stage 6 output is the Stage 5 difference field, a pure tone A cos(2 pi
f_b t + phi) in the first-ramp window [2.25 ms, 10.1 ms): a sampled record with an EXACT oracle. f_s = 8600 Hz gives 10 samples per
cycle; N = 60 samples at t0 = 2.5 ms are exactly SIX cycles (integer cycles), 2.5 ms + 6 / 860 = 9.48 ms < 10.1 ms.

Independence: every reference is computed here from closed forms (integer-cycle RMS, tone amplitude from the Stage 5 analytic
beat at two instants a quarter period apart, the Stage 7 range limits, exact ramp codes). A module value is never its own
tolerance. Tolerances are DERIVED in the test or labelled EMPIRICAL.
"""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from fmcwsim import adc
from fmcwsim import antenna as an
from fmcwsim import dsp_record as R
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as F
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import stage7 as S7
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)

# ------------------------------------------------------------------------------------------------ scene (EXAMPLE)
C_S = 1000.0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
TAU_RX, TAU_LO = 0.25e-3, 0.1e-3
F0, BW, TC = 1.0e3, 4.0e3, 10e-3
S_CH = BW / TC
LP500 = F.design("butterworth", 4, 500.0)
F_B = S_CH * (2.0 * 1.0 / C_S + TAU_RX - TAU_LO)          # closed form, 860 Hz
FS, N_CYC, T0 = 8600.0, 60, 2.5e-3                         # 10 samples / cycle, 60 samples = 6 cycles


def cfg5(iq=None):
    w = wf.make_waveform(wf.example_scaled("sawtooth"))
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, 0.3, (s3.TargetSpec(1.0, 0.0),), c=C_S, delay_model="exact"),
                         antenna=ANT_SA, chain=EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, MULT, iq, md.DelayConfig(TAU_RX, TAU_LO), ml.LeakageConfig())


UNITY = CAS.IFChain()
CFG_REAL = S6.Stage6Config(chain=UNITY, stage5=cfg5())
CFG_IQ = S6.Stage6Config(chain=UNITY, stage5=cfg5(iq=iqm.IQConfig()))
ADC8 = adc.ADCConfig(8, 8.0)                     # Delta = 16 V / 256 = 1/16 V exactly; |tone| ~ 6 V: no overload


def grid(fs, n, t0):
    return t0 + np.arange(n, dtype=float) / fs


def tone_amplitude():
    """A from the Stage 5 ANALYTIC beat at two instants a quarter period apart (x = a cos + b sin, det = 1), independent of
    Stage 6 / 7 / 8. Checked on a third instant."""
    w = 2.0 * math.pi * F_B
    ta, tc = 4.0e-3, 5.0e-3
    tb = ta + 0.25 / F_B
    d = s5.simulate(CFG_REAL.stage5, np.array([ta, tb, tc])).difference_v
    M = np.array([[math.cos(w * ta), math.sin(w * ta)], [math.cos(w * tb), math.sin(w * tb)]])
    a, b = np.linalg.solve(M, d[:2])
    assert abs(a * math.cos(w * tc) + b * math.sin(w * tc) - d[2]) <= 1e-9
    return float(math.hypot(a, b))


AMP = tone_amplitude()
X_TOL = 1e-9
# X_TOL derivation: phases up to 2 pi f t ~ 60 rad, double rounding of argument and cos is a few eps relative (<~ 1e-13 rad),
# times A ~ 6 V -> ~1e-12 V; 1e-9 V is a > 1000x margin and 7 orders below Delta / 2 = 31 mV.


@pytest.fixture(scope="module")
def r7_real():
    return S7.simulate(CFG_REAL, FS, N_CYC, T0, ADC8)


@pytest.fixture(scope="module")
def r7_iq():
    return S7.simulate(CFG_IQ, FS, N_CYC, T0, ADC8, declared_fb_max_hz=F_B)


def rms(x):
    return math.sqrt(float(np.mean(np.abs(x) ** 2)))


# =========================================================================== 8.1 exact relations, grid, levels (arrays)
def test_arrays_grid_and_exact_relations():
    n, fs, t0 = 200, 1000.0, 0.0125
    rec = R.from_arrays(np.cos(np.arange(n)), fs, t0)
    ref = np.array([t0 + k / fs for k in range(n)])             # python scalar arithmetic, one float per k
    assert np.array_equal(rec.t_s, ref)                          # bit-identical to the Stage 7 expression
    assert rec.N == n and rec.fs == fs
    assert rec.T_obs == n / fs and rec.bin_spacing == fs / n    # exact relations T_obs = N/fs, bin = fs/N
    assert abs(rec.bin_spacing * rec.T_obs - 1.0) <= 2 * EPS     # = 1 / T_obs up to two roundings
    assert rec.valid.all() and rec.valid.size == n
    for a in (rec.samples, rec.t_s, rec.valid):
        assert not a.flags.writeable
    with pytest.raises(ValueError):
        rec.samples[0] = 1.0
    assert rec.t0 == t0 and not rec.is_iq and rec.channels == ("real",)


@pytest.mark.parametrize("n, m", [(64, 5), (200, 7), (1000, 13)])
def test_integer_cycle_tone_closed_forms(n, m):
    """x = A cos(2 pi m k / N) with m whole cycles: mean 0, RMS = A / sqrt 2, peak = A (k = 0), crest = sqrt 2, AC RMS = RMS.
    Tolerance DERIVED: each term has an absolute error <= A * 2 pi m eps (argument rounding, derivative A); the mean of N such
    terms and the RMS of the record inherit it (x4 margin): tol = 8 pi m eps A (relative for the RMS)."""
    a = 3.5
    x = a * np.cos(2.0 * math.pi * m * np.arange(n) / n)
    st = R.from_arrays(x, 1000.0).stats().combined
    tol = 8.0 * math.pi * m * EPS
    assert abs(st.mean) <= tol * a
    assert st.rms == pytest.approx(a / math.sqrt(2.0), rel=tol, abs=0.0)
    assert st.rms_ac == pytest.approx(a / math.sqrt(2.0), rel=tol, abs=0.0)
    assert st.peak == a                                          # k = 0: cos(0) = 1 exactly
    assert st.crest_factor == pytest.approx(math.sqrt(2.0), rel=tol, abs=0.0)
    assert st.n_saturated == 0 and st.saturation_fraction == 0.0
    # negative control with a CLOSED FORM: (m + 1/2) cycles give a DC of exactly A / N
    # (mean cos(theta k) = (1/N) Re[(1 - e^{j N theta}) / (1 - e^{j theta})] = (1/N) sin(theta/2) / sin(theta/2) for N theta = 2 pi (m + 1/2)).
    y = a * np.cos(2.0 * math.pi * (m + 0.5) * np.arange(n) / n)
    dc = R.from_arrays(y, 1000.0).stats().combined.mean
    assert dc == pytest.approx(a / n, rel=1e-9) and abs(dc) > 100 * tol * a


def test_dc_offset_and_ac_rms_closed_form():
    n, m, c, a = 400, 9, 0.75, 2.0
    x = c + a * np.cos(2.0 * math.pi * m * np.arange(n) / n + 0.3)
    st = R.from_arrays(x, 500.0).stats().combined
    tol = 8.0 * math.pi * m * EPS
    assert st.mean == pytest.approx(c, abs=tol * (a + c))
    assert st.rms == pytest.approx(math.sqrt(c * c + a * a / 2.0), rel=tol)
    assert st.rms_ac == pytest.approx(a / math.sqrt(2.0), rel=tol * 4)       # sqrt(rms^2 - mean^2): conditioning x4
    assert st.crest_factor == pytest.approx(st.peak / st.rms, rel=1e-15)


def test_complex_exponential_closed_forms_and_iq_flag():
    n, m, a = 128, 11, 1.5
    z = a * np.exp(2j * math.pi * m * np.arange(n) / n + 0.4j)
    rec = R.from_arrays(z, 2000.0)
    st = rec.stats().combined
    tol = 8.0 * math.pi * m * EPS
    assert rec.is_iq and rec.channels == ("i", "q")
    assert abs(st.mean) <= tol * a                               # whole cycles
    assert st.rms == pytest.approx(a, rel=tol) and st.peak == pytest.approx(a, rel=tol) and st.crest_factor == pytest.approx(1.0, abs=4 * tol)
    assert rec.samples.dtype == np.complex128


def test_constant_and_zero_records():
    st = R.from_arrays(np.full(32, -0.5), 100.0).stats().combined
    assert st.mean == -0.5 and st.rms == 0.5 and st.rms_ac == 0.0 and st.crest_factor == 1.0
    assert st.n_levels_occupied == 1 and st.occupancy_fraction is None and st.n_codes_total is None
    z = R.from_arrays(np.zeros(8), 100.0).stats().combined
    assert z.rms == 0.0 and math.isnan(z.crest_factor)           # 0 / 0 is UNDEFINED, not 1 and not an exception


def test_arrays_are_never_certified():
    rec = R.from_arrays(np.cos(np.arange(16.0)), 1000.0)
    st = rec.input_status
    assert not rec.input_certified and st.source == "arrays"
    assert st.nyquist_status == "NOT_EVALUATED" and math.isnan(st.analog_error_bound_max_v) and math.isnan(st.bound_over_half_lsb)
    assert st.validity_7_3 == "NOT_EVALUATED" and st.n_warm_up is None
    joined = " ".join(st.reasons_not_certified)
    assert "Nyquist" in joined and "UNKNOWN" in joined
    assert rec.stats().input_certified is False                  # carried by the derived result
    assert "input_certified = False" in rec.summary()


# =============================================================================================== level histogram, codes
def test_ramp_hits_every_code_once_and_occupancy_is_one():
    """x_k = (k + 0.2) Delta for the 256 codes of an 8-bit bipolar converter: each code exactly once (closed form: round
    (k + 0.2) = k), levels = codes * Delta, occupancy = 256 / 2^8 = 1, span = 255.0 LSB."""
    cfg = adc.ADCConfig(8, 1.0)                      # Delta = 2 / 256 = 2^-7 exactly
    d = 2.0 ** -7
    k = np.arange(-128, 128)
    out = adc.quantize((k + 0.2) * d, cfg)
    rec = R.from_adc_output(out, 1000.0)
    st = rec.stats().combined
    assert np.array_equal(st.counts, np.ones(256, dtype=int))
    assert np.array_equal(st.levels, k * d)                                   # sorted distinct levels = code * Delta
    assert st.n_levels_occupied == 256 and st.n_codes_total == 256 and st.occupancy_fraction == 1.0
    assert st.span_lsb == 255.0 and rec.delta_v["real"] == d
    assert np.array_equal(rec.samples, rec.codes["real"] * rec.delta_v["real"])      # levels = codes * Delta
    assert not rec.input_certified and rec.input_status.source == "adc_output"


def test_histogram_counts_sum_to_n_and_tone_occupancy_bound():
    cfg = adc.ADCConfig(8, 8.0)
    n, m, a = 600, 17, 5.0
    x = a * np.cos(2.0 * math.pi * m * np.arange(n) / n + 0.123)
    rec = R.from_adc_output(adc.quantize(x, cfg), 1000.0)
    st = rec.stats().combined
    assert int(st.counts.sum()) == n and st.levels.size == st.n_levels_occupied
    assert np.all(np.diff(st.levels) > 0)
    # closed-form upper bound on the codes a tone of amplitude A can reach: floor(A/Delta + 1/2) on each side + 0
    delta = 16.0 / 256.0
    assert st.n_levels_occupied <= 2 * math.floor(a / delta + 0.5) + 1
    assert st.occupancy_fraction == st.n_levels_occupied / 256 and 0.0 < st.occupancy_fraction < 1.0


# ====================================================================================== Stage 7: grid, levels, RMS
def test_stage7_real_record_grid_levels_and_bit_identity(r7_real):
    rec = R.from_stage7(r7_real)
    ch = r7_real.channel("real")
    t = grid(FS, N_CYC, T0)
    assert np.array_equal(rec.t_s, t) and np.array_equal(rec.t_s, r7_real.grid.t_s)           # bit-identical
    assert rec.N == N_CYC and rec.fs == FS and rec.T_obs == N_CYC / FS and rec.bin_spacing == FS / N_CYC
    delta = 16.0 / 2 ** 8                                                                     # FS / 2^N, closed form
    assert rec.delta_v["real"] == delta == ADC8.step_v
    assert np.array_equal(rec.samples, ch.codes * delta)                                       # levels = codes * Delta
    assert np.array_equal(rec.samples, ch.level_v) and rec.samples.dtype == np.float64
    assert np.array_equal(rec.x_ref_v["real"], ch.x_v)                                         # explicit reference only
    assert np.max(np.abs(rec.samples - rec.x_ref_v["real"])) <= delta / 2 + 1e-15              # |e| <= Delta/2 (no overload)
    assert rec.selection.start == 0 and rec.selection.stop == N_CYC and rec.selection.n_excluded_before == 0


def test_stage7_real_record_rms_is_a_over_sqrt2(r7_real):
    """Six whole cycles: RMS(x_ref) = A / sqrt 2 and mean = 0 to X_TOL (analytic Stage 5 amplitude A); the quantized levels
    differ by the quantization error e: |RMS(y) - RMS(x)| <= RMS(e) <= Delta / 2 (triangle inequality in the RMS norm, exact),
    |mean(y)| <= |mean(x)| + Delta / 2. Both bounds are tightened to the ACTUAL error (RMS(e), |mean(e)|)."""
    rec = R.from_stage7(r7_real)
    st = rec.stats().combined
    x = rec.x_ref_v["real"]
    e = rec.samples - x
    # 6 whole cycles, 10 samples per cycle: mean(cos^2) = 1/2 and mean(cos) = 0 EXACTLY; pointwise error <= X_TOL bounds both
    assert abs(rms(x) - AMP / math.sqrt(2.0)) <= X_TOL
    assert abs(float(np.mean(x))) <= X_TOL
    assert abs(st.rms - rms(x)) <= rms(e) + 1e-15 and rms(e) <= rec.delta_v["real"] / 2 + 1e-15
    assert abs(st.mean) <= abs(float(np.mean(e))) + X_TOL
    assert st.rms == pytest.approx(AMP / math.sqrt(2.0), abs=rec.delta_v["real"] / 2)
    d = rec.delta_v["real"]
    # 10 samples per cycle: the largest |sample| of A cos(theta_k) is >= A cos(pi / 10) for ANY phase (the nearest sample is at
    # most half a step, pi / 10 rad, from the crest); quantization moves a level by <= Delta / 2
    assert AMP * math.cos(math.pi / 10) - d / 2 <= st.peak <= AMP + d / 2
    assert st.crest_factor == st.peak / st.rms                                                # definition
    assert math.sqrt(2.0) * math.cos(math.pi / 10) - 0.05 <= st.crest_factor <= math.sqrt(2.0) + 0.05
    assert st.n_saturated == 0 and st.saturation_fraction == 0.0
    assert st.occupancy_fraction == st.n_levels_occupied / 256 and st.n_codes_total == 256


def test_stage7_iq_record_is_i_plus_jq(r7_iq):
    rec = R.from_stage7(r7_iq)
    ci, cq = r7_iq.channel("i"), r7_iq.channel("q")
    z = ci.level_v + 1j * cq.level_v
    assert rec.is_iq and rec.channels == ("i", "q") and np.array_equal(rec.samples, z)
    assert rec.samples.dtype == np.complex128
    zref = s5.simulate(CFG_IQ.stage5, grid(FS, N_CYC, T0)).complex_difference_v               # Stage 5 analytic z (independent)
    assert np.max(np.abs(rec.x_ref_v["i"] + 1j * rec.x_ref_v["q"] - zref)) <= X_TOL           # Stage 7 reference = Stage 5 z
    st = rec.stats()
    # |z| = A for the ideal quadrature beat of a stationary target; RMS norm: |rms(z_q) - rms(z)| <= rms(e_z) <= Delta / sqrt 2
    assert rms(zref) == pytest.approx(AMP, abs=X_TOL)
    d = rec.delta_v["i"]
    assert abs(st.combined.rms - rms(zref)) <= d / math.sqrt(2.0) + X_TOL
    assert abs(st.combined.mean) <= d / math.sqrt(2.0) + X_TOL                                 # whole cycles: DC = quantization only
    assert {c.name for c in st.channels} == {"i", "q"} and st.combined.name == "z"
    for c in st.channels:                                                                      # each real channel: RMS = A / sqrt 2
        # whole cycles, 10 samples per cycle: mean(cos^2) = mean(sin^2) = 1/2 exactly for x_ref, so |RMS(y) - A/sqrt 2| <= RMS(e) <= Delta/2
        assert abs(c.rms - AMP / math.sqrt(2.0)) <= d / 2 + X_TOL
    assert rec.input_status.nyquist_status == "SATISFIED" and rec.input_certified            # declared f_b,max = 860 <= fs/2 = 4300


# =============================================================================================== saturation fraction
def test_saturation_fraction_against_closed_form_range():
    """4-bit bipolar V_ref = 2 V: Delta = 0.25 V, no-overload range [(c_min - 1/2) Delta, (c_max + 1/2) Delta) = [-2.125,
    1.875) V (the 7.1 convention). The expected count is taken from the Stage 5 x_ref against those limits."""
    cfg = adc.ADCConfig(4, 2.0)
    r7 = S7.simulate(CFG_REAL, FS, N_CYC, T0, cfg)
    rec = R.from_stage7(r7)
    x = r7.channel("real").x_v
    lo, hi = (-8 - 0.5) * 0.25, (7 + 0.5) * 0.25
    expected = int(np.count_nonzero((x < lo) | (x >= hi)))
    assert expected > 0 and expected < N_CYC
    st = rec.stats().combined
    assert st.n_saturated == expected and st.saturation_fraction == expected / N_CYC
    assert rec.input_status.n_saturated == expected and not rec.input_certified
    assert any("saturated" in r for r in rec.input_status.reasons_not_certified)
    # the saturated levels sit at the extreme codes -8 / 7 (clip), closed form
    assert np.all(np.isin(rec.samples[(x < lo)], [-2.0])) and np.all(np.isin(rec.samples[x >= hi], [1.75]))


def test_iq_saturation_fraction_counts_any_channel():
    cfg = adc.ADCConfig(4, 2.0)
    r7 = S7.simulate(CFG_IQ, FS, N_CYC, T0, cfg, declared_fb_max_hz=F_B)
    rec = R.from_stage7(r7)
    xi, xq = r7.channel("i").x_v, r7.channel("q").x_v
    lo, hi = -2.125, 1.875
    sat = (xi < lo) | (xi >= hi) | (xq < lo) | (xq >= hi)
    assert rec.stats().combined.n_saturated == int(sat.sum()) and rec.stats().saturation_fraction_any == sat.sum() / N_CYC
    assert rec.input_status.n_saturated == int(sat.sum())


# ============================================================ certification: one factor at a time from a certified baseline
def test_baseline_is_certified(r7_iq):
    rec = R.from_stage7(r7_iq)
    assert rec.input_certified and rec.input_status.reasons_not_certified == ()
    assert rec.input_status.bound_over_half_lsb <= 1.0 and rec.input_status.n_saturated == 0
    assert rec.input_status.n_warm_up == 0 and rec.input_status.nyquist_at_boundary is False


@pytest.mark.parametrize("fb_declared, word", [(5000.0, "VIOLATED"),        # f_s = 8600 < 2 f_b,max = 10000
                                               (4300.0, "BOUNDARY")])      # f_s == 2 f_b,max exactly: SATISFIED but at the boundary
def test_nyquist_not_satisfied_or_at_boundary_decertifies(fb_declared, word):
    r7 = S7.simulate(CFG_IQ, FS, N_CYC, T0, ADC8, declared_fb_max_hz=fb_declared)
    rec = R.from_stage7(r7)
    assert not rec.input_certified
    assert any(word in s for s in rec.input_status.reasons_not_certified)
    assert rec.input_status.nyquist_status == ("VIOLATED" if word == "VIOLATED" else "SATISFIED")


def test_nyquist_not_evaluated_decertifies(r7_real):
    rec = R.from_stage7(r7_real)                        # real route without cfg6.aaf: no f_b,max
    assert rec.input_status.nyquist_status == "NOT_EVALUATED" and not rec.input_certified


@pytest.mark.parametrize("ratio, certified", [(1.0, True), (1.0 + 1e-9, False), (math.nan, False), (0.0, True)])
def test_bound_over_half_lsb_threshold(r7_iq, ratio, certified):
    """bound_over_half_lsb = 1 exactly is certified (the bound equals Delta/2), above it or UNKNOWN (NaN) is not. The Stage 7
    result is modified by dataclasses.replace to place the ratio on each side of the limit."""
    def mod(ch):
        b = ratio * 0.5 * ch.adc_config.step_v if math.isfinite(ratio) else math.nan
        return dataclasses.replace(ch, analog_error_bound_max_v=b, bound_over_half_lsb=ratio)
    res = dataclasses.replace(r7_iq, channels=tuple(mod(c) for c in r7_iq.channels))
    rec = R.from_stage7(res)
    assert rec.input_certified is certified
    if not certified:
        assert any("bound_over_half_lsb" in s for s in rec.input_status.reasons_not_certified)
    if math.isnan(ratio):
        assert any("UNKNOWN" in s for s in rec.input_status.reasons_not_certified)


@pytest.mark.parametrize("nan_channel", [0, 1])
@pytest.mark.parametrize("what", ["ratio", "bound_v", "both"])
def test_one_unknown_channel_bound_is_unknown_not_the_finite_one(r7_iq, nan_channel, what):
    """Finding C6: Python's max((0.5, nan)) is ORDER dependent (0.5 when nan is second); an UNKNOWN bound on ONE channel must make the
    pair UNKNOWN (NaN) and decertify, whichever channel holds the NaN. The finite channel is deliberately <= 1 (certifiable by itself)."""
    chs = list(r7_iq.channels)
    kw = {}
    if what in ("ratio", "both"):
        kw["bound_over_half_lsb"] = math.nan
    if what in ("bound_v", "both"):
        kw["analog_error_bound_max_v"] = math.nan
    chs[nan_channel] = dataclasses.replace(chs[nan_channel], **kw)
    other = 1 - nan_channel
    chs[other] = dataclasses.replace(chs[other], bound_over_half_lsb=0.5, analog_error_bound_max_v=0.5 * chs[other].adc_config.step_v / 2.0)
    rec = R.from_stage7(dataclasses.replace(r7_iq, channels=tuple(chs)))
    st = rec.input_status
    if what in ("ratio", "both"):
        assert math.isnan(st.bound_over_half_lsb) and not rec.input_certified
        assert any("UNKNOWN" in s for s in st.reasons_not_certified)
    else:
        assert st.bound_over_half_lsb == 0.5            # the ratio itself is known on both channels
    if what in ("bound_v", "both"):
        assert math.isnan(st.analog_error_bound_max_v)   # never the finite channel's value


def test_bound_is_the_worst_channel(r7_iq):
    ci, cq = r7_iq.channels
    res = dataclasses.replace(r7_iq, channels=(dataclasses.replace(ci, bound_over_half_lsb=0.1, analog_error_bound_max_v=0.1 * 0.03125),
                                               dataclasses.replace(cq, bound_over_half_lsb=3.0, analog_error_bound_max_v=3 * 0.03125)))
    st = R.from_stage7(res).input_status
    assert st.bound_over_half_lsb == 3.0 and st.analog_error_bound_max_v == 3 * 0.03125 and not R.from_stage7(res).input_certified


# ============================================================================== masked samples, runs, I/Q validity
def test_masked_samples_need_an_explicit_valid_run():
    """t0 = 0, f_s = 8600: Stage 6 masks samples 0 and 86 (outside its domain). Without `run` the record is refused (named
    parameter); an explicit contiguous valid run is taken as the Stage 7 SLICE (bit-identical t_s), never filled."""
    r7 = S7.simulate(CFG_REAL, FS, 100, 0.0, ADC8, masked_policy="flag")
    valid = r7.channel("real").valid
    bad = np.flatnonzero(~valid)
    assert bad.size >= 2
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(r7)
    assert e.value.parameter == "run" and "explicit contiguous valid run" in str(e.value) and f"{bad.size} of 100" in str(e.value)
    a, b = int(bad[0]) + 1, int(bad[1])                 # the valid stretch between the two masked samples
    rec = R.from_stage7(r7, run=(a, b))
    assert rec.N == b - a and np.array_equal(rec.t_s, r7.grid.t_s[a:b]) and rec.T_obs == (b - a) / FS
    assert np.array_equal(rec.samples, r7.channel("real").level_v[a:b]) and np.all(np.isfinite(rec.samples))
    s = rec.selection
    assert (s.start, s.stop, s.n_stage7, s.n_excluded_before, s.n_excluded_after) == (a, b, 100, a, 100 - b)
    assert rec.input_status.n_masked_stage7 == bad.size
    assert any("explicit run" in w for w in rec.warnings)
    # a run that contains a masked sample is refused (never repaired), also at its edges
    for bad_run in [(0, 10), (int(bad[1]), int(bad[1]) + 5), (a, int(bad[1]) + 1), (0, 100)]:
        with pytest.raises(R.Stage8Refusal) as e:
            R.from_stage7(r7, run=bad_run)
        assert e.value.parameter == "run"
    assert np.array_equal(R.from_stage7(r7, run=(int(bad[1]) + 1, 100)).samples, r7.channel("real").level_v[int(bad[1]) + 1:100])


@pytest.mark.parametrize("run", [(5, 5), (7, 3), (-1, 10), (0, 61), (0, 60.0), ("a", 3), (3,), 5, (2, 3), (True, 10)])
def test_bad_runs_refused(r7_real, run):
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(r7_real, run=run)
    assert e.value.parameter == "run"


def test_valid_run_boundaries_accepted(r7_real):
    assert R.from_stage7(r7_real, run=(0, 60)).N == 60
    r = R.from_stage7(r7_real, run=(58, 60))
    assert r.N == 2 and np.array_equal(r.t_s, r7_real.grid.t_s[58:60])


def test_mixed_iq_validity_refused(r7_iq):
    ci, cq = r7_iq.channels
    v = np.array(ci.valid, copy=True)
    v[10] = False
    res = dataclasses.replace(r7_iq, channels=(dataclasses.replace(ci, valid=v), cq))
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(res)
    assert e.value.parameter == "iq_valid"
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(res, run=(20, 40))                # even a run away from the mismatch: the pair is not defined as a whole
    assert e.value.parameter == "iq_valid"


def test_stage7_grid_must_be_bit_identical(r7_real):
    t = np.array(r7_real.grid.t_s, copy=True)
    t[7] = np.nextafter(t[7], np.inf)                    # ONE ulp off the Stage 7 grid
    res = dataclasses.replace(r7_real, grid=dataclasses.replace(r7_real.grid, t_s=t))
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(res)
    assert e.value.parameter == "grid"


def test_from_stage7_rejects_foreign_objects():
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(SimpleNamespace())
    assert e.value.parameter == "result"


# ====================================================================================================== warm-up
CFG_LP = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5(), output_tolerance_v=1.0,
                         aaf=S6.AAFSpec(fs_hz=2.0 ** 17, band_of_interest_hz=(0.0, 400.0), range_of_interest_m=1.0))
FS_LP, N_LP, T0_LP = 2.0 ** 17, 900, 3.0e-3


@pytest.fixture(scope="module")
def r7_lp():
    return S7.simulate(CFG_LP, FS_LP, N_LP, T0_LP, adc.ADCConfig(12, 64.0))


def test_warm_up_is_counted_and_excluded_explicitly(r7_lp):
    """Stage 6 flags the first samples (chain at rest at t0). Included: n_warm_up > 0 decertifies. exclude_warm_up starts
    the record after the LAST flagged sample (flags re-derived here from Stage 6 directly), t_s = Stage 7 grid slice."""
    flags = np.asarray(S6.simulate(CFG_LP, grid(FS_LP, N_LP, T0_LP)).deterministic.warm_up, dtype=bool)
    assert flags.any() and not flags.all()
    last = int(np.flatnonzero(flags)[-1])
    inc = R.from_stage7(r7_lp)
    assert inc.input_status.n_warm_up == int(flags.sum()) and not inc.input_certified
    assert any("warm-up" in s for s in inc.input_status.reasons_not_certified)
    assert inc.input_status.nyquist_status == "SATISFIED" and inc.input_status.bound_over_half_lsb <= 1.0     # warm-up is the ONLY cause
    assert len(inc.input_status.reasons_not_certified) == 1
    exc = R.from_stage7(r7_lp, exclude_warm_up=True)
    assert exc.selection.start == last + 1 and exc.N == N_LP - last - 1 and exc.selection.excluded_warm_up
    assert np.array_equal(exc.t_s, r7_lp.grid.t_s[last + 1:]) and exc.input_status.n_warm_up == 0
    assert exc.input_certified and exc.input_status.reasons_not_certified == ()
    assert np.array_equal(exc.samples, r7_lp.channel("real").level_v[last + 1:])


def test_exclude_warm_up_refused_without_flag(r7_real):
    fake = SimpleNamespace(deterministic=SimpleNamespace(), t_s=r7_real.stage6.t_s)       # a block without a warm-up flag
    res = dataclasses.replace(r7_real, stage6=fake)
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(res, exclude_warm_up=True)
    assert e.value.parameter == "exclude_warm_up"
    rec = R.from_stage7(res)                                                              # without the request: UNKNOWN, warned
    assert rec.input_status.n_warm_up is None and any("UNKNOWN" in w for w in rec.warnings)
    # finding C4: an UNKNOWN warm-up count must not leave the record certified (an uncertain quantity is never promoted)
    assert rec.input_certified is False
    assert any("n_warm_up UNKNOWN" in s for s in rec.input_status.reasons_not_certified)


def test_exclude_warm_up_leaves_too_short_run_refused():
    cfg = dataclasses.replace(CFG_LP)
    r7 = S7.simulate(cfg, FS_LP, 300, T0_LP, adc.ADCConfig(12, 64.0))      # 300 samples: all of them are warm-up here
    flags = np.asarray(S6.simulate(cfg, grid(FS_LP, 300, T0_LP)).deterministic.warm_up, dtype=bool)
    assert flags.all()
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(r7, exclude_warm_up=True)
    assert e.value.parameter == "run"


# ================================================================================================== Stage 7.3 validity
def test_validity_7_3_follows_the_noise_model(r7_real):
    """alpha = Delta / sigma: alpha = 1 and 2 are inside the 5 % validity threshold alpha <= 2.178 of 7.3, alpha = 10 is outside
    (OUT_OF_VALIDITY), no sigma -> NOT_EVALUATED; I/Q: the WORST channel wins."""
    d = ADC8.step_v
    assert R.from_stage7(r7_real).input_status.validity_7_3 == "NOT_EVALUATED"
    for alpha, expect in [(1.0, "VALID"), (2.0, "VALID"), (10.0, "OUT_OF_VALIDITY")]:
        st = R.from_stage7(r7_real, analog_noise_sigma_v=d / alpha).input_status
        assert st.validity_7_3 == expect and st.analog_noise_sigma_v == {"real": d / alpha}
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(r7_real, analog_noise_sigma_v=-1.0)
    assert e.value.parameter == "analog_noise_sigma_v"
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_stage7(r7_real, analog_noise_sigma_v=(1.0, 2.0))
    assert e.value.parameter == "analog_noise_sigma_v"


def test_validity_7_3_iq_worst_channel(r7_iq):
    d = ADC8.step_v
    assert R.from_stage7(r7_iq, analog_noise_sigma_v=(d, d)).input_status.validity_7_3 == "VALID"
    assert R.from_stage7(r7_iq, analog_noise_sigma_v=(d, d / 10)).input_status.validity_7_3 == "OUT_OF_VALIDITY"
    assert R.from_stage7(r7_iq, analog_noise_sigma_v=d).input_status.analog_noise_sigma_v == {"i": d, "q": d}
    # the 7.3 status is carried but is not one of the four certification criteria
    assert R.from_stage7(r7_iq, analog_noise_sigma_v=(d, d / 10)).input_certified


def test_validity_7_3_adc_output_and_arrays_without_adc():
    cfg = adc.ADCConfig(8, 8.0)
    x = 5.0 * np.cos(2 * math.pi * 7 * np.arange(64) / 64)
    out = adc.quantize(x, cfg)
    d = cfg.step_v
    assert R.from_adc_output(out, 1000.0, analog_noise_sigma_v=d).input_status.validity_7_3 == "VALID"
    assert R.from_adc_output(out, 1000.0).input_status.validity_7_3 == "NOT_EVALUATED"
    assert R.from_arrays(x, 1000.0).input_status.validity_7_3 == "NOT_EVALUATED"


# =========================================================================================================== refusals
@pytest.mark.parametrize("x, parameter", [
    (np.array([1.0, np.nan, 2.0]), "x"), (np.array([1.0, np.inf, 2.0]), "x"), (np.array([1.0 + 1j, np.nan * 1j]), "x"),
    (np.array([1.0]), "x"), (np.array([]), "x"), (np.zeros((4, 2)), "x"), (np.array([True, False, True]), "x"),
    (np.array(["a", "b"]), "x"), ([1.0, None, 2.0], "x"),
    # finding C1: the data underneath a numpy mask are never used silently (finite data, a mask on one sample, and a fully
    # unmasked masked array: the TYPE is refused, not only masked content)
    (np.ma.masked_array(np.arange(8.0), mask=[0, 1, 0, 0, 0, 0, 0, 0]), "x"),
    (np.ma.masked_array(np.arange(8.0), mask=False), "x"),
    (np.ma.masked_array(np.arange(8.0) * (1 + 1j), mask=[1, 0, 0, 0, 0, 0, 0, 0]), "x")])
def test_from_arrays_refuses_bad_samples(x, parameter):
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_arrays(x, 1000.0)
    assert e.value.parameter == parameter and isinstance(e.value, ValueError)


@pytest.mark.parametrize("fs", [0.0, -1.0, math.nan, math.inf, True, "1000", None])
def test_from_arrays_refuses_bad_fs(fs):
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_arrays(np.ones(8), fs)
    assert e.value.parameter == "fs"


@pytest.mark.parametrize("t0", [math.nan, math.inf, True, "0"])
def test_from_arrays_refuses_bad_t0(t0):
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_arrays(np.ones(8), 1000.0, t0)
    assert e.value.parameter == "t0"


def test_non_uniform_grid_refused_and_tolerance_is_derived():
    """The caller's t_s must equal t0 + k/f_s within 4 eps max|t| (two independent float evaluations of the same instants differ
    by <= 2 ulp(t) <= 2 eps |t|; x2 margin). Jitter far above it, a dropped sample, a stretched grid are refused; the exact
    grid and a 3-ulp perturbation are accepted (negative control)."""
    n, fs, t0 = 100, 1000.0, 1.0
    t = grid(fs, n, t0)
    tol = 4 * EPS * float(np.max(np.abs(t)))
    assert R.from_arrays(np.ones(n), fs, t0, t_s=t).N == n
    ok = t + 3 * EPS * t
    assert R.from_arrays(np.ones(n), fs, t0, t_s=ok).N == n
    for bad in (t + np.where(np.arange(n) == 40, 1e-6, 0.0), t + 20 * EPS * t * (np.arange(n) % 2), np.delete(np.append(t, t[-1] + 1 / fs), 5),
                t0 + np.arange(n) / (fs * (1 + 1e-9)), t[::-1].copy(), np.cumsum(np.r_[t0, np.full(n - 1, 1 / fs)]) + 1e-9):
        with pytest.raises(R.Stage8Refusal) as e:
            R.from_arrays(np.ones(n), fs, t0, t_s=bad)
        assert e.value.parameter == "t_s"
    assert 20 * EPS * float(np.max(t)) > tol                                           # the perturbation really exceeds the tolerance
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_arrays(np.ones(n), fs, t0, t_s=np.full(n, math.nan))
    assert e.value.parameter == "t_s"
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_arrays(np.ones(n), fs, t0, t_s=t.astype(np.float32))
    assert e.value.parameter == "t_s"


def test_adc_output_refusals():
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_adc_output(np.ones(8), 1000.0)
    assert e.value.parameter == "adc_out"
    o1 = adc.quantize(np.ones(8), ADC8)
    o2 = adc.quantize(np.ones(9), ADC8)
    with pytest.raises(R.Stage8Refusal) as e:
        R.from_adc_output((o1, o2), 1000.0)
    assert e.value.parameter == "adc_out"
    rec = R.from_adc_output((o1, adc.quantize(-np.ones(8), ADC8)), 1000.0)
    assert rec.is_iq and np.array_equal(rec.samples, o1.level_v - 1j * o1.level_v) and rec.stats().combined.name == "z"


def test_stats_levels_are_the_samples():
    rec = R.from_arrays(np.arange(10.0), 10.0)
    assert rec.levels is rec.samples
    s = rec.summary()
    assert "f_s = 10 Hz" in s and "N = 10" in s

