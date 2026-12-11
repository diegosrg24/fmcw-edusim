"""Stage 7.2 - sampling and quantization of the Stage 6 output (fmcwsim/stage7.py). Independent tests. SYNTHETIC.

Scene (EXAMPLE, the scaled Stage 6 scene, re-stated here as in tests/test_stage6_integration.py): c = 1000 m/s, audio-range
carrier, sawtooth f0 = 1 kHz, B = 4 kHz, Tc = 10 ms, tau_rx = 0.25 ms, tau_lo = 0.1 ms, one stationary target at 1 m:
|f_b| = S (2 R / c + tau_rx - tau_lo) = 4e5 * 2.15e-3 = 860 Hz (closed form re-derived below). With a UNITY IF chain the
Stage 6 output is exactly the Stage 5 difference field (6.3 real route), which for t in the first ramp window
[s0, s1) = [2.25 ms, 10.1 ms) is a pure tone A cos(2 pi f_b t + phi) with a constant envelope: that makes the
sampler an exact oracle (an aliased tone, quantized).

Independence: every reference is computed HERE from closed forms (tone fit, folding formula via math.fmod, exact tie
distances), from scipy (Butterworth fold fraction) or from a direct call of the SAME lower block with the test's own
grid; a module value is never its own tolerance. Tolerances are DERIVED in the test or labelled EMPIRICAL.
"""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import integrate, signal

from fmcwsim import adc
from fmcwsim import antenna as an
from fmcwsim import if_aaf as AAF
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as F
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import provenance
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import stage7 as S7
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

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
S0_WIN, S1_WIN = 2.0 * 1.0 / C_S + TAU_RX, TC + TAU_LO      # first-ramp window of the 1 m target: [2.25 ms, 10.1 ms)
LP500 = F.design("butterworth", 4, 500.0)


def cfg5(targets=((1.0, 0.0),), iq=None, kind="sawtooth"):
    w = wf.make_waveform(wf.example_scaled(kind))
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, 0.3, tuple(s3.TargetSpec(R, v) for R, v in targets),
                                                c=C_S, delay_model="exact"), antenna=ANT_SA, chain=EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, MULT, iq, md.DelayConfig(TAU_RX, TAU_LO), ml.LeakageConfig())


def fb_of(R):
    """|f_b| = S (2 R / c + tau_rx - tau_lo): closed form re-derived here (R6.0-20)."""
    return S_CH * (2.0 * R / C_S + TAU_RX - TAU_LO)


UNITY = CAS.IFChain()
CFG_UNITY = S6.Stage6Config(chain=UNITY, stage5=cfg5())
ADC8 = adc.ADCConfig(8, 8.0)                  # V_ref = 8 V (power of two), N = 8, Delta = 1/16 V; |tone| ~ 6 V: no overload
F_B = fb_of(1.0)
T0 = 2.5e-3


def cfg_aaf(fs, chain=LP500, extra=(), tol=1.0e3, rng=1.0):
    """LP500 chain + AAF declaration at the SAME f_s; tol = refusal threshold of the Stage 6 block (an input of the
    block: at f_s ~ kHz the certified FOH bound is large and is REPORTED, not hidden)."""
    return S6.Stage6Config(chain=chain, stage5=cfg5(), output_tolerance_v=tol,
                           aaf=S6.AAFSpec(fs_hz=fs, band_of_interest_hz=(0.0, 400.0), range_of_interest_m=rng,
                                          extra_components=tuple(extra)))


def grid(fs, n, t0=T0):
    """The test's own instants (the same float expression as if_aaf.ideal_sample, re-stated)."""
    return t0 + np.arange(n, dtype=float) / fs


def n_in_window(fs, t0=T0):
    return int((S1_WIN - 2e-4 - t0) * fs)         # every sample inside the pure-tone window, 0.2 ms margin


def eq_nan(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def tone_fit(f, ta=4.0e-3):
    """x(t) = a cos(w t) + b sin(w t) solved EXACTLY from the Stage 5 difference field at two instants a quarter period
    apart (det = sin(pi/2) = 1), checked on a third instant. A = hypot(a, b), phi = atan2(-b, a)."""
    w = 2.0 * math.pi * f
    tb = ta + 0.25 / f
    tc = 5.0e-3
    d = s5.simulate(CFG_UNITY.stage5, np.array([ta, tb, tc])).difference_v
    M = np.array([[math.cos(w * ta), math.sin(w * ta)], [math.cos(w * tb), math.sin(w * tb)]])
    a, b = np.linalg.solve(M, d[:2])
    assert abs(a * math.cos(w * tc) + b * math.sin(w * tc) - d[2]) <= 1e-9       # DERIVED: pure tone in the window
    return float(a), float(b), float(math.hypot(a, b)), float(math.atan2(-b, a))


A_FIT, B_FIT, AMP, PHI = tone_fit(F_B)
X_TOL = 1e-9
# X_TOL derivation: phases are at most 2 pi f t ~ 60 rad; double rounding of the argument and of cos is a few eps
# (eps = 2.2e-16) relative, i.e. <= ~1e-13 rad absolute, times A ~ 6 V -> ~1e-12 V; the two-point fit adds the same
# order. 1e-9 V is a >1000x margin and still 7 orders of magnitude below Delta/2 = 31 mV.


def alias_reference(fs, n, t0=T0, sign=None, f=F_B):
    """x_k = A cos(2 pi f_a k / f_s + s theta_0), theta_0 = 2 pi f t0 + phi (if_aaf phase rule, re-derived): f_a from
    the independent folding formula r = fmod(f, f_s), alias = r if r < f_s/2 else f_s - r; s = -1 in even zones."""
    r = math.fmod(f, fs)
    upper = r >= 0.5 * fs
    fa = fs - r if upper else r
    s = (-1.0 if upper else 1.0) if sign is None else sign
    th0 = 2.0 * math.pi * f * t0 + PHI
    k = np.arange(n)
    return AMP * np.cos(2.0 * math.pi * fa * k / fs + s * th0), fa, upper


# ============================================================================== (1) samples bit-identical, grid
@pytest.mark.parametrize("fs", [1300.0, 800.0, 1720.0, 2100.0])
def test_samples_are_stage6_at_the_instants_bit_identical_and_codes_are_adc(fs):
    """The result IS stage6.simulate(cfg6, t) at the test's own t_k = t0 + k / f_s (output_v bit-identical, the whole
    Stage 6 result carried unchanged) and codes = adc.quantize of those samples (7.1 unchanged)."""
    n = n_in_window(fs)
    r7 = S7.simulate(CFG_UNITY, fs, n, T0, ADC8)
    t = grid(fs, n)
    r6 = S6.simulate(CFG_UNITY, t)
    ch = r7.channel("real")
    assert np.array_equal(r7.grid.t_s, t) and np.array_equal(r7.stage6.t_s, t)
    assert eq_nan(r7.stage6.output_v, r6.output_v) and eq_nan(ch.x_v, r6.output_v)
    ref = adc.quantize(r6.output_v, ADC8, t_s=t)
    assert np.array_equal(ch.codes, ref.codes) and np.array_equal(ch.level_v, ref.level_v)
    assert np.array_equal(ch.error_v, ref.error_v) and np.array_equal(ch.saturated, ref.saturated)
    assert np.array_equal(ch.adc_output.t_s, t)
    # the grid is the ideal sampler grid of if_aaf (same float expression)
    assert np.array_equal(AAF.ideal_sample(lambda tt: np.zeros_like(tt), fs, n, T0).t_s, t)
    # discriminating: a wrong grid (t0 dropped / k * f_s) would change the samples of this tone
    assert not np.array_equal(S6.simulate(CFG_UNITY, np.arange(n) / fs + 3.1e-3).output_v, r6.output_v)
    assert r7.route == "real" and r7.label == "SYNTHETIC" and r7.grid.fs_hz == fs and r7.grid.n == n


def test_samples_are_a_pure_tone_in_the_window():
    """Independent of Stage 6: the unity-chain samples equal a cos(w t) + b sin(w t) at the grid (tolerance X_TOL)."""
    fs = 2100.0
    n = n_in_window(fs)
    x = S7.simulate(CFG_UNITY, fs, n, T0, ADC8).channel("real").x_v
    t = grid(fs, n)
    assert t[0] >= S0_WIN and t[-1] < S1_WIN
    w = 2.0 * math.pi * F_B
    assert np.max(np.abs(x - (A_FIT * np.cos(w * t) + B_FIT * np.sin(w * t)))) <= X_TOL
    assert F_B == pytest.approx(860.0, rel=1e-12)


def test_lpf_route_62a_bound_warmup_and_bitwise():
    """6.2a single-filter route at a fine rate: bit-identical to stage6.simulate on the test's grid; the Stage 6
    certified bound and warm-up count are carried (max of output_error_bound_v over the valid samples, ratio to Delta/2)
    and a bound above Delta/2 is reported as a warning (individual codes not certified)."""
    fs, n, t0 = 2.0 ** 17, 300, 3.0e-3
    cfg = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5(), output_tolerance_v=5.0)
    a = adc.ADCConfig(16, 8.0)               # Delta/2 = 1.2e-4 V < the Stage 6 bound (~2e-3 V) of this record
    r7 = S7.simulate(cfg, fs, n, t0, a)
    r6 = S6.simulate(cfg, grid(fs, n, t0))
    ch = r7.channel("real")
    assert r7.stage6.route["deterministic"] == S6.ROUTE_62A
    assert eq_nan(ch.x_v, r6.output_v)
    assert np.array_equal(ch.codes, adc.quantize(r6.output_v, a).codes)
    d = r6.deterministic
    assert ch.analog_error_bound_max_v == float(np.nanmax(d.output_error_bound_v)) > 0.0
    assert ch.bound_over_half_lsb == ch.analog_error_bound_max_v / (0.5 * a.step_v)
    assert ch.n_warm_up == int(np.count_nonzero(d.warm_up)) and ch.n_warm_up is not None
    assert ch.analog_error_bound_max_v > 0.5 * a.step_v
    assert any("NOT certified" in w for w in r7.warnings)
    # the bound shrinks to a negligible value with a coarse quantizer relative to it: no warning then
    big = S7.simulate(cfg, fs, n, t0, adc.ADCConfig(2, 128.0))
    assert not any("NOT certified" in w for w in big.warnings)


def test_bound_is_the_maximum_over_the_valid_samples():
    """The reported bound is the MAX of Stage 6 output_error_bound_v over the valid samples. Records chosen so that the
    bound is NOT constant (a record across the ramp end, t0 = 9.9 ms; and a record with a masked first sample, t0 = 0),
    so that max, min and 'over all samples' differ (checked, discriminating)."""
    cfg = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5(), output_tolerance_v=50.0)
    a = adc.ADCConfig(16, 64.0)
    fs, n = 2.0 ** 17, 300
    for t0, policy in ((9.9e-3, "refuse"), (0.0, "flag")):
        b = np.asarray(S6.simulate(cfg, grid(fs, n, t0)).deterministic.output_error_bound_v, float)
        x = S6.simulate(cfg, grid(fs, n, t0)).output_v
        ok = np.isfinite(x)
        ch = S7.simulate(cfg, fs, n, t0, a, masked_policy=policy).channel("real")
        assert ch.analog_error_bound_max_v == float(np.nanmax(b[ok]))
        assert np.nanmin(b[ok]) < np.nanmax(b[ok])                         # discriminating: max != min
        if t0 == 0.0:
            assert not ok[0]                                                # first instant masked, bound still finite


def test_respiration_route_real_output():
    """CW respiration equivalent IF input (output_v real): sampled at 512 Hz exactly as stage6.simulate on the grid."""
    resp = S6.RespirationInput(amplitude_v=0.8, wavelength_m=0.125, displacement_m=0.02, rate_hz=0.25, phase0_rad=0.6,
                               dc_v=0.1)
    cfg = S6.Stage6Config(chain=CAS.IFChain(lpf=F.design("butterworth", 4, 1.0)), respiration=resp)
    a = adc.ADCConfig(10, 2.0)
    r7 = S7.simulate(cfg, 512.0, 400, 0.0, a, masked_policy="flag")
    r6 = S6.simulate(cfg, grid(512.0, 400, 0.0))
    ch = r7.channel("real")
    assert eq_nan(ch.x_v, r6.output_v)
    ok = np.isfinite(r6.output_v)
    assert np.array_equal(ch.codes[ok], adc.quantize(r6.output_v[ok], a).codes) and ch.n_masked == int((~ok).sum())


# ===================================================================================== (2) alias oracle (aliasing)
@pytest.mark.parametrize("fs, zone, inverted", [(1300.0, 2, True), (800.0, 3, False), (1720.0, None, None),
                                                (2100.0, 1, False)])
def test_out_of_band_tone_gives_the_codes_of_its_alias(fs, zone, inverted):
    """The 860 Hz beat sampled at f_s folds to f_a (if_aaf phase rule): the codes of the Stage 7 samples equal the codes of
    the alias tone A cos(2 pi f_a k/f_s + s theta0) built from the independent fold formula. Exact code equality is
    required; it is meaningful because every reference sample is farther than X_TOL from a decision level (checked)."""
    n = n_in_window(fs)
    ch = S7.simulate(CFG_UNITY, fs, n, T0, ADC8).channel("real")
    xref, fa, upper = alias_reference(fs, n)
    al = AAF.alias_frequency(F_B, fs)                       # cross-check of the two folding implementations
    assert float(al.alias_hz) == pytest.approx(fa, abs=1e-9) and bool(al.inverted) == upper
    if zone is not None:
        assert int(al.zone) == zone and bool(al.inverted) == inverted
    assert np.max(np.abs(ch.x_v - xref)) <= X_TOL
    d = ADC8.step_v
    q = xref / d
    tie_dist = np.abs(q - np.floor(q) - 0.5) * d
    assert tie_dist.min() > 100 * X_TOL                      # no sample can cross a decision level within X_TOL
    assert np.array_equal(ch.codes, adc.quantize(xref, ADC8).codes)
    if upper and fs < 2 * F_B and not np.isclose(fs, 2 * F_B):
        # discriminating: the NON-inverted alias (wrong sign of theta0) gives other codes
        wrong, _, _ = alias_reference(fs, n, sign=1.0)
        assert not np.array_equal(ch.codes, adc.quantize(wrong, ADC8).codes)
    # an in-band tone (zone 1) is its own alias
    if zone == 1:
        assert fa == pytest.approx(F_B, abs=1e-9)


def test_alias_rows_match_if_aaf_alias_frequency_and_independent_fold():
    """Alias table rows (declared tones at 1000, 2000, 3000 Hz at f_s = 1300): the Stage 7 row alias / zone / inversion
    equals if_aaf.alias_frequency AND the independent fmod formula; every tone row matches the Stage 6 row."""
    fs = 1300.0
    tones = tuple(AAF.tone_component(f"t{int(f)}", f, 0.5) for f in (1000.0, 2000.0, 3000.0))
    r7 = S7.simulate(cfg_aaf(fs, extra=tones), fs, 9, T0, ADC8)
    assert r7.statuses["alias_rows"].startswith("EVALUATED")
    by = {r.name: r for r in r7.alias_rows}
    expect = {"t1000": (300.0, 2, True), "t2000": (600.0, 4, True), "t3000": (400.0, 5, False)}
    for name, (fa, zone, inv) in expect.items():
        row = by[name]
        r = math.fmod(row.f_lo_hz, fs)
        up = r >= 0.5 * fs
        assert row.is_tone and row.alias_hz == pytest.approx(fs - r if up else r, abs=1e-9) == pytest.approx(fa)
        assert row.zone_lo == row.zone_hi == zone and row.inverted is inv and up is inv
        al = AAF.alias_frequency(row.f_lo_hz, fs)
        assert row.alias_hz == float(al.alias_hz) and row.matches_stage6_row
    assert all(r.matches_stage6_row for r in r7.alias_rows)
    assert r7.alias_table is r7.stage6.alias_table and r7.alias_table.fs_hz == fs
    # the declared tone at 3000 Hz folds into 400 Hz = the band edge (0, 400): the Stage 6 row says so
    assert by["t3000"].aliased_into_band and not by["t3000"].direct_in_band


# ===================================================================================== (3) Nyquist report / boundary
def test_nyquist_boundary_consistent_with_alias_frequency():
    """f_s >= 2 f_b,max <=> the fold of f_b,max is the identity (alias == f_b,max, i.e. the beat lies in [0, f_s/2]).
    Checked one ulp below, at and one ulp above 2 f_b,max (f_b,max from Stage 6, equal to the closed form 860 Hz)."""
    probe = S7.simulate(cfg_aaf(1300.0), 1300.0, 3, T0, ADC8)
    fb = probe.nyquist.fb_max_hz
    assert fb == pytest.approx(fb_of(1.0), rel=1e-12) and probe.nyquist.fb_max_source.startswith("Stage 6 fb_max")
    two = 2.0 * fb
    for fs, status, strict, boundary in ((math.nextafter(two, 0.0), "VIOLATED", False, False),
                                         (two, "SATISFIED", False, True),
                                         (math.nextafter(two, math.inf), "SATISFIED", True, False)):
        nq = S7.simulate(cfg_aaf(fs), fs, 3, T0, ADC8).nyquist
        identity = float(AAF.alias_frequency(fb, fs).alias_hz) == fb
        assert nq.status == status and identity == (status == "SATISFIED")
        assert nq.strict is strict and nq.at_boundary is boundary
        assert nq.nyquist_rate_min_hz == two and nq.fs_hz == fs
        assert float(nq.fb_max_alias.alias_hz) == float(AAF.alias_frequency(fb, fs).alias_hz)
        assert nq.margin_ratio == fs / two


def test_below_nyquist_is_reported_never_hidden():
    """f_s = 1300 Hz < 2 f_b,max = 1720 Hz: result returned (not refused), status VIOLATED, warning, report text, the
    alias of f_b,max = f_s - f_b,max = 440 Hz in zone 2 (inverted), and the samples are still produced."""
    fs = 1300.0
    r7 = S7.simulate(cfg_aaf(fs), fs, 9, T0, ADC8)
    nq = r7.nyquist
    assert nq.status == "VIOLATED" and r7.statuses["nyquist"] == "VIOLATED"
    assert nq.fb_max_hz == pytest.approx(860.0, rel=1e-12) and nq.nyquist_rate_min_hz == pytest.approx(1720.0, rel=1e-12)
    assert float(nq.fb_max_alias.alias_hz) == pytest.approx(440.0, rel=1e-12) and int(nq.fb_max_alias.zone) == 2
    assert bool(nq.fb_max_alias.inverted) and nq.margin_ratio == pytest.approx(1300.0 / 1720.0, rel=1e-12)
    assert any("NYQUIST VIOLATED" in w for w in r7.warnings)
    txt = r7.report()
    assert "NYQUIST VIOLATED" in txt and "Nyquist: VIOLATED" in txt and "NOT GUARANTEED" in txt
    assert r7.channel("real").codes.shape == (9,)
    ok = S7.simulate(cfg_aaf(4000.0), 4000.0, 20, T0, ADC8)
    assert ok.nyquist.status == "SATISFIED" and not any("NYQUIST" in w for w in ok.warnings)
    assert ok.nyquist.margin_ratio == pytest.approx(4000.0 / 1720.0, rel=1e-12)


def test_nyquist_not_evaluated_without_fb_max_and_declared_value():
    """No cfg6.aaf range of interest: NOT_EVALUATED (stated, with a warning). An I/Q scene: Stage 6 refuses AAF, so
    f_b,max can only be DECLARED (provenance says so); a declared value where Stage 6 has one is refused."""
    r = S7.simulate(CFG_UNITY, 1300.0, 9, T0, ADC8)
    assert r.nyquist.status == "NOT_EVALUATED" and math.isnan(r.nyquist.fb_max_hz) and r.nyquist.fb_max_alias is None
    assert any("NOT_EVALUATED" in w for w in r.warnings) and r.statuses["nyquist"].startswith("NOT_EVALUATED")
    assert r.alias_rows == () and r.alias_table is None and r.fold is None
    assert r.statuses["alias_rows"].startswith("NOT_EVALUATED") and r.statuses["fold_fraction"].startswith("NOT_EVALUATED")
    d = S7.simulate(CFG_UNITY, 1300.0, 9, T0, ADC8, declared_fb_max_hz=860.0)
    assert d.nyquist.status == "VIOLATED" and d.nyquist.fb_max_source.startswith("DECLARED")
    d2 = S7.simulate(CFG_UNITY, 4000.0, 20, T0, ADC8, declared_fb_max_hz=860.0)
    assert d2.nyquist.status == "SATISFIED" and "not derived" in d2.nyquist.fb_max_source
    assert S7.simulate(CFG_UNITY, 1720.0, 8, T0, ADC8, declared_fb_max_hz=860.0).nyquist.status == "SATISFIED"
    with pytest.raises(S7.Stage7Refusal) as e:
        S7.simulate(cfg_aaf(1300.0), 1300.0, 3, T0, ADC8, declared_fb_max_hz=860.0)
    assert e.value.parameter == "declared_fb_max_hz"


def test_fold_fraction_carried_and_matches_scipy_quad():
    """The Stage 6 fold fraction (white input at the mixer plane, 4th-order Butterworth 500 Hz) passes through unchanged
    and equals the independent integral of |H|^2 = 1/(1 + (f/fc)^8): tail from f_s/2 over the total fc (pi/8)/sin(pi/8).
    Tolerance rel 1e-7: EMPIRICAL (the difference form total - band is evaluated in floating point; scipy quad
    reports its own error estimate, added)."""
    fs = 1300.0
    r7 = S7.simulate(cfg_aaf(fs), fs, 9, T0, ADC8)
    assert r7.fold is r7.stage6.fold and r7.fold.fs_hz == fs
    fc = 500.0
    total = fc * (math.pi / 8.0) / math.sin(math.pi / 8.0)
    tail, err = integrate.quad(lambda f: 1.0 / (1.0 + (f / fc) ** 8), fs / 2.0, math.inf, epsabs=0, epsrel=1e-12)
    assert abs(r7.fold.fold_fraction - tail / total) <= 1e-7 * tail / total + err / total
    assert 0.0 < r7.fold.fold_fraction < 0.1
    assert r7.statuses["fold_fraction"].startswith("EVALUATED")
    assert any("fold_fraction is a chain property" in s for s in r7.not_guaranteed)


# ===================================================================================================== (4) I/Q route
def test_iq_two_independent_adcs_equal_separate_quantization():
    """I/Q: the two channels equal adc.quantize of Stage 6 deterministic.i / .q with their OWN configurations
    (N = 8 and N = 10 here), read from the direct stage6.simulate on the test's grid; one ADCConfig serves both."""
    cfg = S6.Stage6Config(chain=UNITY, stage5=cfg5(iq=iqm.IQConfig()))
    fs, n = 1300.0, 9
    ai, aq = adc.ADCConfig(8, 8.0), adc.ADCConfig(10, 16.0)
    r7 = S7.simulate(cfg, fs, n, T0, (ai, aq))
    r6 = S6.simulate(cfg, grid(fs, n))
    assert r7.route == "iq" and r7.stage6.output_v is None and [c.name for c in r7.channels] == ["i", "q"]
    ci, cq = r7.channel("i"), r7.channel("q")
    xi, xq = r6.deterministic.i.output_v, r6.deterministic.q.output_v
    assert eq_nan(ci.x_v, xi) and eq_nan(cq.x_v, xq)
    ri, rq = adc.quantize(xi, ai, t_s=grid(fs, n)), adc.quantize(xq, aq, t_s=grid(fs, n))
    assert np.array_equal(ci.codes, ri.codes) and np.array_equal(cq.codes, rq.codes)
    assert np.array_equal(ci.level_v, ri.level_v) and np.array_equal(cq.level_v, rq.level_v)
    assert ci.adc_config is ai and cq.adc_config is aq
    assert not np.array_equal(ci.codes, cq.codes) and ci.adc_config.step_v != cq.adc_config.step_v
    one = S7.simulate(cfg, fs, n, T0, ai)
    assert np.array_equal(one.channel("q").codes, adc.quantize(xq, ai).codes) and one.channel("i").adc_config is ai
    assert one.pair_valid.all() and one.nyquist.status == "NOT_EVALUATED"
    assert S7.simulate(cfg, 4000.0, 20, T0, ai, declared_fb_max_hz=860.0).nyquist.status == "SATISFIED"
    with pytest.raises(KeyError):
        r7.channel("real")


@pytest.mark.parametrize("bad", [(ADC8,), (ADC8, ADC8, ADC8), (ADC8, "x"), "x", None, 8])
def test_iq_adc_cfg_refused(bad):
    cfg = S6.Stage6Config(chain=UNITY, stage5=cfg5(iq=iqm.IQConfig()))
    with pytest.raises(S7.Stage7Refusal) as e:
        S7.simulate(cfg, 1300.0, 9, T0, bad)
    assert e.value.parameter == "adc_cfg"


# ===================================================================================================== (5) refusals
@pytest.mark.parametrize("kw, param", [
    (dict(fs=0.0), "fs"), (dict(fs=-1.0), "fs"), (dict(fs=math.nan), "fs"), (dict(fs=math.inf), "fs"),
    (dict(fs=True), "fs"), (dict(fs="1300"), "fs"), (dict(fs=None), "fs"),
    (dict(n=0), "n"), (dict(n=-3), "n"), (dict(n=2.0), "n"), (dict(n=True), "n"), (dict(n=S7.MAX_SAMPLES + 1), "n"),
    (dict(t0=math.nan), "t0"), (dict(t0=math.inf), "t0"), (dict(t0=False), "t0"), (dict(t0="0"), "t0"),
    (dict(t0=1.0e20), "t0"),                                  # t0 + k / f_s collapses in float64: grid not increasing
    (dict(adc_cfg=(ADC8, ADC8)), "adc_cfg"), (dict(adc_cfg=None), "adc_cfg"), (dict(adc_cfg=(8, 1.0)), "adc_cfg"),
    (dict(masked_policy="drop"), "masked_policy"), (dict(masked_policy=None), "masked_policy"),
    (dict(declared_fb_max_hz=-1.0), "declared_fb_max_hz"), (dict(declared_fb_max_hz=math.nan), "declared_fb_max_hz"),
    (dict(declared_fb_max_hz=True), "declared_fb_max_hz"),
    (dict(cfg6="cfg"), "cfg6"), (dict(cfg6=None), "cfg6"),
])
def test_invalid_parameters_refused_naming_the_parameter(kw, param):
    base = dict(cfg6=CFG_UNITY, fs=1300.0, n=9, t0=T0, adc_cfg=ADC8)
    base.update(kw)
    with pytest.raises(S7.Stage7Refusal) as e:
        S7.simulate(**base)
    assert e.value.parameter == param and str(e.value).startswith(param + ":")
    assert isinstance(e.value, ValueError)


def test_unsupported_stage6_combinations_refused_by_name():
    noisy = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500, e_n_v_per_sqrt_hz=1e-6), stage5=cfg5(),
                            realization=S6.RealizationSpec(seed=1), output_tolerance_v=5.0)
    with pytest.raises(S7.Stage7Refusal) as e:
        S7.simulate(noisy, 2.0 ** 17, 10, 3e-3, adc.ADCConfig(12, 128.0))
    assert e.value.parameter == "cfg6.realization"
    with pytest.raises(S7.Stage7Refusal) as e:                          # aaf.fs_hz != fs: another sampler
        S7.simulate(cfg_aaf(1300.0), 1301.0, 9, T0, ADC8)
    assert e.value.parameter == "cfg6.aaf.fs_hz"
    # a Stage 6 refusal propagates unchanged (here: its output tolerance at a coarse grid)
    coarse = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5())
    with pytest.raises(ValueError, match="output_tolerance_exceeded"):
        S7.simulate(coarse, 1300.0, 9, T0, ADC8)


def test_limits_are_stated():
    r = S7.simulate(CFG_UNITY, 1300.0, 9, T0, ADC8)
    lim = r.sampling_limits
    for k in ("n", "fs", "t0", "adc_cfg", "masked_policy", "cfg6.aaf.fs_hz", "cfg6.realization", "declared_fb_max_hz"):
        assert k in lim
    assert str(S7.MAX_SAMPLES) in lim["n"]


# =============================================================================================== (6) masks, saturation
def test_masked_samples_refused_or_flagged():
    """t0 = 0: the first Stage 6 instant is outside the domain (NaN). 'refuse' names masked_policy; 'flag' quantizes the
    finite samples (codes of adc.quantize on them) and marks the placeholder (code 0, level / error NaN, valid False)."""
    fs, n = 1300.0, 6
    t = grid(fs, n, 0.0)
    r6 = S6.simulate(CFG_UNITY, t)
    bad = ~np.isfinite(r6.output_v)
    assert bad.sum() >= 1
    with pytest.raises(S7.Stage7Refusal) as e:
        S7.simulate(CFG_UNITY, fs, n, 0.0, ADC8)
    assert e.value.parameter == "masked_policy"
    ch = S7.simulate(CFG_UNITY, fs, n, 0.0, ADC8, masked_policy="flag").channel("real")
    ref = adc.quantize(r6.output_v[~bad], ADC8)
    assert ch.n_masked == int(bad.sum()) and ch.n_valid == int((~bad).sum())
    assert np.array_equal(ch.valid, ~bad) and np.array_equal(ch.codes[~bad], ref.codes)
    assert np.all(ch.codes[bad] == 0) and np.all(np.isnan(ch.level_v[bad])) and np.all(np.isnan(ch.error_v[bad]))
    assert not ch.saturated[bad].any() and np.array_equal(ch.adc_output.t_s, t[~bad])
    r = S7.simulate(CFG_UNITY, fs, n, 0.0, ADC8, masked_policy="flag")
    assert any("masked sample" in w for w in r.warnings) and np.array_equal(r.pair_valid, ~bad)
    with pytest.raises(S7.Stage7Refusal) as e:                          # nothing valid at all
        S7.simulate(CFG_UNITY, fs, 1, 0.0, ADC8, masked_policy="flag")
    assert e.value.parameter == "t0"


def test_saturation_is_reported():
    """V_ref = 2 V < the 6 V tone: samples saturate; counts equal the independent clipping of the samples to the code
    range and a warning names the channel (the Delta^2/12 MODEL does not apply)."""
    a = adc.ADCConfig(6, 2.0)
    fs = 2100.0
    n = n_in_window(fs)
    r7 = S7.simulate(CFG_UNITY, fs, n, T0, a)
    ch = r7.channel("real")
    lo, hi = (a.code_min - 0.5) * a.step_v, (a.code_max + 0.5) * a.step_v
    expect = int(np.count_nonzero((ch.x_v < lo) | (ch.x_v >= hi)))
    assert ch.n_saturated == expect > 0 and int(ch.saturated.sum()) == expect
    assert np.all(ch.codes <= a.code_max) and np.all(ch.codes >= a.code_min)
    assert any("saturated" in w and "real" in w for w in r7.warnings)
    assert ch.uniform_noise_power_v2 == a.step_v ** 2 / 12.0
    assert ch.span_lsb == pytest.approx((ch.x_v.max() - ch.x_v.min()) / a.step_v, rel=1e-15)
    assert not any("saturated" in w for w in S7.simulate(CFG_UNITY, fs, n, T0, ADC8).warnings)


# ========================================================================================== (7) provenance, immutability
def test_provenance_and_labels():
    r = S7.simulate(cfg_aaf(1300.0), 1300.0, 9, T0, ADC8)
    p = r.provenance
    assert p["source_fingerprint_sha256"] == provenance.source_fingerprint() and len(p["source_fingerprint_sha256"]) == 64
    assert p["route"] == "real" and p["label"] == "SYNTHETIC" and p["masked_policy"] == "refuse"
    assert p["stage6_route"]["deterministic"] == r.stage6.route["deterministic"]
    assert "f_s = 1300.0" in p["instant_grid"] and "t0 = 0.0025" in p["instant_grid"] and "n = 9" in p["instant_grid"]
    assert "N=8" in p["adc"]["real"] and "twos_complement" in p["adc"]["real"] and "UNKNOWN" in p["values"]
    assert p["fb_max_source"].startswith("Stage 6 fb_max")
    assert p["labels"]["uniform_noise_power_v2"].startswith("MODEL") and p["labels"]["nyquist"].startswith("DERIVED")
    assert r.label == "SYNTHETIC" and "SYNTHETIC" in r.validity_note and "EXAMPLES" in r.validity_note
    assert "MODEL" in r.hypotheses["uniform_noise_power_v2"] and "saturation" in r.hypotheses["uniform_noise_power_v2"]
    assert "Stage 7.3" in r.hypotheses["additive_total_noise"]
    assert r.kinds["uniform_noise_power_v2"] == "model_prediction" and r.units["fs_hz"] == "Hz"
    # what the Nyquist check does NOT guarantee is stated in full
    ng = " ".join(r.not_guaranteed)
    for key in ("transition", "beyond-range", "feedthrough", "sum region", "noise", "leakage", "image", "finite",
                "jitter"):
        assert key in ng
    txt = r.report()
    assert provenance.source_fingerprint() in txt and "MODEL hypotheses" in txt and "NOT GUARANTEED" in txt
    assert r.stage6.label == "SYNTHETIC"


def test_result_arrays_read_only_and_frozen():
    r = S7.simulate(CFG_UNITY, 1300.0, 9, T0, ADC8)
    ch = r.channel("real")
    for arr in (ch.x_v, ch.valid, ch.codes, ch.level_v, ch.error_v, ch.saturated, r.grid.t_s):
        assert not arr.flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.route = "iq"
    with pytest.raises(dataclasses.FrozenInstanceError):
        ch.n_valid = 0
    with pytest.raises(TypeError):
        r.provenance["route"] = "x"


# ======================================================================= (8) review findings M-1 ... M-4 (increment 7.2 fixes)
def t0_zero_phase(t_min=T0, f=F_B):
    """Smallest t0 >= t_min with theta0 = 2 pi f t0 + PHI = pi/2 (mod 2 pi): t0 = (pi/2 - PHI + 2 pi m) / (2 pi f)."""
    w = 2.0 * math.pi * f
    m = math.ceil((w * t_min + PHI - 0.5 * math.pi) / (2.0 * math.pi))
    return (0.5 * math.pi - PHI + 2.0 * math.pi * m) / w


# ---- M-1: f_s == 2 f_b,max is SATISFIED (non-strict) but carries a per-run phase-dependence warning
def test_boundary_fs_equals_2fb_is_flagged_with_phase_dependence():
    """f_s = 2 f_b,max = 1720 Hz exactly: status stays SATISFIED (decision 3) but the result warns, the reason, the status
    line and report() say the amplitude of a tone at f_b,max = f_s/2 is phase dependent. Independent oracle: the samples
    are x_k = A cos(theta0) (-1)^k (cos(pi k + theta0)), theta0 = 2 pi f t0 + phi: all codes 0 at theta0 = pi/2 (the
    failing input of the review) and non-zero codes at t0 = 2.5 ms. The (-1)^k form is exact up to the tone detuning
    F_B - 860 Hz (<= 1e-12 Hz, phase error 2 pi * 1e-12 * 10 / 1720 ~ 4e-14 rad) inside X_TOL."""
    fs, n = 1720.0, 10
    t0z = t0_zero_phase()
    assert t0z >= T0 and t0z + (n - 1) / fs < S1_WIN - 2e-4
    r = S7.simulate(CFG_UNITY, fs, n, t0z, ADC8, declared_fb_max_hz=860.0)
    nq = r.nyquist
    assert nq.status == "SATISFIED" and nq.at_boundary is True and nq.strict is False
    assert any("NYQUIST AT BOUNDARY" in w and "phase" in w for w in r.warnings)
    assert "BOUNDARY" in nq.reason and "phase" in nq.reason and "non-strict" in nq.reason
    assert "AT BOUNDARY" in r.statuses["nyquist"] and r.statuses["nyquist"].startswith("SATISFIED")
    txt = r.report()
    assert "NYQUIST AT BOUNDARY" in txt and "depends on its phase" in txt
    ch = r.channel("real")
    k = np.arange(n)
    th0 = 2.0 * math.pi * F_B * t0z + PHI
    assert np.max(np.abs(ch.x_v - AMP * math.cos(th0) * (-1.0) ** k)) <= X_TOL
    assert np.max(np.abs(ch.x_v)) <= 1.0e-9 and np.all(ch.codes == 0)         # the review's all-zero record
    r2 = S7.simulate(CFG_UNITY, fs, n, T0, ADC8, declared_fb_max_hz=860.0)
    th2 = 2.0 * math.pi * F_B * T0 + PHI
    assert np.max(np.abs(r2.channel("real").x_v - AMP * math.cos(th2) * (-1.0) ** k)) <= X_TOL
    assert np.max(np.abs(r2.channel("real").codes)) > 10                      # same f_s, other phase: not all zero
    assert any("NYQUIST AT BOUNDARY" in w for w in r2.warnings)
    # Stage 6 f_b,max (not declared) at the boundary: same warning
    r3 = S7.simulate(cfg_aaf(fs), fs, n, T0, ADC8)
    assert r3.nyquist.at_boundary is True and r3.nyquist.fb_max_source.startswith("Stage 6")
    assert any("NYQUIST AT BOUNDARY" in w for w in r3.warnings)


def test_boundary_warning_only_at_the_boundary():
    """One ulp above (strict, SATISFIED) and one ulp below (VIOLATED): no boundary text; far above: none."""
    two = 1720.0
    for fs in (math.nextafter(two, math.inf), 4000.0):
        r = S7.simulate(CFG_UNITY, fs, 6, T0, ADC8, declared_fb_max_hz=860.0)
        assert r.nyquist.status == "SATISFIED" and r.nyquist.strict is True and r.nyquist.at_boundary is False
        assert not any("BOUNDARY" in w for w in r.warnings) and "BOUNDARY" not in r.nyquist.reason
        assert "BOUNDARY" not in r.statuses["nyquist"] and r.statuses["nyquist"] == "SATISFIED"
    r = S7.simulate(CFG_UNITY, math.nextafter(two, 0.0), 6, T0, ADC8, declared_fb_max_hz=860.0)
    assert r.nyquist.status == "VIOLATED" and not any("BOUNDARY" in w for w in r.warnings)
    assert "BOUNDARY" not in r.nyquist.reason
    ne = S7.simulate(CFG_UNITY, 1720.0, 6, T0, ADC8)                          # NOT_EVALUATED: at_boundary is None
    assert ne.nyquist.at_boundary is None and not any("BOUNDARY" in w for w in ne.warnings)


# ---- M-2: f_b,max / f_s >= 2**50 is a named refusal, never a leaked ValueError from if_aaf.alias_frequency
@pytest.mark.parametrize("fs, declared", [(1300.0, 1e300), (1300.0, 1.5e18), (1e-13, 860.0),
                                           (1300.0, 2.0 ** 50 * 1300.0),   # ratio exactly 2**50: refused (strict <)
                                           (1e293, 1e308)])                 # ratio ~1e15 < 2**50 but 2 f_b,max overflows
def test_declared_fb_max_out_of_representable_range_is_a_named_refusal(fs, declared):
    """if_aaf.alias_frequency raises ValueError for f / f_s >= 2**50 (zone index not exactly representable): stage 7
    refuses by name (Stage7Refusal, parameter declared_fb_max_hz) BEFORE any Stage 6 computation. 2**50 = 1125899906842624
    is the if_aaf limit (ZONE_RATIO_MAX), re-stated here; 2.0**50 * 1300 is exactly representable (power of two times
    an integer), so the ratio is exactly 2**50 and the refusal is a strict `ratio < 2**50` test."""
    assert AAF.ZONE_RATIO_MAX == 2.0 ** 50
    with pytest.raises(S7.Stage7Refusal) as e:
        S7.simulate(CFG_UNITY, fs, 1, T0, ADC8, declared_fb_max_hz=declared)
    assert e.value.parameter == "declared_fb_max_hz" and str(e.value).startswith("declared_fb_max_hz:")
    assert not isinstance(e.value, AssertionError)


def test_declared_fb_max_just_below_the_zone_ratio_limit_is_accepted():
    """One ulp below 2**50 * f_s the ratio is < 2**50: accepted, VIOLATED, alias finite (f_s - f mod f_s or f mod f_s)."""
    fs = 1300.0
    d = math.nextafter(2.0 ** 50 * fs, 0.0)
    r = S7.simulate(CFG_UNITY, fs, 3, T0, ADC8, declared_fb_max_hz=d)
    assert r.nyquist.status == "VIOLATED" and r.nyquist.fb_max_hz == d
    rem = math.fmod(d, fs)
    exp = fs - rem if rem >= 0.5 * fs else rem
    assert float(r.nyquist.fb_max_alias.alias_hz) == pytest.approx(exp, abs=1e-9)


def test_stage6_fb_max_out_of_representable_range_refused_by_fs():
    """Defensive guard for a Stage 6 f_b,max (Stage 6 normally refuses its own alias table first): a stand-in budget with
    f_b,max / f_s = 2**50 is refused naming fs; the same budget one ulp below is evaluated."""
    with pytest.raises(S7.Stage7Refusal) as e:
        S7._nyquist(1.0, SimpleNamespace(fb_max_hz=2.0 ** 50), None)
    assert e.value.parameter == "fs"
    ok = S7._nyquist(1.0, SimpleNamespace(fb_max_hz=math.nextafter(2.0 ** 50, 0.0)), None)
    assert ok.status == "VIOLATED"


# ---- M-3: the samples are accurate only to the certified bound (real LPF chain at a coarse f_s)
def test_samples_accurate_only_to_the_certified_bound_for_a_real_lpf_chain():
    """LP500 chain, f_s = 1300 Hz (aliased 860 Hz tone), t0 = 3 ms, chain at REST at t0, output tolerance overridden by the
    caller (Stage 6 refuses its default 0.05 V). Independent reference: scipy.signal.lsim of the analog Butterworth
    (4th order, 500 Hz, scipy.signal.butter analog) driven by the exact tone a cos(wt) + b sin(wt) from t0, zero initial
    state, on a grid 200 f_s = 260 kHz that contains every sample instant (index 200 k). Results: the certified bound is
    HONEST (|x_v - lsim| <= bound; lsim's own first-order-hold input error at 260 kHz is ~(1/260e3)^2/8 * w^2 A = 3e-4 V
    on a ~3 V discrepancy, DERIVED, so the inequality is not decided by it) and the sampler error is NOT negligible:
    it exceeds Delta/2, so the warning 'NOT certified' is genuine, not cosmetic."""
    fs, n, t0, over = 1300.0, 8, 3.0e-3, 200
    cfg = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5(), output_tolerance_v=1.0e3)
    r7 = S7.simulate(cfg, fs, n, t0, ADC8)
    ch = r7.channel("real")
    tau = np.arange(over * (n - 1) + 1) / (over * fs)
    w = 2.0 * math.pi * F_B
    u = A_FIT * np.cos(w * (t0 + tau)) + B_FIT * np.sin(w * (t0 + tau))
    b, a = signal.butter(4, 2.0 * math.pi * 500.0, btype="low", analog=True)
    _, y, _ = signal.lsim((b, a), u, tau)
    err = np.max(np.abs(ch.x_v - y[::over]))
    assert err <= ch.analog_error_bound_max_v                       # certified bound honest
    assert err > 0.5 * ADC8.step_v                                  # and not negligible: the warning is genuine
    assert any("NOT certified" in w_ for w_ in r7.warnings) and ch.bound_over_half_lsb > 1.0
    # by default Stage 6 refuses these coarse rates with an LPF chain: the caller must override output_tolerance_v
    coarse = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5())
    for fs2 in (1300.0, 5000.0):
        with pytest.raises(ValueError, match="output_tolerance_exceeded"):
            S7.simulate(coarse, fs2, 9, t0, ADC8)
    # the module text states the limitation
    assert "OVERRIDE cfg6.output_tolerance_v" in S7.__doc__ and "accurate to" in S7.__doc__
    assert any("override that tolerance" in s for s in r7.not_guaranteed)


# ---- M-4 (a): bound and warm-up of the 6.2b routes (moving target, respiration)
def test_moving_target_route_62b_bound_and_warmup_carried():
    """Moving target (v = 0.5 m/s) with an LPF chain: route 6.2b (if_motion.propagate_extended); output_error_bound_v and
    warm_up live on det.filtered. The channel carries the max of that bound and the warm-up count of THAT block (default
    Stage 6 tolerance: bound 0.0315 V < 0.05 V; every sample is flagged warm-up from the rest start)."""
    cfg = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5(targets=((1.0, 0.5),)))
    fs, n, t0 = 2.0 ** 15, 40, 3.0e-3
    a = adc.ADCConfig(12, 8.0)
    r7 = S7.simulate(cfg, fs, n, t0, a, masked_policy="flag")
    d = S6.simulate(cfg, grid(fs, n, t0)).deterministic
    ch = r7.channel("real")
    assert r7.stage6.route["deterministic"] == S6.ROUTE_62B
    assert not hasattr(d, "output_error_bound_v")                    # the bound is NOT on det itself
    bnd = np.asarray(d.filtered.output_error_bound_v, float)
    assert ch.analog_error_bound_max_v == float(np.nanmax(bnd)) > 0.0
    assert ch.bound_over_half_lsb == ch.analog_error_bound_max_v / (0.5 * a.step_v)
    assert ch.n_warm_up is not None and ch.n_warm_up == int(np.count_nonzero(d.filtered.warm_up)) > 0
    assert eq_nan(ch.x_v, S6.simulate(cfg, grid(fs, n, t0)).output_v)
    assert any("NOT certified" in w for w in r7.warnings)           # 0.0315 V > Delta/2 = 1.95 mV


def test_respiration_route_62b_resp_bound_and_warmup_carried():
    """CW respiration route (6.2b filter_equivalent_input): bound and warm-up are those of det.filtered (a mutant that
    reads them from det would lose both: bound NaN, warm-up None)."""
    resp = S6.RespirationInput(amplitude_v=0.8, wavelength_m=0.125, displacement_m=0.02, rate_hz=0.25, phase0_rad=0.6,
                               dc_v=0.1)
    cfg = S6.Stage6Config(chain=CAS.IFChain(lpf=F.design("butterworth", 4, 1.0)), respiration=resp)
    a = adc.ADCConfig(10, 2.0)
    r7 = S7.simulate(cfg, 512.0, 400, 0.0, a, masked_policy="flag")
    d = S6.simulate(cfg, grid(512.0, 400, 0.0)).deterministic
    ch = r7.channel("real")
    assert r7.stage6.route["deterministic"] == S6.ROUTE_62B_RESP
    assert not hasattr(d, "output_error_bound_v")
    bnd = np.asarray(d.filtered.output_error_bound_v, float)
    assert ch.analog_error_bound_max_v == float(np.nanmax(bnd)) > 0.0
    assert ch.bound_over_half_lsb == ch.analog_error_bound_max_v / (0.5 * a.step_v)
    assert ch.n_warm_up is not None and ch.n_warm_up == int(np.count_nonzero(d.filtered.warm_up)) > 0
    assert not any("NOT certified" in w for w in r7.warnings)       # bound 7.4e-6 V << Delta/2 = 1.95e-3 V


def test_undefined_stage6_bound_is_ignored_where_nan_and_unknown_when_absent(monkeypatch):
    """STUB test (Stage 6 never produced an undefined bound on a valid sample in the scenes checked, so the block is
    replaced to inject one; the samples are the real unity-chain ones): NaN entries of output_error_bound_v are skipped by
    the max (an undefined bound is not a bound); when EVERY valid bound is undefined (or the block has none) the bound is NaN
    and a warning says the bound is UNKNOWN and the codes are not certified (unknown -> UNKNOWN, never a silent 0)."""
    n = 6
    a = adc.ADCConfig(12, 8.0)
    bnd = np.array([0.001, math.nan, 0.003, 0.002, math.nan, 0.0005])
    monkeypatch.setattr(S7, "_block", lambda *args: SimpleNamespace(output_error_bound_v=bnd, warm_up=None))
    ch = S7.simulate(CFG_UNITY, 4000.0, n, T0, a).channel("real")
    assert ch.analog_error_bound_max_v == 0.003 and ch.n_warm_up is None
    assert ch.bound_over_half_lsb == 0.003 / (0.5 * a.step_v)
    monkeypatch.setattr(S7, "_block", lambda *args: SimpleNamespace(output_error_bound_v=np.full(n, math.nan),
                                                                    warm_up=None))
    r = S7.simulate(CFG_UNITY, 4000.0, n, T0, a)
    assert math.isnan(r.channel("real").analog_error_bound_max_v)
    assert any("UNKNOWN" in w and "NOT certified" in w and "real" in w for w in r.warnings)
    monkeypatch.setattr(S7, "_block", lambda *args: SimpleNamespace())             # a block without a bound at all
    r = S7.simulate(CFG_UNITY, 4000.0, n, T0, a)
    assert math.isnan(r.channel("real").analog_error_bound_max_v) and any("UNKNOWN" in w for w in r.warnings)
    monkeypatch.undo()
    assert not any("UNKNOWN" in w for w in S7.simulate(CFG_UNITY, 4000.0, n, T0, a).warnings)


def test_pair_valid_is_the_intersection_of_the_channel_masks():
    """On the reachable I/Q scenes the I and Q masks coincide (checked at t0 = 0: both mask the first instant), which made the
    `&` of pair_valid untestable through simulate(). The property is exercised on a result whose channel masks are replaced
    by two DIFFERENT masks (dataclasses.replace; stub of the data, not of the code): pair_valid = valid_i AND valid_q (AND,
    not OR, not the first channel only), and on the real route it is that channel's mask."""
    cfg = S6.Stage6Config(chain=UNITY, stage5=cfg5(iq=iqm.IQConfig()))
    r = S7.simulate(cfg, 1300.0, 6, 0.0, ADC8, masked_policy="flag")
    assert np.array_equal(r.channel("i").valid, r.channel("q").valid)           # coincide on the real scene
    mi = np.array([True, True, False, True, False, True])
    mq = np.array([True, False, True, True, False, False])
    r2 = dataclasses.replace(r, channels=(dataclasses.replace(r.channel("i"), valid=mi),
                                          dataclasses.replace(r.channel("q"), valid=mq)))
    assert np.array_equal(r2.pair_valid, mi & mq) and not np.array_equal(mi & mq, mi) and not np.array_equal(mi & mq, mi | mq)
    rr = S7.simulate(CFG_UNITY, 1300.0, 6, 0.0, ADC8, masked_policy="flag")
    assert np.array_equal(rr.pair_valid, rr.channel("real").valid)


# ---- M-4 (b)(c)(d): aaf.fs_hz above fs, declared 0, aaf without range plus declared
def test_aaf_fs_above_fs_refused_too():
    """cfg6.aaf.fs_hz != fs is refused in BOTH directions (the existing test covers aaf.fs < fs)."""
    for aaf_fs, fs in ((1301.0, 1300.0), (1300.0, 1299.0), (2600.0, 1300.0)):
        with pytest.raises(S7.Stage7Refusal) as e:
            S7.simulate(cfg_aaf(aaf_fs), fs, 9, T0, ADC8)
        assert e.value.parameter == "cfg6.aaf.fs_hz"
    assert S7.simulate(cfg_aaf(1300.0), 1300.0, 3, T0, ADC8).nyquist.status == "VIOLATED"        # equal: accepted


def test_declared_fb_max_zero_margin_is_infinite():
    """declared f_b,max = 0 (no beat): 2 f_b,max = 0 < f_s, SATISFIED and strict, margin ratio f_s / 0 = +inf (stated, not
    a ZeroDivisionError), the alias of 0 Hz is 0 (zone 1), the report prints."""
    r = S7.simulate(CFG_UNITY, 1300.0, 9, T0, ADC8, declared_fb_max_hz=0.0)
    nq = r.nyquist
    assert nq.status == "SATISFIED" and nq.strict is True and nq.at_boundary is False
    assert nq.margin_ratio == math.inf and nq.nyquist_rate_min_hz == 0.0 and nq.fb_max_hz == 0.0
    assert float(nq.fb_max_alias.alias_hz) == 0.0 and int(nq.fb_max_alias.zone) == 1
    assert "f_s / (2 f_b,max) = inf" in r.report()


def test_aaf_without_range_accepts_a_declared_fb_max():
    """aaf declared but no range_of_interest_m: Stage 6 gives NO f_b,max, so a declared value is accepted (the refusal is
    only where Stage 6 provides one); the alias rows (automatic transition / sum-region rows and the declared tone) and
    the fold fraction are still evaluated; without a declared value Nyquist is NOT_EVALUATED."""
    fs = 1300.0
    tone = AAF.tone_component("t1000", 1000.0, 0.5)
    cfg = cfg_aaf(fs, extra=(tone,), rng=None)
    r = S7.simulate(cfg, fs, 3, T0, ADC8, declared_fb_max_hz=860.0)
    assert r.nyquist.status == "VIOLATED" and r.nyquist.fb_max_source.startswith("DECLARED")
    assert r.nyquist.fb_max_hz == 860.0 and [x.name for x in r.alias_rows][-1] == "t1000" and len(r.alias_rows) == 3
    assert r.statuses["alias_rows"].startswith("EVALUATED") and r.statuses["fold_fraction"].startswith("EVALUATED")
    assert r.fold is not None and r.alias_rows[-1].alias_hz == 300.0 and r.alias_rows[-1].inverted is True
    r4 = S7.simulate(cfg_aaf(4000.0, extra=(tone,), rng=None), 4000.0, 3, T0, ADC8, declared_fb_max_hz=860.0)
    assert r4.nyquist.status == "SATISFIED" and r4.nyquist.margin_ratio == pytest.approx(4000.0 / 1720.0, rel=1e-12)
    n0 = S7.simulate(cfg, fs, 3, T0, ADC8)
    assert n0.nyquist.status == "NOT_EVALUATED" and [x.name for x in n0.alias_rows][-1] == "t1000"
    # with a range, the same declared value is refused (existing behaviour): the two cases are distinguished
    with pytest.raises(S7.Stage7Refusal) as e:
        S7.simulate(cfg_aaf(fs, extra=(tone,), rng=1.0), fs, 3, T0, ADC8, declared_fb_max_hz=860.0)
    assert e.value.parameter == "declared_fb_max_hz"


# ---- M-4 (e): band-row alias intervals against a brute-force fold
@pytest.mark.parametrize("fs", [1300.0, 2100.0, 5000.0])
def test_band_row_alias_intervals_equal_a_brute_force_fold(fs):
    """Each band row (the Stage 6 transition and sum-region rows plus three declared bands) carries
    alias_intervals_hz = the image of [f_lo, f_hi] under the fold. The fold is CONTINUOUS and piecewise monotone, so the
    image of an interval is ONE closed interval [min, max] (DERIVED): the brute-force oracle folds 200001 points of the band
    (endpoints included) with math.fmod and compares min / max. Coverage tolerance 1e-9 Hz (DERIVED: fold arithmetic error is
    a few ulp of max f ~ 1e4 Hz, 2.2e-16 * 1e4 ~ 2e-12 Hz); tightness: the fold has slope +-1, so a sample within
    d = (f_hi - f_lo) / N of the true extremum exists and its image is within d of it. Zones: floor(f / (f_s/2)) + 1."""
    extras = (AAF.feedthrough_component("ft_a", 1700.0, 900.0, 0.1), AAF.feedthrough_component("ft_b", 6100.0, 700.0, 0.1),
              AAF.feedthrough_component("ft_c", 2400.0, 300.0, 0.1))
    r7 = S7.simulate(cfg_aaf(fs, extra=extras), fs, 3, T0, ADC8)
    bands = [row for row in r7.alias_rows if not row.is_tone]
    assert {row.name for row in bands} >= {"target0 transition", "sum region", "ft_a", "ft_b", "ft_c"}
    N = 200000
    half = 0.5 * fs
    for row in bands:
        f = np.linspace(row.f_lo_hz, row.f_hi_hz, N + 1)
        img = np.array([(fs - math.fmod(x, fs)) if math.fmod(x, fs) >= half else math.fmod(x, fs) for x in f])
        d = (row.f_hi_hz - row.f_lo_hz) / N
        assert len(row.alias_intervals_hz) == 1
        lo, hi = row.alias_intervals_hz[0]
        assert lo - 1e-9 <= img.min() and img.max() <= hi + 1e-9           # every folded point is covered
        assert img.min() - lo <= d + 1e-9 and hi - img.max() <= d + 1e-9    # and the interval is tight
        assert 0.0 <= lo <= hi <= half
        assert math.isnan(row.alias_hz) and row.inverted is None and row.matches_stage6_row
        assert row.zone_lo == math.floor(row.f_lo_hz / half) + 1 and row.zone_hi == math.floor(row.f_hi_hz / half) + 1
        assert row.alias_intervals_hz == tuple(r7.alias_table.rows[[x.name for x in r7.alias_rows].index(row.name)]
                                               .alias_intervals_hz)
