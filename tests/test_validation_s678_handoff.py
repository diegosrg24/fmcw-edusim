"""VAL678: independent validation of Stage 5 -> 6 -> 7 -> 8 HANDOFFS that earlier evidence exercised only with the UNITY chain, only on I/Q,
or only against the code under test. SYNTHETIC (EXAMPLE scaled scene of tests/test_stage8_rdmap.py: c = 1000 m/s, f_s = 8 kHz).

Every oracle below is independent of the modules under test: scipy.signal (freqs, impulse, butter), scipy.fft, closed forms, or the accepted Stage 5
module as the reference for limiting cases. Tolerances are DERIVED (written next to the assertion) or labelled EMPIRICAL.

  V1  real route == I channel (Stage 5 bit for bit; Stage 6 6.2a vs 6.3; Stage 7 codes) and the Stage 8 real map equals the EXACT DFT identity
      2 DFT(Re z)(k) = Z(k) + conj(Z(-k)) of the I/Q levels (real vs I/Q consistency, sign of the declared beat included)
  V2  I/Q route with a REAL low-pass chain: levels against the continuous-time steady-state reference H(f_b) z (scipy freqs), certified bound
      encloses the measured deviation, the Stage 8 map peak sits at the analytic range, and input_certified is False for the stated reason
  V3  real moving-target route Stage 5 -> 6.2b -> 7 -> 8: sign of Doppler / velocity against the independent column phase slopes of the Stage 5
      beat (negative control: the opposite declared beat sign)
  V4  noise level end to end: closed-form Butterworth noise bandwidth -> 6.4a variance -> seeded realization -> 7.1 ADC -> Stage 8 map cell power
  V5  input_certified truth table against the rule written in the Stage 8 documentation
  V6  warm-up propagation Stage 6 -> 7 -> 8 on a real chain (flag prefix, chirp exclusion, decertification when kept)
  V6c warm_up_epsilon_v on the 6.3 routes against an independent rest-start transient (F3 corrected where the blocks allow it)
  X1/X2 findings F1 / F2 CORRECTED (were xfail strict): declared f_b,max verified against the Stage 5 targets, declared slope / c compared with the
        Stage 7 configuration; see build_ext/val678/VAL678_REPORT.md
"""
import dataclasses
import math

import numpy as np
import pytest
import scipy.fft as sfft
from scipy import signal

import test_stage8_rdmap as T
from fmcwsim import adc
from fmcwsim import dsp_rdmap as rm
from fmcwsim import dsp_record as R
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as FLT
from fmcwsim import if_noise as NZ
from fmcwsim import if_noise_paths as NP
from fmcwsim import iq as iqm
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import stage7 as S7
from fmcwsim import stage8

EPS = float(np.finfo(float).eps)
FS, MS, NREP = T.FS, T.MS, T.NREP
JLO, JHI, K = T.JLO, T.JHI, T.K
_TRAPZ = getattr(np, "trapezoid", None) or np.trapz
KW = dict(slope_hz_per_s=T.S_SLOPE, wavelength_m=T.LAM, t_rep_s=T.T_REP, t_keep_start_s=T.KEEP_LO, t_keep_stop_s=T.KEEP_HI, c_mps=T.C_S)


def lpf(order, fc):
    return CAS.IFChain(lpf=FLT.design("butterworth", order, fc))


def sim7(targets, chain, iq, *, nrep=NREP, t0=0.0, tol=1.0e3, adc_cfg=T.ADC12, fb_max=900.0):
    cfg = S6.Stage6Config(chain=chain, stage5=T.cfg5(targets, iqm.IQConfig() if iq else None), output_tolerance_v=tol)
    return S7.simulate(cfg, FS, nrep * MS, t0, adc_cfg, masked_policy="flag", declared_fb_max_hz=fb_max)


# ============================================================================================ V1 real route == I channel, exact DFT identity
@pytest.fixture(scope="module")
def two_routes():
    tg = [(0.5, 0.0, 1.0, T.calibrated(0.5)), (0.95, 0.0, 1.0, T.calibrated(0.95))]
    ch = lpf(4, 1500.0)
    return tg, sim7(tg, ch, False), sim7(tg, ch, True)


def test_v1_stage5_real_difference_is_the_real_part_of_the_complex_beat_bit_for_bit():
    """Limiting case of the accepted Stage 5: the real-channel difference field IS Re(z) (I = real mixer output): exact equality, NaN where masked."""
    tg = [(0.5, 0.0, 1.0, T.calibrated(0.5)), (0.95, 0.0, 1.0, T.calibrated(0.95))]
    t = np.arange(NREP * MS) / FS
    d = np.asarray(s5.simulate(T.cfg5(tg), t).difference_v)
    z = np.asarray(s5.simulate(T.cfg5(tg, iqm.IQConfig()), t).complex_difference_v)
    assert np.array_equal(np.isfinite(d), np.isfinite(z)) and np.isfinite(d).sum() == d.size - 4 * NREP
    assert np.array_equal(d, z.real, equal_nan=True)


def test_v1_real_route_62a_and_iq_route_63_give_the_same_I_samples_and_codes(two_routes):
    """6.2a (real) and 6.3 (I channel) are two implementations of the same causal filter on the same Stage 5 samples. EMPIRICAL tolerance 1e-9 V
    (observed 2.6e-11 V; both are FOH of the same data, differing only by the expm / residue arithmetic, roundoff ~ 1e3 eps x 8 V = 2e-12)."""
    _, r_real, r_iq = two_routes
    xr, xi = r_real.channel("real").x_v, r_iq.channel("i").x_v
    assert np.array_equal(np.isfinite(xr), np.isfinite(xi))
    ok = np.isfinite(xr)
    assert np.max(np.abs(xr[ok] - xi[ok])) <= 1e-9
    assert np.array_equal(r_real.channel("real").codes[ok], r_iq.channel("i").codes[ok])         # identical codes: 1e-9 V is far below a code boundary here
    assert r_real.route == "real" and r_iq.route == "iq"


def test_v1_real_map_equals_the_exact_dft_identity_of_the_iq_levels_and_the_declared_sign(two_routes):
    """x = Re z  =>  DFT(x)(k) = [Z(k) + conj(Z(-k))] / 2 (EXACT, scipy.fft on the Stage 7 levels). The Stage 8 real map (one-sided amplitude
    convention, 2 x DFT / N) must equal Z(k) + conj(Z(-k)) at fast-frequency index -r for beat_sign = -1 (up ramp: the line of z sits at -|f_b|),
    and at +r for beat_sign = +1: this checks the declared sign, the mirrored axis and the real/IQ normalization at once. Tolerance DERIVED:
    FFT rounding <= 16 eps log2(N) max|x| (both sides) = 16 * 2.2e-16 * 11.3 * 2 V."""
    _, r_real, r_iq = two_routes
    xr = r_real.channel("real").level_v.reshape(NREP, MS)[:, JLO:JHI]
    zi = (r_iq.channel("i").level_v + 1j * r_iq.channel("q").level_v).reshape(NREP, MS)[:, JLO:JHI]
    assert np.array_equal(xr, zi.real)                                                              # Stage 7 levels: real route == I channel
    Z = sfft.fft2(zi) / zi.size
    tol = 16 * EPS * math.log2(zi.size) * float(np.max(np.abs(zi))) * 2
    Mn, Kn = zi.shape
    for sign in (-1, +1):
        mp = rm.range_doppler_map(r_real, beat_sign=sign, window_range="rectangular", window_doppler="rectangular", **KW)
        worst = 0.0
        for row in range(Mn):
            d = row - Mn // 2                                                                       # fftshifted Doppler index
            for r in range(mp.values.shape[1]):
                if not mp.valid[row, r]:
                    continue
                kf = (sign * r) % Kn                                                                # fast-frequency index of the declared line sign
                # real data: 2 DFT(x)(kf, d) = Z(kf, d) + conj(Z(-kf, -d))
                exp = Z[d % Mn, kf] + np.conj(Z[(-d) % Mn, (-kf) % Kn])
                worst = max(worst, abs(mp.values[row, r] - exp))
        assert worst <= tol, (sign, worst, tol)
    # and the physics: for a real record the declared sign selects the Doppler direction only (V3); the RANGE of a stationary scene is the same
    ps = {s: rm.find_peaks(rm.range_doppler_map(r_real, beat_sign=s, window_range="hann", window_doppler="rectangular", **KW), 2) for s in (-1, +1)}
    for s in (-1, +1):
        got = sorted(p.range_m for p in ps[s])
        assert all(abs(g - e) <= 0.5 * T.CELL_R * 1.001 for g, e in zip(got, (0.5, 0.95)))


# ================================================================================================= V2 I/Q route through a real low-pass chain
def test_v2_iq_lowpass_levels_against_continuous_time_steady_state_and_the_certified_bound():
    """Stage 5 I/Q beat z (single target, 0.7 m, |z| = 1.5 V, f_b = -S 2R/c = -560 Hz CLOSED FORM) through a Butterworth-4 1500 Hz chain
    (route 6.3 filter_iq), sampled at 8 kHz, 12-bit ADC. Independent reference: y_ref = H(j 2 pi f_b) z with H from scipy.signal.butter / freqs.
    DERIVED allowance for the module's FOH propagation on samples: ||h||_1 h^2 K / 8 with K = sup|z''| = A (2 pi f_b)^2 and ||h||_1 integrated
    from scipy.signal.impulse (the Stage 5 beat is a pure tone in the kept window; chirps >= 1 are used so the chain has seen the segment start).
    The ADC adds at most Delta/2 (ideal mid-tread, exact). The CERTIFIED Stage 6 bound must enclose the measured deviation (that is its claim)."""
    R0, A = 0.7, 1.5
    tg = [(R0, 0.0, 1.0, T.calibrated(R0))]
    r7 = sim7(tg, lpf(4, 1500.0), True)
    fb = -T.S_SLOPE * 2 * R0 / T.C_S
    assert fb == pytest.approx(-560.0, rel=1e-12)
    b, a = signal.butter(4, 2 * math.pi * 1500.0, analog=True)
    H = signal.freqs(b, a, [2 * math.pi * fb])[1][0]
    t = np.arange(NREP * MS) / FS
    z5 = np.asarray(s5.simulate(T.cfg5(tg, iqm.IQConfig()), t).complex_difference_v)
    tt = np.linspace(0.0, 0.05, 400001)
    _, h = signal.impulse((b, a), T=tt)
    l1 = float(_TRAPZ(np.abs(h), tt))
    h_s = 1.0 / FS
    foh = l1 * h_s ** 2 / 8.0 * A * (2 * math.pi * abs(fb)) ** 2
    ci, cq = r7.channel("i"), r7.channel("q")
    x = (ci.x_v + 1j * cq.x_v).reshape(NREP, MS)[:, JLO:JHI]
    ref = (H * z5).reshape(NREP, MS)[:, JLO:JHI]
    dev = np.abs(x - ref)[1:]
    assert np.all(np.isfinite(dev)) and float(np.max(dev)) <= foh, (float(np.max(dev)), foh)        # DERIVED enclosure of the module output
    assert float(np.max(dev)) >= 0.5 * foh                                                          # and the allowance is not vacuous (>= 50 % used)
    lev = (ci.level_v + 1j * cq.level_v).reshape(NREP, MS)[:, JLO:JHI]
    half_lsb = ci.adc_config.step_v / 2 * (1 + 1e-12)
    assert np.max(np.abs(lev.real - x.real)) <= half_lsb and np.max(np.abs(lev.imag - x.imag)) <= half_lsb      # 7.1: |error| <= Delta/2 per channel
    # the certified bound (module value; the claim under test) encloses the measured deviation at every kept sample
    bnd = np.asarray(r7.stage6.deterministic.i.output_error_bound_v).reshape(NREP, MS)[:, JLO:JHI]
    assert np.all(dev <= bnd[1:]) and float(np.max(bnd)) >= 20 * float(np.max(dev))                # valid but ~70x pessimistic here (see report)
    res = stage8.process(r7, window_range="hann", window_doppler="rectangular", **KW)
    p = res.peaks[0]
    assert abs(p.range_m - R0) <= 0.5 * T.CELL_R * 1.001 and abs(p.velocity_mps) < 1e-12
    half = abs(np.sum(T.hann_p(K) * np.exp(-2j * np.pi * 0.5 * np.arange(K) / K))) / T.hann_p(K).sum()   # Hann worst straddle (closed form)
    gain = abs(H) * A
    assert half * gain * (1 - 0.03) - foh <= p.amplitude_v <= gain * (1 + 0.03) + foh              # DERIVED bracket (3 % leakage, as test_stage8_rdmap)
    # Stage 8 certification: NOT certified, for the documented reason (certified bound > Delta/2), although Nyquist is SATISFIED by declaration
    assert not res.input_certified and res.input_status.nyquist_status == "SATISFIED"
    assert res.input_status.bound_over_half_lsb > 1.0
    assert any("bound_over_half_lsb" in r for r in res.input_status.reasons_not_certified)


# ======================================================================================== V3 real moving route 6.2b -> Stage 7 -> Stage 8
@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_v3_real_moving_route_62b_to_stage8_sign_against_independent_column_slopes(v):
    """Stage 5 REAL channel, moving target (6.2b propagate_extended through a single Butterworth-4 2500 Hz filter), Stage 7 real route, Stage 8 with
    the declared beat_sign = -1 (up ramp). The independent oracle is the per-column phase slope of the Stage 5 COMPLEX beat (np.unwrap; no FFT, no dsp):
    receding (v > 0) has a NEGATIVE slope (f_D = -2 v / lambda < 0). The map peak must have sign(v_map) = sign(v), f_D inside the EMPIRICAL bracket of
    the per-column Doppler (as tests/test_stage8_rdmap.py, widened by half a padded Doppler cell); the opposite declared sign leaves the bracket."""
    nm, jlo = T.NREP_M, T.JLO_M
    s = T.calibrated(T.R_REF, v)
    tgm = [(T.R_REF, v, 1.0, s)]
    r7 = sim7(tgm, lpf(4, 2500.0), False, nrep=nm)
    assert r7.stage6.route["deterministic"].startswith("6.2b")
    z = T.stage5_beat(tgm, nm)
    sl = T._column_slopes(np.where(np.isfinite(z), z, 0.0))
    fd_cols = sl / (2 * math.pi * T.T_REP)
    assert np.all(np.sign(sl) == -np.sign(v))                                                       # independent: receding -> negative Doppler
    kw = dict(KW, t_keep_start_s=jlo / FS, window_range="hann", window_doppler="rectangular", n_fft_doppler=256)
    half_cell = 0.5 / (256 * T.T_REP)
    lo, hi = fd_cols.min() - half_cell, fd_cols.max() + half_cell
    lo, hi = min(lo, hi), max(lo, hi)
    p = stage8.process(r7, beat_sign=-1, **kw).peaks[0]
    assert lo <= p.doppler_hz <= hi and np.sign(p.velocity_mps) == np.sign(v) and np.sign(p.doppler_hz) == -np.sign(v)
    assert p.range_m > 0 and abs(p.range_m - T.R_REF) <= 0.35                                       # mean range over the record (R moves |v| M T = 0.2 m)
    q = stage8.process(r7, beat_sign=+1, **kw).peaks[0]
    assert np.sign(q.velocity_mps) == -np.sign(v) and not (lo <= q.doppler_hz <= hi)                # NEGATIVE CONTROL (declared hypothesis reversed)


# ====================================================================================================== V4 noise level end to end
def test_v4_map_noise_power_equals_the_closed_form_chain_variance_through_6_4a_the_realization_and_the_adc():
    """Chain: Butterworth-2 2 MHz + amplifier e_n = 3.4e-5 V/sqrt(Hz) (the white chain of test_stage8_integration). CLOSED FORM (independent): the
    one-sided noise bandwidth of a Butterworth-n filter is fc (pi/2n)/sin(pi/2n), so sigma^2 = e_n^2 fc (pi/4)/sin(pi/4). (1) the 6.4a variance equals it
    (1e-6 relative: the module's own quadrature tolerance eps = 1e-6); (2) samples of 40 seeded 6.4b realizations at 8 kHz (>> correlation time: i.i.d.)
    have variance sigma^2 within 5 standard errors sqrt(2/n) (Gaussian: Var of the sample variance); (3) the quantized record adds Delta^2/12 (7.1
    MODEL, Delta = 16/4096 V, 5e-4 relative here) and the real-channel map cell power (one-sided amplitude convention: v = 2 DFT / N, rectangular
    windows) has E|v|^2 = 4 (sigma^2 + Delta^2/12) / N with N = M K; 40 maps x 1240 cells, cells are pairwise conjugate-dependent so n_eff = n / 2:
    mean within 5 / sqrt(n_eff) (relative). Seeds fixed: reproducible."""
    chain = CAS.IFChain(lpf=FLT.design("butterworth", 2, 2.0e6), e_n_v_per_sqrt_hz=3.4e-5)
    sig2 = (3.4e-5) ** 2 * 2.0e6 * (math.pi / 4) / math.sin(math.pi / 4)
    ov = NZ.output_variance(chain, (NZ.amplifier_source(chain),))
    assert ov.total_variance_v2 == pytest.approx(sig2, rel=1e-6)
    m_chirps = 64
    n = m_chirps * MS
    t = np.arange(n) / FS
    cell, samples = [], []
    for seed in range(1, 41):
        obs = NP.observable_if(chain, t, np.zeros(n), sources=(NP.amplifier_source(chain),), seed=seed, deterministic_provenance="zero deterministic",
                               start="stationary")
        samples.append(obs.noise_v)
        out = adc.quantize(obs.noise_v, T.ADC12)
        assert out.n_saturated == 0
        mp = rm.range_doppler_map(R.from_adc_output(out, FS), beat_sign=-1, window_range="rectangular", window_doppler="rectangular", **KW)
        cell.append(np.abs(mp.values[mp.valid]) ** 2)
    s = np.concatenate(samples)
    assert abs(float(np.var(s)) / sig2 - 1.0) <= 5 * math.sqrt(2.0 / s.size)
    delta = T.ADC12.step_v
    expect = 4.0 * (sig2 + delta ** 2 / 12.0) / (m_chirps * K)
    c = np.concatenate(cell)
    assert abs(float(np.mean(c)) / expect - 1.0) <= 5.0 / math.sqrt(c.size / 2.0)


# ================================================================================================== V5 input_certified truth table
@pytest.fixture(scope="module")
def unity_iq():
    return T._stage7([(T.R1, 0.0, 1.0, T.calibrated(T.R1)), (T.R2, 0.0, 1.0, T.calibrated(T.R2))])


def rule(status, at_boundary, over, kept_sat, kept_warm):
    """The input_certified rule as WRITTEN in the Stage 8 / dsp_record documentation: (a) Nyquist SATISFIED and not only at the boundary, (b) the
    certified bound <= Delta/2 (bound_over_half_lsb <= 1, finite), (c) no saturated sample in the matrix, (d) no warm-up sample in the matrix."""
    return status == "SATISFIED" and not at_boundary and math.isfinite(over) and over <= 1.0 and kept_sat == 0 and kept_warm == 0


def with_flags(r7, *, status=None, at_boundary=None, over=None, sat_at=None):
    kw = {}
    if status is not None or at_boundary is not None:
        kw["nyquist"] = dataclasses.replace(r7.nyquist, status=status or r7.nyquist.status,
                                            at_boundary=r7.nyquist.at_boundary if at_boundary is None else at_boundary)
    chans = []
    for c in r7.channels:
        upd = {}
        if over is not None:
            upd["bound_over_half_lsb"] = over
        if sat_at is not None:
            s = np.array(c.saturated, copy=True)
            s[sat_at] = True
            s.setflags(write=False)
            upd["saturated"] = s
            upd["n_saturated"] = c.n_saturated + 1
        chans.append(dataclasses.replace(c, **upd) if upd else c)
    if over is not None or sat_at is not None:
        kw["channels"] = tuple(chans)
    return dataclasses.replace(r7, **kw)


CASES = [
    ("clean", {}, ("SATISFIED", False, 0.0, 0, 0)),
    ("nyquist VIOLATED", dict(status="VIOLATED"), ("VIOLATED", False, 0.0, 0, 0)),
    ("nyquist NOT_EVALUATED", dict(status="NOT_EVALUATED"), ("NOT_EVALUATED", False, 0.0, 0, 0)),
    ("nyquist at boundary", dict(at_boundary=True), ("SATISFIED", True, 0.0, 0, 0)),
    ("bound exactly Delta/2", dict(over=1.0), ("SATISFIED", False, 1.0, 0, 0)),
    ("bound just over Delta/2", dict(over=1.0 + 1e-12), ("SATISFIED", False, 1.0 + 1e-12, 0, 0)),
    ("bound UNKNOWN (NaN)", dict(over=math.nan), ("SATISFIED", False, math.nan, 0, 0)),
    ("bound infinite", dict(over=math.inf), ("SATISFIED", False, math.inf, 0, 0)),
    ("saturated sample INSIDE the kept window", dict(sat_at=3 * MS + 30), ("SATISFIED", False, 0.0, 1, 0)),
    ("saturated sample OUTSIDE the kept window", dict(sat_at=3 * MS + 5), ("SATISFIED", False, 0.0, 0, 0)),
]


@pytest.mark.parametrize("name,flags,args", CASES, ids=[c[0] for c in CASES])
def test_v5_input_certified_truth_table(unity_iq, name, flags, args):
    """Boundary cases of every certification input against the written rule. A saturated sample is judged where it is USED (inside the kept
    window of the matrix) by design; a bound / Nyquist / UNKNOWN is judged on the whole Stage 7 record."""
    r7 = with_flags(unity_iq, **flags)
    res = stage8.process(r7, window_range="hann", window_doppler="rectangular", **KW)
    assert res.input_certified is rule(*args), (name, res.input_status.reasons_not_certified)
    assert (len(res.input_status.reasons_not_certified) == 0) == res.input_certified
    if name == "saturated sample OUTSIDE the kept window":
        assert res.input_status.n_saturated == 0 and res.input_status.n_saturated_stage7 == 2                     # I and Q channel carry the flag: whole-record count kept


def test_v5_plain_arrays_are_never_certified_and_a_clean_stage7_record_is():
    plain = stage8.process(T.tone_record(7, 5, 1.0, T.NREP)[0], **KW)
    assert not plain.input_certified
    clean = stage8.process(T._stage7([(0.7, 0.0, 1.0, T.calibrated(0.7))]), **KW)
    assert clean.input_certified and clean.input_status.reasons_not_certified == ()


# ================================================================================================== V6 warm-up propagation 6 -> 7 -> 8
def test_v6_warm_up_flags_reach_stage8_exclusion_and_decertification_on_a_real_chain():
    """Real route 6.2a, LP-4 500 Hz, rest start at t0 = 18 samples into repetition 0, output_tolerance_v = 5 V (the warm-up epsilon of 6.2a defaults to
    it: a smaller value refuses, bound 3.76 V). Ground truth = the Stage 6 flag array itself (np.flatnonzero), never a Stage 7/8 field:
    (1) Stage 7 counts the flagged valid samples; (2) the kept window [19, 80) of repetition 0 starts at record sample 1, touching flag sample 1, so
    exclude_warm_up=True drops exactly that one chirp and the matrix holds no warm-up sample; (3) exclude_warm_up=False keeps it: the matrix counts
    the flagged samples INSIDE the kept windows (1 of the 2 flagged), the whole-record count stays 2, and a decertifying reason is listed."""
    tg = [(0.7, 0.0, 1.0, T.calibrated(0.7))]
    t0 = 18 / FS
    r7 = sim7(tg, lpf(4, 500.0), False, t0=t0, tol=5.0)
    flagged = np.flatnonzero(np.asarray(r7.stage6.deterministic.warm_up))
    assert flagged.tolist() == [0, 1]
    assert r7.channel("real").n_warm_up == 2
    kw = dict(KW, t_keep_start_s=19 / FS, t_keep_stop_s=80 / FS, window_range="hann", window_doppler="rectangular", beat_sign=-1)
    ms, n = MS, NREP * MS
    n_complete = (n + 18 - 80) // ms + 1                                                            # repetitions m with a + m ms + 80 <= n, a = -18
    ex = stage8.process(r7, **kw)
    assert ex.matrix.exclusions.n_chirps_dropped_warm_up == 1 and ex.matrix.n_chirps == n_complete - 1
    assert ex.input_status.n_warm_up == 0 and not any("warm-up" in r for r in ex.input_status.reasons_not_certified)
    keep = stage8.process(r7, exclude_warm_up=False, **kw)
    kept_flagged = int(np.count_nonzero((flagged >= 1) & (flagged < 1 + 61)))                      # flagged record samples inside repetition 0's kept window
    assert kept_flagged == 1 and keep.matrix.n_chirps == n_complete
    assert keep.input_status.n_warm_up == kept_flagged and keep.input_status.n_warm_up_stage7 == 2
    assert not keep.input_certified and any("warm-up" in r for r in keep.input_status.reasons_not_certified)


def test_v6b_warm_up_flag_epsilon_follows_the_tolerance_and_does_not_cover_the_physical_start_up_transient():
    """LIMITATION made measurable (finding VAL678-F3, MINOR; still OPEN on the 6.2a / 6.2b routes: if_chain / if_motion take no separate epsilon and
    they are not editable here; the 6.3 routes are corrected, see test_v6c). The 6.2a warm-up flag is t < t0 + tau_mem with U tail(tau_mem) <= epsilon and epsilon =
    output_tolerance_v (stage6 exposes no separate warm_up_epsilon_v). The documented Stage 7 workflow raises output_tolerance_v above the certified
    bound (3.76 V here), so epsilon is 5 V = 3.3 x the 1.5 V tone: only 2 samples are flagged (1000 V: none), although the response of the chain at rest
    differs from the independent steady state y_ss = Re[H(j 2 pi f_b) z] (scipy.signal.butter / freqs, Stage 5 complex beat) by up to 0.82 V in the
    first kept samples (EMPIRICAL measurement, asserted > 0.5 V) at UNFLAGGED samples. Stage 8 therefore excludes / counts nothing for the transient."""
    R0 = 0.7
    tg = [(R0, 0.0, 1.0, T.calibrated(R0))]
    t0 = 18 / FS
    t = t0 + np.arange(6 * MS) / FS
    b, a = signal.butter(4, 2 * math.pi * 500.0, analog=True)
    H = signal.freqs(b, a, [2 * math.pi * (-T.S_SLOPE * 2 * R0 / T.C_S)])[1][0]
    z5 = np.asarray(s5.simulate(T.cfg5(tg, iqm.IQConfig()), t).complex_difference_v)
    ref = (H * z5).real
    flags = {}
    for tol in (1.0e3, 5.0):
        r6 = S6.simulate(S6.Stage6Config(chain=lpf(4, 500.0), stage5=T.cfg5(tg), output_tolerance_v=tol), t)
        flags[tol] = np.flatnonzero(np.asarray(r6.deterministic.warm_up)).tolist()
        dev = np.abs(np.asarray(r6.output_v) - ref)
        unflagged_kept = dev[2:62]                                                                  # repetition 0, kept window [19, 80) = record 1..60, unflagged part
        assert float(np.nanmax(unflagged_kept)) > 0.5, float(np.nanmax(unflagged_kept))
    assert flags[1.0e3] == [] and flags[5.0] == [0, 1]


def test_v6c_warm_up_epsilon_is_exposed_on_the_63_routes_and_the_flag_encloses_the_transient_to_epsilon():
    """VAL678-F3 (corrected where the blocks allow it). Stage6Config.warm_up_epsilon_v reaches the 6.3 blocks (I/Q route here, LP-4 500 Hz, rest start at
    t0 = 18/f_s, tolerance 1000 V). INDEPENDENT oracle of the rest-start transient: the SAME Stage 6 propagation started 3 repetitions earlier (the Stage 5
    signal is periodic with T_rep = 98 samples, so that chain is in its periodic state at t0) differs from the rest-start output only by the transient:
    tr(t) = |A(t) - B(t)|. The warm-up flag is t < t0 + tau_mem(eps) with U tail(tau_mem) <= eps, so DERIVED claim: at every UNFLAGGED sample tr <= eps
    (asserted for eps = 0.5, 0.05, 0.005 V; observed 0.19, 0.015, 0.0020 V); the flagged count grows as eps shrinks (0 < 15 < 30 < 45 observed); with the
    default (eps = tolerance = 1000 V) nothing is flagged although the transient reaches 1.05 V (EMPIRICAL, asserted > 0.5 V): the coupling is real and is
    now avoidable. The 6.2a / 6.2b / respiration-6.2b routes have no separate epsilon: a value there is REFUSED (rule C6), and an invalid value raises."""
    R0 = 0.7
    tg = [(R0, 0.0, 1.0, T.calibrated(R0))]
    t0 = 18 / FS
    tB = t0 + (np.arange(9 * MS) - 3 * MS) / FS

    def run(t, eps):
        c = S6.Stage6Config(chain=lpf(4, 500.0), stage5=T.cfg5(tg, iqm.IQConfig()), output_tolerance_v=1.0e3, warm_up_epsilon_v=eps)
        d = S6.simulate(c, t).deterministic
        assert d.i.warm_up is not None
        return np.asarray(d.i.output_v) + 1j * np.asarray(d.q.output_v), np.asarray(d.i.warm_up, dtype=bool)
    B, _ = run(tB, None)
    counts = {}
    for eps in (None, 0.5, 0.05, 0.005):
        A, w = run(tB[3 * MS:], eps)
        tr = np.abs(A - B[3 * MS:])
        ok = np.isfinite(tr)
        counts[eps] = int(w.sum())
        if eps is None:
            assert counts[eps] == 0 and float(np.max(tr[ok])) > 0.5                              # blind default: transient 1.05 V, nothing flagged
        else:
            assert float(np.max(tr[ok & ~w])) <= eps, (eps, float(np.max(tr[ok & ~w])))        # DERIVED enclosure at the unflagged samples
            assert np.array_equal(w[:counts[eps]], np.ones(counts[eps], dtype=bool)) and w.sum() == counts[eps]       # a PREFIX of the record
    assert counts[None] == 0 < counts[0.5] < counts[0.05] < counts[0.005]
    # routes without a separate epsilon refuse it; invalid values raise
    with pytest.raises(S6.Stage6Refusal, match="warm_up_epsilon_v"):
        S6.Stage6Config(chain=lpf(4, 500.0), stage5=T.cfg5(tg), output_tolerance_v=5.0, warm_up_epsilon_v=0.05)
    for bad in (0.0, -1.0, math.inf, True, "x"):
        with pytest.raises(ValueError):
            S6.Stage6Config(chain=lpf(4, 500.0), stage5=T.cfg5(tg, iqm.IQConfig()), output_tolerance_v=1.0e3, warm_up_epsilon_v=bad)
    # the coupling is stated in the Stage 7 and Stage 8 reports
    r7 = sim7(tg, lpf(4, 1500.0), True)
    assert "warm-up flag (VAL678-F3)" in r7.report()
    assert "warm-up flag (VAL678-F3)" in stage8.process(r7, window_range="hann", window_doppler="rectangular", **KW).report()


# ============================================ V7 triangle / SFCW (moving and stationary) routes through stage7.simulate (never exercised before)
def _cfg5_wave(w, targets):
    from fmcwsim import stage3 as s3, stage4 as s4
    from fmcwsim import mixer_delay as md, mixer_leakage as ml
    c3 = s3.Stage3Config(w, T.TXC, T.ANT, 0.3, tuple(s3.TargetSpec(*t) for t in targets), c=T.C_S, delay_model="exact")
    c4 = s4.Stage4Config(stage3=c3, antenna=T.ANT_SA, chain=T.EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, T.MULT, None, md.DelayConfig(0.25e-3, 0.1e-3), ml.LeakageConfig())


def _waves():
    from fmcwsim import waveform as wf
    return {"triangle_moving": (wf.make_waveform(wf.example_scaled("triangle")), [(0.8, 1.0, 1.0, 0.003)], 2.0 ** 17, 3000),
            "sfcw_moving": (wf.example_sfcw_scaled(T_step=25e-3), [(0.3, 0.5, 1.0, 0.0002)], 2.0 ** 14, 1700),
            "sfcw_stationary": (wf.example_sfcw_scaled(T_step=25e-3), [(0.3, 0.0, 1.0, 0.0002)], 2.0 ** 14, 1700)}


@pytest.mark.parametrize("name", ["triangle_moving", "sfcw_moving", "sfcw_stationary"])
def test_v7_triangle_and_sfcw_routes_through_stage7_plumbing_and_independent_quantizer(name):
    """Stage 5 real -> 6.2b (single Butterworth-4 1500 Hz) -> stage7.simulate for the waveforms Stage 7 tests never used. Checks, each against an oracle
    that does not use stage7 / adc: (1) samples are the Stage 6 output bit for bit and the masked count equals the NaN count of the Stage 6 array;
    (2) the Stage 7 warm-up count and certified-bound maximum equal those computed here from the Stage 6 block arrays over the valid samples;
    (3) codes / levels / saturation equal the CLOSED-FORM ideal bipolar mid-tread quantizer floor(x/Delta + 1/2) clipped to [-2^(N-1), 2^(N-1)-1];
    (4) an I/Q configuration and an AAF declaration for these scenes are REFUSED by Stage 6 before any sampling (named combination)."""
    w, tg, fs, n = _waves()[name]
    chain = lpf(4, 1500.0)
    cfg = S6.Stage6Config(chain=chain, stage5=_cfg5_wave(w, tg), output_tolerance_v=1.0e3)
    t0 = 3.0 * 2.0 ** -24
    r7 = S7.simulate(cfg, fs, n, t0, T.ADC12, masked_policy="flag", declared_fb_max_hz=900.0)
    c = r7.channel("real")
    r6 = r7.stage6
    assert r7.route == "real" and r6.route["deterministic"].startswith("6.2b")
    assert np.array_equal(c.x_v, np.asarray(r6.output_v), equal_nan=True)
    ok = np.isfinite(np.asarray(r6.output_v))
    assert c.n_masked == int((~ok).sum()) and c.n_valid == int(ok.sum()) and np.array_equal(c.valid, ok)
    blk = r6.deterministic.filtered
    assert c.n_warm_up == int(np.count_nonzero(np.asarray(blk.warm_up, dtype=bool) & ok))
    bnd = np.asarray(blk.output_error_bound_v, dtype=float)[ok]
    assert c.analog_error_bound_max_v == float(np.nanmax(bnd))
    delta, nb = T.ADC12.step_v, T.ADC12.n_bits
    x = np.asarray(r6.output_v)[ok]
    code = np.clip(np.floor(x / delta + 0.5), -(2 ** (nb - 1)), 2 ** (nb - 1) - 1)
    assert np.array_equal(c.codes[ok], code.astype(np.int64)) and np.array_equal(c.level_v[ok], code * delta)
    assert c.n_saturated == int(np.count_nonzero((np.floor(x / delta + 0.5) < -(2 ** (nb - 1))) | (np.floor(x / delta + 0.5) > 2 ** (nb - 1) - 1)))
    assert c.n_masked == 0 or np.all(c.codes[~ok] == 0) and np.all(np.isnan(c.level_v[~ok]))              # placeholders, valid False
    from fmcwsim import iq as _iq
    with pytest.raises(S6.Stage6Refusal):
        S6.Stage6Config(chain=chain, stage5=dataclasses.replace(_cfg5_wave(w, tg), iq=_iq.IQConfig()), output_tolerance_v=1.0e3)
    with pytest.raises(S6.Stage6Refusal):
        S6.Stage6Config(chain=chain, stage5=_cfg5_wave(w, tg), output_tolerance_v=1.0e3,
                        aaf=S6.AAFSpec(fs_hz=fs, band_of_interest_hz=(0.0, 400.0), range_of_interest_m=1.0))


# ================================================ X1 / X2: DEMONSTRATED DEFECTS (xfail strict; the expected behaviour is stated in the report)
def _aliased_iq_stage7(declared):
    """f_s = 4 kHz, R = 3 m: |f_b| = S 2R/c = 2400 Hz > f_s/2 = 2000 Hz (closed form): the record IS aliased (alias 1600 Hz, apparent range -2.08 m)."""
    fs, ms, r0 = 4000.0, 49, 3.0
    t = np.arange(2 * ms) / fs
    a1 = float(np.nanmedian(np.abs(np.asarray(s5.simulate(T.cfg5([(r0, 0.0, 1.0, 1.0)], iqm.IQConfig()), t).complex_difference_v)[ms + 28:ms + 40])))
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=T.cfg5([(r0, 0.0, 1.0, (1.5 / a1) ** 2)], iqm.IQConfig()))
    return S7.simulate(cfg, fs, 24 * ms, 0.0, T.ADC12, masked_policy="flag", declared_fb_max_hz=declared), fs, ms


def _run(r7):
    "The longest contiguous run of valid Stage 7 pairs as from_stage7 keywords (masked boundary instants are never filled)."
    v = np.asarray(r7.pair_valid, dtype=bool)
    best, start = (0, 0), None
    for i, ok in enumerate(list(v) + [False]):
        if ok and start is None:
            start = i
        if not ok and start is not None:
            best = max(best, (i - start, start))
            start = None
    return dict(run=(best[1], best[1] + best[0]), exclude_warm_up=False)


def _kw_aliased(fs, ms):
    return dict(slope_hz_per_s=T.S_SLOPE, wavelength_m=T.LAM, t_rep_s=ms / fs, t_keep_start_s=28 / fs, t_keep_stop_s=40 / fs, c_mps=T.C_S,
                window_range="rectangular", window_doppler="rectangular")


def test_x0_the_aliased_scene_really_aliases_and_a_correct_declaration_decertifies():
    """Control for X1: with the TRUE f_b,max declared, Nyquist is VIOLATED and Stage 8 is not certified; the peak is the alias (-2.083 m, closed form
    R = c (f_s - |f_b|) / (2 S) with the sign of the folded line)."""
    r7, fs, ms = _aliased_iq_stage7(2400.0)
    res = stage8.process(r7, **_kw_aliased(fs, ms))
    assert r7.nyquist.status == "VIOLATED" and not res.input_certified
    cell = T.C_S / (2 * T.S_SLOPE * (12 / fs))                                                      # kept window 12 samples: range cell 0.4167 m
    assert abs(res.peaks[0].range_m - (-T.C_S * (fs - 2400.0) / (2 * T.S_SLOPE))) <= 0.5 * cell * 1.001


def test_x1_certification_does_not_rest_silently_on_an_unverified_declared_fb_max():
    """VAL678-F1 (corrected): a WRONG declaration (100 Hz; closed form |f_b| = S 2R/c = 2400 Hz) still gives Nyquist SATISFIED at Stage 7 (the number is the
    caller's) but Stage 8 now carries its source, compares it with the beat derived from the Stage 5 targets and DECERTIFIES the aliased record with a
    named reason; the CORRECT declaration (2400, control x0) is VIOLATED. The same holds on the record route (dsp_record.from_stage7)."""
    r7, fs, ms = _aliased_iq_stage7(100.0)                                                          # WRONG declaration: true f_b,max = 2400 Hz
    assert r7.nyquist.status == "SATISFIED" and "DECLARED" in r7.nyquist.fb_max_source
    res = stage8.process(r7, **_kw_aliased(fs, ms))
    assert res.peaks[0].range_m < 0                                                                 # the record is aliased (the true range is +3 m)
    st = res.input_status
    assert st.nyquist_status == "SATISFIED" and st.fb_max_source.startswith("DECLARED") and st.fb_max_check == R.FB_CHECK_CONTRADICTED
    assert not res.input_certified and any("declared" in r.lower() and "BELOW" in r for r in st.reasons_not_certified)
    assert f"check: {R.FB_CHECK_CONTRADICTED}" in res.report() and "f_b,max source: DECLARED" in res.report()
    rec = R.from_stage7(r7, **_run(r7))
    assert rec.input_status.fb_max_check == R.FB_CHECK_CONTRADICTED and not rec.input_certified
    assert any("BELOW" in r and "ALIASED" in r for r in rec.input_status.reasons_not_certified)


def _declared_iq(fb_declared, delays=None, ranges=(0.7,)):
    """Stationary I/Q scene (R = 0.7 m by default), Butterworth-4 1500 Hz chain, f_s = 8 kHz, declared f_b,max given (Stage 7)."""
    tg = [(r, 0.0, 1.0, T.calibrated(r)) for r in ranges]
    c5 = T.cfg5(tg, iqm.IQConfig())
    if delays is not None:
        c5 = dataclasses.replace(c5, delays=delays)
    cfg = S6.Stage6Config(chain=lpf(4, 1500.0), stage5=c5, output_tolerance_v=1.0e3)
    return S7.simulate(cfg, FS, NREP * MS, 0.0, T.ADC12, masked_policy="flag", declared_fb_max_hz=fb_declared)


@pytest.mark.parametrize("delays, fb_true", [(None, 560.0), ("hw", 620.0)])
def test_x1_threshold_of_the_declaration_is_the_derived_beat_closed_form(delays, fb_true):
    """The check threshold is |S| max |tau + tau_rx - tau_lo| of the configured stationary targets, here by CLOSED FORM with S = 4e5 Hz/s, c = 1000 m/s,
    R = 0.7 m: tau = 2R/c = 1.4 ms, S tau = 560 Hz; with the receiver / LO delays 0.25 ms / 0.1 ms the hardware part adds S (0.15 ms) = 60 Hz -> 620 Hz.
    A declaration AT the closed-form value is VERIFIED (the rounding allowance DECLARED_FB_RTOL = 4 eps is DERIVED in the module: 3-5 rounded operations),
    one 1e-6 relative BELOW it (a few orders above rounding) is CONTRADICTED, one ABOVE it is VERIFIED; the check does not depend on f_s."""
    import fmcwsim.mixer_delay as md
    dl = md.DelayConfig(0.25e-3, 0.1e-3) if delays else None
    assert T.S_SLOPE * (2 * 0.7 / T.C_S + (0.15e-3 if delays else 0.0)) == pytest.approx(fb_true, rel=1e-12)
    for decl, expect in [(fb_true, R.FB_CHECK_VERIFIED), (fb_true * 1.7, R.FB_CHECK_VERIFIED), (fb_true * (1 - 1e-6), R.FB_CHECK_CONTRADICTED),
                         (0.5 * fb_true, R.FB_CHECK_CONTRADICTED)]:
        r7 = _declared_iq(decl, dl)
        chk, why = R.declared_fb_max_check(r7)
        assert chk == expect, (decl, chk, why)
        assert (why == "") == (expect == R.FB_CHECK_VERIFIED)
        st = R.from_stage7(r7, **_run(r7)).input_status
        assert st.fb_max_check == expect and st.fb_max_source.startswith("DECLARED")
        assert any("BELOW" in r for r in st.reasons_not_certified) == (expect == R.FB_CHECK_CONTRADICTED)
        assert not any("unchecked" in r for r in st.reasons_not_certified)
        if not delays:                         # (the kept window of KW is sized for the zero-delay Stage 5 transitions)
            sm = stage8.process(r7, window_range="hann", window_doppler="rectangular", **KW).input_status
            assert sm.fb_max_check == expect and (sm.fb_max_check == R.FB_CHECK_CONTRADICTED) == any("BELOW" in r for r in sm.reasons_not_certified)


def test_x1_threshold_with_several_targets_is_the_farthest_one():
    """Two stationary targets (0.3 m and 0.7 m): the largest |beat| belongs to the FARTHEST one, closed form S 2 (0.7) / c = 560 Hz (not 240 Hz of the
    nearer one, not their sum): 400 Hz is CONTRADICTED, 560 Hz VERIFIED."""
    assert T.S_SLOPE * 2 * 0.3 / T.C_S == pytest.approx(240.0, rel=1e-12)
    assert R.declared_fb_max_check(_declared_iq(400.0, ranges=(0.3, 0.7)))[0] == R.FB_CHECK_CONTRADICTED
    assert R.declared_fb_max_check(_declared_iq(560.0, ranges=(0.3, 0.7)))[0] == R.FB_CHECK_VERIFIED
    assert R.declared_fb_max_check(_declared_iq(560.0, ranges=(0.7, 0.3)))[0] == R.FB_CHECK_VERIFIED       # order of the targets is irrelevant
    assert R.declared_fb_max_check(_declared_iq(300.0, ranges=(0.3, 0.7)))[0] == R.FB_CHECK_CONTRADICTED


def test_x1_declaration_that_cannot_be_derived_is_not_verified_and_a_stage6_value_is_not_a_declaration():
    """NOT_VERIFIED (named reason, decertifying) for the scenes whose beat the check cannot derive: SFCW (no linear slope) and a MOVING target (the
    beat depends on the observation time); a value DERIVED by Stage 6 (cfg6.aaf range_of_interest_m, if_aaf.fb_max) is DERIVED_BY_STAGE6 with no reason."""
    for name in ("sfcw_stationary", "triangle_moving"):
        w, tg, fs, n = _waves()[name]
        cfg = S6.Stage6Config(chain=lpf(4, 1500.0), stage5=_cfg5_wave(w, tg), output_tolerance_v=1.0e3)
        r7 = S7.simulate(cfg, fs, n, 3.0 * 2.0 ** -24, T.ADC12, masked_policy="flag", declared_fb_max_hz=900.0)
        chk, why = R.declared_fb_max_check(r7)
        assert chk == R.FB_CHECK_NOT_VERIFIED and "DECLARED by the caller" in why and "unchecked number" in why, (name, why)
        assert ("no range-to-beat mapping" in why) == (name == "sfcw_stationary") and ("moving target" in why) == (name == "triangle_moving")
    tg = [(0.7, 0.0, 1.0, T.calibrated(0.7))]
    cfg = S6.Stage6Config(chain=lpf(4, 1500.0), stage5=T.cfg5(tg), output_tolerance_v=1.0e3,
                          aaf=S6.AAFSpec(fs_hz=FS, band_of_interest_hz=(0.0, 400.0), range_of_interest_m=1.0))
    r7 = S7.simulate(cfg, FS, NREP * MS, 0.0, T.ADC12, masked_policy="flag")
    assert r7.nyquist.fb_max_source.startswith("Stage 6") and R.declared_fb_max_check(r7) == (R.FB_CHECK_STAGE6, "")
    assert R.from_stage7(r7, run=(JLO, JHI), exclude_warm_up=False).input_status.fb_max_check == R.FB_CHECK_STAGE6
    assert R.declared_fb_max_check(T._stage7([(0.7, 0.0, 1.0, T.calibrated(0.7))]))[0] == R.FB_CHECK_VERIFIED       # the shared fixture (900 Hz declared)


def test_x1_mapping_certifier_honours_the_declared_fb_max_check():
    """dsp_spectrum.certify_input_status (the mapping path used by the spectra) decertifies a CONTRADICTED / NOT_VERIFIED declaration, and a status
    object built by dsp_record and the mapping of its fields agree; a missing key adds no entry (hand-made mappings keep their old meaning)."""
    from fmcwsim import dsp_spectrum as SP
    clean = {"nyquist_status": "SATISFIED", "bound_over_half_lsb": 0.001, "n_saturated": 0, "n_masked": 0, "n_warm_up": 0}
    assert SP.certify_input_status(clean)[0]
    for chk in ("VERIFIED_AGAINST_TARGETS", "DERIVED_BY_STAGE6", "NOT_APPLICABLE"):
        assert SP.certify_input_status({**clean, "fb_max_check": chk})[0]
    for chk in ("CONTRADICTED", "NOT_VERIFIED"):
        ok, why = SP.certify_input_status({**clean, "fb_max_check": chk})
        assert not ok and any(chk in r for r in why)
    _r = _declared_iq(0.5 * 560.0)
    st = R.from_stage7(_r, **_run(_r)).input_status
    ok, why = SP.certify_input_status(st)
    assert not ok and any("CONTRADICTED" in r for r in why)


def test_x2_declared_slope_inconsistent_with_the_stage7_configuration_is_refused():
    """VAL678-F2 (corrected). The declared |slope| and c are compared with the Stage 7 source's waveform slope B / T_c and Stage 3 c: a mismatch
    larger than stage8.CONSISTENCY_RTOL (1e-6 relative; the range error equals the relative mismatch, R = c f_b / (2 S)) is REFUSED naming the
    parameter; a sawtooth with a negative declared slope is refused (flipped range sign); a 1e-8 relative difference (rounding of a typed value) is
    accepted and the range is the closed form. The refused values are those of explore9.py (slope x2 -> 0.4762 m, c x2 -> 1.9048 m)."""
    r7 = T._stage7([(0.7, 0.0, 1.0, T.calibrated(0.7))])
    w = r7.cfg6.stage5.stage4.stage3.waveform
    assert w.cfg.B / w.cfg.Tc == T.S_SLOPE and r7.cfg6.stage5.stage4.stage3.c == T.C_S
    for bad, par in [(dict(slope_hz_per_s=2 * T.S_SLOPE), "slope_hz_per_s"), (dict(slope_hz_per_s=0.5 * T.S_SLOPE), "slope_hz_per_s"),
                     (dict(slope_hz_per_s=-T.S_SLOPE), "slope_hz_per_s"), (dict(slope_hz_per_s=T.S_SLOPE * (1 + 2e-6)), "slope_hz_per_s"),
                     (dict(c_mps=2 * T.C_S), "c_mps"), (dict(c_mps=T.C_S * (1 - 2e-6)), "c_mps")]:
        with pytest.raises(stage8.Stage8Refusal) as ei:
            stage8.process(r7, **dict(KW, **bad))
        assert ei.value.parameter == par, (bad, ei.value)
    ok = stage8.process(r7, **dict(KW, slope_hz_per_s=T.S_SLOPE * (1 + 1e-8), c_mps=T.C_S * (1 - 1e-8)))
    assert ok.peaks[0].range_m == pytest.approx(0.7, abs=0.5 * T.CELL_R * 1.001) and not any("T_rep" in x for x in ok.warnings)
    # T_rep: an integer multiple (sub-sampled chirp train) is legitimate, a non-multiple is a WARNING (it scales velocities / ambiguity)
    two = stage8.process(r7, **dict(KW, t_rep_s=2 * T.T_REP))
    assert not any("T_rep" in x for x in two.warnings)
    half = stage8._consistency_with_stage7(r7, T.S_SLOPE, T.C_S, 1.5 * T.T_REP)      # (the map itself would slide against the masked instants: function level)
    assert len(half) == 1 and "not a positive integer multiple" in half[0] and "T_rep" in half[0]
    assert stage8._consistency_with_stage7(r7, T.S_SLOPE, T.C_S, 0.5 * T.T_REP)[0].startswith("declared T_rep")      # a fraction (< 1 period) too


def test_x2_triangle_accepts_both_ramp_signs_and_sfcw_is_not_compared_on_slope():
    """The triangle down-ramp has slope -S: |S| is compared, the sign is the caller's; the SFCW waveform has no linear-FM slope: stage8 says so in
    a warning instead of comparing. Exercised at the comparison function (no map needed)."""
    w, tg, fs, n = _waves()["triangle_moving"]
    cfg = S6.Stage6Config(chain=lpf(4, 1500.0), stage5=_cfg5_wave(w, tg), output_tolerance_v=1.0e3)
    r7 = S7.simulate(cfg, fs, n, 3.0 * 2.0 ** -24, T.ADC12, masked_policy="flag", declared_fb_max_hz=900.0)
    S = w.cfg.B / w.cfg.Tc
    cc = stage8._consistency_with_stage7
    c = r7.cfg6.stage5.stage4.stage3.c
    assert cc(r7, S, c, w.T_rep) == () and cc(r7, -S, c, w.T_rep) == ()
    with pytest.raises(stage8.Stage8Refusal):
        cc(r7, 1.01 * S, c, w.T_rep)
    w2, tg2, fs2, n2 = _waves()["sfcw_stationary"]
    cfg2 = S6.Stage6Config(chain=lpf(4, 1500.0), stage5=_cfg5_wave(w2, tg2), output_tolerance_v=1.0e3)
    r72 = S7.simulate(cfg2, fs2, n2, 3.0 * 2.0 ** -24, T.ADC12, masked_policy="flag", declared_fb_max_hz=900.0)
    out = cc(r72, 123.0, r72.cfg6.stage5.stage4.stage3.c, w2.T_rep)
    assert len(out) == 1 and "slope not compared" in out[0]


