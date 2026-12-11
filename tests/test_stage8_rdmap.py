"""Stage 8, task G: fmcwsim/dsp_rdmap.py - 8.10 range-Doppler map. SYNTHETIC (EXAMPLE values; no hardware claim).

Oracles, none sharing code with the module under test:
  O1 scipy.fft / scipy.signal.windows (periodic windows): the full 2-D transform, the coherent gains, the normalisation;
  O2 closed forms: the analytic bin of a tone pair (R = -c f_b/(2 S), v = -lambda f_D/2 evaluated here), the raw peak
     A K M CG_r CG_d, the Dirichlet scalloping of an off-bin tone, the per-cell noise floor s^2 ENBW_r ENBW_d/(K M);
  O3 THE INDEPENDENT SIGNED TEST at map level: the per-chirp phase slope of the Stage 5 I/Q beat measured with np.unwrap + a closed
     form least-squares slope (no FFT, no dsp_*), receding AND approaching, with negative controls (a conjugated record flips it);
  O4 a direct brute-force window peak sidelobe level (padded FFT, first local minimum, maximum beyond it);
  O5 the Stage 5 beat amplitude of a single target (median |z| over the kept columns) and the exact Stage 7 level matrix.
Tolerances are DERIVED (justification beside each) or labelled EMPIRICAL. Moving-target records go through Stage 5 directly (Stage 6
refuses an I/Q scene with moving targets): those records are plain arrays and are never certified.
"""
import dataclasses
import math

import numpy as np
import pytest
import scipy.fft as sfft
import scipy.signal.windows as sw

from fmcwsim import adc
from fmcwsim import antenna as an
from fmcwsim import dsp_radar as dr
from fmcwsim import dsp_rdmap as rm
from fmcwsim import dsp_record as R
from fmcwsim import dsp_slowtime as st
from fmcwsim import if_cascade as CAS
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

# ------------------------------------------------------------------------------------------------ scene (EXAMPLE, scaled)
C_S = 1000.0                                           # propagation speed of the educational scaled scene (m/s)
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
WAVE = wf.make_waveform(wf.example_scaled("sawtooth"))
CFGW = WAVE.cfg
S_SLOPE = CFGW.B / CFGW.Tc                              # 4e5 Hz/s
T_REP = WAVE.T_rep                                      # 12.25 ms
FS = 8000.0
MS = 98                                                 # f_s T_rep
JLO, JHI = 17, 80                                       # kept local samples (K = 63): clear of the Stage 7 masked j = 0, 16, 80, 96
K = JHI - JLO
KEEP_LO, KEEP_HI = JLO / FS, JHI / FS
NREP = 40
ADC12 = adc.ADCConfig(12, 8.0)
LAM = C_S / (CFGW.f0 + 0.5 * CFGW.B)                    # NOMINAL wavelength at the centre carrier (EXAMPLE)
CELL_R = C_S / (2.0 * S_SLOPE * (K / FS))               # range cell c / (2 S t_fast) = 0.15873 m


def stage4cfg(targets):
    return s4.Stage4Config(stage3=s3.Stage3Config(WAVE, TXC, ANT, 0.3, tuple(s3.TargetSpec(*t) for t in targets), c=C_S,
                                                  delay_model="exact"), antenna=ANT_SA, chain=EX_CHAIN, noise=None)


def cfg5(targets, iq=None):
    return s5.Stage5Config(stage4cfg(targets), MULT, iq, md.DelayConfig(), ml.LeakageConfig())


def stage5_beat(targets, nrep):
    """The Stage 5 complex I/Q beat at every instant (NaN at masked boundary instants)."""
    t = np.arange(nrep * MS) / FS
    r = iqm.mix_iq(s4.simulate(stage4cfg(targets), t), MULT, iqm.IQConfig(), total_output_strict=True)
    return np.asarray(r.complex_difference_v)


def beat_amplitude(r_m, v=0.0, jlo=JLO):
    """O5: amplitude of the Stage 5 beat of ONE target with sigma_ref = 1 (median |z| over the kept columns [jlo, 80) of chirp 1)."""
    z = stage5_beat([(r_m, v)], 2).reshape(2, MS)
    return float(np.median(np.abs(z[1, jlo:JHI])))


def calibrated(r_m, v=0.0, amp=1.5, jlo=JLO):
    """sigma_ref giving the beat amplitude `amp` V (the amplitude scales as sqrt(sigma_ref); verified by the test below)."""
    return (amp / beat_amplitude(r_m, v, jlo)) ** 2


def hann_p(n):
    return sw.get_window("hann", n, fftbins=True)


def scipy_window(name, n):
    return np.ones(n) if name == "rectangular" else sw.get_window(name, n, fftbins=True)


def oracle_map(Z, wr, wd, nfr=None, nfd=None):
    """O1: the 2-D windowed transform with scipy.fft, shifted on both axes, divided by sum(w_r) sum(w_d)."""
    m, k = Z.shape
    spec = sfft.fft2(Z * wd[:, None] * wr[None, :], s=(nfd or m, nfr or k))
    return sfft.fftshift(spec) / (wr.sum() * wd.sum())


def tone_record(k0, d0, amp=1.7, m=32, real=False, phase=0.4):
    """EXACT bin-centred tone pair: z[m, n] = A exp(j [2 pi f_b (n - JLO)/f_s + 2 pi f_D m T + phase]), f_b = -k0 f_s / K (negative: positive
    range for the up ramp), f_D = d0 / (M T). real=True: the real channel A cos(...) (positive-frequency line A/2 e^{-j(...)})."""
    n = np.arange(MS)[None, :]
    mm = np.arange(m)[:, None]
    fb = -k0 * FS / K
    fd = d0 / (m * T_REP)
    th = 2 * np.pi * (fb * (n - JLO) / FS + fd * mm * T_REP) + phase
    z = amp * (np.cos(th) if real else np.exp(1j * th))
    return R.from_arrays(z.reshape(-1), FS), fb, fd


def build(rec, **kw):
    args = dict(slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S)
    args.update(kw)
    return rm.range_doppler_map(rec, **args)


# ======================================================================================= exact tone pair: position and amplitude
@pytest.mark.parametrize("wr,wd", [("rectangular", "rectangular"), ("hann", "hann"), ("hamming", "blackman"), ("blackman", "hamming")])
@pytest.mark.parametrize("k0,d0", [(7, 5), (9, -6)])
def test_bin_centred_tone_pair_peak_at_the_analytic_cell_and_closed_form_amplitude(wr, wd, k0, d0):
    """A bin-centred complex tone reads A at the analytic (R, v) cell (O2) and the whole map equals the scipy 2-D transform (O1).
    FFT tolerance DERIVED: |error| <= 16 eps log2(K M) max|Z| (two chained radix-2-like transforms; conservative factor 16); the window arrays
    of dsp_window and scipy are two independent evaluations of the same cosine series (<= 4 eps relative, inside the same margin)."""
    A, m = 1.7, 32
    rec, fb, fd = tone_record(k0, d0, A, m)
    mp = build(rec, window_range=wr, window_doppler=wd)
    Z = np.asarray(rec.samples).reshape(m, MS)[:, JLO:JHI]
    wro, wdo = scipy_window(wr, K), scipy_window(wd, m)
    tol = 16 * EPS * math.log2(K * m) * A
    assert np.max(np.abs(mp.values - oracle_map(Z, wro, wdo))) <= tol
    row, col = m // 2 + d0, K // 2 - k0                           # shifted DFT order -n/2 .. : index = k + n // 2
    p = rm.find_peaks(mp, 1)[0]
    assert (p.row, p.col) == (row, col) and p.amplitude_v == pytest.approx(A, abs=tol)
    r_expect = -C_S * fb / (2 * S_SLOPE)                           # O2: R = -c f_b/(2 S)
    v_expect = -LAM * fd / 2.0                                     # O2: v = -lambda f_D/2
    assert p.range_m == pytest.approx(r_expect, rel=1e-12) and p.velocity_mps == pytest.approx(v_expect, rel=1e-12)
    assert p.doppler_hz == pytest.approx(fd, rel=1e-12) and np.sign(p.velocity_mps) == -np.sign(d0) and p.range_m > 0
    # raw (unnormalised) peak = A K M CG_r CG_d with the coherent gains of scipy's windows (O2)
    raw = rm.raw_peak_amplitude(A, K, m, wro.mean(), wdo.mean())
    assert raw == pytest.approx(A * wro.sum() * wdo.sum(), rel=1e-14)
    assert mp.gain == pytest.approx(wro.sum() * wdo.sum(), rel=1e-12)
    assert float(np.max(mp.magnitude)) * mp.gain == pytest.approx(raw, abs=tol * mp.gain)
    assert mp.coherent_gain_range == pytest.approx(wro.mean(), rel=1e-12) and mp.coherent_gain_doppler == pytest.approx(wdo.mean(), rel=1e-12)
    # no other cell reads A: every other cell is a window sidelobe, strictly below the peak
    other = mp.magnitude.copy()
    other[row, col] = 0.0
    assert float(np.max(other)) < A


@pytest.mark.parametrize("sign,expect_d", [(-1, +1), (+1, -1)])
def test_real_channel_peak_amplitude_and_the_declared_beat_sign(sign, expect_d):
    """Real channel A cos(theta): the positive-frequency line is e^{-j theta} with amplitude A/2, doubled by the one-sided normalisation, so
    the peak reads A. The up-ramp line (f_b < 0) is conj(z): beat_sign = -1 restores the I/Q Doppler sign; the WRONG hypothesis +1 puts the line
    at the mirrored Doppler cell (negative control: a real record cannot observe the sign, it can only be told)."""
    A, m, k0, d0 = 1.3, 32, 7, 5
    rec, fb, fd = tone_record(k0, d0, A, m, real=True)
    mp = build(rec, beat_sign=sign, window_range="hann", window_doppler="hann")
    p = rm.find_peaks(mp, 1)[0]
    assert p.amplitude_v == pytest.approx(A, abs=16 * EPS * math.log2(K * m) * A * 4)
    f_pos = k0 * FS / K
    assert p.col == k0 and mp.beat_freq_hz[p.col] == pytest.approx(f_pos, rel=1e-12)                   # one-sided axis 0 .. K // 2: the line sits in bin k0
    assert p.range_m == pytest.approx(C_S * f_pos / (2 * S_SLOPE), rel=1e-12)                                    # R = c |f_b| / (2 |S|)
    assert p.doppler_hz == pytest.approx(expect_d * abs(fd), rel=1e-12) and mp.conjugated == (sign == -1)
    assert not mp.is_iq and mp.beat_sign == sign and any("DECLARED hypothesis" in w for w in mp.warnings)
    # DC (and for even n_fft the Nyquist) column of a real map is invalid: neither a CUT nor a training cell, never a peak
    assert not mp.valid[:, 0].any() and mp.valid[:, 1:].all()
    with pytest.raises(rm.Stage8Refusal) as ei:
        build(rec)
    assert ei.value.parameter == "beat_sign"
    with pytest.raises(rm.Stage8Refusal) as ei:
        build(rec, beat_sign=2)
    assert ei.value.parameter == "beat_sign"


def test_iq_record_refuses_a_declared_beat_sign_and_even_nfft_invalidates_the_nyquist_column():
    rec, _, _ = tone_record(7, 5, 1.0, 32)
    with pytest.raises(rm.Stage8Refusal) as ei:
        build(rec, beat_sign=-1)
    assert ei.value.parameter == "beat_sign"
    recr, _, _ = tone_record(7, 5, 1.0, 32, real=True)
    mp = build(recr, beat_sign=-1, n_fft_range=64)                 # even n_fft: bin 32 is the Nyquist bin (real Gaussian, not circular)
    assert not mp.valid[:, 0].any() and not mp.valid[:, -1].any() and mp.valid[:, 1:-1].all()
    mp = build(recr, beat_sign=-1, n_fft_range=63)                 # odd n_fft: no Nyquist bin, every bin 1 .. 31 is doubled and valid
    assert not mp.valid[:, 0].any() and mp.valid[:, 1:].all()


# ============================================================================= axes, resolution cells, zero padding, scalloping
def test_axes_and_resolution_cells_against_closed_forms_and_zero_padding_changes_only_the_grid():
    m = 32
    rec, fb, fd = tone_record(7, 5, 1.0, m)
    mp = build(rec, window_range="rectangular", window_doppler="rectangular")
    f = np.fft.fftshift(np.fft.fftfreq(K, 1.0 / FS))
    g = np.fft.fftshift(np.fft.fftfreq(m, T_REP))
    assert np.allclose(mp.beat_freq_hz, f, rtol=0, atol=1e-9) and np.allclose(mp.doppler_hz, g, rtol=0, atol=1e-12)
    assert np.allclose(mp.range_m, -C_S * f / (2 * S_SLOPE), rtol=1e-12, atol=1e-12)             # I/Q: R = -c f_b/(2 S), descending
    assert np.allclose(mp.velocity_mps, -LAM * g / 2.0, rtol=1e-12, atol=1e-12) and np.all(np.diff(mp.velocity_mps) < 0)
    assert mp.range_resolution_m == pytest.approx(C_S / (2 * S_SLOPE * K / FS), rel=1e-14) == pytest.approx(CELL_R, rel=1e-14)
    assert mp.velocity_resolution_mps == pytest.approx(LAM / (2 * m * T_REP), rel=1e-14)
    assert mp.doppler_resolution_hz == pytest.approx(1.0 / (m * T_REP), rel=1e-14)
    assert mp.range_grid_spacing_m == pytest.approx(CELL_R, rel=1e-14) and mp.velocity_grid_spacing_mps == pytest.approx(mp.velocity_resolution_mps)
    # zero padding x4 / x8: the grid is finer, the resolution CELL is unchanged, the padded transform equals the scipy padded transform
    mq = build(rec, window_range="hann", window_doppler="hann", n_fft_range=4 * K, n_fft_doppler=8 * m)
    assert mq.values.shape == (8 * m, 4 * K) and mq.range_resolution_m == mp.range_resolution_m
    assert mq.velocity_resolution_mps == mp.velocity_resolution_mps and mq.doppler_resolution_hz == mp.doppler_resolution_hz
    assert mq.range_grid_spacing_m == pytest.approx(CELL_R / 4, rel=1e-14) and mq.velocity_grid_spacing_mps == pytest.approx(mq.velocity_resolution_mps / 8)
    Z = np.asarray(rec.samples).reshape(m, MS)[:, JLO:JHI]
    assert np.max(np.abs(mq.values - oracle_map(Z, hann_p(K), hann_p(m), 4 * K, 8 * m))) <= 16 * EPS * math.log2(32 * 8 * K * 4) * 1.0
    assert float(np.max(mq.magnitude)) == pytest.approx(1.0, abs=1e-12)                              # the tone is centred on a padded cell too
    for bad in ({"n_fft_range": K - 1}, {"n_fft_doppler": m - 1}, {"n_fft_range": 63.5}, {"n_fft_doppler": True}):
        with pytest.raises(rm.Stage8Refusal) as ei:
            build(rec, **bad)
        assert ei.value.parameter in ("n_fft_range", "n_fft_doppler")


def test_off_bin_tone_scalloping_equals_the_dirichlet_closed_form_and_padding_recovers_the_amplitude():
    """A tone half a cell off the grid in both axes (rectangular windows): on the unpadded grid the peak reads A |D_K(1/2) D_M(1/2)| with the
    normalised Dirichlet kernel D_N(y) = sin(pi y)/(N sin(pi y/N)) (closed form, O2); the x2 padded grid has a cell exactly on the tone and reads A."""
    m, A = 32, 2.0
    rec, _, _ = tone_record(7.5, 5.5, A, m)
    mp = build(rec, window_range="rectangular", window_doppler="rectangular")
    d = lambda y, n: abs(math.sin(math.pi * y) / (n * math.sin(math.pi * y / n)))
    expect = A * d(0.5, K) * d(0.5, m)
    assert float(np.max(mp.magnitude)) == pytest.approx(expect, rel=1e-9)
    assert expect / A == pytest.approx((2 / math.pi) ** 2, rel=2e-3)          # N -> infinity: the rectangular straddle loss 2/pi = -3.92 dB per axis
    assert d(0.5, 32) == pytest.approx(2 / math.pi, rel=3e-3) and d(0.5, K) == pytest.approx(2 / math.pi, rel=1e-3)
    mq = build(rec, window_range="rectangular", window_doppler="rectangular", n_fft_range=2 * K, n_fft_doppler=2 * m)
    assert float(np.max(mq.magnitude)) == pytest.approx(A, abs=1e-9)


# ======================================================================================================= dB with an explicit reference
def test_db_has_an_explicit_reference_and_never_clips_zero():
    rec, _, _ = tone_record(7, 5, 2.0, 32)
    mp = build(rec, window_range="rectangular", window_doppler="rectangular")
    db = rm.to_db(mp, 2.0)
    assert float(np.max(db)) == pytest.approx(0.0, abs=1e-9)                                          # the peak is the reference
    assert float(np.max(rm.to_db(mp, 1.0))) == pytest.approx(20 * math.log10(2.0), abs=1e-9)
    assert float(np.max(rm.to_db(mp, 20.0))) == pytest.approx(-20.0, abs=1e-9)                         # 20 log10(2/20)
    with pytest.raises(TypeError):
        rm.to_db(mp)                                                                                  # there is NO default reference
    for bad in (0.0, -1.0, math.nan, True, "1"):
        with pytest.raises(rm.Stage8Refusal) as ei:
            rm.to_db(mp, bad)
        assert ei.value.parameter == "reference_amplitude_v"
    z = mp.magnitude == 0.0
    mp2 = dataclasses.replace(mp, values=np.where(np.abs(mp.values) < 1e-12, 0.0, mp.values))
    d2 = rm.to_db(mp2, 1.0)
    assert np.all(np.isneginf(d2[np.abs(mp2.values) == 0.0])) and np.isneginf(d2).any()               # exact zero -> -inf, not a floor
    mr = build(tone_record(7, 5, 1.0, 32, real=True)[0], beat_sign=-1)
    assert np.all(np.isnan(rm.to_db(mr, 1.0)[~mr.valid]))                                              # invalid cells are NaN
    with pytest.raises(rm.Stage8Refusal):
        rm.to_db("not a map", 1.0)


# ============================================================================================================ dynamic-range indicator
def brute_psl_db(w):
    """O4: peak sidelobe level by brute force: |FFT(w, 64 N)| normalised, first local minimum = main-lobe edge, maximum beyond it."""
    n = w.size
    mag = np.abs(np.fft.fft(w, 64 * n))[: 32 * n + 1]
    mag = mag / mag[0]
    d = np.diff(mag)
    edge = int(np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0][0]) + 1
    return 20 * math.log10(float(np.max(mag[edge:])))


@pytest.mark.parametrize("wr,wd", [("rectangular", "hann"), ("blackman", "hamming"), ("hann", "hann")])
def test_window_limit_is_minus_the_worst_axis_peak_sidelobe_level(wr, wd):
    """EMPIRICAL grid read-off (1/64 bin, under-reads by < 0.005 dB, dsp_window): agreement with the brute-force O4 to 0.02 dB (a padded
    FFT of the same window; the two read-offs differ only by the grid origin)."""
    m = 32
    mp = build(tone_record(7, 5, 1.0, m)[0], window_range=wr, window_doppler=wd)
    dyn = mp.dynamic_range
    pr, pd = brute_psl_db(scipy_window(wr, K)), brute_psl_db(scipy_window(wd, m))
    assert dyn.psl_range_db == pytest.approx(pr, abs=0.02) and dyn.psl_doppler_db == pytest.approx(pd, abs=0.02)
    assert dyn.window_limit_db == pytest.approx(-max(pr, pd), abs=0.02) and dyn.window_status.startswith("EVALUATED")
    # the classical values (LITERATURE_STATUS section 3, DERIVED at N = 256): -13.26, -31.47, -42.66, -58.11 dB (N = 64 differs by up to 0.2 dB)
    for name, ref in (("rectangular", -13.26), ("hann", -31.47), ("hamming", -42.66), ("blackman", -58.11)):
        assert brute_psl_db(scipy_window(name, 256)) == pytest.approx(ref, abs=0.1)


def test_quantization_floor_formula_and_monte_carlo():
    """Per-cell floor of white input of variance s^2: s^2 ENBW_r ENBW_d / (K M) (x4 for the real one-sided doubling), EXACT; Monte Carlo with
    rectangular windows (independent cells, ENBW = 1): the mean |cell|^2 over n cells has a relative standard error 1/sqrt(n) (exponential
    cells); tolerance 5 standard errors, fixed seed."""
    m, s2 = 32, 2.0 * (0.01 ** 2) / 12.0
    rng = np.random.default_rng(20261127)
    for real, fac in ((False, 1.0), (True, 4.0)):
        pw, n = 0.0, 0
        for _ in range(6):
            x = (rng.standard_normal(m * MS) + (0 if real else 1j * rng.standard_normal(m * MS))) * math.sqrt(s2 / (1 if real else 2))
            mp = build(R.from_arrays(x, FS), window_range="rectangular", window_doppler="rectangular", quantization_step_v=None,
                       beat_sign=-1 if real else None)
            pw += float(np.sum(mp.power[mp.valid]))
            n += int(mp.valid.sum())
        floor = rm.noise_floor_per_cell_v2(s2, mp)
        assert floor == pytest.approx(s2 * fac / (K * m), rel=1e-13)
        assert pw / n == pytest.approx(floor, rel=5 / math.sqrt(n))
    mh = build(tone_record(7, 5, 1.0, m)[0], window_range="hann", window_doppler="blackman")
    assert rm.noise_floor_per_cell_v2(1.0, mh) == pytest.approx(
        (scipy_window("hann", K) ** 2).sum() / scipy_window("hann", K).sum() ** 2 * (scipy_window("blackman", m) ** 2).sum()
        / scipy_window("blackman", m).sum() ** 2, rel=1e-12)
    with pytest.raises(rm.Stage8Refusal):
        rm.noise_floor_per_cell_v2(-1.0, mh)


def test_quantization_error_through_the_map_matches_the_delta2_over_12_floor():
    """The actual 7.1 quantization error of an incommensurate wide-span signal (adc.quantize; O: Delta^2/12 is the uniform-error variance,
    DERIVED in 7.1) through the map: mean |cell|^2 equals the formula within 5 standard errors (independent cells, rectangular windows)."""
    m = 32
    rng = np.random.default_rng(7)
    adcc = adc.ADCConfig(8, 4.0)
    delta = adcc.step_v
    x = rng.uniform(-3.0, 3.0, size=(2, m * MS))                       # wide span (hundreds of LSB), white: the MODEL hypotheses hold
    outs = [adc.quantize(x[i], adcc) for i in (0, 1)]
    err = (outs[0].level_v - x[0]) + 1j * (outs[1].level_v - x[1])
    mp = build(R.from_arrays(err, FS), window_range="rectangular", window_doppler="rectangular", quantization_step_v=delta)
    dyn = mp.dynamic_range
    assert dyn.quantization_status == "EVALUATED" and dyn.noise_floor_v2 == pytest.approx(2 * delta ** 2 / 12 / (K * m), rel=1e-12)
    n = mp.values.size
    assert float(np.mean(mp.power)) == pytest.approx(dyn.noise_floor_v2, rel=5 / math.sqrt(n))


def test_dynamic_range_indicator_logic_limiting_mechanism_and_not_evaluated_cases():
    m = 32
    rec, _, _ = tone_record(7, 5, 1.0, m)
    # window-limited: Delta unknown -> the quantization floor is NOT_EVALUATED (never a silent default)
    mp = build(rec, window_range="hann", window_doppler="hann")
    d = mp.dynamic_range
    assert d.quantization_status == "NOT_EVALUATED" and d.quantization_limit_db is None and d.noise_floor_v2 is None
    assert d.indicator_db == d.window_limit_db and d.limiting == "window sidelobes" and any("quantization floor NOT_EVALUATED" in w for w in mp.warnings)
    # quantization-limited: a coarse step puts the floor above the window limit (FORMULA-level check: a 0.1 V tone with Delta = 0.5 V; the
    # Delta^2/12 hypotheses are NOT claimed there)
    rec, _, _ = tone_record(7, 5, 0.1, m)
    mq = build(rec, window_range="hann", window_doppler="hann", quantization_step_v=0.5)
    dq = mq.dynamic_range
    floor = 2 * 0.5 ** 2 / 12 * (scipy_window("hann", K) ** 2).sum() / scipy_window("hann", K).sum() ** 2 \
        * (scipy_window("hann", m) ** 2).sum() / scipy_window("hann", m).sum() ** 2
    assert dq.noise_floor_v2 == pytest.approx(floor, rel=1e-12)
    # MR-01: the indicator uses the chirp-COHERENT floor s^2 fac_r (error identical in every chirp: |sum w_d E|^2 / sum(w_d)^2 = |E|^2, EXACT
    # for a non-negative window; independent formula, no fac_d), the white-across-chirps limit is reported separately
    coh = 2 * 0.5 ** 2 / 12 * (scipy_window("hann", K) ** 2).sum() / scipy_window("hann", K).sum() ** 2
    assert dq.noise_floor_coherent_v2 == pytest.approx(coh, rel=1e-12)
    assert dq.noise_floor_coherent_v2 / dq.noise_floor_v2 == pytest.approx(m / mq.enbw_doppler_bins, rel=1e-12) and mq.enbw_doppler_bins > 1.4
    assert dq.quantization_limit_white_db == pytest.approx(10 * math.log10(0.01 / floor), rel=1e-9)         # strongest cell power A^2 = 0.01
    assert dq.quantization_limit_db == pytest.approx(10 * math.log10(0.01 / coh), rel=1e-9)
    assert dq.quantization_limit_white_db - dq.quantization_limit_db == pytest.approx(10 * math.log10(m / mq.enbw_doppler_bins), rel=1e-9)
    assert dq.quantization_limit_db < dq.window_limit_db and dq.indicator_db == dq.quantization_limit_db and dq.limiting.startswith("quantization")
    assert "chirp-coherent" in dq.limiting and "upper bound" not in dq.note.replace("neither an upper nor a lower bound", "")
    assert any("chirp-coherent WORST CASE" in w for w in mq.warnings) and "chirp-coherent WORST-CASE floor" in mq.summary() and "NOT an upper bound" in mq.summary()
    # the coherent floor is never below the white one
    assert dq.noise_floor_coherent_v2 >= dq.noise_floor_v2
    # a custom window with a NEGATIVE weight: the worst case over any chirp-to-chirp correlation is (sum|w| / sum w)^2 times the single-chirp floor
    wneg = np.ones(m)
    wneg[3] = -0.5
    mn = build(rec, window_range="hann", window_doppler=wneg, quantization_step_v=0.5)
    assert mn.dynamic_range.noise_floor_coherent_v2 == pytest.approx(coh * (np.abs(wneg).sum() / wneg.sum()) ** 2, rel=1e-12)
    assert mn.dynamic_range.noise_floor_coherent_v2 > coh
    # a fine step: the window limits
    mf = build(rec, window_range="hann", window_doppler="hann", quantization_step_v=1e-6)
    assert mf.dynamic_range.limiting == "window sidelobes" and mf.dynamic_range.indicator_db == mf.dynamic_range.window_limit_db
    # a saturated Stage 7 sample invalidates the hypothesis (checked on the carried status)
    sat = dataclasses.replace(mp.matrix, input_status=dataclasses.replace(mp.input_status, n_saturated=3))
    ms = rm.range_doppler_map(sat, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, c_mps=C_S, quantization_step_v=0.01)
    assert ms.dynamic_range.quantization_status == "NOT_EVALUATED" and "saturated" in ms.dynamic_range.quantization_reason
    assert "never" not in d.note and "NOT included" in d.note and "not a certified accuracy bound" in d.note
    # a refused quantization step
    for bad in (0.0, -1.0, True):
        with pytest.raises(rm.Stage8Refusal) as ei:
            build(rec, quantization_step_v=bad)
        assert ei.value.parameter == "quantization_step_v"


# ======================================================================================== Doppler ambiguity and range migration status
def test_ambiguity_and_migration_status_closed_forms():
    m = 32
    rec, _, _ = tone_record(7, 5, 1.0, m)
    v_max = LAM / (4 * T_REP)
    mp = build(rec)
    a = mp.ambiguity
    assert a.v_max_mps == pytest.approx(v_max, rel=1e-14) and a.doppler_nyquist_hz == pytest.approx(0.5 / T_REP, rel=1e-14)
    assert a.ambiguity_interval_mps == pytest.approx(LAM / (2 * T_REP), rel=1e-14) == pytest.approx(2 * v_max, rel=1e-14)
    assert a.doppler == "UNKNOWN_BOUND" and a.migration == "UNKNOWN_BOUND" and a.migration_ratio_declared is None
    assert a.cell_m == pytest.approx(CELL_R, rel=1e-14) and a.coherent_distance_per_mps_m == pytest.approx(m * T_REP, rel=1e-14)
    assert a.migration_free_speed_mps == pytest.approx(CELL_R / (m * T_REP), rel=1e-14)                     # ratio = 1 exactly there
    free = a.migration_free_speed_mps
    for v_decl, dop, mig in ((0.5 * v_max, "UNAMBIGUOUS_UNDER_DECLARED_BOUND", None), (v_max, "AMBIGUOUS", None), (2 * v_max, "AMBIGUOUS", None),
                             (0.9 * free, None, "WITHIN_CELL"), (1.1 * free, None, "MIGRATES")):
        b = build(rec, v_declared_max_mps=v_decl).ambiguity
        ratio = v_decl * m * T_REP / CELL_R
        assert b.migration_ratio_declared == pytest.approx(ratio, rel=1e-12)
        assert b.migration == ("MIGRATES" if ratio > 1 else "WITHIN_CELL")
        if dop:
            assert b.doppler == dop
    with pytest.raises(rm.Stage8Refusal) as ei:
        build(rec, v_declared_max_mps=-1.0)
    assert ei.value.parameter == "v_declared_max_mps"


def test_peak_near_the_doppler_limit_and_the_alias_identity():
    """A Doppler cell d0 with |d0|/M > 0.45 is within 10 % of +-1/(2 T_rep): NEAR_LIMIT with the aliases listed (none preferred). A tone at
    f_D + k/T_rep produces IDENTICAL slow-time samples (exact aliasing: no silent unwrap is possible), so the two maps are equal."""
    m = 32
    d_near = 15                                                       # 15/32 = 0.469 > 0.45
    rec, _, fd = tone_record(7, d_near, 1.0, m)
    mp = build(rec)
    p = rm.find_peaks(mp, 1)[0]
    assert p.doppler_ambiguity == "NEAR_LIMIT" and abs(p.doppler_hz) * T_REP > 0.5 * 0.9
    step = LAM / (2 * T_REP)
    assert p.aliases_mps == pytest.approx(tuple(p.velocity_mps + k * step for k in range(-2, 3)), rel=1e-12)
    assert build(rec, v_declared_max_mps=5 * LAM / (4 * T_REP)).ambiguity.doppler == "AMBIGUOUS"
    assert rm.find_peaks(build(rec, v_declared_max_mps=5 * LAM / (4 * T_REP)), 1)[0].doppler_ambiguity == "AMBIGUOUS"
    far = rm.find_peaks(build(tone_record(7, 3, 1.0, m)[0]), 1)[0]
    assert far.doppler_ambiguity == "UNKNOWN_BOUND"
    # exact aliasing: d0 and d0 + M give the same sampled data
    n = np.arange(MS)[None, :]
    mm = np.arange(m)[:, None]
    fb = -7 * FS / K

    def z(d):
        return np.exp(2j * np.pi * (fb * (n - JLO) / FS + d / (m * T_REP) * mm * T_REP))
    assert np.max(np.abs(z(3) - z(3 + m))) <= 1e-12


def test_range_migration_per_peak_uses_the_peak_velocity():
    m = 32
    rec, _, _ = tone_record(7, 10, 1.0, m)
    p = rm.find_peaks(build(rec), 1)[0]
    ratio = abs(p.velocity_mps) * m * T_REP / CELL_R
    assert p.migration_ratio == pytest.approx(ratio, rel=1e-12) and p.migration == ("MIGRATES" if ratio > 1 else "WITHIN_CELL")
    assert p.coupling_bias_m == pytest.approx(-C_S * p.doppler_hz / (2 * S_SLOPE), rel=1e-12)            # R_app - R = -c f_D/(2 S), informational


# ======================================================================================================================== refusals
def test_refusals_name_their_parameter():
    rec, _, _ = tone_record(7, 5, 1.0, 32)
    base = dict(slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S)

    def ref(param, **kw):
        a = dict(base)
        a.update(kw)
        with pytest.raises(rm.Stage8Refusal) as ei:
            rm.range_doppler_map(kw.pop("source", rec), **{k: v for k, v in a.items() if k != "source"})
        assert ei.value.parameter == param, (ei.value.parameter, param)
    ref("clutter", clutter=True)
    ref("clutter", clutter=False)
    ref("clutter", clutter="gaussian")
    ref("iq_imbalance_correction", iq_imbalance_correction=True)
    ref("slope_hz_per_s", slope_hz_per_s=0.0)
    ref("slope_hz_per_s", slope_hz_per_s=math.nan)
    ref("wavelength_m", wavelength_m=0.0)
    ref("wavelength_m", wavelength_m=None)
    ref("c_mps", c_mps=-1.0)
    ref("window_range", window_range="kaiser")
    ref("window_doppler", window_doppler=np.ones(5))
    ref("window_range", window_range=np.full(K, np.nan))
    ref("source", source=np.zeros(10))
    ref("t_rep_s", t_rep_s=None)
    ref("fs*T_rep", t_rep_s=T_REP * 1.0123)
    ref("t_keep_stop_s", t_keep_stop_s=0.5 * KEEP_LO)
    # a matrix is already laid out: layout arguments given again are refused, not ignored
    mp = build(rec)
    with pytest.raises(rm.Stage8Refusal) as ei:
        rm.range_doppler_map(mp.matrix, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP)
    assert ei.value.parameter == "source"
    with pytest.raises(rm.Stage8Refusal):
        rm.find_peaks(mp, 0)
    with pytest.raises(rm.Stage8Refusal):
        rm.find_peaks(mp, 1, exclusion_cells=(1, -1))
    with pytest.raises(rm.Stage8Refusal):
        rm.find_peaks(object(), 1)
    # read-only arrays
    with pytest.raises(ValueError):
        mp.values[0, 0] = 0
    with pytest.raises(ValueError):
        mp.range_m[0] = 0.0
    assert mp.label == "SYNTHETIC" and "no detection" in mp.scope and "NO certified accuracy bound" in mp.summary()


def test_cell_of_returns_the_nearest_valid_cell_on_unsorted_axes():
    m = 32
    mp = build(tone_record(7, 5, 1.0, m)[0], window_range="hann", window_doppler="hann")
    p = rm.find_peaks(mp, 1)[0]
    assert mp.cell_of(p.range_m, p.velocity_mps) == (p.row, p.col) == (m // 2 + 5, K // 2 - 7)
    assert mp.cell_of(p.range_m + 0.3 * CELL_R, p.velocity_mps - 0.3 * mp.velocity_resolution_mps) == (p.row, p.col)          # nearest, descending axes
    mr = build(tone_record(7, 5, 1.0, m, real=True)[0], beat_sign=-1)
    assert mr.cell_of(0.0, 0.0)[1] == 1                                                      # the DC column is invalid: the nearest VALID range cell
    with pytest.raises(rm.Stage8Refusal):
        mp.cell_of(math.nan, 0.0)


def test_peak_picking_is_greedy_with_an_exclusion_box_and_skips_invalid_cells():
    m = 32
    n = np.arange(MS)[None, :]
    mm = np.arange(m)[:, None]
    z = 0j
    for amp, k0, d0 in ((2.0, 7, 5), (1.0, 14, -6), (0.5, 20, 9)):
        z = z + amp * np.exp(2j * np.pi * (-k0 * (n - JLO) / K + d0 * mm / m))
    mp = build(R.from_arrays(z.reshape(-1), FS), window_range="blackman", window_doppler="blackman")
    ps = rm.find_peaks(mp, 3)
    assert [round(p.amplitude_v, 6) for p in ps] == pytest.approx([2.0, 1.0, 0.5], abs=1e-6)
    assert [(p.row, p.col) for p in ps] == [(m // 2 + 5, K // 2 - 7), (m // 2 - 6, K // 2 - 14), (m // 2 + 9, K // 2 - 20)]
    assert len(rm.find_peaks(mp, 2, min_power_v2=0.6)) == 2 and len(rm.find_peaks(mp, 3, min_power_v2=5.0)) == 0
    assert rm.find_peaks(mp, 1, exclusion_cells=(0, 0))[0].amplitude_v == pytest.approx(2.0, abs=1e-6)
    # the exclusion box is +-n cells on each side (EXACT periodic Hann spectrum: A at the cell, A/2 at +-1, exactly 0 beyond)
    hh = build(tone_record(7, 5, 1.0, m)[0], window_range="hann", window_doppler="hann")
    assert [round(p.amplitude_v, 9) for p in rm.find_peaks(hh, 2, exclusion_cells=(0, 0))] == [1.0, 0.5]
    assert rm.find_peaks(hh, 2, exclusion_cells=(1, 1))[1].amplitude_v < 1e-9                         # +-1 cell removes the whole main lobe
    sec = rm.find_peaks(hh, 2, exclusion_cells=(1, 0))[1]                                               # only the Doppler neighbours removed
    assert sec.amplitude_v == pytest.approx(0.5, abs=1e-9) and sec.row == m // 2 + 5 and abs(sec.col - (K // 2 - 7)) == 1
    assert rm.find_peaks(hh, 2)[1].amplitude_v < 1e-9                                                   # default: main-lobe edge (2 cells for Hann)
    # the DC column of a real map is never a peak even when it holds the largest value
    xr = 3.0 + np.cos(2 * np.pi * (-7 * (np.arange(MS)[None, :] - JLO) / K)) * np.ones((m, 1))
    mr = build(R.from_arrays(xr.reshape(-1), FS), beat_sign=-1, window_range="rectangular", window_doppler="rectangular")
    assert float(mr.magnitude[:, 0].max()) == pytest.approx(3.0, abs=1e-9) and rm.find_peaks(mr, 1)[0].col == 7     # DC (3 V) invalid, tone (1 V) wins


# ================================================================================ Stage 7 flags carried, end-to-end Stage 3-7 scene
def _stage7(targets, adc_cfg=ADC12, fb_max=900.0, nrep=NREP):
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=cfg5(targets, iqm.IQConfig()))        # unity chain (identity): analog bound ~1e-11 V
    return S7.simulate(cfg, FS, nrep * MS, 0.0, adc_cfg, masked_policy="flag", declared_fb_max_hz=fb_max)


R1, R2 = 0.5, 0.95                                      # beat cells 3.15 and 5.985 (rad cell = 126.98 Hz): 2.8 cells apart; tau <= 15.2 samples < 17


@pytest.fixture(scope="module")
def stage7_two():
    s1, s2 = calibrated(R1), calibrated(R2)
    return _stage7([(R1, 0.0, 1.0, s1), (R2, 0.0, 1.0, s2)]), (s1, s2)


def test_calibration_is_sqrt_rcs_linear():
    a1 = beat_amplitude(0.7)
    z = stage5_beat([(0.7, 0.0, 1.0, 4.0)], 2).reshape(2, MS)
    assert float(np.median(np.abs(z[1, JLO:JHI]))) == pytest.approx(2.0 * a1, rel=1e-9)            # amplitude ~ sqrt(sigma_ref)
    assert beat_amplitude(0.9) == pytest.approx(beat_amplitude(0.45) / 4.0, rel=1e-6)               # ~ 1 / R^2


def test_end_to_end_stage3_to_7_unity_chain_two_stationary_targets_against_the_scipy_oracle(stage7_two):
    """Generator -> TX -> two stationary targets -> RX -> mixer (I/Q) -> unity IF chain -> 7.2 ADC -> Stage 8 map. (a) the map equals the scipy 2-D
    transform of the exact quantized level matrix (O1/O5, derived FFT tolerance); (b) the two peaks sit within half a range cell of the analytic
    R = c |f_b| / (2 S) (stationary: no coupling) in the zero-Doppler row, at the analytic velocity 0; (c) each amplitude lies between the Hann
    worst-straddle loss and 1 times the Stage 5 beat amplitude (DERIVED bracket: scalloping <= 1.42 dB, neighbour leakage <= 3 %)."""
    r7, (s1, s2) = stage7_two
    mp = rm.range_doppler_map(r7, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI,
                              c_mps=C_S, window_range="hann", window_doppler="rectangular")
    lev = (r7.channel("i").level_v + 1j * r7.channel("q").level_v).reshape(NREP, MS)[:, JLO:JHI]
    assert np.all(np.isfinite(lev))
    assert np.max(np.abs(mp.values - oracle_map(lev, hann_p(K), np.ones(NREP)))) <= 16 * EPS * math.log2(K * NREP) * 1.5 * 4
    assert mp.input_certified and mp.input_status.nyquist_status == "SATISFIED" and mp.input_status.n_saturated == 0
    assert mp.matrix.exclusions.n_masked_stage7 == 4 * NREP and mp.matrix.exclusions.masked_local_indices == (0, 8, 80, 88)
    row0 = NREP // 2
    peaks = [p for p in rm.find_peaks(mp, 2)]
    assert sorted(p.row for p in peaks) == [row0, row0] and all(abs(p.velocity_mps) < 1e-12 for p in peaks)
    got = sorted(p.range_m for p in peaks)
    assert [abs(g - e) <= 0.5 * CELL_R * 1.001 for g, e in zip(got, (R1, R2))] == [True, True]
    half = abs(np.sum(hann_p(K) * np.exp(-2j * np.pi * 0.5 * np.arange(K) / K))) / hann_p(K).sum()               # Hann straddle at 1/2 cell (O2)
    assert 0.84 < half < 0.85
    for p in peaks:
        assert half * 1.5 * (1 - 0.03) <= p.amplitude_v <= 1.5 * (1 + 0.03), p.amplitude_v
    # Stage 7 flags are carried and the stationary scene reads zero Doppler: every other row is exactly the coherent-quantization-error floor
    assert np.max(mp.magnitude[np.arange(NREP) != row0]) <= 1e-9                                                   # T_rep periodic scene: nothing off f_D = 0
    assert mp.dynamic_range.quantization_status == "EVALUATED" and "COHERENT floor" in mp.dynamic_range.quantization_reason


@pytest.fixture(scope="module")
def stage7_two_4bit():
    s1, s2 = calibrated(R1), calibrated(R2)
    return _stage7([(R1, 0.0, 1.0, s1), (R2, 0.0, 1.0, s2)], adc_cfg=adc.ADCConfig(4, 8.0))


def _error_map(r7, **kw):
    """The Stage 8 map of the ACTUAL 7.1 quantization error (level_v - x_v of I and Q) of the kept columns, same layout and windows."""
    err = (r7.channel("i").error_v + 1j * r7.channel("q").error_v).reshape(NREP, MS)[:, JLO:JHI]
    assert np.all(np.isfinite(err))
    pad = np.pad(err, ((0, 0), (JLO, MS - JHI)))
    return build(R.from_arrays(pad.reshape(-1), FS), **kw)


@pytest.mark.parametrize("bits", [12, 4])
@pytest.mark.parametrize("wname", ["rectangular", "hann", "blackman"])
def test_mr01_the_quantization_floor_of_a_stationary_stage7_record_is_chirp_coherent(bits, wname, stage7_two, stage7_two_4bit):
    """MR-01. The quantization error of a chirp-periodic (stationary) Stage 7 record repeats in every chirp and adds coherently in the f_D = 0
    row: measured on the actual error (level_v - x_v) through the map, the f_D = 0 row sits ~ M / ENBW_d above the WHITE floor
    s^2 ENBW_r ENBW_d / (K M). The indicator must use the coherent floor s^2 ENBW_r / K (EXACT given the model). Tolerance (EMPIRICAL, one
    realization): the row mean averages K = 63 range cells of ~ K / ENBW_r independent exponential-like cells and the sample variance of
    Delta^2/12 over 126 samples scatters by ~ 9 %, so the relative standard deviation is ~ 15 % and the band [0.5, 1.5] is 3 sigma; the
    measured ratios to the coherent floor are 0.84 - 1.19."""
    r7 = stage7_two[0] if bits == 12 else stage7_two_4bit
    kw = dict(window_range=wname, window_doppler=wname)
    lvl = rm.range_doppler_map(r7, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI,
                               c_mps=C_S, **kw)
    d = lvl.dynamic_range
    assert d.quantization_status == "EVALUATED" and not r7.channel("i").saturated.any()
    em = _error_map(r7, **kw)
    row0 = NREP // 2
    m0 = float(np.mean(em.power[row0]))
    ratio_coh, ratio_white = m0 / d.noise_floor_coherent_v2, m0 / d.noise_floor_v2
    assert 0.5 <= ratio_coh <= 1.5, ratio_coh
    assert ratio_white >= 0.5 * NREP / lvl.enbw_doppler_bins >= 10.0                       # the white floor is optimistic by >= 10 dB here
    if wname == "rectangular":                                    # derived: the DFT over m of a chirp-independent sequence vanishes off DC
        assert float(np.max(np.delete(em.power, row0, axis=0))) <= 1e-12 * d.noise_floor_v2
    # the indicator's quantization limit is not more optimistic than the measured strongest / error-floor ratio (scatter margin 10 log10 1.5),
    # while the white-floor limit would have been (the defect): it overstates the dynamic range by >= 10 dB
    meas_db = 10 * math.log10(d.strongest_power_v2 / m0)
    assert d.quantization_limit_db <= meas_db + 10 * math.log10(1.5)
    assert d.quantization_limit_white_db >= meas_db + 8.0
    assert any("chirp-coherent WORST CASE" in w for w in lvl.warnings) and "WORST-CASE floor" in lvl.summary()


def test_mr04_a_quantization_step_override_cannot_replace_the_step_the_source_carries(stage7_two):
    """MR-04. A Stage 7 result carries Delta = 16 V / 2^12 per channel: a different `quantization_step_v` is REFUSED (it would silently change
    the floor and the indicator); the identical value is accepted and changes nothing; a source without Delta still takes the argument."""
    kw = dict(slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S)
    r7 = stage7_two[0]
    delta = ADC12.step_v
    base = rm.range_doppler_map(r7, **kw)
    for bad in (0.5, delta * (1 + 1e-6), delta / 2):
        with pytest.raises(rm.Stage8Refusal) as ei:
            rm.range_doppler_map(r7, quantization_step_v=bad, **kw)
        assert ei.value.parameter == "quantization_step_v" and "silently replace" in str(ei.value)
    same = rm.range_doppler_map(r7, quantization_step_v=delta, **kw)
    assert same.dynamic_range.noise_floor_v2 == base.dynamic_range.noise_floor_v2
    rec, _, _ = tone_record(7, 5, 1.0, 32)                                                    # no Delta carried: the argument is the only source
    assert build(rec, quantization_step_v=0.5).dynamic_range.quantization_status == "EVALUATED"


@pytest.mark.parametrize("what", ["saturation", "nyquist"])
def test_stage7_flags_decertify_the_map_and_say_why(what):
    if what == "saturation":
        r7 = _stage7([(0.6, 0.0)])                                            # sigma_ref = 1: |z| = 16.7 V > V_ref = 8 V: the ADC saturates
        expected = "saturated"
    else:
        r7 = _stage7([(0.6, 0.0, 1.0, calibrated(0.6))], fb_max=5000.0)       # declared f_b,max above f_s/2: Nyquist VIOLATED
        expected = "Nyquist"
    mp = rm.range_doppler_map(r7, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S)
    assert not mp.input_certified and any(expected in r for r in mp.input_status.reasons_not_certified)
    if what == "saturation":
        assert mp.input_status.n_saturated > 0 and mp.dynamic_range.quantization_status == "NOT_EVALUATED"
    else:
        assert mp.input_status.nyquist_status == "VIOLATED"
    assert "input_certified = False" in mp.summary()


def test_a_masked_sample_inside_the_kept_window_is_refused_not_filled(stage7_two):
    r7, _ = stage7_two
    with pytest.raises(rm.Stage8Refusal) as ei:
        rm.range_doppler_map(r7, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=0.0, t_keep_stop_s=KEEP_HI, c_mps=C_S)
    assert ei.value.parameter == "masked"


# ============================================================================== moving targets: the independent signed test, map level
R_REF, NREP_M, JLO_M = 0.9, 32, 20
KEEP_LO_M = JLO_M / FS


def _moving_record(targets, conj=False):
    z = stage5_beat(targets, NREP_M)
    ok = np.isfinite(z)
    cols = np.flatnonzero(~ok) % MS
    assert not np.any((cols >= JLO_M) & (cols < JHI))                        # no non-finite value in the kept window: the 0 placeholders are unused
    z = np.where(ok, z, 0.0)
    return R.from_arrays(np.conj(z) if conj else z, FS), z


def _column_slopes(z):
    """O3: per-chirp phase slope of every kept column from np.unwrap + a closed-form LS slope (no FFT, no dsp_*)."""
    zz = z.reshape(NREP_M, MS)[:, JLO_M:JHI]
    mm = np.arange(NREP_M) - (NREP_M - 1) / 2
    out = []
    for j in range(zz.shape[1]):
        ph = np.unwrap(np.angle(zz[:, j]))
        out.append(float(np.sum(mm * (ph - ph.mean())) / np.sum(mm * mm)))
    return np.array(out)


@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_independent_signed_test_single_moving_target(v):
    """O3 at map level. Receding (v > 0): every column's phase slope is NEGATIVE (f_D < 0) and the map peak has v > 0 and f_D < 0; approaching: the
    opposite. The map's Doppler (Hz) lies in the bracket of the per-column Doppler of the kept columns (EMPIRICAL bracket: the range bin is a
    window-weighted combination of columns whose Doppler is -2 v f(x)/c, f(x) from the first to the last kept column) widened by half a padded
    Doppler cell. Negative control: the conjugated record reverses the sign and leaves the bracket."""
    s = calibrated(R_REF, v)
    rec, z = _moving_record([(R_REF, v, 1.0, s)])
    sl = _column_slopes(z)
    fd_cols = sl / (2 * math.pi * T_REP)                                  # Hz per column (independent)
    assert np.all(np.sign(sl) == -np.sign(v)) and np.all(np.abs(sl) > 0.05)
    kw = dict(t_keep_start_s=KEEP_LO_M, window_range="hann", window_doppler="rectangular", n_fft_doppler=256)
    mp = build(rec, **kw)
    p = rm.find_peaks(mp, 1)[0]
    half_cell = 0.5 / (256 * T_REP)
    lo, hi = fd_cols.min() - half_cell, fd_cols.max() + half_cell
    lo, hi = min(lo, hi), max(lo, hi)
    assert lo <= p.doppler_hz <= hi, (p.doppler_hz, lo, hi)
    assert np.sign(p.velocity_mps) == np.sign(v) and np.sign(p.doppler_hz) == -np.sign(v)
    assert p.range_m > 0 and abs(p.range_m - R_REF) <= 0.35                 # apparent mean range over the record (R moves by |v| M T = 0.2 m)
    ratio = abs(p.velocity_mps) * NREP_M * T_REP / mp.range_resolution_m                       # cell of THIS map: K = 60 samples
    assert p.migration_ratio == pytest.approx(ratio, rel=1e-12) and p.migration == ("MIGRATES" if ratio > 1.0 else "WITHIN_CELL")
    assert mp.range_resolution_m == pytest.approx(C_S / (2 * S_SLOPE * 60 / FS), rel=1e-14)
    rec_c, _ = _moving_record([(R_REF, v, 1.0, s)], conj=True)
    pc = rm.find_peaks(build(rec_c, **kw), 1)[0]
    assert np.sign(pc.doppler_hz) == np.sign(v) and not (lo <= pc.doppler_hz <= hi)               # NEGATIVE CONTROL
    # the conjugated I/Q record also flips the range: the line moves to +|f_b| (negative apparent range for the up ramp)
    assert pc.range_m < 0 < p.range_m


def test_independent_check_is_not_circular():
    names = set(_column_slopes.__code__.co_names)
    assert {"unwrap", "angle"} <= names and not names & {"fft", "fft2", "rfft", "sfft", "rm", "dr", "st", "R", "build"}, names


def test_two_moving_targets_opposite_velocity_same_range_are_resolved_in_velocity_not_in_range():
    """Same start range, v = +0.5 and -0.5 m/s (equal beat amplitude 1.5 V): the map shows two peaks of OPPOSITE velocity sign, each in the
    Doppler bracket of its own single-target columns, resolved along velocity (separation > the 1.33-cell in-phase threshold in effective cells)
    while their apparent ranges differ by less than ~2 range cells (the targets move apart by only |v| M T each)."""
    r0, vs = 0.8, (+0.5, -0.5)
    rec, z = _moving_record([(r0, v, 1.0, calibrated(r0, v)) for v in vs])
    singles = []
    for v in vs:
        zz = _moving_record([(r0, v, 1.0, calibrated(r0, v))])[1]
        f = _column_slopes(zz) / (2 * math.pi * T_REP)
        singles.append((f.min(), f.max()))
    mp = build(rec, t_keep_start_s=KEEP_LO_M, window_range="hann", window_doppler="rectangular", n_fft_doppler=256)
    ps = rm.find_peaks(mp, 2)
    half = 0.5 / (256 * T_REP)
    fds = sorted(p.doppler_hz for p in ps)
    assert len(ps) == 2 and fds[0] < 0 < fds[1]
    # receding target (v > 0) has the NEGATIVE Doppler
    rec_p = min(ps, key=lambda p: p.doppler_hz)
    app_p = max(ps, key=lambda p: p.doppler_hz)
    assert singles[0][0] - half <= rec_p.doppler_hz <= singles[0][1] + half and singles[1][0] - half <= app_p.doppler_hz <= singles[1][1] + half
    assert rec_p.velocity_mps > 0 > app_p.velocity_mps
    assert abs(rec_p.range_m - app_p.range_m) <= 2.5 * CELL_R + 1e-9        # R_ref the same; each apparent range follows its own mean (+-0.1 m)
    sep_cells = (rec_p.velocity_mps - app_p.velocity_mps) / mp.velocity_resolution_mps
    assert sep_cells > 1.33

