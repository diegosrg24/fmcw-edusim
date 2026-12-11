"""Extension E8a: fmcwsim/dsp_tf.py - range-time map, peak-range track and range-bin phase series on Stage 3-5 scenes. SYNTHETIC (EXAMPLE values).

The scene is the educational SCALED one used by the Stage 8 slow-time tests (c = 1000 m/s, sawtooth f0 = 1 kHz, B = 4 kHz, T_c = 10 ms, T_rep = 12.25 ms,
f_s = 8 kHz, R in [0.65, 1.15] m): all values are EXAMPLES, no hardware claim. Records: 40 chirps (Stage 7, stationary) and 32 chirps (Stage 5 moving).

Oracles, none sharing code with the module under test:
  O1 exact rationals (fractions.Fraction): the Stage 3.3 exact round-trip phase -2 pi [f(x) tau - S tau^2 / 2] with tau = 2 R(t) / (c + v), R(t) = R_ref + v t;
     its derivative gives the exact INSTANTANEOUS beat -[S tau (1 - tau') + f(x) tau'] (tau' = 2 v / (c + v)), hence the apparent range R = -c f_b / (2 S) the
     map must read at the window-centre instant;
  O2 scipy.fft / scipy.signal.windows for the per-chirp range FFT; numpy.unwrap + polyfit for the signed slow-time phase slope;
  O3 the signed dsp_radar relations as a reference: sawtooth coupling bias c v / (lambda S) and the first-order slope v (1 - 3 v / c) of the apparent
     range (the (1 - 3 v / c) factor is derived in dsp_range's docstring from kappa = (c - v)/(c + v) and tau = 2 R/(c + v); here it is re-checked).
Tolerances are DERIVED (justification beside each) or labelled EMPIRICAL.
"""
import dataclasses
import inspect
import math
from fractions import Fraction as Fr

import numpy as np
import pytest
import scipy.fft as sfft
import scipy.signal.windows as sw

from fmcwsim import adc
from fmcwsim import antenna as an
from fmcwsim import dsp_radar as dr
from fmcwsim import dsp_record as R
from fmcwsim import dsp_slowtime as ST
from fmcwsim import dsp_tf as TF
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
TWO_PI = 2.0 * math.pi
C_S = 1000.0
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
NREP = 40
ADC12 = adc.ADCConfig(12, 8.0)
KEEP_LO, KEEP_HI = 2.0625e-3, 10.0e-3                   # stationary Stage 7: j = 17 ... 79 (63 samples)
R_REF, JLO_M, NREP_M = 0.9, 20, 32                      # moving: R(t) in [0.65, 1.15] m, kept j = 20 ... 79 (60 samples)
KEEP_LO_M = 2.5e-3
LAM_NOM = C_S / (CFGW.f0 + 0.5 * CFGW.B)


def stage4cfg(R_m, v):
    return s4.Stage4Config(stage3=s3.Stage3Config(WAVE, TXC, ANT, 0.3, (s3.TargetSpec(R_m, v),), c=C_S, delay_model="exact"),
                           antenna=ANT_SA, chain=EX_CHAIN, noise=None)


def cfg5(R_m, v, iq=None):
    return s5.Stage5Config(stage4cfg(R_m, v), MULT, iq, md.DelayConfig(), ml.LeakageConfig())


@pytest.fixture(scope="module")
def r7_iq():
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=cfg5(1.0, 0.0, iqm.IQConfig()))
    return S7.simulate(cfg, FS, NREP * MS, 0.0, ADC12, masked_policy="flag", declared_fb_max_hz=900.0)


def _stage5(v, iq=True):
    """The Stage 5 output at every instant of NREP_M repetitions as a plain-array record. Non-finite (masked) instants are replaced by 0.0 ONLY to build
    the record; the test asserts none lies in the kept window j = 20 ... 79."""
    t = np.arange(NREP_M * MS) / FS
    r4 = s4.simulate(stage4cfg(R_REF, v), t)
    if iq:
        z = np.asarray(iqm.mix_iq(r4, MULT, iqm.IQConfig(), total_output_strict=True).complex_difference_v)
    else:
        z = np.asarray(mx.mix_real(r4, MULT, total_output_strict=True).difference_v)
    bad = ~np.isfinite(z)
    loc = np.flatnonzero(bad) % MS
    assert not np.any((loc >= JLO_M) & (loc < 80))
    return R.from_arrays(np.where(bad, 0.0, z), FS), z


@pytest.fixture(scope="module")
def moving_iq():
    return {v: _stage5(v)[0] for v in (+0.5, -0.5)}


@pytest.fixture(scope="module")
def moving_real():
    return {v: _stage5(v, iq=False)[0] for v in (+0.5, -0.5)}


def hann_p(n):
    return sw.get_window("hann", n, fftbins=True)


def exact_beat_hz(v, j_c, m):
    """O1: the exact instantaneous beat -[S tau (1 - tau') + f(x) tau'] of the Stage 3.3 phase at local sample position j_c (may be fractional) of chirp m."""
    f0, B, Tc, Tr = Fr(CFGW.f0), Fr(CFGW.B), Fr(CFGW.Tc), Fr(T_REP)
    S = B / Tc
    x = Fr(j_c) / Fr(int(FS))
    t = m * Tr + x
    tau = 2 * (Fr(R_REF) + Fr(v) * t) / (Fr(C_S) + Fr(v))
    taup = 2 * Fr(v) / (Fr(C_S) + Fr(v))
    return float(-(S * tau * (1 - taup) + (f0 + S * x) * taup))


def build_map(rec, window="hann", **kw):
    return TF.range_time_map(rec, t_rep_s=T_REP, t_keep_start_s=KEEP_LO_M, t_keep_stop_s=KEEP_HI, slope_hz_per_s=S_SLOPE, window=window,
                             c_mps=C_S, n_fft=1024, **kw)


# ======================================================================================== stationary scene (Stage 7, certified)
def test_stationary_map_axes_values_time_and_flags(r7_iq):
    M = TF.range_time_map(r7_iq, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, slope_hz_per_s=S_SLOPE, window="hann", c_mps=C_S,
                          n_fft=1024)
    K = 63
    assert M.values.shape == (NREP, 1024) and M.n_chirps == NREP and M.n_bins == 1024 and M.is_iq and not M.onesided
    assert np.all(np.diff(M.range_m) > 0)                                       # ascending although the frequency axis maps to DEscending range for S > 0
    f_oracle = sfft.fftshift(sfft.fftfreq(1024, 1.0 / FS))
    assert np.max(np.abs(M.freq_hz - f_oracle[::-1])) <= 1e-9                    # S > 0: ascending range = descending beat frequency
    r_oracle = -C_S * f_oracle / (2.0 * S_SLOPE)                                # O3 signed relation R = -c f_b / (2 S)
    assert np.max(np.abs(np.sort(r_oracle) - M.range_m)) <= 8 * EPS * 5.0
    assert np.max(np.abs(M.range_m - (-C_S * M.freq_hz / (2.0 * S_SLOPE)))) <= 8 * EPS * 5.0
    assert np.array_equal(M.range_valid, M.range_m >= 0.0) and 0 < np.count_nonzero(M.range_valid) < 1024
    assert M.range_resolution_m == pytest.approx(C_S / (2.0 * S_SLOPE * (K / FS)), rel=1e-12)
    # values against the scipy oracle (O2): levels of the Stage 7 record, window periodic Hann of length 63, zero padded to 1024, ascending range order
    lev = r7_iq.channel("i").level_v + 1j * r7_iq.channel("q").level_v
    zk = lev.reshape(NREP, MS)[:, 17:80]
    w = hann_p(K)
    spec = sfft.fftshift(sfft.fft(zk * w[None, :], 1024, axis=1) / w.sum(), axes=1)
    order = np.arange(1024)[::-1] if S_SLOPE > 0 else np.arange(1024)
    assert np.max(np.abs(M.values - spec[:, order])) <= 16 * EPS * math.log2(1024) * float(np.max(np.abs(zk)))
    assert np.array_equal(M.native_index, order) and np.array_equal(M.values, M.profiles.values[:, M.native_index])
    # time axis: centre of the kept window = first kept sample + c_w / f_s with c_w = K / 2 (periodic Hann): O1 from the Stage 7 grid
    t_first = r7_iq.grid.t_s.reshape(NREP, MS)[:, 17]
    assert M.window_centre_samples == K / 2
    assert np.max(np.abs(M.time_s - (t_first + (K / 2) / FS))) <= 16 * EPS * float(np.max(M.time_s))
    assert np.max(np.abs(M.chirp_start_s - np.arange(NREP) * T_REP)) <= 16 * EPS * float(np.max(M.chirp_start_s))
    assert np.array_equal(M.repetition_index, np.arange(NREP))
    # input flags carried, never promoted: the Stage 7 masked samples lie outside the kept window
    assert M.input_certified and M.input_status is M.matrix.input_status and M.exclusions.n_masked_stage7 == 4 * NREP
    assert M.input_status.nyquist_status == "SATISFIED" and M.exclusions.n_samples_kept == NREP * K
    # magnitude / phase availability (wrapped phase), dB
    assert np.array_equal(M.magnitude, np.abs(M.values)) and np.max(np.abs(M.phase - np.angle(M.values))) <= 4 * EPS * math.pi
    assert np.all(M.phase > -math.pi) and np.all(M.phase <= math.pi)
    with np.errstate(divide="ignore"):
        assert np.array_equal(M.magnitude_db(2.0), 20 * np.log10(np.abs(M.values) / 2.0))
    with pytest.raises(ValueError):
        M.values[0, 0] = 0
    with pytest.raises(ValueError):
        M.magnitude[0, 0] = 0


def test_stationary_range_is_stable_at_the_true_range_and_the_bin_phase_is_constant(r7_iq):
    M = TF.range_time_map(r7_iq, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, slope_hz_per_s=S_SLOPE, window="hann", c_mps=C_S,
                          n_fft=1024)
    tr = TF.range_peak_track(M)
    assert np.all(tr.status == "EVALUATED") and tr.method == "dtft_root" and tr.input_certified
    # stationary target: f_b = -S tau, tau = 2 R / c (exact for v = 0): R = 1.0 m. The 12-bit quantisation of the Stage 7 levels perturbs the beat: the
    # record is exactly T_rep-periodic (f_s T_rep integer, stationary scene), so every chirp gives the SAME reading (spread 0) and the offset from R is the
    # quantisation effect: EMPIRICAL 1e-7 m (measured 2e-9 m; the MODEL quantisation-noise CRB value for this record is ~2e-6 m)
    assert np.ptp(tr.range_m) <= 1e-12
    assert abs(float(np.mean(tr.range_m)) - 1.0) <= 1e-7
    assert np.max(np.abs(tr.time_s - M.time_s)) == 0.0
    grid = TF.range_peak_track(M, method="grid")
    assert np.max(np.abs(grid.range_m - 1.0)) <= 0.5 * C_S / (2 * S_SLOPE) * FS / 1024 + 1e-9        # raw peak within half a grid step (DERIVED)
    ps = TF.range_bin_phase_series(M)
    assert ps.guard_flags == () and abs(ps.bin_range_m - 1.0) <= C_S / (2 * S_SLOPE) * FS / 1024 and ps.series.is_iq
    assert np.ptp(ps.phase_wrapped.phase_rad) <= 1e-12 and np.array_equal(ps.time_s, M.time_s)       # identical chirps: the phase does not move
    u = ps.unwrap()
    assert u.n_corrections == 0 and u.status == "UNWRAPPED"
    # selection by range and by index return the same bin
    assert TF.range_bin_phase_series(M, range_m=ps.bin_range_m).map_bin_index == ps.map_bin_index
    assert TF.range_bin_phase_series(M, bin_index=ps.map_bin_index).bin_range_m == ps.bin_range_m


# ===================================================================================== moving scene against the exact rational oracle
@pytest.mark.parametrize("v", [+0.5, -0.5])
@pytest.mark.parametrize("window", ["hann", "rectangular"])
def test_moving_scene_range_track_follows_the_exact_beat_and_migrates_by_v_t_rep_per_chirp(moving_iq, v, window):
    rec = moving_iq[v]
    M = build_map(rec, window)
    tr = TF.range_peak_track(M)
    assert np.all(tr.status == "EVALUATED") and M.n_chirps == NREP_M and M.matrix.n_fast == 60
    cw = M.window_centre_samples
    assert cw == (30.0 if window == "hann" else 29.5)
    t_c = np.arange(NREP_M) * T_REP + (JLO_M + cw) / FS                         # O1: window-centre instants
    assert np.max(np.abs(M.time_s - t_c)) <= 16 * EPS * float(t_c[-1])
    fb = np.array([exact_beat_hz(v, JLO_M + cw, m) for m in range(NREP_M)])
    r_oracle = -C_S * fb / (2.0 * S_SLOPE)
    # the instantaneous beat of the exact phase is LINEAR in t (tau linear) and the beat phase quadratic within a chirp: for a window symmetric about its centre
    # the DTFT root is its value at the centre. The residual is the amplitude modulation of the beat (Stage 3 amplitude ~ 1/R^2 changes by ~0.4 % across a
    # window): EMPIRICAL 1e-5 m (measured 2e-6 m, i.e. 1e-5 of a range cell)
    assert np.max(np.abs(tr.range_m - r_oracle)) <= 1e-5
    # LS slope of the apparent range: the exact one, and the first-order closed form v (1 - 3 v / c) (O3, DERIVED in dsp_range from kappa and tau)
    slope = float(np.polyfit(tr.time_s, tr.range_m, 1)[0])
    slope_or = float(np.polyfit(t_c, r_oracle, 1)[0])
    t = tr.time_s
    bound = 1e-5 * np.sum(np.abs(t - t.mean())) / np.sum((t - t.mean()) ** 2)       # DERIVED LS-slope bound for ridge errors <= 1e-5 m
    assert abs(slope - slope_or) <= bound
    # DERIVED closed form of the slope across chirps at fixed local time x: dR_est/dt = (c/2) tau' (1 - tau') with tau'' = 0, f(x) fixed and
    # tau' = 2 v / (c + v)  =>  v c (c - v) / (c + v)^2 = v (1 - 3 v/c + 5 (v/c)^2 ...): the (1 - 3 v/c) first order of dsp_range, remainder ~ 5 v (v/c)^2
    s_exact = C_S * v * (C_S - v) / (C_S + v) ** 2
    assert abs(slope_or - s_exact) <= 1e-9 and abs(slope - s_exact) <= bound
    assert abs(s_exact - v * (1.0 - 3.0 * v / C_S)) <= 6.0 * abs(v) * (v / C_S) ** 2
    assert np.sign(slope) == np.sign(v)                                                  # v > 0 RECEDING: the range increases
    # migration over the M chirps: reported, not hidden (dsp_slowtime indicator and the track agree)
    total = float(tr.range_m[-1] - tr.range_m[0])
    assert total == pytest.approx(slope * (t[-1] - t[0]), rel=2e-3) and abs(total) > M.range_resolution_m
    mig = ST.range_migration(v, M.matrix, S_SLOPE, c_mps=C_S)
    assert mig.status == "MIGRATES" and mig.distance_m == pytest.approx(abs(v) * NREP_M * T_REP, rel=1e-12)
    # sawtooth range-Doppler coupling (O3, accepted dsp_radar relations): R_app = c R / (c + v) + (-c f_D / (2 S)) with f_D = -(2 v/(c+v)) f(t_tx) and the
    # carrier at the instant of transmission f(t_tx) = f(x) - S tau, tau = 2 R / (c + v) (DERIVED: R_app = (c/2) tau + (c/(2 S)) tau' f(t_tx))
    r_true = R_REF + v * t_c
    tau = 2.0 * r_true / (C_S + v)
    f_tx = CFGW.f0 + S_SLOPE * (JLO_M + cw) / FS - S_SLOPE * tau
    bias_ref = np.array([dr.range_doppler_coupling_bias(float(dr.doppler_exact(v, ftx, C_S)), S_SLOPE, C_S) for ftx in f_tx])
    pred = r_true * C_S / (C_S + v) + bias_ref
    assert np.all(np.sign(bias_ref) == np.sign(v)) and np.all(np.sign(tr.range_m - r_true) == np.sign(v))       # a RECEDING target looks farther
    assert np.max(np.abs(tr.range_m - pred)) <= 1e-5                                                            # the same EMPIRICAL 1e-5 m


@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_signs_of_the_range_bin_phase_against_the_independent_signed_test(moving_iq, v):
    """The phase of the bin changes by -4 pi v T_rep / lambda per chirp (v > 0 receding: it DEcreases). Independent measurement: np.unwrap + polyfit per
    fast-time column (no FFT, no dsp_slowtime, no dsp_tf). The bin value is a window-weighted combination of the columns, so its slope lies between the
    smallest and the largest column slope (EMPIRICAL bracket, as in the Stage 8 slow-time test)."""
    M = build_map(moving_iq[v])
    ps = TF.range_bin_phase_series(M)
    u = ps.unwrap()
    z = np.asarray(moving_iq[v].samples).reshape(NREP_M, MS)[:, JLO_M:80]
    cols = [float(np.mean(np.diff(np.unwrap(np.angle(z[:, j]))))) for j in range(60)]
    lo, hi = min(cols), max(cols)
    ph = np.unwrap(np.angle(ps.values))
    slope_ind = float(np.polyfit(np.arange(NREP_M), ph, 1)[0])
    slope_mod = float(np.polyfit(np.arange(NREP_M), u.phase_unwrapped, 1)[0])
    assert lo <= slope_ind <= hi and slope_mod == pytest.approx(slope_ind, rel=1e-9, abs=1e-12)
    assert np.sign(slope_mod) == -np.sign(v) and abs(u.max_abs_step_rad) < math.pi / 2 and u.status == "UNWRAPPED"
    # the unwrap bookkeeping: the number of 2 pi corrections equals the independent count (np.unwrap)
    raw = np.angle(ps.values)
    n_ind = int(np.count_nonzero(np.abs(np.diff(ph) - np.diff(raw)) > 1e-9))
    assert u.n_corrections == n_ind >= 1
    # NEGATIVE CONTROL: the conjugate series (opposite quadrature convention) reverses the sign
    s_conj = ST.slow_time_series_from_array(np.conj(ps.values), T_REP)
    from fmcwsim import dsp_phase as PH
    uc = PH.unwrap_phase(s_conj)
    assert np.sign(float(np.polyfit(np.arange(NREP_M), uc.phase_unwrapped, 1)[0])) == np.sign(v)
    # the unwrap hypothesis in speed terms: |v| < lambda / (4 T_rep) with lambda = c / f at the carrier: 0.5 m/s << 5.4 m/s
    assert abs(v) < PH.max_unwrap_speed_mps(LAM_NOM, T_REP)
    # the apparent range increases for v > 0 while the phase decreases: the two signs are opposite
    tr = TF.range_peak_track(M)
    assert np.sign(np.polyfit(tr.time_s, tr.range_m, 1)[0]) == -np.sign(slope_mod)


@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_real_channel_route_range_axis_is_magnitude_and_the_phase_sign_needs_a_declared_beat_sign(moving_real, moving_iq, v):
    M = build_map(moving_real[v])
    assert M.onesided and not M.is_iq and np.all(M.range_m >= 0.0) and np.all(np.diff(M.range_m) > 0)
    Mi = build_map(moving_iq[v])
    tr, tri = TF.range_peak_track(M), TF.range_peak_track(Mi)
    # EMPIRICAL 1e-3 m (measured 1.7e-4 m = 1e-3 cell): the image line of the real record leaks through the Hann window (the beat is ~800 Hz = 6 bins
    # from DC and from its own image at 1.6 kHz)
    assert np.max(np.abs(tr.range_m - tri.range_m)) <= 1e-3 and any("real record" in w for w in tr.warnings)
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.range_bin_phase_series(M)
    assert ei.value.parameter == "beat_sign"
    ps = TF.range_bin_phase_series(M, beat_sign=-1)               # an up ramp whose beat 2 S R / c exceeds |f_D| has f_b < 0: the positive line is conj(z)
    assert ps.series.conjugated and ps.series.beat_sign == -1 and not ps.series.is_iq
    u = ps.unwrap()
    assert np.sign(np.polyfit(np.arange(NREP_M), u.phase_unwrapped, 1)[0]) == -np.sign(v)
    wrong = TF.range_bin_phase_series(M, beat_sign=+1).unwrap()                                # the WRONG hypothesis reverses the sign (negative control)
    assert np.sign(np.polyfit(np.arange(NREP_M), wrong.phase_unwrapped, 1)[0]) == np.sign(v)
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.range_bin_phase_series(Mi, beat_sign=-1)
    assert ei.value.parameter == "beat_sign"


def test_dc_offset_is_flagged_and_does_not_capture_the_peak_track(moving_iq):
    v = 0.5
    z = np.asarray(moving_iq[v].samples)
    amp = float(np.max(np.abs(z.reshape(NREP_M, MS)[:, JLO_M:80])))
    dc = 2.0 * amp * (0.6 + 0.8j)                                  # DC twice the beat amplitude
    M0, M1 = build_map(moving_iq[v]), build_map(R.from_arrays(z + dc, FS))
    t0, t1 = TF.range_peak_track(M0), TF.range_peak_track(M1)
    assert np.all(t1.status == "EVALUATED")
    # the DC lies at beat frequency 0: its leakage (Hann sidelobe at ~6 bins) shifts the peak by a small fraction of a cell (EMPIRICAL 5 % of a cell;
    # measured 1.9 % for a DC twice the beat amplitude)
    assert np.max(np.abs(t1.range_m - t0.range_m)) <= 0.05 * M0.range_resolution_m
    ps = TF.range_bin_phase_series(M1)
    assert "STRONGER_LINE_IN_GUARD" in ps.guard_flags and any("stronger line" in w for w in ps.warnings) and ps.bin_range_m > 0.5
    assert TF.range_bin_phase_series(M0).guard_flags == ()
    # explicit selection of the bin at DC is allowed but flagged unreliable
    k_dc = int(np.argmin(np.abs(M1.freq_hz)))
    assert "SELECTED_IN_GUARD" in TF.range_bin_phase_series(M1, bin_index=k_dc).guard_flags


# ==================================================================================================== independence from the truth
@dataclasses.dataclass
class SceneTruth:
    v: float
    r_ref: float


def test_range_estimates_are_unchanged_when_the_ground_truth_object_is_altered_or_absent(moving_iq):
    truth = SceneTruth(0.5, R_REF)
    rec = moving_iq[+0.5]
    M1 = build_map(rec)
    t1 = TF.range_peak_track(M1)
    p1 = TF.range_bin_phase_series(M1).unwrap()
    truth.v, truth.r_ref = -3.0, 77.0                                                  # altered AFTER the record exists
    M2 = build_map(rec)
    t2 = TF.range_peak_track(M2)
    p2 = TF.range_bin_phase_series(M2).unwrap()
    assert np.array_equal(t1.range_m, t2.range_m) and np.array_equal(p1.phase_unwrapped, p2.phase_unwrapped) and np.array_equal(M1.values, M2.values)
    # evaluation only: the truth is used afterwards to score the estimate
    r_true = R_REF + 0.5 * t1.time_s
    assert np.max(np.abs(t1.range_m - r_true)) > 1e-3                                  # the apparent range differs from the true one (coupling): scored, not corrected
    for fn in (TF.range_time_map, TF.range_peak_track, TF.range_bin_phase_series):
        for name in inspect.signature(fn).parameters:
            assert not any(b in name for b in ("truth", "true_", "ground", "velocity", "displacement", "theor")), (fn.__name__, name)


# ============================================================================================================= refusals and metadata
def test_range_time_map_refusals_keep_the_dsp_slowtime_parameter_names(r7_iq, moving_iq):
    rec = moving_iq[+0.5]
    base = dict(t_rep_s=T_REP, t_keep_start_s=KEEP_LO_M, t_keep_stop_s=KEEP_HI, slope_hz_per_s=S_SLOPE, window="hann", c_mps=C_S)
    cases = [
        (dict(t_rep_s=12.3e-3), "fs*T_rep"),                                  # f_s T_rep = 98.4: not an integer
        (dict(slope_hz_per_s=0.0), "slope_hz_per_s"),
        (dict(slope_hz_per_s="x"), "slope_hz_per_s"), (dict(c_mps=-1.0), "c_mps"),
        (dict(t_keep_stop_s=20.0e-3), "t_keep_stop_s"), (dict(window="gauss"), "window"), (dict(n_fft=10), "n_fft"),
        (dict(tau_max_s=3.0e-3), "t_keep_start_s"),                           # the kept window starts at 2.5 ms < tau_max: transition samples
        (dict(t_anchor_s=1.0e-5), "t_anchor_s"),                              # off the sample grid
    ]
    for kw, param in cases:
        with pytest.raises(TF.TimeFrequencyRefusal) as ei:
            TF.range_time_map(rec, **(base | kw))
        assert ei.value.parameter == param, (kw, ei.value)
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:                       # a masked Stage 7 sample inside the kept window (j = 16)
        TF.range_time_map(r7_iq, **(base | dict(t_keep_start_s=2.0e-3)))
    assert ei.value.parameter == "masked"
    with pytest.raises(TF.TimeFrequencyRefusal) as ei:
        TF.range_time_map(np.ones(500), **base)
    assert ei.value.parameter == "source"
    M = build_map(rec)
    for call, p in ((lambda: TF.range_peak_track("x"), "rtmap"), (lambda: TF.range_peak_track(M, method="spline"), "method"),
                    (lambda: TF.range_peak_track(M, r_band_m=(2.0, 1.0)), "r_band_m"), (lambda: TF.range_peak_track(M, r_band_m=(40.0, 50.0)), "r_band_m"),
                    (lambda: TF.range_peak_track(M, r_band_m=1.0), "r_band_m"),
                    (lambda: TF.range_bin_phase_series("x"), "rtmap"), (lambda: TF.range_bin_phase_series(M, bin_index=10 ** 6), "bin_index"),
                    (lambda: TF.range_bin_phase_series(M, bin_index=-1), "bin_index"),
                    (lambda: TF.range_bin_phase_series(M, bin_index=3, range_m=1.0), "bin_index"),
                    (lambda: TF.range_bin_phase_series(M, range_m=float("nan")), "range_m")):
        with pytest.raises(TF.TimeFrequencyRefusal) as ei:
            call()
        assert ei.value.parameter == p
    # a range band restricts the search (never a silent fallback to the global peak): a band that holds only noise gives a track there
    trb = TF.range_peak_track(M, r_band_m=(0.3, 2.0))
    assert np.all(np.abs(trb.range_m - TF.range_peak_track(M).range_m) <= 1e-12)


def test_map_and_track_state_label_scope_units_kinds_conventions_and_are_read_only(moving_iq):
    M = build_map(moving_iq[+0.5])
    tr = TF.range_peak_track(M)
    ps = TF.range_bin_phase_series(M)
    for o in (M, tr, ps):
        assert o.label == "SYNTHETIC" and o.units
        for f in dataclasses.fields(o):
            v = getattr(o, f.name)
            if isinstance(v, np.ndarray):
                assert not v.flags.writeable, (type(o).__name__, f.name)
    assert "E8a" in M.scope and M.conventions["range"].startswith("R = -c f_b / (2 S)") and M.hypotheses["range_time"] and M.validity_note
    assert M.kinds["range_time_map"].startswith("EXACT") and "apparent range" in M.validity_note
    assert not M.input_certified and not tr.input_certified and not ps.input_certified          # a plain-array record is never certified
    assert M.range_resolution_m == pytest.approx(C_S / (2 * S_SLOPE * (60 / FS)), rel=1e-12) and M.guard_bins == 2.0
    assert M.guard_hz == pytest.approx(2.0 * FS / 60) and M.slope_hz_per_s == S_SLOPE and M.t_rep_s == T_REP
