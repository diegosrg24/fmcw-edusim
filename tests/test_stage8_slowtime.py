"""Stage 8, task F: fmcwsim/dsp_slowtime.py - 8.7 repeated chirps / slow-time phase and 8.8 Doppler. SYNTHETIC (EXAMPLE values).

Oracles, none sharing code with the module under test:
  O1 exact rationals (fractions.Fraction): the Stage 3.3 exact round-trip phase of a moving target, written out here
     (phi = -2 pi [f(x) tau - S tau^2 / 2], tau = 2 R(t) / (c + v), R(t) = R_ref + v t) and checked against the Stage 5 output;
  O2 THE INDEPENDENT SIGNED TEST: the signed per-chirp phase slope of the Stage 5 I/Q beat measured with np.unwrap + a closed
     form least-squares slope (no FFT, no dsp_slowtime, no dsp_radar), receding AND approaching, with negative controls;
  O3 scipy.fft / scipy.signal.windows (periodic windows) for the range and Doppler FFTs;
  O4 the exact numerical Fisher matrix built here (real / imaginary parts stacked) and mpmath roots of closed-form window
     transforms (N -> infinity) for the two-target threshold; direct index arithmetic for the matrix layout;
  O5 the TG-02 numbers (f_D = -/+ 7.16329 Hz at 2.1475 GHz for v = +/- 0.5 m/s, rational arithmetic).
Tolerances are DERIVED (justification beside each) or labelled EMPIRICAL. Moving-target records go through Stage 5 directly
(Stage 6 refuses an I/Q scene with moving targets, see IMPLEMENTATION_NOTES): those records are plain arrays (never certified).
"""
import dataclasses
import inspect
import math
from fractions import Fraction as Fr
from types import SimpleNamespace

import mpmath as mp
import numpy as np
import pytest
import scipy.fft as sfft
import scipy.signal.windows as sw

import test_nb_b2_moving_target as M3
import test_stage5_iq as T5
from fmcwsim import adc
from fmcwsim import antenna as an
from fmcwsim import dsp_radar as dr
from fmcwsim import dsp_record as R
from fmcwsim import dsp_slowtime as st
from fmcwsim import dsp_tone as tone
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as FLT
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
T_REP = WAVE.T_rep                                      # 12.25 ms = 10 ms ramp + 2.25 ms idle
FS = 8000.0
MS = 98                                                 # f_s T_rep = 98
NREP = 40
ADC12 = adc.ADCConfig(12, 8.0)                          # Delta = 16 V / 4096; |beat| ~ 6 V: no overload
DELTA = ADC12.step_v
KEEP_LO = 2.0625e-3                                     # j_lo = 17: past the transition (tau = 2 R / c = 16 samples) and the masked j = 16
KEEP_HI = 10.0e-3                                       # j_hi = 80: the end of the ramp (the sample j = 80 is masked)
LAM_NOM = C_S / (CFGW.f0 + 0.5 * CFGW.B)                # nominal wavelength at the centre carrier f0 + B/2 = 3 kHz (EXAMPLE)


def stage4cfg(R_m, v):
    return s4.Stage4Config(stage3=s3.Stage3Config(WAVE, TXC, ANT, 0.3, (s3.TargetSpec(R_m, v),), c=C_S, delay_model="exact"),
                           antenna=ANT_SA, chain=EX_CHAIN, noise=None)


def cfg5(R_m, v, iq=None):
    return s5.Stage5Config(stage4cfg(R_m, v), MULT, iq, md.DelayConfig(), ml.LeakageConfig())


@pytest.fixture(scope="module")
def r7_iq():
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=cfg5(1.0, 0.0, iqm.IQConfig()))
    return S7.simulate(cfg, FS, NREP * MS, 0.0, ADC12, masked_policy="flag", declared_fb_max_hz=900.0)


@pytest.fixture(scope="module")
def r7_real():
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=cfg5(1.0, 0.0))
    return S7.simulate(cfg, FS, NREP * MS, 0.0, ADC12, masked_policy="flag", declared_fb_max_hz=900.0)


def hann_p(n):
    return sw.get_window("hann", n, fftbins=True)


# ============================================================================================ 8.7 layout and exclusions
def test_layout_exclusions_and_values_against_direct_indexing(r7_iq):
    M = st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    lev = r7_iq.channel("i").level_v + 1j * r7_iq.channel("q").level_v           # NaN placeholders at the masked instants
    expect = lev.reshape(NREP, MS)[:, 17:80]                                      # direct index arithmetic (O4)
    assert M.data.shape == (NREP, 63) and M.is_iq and M.n_chirps == NREP and M.n_fast == 63
    assert np.array_equal(M.data, expect) and np.all(np.isfinite(M.data))
    assert M.fs_hz == FS and M.t_rep_s == T_REP and M.t_fast_s == 63 / FS
    assert np.array_equal(M.t_first_sample_s, r7_iq.grid.t_s.reshape(NREP, MS)[:, 17])          # bit-identical Stage 7 grid
    assert np.array_equal(M.repetition_index, np.arange(NREP))
    e = M.exclusions
    assert (e.samples_per_rep, e.keep_start_index, e.keep_stop_index) == (98, 17, 80)
    assert (e.n_excluded_before_per_rep, e.n_excluded_after_per_rep) == (17, 18)
    assert (e.n_chirps, e.n_chirps_dropped_edge_before, e.n_chirps_dropped_edge_after, e.n_chirps_dropped_warm_up) == (NREP, 0, 0, 0)
    assert e.n_samples_record == NREP * MS and e.n_samples_kept == NREP * 63 and e.n_samples_excluded == NREP * 35
    assert e.n_samples_outside == 0 and e.n_samples_kept + e.n_samples_excluded + e.n_samples_outside == e.n_samples_record
    assert e.n_masked_stage7 == 4 * NREP and e.masked_local_indices == (0, 16, 80, 96) and e.warm_up_known
    assert M.input_certified and M.input_status.n_masked_stage7 == 4 * NREP       # masked samples lie only in excluded regions
    with pytest.raises(ValueError):
        M.data[0, 0] = 0                                                           # read-only


@pytest.mark.parametrize("ks,ke,expected_j", [(2.0e-3, KEEP_HI, 16), (KEEP_LO, 10.0125e-3, 80), (0.0, KEEP_HI, 0),
                                              (KEEP_LO, 12.25e-3, 80)])
def test_masked_sample_inside_a_kept_window_is_refused(r7_iq, ks, ke, expected_j):
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=ks, t_keep_stop_s=ke)
    assert ei.value.parameter == "masked" and f"local index {expected_j}" in str(ei.value)


def test_a_window_clear_of_the_masked_samples_is_accepted_at_the_edges(r7_iq):
    # j = 17 .. 79 (kept) is clear; the NEXT admissible window j = 1 .. 15 (transition samples) is clear as well
    st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=1 / FS, t_keep_stop_s=16 / FS)
    st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=81 / FS, t_keep_stop_s=96 / FS)       # idle j = 81 .. 95


def test_fs_trep_must_be_an_integer_within_the_derived_tolerance():
    """Tolerance 8 eps f_s T_rep: the product of two decimals rounded to binary differs from its intended integer by at most
    ~1.5 eps relative (3 roundings of eps/2). A genuine fraction is far above it (and slides the grid by M/ms samples)."""
    rec = R.from_arrays(np.zeros(4000, dtype=complex) + 1.0, FS)
    st.build_slow_time_matrix(rec, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)            # the intended decimal product: accepted
    for mult, ok in [(2.0, True), (-2.0, True), (5.0, True), (64.0, False), (-64.0, False)]:
        t_rep = 98.0 * (1.0 + mult * EPS) / FS
        if ok:
            st.build_slow_time_matrix(rec, t_rep_s=t_rep, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
        else:
            with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
                st.build_slow_time_matrix(rec, t_rep_s=t_rep, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
            assert ei.value.parameter == "fs*T_rep"
    for t_rep in (98.5 / FS, 98.0001 / FS, 0.5 / FS, 1.0 / FS):                    # non-integer or < 2 samples
        with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
            st.build_slow_time_matrix(rec, t_rep_s=t_rep, t_keep_start_s=0.0, t_keep_stop_s=min(KEEP_HI, t_rep))
        assert ei.value.parameter == "fs*T_rep"


def test_anchor_alignment_and_partial_edge_repetitions_are_reported():
    n = NREP * MS
    rec = R.from_arrays(np.ones(n, dtype=complex), FS)
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.build_slow_time_matrix(rec, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, t_anchor_s=0.3 / FS)
    assert ei.value.parameter == "t_anchor_s"
    # repetition 0 starts 5 samples AFTER the record start: repetition -1 overlaps the record but is incomplete -> dropped, counted
    M = st.build_slow_time_matrix(rec, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, t_anchor_s=5 / FS)
    e = M.exclusions
    assert e.n_chirps == 40 and e.n_chirps_dropped_edge_before == 1 and e.n_chirps_dropped_edge_after == 0
    assert np.array_equal(M.t_first_sample_s, (5 + 17 + 98 * np.arange(40)) / FS) and e.first_repetition == 0
    assert e.n_samples_outside == 5 and e.n_samples_kept == 40 * 63 and e.n_samples_excluded == 3915 - 40 * 63      # the 5 samples before repetition 0
    # anchor 5 samples BEFORE the record start: the last repetition (40) is incomplete -> dropped
    M2 = st.build_slow_time_matrix(rec, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, t_anchor_s=-5 / FS)
    assert M2.exclusions.n_chirps == 40 and M2.exclusions.n_chirps_dropped_edge_after == 1 and M2.exclusions.n_chirps_dropped_edge_before == 0
    # the first kept window of a record starting AFTER the anchor repetition's window start is dropped, not shifted
    rec3 = R.from_arrays(np.ones(n - 30, dtype=complex), FS, t0=30 / FS)         # starts at index 30 of repetition 0 (window starts at 17)
    M3_ = st.build_slow_time_matrix(rec3, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert M3_.exclusions.first_repetition == 1 and M3_.exclusions.n_chirps_dropped_edge_before == 1 and M3_.n_chirps == 39
    assert M3_.t_first_sample_s[0] == rec3.t_s[(98 + 17) - 30]


def test_warm_up_chirps_are_dropped_counted_or_kept_and_decertified():
    """Warm-up flags are a prefix of the record (chain at rest at t0). Chirp m's kept window starts at 17 + 98 m; it touches
    the warm-up prefix of 150 samples iff 17 + 98 m < 150, i.e. m = 0, 1 (hand arithmetic)."""
    rec = R.from_arrays(np.ones(NREP * MS, dtype=complex), FS)
    rec = dataclasses.replace(rec, input_status=dataclasses.replace(rec.input_status, n_warm_up=150, reasons_not_certified=(
        "150 Stage 6 warm-up sample(s) (chain at rest) included in the record",)))
    M = st.build_slow_time_matrix(rec, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert M.exclusions.n_chirps_dropped_warm_up == 2 and M.n_chirps == NREP - 2 and M.exclusions.first_repetition == 2
    assert M.input_status.n_warm_up == 0 and not any("warm-up" in r for r in M.input_status.reasons_not_certified)
    assert any("dropped" in w and "warm-up" in w for w in M.warnings)
    Mk = st.build_slow_time_matrix(rec, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, exclude_warm_up=False)
    assert Mk.n_chirps == NREP and Mk.exclusions.n_chirps_dropped_warm_up == 0
    assert Mk.input_status.n_warm_up == 63 + 35         # kept warm-up samples: chirp 0 window [17, 80) all, chirp 1 window [115, 178) up to 149
    assert any("warm-up" in r for r in Mk.input_status.reasons_not_certified) and not Mk.input_certified


def test_stage7_warm_up_flags_drop_a_prefix_and_refuse_a_non_prefix(r7_iq):
    n = NREP * MS

    def fake(flags):
        blk = SimpleNamespace(warm_up=flags)
        return dataclasses.replace(r7_iq, stage6=SimpleNamespace(deterministic=SimpleNamespace(i=blk, q=blk), t_s=r7_iq.stage6.t_s))
    pre = np.zeros(n, dtype=bool)
    pre[:200] = True                                  # touches the chirps with window start 17 + 98 m < 200 -> m = 0, 1 (m = 2 starts at 213)
    M = st.build_slow_time_matrix(fake(pre), t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert M.exclusions.n_chirps_dropped_warm_up == 2 and M.n_chirps == NREP - 2 and M.input_status.n_warm_up == 0
    Mk = st.build_slow_time_matrix(fake(pre), t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, exclude_warm_up=False)
    assert Mk.n_chirps == NREP and Mk.input_status.n_warm_up == 2 * 63 == int(np.count_nonzero(pre[:3 * 98] & _kept_mask(3)))
    assert not Mk.input_certified and any("warm-up" in r for r in Mk.input_status.reasons_not_certified)
    mid = np.zeros(n, dtype=bool)
    mid[5 * 98 + 20:5 * 98 + 30] = True               # a flagged window in chirp 5 only: NOT a prefix
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.build_slow_time_matrix(fake(mid), t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert ei.value.parameter == "warm_up"
    unknown = dataclasses.replace(r7_iq, stage6=SimpleNamespace(deterministic=SimpleNamespace(i=SimpleNamespace(), q=SimpleNamespace()),
                                                                t_s=r7_iq.stage6.t_s))
    Mu = st.build_slow_time_matrix(unknown, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert not Mu.exclusions.warm_up_known and Mu.input_status.n_warm_up is None and any("UNKNOWN" in w for w in Mu.warnings)


def _kept_mask(n_chirps):
    m = np.zeros(n_chirps * MS, dtype=bool)
    for k in range(n_chirps):
        m[k * MS + 17:k * MS + 80] = True
    return m


def test_input_flags_are_carried_and_never_promoted(r7_iq):
    base = st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert base.input_certified
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=cfg5(1.0, 0.0, iqm.IQConfig()))
    # (a) Nyquist not evaluated (no declared f_b,max)
    r_a = S7.simulate(cfg, FS, NREP * MS, 0.0, ADC12, masked_policy="flag")
    # (b) Nyquist violated (declared f_b,max above f_s/2)
    r_b = S7.simulate(cfg, FS, NREP * MS, 0.0, ADC12, masked_policy="flag", declared_fb_max_hz=5000.0)
    # (c) saturation: V_ref = 4 V < 6 V tone
    r_c = S7.simulate(cfg, FS, NREP * MS, 0.0, adc.ADCConfig(12, 4.0), masked_policy="flag", declared_fb_max_hz=900.0)
    for res, word in [(r_a, "NOT_EVALUATED"), (r_b, "VIOLATED"), (r_c, "saturated")]:
        M = st.build_slow_time_matrix(res, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
        assert not M.input_certified and any(word in r for r in M.input_status.reasons_not_certified), word
        P = st.range_profiles(M, "hann", slope_hz_per_s=S_SLOPE, c_mps=C_S)
        s = st.slow_time_series(P)
        assert not P.input_certified and not s.input_certified
        assert not st.slow_time_phase(s).input_certified and not st.estimate_doppler(s).input_certified
        assert not st.doppler_spectrum(s, "hann").input_certified
    assert r_c.channel("i").n_saturated > 0
    # plain arrays are never certified
    s = st.slow_time_series_from_array(np.exp(1j * 0.3 * np.arange(16)), T_REP)
    assert not s.input_certified and not st.estimate_doppler(s).input_certified


def test_real_lp_chain_qualitative_case_is_not_certified_and_says_why():
    """LABELLED QUALITATIVE: a real LP chain at f_s = 8 kHz with cfg6.output_tolerance_v overridden has a certified Stage 6 bound
    far above Delta/2 (reported by Stage 7); the slow-time matrix carries it and the result is decertified."""
    lp = FLT.design("butterworth", 4, 2000.0)
    cfg = S6.Stage6Config(chain=CAS.IFChain(lpf=lp), stage5=cfg5(1.0, 0.0), output_tolerance_v=50.0)
    r7 = S7.simulate(cfg, FS, NREP * MS, 0.0, adc.ADCConfig(12, 32.0), masked_policy="flag")
    M = st.build_slow_time_matrix(r7, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert not M.is_iq and M.input_status.bound_over_half_lsb > 1.0 and not M.input_certified
    assert any("bound_over_half_lsb" in r for r in M.input_status.reasons_not_certified)


def test_stage7_real_channel_matrix_needs_a_declared_beat_sign(r7_real):
    M = st.build_slow_time_matrix(r7_real, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert not M.is_iq and M.data.dtype == float and M.data.shape == (NREP, 63) and M.input_certified
    P = st.range_profiles(M, "hann", slope_hz_per_s=S_SLOPE, c_mps=C_S)
    assert P.onesided and P.freq_hz[0] == 0.0 and P.freq_hz[-1] == pytest.approx(31 * FS / 63) and P.freq_hz[-1] <= FS / 2
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.slow_time_series(P)
    assert ei.value.parameter == "beat_sign"
    for bad in (0, 2, True, 1.0 + 0.5):
        with pytest.raises(st.Stage8SlowTimeRefusal):
            st.slow_time_series(P, beat_sign=bad)
    nb = P.values.shape[1]
    for edge_bin in (0, nb - 1):                                    # DC (offset) and Nyquist (no mirror partner) bins have no usable line
        with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
            st.slow_time_series(P, bin_index=edge_bin, beat_sign=-1)
        assert ei.value.parameter == "bin_index"
    s = st.slow_time_series(P, beat_sign=-1)                       # up-ramp: f_b = -S tau < 0 -> the positive line is conj(z)
    assert s.conjugated and s.beat_sign == -1 and any("beat_sign" in w for w in s.warnings)
    assert 0 < s.bin_index < P.values.shape[1] - 1 and abs(s.bin_freq_hz - 800.0) <= FS / 63
    # R = c |f_b| / (2 S): the range axis of a real record
    assert s.bin_range_m == pytest.approx(C_S * s.bin_freq_hz / (2 * S_SLOPE), rel=1e-12) and abs(s.bin_range_m - 1.0) < 0.1


# ================================================================================ stationary target -> constant slow-time phase
def _dev_bound(r7, series_abs_min):
    """Derived per-chirp deviation of the range-bin phase from its ideal constant value. Every quantized complex sample differs
    from the ideal one by at most sqrt(2) (Delta/2 + analog bound) (two channels); the normalised bin is a convex combination
    of samples (weights w_j / sum w), so its error is <= that value; plus 1e-9 V for the Stage 5 evaluation rounding. A phase
    error is <= asin(e / |Z|) <= (pi / 2) e / |Z|."""
    b = max(c.analog_error_bound_max_v for c in r7.channels)
    e = math.sqrt(2.0) * (0.5 * DELTA + b) + 1e-9
    return (math.pi / 2.0) * e / series_abs_min


def _slope_bound(phi_dev, m):
    mc = np.arange(m) - 0.5 * (m - 1)
    return phi_dev * float(np.sum(np.abs(mc)) / np.sum(mc * mc))


@pytest.mark.parametrize("window", ["rectangular", "hann", "hamming", "blackman"])
def test_stationary_target_has_constant_slow_time_phase_same_repetition(r7_iq, window):
    M = st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    P = st.range_profiles(M, window, slope_hz_per_s=S_SLOPE, c_mps=C_S)
    s = st.slow_time_series(P)
    assert abs(s.bin_freq_hz + 800.0) <= FS / 63 and abs(s.bin_range_m - 1.0) <= 0.1            # f_b = -S tau = -800 Hz, R = 1 m
    dev = _dev_bound(r7_iq, float(np.min(np.abs(s.values))))
    pp = st.slow_time_phase(s)
    sl = st.slow_time_phase(s, method="unwrapped_slope")
    assert abs(pp.increment_rad) <= 2 * dev and abs(sl.increment_rad) <= _slope_bound(dev, M.n_chirps)
    assert dev < 1e-2 and sl.n_unwrap_jumps == 0                                               # the test discriminates (a Doppler of 0.2 rad/chirp is 20x)
    # the matrix rows themselves agree to one quantization step: exact periodicity of the Stage 5 beat for a stationary target
    assert np.max(np.abs(M.data - M.data[0])) <= 2 * math.sqrt(2.0) * (0.5 * DELTA) + 1e-9


def test_stationary_phase_is_constant_across_the_repetition_boundary_too(r7_iq):
    """Cross-boundary (Stage 5 carry-over) case: the window j = 1 ... 15 holds echoes of the PREVIOUS repetition (in_transition).
    For a stationary target the beat is T_rep periodic whichever phase model carries the per-repetition constant, because the
    homodyne product cancels the accumulated carrier phase n Phi_rep (32.25 cycles per repetition here): the slow-time phase is
    constant there as well. The Stage 5 flags are re-read from Stage 5 to prove that the window IS the cross-boundary one."""
    t = np.arange(NREP * MS) / FS
    r = iqm.mix_iq(s4.simulate(stage4cfg(1.0, 0.0), t), MULT, iqm.IQConfig(), total_output_strict=True)
    tr = np.asarray(r.in_transition).reshape(-1, NREP * MS)[0].reshape(NREP, MS)
    assert np.all(tr[:, 1:16]) and not np.any(tr[:, 17:80])
    M = st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=1 / FS, t_keep_stop_s=16 / FS)
    assert M.n_fast == 15
    P = st.range_profiles(M, "hann", slope_hz_per_s=S_SLOPE, c_mps=C_S)
    # R-01: the 15-sample window has a Hann guard of 2 bins = 1067 Hz, so the -400 Hz transition beat lies INSIDE the DC guard and the
    # default selection (which now excludes the guard) would pick a different bin: the bin of the oracle line is selected explicitly,
    # and the module must say that it lies in the guard.
    s = st.slow_time_series(P, freq_hz=-S_SLOPE * 8 / FS)
    assert "SELECTED_IN_GUARD" in s.guard_flags
    dev = _dev_bound(r7_iq, float(np.min(np.abs(s.values))))
    assert abs(st.slow_time_phase(s).increment_rad) <= 2 * dev and dev < 1e-2
    # the transition window is a DIFFERENT regime: the echo comes from the IDLE segment of the previous repetition (f_TX held at f0),
    # so the beat is f0 - f(t) = -S x, sweeping from 0 to -S tau = -800 Hz over the window; its centre -S x_mid = -400 Hz
    # (x_mid = 8 samples). The bin lies within one bin spacing f_s / 15 = 533 Hz of it, and NOT at the ramp's -800 Hz line
    # of the other window (|-533 - (-800)| = 267 Hz < bin spacing is too coarse to separate them: the test asserts the centre only)
    assert abs(s.bin_freq_hz - (-S_SLOPE * 8 / FS)) <= FS / 15


@pytest.mark.parametrize("pm", ["vco", "reset"])
def test_stationary_beat_is_t_rep_periodic_for_both_phase_models_and_carry_over_is_exactly_phi_rep(pm):
    """Stage 5 carry-over, closed form. The generator phase per repetition is Phi_rep = 2 pi (f0 T_c + S T_c^2 / 2 + f0 T_idle) =
    2 pi 32.25 (waveform.py: 'phase per repetition 32.25 cycles'). With the continuous ('vco') model the echo of the PREVIOUS
    repetition carries (n-1) Phi_rep against the LO's n Phi_rep: z_vco / z_reset = exp(-j Phi_rep) = exp(-j pi/2) in the
    transition columns (j = 1 ... 15) and 1 in the ramp columns (j = 17 ... 79), where homodyne mixing cancels n Phi_rep. Both
    models give a T_rep-PERIODIC beat, i.e. a constant slow-time phase. Tolerance 1e-9 V: Stage 5 evaluates in repetition-local
    time; phase rounding ~256 eps x 100 rad = 6e-12 rad times |z| <= 6.1 V."""
    def beat(model):
        c4 = s4.Stage4Config(stage3=s3.Stage3Config(WAVE, TXC, ANT, 0.3, (s3.TargetSpec(1.0, 0.0),), c=C_S, delay_model="exact",
                                                    phase_model=model), antenna=ANT_SA, chain=EX_CHAIN, noise=None)
        t = np.arange(12 * MS) / FS
        r = iqm.mix_iq(s4.simulate(c4, t), MULT, iqm.IQConfig(), total_output_strict=True)
        return np.asarray(r.complex_difference_v).reshape(12, MS)
    z, zr = beat(pm), beat("reset")
    trans, ramp = np.arange(1, 16), np.arange(17, 80)
    cols = np.concatenate([trans, ramp])
    assert np.max(np.abs(z[1:, cols] - z[0, cols])) <= 1e-9                       # T_rep periodic, both regimes
    phi_rep = TWO_PI * (CFGW.f0 * CFGW.Tc + 0.5 * S_SLOPE * CFGW.Tc ** 2 + CFGW.f0 * CFGW.T_idle)
    assert phi_rep / TWO_PI == pytest.approx(32.25, rel=1e-12)
    ratio = z[3, trans] / zr[3, trans]
    expect = np.exp(-1j * phi_rep) if pm == "vco" else 1.0
    assert np.max(np.abs(ratio - expect)) <= 1e-9 and np.max(np.abs(z[3, ramp] / zr[3, ramp] - 1.0)) <= 1e-9
    # the slow-time phase of the transition window of the plain array is constant for this model too
    rec = R.from_arrays(np.where(np.isfinite(z.reshape(-1)), z.reshape(-1), 0.0), FS)
    M = st.build_slow_time_matrix(rec, t_rep_s=T_REP, t_keep_start_s=1 / FS, t_keep_stop_s=16 / FS)
    s = st.slow_time_series(st.range_profiles(M, "hann"))
    assert abs(st.slow_time_phase(s).increment_rad) <= 1e-9


def test_negative_control_a_wrong_repetition_period_breaks_the_constant_phase():
    """A mask-free record that is 98-periodic by construction (a stationary -800 Hz beat restarting every repetition). Read with
    the right T_rep = 98 / f_s the slow-time phase is constant (|increment| < 1e-12); read with 97 / f_s every chirp starts one
    sample earlier than the last, the sampled beat phase moves by 2 pi f_b / f_s per chirp (exactly: the beat has 10 whole cycles
    per repetition, f_b = 10 f_s / 98 = 816.3 Hz, so the record is continuous and 98-periodic)."""
    f_b = 10.0 * FS / MS
    k = np.arange(NREP * MS) % MS
    z = np.exp(-2j * math.pi * f_b * k / FS + 0.4j)
    rec = R.from_arrays(z, FS)
    good = st.slow_time_phase(st.slow_time_series(st.range_profiles(
        st.build_slow_time_matrix(rec, t_rep_s=98 / FS, t_keep_start_s=20 / FS, t_keep_stop_s=80 / FS), "hann")))
    bad = st.slow_time_phase(st.slow_time_series(st.range_profiles(
        st.build_slow_time_matrix(rec, t_rep_s=97 / FS, t_keep_start_s=20 / FS, t_keep_stop_s=80 / FS), "hann")))
    assert abs(good.increment_rad) < 1e-12
    assert bad.increment_rad == pytest.approx(2 * math.pi * f_b / FS, rel=1e-9) and abs(bad.increment_rad) > 0.6


# ================================================================== moving target against Stage 5 (the INDEPENDENT SIGNED TEST)
R_REF, JLO_M, NREP_M = 0.9, 20, 32                      # R(t) stays in [0.65, 1.15] m: tau <= 2.3 ms = 18.4 samples < j_lo = 20
KEEP_LO_M = 2.5e-3


def _stage5_series(v, iq=True):
    """The Stage 5 output at every instant of NREP_M repetitions. Instants where Stage 5 is non-finite (masked boundary / uncertain
    instants) are replaced by 0.0 ONLY to build a plain-array record; the test asserts that none of them lies in the kept window,
    so no placeholder can reach the matrix."""
    t = np.arange(NREP_M * MS) / FS
    r4 = s4.simulate(stage4cfg(R_REF, v), t)
    if iq:
        r = iqm.mix_iq(r4, MULT, iqm.IQConfig(), total_output_strict=True)
        z = np.asarray(r.complex_difference_v)
        tr = np.asarray(r.in_transition).reshape(-1, NREP_M * MS)[0]
    else:
        r = mx.mix_real(r4, MULT, total_output_strict=True)
        z = np.asarray(r.difference_v)
        tr = np.asarray(r.in_transition).reshape(-1, NREP_M * MS)[0]
    bad = ~np.isfinite(z)
    local_bad = np.flatnonzero(bad) % MS
    assert not np.any((local_bad >= JLO_M) & (local_bad < 80))
    assert not np.any(tr.reshape(NREP_M, MS)[:, JLO_M:80])
    return np.where(bad, 0.0, z), z


def _unwrapped_increments(zcol):
    """Independent measurement (numpy only; no FFT, no dsp_slowtime, no dsp_radar): per-chirp increments of the unwrapped phase."""
    return np.diff(np.unwrap(np.angle(zcol)))


def _exact_phase(v, j, m):
    """O1: -2 pi [f(x) tau - S tau^2/2] with exact rationals; x local time of sample j, tau = 2 R(t)/(c + v), R(t) = R_ref + v t."""
    f0, B, Tc, Tr = Fr(CFGW.f0), Fr(CFGW.B), Fr(CFGW.Tc), Fr(T_REP)
    S = B / Tc
    x = Fr(j) / Fr(int(FS))
    t = m * Tr + x
    tau = 2 * (Fr(R_REF) + Fr(v) * t) / (Fr(C_S) + Fr(v))
    return -TWO_PI * float((f0 + S * x) * tau - S * tau * tau / 2), tau


@pytest.fixture(scope="module")
def moving_iq():
    return {v: _stage5_series(v)[0] for v in (+0.5, -0.5)}


@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_signed_phase_increments_of_stage5_against_exact_rationals(moving_iq, v):
    """Column level: the unwrapped Stage 5 phase increments equal the exact rational model. Tolerance DERIVED: Stage 5 evaluates
    a phase of magnitude <= 2 pi (f0 + B) tau_max ~ 100 rad with a relative rounding of a few eps per operation: 256 eps x 100 rad."""
    z = moving_iq[v].reshape(NREP_M, MS)
    tol = 256 * EPS * 2 * math.pi * (CFGW.f0 + CFGW.B) * 2.5e-3
    for j in (JLO_M, 35, 52, 79):
        inc = _unwrapped_increments(z[:, j])
        ph = np.array([_exact_phase(v, j, m)[0] for m in range(NREP_M)])
        assert np.max(np.abs(inc - np.diff(ph))) <= tol, (j, np.max(np.abs(inc - np.diff(ph))), tol)
    # sign: receding (v > 0) -> NEGATIVE increments; approaching -> positive (independent signed test, O2)
    inc = _unwrapped_increments(z[:, 50])
    assert np.all(np.sign(inc) == -np.sign(v)) and np.all(np.abs(inc) > 0.1)
    # first-order relation f_D = -2 v f/c: the implied velocity of every column is v to the relative error |v|/c (derived:
    # inc (c + v) = -4 pi v T F exactly, F = f(x) - S tau_mean  =>  first order drops v in c + v)
    for j in (JLO_M, 50, 79):
        inc = _unwrapped_increments(z[:, j])
        taus = [_exact_phase(v, j, m)[1] for m in range(NREP_M)]
        tbar = float(sum((taus[m] + taus[m + 1]) / 2 for m in range(NREP_M - 1)) / (NREP_M - 1))
        F = CFGW.f0 + S_SLOPE * j / FS - S_SLOPE * tbar
        v1 = float(dr.velocity_from_phase_increment(float(np.mean(inc)), T_REP, dr.wavelength(F, C_S)))
        assert abs(v1 - v) <= abs(v) * (abs(v) / C_S + 1e-6), (j, v1, v)
        wrong = float(dr.velocity_from_phase_increment(-float(np.mean(inc)), T_REP, dr.wavelength(F, C_S)))   # NEGATIVE CONTROL
        assert abs(wrong - v) > 0.9 * abs(v)


@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_matrix_range_fft_equals_scipy_on_the_stage5_beat_and_signed_slow_time_slope(moving_iq, v):
    z = moving_iq[v]
    rec = R.from_arrays(z, FS)
    M = st.build_slow_time_matrix(rec, t_rep_s=T_REP, t_keep_start_s=KEEP_LO_M, t_keep_stop_s=KEEP_HI)
    assert M.n_chirps == NREP_M and M.n_fast == 60 and not M.input_certified
    zk = z.reshape(NREP_M, MS)[:, JLO_M:80]
    assert np.array_equal(M.data, zk)
    for window, wo in [("hann", hann_p(60)), ("rectangular", np.ones(60)), ("blackman", sw.get_window("blackman", 60, fftbins=True))]:
        P = st.range_profiles(M, window, slope_hz_per_s=S_SLOPE, c_mps=C_S)
        Zo = sfft.fftshift(sfft.fft(zk * wo[None, :], axis=1) / wo.sum(), axes=1)
        tol_fft = 16 * EPS * math.log2(60) * float(np.max(np.abs(zk)))           # FFT rounding ~ eps log2 N x ||x|| (derived)
        assert np.max(np.abs(P.values - Zo)) <= tol_fft
    # padded transform: the padded DFT equals the oracle
    Pp = st.range_profiles(M, "hann", n_fft=256, slope_hz_per_s=S_SLOPE, c_mps=C_S)
    Zp = sfft.fftshift(sfft.fft(zk * hann_p(60)[None, :], 256, axis=1) / hann_p(60).sum(), axes=1)
    assert np.max(np.abs(Pp.values - Zp)) <= 16 * EPS * math.log2(256) * float(np.max(np.abs(zk))) and Pp.resolution_hz == FS / 60
    # signed slope of the range-bin series (hann): the bin phase slope lies between the column slopes (EMPIRICAL bracket: the bin
    # is a window-weighted combination of columns whose Doppler is -2 v f(x)/c, f(x) from 1 to 5 kHz) and has the sign of -v
    P = st.range_profiles(M, "hann", slope_hz_per_s=S_SLOPE, c_mps=C_S)
    s = st.slow_time_series(P)
    cols = [float(np.mean(_unwrapped_increments(zk[:, j]))) for j in range(60)]
    lo, hi = min(cols), max(cols)
    ph = np.unwrap(np.angle(s.values))
    mm = np.arange(NREP_M)
    slope_ind = float(np.polyfit(mm, ph, 1)[0])                                    # independent LS slope (np.unwrap + polyfit)
    pp = st.slow_time_phase(s, wavelength_m=LAM_NOM)
    sl = st.slow_time_phase(s, method="unwrapped_slope", wavelength_m=LAM_NOM)
    assert lo <= slope_ind <= hi and lo <= pp.increment_rad <= hi and lo <= sl.increment_rad <= hi
    assert np.sign(slope_ind) == np.sign(sl.increment_rad) == np.sign(pp.increment_rad) == -np.sign(v)
    assert sl.increment_rad == pytest.approx(slope_ind, rel=1e-9, abs=1e-12)
    # the explicit unwrap is REPORTED: the bin phase sweeps ~7 rad, so the raw angle crosses +-pi (np.unwrap sees the same jumps)
    assert sl.n_unwrap_jumps == int(np.count_nonzero(np.abs(np.diff(ph) - np.diff(np.angle(s.values))) > 1e-9)) >= 1
    assert np.sign(pp.velocity_mps) == np.sign(v) and np.sign(pp.doppler_hz) == -np.sign(v)
    assert pp.doppler_hz == pytest.approx(pp.increment_rad / (TWO_PI * T_REP), rel=1e-12)
    assert pp.velocity_mps == pytest.approx(-LAM_NOM * pp.increment_rad / (4 * math.pi * T_REP), rel=1e-12)
    # NEGATIVE CONTROLS: the conjugated series (the opposite quadrature convention) reverses the sign and leaves the bracket
    conj = st.slow_time_series_from_array(np.conj(s.values), T_REP)
    pc = st.slow_time_phase(conj)
    assert pc.increment_rad == pytest.approx(-pp.increment_rad, rel=1e-9) and not (lo <= pc.increment_rad <= hi)
    # the I/Q line sits at +f_b: the peak bin of this up ramp is at NEGATIVE beat frequency (-S tau), range positive
    assert s.bin_freq_hz < 0 < s.bin_range_m and abs(s.bin_range_m - R_REF) <= 0.35
    # range migration over the M chirps: reported, not hidden
    mig = st.range_migration(v, M, S_SLOPE, c_mps=C_S)
    assert mig.distance_m == pytest.approx(abs(v) * NREP_M * T_REP, rel=1e-12)
    assert mig.cell_m == pytest.approx(C_S / (2 * S_SLOPE * (60 / FS)), rel=1e-12)
    assert mig.ratio == pytest.approx(mig.distance_m / mig.cell_m, rel=1e-12) and mig.status == "MIGRATES" and mig.ratio > 1.0


@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_real_channel_sign_is_a_declared_hypothesis(v):
    """Real channel from the Stage 5 real mixer: the positive-frequency line of an UP ramp (f_b < 0) is conj(z): with the
    declared beat_sign = -1 the slow-time slope has the SAME sign as the I/Q one (-v); the WRONG hypothesis +1 reverses it
    (negative control): a real record cannot observe the sign, it can only be told."""
    zr, _ = _stage5_series(v, iq=False)
    zi, _ = _stage5_series(v, iq=True)
    out = {}
    for name, z in (("real", zr), ("iq", zi)):
        M = st.build_slow_time_matrix(R.from_arrays(z, FS), t_rep_s=T_REP, t_keep_start_s=KEEP_LO_M, t_keep_stop_s=KEEP_HI)
        P = st.range_profiles(M, "hann", slope_hz_per_s=S_SLOPE, c_mps=C_S)
        out[name] = (P, M)
    Pr = out["real"][0]
    good = st.slow_time_phase(st.slow_time_series(Pr, beat_sign=-1)).increment_rad
    wrong = st.slow_time_phase(st.slow_time_series(Pr, beat_sign=+1)).increment_rad
    iqv = st.slow_time_phase(st.slow_time_series(out["iq"][0])).increment_rad
    assert np.sign(good) == np.sign(iqv) == -np.sign(v) and np.sign(wrong) == np.sign(v)
    assert wrong == pytest.approx(-good, rel=1e-9) and abs(good - iqv) <= 0.5 * abs(iqv)    # EMPIRICAL: same order of magnitude
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.slow_time_series(out["iq"][0], beat_sign=-1)
    assert ei.value.parameter == "beat_sign"


def test_independent_check_is_not_circular():
    names = set(_unwrapped_increments.__code__.co_names)            # every global / attribute the measurement helper touches
    assert names <= {"np", "diff", "unwrap", "angle"}, names
    assert "fft" not in inspect.getsource(_unwrapped_increments).split('"""')[-1].lower()


# =============================================================================== ambiguity (no silent unwrap) and increments
LAM_X, T_X = 0.1396, 0.02
V_MAX = LAM_X / (4 * T_X)


def _tone_series(v, m=24, lam=LAM_X, t=T_X, amp=1.0, phase=0.3):
    inc = -4 * math.pi * v * t / lam
    return st.slow_time_series_from_array(amp * np.exp(1j * (inc * np.arange(m) + phase)), t), inc


def test_expected_increment_sign_value_and_ambiguity_limit():
    assert V_MAX == pytest.approx(0.1396 / 0.08, rel=1e-15)
    for v, expect_amb in [(0.5 * V_MAX, False), (0.99 * V_MAX, False), (V_MAX, True), (-V_MAX, True), (1.2 * V_MAX, True), (-0.3, False)]:
        e = st.expected_phase_increment(v, T_X, LAM_X)
        assert e.value_rad == pytest.approx(-4 * math.pi * v * T_X / LAM_X, rel=1e-12)
        assert e.ambiguous == expect_amb and e.status == ("AMBIGUOUS" if expect_amb else "UNAMBIGUOUS")
        assert expect_amb == (abs(v) >= V_MAX)                                         # |inc| >= pi  <=>  |v| >= lambda / (4 T_rep)
        assert e.v_max_mps == pytest.approx(V_MAX, rel=1e-12) and e.ambiguity_interval_mps == pytest.approx(LAM_X / (2 * T_X), rel=1e-12)
        assert any(abs(a - v) < 1e-12 for a in e.aliases_mps)
        assert -math.pi < e.wrapped_rad <= math.pi and math.cos(e.wrapped_rad) == pytest.approx(math.cos(e.value_rad), abs=1e-9)
    assert np.sign(st.expected_phase_increment(+1.0, T_X, LAM_X).value_rad) == -1             # receding -> negative
    # |inc| >= pi (within the DERIVED 8 eps rounding margin of a product of four rounded numbers) is ambiguous
    assert st.classify_increment(math.pi) == "AMBIGUOUS" and st.classify_increment(-math.pi) == "AMBIGUOUS"
    assert st.classify_increment(math.pi * (1 - 4 * EPS)) == "AMBIGUOUS"
    assert st.classify_increment(math.pi * (1 - 1e-6)) == "UNAMBIGUOUS"
    # aliases: the velocities of the same wrapped increment differ by lambda / (2 T_rep)
    a = st.expected_phase_increment(0.3, T_X, LAM_X).aliases_mps
    assert np.allclose(np.diff(a), LAM_X / (2 * T_X), rtol=1e-12)


def test_measured_increment_is_wrapped_never_silently_unwrapped():
    s, inc = _tone_series(1.2 * V_MAX)                                  # true increment -1.2 pi: the measurement is wrapped to +0.8 pi
    pp = st.slow_time_phase(s, wavelength_m=LAM_X)
    assert pp.increment_rad == pytest.approx(TWO_PI - 1.2 * math.pi, abs=1e-9) and not pp.near_limit
    # the apparent velocity is the ALIAS -0.8 v_max; the true +1.2 v_max is in the alias list; none is preferred
    assert pp.velocity_mps == pytest.approx(-0.8 * V_MAX, rel=1e-9)
    assert any(abs(a - 1.2 * V_MAX) < 1e-9 for a in pp.aliases_mps) and any(abs(a - pp.velocity_mps) < 1e-12 for a in pp.aliases_mps)
    assert pp.ambiguity_status == "UNKNOWN_BOUND"                       # nothing declared: the data alone cannot tell
    assert st.slow_time_phase(s, wavelength_m=LAM_X, v_declared_max_mps=1.5 * V_MAX).ambiguity_status == "AMBIGUOUS"
    assert st.slow_time_phase(s, wavelength_m=LAM_X, v_declared_max_mps=1.0 * V_MAX).ambiguity_status == "AMBIGUOUS"   # >= v_max
    s2, _ = _tone_series(0.3 * V_MAX)
    assert st.slow_time_phase(s2, wavelength_m=LAM_X, v_declared_max_mps=0.5 * V_MAX).ambiguity_status == "UNAMBIGUOUS_UNDER_DECLARED_BOUND"
    s3, _ = _tone_series(0.97 * V_MAX)                                   # |increment| = 0.97 pi > 0.9 pi: near the limit
    p3 = st.slow_time_phase(s3, wavelength_m=LAM_X)
    assert p3.near_limit and p3.ambiguity_status == "NEAR_LIMIT" and not p3.ambiguous and p3.increment_rad == pytest.approx(-0.97 * math.pi, abs=1e-9)
    assert st.slow_time_phase(s3, wavelength_m=LAM_X, v_declared_max_mps=0.99 * V_MAX).ambiguity_status == "NEAR_LIMIT"
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.slow_time_phase(s2, v_declared_max_mps=1.0)                   # a declared bound needs lambda to be compared with v_max
    assert ei.value.parameter == "wavelength_m"


def test_explicit_unwrap_reports_its_jumps_and_matches_numpy_unwrap():
    s, inc = _tone_series(0.9 * V_MAX, m=40)                             # |inc| = 0.9 pi: the raw angle wraps about every second chirp
    sl = st.slow_time_phase(s, method="unwrapped_slope")
    ph = np.angle(s.values)
    ref = np.unwrap(ph)
    jumps_ref = int(np.count_nonzero(np.abs(np.diff(ref) - np.diff(ph)) > 1e-9))
    assert sl.n_unwrap_jumps == jumps_ref and jumps_ref > 10 and any("unwrap" in w for w in sl.warnings)
    assert sl.increment_rad == pytest.approx(float(np.polyfit(np.arange(40), ref, 1)[0]), rel=1e-9)
    assert sl.increment_rad == pytest.approx(inc, rel=1e-9)
    assert sl.fit_residual_rms_rad < 1e-9


def test_pulse_pair_and_slope_agree_on_a_clean_tone_for_both_signs():
    for v in (-0.8 * V_MAX, -0.2 * V_MAX, 0.2 * V_MAX, 0.8 * V_MAX):
        s, inc = _tone_series(v)
        a = st.slow_time_phase(s, wavelength_m=LAM_X)
        b = st.slow_time_phase(s, method="unwrapped_slope", wavelength_m=LAM_X)
        assert a.increment_rad == pytest.approx(inc, abs=1e-9) and b.increment_rad == pytest.approx(inc, abs=1e-9)
        assert a.velocity_mps == pytest.approx(v, rel=1e-8) and b.velocity_mps == pytest.approx(v, rel=1e-8)
        assert np.sign(a.velocity_mps) == np.sign(v) == -np.sign(a.increment_rad)          # v > 0 receding <-> negative increment


# ====================================================================================================== 8.8 Doppler spectrum
@pytest.mark.parametrize("name", ["rectangular", "hann", "hamming", "blackman"])
def test_doppler_spectrum_axes_resolution_and_amplitude_normalisation(name):
    m, k0, amp = 32, 5, 0.7
    f0 = k0 / (m * T_X)
    z = amp * np.exp(1j * (TWO_PI * f0 * T_X * np.arange(m) + 0.4))
    s = st.slow_time_series_from_array(z, T_X)
    w = np.ones(m) if name == "rectangular" else sw.get_window(name, m, fftbins=True)
    D = st.doppler_spectrum(s, name, wavelength_m=LAM_X)
    oracle = sfft.fftshift(sfft.fft(z * w) / w.sum())
    assert np.max(np.abs(D.complex_values - oracle)) <= 16 * EPS * math.log2(m) * amp
    assert float(np.max(D.amplitude)) == pytest.approx(amp, rel=1e-12) and D.freq_hz[int(np.argmax(D.amplitude))] == pytest.approx(f0, rel=1e-12)
    assert D.resolution_hz == pytest.approx(1 / (m * T_X), rel=1e-15) and st.doppler_resolution_hz(m, T_X) == pytest.approx(1 / (m * T_X), rel=1e-15)
    assert D.grid_spacing_hz == D.resolution_hz and D.nyquist_hz == pytest.approx(0.5 / T_X, rel=1e-15)
    assert D.freq_hz[0] == pytest.approx(-0.5 / T_X) and D.freq_hz[-1] == pytest.approx(0.5 / T_X - 1 / (m * T_X)) and np.all(np.diff(D.freq_hz) > 0)
    assert D.enbw_bins == pytest.approx(m * np.sum(w * w) / np.sum(w) ** 2, rel=1e-12) and D.window_name == name
    assert D.v_max_mps == pytest.approx(V_MAX, rel=1e-12)
    assert np.allclose(D.velocity_mps, -LAM_X * D.freq_hz / 2, rtol=1e-12) and np.all(np.diff(D.velocity_mps) < 0)
    # the tone is at f_D > 0 (approaching): its velocity is NEGATIVE
    assert D.velocity_mps[int(np.argmax(D.amplitude))] < 0


def test_zero_padding_changes_the_grid_never_the_resolution():
    m = 32
    res = 1 / (m * T_X)
    n = np.arange(m)

    def two_lines(delta_bins):
        c = 0.5 * (m - 1)
        f1, f2 = (7.3 - delta_bins / 2) * res, (7.3 + delta_bins / 2) * res
        return np.exp(1j * TWO_PI * f1 * T_X * (n - c)) + np.exp(1j * TWO_PI * f2 * T_X * (n - c))          # in phase at the record centre

    def count_max(a):
        return int(np.count_nonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]) & (a[1:-1] > 0.5 * np.max(a))))
    for pad in (1, 4, 16, 64):
        d_one = st.doppler_spectrum(st.slow_time_series_from_array(two_lines(0.9), T_X), n_fft=pad * m)
        d_two = st.doppler_spectrum(st.slow_time_series_from_array(two_lines(1.7), T_X), n_fft=pad * m)
        assert d_one.resolution_hz == d_two.resolution_hz == res and d_one.grid_spacing_hz == pytest.approx(res / pad, rel=1e-15)
        if pad >= 4:
            assert count_max(d_one.amplitude) == 1          # 0.9 bin < the in-phase threshold 1.33: no padding separates them
            assert count_max(d_two.amplitude) == 2          # 1.7 bin: two maxima at every fine enough grid
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.doppler_spectrum(st.slow_time_series_from_array(two_lines(1.0), T_X), n_fft=m - 1)
    assert ei.value.parameter == "n_fft"


@pytest.mark.parametrize("name", ["rectangular", "hann", "hamming", "blackman"])
def test_noise_free_estimate_is_exact_for_off_bin_tones_with_any_window(name):
    """|DTFT_w| of a real positive window peaks exactly at the tone, so the root of its derivative returns the tone frequency
    to the numerical tolerance: brentq xtol 1e-14 f_s plus phase rounding eps x 2 pi f M T ~ 1e-13 rad -> 1e-9 Hz is a
    > 1000x margin. The amplitude equals A (the peak of |W|/sum(w) is 1)."""
    rng = np.random.default_rng(7)
    m = 32
    for f_bins in rng.uniform(-15.5, 15.5, 12):
        f = f_bins / (m * T_X)
        s = st.slow_time_series_from_array(0.8 * np.exp(1j * (TWO_PI * f * T_X * np.arange(m) + 1.1)), T_X)
        e = st.estimate_doppler(s, name, wavelength_m=LAM_X)
        assert abs(e.f_hz - f) <= 1e-9 and e.amplitude_v == pytest.approx(0.8, rel=1e-9) and e.refinement == "root"
        assert e.velocity_mps == pytest.approx(-LAM_X * f / 2, abs=1e-9) and e.ml_estimator == (name == "rectangular")
        assert e.resolution_hz == pytest.approx(1 / (m * T_X)) and e.nyquist_hz == pytest.approx(0.5 / T_X)
    # NEGATIVE CONTROL: the padded-grid peak alone is off by up to half a grid step (res / 32): the refinement matters
    f = 5.37 / (m * T_X)
    e = st.estimate_doppler(st.slow_time_series_from_array(np.exp(1j * TWO_PI * f * T_X * np.arange(m)), T_X))
    assert abs(e.coarse_freq_hz - f) > 1e-3 * e.resolution_hz and abs(e.f_hz - f) <= 1e-9


def test_amplitude_modulated_tone_peak_is_still_exact():
    """DERIVED: for z_m = a_m exp(j 2 pi f m T) with real a_m > 0, Re(conj(D) D') = 0 at f (D(f) = sum a_m, D' imaginary), so the
    stationary point of |D|^2 sits at the tone for ANY amplitude profile (here a 20 % ramp, as the range of a receding target gives)."""
    m = 40
    a = 1.0 + 0.2 * np.arange(m) / m
    f = 3.77 / (m * T_X)
    e = st.estimate_doppler(st.slow_time_series_from_array(a * np.exp(1j * TWO_PI * f * T_X * np.arange(m)), T_X))
    assert abs(e.f_hz - f) <= 1e-9


def test_aliasing_and_the_edge_of_the_doppler_axis_are_reported():
    m = 32
    res = 1 / (m * T_X)
    f_true = 0.6 / T_X                                                   # 0.6 / T_rep > 1/(2 T_rep): aliases to -0.4 / T_rep
    s = st.slow_time_series_from_array(np.exp(1j * TWO_PI * f_true * T_X * np.arange(m)), T_X)
    e = st.estimate_doppler(s, wavelength_m=LAM_X)
    assert e.f_hz == pytest.approx(-0.4 / T_X, abs=1e-9)
    v_true = -LAM_X * f_true / 2                                         # the true velocity is one of the aliases of the estimate
    assert any(abs(a - v_true) < 1e-9 for a in e.aliases_mps) and e.ambiguity_interval_mps == pytest.approx(LAM_X / (2 * T_X))
    for f_bins_from_edge, near in [(1.5, True), (2.9, True), (3.1, False), (10.0, False)]:
        f = 0.5 / T_X - f_bins_from_edge * res
        for sgn in (+1, -1):
            e = st.estimate_doppler(st.slow_time_series_from_array(np.exp(1j * TWO_PI * sgn * f * T_X * np.arange(m)), T_X))
            assert e.near_nyquist == near and e.status == ("NEAR_NYQUIST" if near else "EVALUATED")
            assert any("wrapped" in w for w in e.warnings) == near


def test_doppler_sign_follows_the_signed_convention():
    for v in (+0.5, -0.5):
        s, _ = _tone_series(v, m=32)
        e = st.estimate_doppler(s, "hann", wavelength_m=LAM_X)
        assert np.sign(e.velocity_mps) == np.sign(v) and np.sign(e.f_hz) == -np.sign(v) and e.velocity_mps == pytest.approx(v, rel=1e-8)
        f_d = float(dr.doppler_from_velocity(v, LAM_X))
        assert e.f_hz == pytest.approx(f_d, abs=1e-9)


# ========================================================================================================== CRB and the oracle
def fisher_oracle(a, var_c, t, m, f, phi):
    """O4: the exact Fisher matrix of (A, phi, f) for a complex tone in circular noise, built here from the real and imaginary
    parts separately (noise variance var_c / 2 each), no shared code with the module."""
    n = np.arange(m)
    psi = 2 * np.pi * f * t * n + phi
    cols = []
    for dmu in (np.exp(1j * psi), 1j * a * np.exp(1j * psi), 1j * a * 2 * np.pi * t * n * np.exp(1j * psi)):
        cols.append(np.concatenate([dmu.real, dmu.imag]))
    J = np.array(cols)
    return np.linalg.inv(J @ J.T / (var_c / 2.0))[2, 2]


@pytest.mark.parametrize("m", [3, 8, 32, 128, 1000])
@pytest.mark.parametrize("f_bins,phi", [(0.0, 0.0), (3.37, 1.0), (-7.2, 2.2)])
def test_crb_closed_form_equals_the_exact_fisher_inverse(m, f_bins, phi):
    """Closed form (module and re-written here) == exact numerical Fisher inverse to 1e-8 relative: DERIVED tolerance - the 3x3
    Fisher matrix has condition number ~ M^4 / 12 ~ 1e11 at M = 1000 and a double inverse loses cond x eps ~ 2e-5 at worst; the
    columns are scaled, measured agreement is 1e-12; 1e-6 is used for M = 1000 and 1e-8 below."""
    a, var, t = 0.9, 0.04, 0.013
    f = f_bins / (m * t)
    orc = fisher_oracle(a, var, t, m, f, phi)
    closed = 6 * var / ((2 * math.pi) ** 2 * a * a * t * t * m * (m * m - 1))             # written again here
    tol = 1e-6 if m >= 1000 else 1e-8
    assert closed == pytest.approx(orc, rel=tol)
    assert st.crb_doppler_closed(a, var, t, m) == pytest.approx(closed, rel=1e-14)
    assert st.crb_doppler_exact(a, var, t, m, f, phi) == pytest.approx(orc, rel=tol)
    # cross-check against the 8.2 module's complex CRB (same definitions, sampling interval T = 1 / f_s)
    assert tone.crb_frequency_complex(a, var, 1.0 / t, m) == pytest.approx(closed, rel=1e-14)
    assert tone.crb_frequency_exact("complex", a, var, 1.0 / t, m, f, phi) == pytest.approx(orc, rel=tol)


def test_crb_scaling_laws_and_velocity_mapping():
    a, var, t, m = 1.3, 0.2, 0.02, 64
    c0 = st.crb_doppler_closed(a, var, t, m)
    assert st.crb_doppler_closed(2 * a, var, t, m) == pytest.approx(c0 / 4, rel=1e-14)               # 1 / A^2
    assert st.crb_doppler_closed(a, 3 * var, t, m) == pytest.approx(3 * c0, rel=1e-14)               # sigma^2
    assert st.crb_doppler_closed(a, var, 2 * t, m) == pytest.approx(c0 / 4, rel=1e-14)               # 1 / T^2
    assert st.crb_doppler_closed(a, var, t, 2 * m) == pytest.approx(c0 * m * (m * m - 1) / (2 * m * (4 * m * m - 1)), rel=1e-14)   # 1/(M (M^2-1))
    assert st.crb_doppler_closed(a, var, t, 4096) / st.crb_doppler_closed(a, var, t, 8192) == pytest.approx(8.0, rel=1e-6)           # M^-3 law
    c = st.doppler_crb(a, var, t, m, doppler_hz=3.0, wavelength_m=LAM_X)
    assert c.crb_velocity_var_mps2 == pytest.approx((LAM_X / 2) ** 2 * c.crb_hz2, rel=1e-14)
    assert c.crb_velocity_std_mps == pytest.approx(math.sqrt(c.crb_velocity_var_mps2), rel=1e-14)
    assert c.crb_hz2 == pytest.approx(c0, rel=1e-8) and abs(c.closed_form_deviation) <= 1e-8 and c.crb_std_hz == pytest.approx(math.sqrt(c.crb_hz2))
    assert c.t_obs_s == pytest.approx(m * t) and c.snr_line == pytest.approx(a * a / var) and c.n_snr == pytest.approx(m * a * a / var)
    assert c.hypotheses["crb"] and c.units["crb_hz2"] == "Hz^2" and c.label == "SYNTHETIC"


def test_crb_comparison_status_edge_and_threshold():
    a, t, m = 1.0, 0.0125, 32
    res = 1.0 / (m * t)
    good = st.doppler_crb(a, a * a * m / 400.0, t, m, doppler_hz=5.3 * res)
    assert good.status == "EVALUATED" and good.comparison_status == "EVALUATED" and good.comparison_reason == ""
    assert good.n_snr == pytest.approx(400.0) and good.edge_distance_bins == pytest.approx(0.5 * m - 5.3)
    low = st.doppler_crb(a, a * a * m / 20.0, t, m, doppler_hz=5.3 * res)
    assert low.status == "EVALUATED" and low.comparison_status == "NOT_EVALUATED" and "threshold" in low.comparison_reason
    assert st.doppler_crb(a, a * a * m / st.NLS_THRESHOLD_NSNR, t, m, doppler_hz=5.3 * res).comparison_status == "EVALUATED"       # exactly at 50
    assert st.doppler_crb(a, a * a * m / 49.0, t, m, doppler_hz=5.3 * res).comparison_status == "NOT_EVALUATED"
    for edge_bins, expect in [(1.0, "NOT_EVALUATED"), (2.99, "NOT_EVALUATED"), (3.01, "EVALUATED"), (-0.5, "NOT_EVALUATED")]:
        c = st.doppler_crb(a, a * a * m / 400.0, t, m, doppler_hz=0.5 / t - edge_bins * res)
        assert c.comparison_status == expect and (expect == "EVALUATED" or "1/(2 T_rep)" in c.comparison_reason)
        c2 = st.doppler_crb(a, a * a * m / 400.0, t, m, doppler_hz=-(0.5 / t - edge_bins * res))
        assert c2.comparison_status == expect
    # very high SNR: the 6 sigma_CRB condition is dominated by the 3-bin guard, the CRB value itself stays EVALUATED
    assert st.doppler_crb(a, 1e-30 + a * a / 1e12, t, m, doppler_hz=0.5 / t - 2 * res).status == "EVALUATED"


def _mc(rng, f_bins, nsnr, trials, m=32, t=0.0125, a=1.0, window=None):
    var = a * a * m / nsnr
    f = f_bins / (m * t)
    n = np.arange(m)
    est = []
    for _ in range(trials):
        z = a * np.exp(1j * (2 * np.pi * f * t * n + rng.uniform(0, 2 * np.pi))) + (rng.standard_normal(m) + 1j * rng.standard_normal(m)) * math.sqrt(var / 2)
        est.append(st.estimate_doppler(st.slow_time_series_from_array(z, t), window).f_hz)
    est = np.array(est)
    crb = st.doppler_crb(a, var, t, m, doppler_hz=f)
    return est, crb, f


@pytest.mark.parametrize("f_bins,nsnr", [(5.3, 400.0), (5.3, 100.0), (-7.77, 100.0), (5.3, 50.0)])
def test_rectangular_estimator_attains_the_crb_above_the_threshold(f_bins, nsnr):
    """MC with 3000 trials: s^2 / CRB has a Gaussian standard error ratio sqrt(2 / (M_mc - 1)) = 2.6 %. Accepted: |ratio - 1| <=
    4 se + 0.03, where 0.03 is the EMPIRICAL finite-SNR excess of the ML estimator (O(1 / (N SNR_line)), 2 % at 50, measured
    here at ~1-4 %). The comparison is evaluated only where doppler_crb says EVALUATED."""
    est, crb, f = _mc(np.random.default_rng(1234), f_bins, nsnr, 3000)
    assert crb.comparison_status == "EVALUATED"
    ratio = float(np.var(est, ddof=1) / crb.crb_hz2)
    se = ratio * math.sqrt(2.0 / (3000 - 1))
    assert abs(ratio - 1.0) <= 4 * se + 0.03, (ratio, se)
    assert abs(float(np.mean(est)) - f) <= 5 * math.sqrt(np.var(est, ddof=1) / 3000)           # unbiased within 5 standard errors


def test_below_the_threshold_the_variance_exceeds_the_crb_which_justifies_not_evaluated():
    for nsnr, min_ratio in [(20.0, 1.4), (10.0, 20.0)]:
        est, crb, _ = _mc(np.random.default_rng(99), 5.3, nsnr, 1500)
        assert crb.comparison_status == "NOT_EVALUATED"
        assert float(np.var(est, ddof=1) / crb.crb_hz2) >= min_ratio


def test_a_tapered_window_is_not_the_ml_estimator_and_cannot_beat_the_crb():
    est, crb, _ = _mc(np.random.default_rng(5), 5.3, 200.0, 3000, window="hann")
    ratio = float(np.var(est, ddof=1) / crb.crb_hz2)
    se = ratio * math.sqrt(2.0 / (3000 - 1))
    assert ratio >= 1.0 - 4 * se                                         # unbiased estimators cannot beat the bound
    assert not st.estimate_doppler(st.slow_time_series_from_array(np.exp(1j * np.arange(16) * 0.2), 0.0125), "hann").ml_estimator


# ----------------------------------------------------------------------------------- noise of the range bin and end to end
def test_range_bin_noise_variance_closed_form_and_monte_carlo():
    k = 64
    for name in ("rectangular", "hann", "blackman"):
        w = np.ones(k) if name == "rectangular" else sw.get_window(name, k, fftbins=True)
        assert st.range_bin_noise_variance(0.3, name, k) == pytest.approx(0.3 * np.sum(w * w) / np.sum(w) ** 2, rel=1e-14)
    assert st.range_bin_noise_variance(0.3, None, k) == pytest.approx(0.3 / k, rel=1e-14)
    # Monte Carlo through the whole builder: 4000 chirps of white complex noise (E|n|^2 = s2), hann window, three bins >= 4 bins apart
    rng = np.random.default_rng(11)
    s2, nch = 0.5, 4000
    x = (rng.standard_normal(nch * k) + 1j * rng.standard_normal(nch * k)) * math.sqrt(s2 / 2)
    M = st.build_slow_time_matrix(R.from_arrays(x, 1000.0), t_rep_s=k / 1000.0, t_keep_start_s=0.0, t_keep_stop_s=k / 1000.0)
    P = st.range_profiles(M, "hann")
    pred = st.range_bin_noise_variance(s2, "hann", k)
    meas = [float(np.mean(np.abs(P.values[:, b]) ** 2)) for b in (10, 20, 45)]
    # |Z|^2 is exponential (mean = variance of Z): the mean over 4000 chirps has a relative standard error 1/sqrt(4000) = 1.6 %
    assert abs(np.mean(meas) / pred - 1.0) <= 5 / math.sqrt(3 * nch)


def test_end_to_end_through_the_matrix_attains_the_crb_with_the_derived_range_bin_noise():
    """Noisy fast-time record -> matrix -> rectangular range FFT -> bin-centred tone -> slow-time estimate, versus the CRB computed
    from the DERIVED range-bin noise variance s^2 sum(w^2)/sum(w)^2 = s^2 / K. 1500 trials: se 3.7 %."""
    rng = np.random.default_rng(2024)
    k, m, t_rep, fs = 64, 32, 0.0125, 6400.0                                 # f_s T_rep = 80 (integer), K = 64 kept samples
    k0, f_d, a, nsnr = 9, 5.3 / (32 * 0.0125), 1.0, 100.0
    s2 = a * a * m / nsnr * k                                                 # sigma_c^2 = s2 / K = A^2 M / (N SNR)  -> N SNR_line = 100
    crb = st.doppler_crb(a, st.range_bin_noise_variance(s2, None, k), t_rep, m, doppler_hz=f_d)
    j = np.arange(80)[None, :]
    mm = np.arange(m)[:, None]
    est = []
    for _ in range(1500):
        ph = rng.uniform(0, 2 * np.pi)
        sig = a * np.exp(1j * (2 * np.pi * k0 * j / k + 2 * np.pi * f_d * t_rep * mm + ph))
        x = sig + (rng.standard_normal((m, 80)) + 1j * rng.standard_normal((m, 80))) * math.sqrt(s2 / 2)
        M = st.build_slow_time_matrix(R.from_arrays(x.reshape(-1), fs), t_rep_s=t_rep, t_keep_start_s=0.0, t_keep_stop_s=k / fs)
        P = st.range_profiles(M)
        series = st.slow_time_series(P, bin_index=int(np.argmin(np.abs(P.freq_hz - k0 * fs / k))))
        est.append(st.estimate_doppler(series).f_hz)
    est = np.array(est)
    ratio = float(np.var(est, ddof=1) / crb.crb_hz2)
    se = ratio * math.sqrt(2.0 / (1500 - 1))
    assert crb.comparison_status == "EVALUATED" and abs(ratio - 1.0) <= 4 * se + 0.03, (ratio, se)


# ======================================================================================= two-target separation vs window ENBW
def _dir_k(y):
    return mp.sinc(mp.pi * y) if False else (mp.sin(mp.pi * y) / (mp.pi * y) if y != 0 else mp.mpf(1))


COS_SERIES = {"rectangular": (1.0,), "hann": (0.5, 0.5), "hamming": (0.54, 0.46), "blackman": (0.42, 0.5, 0.08)}


def _w_centred(name, y):
    """N -> infinity centred window transform: a0 K(y) + sum_m (a_m / 2)[K(y - m) + K(y + m)], K = sinc (derived above)."""
    a = COS_SERIES[name]
    out = a[0] * _dir_k(y)
    for m_, am in enumerate(a[1:], start=1):
        out += am / 2 * (_dir_k(y - m_) + _dir_k(y + m_))
    return out


def threshold_oracle(name, phase):
    """O4: root of f''(0) = 4 [(1 + c) W W'' + (1 - c) W'^2] at y = delta/2 (c = cos phase), first root above 0.3 bin, mpmath."""
    mp.mp.dps = 30
    c = mp.cos(phase)

    def g(y):
        W, W1, W2 = _w_centred(name, y), mp.diff(lambda u: _w_centred(name, u), y), mp.diff(lambda u: _w_centred(name, u), y, 2)
        return (1 + c) * W * W2 + (1 - c) * W1 ** 2
    ys = [mp.mpf(0.15) + mp.mpf(0.01) * i for i in range(0, 130)]
    prev = ys[0]
    for y in ys[1:]:
        if g(prev) < 0 <= g(y):
            return float(2 * mp.findroot(g, (prev, y), solver="illinois", tol=1e-20))
        prev = y
    return None


@pytest.mark.parametrize("name", ["rectangular", "hann", "hamming", "blackman"])
@pytest.mark.parametrize("phase", [0.0, math.pi / 2, math.pi / 3])
def test_two_target_threshold_against_the_mpmath_oracle(name, phase):
    """Module (finite M = 2048, direct sums / rectangular closed form) against the N -> infinity analytic root. The relative phase
    is referenced at the record centre (M-1)/2 whereas a periodic window is symmetric about M/2: a half-sample offset that
    changes the effective relative phase by pi delta / (2 M) and moves the root by O(1/M) (zero for phase 0, where the root of
    the real transform is insensitive to it). Tolerance 2e-4 bin for phase 0 (observed 1e-5) and 8 / M = 3.9e-3 bin otherwise
    (EMPIRICAL, observed 1.6e-3 = 3.3 / M)."""
    r = st.two_target_doppler_threshold(name, 2048, phase_rad=phase)
    orc = threshold_oracle(name, phase)
    tol = 2e-4 if phase == 0.0 else 8.0 / 2048
    assert r.status == "EVALUATED" and r.threshold_bins == pytest.approx(orc, abs=tol), (r.threshold_bins, orc)
    w = np.ones(2048) if name == "rectangular" else sw.get_window(name, 2048, fftbins=True)
    assert r.ratio_to_rayleigh == r.threshold_bins and r.enbw_bins == pytest.approx(2048 * np.sum(w * w) / np.sum(w) ** 2, rel=1e-12)


def test_two_target_known_values_and_the_rayleigh_comparison():
    r0 = st.two_target_doppler_threshold("rectangular", 4096, phase_rad=0.0)
    rq = st.two_target_doppler_threshold("rectangular", 4096, phase_rad=math.pi / 2)
    assert r0.threshold_bins == pytest.approx(1.3252, abs=2e-4) and rq.threshold_bins == pytest.approx(0.8296, abs=2e-4)   # printed to 5 digits in dsp_spectrum
    assert r0.threshold_bins > 1.0 > rq.threshold_bins                 # 33 % ABOVE and 17 % BELOW the Rayleigh interval: it is a reference, not a criterion
    sinc_root = float(2 * mp.findroot(lambda y: mp.diff(lambda u: mp.sin(mp.pi * u) / (mp.pi * u), y, 2), 0.66))
    assert r0.threshold_bins == pytest.approx(sinc_root, abs=1e-3)       # root of the second derivative of sinc
    op = st.two_target_doppler_threshold("rectangular", 64, phase_rad=math.pi)
    assert op.status == "NO_THRESHOLD" and op.threshold_bins is None and "ANY" in op.criterion
    assert st.two_target_doppler_threshold("hann", 64, phase_rad=math.pi).status == "NO_THRESHOLD"
    t = st.two_target_doppler_threshold("hann", 64, phase_rad=0.0, t_rep_s=0.0125)
    assert t.threshold_hz == pytest.approx(t.threshold_bins / (64 * 0.0125), rel=1e-15)


def test_two_target_threshold_grows_with_the_window_enbw():
    rows = st.two_target_threshold_table(64)
    assert len(rows) == 8 and all(r.status == "EVALUATED" for r in rows)
    for ph in (0.0, math.pi / 2):
        sel = sorted((r for r in rows if r.phase_rad == ph), key=lambda r: r.enbw_bins)
        assert [r.window_name for r in sel] == ["rectangular", "hamming", "hann", "blackman"]          # ENBW 1.0 < 1.363 < 1.5 < 1.727
        th = [r.threshold_bins for r in sel]
        assert all(b > a for a, b in zip(th, th[1:])), th
    # the quadrature threshold is below the in-phase one for every window: the relative phase matters as much as the window
    for nm in COS_SERIES:
        a = next(r for r in rows if r.window_name == nm and r.phase_rad == 0.0)
        b = next(r for r in rows if r.window_name == nm and r.phase_rad != 0.0)
        assert b.threshold_bins < a.threshold_bins


@pytest.mark.parametrize("name", ["rectangular", "hann", "hamming", "blackman"])
def test_two_target_threshold_by_counting_maxima_with_scipy(name):
    """Independent check by brute force: two in-phase unit lines at +-delta/2 around the midpoint, centre-referenced, scipy window
    and a 64x padded scipy FFT: ONE maximum 0.06 bin below the module's threshold, TWO maxima 0.06 bin above (finite M = 256)."""
    m = 256
    th = st.two_target_doppler_threshold(name, m, phase_rad=0.0).threshold_bins
    w = np.ones(m) if name == "rectangular" else sw.get_window(name, m, fftbins=True)
    n = np.arange(m) - 0.5 * (m - 1)
    for delta, expect in [(th - 0.06, 1), (th + 0.06, 2)]:
        y = np.exp(1j * 2 * np.pi * (-delta / 2) * n / m) + np.exp(1j * 2 * np.pi * (delta / 2) * n / m)
        mag = np.abs(sfft.fft(y * w, 64 * m))
        mag = np.concatenate([mag[-8 * 64:], mag[:8 * 64]])                    # +-8 bins around the midpoint (0 Hz)
        pk = np.flatnonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:]) & (mag[1:-1] > 0.5 * mag.max()))
        assert len(pk) == expect, (name, delta, len(pk))


# =============================================================================================================== CW Doppler
C0 = 299_792_458.0
F_CW = 2.1475e9
LAM_CW = C0 / F_CW


def _cw_beat(v, iq=True, n=512, fs=64.0, t0=0.0031):
    t = t0 + np.arange(n) / fs
    r4, r = T5._mixiq(M3.CW, [T5.TS(100.0, v)], t, T5.IDEAL)
    if iq:
        return np.asarray(r.complex_difference_v), t
    return np.asarray(mx.mix_real(r4, T5.MULT, total_output_strict=True).difference_v), t


@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_cw_doppler_from_the_if_record_against_tg02(v):
    """TG-02: f_D = -7.16329 Hz for v = +0.5 m/s (receding), +7.16329 Hz for v = -0.5 m/s at 2.1475 GHz. Oracle: exact rational
    -(2 v / (c + v)) f. Tolerance 1e-9 Hz: the DTFT peak of a pure tone with any amplitude profile is exact (see the amplitude-
    modulated test); the Stage 5 phase rounding is ~eps x 2 pi f t ~ 1e-13 rad over 8 s."""
    z, t = _cw_beat(v)
    fd = float(-2 * Fr(v) / (Fr(C0) + Fr(v)) * Fr(2_147_500_000))
    assert abs(fd) == pytest.approx(7.16329, abs=5e-6) and np.sign(fd) == -np.sign(v)         # the printed TG-02 value, first 6 digits
    rec = R.from_arrays(z, 64.0, t0=float(t[0]))
    for win in (None, "hann"):
        e = st.cw_doppler(rec, win, wavelength_m=LAM_CW)
        assert e.is_iq and e.sign_observable and abs(e.f_hz - fd) <= 1e-9 and e.status == "EVALUATED"
        assert np.sign(e.f_hz) == -np.sign(v) and np.sign(e.velocity_mps) == np.sign(v)
        # first-order lambda = c / f0 vs the exact Doppler: relative error v / c (derived)
        assert abs(e.velocity_mps - v) <= abs(v) * (abs(v) / C0 + 1e-9)
        assert e.resolution_hz == pytest.approx(64.0 / 512) and e.speed_mps == pytest.approx(abs(e.velocity_mps), rel=1e-12)
        assert not e.input_certified
        # NEGATIVE CONTROL: the opposite sign convention would give +7.16329 for a receding target
        assert abs(e.f_hz - (-fd)) > 14.0


@pytest.mark.parametrize("v", [+0.5, -0.5])
def test_cw_real_channel_observes_only_the_magnitude(v):
    zr, t = _cw_beat(v, iq=False)
    fd = float(-2 * Fr(v) / (Fr(C0) + Fr(v)) * Fr(2_147_500_000))
    e = st.cw_doppler(R.from_arrays(zr, 64.0, t0=float(t[0])), "hann", wavelength_m=LAM_CW)
    # tolerance: the mirror line at -f_D (115 bins away) leaks eps = |W_hann(2 f_D T_obs)| / W(0); the peak moves by <= 10 eps x res
    w = hann_p(512)
    k_m = 2 * abs(fd) * 512 / 64.0
    eps = float(abs(np.sum(w * np.exp(-2j * np.pi * k_m * np.arange(512) / 512))) / np.sum(w))
    assert abs(e.f_hz - abs(fd)) <= 10 * eps * (64.0 / 512) + 1e-9, (e.f_hz - abs(fd), eps)
    assert not e.is_iq and not e.sign_observable and e.velocity_mps is None and e.f_hz >= 0
    assert e.speed_mps == pytest.approx(0.5, rel=1e-6) and any("sign" in w_ and "NOT_EVALUATED" in w_ for w_ in e.warnings)
    # a real record of v = +0.5 and of v = -0.5 gives the SAME |f_D| : the sign is not observable
    z2, t2 = _cw_beat(-v, iq=False)
    e2 = st.cw_doppler(R.from_arrays(z2, 64.0, t0=float(t2[0])), "hann", wavelength_m=LAM_CW)
    assert abs(e2.f_hz - e.f_hz) <= 2 * (10 * eps * (64.0 / 512) + 1e-9)


def test_cw_edge_flags_and_refusals():
    n, fs = 256, 100.0
    t = np.arange(n) / fs
    near = st.cw_doppler(R.from_arrays(np.cos(2 * np.pi * 0.7 * t + 0.3), fs), "hann")
    assert near.near_edge and near.status == "NEAR_EDGE"                           # 0.7 Hz = 1.8 bins from DC (real: guard 3 bins)
    mid = st.cw_doppler(R.from_arrays(np.cos(2 * np.pi * 20.0 * t + 0.3), fs), "hann")
    # EMPIRICAL tolerance 1e-4 Hz: the mirror line at -20 Hz is 102 bins away (Hann leakage ~1e-7), the line at +20 Hz reads 0.5
    assert not mid.near_edge and mid.status == "EVALUATED" and abs(mid.f_hz - 20.0) <= 1e-4 and mid.amplitude_v == pytest.approx(0.5, rel=1e-3)
    z = np.exp(2j * np.pi * 49.8 * t)
    assert st.cw_doppler(R.from_arrays(z, fs)).near_edge                            # I/Q: 0.2 Hz = 0.5 bin from f_s/2
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.cw_doppler(np.zeros(16))
    assert ei.value.parameter == "record"
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.cw_doppler(R.from_arrays(np.zeros(16), fs))
    assert ei.value.parameter == "record"


# ====================================================================================================== refusals, units, flags
def _rec_ok():
    return R.from_arrays(np.ones(NREP * MS, dtype=complex), FS)


def _mat_ok():
    return st.build_slow_time_matrix(_rec_ok(), t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)


@pytest.mark.parametrize("call,param", [
    (lambda: st.build_slow_time_matrix(np.zeros(10), t_rep_s=T_REP, t_keep_start_s=0.0, t_keep_stop_s=KEEP_HI), "source"),
    (lambda: st.build_slow_time_matrix(_rec_ok(), t_rep_s=-1.0, t_keep_start_s=0.0, t_keep_stop_s=KEEP_HI), "t_rep_s"),
    (lambda: st.build_slow_time_matrix(_rec_ok(), t_rep_s=T_REP, t_keep_start_s=-1e-3, t_keep_stop_s=KEEP_HI), "t_keep_start_s"),
    (lambda: st.build_slow_time_matrix(_rec_ok(), t_rep_s=T_REP, t_keep_start_s=KEEP_HI, t_keep_stop_s=KEEP_LO), "t_keep_stop_s"),
    (lambda: st.build_slow_time_matrix(_rec_ok(), t_rep_s=T_REP, t_keep_start_s=0.0, t_keep_stop_s=2 * T_REP), "t_keep_stop_s"),
    (lambda: st.build_slow_time_matrix(_rec_ok(), t_rep_s=T_REP, t_keep_start_s=0.0, t_keep_stop_s=0.5 / FS), "t_keep_stop_s"),
    (lambda: st.build_slow_time_matrix(_rec_ok(), t_rep_s=T_REP, t_keep_start_s=0.0, t_keep_stop_s=KEEP_HI, exclude_warm_up=1), "exclude_warm_up"),
    (lambda: st.build_slow_time_matrix(R.from_arrays(np.ones(150, dtype=complex), FS), t_rep_s=T_REP, t_keep_start_s=0.0,
                                       t_keep_stop_s=KEEP_HI), "n_chirps"),
    (lambda: st.build_slow_time_matrix(R.from_arrays(np.ones(100, dtype=complex), FS), t_rep_s=T_REP, t_keep_start_s=0.0,
                                       t_keep_stop_s=KEEP_HI, t_anchor_s=-1.0), "n_chirps"),
    (lambda: st.range_profiles(np.zeros((3, 3))), "matrix"),
    (lambda: st.range_profiles(_mat_ok(), n_fft=62), "n_fft"),
    (lambda: st.range_profiles(_mat_ok(), "kaiser"), "window"),
    (lambda: st.range_profiles(_mat_ok(), np.ones(10)), "window"),
    (lambda: st.range_profiles(_mat_ok(), slope_hz_per_s=0.0), "slope_hz_per_s"),
    (lambda: st.range_profiles(_mat_ok(), c_mps=-1.0), "c_mps"),
    (lambda: st.slow_time_series(st.range_profiles(_mat_ok()), bin_index=3, freq_hz=1.0), "bin_index"),
    (lambda: st.slow_time_series(st.range_profiles(_mat_ok()), bin_index=63), "bin_index"),
    (lambda: st.slow_time_series(st.range_profiles(_mat_ok()), range_m=1.0), "range_m"),
    (lambda: st.slow_time_series(st.range_profiles(_mat_ok()), bin_index=3, beat_sign=-1), "beat_sign"),
    (lambda: st.slow_time_series("x"), "profiles"),
    (lambda: st.slow_time_series_from_array([1.0], 0.01), "values"),
    (lambda: st.slow_time_series_from_array([1.0, np.nan], 0.01), "values"),
    (lambda: st.slow_time_series_from_array([1.0, 1.0], -0.01), "t_rep_s"),
    (lambda: st.slow_time_phase(_tone_series(0.1)[0], method="fft"), "method"),
    (lambda: st.slow_time_phase(st.slow_time_series_from_array([1, 0, 1, 0], 0.01)), "values"),
    (lambda: st.slow_time_phase(st.slow_time_series_from_array([1, 0, 1, 1j], 0.01), method="unwrapped_slope"), "values"),
    (lambda: st.slow_time_phase("series"), "series"),
    (lambda: st.doppler_spectrum(_tone_series(0.1)[0], n_fft=3), "n_fft"),
    (lambda: st.doppler_spectrum(_tone_series(0.1)[0], wavelength_m=0.0), "wavelength_m"),
    (lambda: st.doppler_spectrum(_tone_series(0.1)[0], "kaiser"), "window"),
    (lambda: st.estimate_doppler(st.slow_time_series_from_array([0, 0, 0, 0], 0.01)), "values"),
    (lambda: st.estimate_doppler(_tone_series(0.1)[0], edge_guard_bins=-1.0), "edge_guard_bins"),
    (lambda: st.doppler_crb(-1.0, 1.0, 0.01, 8), "amplitude_v"),
    (lambda: st.doppler_crb(1.0, 1.0, 0.01, 2), "n_chirps"),
    (lambda: st.doppler_crb(1.0, 0.0, 0.01, 8), "noise_variance_v2"),
    (lambda: st.two_target_doppler_threshold("hann", 64, amp_ratio=2.0), "amp_ratio"),
    (lambda: st.two_target_doppler_threshold("hann", 4), "n_chirps"),
    (lambda: st.two_target_doppler_threshold("kaiser", 64), "window"),
    (lambda: st.range_migration(0.5, _mat_ok(), 0.0), "slope_hz_per_s"),
    (lambda: st.range_migration(0.5, "m", 1.0), "matrix"),
    (lambda: st.expected_phase_increment(0.5, 0.0, 0.1), "t_rep_s"),
    (lambda: st.classify_increment(float("nan")), "increment_rad"),
    (lambda: st.range_bin_noise_variance(-1.0, None, 8), "noise_variance_v2"),
])
def test_refusals_name_the_parameter(call, param):
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        call()
    assert ei.value.parameter == param and isinstance(ei.value, ValueError)


def test_masked_sample_policy_for_a_plain_stage7_record_and_mixed_iq_validity(r7_iq):
    # a masked Stage 7 record must be selected explicitly by dsp_record (contiguous valid run); the slow-time builder never fills
    with pytest.raises(R.Stage8Refusal) as ei:
        R.from_stage7(r7_iq)
    assert ei.value.parameter == "run"
    q = dataclasses.replace(r7_iq.channel("q"), valid=np.roll(r7_iq.channel("q").valid, 1))
    mixed = dataclasses.replace(r7_iq, channels=(r7_iq.channel("i"), q))
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.build_slow_time_matrix(mixed, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert ei.value.parameter == "iq_valid"
    g = dataclasses.replace(r7_iq.grid, t_s=r7_iq.grid.t_s + 1e-9)
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.build_slow_time_matrix(dataclasses.replace(r7_iq, grid=g), t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert ei.value.parameter == "grid"


def test_sampled_record_source_carries_its_flags_and_range_axis_is_optional():
    rec = _rec_ok()
    M = st.build_slow_time_matrix(rec, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    assert not M.input_certified and M.input_status.nyquist_status == "NOT_EVALUATED" and M.input_status.source == "arrays"
    P = st.range_profiles(M)
    assert P.range_m is None and "NOT_EVALUATED" in P.range_status and P.range_resolution_m is None
    with pytest.raises(st.Stage8SlowTimeRefusal):
        st.slow_time_series(P, range_m=1.0)
    P2 = st.range_profiles(M, "hann", slope_hz_per_s=S_SLOPE, c_mps=C_S)
    assert P2.range_resolution_m == pytest.approx(C_S / (2 * S_SLOPE * 63 / FS), rel=1e-12)          # c / (2 |S| t_fast): a SPACING
    assert P2.resolution_hz == pytest.approx(FS / 63) and P2.grid_spacing_hz == pytest.approx(FS / 63)
    P3 = st.range_profiles(M, "hann", n_fft=252, slope_hz_per_s=S_SLOPE, c_mps=C_S)
    assert P3.resolution_hz == pytest.approx(FS / 63) and P3.grid_spacing_hz == pytest.approx(FS / 252)   # padding: finer grid, same resolution
    assert np.allclose(P2.range_m, -C_S * P2.freq_hz / (2 * S_SLOPE), rtol=1e-12)                   # signed I/Q range axis
    assert st.LABEL == "SYNTHETIC"
    assert set(st.HYPOTHESES) >= {"model", "noise", "crb", "sign", "ambiguity", "uncertainty"} and st.UNITS["velocity_mps"] == "m/s"


def test_range_migration_indicator_arithmetic():
    M = st.build_slow_time_matrix(R.from_arrays(np.ones(NREP * MS, dtype=complex), FS), t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
    cell = C_S / (2 * S_SLOPE * 63 / FS)
    for v, status in [(0.5, "MIGRATES"), (-0.5, "MIGRATES"), (0.1, "WITHIN_CELL"), (0.0, "WITHIN_CELL")]:
        r = st.range_migration(v, M, S_SLOPE, c_mps=C_S)
        assert r.ratio == pytest.approx(abs(v) * NREP * T_REP / cell, rel=1e-12, abs=1e-15) and r.status == status
    boundary_v = cell / (NREP * T_REP)                      # ratio = 1: the declared convention is "migrates iff ratio > 1"
    assert st.range_migration(boundary_v * (1 - 1e-9), M, S_SLOPE, c_mps=C_S).status == "WITHIN_CELL"
    assert st.range_migration(boundary_v * (1 + 1e-9), M, S_SLOPE, c_mps=C_S).status == "MIGRATES"


# ===================================================================== FIX PASS: R-01 DC / Nyquist guard of the default range-bin selection
KG, MG, FSG = 64, 24, 64000.0                       # fast samples per chirp, chirps, sampling rate (EXAMPLE): bin spacing f_s/K = 1 kHz
TREPG = KG / FSG                                    # T_rep = 1 ms (f_s T_rep = 64, an integer)
FD_G = 6.0                                          # Hz: the true Doppler of the tone (phase increment +2 pi 6 T_rep per chirp)


def _guard_record(tones, dc, iq):
    """M x K record: sum of bin-CENTRED tones (bin index b: beat b f_s/K), all with the Doppler FD_G (slow-time phase 2 pi FD_G m T_rep), plus a
    complex/real DC offset. Bin-centred tones of a Hann / rectangular window leak EXACTLY nothing outside +-2 / +-1 bins (kernel nulls), so the
    expected Doppler is exact to rounding (tolerance 1e-9 Hz: the angle error ~1e-15 rad / (2 pi T_rep) = 2e-13 Hz)."""
    k = np.arange(KG)[None, :]
    m = np.arange(MG)[:, None]
    z = np.zeros((MG, KG), complex)
    for b, a in tones:
        z = z + a * np.exp(2j * math.pi * (b * k / KG + FD_G * m * TREPG) + 0.3j)
    x = (z if iq else z.real) + dc
    return R.from_arrays(x.reshape(-1), FSG, 0.0)


def _guard_series(tones, dc, iq, window="hann", n_fft=None, **kw):
    M = st.build_slow_time_matrix(_guard_record(tones, dc, iq), t_rep_s=TREPG, t_keep_start_s=0.0, t_keep_stop_s=TREPG)
    P = st.range_profiles(M, window, n_fft=n_fft, slope_hz_per_s=1e5 if not iq else -1e5)
    return P, st.slow_time_series(P, **({"beat_sign": +1} if not iq else {}), **kw)


@pytest.mark.parametrize("dc", [0.0, 0.5, 1.5, 4.0])
def test_r01_default_selection_ignores_a_dc_offset_at_or_above_the_tone_iq(dc):
    """Review probe P1: before the fix a DC line of 1.5 x the tone made the default selection return bin 0 and a Doppler of ~0. The guard (Hann: 2 bins)
    excludes it, the tone bin (9 -> 9 kHz) is selected and f_D = +6 Hz exactly; the stronger DC line is REPORTED, not silently dropped."""
    P, s = _guard_series([(9, 1.0)], dc * 1.0, True)
    assert P.guard_bins == 2.0 and s.bin_freq_hz == pytest.approx(9000.0, abs=1e-6)
    ph = st.slow_time_phase(s, wavelength_m=0.1)
    assert ph.doppler_hz == pytest.approx(FD_G, abs=1e-9)
    # DC line amplitude after the Hann normalisation is dc itself (bin-centred line): reported as stronger iff dc > tone amplitude
    assert ("STRONGER_LINE_IN_GUARD" in s.guard_flags) == (dc > 1.0) and "SELECTED_IN_GUARD" not in s.guard_flags
    assert (any("stronger line lies inside the DC / Nyquist guard" in w for w in s.warnings)) == (dc > 1.0)


@pytest.mark.parametrize("dc", [0.0, 1.5])
def test_r01_default_selection_real_record_with_dc_offset(dc):
    """Real channel: the DC offset of 1.5 x the tone and its Hann leakage (bin 1) used to win (probe: Doppler -0.001 Hz instead of +6). The guard removes
    bins 0 and 1 (|f| < 2 bins); the tone is selected, f_D = +6 Hz (beat_sign +1 declared), the stronger DC line is reported."""
    P, s = _guard_series([(9, 1.0)], dc, False)
    assert P.onesided and s.bin_freq_hz == pytest.approx(9000.0, abs=1e-6)
    assert st.slow_time_phase(s, wavelength_m=0.1).doppler_hz == pytest.approx(FD_G, abs=1e-9)
    assert ("STRONGER_LINE_IN_GUARD" in s.guard_flags) == (dc > 1.0)        # the one-sided spectrum reads the DC line as dc (not doubled) and the tone as A = 1


def test_r01_explicit_selection_inside_the_guard_is_allowed_but_flagged_unreliable():
    """The caller may still ask for the DC bin (a target at R ~ 0 is a legitimate case study): it is flagged SELECTED_IN_GUARD and its Doppler is ~0 (the DC
    line has no slow-time phase), which the warning says is NOT reliable. The negative control of the default behaviour above."""
    P, s = _guard_series([(9, 1.0)], 1.5, True, freq_hz=0.0)
    assert s.bin_freq_hz == 0.0 and s.guard_flags[0] == "SELECTED_IN_GUARD" and any("NOT reliable" in w for w in s.warnings)
    assert abs(st.slow_time_phase(s, wavelength_m=0.1).doppler_hz) < 1e-9
    P, s = _guard_series([(9, 1.0)], 1.5, True, freq_hz=1000.0)             # bin 1: inside the Hann guard (|f| < 2 bins)
    assert "SELECTED_IN_GUARD" in s.guard_flags


def test_r01_guard_edge_is_inclusive_and_the_nyquist_side_is_guarded_too():
    """Hann guard = 2 bins: a line at exactly 2 bins is OUTSIDE (>=), a line at 1 bin inside. Nyquist side (I/Q two-sided): +31 bins of K = 64 (f_s/2 =
    32 bins) is within 2 bins of f_s/2, so the default selection ignores it for a weaker tone at 10 bins (0.8 > the Hann leakage 0.5 of the guarded line into the next bin) and reports it (it may be an alias)."""
    P, s = _guard_series([(2, 1.0)], 0.0, True)
    assert s.bin_index is not None and s.bin_freq_hz == pytest.approx(2000.0) and s.guard_flags == ()
    P, s = _guard_series([(1, 1.0), (10, 0.8)], 0.0, True)
    assert s.bin_freq_hz == pytest.approx(10000.0) and s.guard_flags == ("STRONGER_LINE_IN_GUARD",)
    P, s = _guard_series([(31, 1.0), (10, 0.8)], 0.0, True)
    assert s.bin_freq_hz == pytest.approx(10000.0) and s.guard_flags == ("STRONGER_LINE_IN_GUARD",)
    P, s = _guard_series([(30, 1.0), (10, 0.8)], 0.0, True)                 # 30 = f_s/2 - 2 bins: outside, wins
    assert s.bin_freq_hz == pytest.approx(30000.0) and s.guard_flags == ()


@pytest.mark.parametrize("name,expected", [("rectangular", 1.0), ("hann", 2.0), ("hamming", 2.0), ("blackman", 3.0)])
def test_r01_guard_width_is_the_null_to_null_half_width_of_the_window(name, expected):
    """M + 1 analysis bins, M = highest cosine harmonic (O1: read from scipy-independent closed forms: rectangular 0, Hann/Hamming 1, Blackman 2)."""
    P, _ = _guard_series([(9, 1.0)], 0.0, True, window=name)
    assert P.guard_bins == expected
    # a custom ndarray window: the first local minimum of |W| measured on a padded grid (EMPIRICAL): the Hann array gives the same 2 bins
    Pc, _ = _guard_series([(9, 1.0)], 0.0, True, window=sw.get_window("hann", KG, fftbins=True))
    assert Pc.window_name == "custom" and Pc.guard_bins == 2.0


def test_r01_a_guard_that_leaves_no_bin_is_refused():
    """K = 8 with a Blackman window: guard 3 bins > f_s/2 - 3 = 1 bin: no bin survives; the default selection REFUSES, an explicit bin still works."""
    rec = R.from_arrays(np.exp(2j * math.pi * np.arange(8 * 6) / 8 * 2.0), 8000.0, 0.0)
    M = st.build_slow_time_matrix(rec, t_rep_s=8 / 8000.0, t_keep_start_s=0.0, t_keep_stop_s=8 / 8000.0)
    P = st.range_profiles(M, "blackman")
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.peak_range_bin(P)
    assert ei.value.parameter == "profiles" and "leaves no range bin" in str(ei.value)
    s = st.slow_time_series(P, bin_index=2)
    assert "SELECTED_IN_GUARD" in s.guard_flags


# ===================================================================== FIX PASS: R-06 transition samples of the kept window
def test_r06_declared_tau_max_refuses_a_window_with_stage5_transition_samples(r7_iq):
    """The scaled sawtooth (tau = 2 R / c = 2 ms = 16 samples for R = 1 m, c = 1000 m/s): the kept window j = 1 ... 15 holds Stage 5 TRANSITION samples
    (independent oracle: the in_transition flags of the Stage 5 output, as in the cross-boundary test). With tau_max declared the module REFUSES it
    ('t_keep_start_s'); the settled window [KEEP_LO, KEEP_HI) is accepted and the declaration is recorded. Without it the module warns."""
    t = np.arange(NREP * MS) / FS
    r = iqm.mix_iq(s4.simulate(stage4cfg(1.0, 0.0), t), MULT, iqm.IQConfig(), total_output_strict=True)
    tr = np.asarray(r.in_transition).reshape(-1, NREP * MS)[0].reshape(NREP, MS)
    assert np.all(tr[:, 1:16]) and not np.any(tr[:, 17:80])
    tau = 2.0 * 1.0 / C_S
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=1 / FS, t_keep_stop_s=16 / FS, tau_max_s=tau)
    assert ei.value.parameter == "t_keep_start_s" and "transition" in str(ei.value)
    ok = st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, tau_max_s=tau)
    assert ok.provenance["tau_max_s"] == tau and not any("tau_max_s not declared" in w for w in ok.warnings)
    undeclared = st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=1 / FS, t_keep_stop_s=16 / FS)       # accepted, but says so
    assert any("tau_max_s not declared" in w and "NOT checked" in w for w in undeclared.warnings) and undeclared.provenance["tau_max_s"] is None


def test_r06_tau_max_boundary_is_inclusive_and_bad_values_are_refused(r7_iq):
    """A window starting exactly at tau_max (j_lo = 16) passes the tau check (the first settled sample); here it then meets the MASKED sample j = 16, so
    the refusal parameter is 'masked', not 't_keep_start_s' (kills an off-by-one of the comparison). One sample earlier is a transition refusal."""
    tau = 16 / FS
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=tau, t_keep_stop_s=KEEP_HI, tau_max_s=tau)
    assert ei.value.parameter == "masked"
    with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
        st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=15 / FS, t_keep_stop_s=KEEP_HI, tau_max_s=tau)
    assert ei.value.parameter == "t_keep_start_s"
    for bad in (T_REP, 2 * T_REP, -1e-3, math.inf, "x", True):
        with pytest.raises(st.Stage8SlowTimeRefusal) as ei:
            st.build_slow_time_matrix(r7_iq, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, tau_max_s=bad)
        assert ei.value.parameter == "tau_max_s"




def test_r01_guard_is_in_hertz_of_the_resolution_cell_not_of_the_padded_grid():
    """Zero padding (n_fft = 4 K) refines the grid, never the resolution: the Hann guard stays 2 bins of f_s/K = 2 kHz (a line at 1 kHz is inside, at 2 kHz
    outside), exactly as without padding (a guard measured in padded grid steps would shrink to 500 Hz)."""
    P, s = _guard_series([(2, 1.0)], 0.0, True, n_fft=4 * KG)
    assert P.n_fft == 4 * KG and P.guard_bins == 2.0 and s.bin_freq_hz == pytest.approx(2000.0) and s.guard_flags == ()
    P, s = _guard_series([(1, 1.0), (10, 0.8)], 0.0, True, n_fft=4 * KG)
    assert s.bin_freq_hz == pytest.approx(10000.0) and s.guard_flags == ("STRONGER_LINE_IN_GUARD",)
    P, s = _guard_series([(9, 1.0)], 1.5, True, n_fft=4 * KG)
    assert s.bin_freq_hz == pytest.approx(9000.0) and "STRONGER_LINE_IN_GUARD" in s.guard_flags