"""A1c compute layer, scope 7 (IF filters): every number equals the direct fmcwsim call under the identical configuration, the closed forms of NB-C2 (Butterworth / RC magnitude,
group delay, step response, white-noise bandwidth, overshoot), the theory-versus-estimate distinction, the I/Q plane, statuses. SYNTHETIC.

TOLERANCES (derived or EMPIRICAL, stated at each use): equalities with a direct call of the SAME fmcwsim function are exact (bitwise); the closed forms of the filter magnitude are float64
expressions of the log-pole sum (1e-9 dB, the tolerance NB-C2 uses for T6.1-09); the step response is an analytic residue sum (1e-9)."""
import math

import numpy as np
import pytest

from fmcwsim import adc as eadc  # noqa: F401
from fmcwsim import ext_if as ei
from fmcwsim import if_aaf as eaaf
from fmcwsim import if_cascade as ecas
from fmcwsim import if_filter as eflt
from fmcwsim import if_iq as eiq
from test_lab_compute_c_common import (C, CWI, CWR, K, L, SAW, SAWM, SAWR, SFI, TRI, peak_near, preset, rel, run_state, same, scene)

pytestmark = pytest.mark.filterwarnings("ignore")


def _ifs(*fields, base=SAW):
    return scene(base, *fields)


def _chain_of(st):
    """The IF chain built from the raw state fields (an independent construction, not lab_chain.build_if_chain)."""
    f = st.if_chain
    lp = eflt.design(f.lpf_family, f.lpf_order, f.lpf_fc_hz, kind="lowpass", ripple_db=f.lpf_ripple_db if f.lpf_family == "chebyshev1" else None)
    hp = eflt.design(f.hpf_family, f.hpf_order, f.hpf_fc_hz, kind="highpass") if f.hpf_enabled else None
    return ecas.IFChain(hpf=hp, gain_v=f.gain_v, lpf=lp), lp, hp


# ------------------------------------------------------------------------------------------------ plot 1: frequency response
def test_response_equals_the_direct_chain_transfer_bitwise_and_the_b7_arrays():
    st, run = _ifs()
    pd = K.plot_data("s7_response", st, run)
    assert pd.evaluated and pd.x_log and pd.x_unit == "Hz"
    chain, lp, hp = _chain_of(st)
    ch = pd.get("chain total")
    h, mag, ph, gd = ei.chain_transfer_on(chain, ch.x)
    assert same(ch.y, mag) and ch.role == "model"
    b7 = run["B7"]
    assert same(ch.x, b7.arrays["response_freq_hz"]) and same(ch.y, b7.arrays["response_mag_db"])      # the default grid IS the grid of B7
    assert pd.get("low-pass section").y.shape == ch.y.shape and same(pd.get("low-pass section").y, eflt.response(lp, ch.x).mag_db)
    assert ch.x[0] == pytest.approx(max(0.5 * st.record.fs_hz * 1e-4, 1e-3)) and ch.x[-1] == pytest.approx(0.5 * st.record.fs_hz)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_butterworth_and_rc_magnitude_follow_the_closed_form_of_nb_c2(n):
    # |H|^2 = 1 / (1 + (f/fc)^(2n)); 1e-9 dB as in NB-C2 F1.1 / T6.1-09 (log-pole sum in float64)
    fc = 3000.0
    st, run = _ifs(("if_chain.lpf_family", "butterworth"), ("if_chain.lpf_order", n), ("if_chain.lpf_fc_hz", fc))
    pd = K.plot_data("s7_response", st, run, {"s7_response_f_min_hz": 30.0, "s7_response_f_max_hz": 30000.0, "s7_response_points": 101})
    f = pd.get("low-pass section").x
    exact = -10.0 * np.log10(1.0 + (f / fc) ** (2 * n))
    assert np.max(np.abs(pd.get("low-pass section").y - exact)) <= 1e-9
    assert np.max(np.abs(pd.get("chain total").y - exact)) <= 1e-9                      # gain 1, no high-pass: the chain IS the low-pass


def test_rc_family_is_a_first_order_low_pass_and_corner_is_minus_3_dB():
    st, run = _ifs(("if_chain.lpf_family", "rc"), ("if_chain.lpf_order", 1), ("if_chain.lpf_fc_hz", 1500.0))
    pd = K.plot_data("s7_response", st, run, {"s7_response_f_min_hz": 1500.0, "s7_response_f_max_hz": 15000.0, "s7_response_points": 33})
    s = pd.get("chain total")
    assert s.x[0] == 1500.0 and s.y[0] == pytest.approx(-10.0 * math.log10(2.0), abs=1e-9)
    assert np.max(np.abs(s.y + 10.0 * np.log10(1.0 + (s.x / 1500.0) ** 2))) <= 1e-9
    assert pd.derived["lpf_fc_hz"].value == 1500.0 and "-3.01" in pd.derived["lpf_fc_hz"].note


def test_chebyshev_corner_is_the_edge_of_the_ripple_band_not_the_3_dB_point():
    # |H(j wc)|^2 = 1 / (1 + eps^2 T_n^2(1)) = 1 / (1 + eps^2): the magnitude at the corner is exactly -ripple dB for every order
    for n in (2, 3):
        st, run = _ifs(("if_chain.lpf_family", "chebyshev1"), ("if_chain.lpf_order", n), ("if_chain.lpf_ripple_db", 1.0), ("if_chain.lpf_fc_hz", 2000.0))
        pd = K.plot_data("s7_response", st, run, {"s7_response_f_min_hz": 2000.0, "s7_response_f_max_hz": 8000.0, "s7_response_points": 17})
        assert pd.get("chain total").y[0] == pytest.approx(-1.0, abs=1e-9)
        assert "ripple band" in pd.derived["lpf_fc_hz"].note and "NOT the -3 dB point" in pd.derived["lpf_fc_hz"].note


def test_bessel_with_the_magnitude_normalisation_has_its_minus_3_dB_point_at_fc():
    st, run = _ifs(("if_chain.lpf_family", "bessel"), ("if_chain.lpf_order", 4), ("if_chain.lpf_fc_hz", 2000.0))
    pd = K.plot_data("s7_response", st, run, {"s7_response_f_min_hz": 2000.0, "s7_response_f_max_hz": 8000.0, "s7_response_points": 17})
    assert pd.get("chain total").y[0] == pytest.approx(10.0 * math.log10(0.5), abs=1e-6)       # EMPIRICAL 1e-6 dB: the Bessel poles are polished numerically (|d| measured ~1e-12)


def test_cascade_magnitude_adds_in_dB_gain_and_both_sections():
    G = 2.5
    st, run = _ifs(("if_chain.gain_v", G), ("if_chain.hpf_enabled", True), ("if_chain.hpf_family", "butterworth"), ("if_chain.hpf_order", 2), ("if_chain.hpf_fc_hz", 40.0),
                   ("if_chain.lpf_order", 3), ("if_chain.lpf_fc_hz", 1200.0), ("if_chain.output_tolerance_v", 100.0))
    pd = K.plot_data("s7_response", st, run)
    chain, lp, hp = _chain_of(st)
    f = pd.get("chain total").x
    ind = 20.0 * math.log10(G) + eflt.response(hp, f).mag_db + eflt.response(lp, f).mag_db
    assert np.max(np.abs(pd.get("chain total").y - ind)) <= 1e-9                       # H = G H_HP H_LP: dB add
    assert np.array_equal(pd.get("high-pass section").y, eflt.response(hp, f).mag_db)
    names = {v.name for v in pd.vlines}
    assert {"low-pass corner", "high-pass corner", "Nyquist f_s/2"} <= names
    assert pd.derived["gain_db"].value == pytest.approx(20.0 * math.log10(G), abs=1e-12) and pd.derived["hpf_fc_hz"].value == 40.0
    assert pd.derived["dc_blocked"].value is True and pd.derived["dc_gain"].value == pytest.approx(0.0, abs=1e-12)
    hl = [h for h in pd.hlines if h.name.startswith("half power")][0]
    assert hl.y == pytest.approx(20.0 * math.log10(G) + 10.0 * math.log10(0.5))


def test_the_response_grid_is_a_user_option_and_refuses_an_empty_range():
    st, run = _ifs()
    pd = K.plot_data("s7_response", st, run, {"s7_response_f_min_hz": 10.0, "s7_response_f_max_hz": 1000.0, "s7_response_points": 50})
    f = pd.get("chain total").x
    assert f.size == 50 and f[0] == 10.0 and f[-1] == pytest.approx(1000.0) and np.allclose(np.diff(np.log10(f)), np.log10(100.0) / 49)
    bad = K.plot_data("s7_response", st, run, {"s7_response_f_min_hz": 1000.0, "s7_response_f_max_hz": 10.0})
    assert bad.status == "NOT_EVALUATED" and bad.parameter == "options.s7_response_f_min_hz" and not bad.series


def test_theoretical_beats_of_every_target_are_marked_through_the_chain_not_reduced_to_one():
    st, run = _ifs(base=SAWM)
    pd = K.plot_data("s7_response", st, run)
    fb = pd.derived["fb_theory_nominal_hz"]
    assert len(fb.value) == 3 and fb.kind == "ground_truth" and "t1" in fb.note
    # closed form of the project convention: f_b = -2 S R / c - 2 v / lambda (R the mean range of a static / oscillating target, R0 + v t_mid of a constant-velocity one), float64 exact
    S, c, f0 = st.generator.slope_hz_per_s, st.propagation.c_mps, st.generator.f0_hz
    t_mid = st.record.t0_s + 0.5 * st.record.t_obs_s
    for tgt, v in zip(st.targets.enabled, fb.value):
        r = tgt.range_m + (tgt.velocity_mps * t_mid if tgt.motion == "constant_velocity" else 0.0)
        exp = -2.0 * S * r / c - 2.0 * (tgt.velocity_mps if tgt.motion == "constant_velocity" else 0.0) / (c / f0)
        assert v == pytest.approx(exp, rel=1e-12), (tgt.id, v, exp)
        assert v < 0.0                                                                    # the I/Q line of a receding / static target sits at -S tau
    mk = [m for m in pd.markers if m.role == "theory"]
    assert len(mk) == 1 and mk[0].x.size == 3
    chain, _, _ = _chain_of(st)
    assert same(mk[0].y, ei.chain_transfer_on(chain, mk[0].x)[1])                      # the marker height is the analytic |H| at that beat
    assert pd.derived["chain_mag_db_at_fb"].status == "EVALUATED" and len(pd.derived["chain_mag_db_at_fb"].value) == 3
    assert pd.truth_after_estimates


# ------------------------------------------------------------------------------------------------ plot 2: waveform
def test_waveform_series_are_the_b7_arrays_themselves_and_masked_samples_are_never_filled():
    st, run = _ifs()
    b7 = run["B7"]
    pd = K.plot_data("s7_waveform", st, run)
    assert pd.get("input I").y is b7.arrays["input_i_v"] and pd.get("output Q").y is b7.arrays["output_q_v"]
    assert pd.get("input I").x is b7.arrays["t_dense_s"] and pd.panels[0].title == "I channel"
    out = pd.get("output I").y
    assert int(np.count_nonzero(np.isnan(out))) == b7.derived["n_masked"].value > 0     # the NaN of the engine stays NaN
    regs = [r for r in pd.regions if r.name.startswith("masked")]
    assert regs and sum(1 for _ in regs) >= 1
    t = pd.get("output I").x
    for r in regs[:20]:
        sel = (t >= r.x0) & (t <= r.x1)
        assert np.all(np.isnan(out[sel]))


def test_waveform_of_a_real_channel_has_one_panel_and_matches_b7():
    st, run = _ifs(base=SAWR)
    pd = K.plot_data("s7_waveform", st, run)
    assert pd.evaluated and len(pd.panels) == 1 and {s.name for s in pd.series} == {"input", "output"}
    assert pd.get("output").y is run["B7"].arrays["output_v"]


def test_warm_up_regions_mark_the_start_up_transient_of_a_chain_started_from_rest():
    st, run = _ifs(base=CWI)
    pd = K.plot_data("s7_waveform", st, run)
    n_w = run["B7"].derived["n_warm_up"].value
    regs = [r for r in pd.regions if r.name.startswith("start-up")]
    assert bool(regs) == (n_w > 0)


# ------------------------------------------------------------------------------------------------ plot 3: spectrum
def test_spectrum_equals_ext_if_signal_spectra_and_the_analytic_transfer():
    st, run = _ifs()
    pd = K.plot_data("s7_spectrum", st, run, {"s7_spectrum_window": "hann"})
    sig = run["B7"].objects["p"].channels()
    chain = run["B7"].objects["chain"]
    sp = ei.spectra_with_response(sig, chain, window="hann", n_fft=None, normalization="amplitude")
    assert same(pd.get("input").x, sp.spectrum_in.freq_hz) and same(pd.get("input").y, sp.spectrum_in.values) and same(pd.get("output").y, sp.spectrum_out.values)
    assert same(pd.get("analytic |H(f)|").y, sp.transfer_mag_db) and pd.panels[1].y_unit == "dB"
    assert pd.derived["resolution_hz"].value == sp.resolution_hz and "never improves" in pd.derived["resolution_hz"].note
    assert pd.x_unit == "Hz" and pd.get("input").x[0] < 0 < pd.get("input").x[-1]     # an I/Q record: two-sided


def test_spectrum_peak_is_the_theoretical_beat_within_one_resolution_cell_and_the_estimated_line_is_drawn():
    st, run = _ifs()
    pd = K.plot_data("s7_spectrum", st, run, {"s7_spectrum_window": "rectangular"})
    res = pd.derived["resolution_hz"].value
    f = pd.get("output").x
    a = pd.get("output").y
    fb = pd.derived["fb_theory_nominal_hz"].value[0]
    f_peak = f[int(np.argmax(a))]
    S, c, R = st.generator.slope_hz_per_s, st.propagation.c_mps, st.targets.enabled[0].range_m
    assert fb == pytest.approx(-2.0 * S * R / c, rel=1e-12)
    # one resolution cell (one-chirp run) + the swing of the oscillating target's beat 2 S x_r / c (derived): the line of the filtered record sits at the nominal beat
    swing = 2.0 * S * st.targets.enabled[0].osc_amplitude_m / c
    assert abs(f_peak - fb) <= res + swing
    est = [v for v in pd.vlines if v.role == "estimate"]
    assert len(est) == 1 and abs(est[0].x - fb) <= res + swing


def test_spectrum_psd_masked_zero_and_real_channel_variants_are_the_direct_calls():
    from fmcwsim import dsp_spectrum as dsp, dsp_window as dw
    st, run = _ifs()
    pd = K.plot_data("s7_spectrum", st, run, {"s7_spectrum_normalization": "psd"})
    assert pd.series[0].y_unit == "V^2/Hz" and pd.panels[0].y_unit == "V^2/Hz"
    sig = run["B7"].objects["p"].channels()
    sp = ei.signal_spectra(sig, window="hann", normalization="psd")
    assert same(pd.get("output").y, sp.spectrum_out.values)
    # the whole record with the masked samples as the EXPLICIT 0 V placeholder
    pm = K.plot_data("s7_spectrum", st, run, {"s7_spectrum_source": "masked_zero", "s7_spectrum_window": "hann"})
    xout = np.where(np.isfinite(sig.output_z_v), sig.output_z_v, 0.0)
    ref = dsp.amplitude_spectrum(xout, st.record.fs_hz, dw.make_window("hann", xout.size), onesided=False)
    assert same(pm.get("output").y, np.asarray(ref.values)) and any("placeholder" in w for w in pm.warnings)
    pz = K.plot_data("s7_spectrum", st, run, {"s7_spectrum_source": "masked_zero", "s7_spectrum_window": "hann", "s7_spectrum_n_fft": 2 ** 15})
    refz = dsp.amplitude_spectrum(xout, st.record.fs_hz, dw.make_window("hann", xout.size), n_fft=2 ** 15, onesided=False)
    assert pz.get("output").x.size == 2 ** 15 and same(pz.get("output").y, np.asarray(refz.values)) and same(pz.get("input").x, np.asarray(refz.freq_hz))
    assert pm.get("output").x.size == st.record.n_samples > pd.get("output").x.size
    # a real channel: one-sided spectra
    str_, runr = _ifs(base=SAWR)
    pr = K.plot_data("s7_spectrum", str_, runr)
    assert pr.get("input").x[0] >= 0.0 and pr.evaluated


def test_zero_padding_changes_the_grid_not_the_resolution():
    st, run = _ifs(base=CWI)
    a = K.plot_data("s7_spectrum", st, run, {"s7_spectrum_window": "hann"})
    b = K.plot_data("s7_spectrum", st, run, {"s7_spectrum_window": "hann", "s7_spectrum_n_fft": 4 * a.get("input").x.size})
    assert b.get("input").x.size == 4 * a.get("input").x.size
    assert a.derived["resolution_hz"].value == pytest.approx(b.derived["resolution_hz"].value, rel=0, abs=0)       # f_s / N is a property of the data


# ------------------------------------------------------------------------------------------------ plot 4: beat, plot 5: spectrogram
def test_beat_plot_separates_theory_from_the_estimate_and_compares_after_the_estimate():
    st, run = _ifs()
    pd = K.plot_data("s7_beat", st, run)
    th = [s for s in pd.series if s.role == "theory"]
    est = [s for s in pd.series if s.role == "estimate"]
    assert len(th) == 1 and len(est) == 2 and pd.truth_after_estimates
    b7 = run["B7"]
    assert th[0].y is b7.truth["theory_beat_hz"][0] or same(th[0].y, b7.truth["theory_beat_hz"][0])
    assert pd.derived["beat_estimate_hz"].kind == "estimate" and pd.derived["beat_theory_window_mean_hz"].kind == "ground_truth"
    assert abs(pd.derived["beat_difference_bins"].value[0]) <= 1.0                     # NB-C2 / E6 criterion: the estimate is within one resolution bin of the window-mean theory
    ridge = pd.get("estimated ridge (strongest line)")
    ok = np.isfinite(ridge.y)
    cell = pd.derived["stft_resolution_hz"].value
    f_true = pd.derived["fb_theory_nominal_hz"].value[0]
    swing = 2.0 * st.generator.slope_hz_per_s * st.targets.enabled[0].osc_amplitude_m / st.propagation.c_mps
    assert abs(np.median(ridge.y[ok]) - f_true) <= cell + swing                        # the median ridge is the nominal beat within one STFT cell + the swing 2 S x_r / c of the oscillating target (derived)
    avg = pd.get("estimated beat (single-tone fit)")                                    # one target: the fit of the one tone (fix pass sci-A1c-F5: no longer called a 'window average')
    assert avg.x.size == 2 and avg.y[0] == avg.y[1] == pytest.approx(b7.derived["beat_estimate_hz"].value)
    # the SETTLED nominal beat (median of the theory over the estimate window, independent numpy) and its difference in bins: the unweighted window mean includes the retrace samples
    w0, w1 = pd.derived["beat_estimate_window_s"].value
    t = b7.arrays["t_dense_s"]
    row = np.atleast_2d(b7.truth["theory_beat_hz"])[0]
    m = (t >= w0) & (t <= w1)
    settled = float(np.median(row[m & np.isfinite(row)]))
    assert pd.derived["beat_theory_settled_hz"].value[0] == settled and pd.derived["beat_theory_settled_hz"].kind == "ground_truth"
    res = pd.derived["beat_resolution_hz"].value
    assert pd.derived["beat_difference_settled_bins"].value[0] == pytest.approx((pd.derived["beat_estimate_hz"].value - settled) / res, rel=1e-12)
    unweighted = float(np.mean(row[m & np.isfinite(row)]))
    assert unweighted == pytest.approx(pd.derived["beat_theory_window_mean_hz"].value[0], rel=1e-9)         # the engine row is that mean (the transition samples pull it away from the settled beat)
    assert abs(pd.derived["beat_difference_settled_bins"].value[0]) < abs(pd.derived["beat_difference_bins"].value[0]) and abs(pd.derived["beat_difference_settled_bins"].value[0]) <= 0.2   # EMPIRICAL: 0.10 vs 0.54 bin on this scene
    swing = 2.0 * st.generator.slope_hz_per_s * st.targets.enabled[0].osc_amplitude_m / st.propagation.c_mps
    fd = 2.0 * 2.0 * math.pi * st.targets.enabled[0].osc_frequency_hz * st.targets.enabled[0].osc_amplitude_m / (st.propagation.c_mps / st.generator.f0_hz)       # |f_D|max at the sweep start (the longest wavelength: the smallest bound; the margin of the swing term covers the rest)
    assert abs(settled - f_true) <= swing + fd                                         # the settled value is the nominal beat within the instantaneous swing of the oscillation (derived bound)


def test_beat_ridge_is_the_direct_track_ridge_of_the_filled_output():
    from fmcwsim import dsp_record as dr, dsp_tf as tf
    st, run = _ifs()
    sig = run["B7"].objects["p"].channels()
    fs = st.record.fs_hz
    x = np.where(np.isfinite(sig.output_z_v), sig.output_z_v, 0.0)
    rec = dr.from_arrays(x, fs, float(sig.t_s[0]), t_s=sig.t_s)
    n = x.size
    seg = K._s7_default_segment(st, n)
    r = tf.track_ridge(rec, segment_length=seg, hop=max(1, seg // 2), window="hann", n_fft=None)
    pd = K.plot_data("s7_beat", st, run)
    s = pd.get("estimated ridge (strongest line)")
    ok = np.array([q == "EVALUATED" for q in r.status])
    assert same(s.x, r.time_s) and same(s.y, np.where(ok, r.freq_hz, np.nan))
    pd2 = K.plot_data("s7_beat", st, run, {"s7_stft_segment": 64, "s7_stft_hop": 16, "s7_stft_window": "blackman"})
    r2 = tf.track_ridge(rec, segment_length=64, hop=16, window="blackman", n_fft=None)
    assert same(pd2.get("estimated ridge (strongest line)").x, r2.time_s)
    assert pd2.derived["stft_segment_length"].value == 64 and pd2.derived["stft_hop"].value == 16


def test_default_stft_segment_is_four_repetitions_of_a_repeating_waveform_and_a_sixteenth_of_a_cw_record():
    st, run = _ifs()
    pd = K.plot_data("s7_beat", st, run)
    assert round(st.generator.t_rep_s * st.record.fs_hz) == 98                         # 12.25 ms x 8 kHz
    assert pd.derived["stft_segment_length"].value == 4 * 98 == 392 and pd.derived["stft_hop"].value == 196
    assert pd.derived["stft_resolution_hz"].value == pytest.approx(st.record.fs_hz / 392, rel=1e-12)       # the frequency cell of one segment: f_s / L
    stc, runc = _ifs(base=CWI)
    pc = K.plot_data("s7_beat", stc, runc)
    assert pc.derived["stft_segment_length"].value == 1000 // 16 == 62 and pc.derived["stft_hop"].value == 31        # no repetition: a sixteenth of the record
    user = K.plot_data("s7_beat", st, run, {"s7_stft_segment": 100})
    assert user.derived["stft_segment_length"].value == 100 and user.derived["stft_hop"].value == 50                 # a user value is never replaced


def test_multicomponent_scene_has_one_theory_line_per_target_but_one_ridge():
    st, run = _ifs(base=SAWM)
    pd = K.plot_data("s7_beat", st, run)
    th = [s for s in pd.series if s.role == "theory"]
    assert len(th) == 3 and [s.name for s in th] == ["theory beat t1", "theory beat t2", "theory beat t3"]
    assert len([s for s in pd.series if s.name.startswith("estimated ridge")]) == 1                # one line per segment: said so in the note
    assert "ONE line per segment" in pd.get("estimated ridge (strongest line)").note
    fb = pd.derived["fb_theory_nominal_hz"].value
    assert fb[0] < fb[1] < fb[2] or len(set(fb)) == 3


def test_real_channel_theory_is_drawn_as_magnitude_because_the_sign_is_not_observable():
    st, run = _ifs(base=SAWR)
    pd = K.plot_data("s7_beat", st, run)
    th = [s for s in pd.series if s.role == "theory"][0]
    assert np.nanmin(th.y) >= 0.0
    st2, run2 = _ifs()
    th2 = [s for s in K.plot_data("s7_beat", st2, run2).series if s.role == "theory"][0]
    assert np.nanmin(th2.y) < 0.0                                                      # I/Q: the signed beat -S tau + f_D


def test_spectrogram_is_the_direct_stft_amplitude_with_the_ridge_and_theory_on_top():
    from fmcwsim import dsp_record as dr, dsp_tf as tf
    st, run = _ifs()
    sig = run["B7"].objects["p"].channels()
    x = np.where(np.isfinite(sig.output_z_v), sig.output_z_v, 0.0)
    rec = dr.from_arrays(x, st.record.fs_hz, float(sig.t_s[0]), t_s=sig.t_s)
    n = x.size
    seg = K._s7_default_segment(st, n)
    S = tf.stft(rec, segment_length=seg, hop=max(1, seg // 2), window="hann", n_fft=None)
    pd = K.plot_data("s7_spectrogram", st, run)
    im = pd.images[0]
    assert im.z.shape == (S.freq_hz.size, S.time_s.size) and same(im.z, np.asarray(S.values).T) and same(im.x, S.time_s) and same(im.y, S.freq_hz)
    assert im.z_unit == "V" and im.x_unit == "s" and im.y_unit == "Hz"
    assert pd.derived["stft_resolution_hz"].value == S.resolution_hz and pd.derived["stft_grid_spacing_hz"].value == S.grid_spacing_hz
    assert "zero padding and overlap change the grid, not the cell" in pd.derived["stft_resolution_hz"].note                 # (was '... or True': a vacuous assertion removed in the fix pass)
    assert pd.derived["stft_segment_s"].value == pytest.approx(seg / st.record.fs_hz)
    assert {s.role for s in pd.series} == {"estimate", "theory"}
    # the strongest cell of the spectrogram is on the theoretical beat to within one frequency cell
    k = np.unravel_index(int(np.argmax(im.z)), im.z.shape)
    f_true = pd.derived["fb_theory_nominal_hz"].value[0]
    swing = 2.0 * st.generator.slope_hz_per_s * st.targets.enabled[0].osc_amplitude_m / st.propagation.c_mps
    assert abs(im.y[k[0]] - f_true) <= S.resolution_hz + swing
    pin = K.plot_data("s7_spectrogram", st, run, {"s7_spectrogram_source": "input"})
    assert pin.images[0].name.endswith("input") and not same(pin.images[0].z, im.z)


def test_zero_padding_of_the_spectrogram_leaves_the_frequency_cell_unchanged():
    st, run = _ifs()
    a = K.plot_data("s7_spectrogram", st, run, {"s7_stft_segment": 128, "s7_stft_hop": 64})
    b = K.plot_data("s7_spectrogram", st, run, {"s7_stft_segment": 128, "s7_stft_hop": 64, "s7_stft_n_fft": 512})
    assert a.derived["stft_resolution_hz"].value == b.derived["stft_resolution_hz"].value
    assert b.derived["stft_grid_spacing_hz"].value == pytest.approx(a.derived["stft_grid_spacing_hz"].value * a.images[0].y.size / b.images[0].y.size)
    assert b.images[0].y.size > a.images[0].y.size


# ------------------------------------------------------------------------------------------------ plot 6: I/Q plane
def test_iq_plane_series_are_the_complex_arrays_of_b7_and_the_panel_is_equal_axis():
    st, run = _ifs()
    pd = K.plot_data("s7_iq", st, run)
    b7 = run["B7"]
    assert pd.panels[0].equal_axis and all(s.style == "plane" and s.is_complex for s in pd.series)
    zin, zout = pd.series
    assert np.array_equal(zin.y, b7.arrays["input_i_v"] + 1j * b7.arrays["input_q_v"], equal_nan=True) and same(zout.y, b7.arrays["output_z_v"])
    assert zin.x is b7.arrays["t_dense_s"]
    # a beat tone is a circle: the unmasked input samples lie at nearly constant |z|
    ok = np.isfinite(zout.y)
    assert np.nanstd(np.abs(zout.y[ok])) < np.nanmean(np.abs(zout.y[ok]))


def test_iq_plane_of_a_real_channel_is_not_applicable():
    st, run = _ifs(base=SAWR)
    pd = K.plot_data("s7_iq", st, run)
    assert pd.status == "NOT_APPLICABLE" and pd.parameter == "mixer.architecture" and not pd.series


# ------------------------------------------------------------------------------------------------ phase / delay / impulse / step
def test_phase_and_group_delay_of_a_first_order_low_pass_follow_the_closed_forms():
    fc = 2000.0
    st, run = _ifs(("if_chain.lpf_family", "butterworth"), ("if_chain.lpf_order", 1), ("if_chain.lpf_fc_hz", fc))
    pd = K.plot_data("s7_phase_delay", st, run)
    f = pd.get("chain total phase").x
    assert np.max(np.abs(pd.get("chain total phase").y + np.arctan(f / fc))) <= 1e-9
    wc = 2.0 * math.pi * fc
    assert np.max(np.abs(pd.get("chain total group delay").y - (1.0 / wc) / (1.0 + (f / fc) ** 2))) <= 1e-12 * (1.0 / wc) + 1e-15
    chain, lp, _ = _chain_of(st)
    h, mag, ph, gd = ei.chain_transfer_on(chain, f)
    assert same(pd.get("chain total phase").y, ph) and same(pd.get("chain total group delay").y, gd)
    assert same(pd.get("low-pass phase").y, eflt.response(lp, f).phase_rad)
    assert pd.derived["centroid_s"].value == pytest.approx(1.0 / wc, rel=1e-9)                      # tau_g(0) w_c = 1 (NB-C2 F1.2)


def test_rc_step_response_is_one_minus_exp_and_impulse_is_the_exponential():
    fc = 1000.0
    st, run = _ifs(("if_chain.lpf_family", "butterworth"), ("if_chain.lpf_order", 1), ("if_chain.lpf_fc_hz", fc))
    pd = K.plot_data("s7_impulse_step", st, run)
    wc = 2.0 * math.pi * fc
    s = pd.get("step response of the chain")
    t = s.x
    assert np.max(np.abs(s.y - (1.0 - np.exp(-wc * t)))) <= 1e-9                       # NB-C2 F1.3: s(t) = 1 - exp(-t / RC)
    h = pd.get("impulse response (strictly proper part)")
    assert np.max(np.abs(h.y - wc * np.exp(-wc * t))) <= 1e-9 * wc
    assert pd.derived["dirac_weight"].value == 0.0 and pd.derived["dc_gain"].value == pytest.approx(1.0)
    assert same(s.y, run["B7"].arrays["step_response"]) and same(t, run["B7"].arrays["response_t_s"])
    assert pd.get("step response of the low-pass section").y.shape == t.shape
    assert [v.name for v in pd.vlines] == ["1 % settling of the low-pass"]
    assert pd.vlines[0].x == pytest.approx(math.log(100.0) / wc, rel=1e-6)           # the 1 % settling of a first-order low-pass: ln(100) RC


def test_second_order_butterworth_overshoot_noise_bandwidth_and_settling_closed_forms():
    fc = 3000.0
    st, run = _ifs()                                                                   # Butterworth 2
    d = K.derived_quantities("S7", st, run)
    assert d["overshoot_lpf"].value == pytest.approx(math.exp(-math.pi), abs=1e-8)     # zeta = 1/sqrt(2): exp(-pi zeta / sqrt(1 - zeta^2)) = exp(-pi)
    n = 2
    assert d["noise_bandwidth_lpf_hz"].value == pytest.approx(fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n)), rel=1e-10)     # NB-C2 F1.4 closed form
    lp = eflt.design("butterworth", 2, fc)
    assert d["settling_1pct_lpf_s"].value == eflt.settling(lp).t_s_1pct_s and d["settling_2pct_lpf_s"].value == eflt.settling(lp).t_s_2pct_s
    assert d["settling_1pct_lpf_s"].value > d["settling_2pct_lpf_s"].value > 0.0


def test_impulse_step_time_span_option_and_hpf_dirac():
    st, run = _ifs(("if_chain.hpf_enabled", True), ("if_chain.hpf_order", 1), ("if_chain.hpf_fc_hz", 100.0))
    pd = K.plot_data("s7_impulse_step", st, run, {"s7_time_end_s": 0.01, "s7_time_points": 40})
    t = pd.get("step response of the chain").x
    assert t.size == 40 and t[-1] == pytest.approx(0.01)
    chain, lp, hp = _chain_of(st)
    tr = C.if_time_responses(chain, t)
    assert same(pd.get("step response of the chain").y, tr["step"]) and pd.derived["dirac_weight"].value == tr["dirac_weight"]
    assert pd.derived["dc_gain"].value == pytest.approx(0.0, abs=1e-12)               # AC coupled: the static line is removed
    assert pd.derived["settling_1pct_hpf_s"].value == eflt.settling(hp).t_s_1pct_s


# ------------------------------------------------------------------------------------------------ derived quantities
def test_alias_frequency_nyquist_and_attenuation_use_the_accepted_functions():
    st, run = _ifs()
    d = K.derived_quantities("S7", st, run)
    fs = st.record.fs_hz
    assert d["nyquist_hz"].value == fs / 2
    fb = d["fb_theory_nominal_hz"].value
    assert d["alias_of_fb_hz"].value[0] == eaaf.alias_frequency(abs(fb[0]), fs).alias_hz == abs(fb[0])       # |f_b| < f_s / 2: no folding
    chain, lp, _ = _chain_of(st)
    assert d["chain_mag_db_at_nyquist"].value == ei.chain_transfer_on(chain, np.array([fs / 2]))[1][0]
    assert d["lpf_mag_db_at_fb_max"].value == eflt.response(lp, [max(abs(v) for v in fb)]).mag_db[0]
    gd = d["chain_group_delay_at_fb_s"].value[0]
    assert gd == ei.chain_transfer_on(chain, np.array([abs(fb[0])]))[3][0] > 0.0
    assert "cannot anti-alias" in d["analog_if_role"].value                            # oversample 1: the chain acts on samples already at the ADC rate
    assert "AFTER the sampler" in d["digital_filtering_role"].value and d["analog_if_role"].status == "MODEL"


def test_alias_of_a_beat_above_nyquist_folds_and_the_dense_grid_changes_the_role():
    # a sampling rate below twice the beat: f_s = 1200 Hz < 2 x 720 Hz folds the line (|f - f_s round(f / f_s)|)
    st, run = _ifs(("record.fs_hz", 1200.0), ("record.n_samples", 4800), ("if_chain.output_tolerance_v", 100.0))
    d = K.derived_quantities("S7", st, run)
    fb = d["fb_theory_nominal_hz"].value[0]
    fa = abs(fb)
    assert d["alias_of_fb_hz"].value[0] == pytest.approx(abs(fa - 1200.0 * round(fa / 1200.0)), abs=1e-9) and d["alias_of_fb_hz"].value[0] < fa
    st4, run4 = _ifs(("record.fs_hz", 1200.0), ("record.n_samples", 4800), ("record.oversample", 8), ("if_chain.output_tolerance_v", 100.0))
    d4 = K.derived_quantities("S7", st4, run4)
    assert "before the sampler" in d4["analog_if_role"].value


def test_hpf_attenuation_at_the_mechanical_frequency_is_reported_and_f_m_is_not_a_doppler():
    st, run = _ifs(("if_chain.hpf_enabled", True), ("if_chain.hpf_fc_hz", 4.0), ("if_chain.hpf_order", 1), ("if_chain.output_tolerance_v", 100.0))
    d = K.derived_quantities("S7", st, run)
    hp = eflt.design("butterworth", 1, 4.0, kind="highpass")
    assert d["hpf_mag_db_at_fm"].value == eflt.response(hp, [2.0]).mag_db[0] < -3.0   # f_m = 2 Hz is below the corner: attenuated
    assert "MECHANICAL" in d["hpf_mag_db_at_fm"].note and "not a Doppler" in d["hpf_mag_db_at_fm"].note


def test_cw_scene_theory_is_the_doppler_and_no_ramp_beat_estimate_is_claimed():
    st, run = _ifs(base=CWI)
    d = K.derived_quantities("S7", st, run)
    assert d["beat_estimate_status"].status == "NOT_EVALUATED" and "sawtooth / triangle" in d["beat_estimate_status"].value
    pd = K.plot_data("s7_beat", st, run)
    assert pd.evaluated and [s.role for s in pd.series].count("theory") == 1


def test_sfcw_beat_plot_and_triangle_run():
    for base in (SFI, TRI):
        st, run = _ifs(base=base)
        for pid in K.PLOT_IDS["S7"]:
            assert K.plot_data(pid, st, run).status == "EVALUATED", (base, pid)


def test_noise_view_filters_the_e4_realization_and_the_default_view_says_it_is_optimistic():
    st = preset(CWI, ("mixer.noise_mode", "envelope"), ("mixer.noise_additive_density_v2_hz", 1e-9), ("mixer.noise_additive_band_hz", 10.0))
    run = run_state(st)
    assert run["B7"].status == "EVALUATED"
    sig = K.plot_data("s7_waveform", st, run)
    noisy = K.plot_data("s7_waveform", st, run, {"s7_noise": "with_noise"})
    assert sig.evaluated and noisy.evaluated and any("leaves OUT" in n and "OPTIMISTIC" in n for n in sig.notes) and any("NOT_CERTIFIED" in n for n in noisy.notes)
    a, b = noisy.get("output I"), sig.get("output I")
    assert a.kind == "realization" and b.kind == "deterministic_value" and noisy.derived["noise_included"].value is True and sig.derived["noise_included"].value is False
    ok = np.isfinite(a.y) & np.isfinite(b.y)
    rms = float(np.std((a.y - b.y)[ok]))
    model = math.sqrt(1.0e-9 * eflt.noise_bandwidth(eflt.design("butterworth", 2, 1.0)).one_sided_hz)       # sqrt(N0 B_n): the white noise density times the noise bandwidth of the filter
    assert 0.5 * model <= rms <= 1.5 * model                                              # about 55 independent samples (2 B_n T_obs): the rms is known to +-10 %; 5 sigma band (measured 0.87)
    for pid in ("s7_spectrum", "s7_beat", "s7_spectrogram", "s7_iq"):
        assert K.plot_data(pid, st, run, {"s7_noise": "with_noise"}).evaluated, pid


def test_noise_view_needs_a_noise_realization_and_says_so():
    st, run = _ifs()
    pd = K.plot_data("s7_waveform", st, run, {"s7_noise": "with_noise"})
    assert pd.status == "NOT_EVALUATED" and pd.parameter == "options.s7_noise" and "noise realization" in pd.reason
    assert K.plot_data("s7_waveform", st, run).evaluated and not any("OPTIMISTIC" in n for n in K.plot_data("s7_waveform", st, run).notes)


def test_refused_filter_design_is_reported_with_the_engines_named_parameter_and_no_plot():
    # an RC filter is first order only: if_filter.design refuses by the named parameter 'order'; nothing is drawn, nothing downstream is evaluated
    st, run = _ifs(("if_chain.lpf_family", "rc"), ("if_chain.lpf_order", 2))
    assert run["B7"].status == "REFUSED"
    for pid in K.PLOT_IDS["S7"]:
        pd = K.plot_data(pid, st, run)
        assert pd.status == "REFUSED" and pd.parameter == "order" and not pd.series and not pd.images and "RC filter is first order" in pd.reason, pid
    assert K.plot_data("s8_sampling", st, run).status == "NOT_EVALUATED"
    assert "if_chain.lpf_order" in L.validate(st).disabled_controls() or "if_chain.lpf_family" in L.validate(st).disabled_controls()
    # the engine refuses an oscillating target on a swept waveform through the chain without the PB1 opt-in (named parameter 'waveform')
    st2, run2 = _ifs(("if_chain.oscillating_swept", "refuse"))
    pd2 = K.plot_data("s7_waveform", st2, run2)
    assert pd2.status == "REFUSED" and pd2.parameter == "waveform" and "R-OSC-SWEPT-IF" in pd2.reason

# ------------------------------------------------------------------------------------------------ isolated mode
def test_isolated_mode_shows_the_users_filter_on_the_canonical_upstream():
    st1 = L.set_field(preset(SAW), "mode", "isolated")
    st2 = L.set_field(st1, "generator.bandwidth_hz", 3000.0)                           # a block UPSTREAM of the IF chain changes ...
    r1 = C.ChainRunner().run(st1, "B9", explicit=True)
    r2 = C.ChainRunner().run(st2, "B9", explicit=True)
    a = K.plot_data("s7_response", st1, r1)
    b = K.plot_data("s7_response", st2, r2)
    assert a.evaluated and b.evaluated and a.mode == "isolated" and same(a.get("chain total").y, b.get("chain total").y)
    assert same(a.get("chain total").y, run_state(preset(SAW))["B7"].arrays["response_mag_db"])
    assert "CANONICAL" in r1["B7"].standard_upstream
    # ... and the filter parameter changes the isolated plot
    st3 = L.set_field(st1, "if_chain.lpf_fc_hz", 2000.0)
    r3 = C.ChainRunner().run(st3, "B9", explicit=True)
    assert not same(K.plot_data("s7_response", st3, r3).get("chain total").y, a.get("chain total").y)
    assert K.plot_data("s7_response", st1, r1).state_hash == L.block_hash(st1, "B7")


def test_integrated_mode_theory_follows_the_upstream_blocks():
    st1, run1 = _ifs()
    st2, run2 = _ifs(("generator.bandwidth_hz", 3000.0), ("dsp.route", "none"))
    f1 = K.derived_quantities("S7", st1, run1)["fb_theory_nominal_hz"].value[0]
    f2 = K.derived_quantities("S7", st2, run2)["fb_theory_nominal_hz"].value[0]
    assert abs(f2 / f1 - 3000.0 / 4000.0) < 0.01                                       # f_b = -2 S R / c with S = B / T_c
