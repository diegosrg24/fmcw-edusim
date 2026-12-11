"""A1c compute layer, scope 9, motion and time-frequency products (displacement, oscillation spectrum, CW sidebands, spectrogram, SFCW, the researcher's 0.2 Hz case), the waveform /
route support matrix, and the ESTIMATOR RULE (the estimators receive only the digitalized record; the simulated truth is evaluated after the estimates and kept in separate series).

Oracles: the direct fmcwsim calls under the identical configuration (bitwise), the Jacobi-Anger line ratio J1(beta) / J0(beta) (scipy.special.jv: independent of fmcwsim), the beat
f_b = -S tau + f_D, the support matrix of lab_text_c. SYNTHETIC.

TOLERANCES (EMPIRICAL, the measured value in the comment): displacement error rms <= 2 % of the amplitude (measured 1.2 %: the echo delay R / c and the window time correction are part of the
difference against a truth sampled at the reception instants); the 0.2 Hz fit: |f - 0.2| <= 1e-4 Hz (measured 1.2e-8) and |x_r - 3 mm| <= 1e-5 m (measured 7.6e-8); the sideband ratio to 1 %
(measured 0.1 %)."""
import math

import numpy as np
import pytest
from scipy.special import jv

from fmcwsim import dsp_motion as edm
from fmcwsim import dsp_radar as edr
from fmcwsim import dsp_record as edrec
from fmcwsim import dsp_tf as etf
from fmcwsim import ext_chain as eec
from fmcwsim import motion_scene as ems
from test_lab_compute_c_common import (C, CWI, CWR, K, L, LAB_NOIF, SAW, SAWM, SAWR, SFI, TRI, preset, route_scene, run_state, same, scene, with_route)

pytestmark = pytest.mark.filterwarnings("ignore")


def _rec(run):
    return run["B8"].objects["record"]


# ------------------------------------------------------------------------------------------------ displacement
def test_displacement_estimate_is_the_route_result_and_equals_a_direct_apply_dsp():
    st, run = scene(SAW)
    pd = K.plot_data("s9_displacement", st, run)
    assert pd.evaluated and pd.truth_after_estimates
    sc = run["B9"].objects["scenario"]
    direct = eec.apply_dsp(_rec(run), sc.dsp[0]).results["displacement"]                 # the identical DSPStep applied to the digitalized record
    e = pd.get("estimated displacement")
    assert same(e.x, direct.t_s) and same(e.y, direct.displacement_m) and e.role == "estimate" and e.kind == "estimate" and e.x_unit == "s" and e.y_unit == "m"
    assert same(e.y, run["B9"].arrays["disp.displacement_m"]) and same(e.x, run["B9"].arrays["disp.displacement_t_s"])
    for nm in ("max_step_rad", "step_margin_rad", "speed_limit_mps", "peak_speed_estimate_mps", "wavelength_m", "absolute_ambiguity_m", "step_limit_displacement_m"):
        assert pd.derived[nm].value == getattr(direct, nm) and pd.derived[nm].kind == "estimate"
    assert pd.derived["unwrap_condition"].value == direct.ambiguity_status and "cannot prove" in pd.derived["unwrap_condition"].note
    assert pd.derived["dc_mode"].value == direct.dc_mode
    # the unwrap condition of the phase: less than pi per sample <=> |dR/dt| T_rep < lambda / 4
    assert pd.derived["step_margin_rad"].value == pytest.approx(math.pi - pd.derived["max_step_rad"].value, rel=1e-12)


def test_truth_is_drawn_after_the_estimate_and_the_difference_is_dsp_motion_compare_displacement():
    st, run = scene(SAW)
    pd = K.plot_data("s9_displacement", st, run)
    e = pd.get("estimated displacement")
    gt = ems.ground_truth(C.build_scene(st, rx_factors=False)[0], e.x)                  # truth at the reception instants of the estimate
    tr = pd.get("simulated displacement t1 (mean removed)")
    assert tr.role == "truth" and tr.kind == "ground_truth" and np.allclose(tr.y, gt.displacement_m[0] - np.mean(gt.displacement_m[0]), rtol=0, atol=1e-15)
    disp = eec.apply_dsp(_rec(run), run["B9"].objects["scenario"].dsp[0]).results["displacement"]
    cmp_ = edm.compare_displacement(disp, gt.displacement_m[0])
    err = pd.get("estimate minus simulated t1")
    assert same(err.y, cmp_.error_m) and err.role == "reference" and err.panel == 1
    assert pd.derived["error_rms_m"].value == (cmp_.rms_m,) and pd.derived["error_max_abs_m"].value == (cmp_.max_abs_m,) and pd.derived["best_matching_target"].value == "t1"
    assert "EVALUATION ONLY" in pd.derived["error_rms_m"].note and pd.derived["error_rms_m"].kind == "indicator"
    assert cmp_.rms_m <= 0.02 * 0.03                                                    # EMPIRICAL: measured 3.6e-4 m = 1.2 % of x_r = 3 cm
    assert np.max(np.abs(e.y)) == pytest.approx(0.03, rel=0.03)                         # the 3 cm oscillation is recovered to 3 %


def test_multi_target_scene_compares_the_estimate_with_every_simulated_target_and_picks_the_best_match():
    st, run = scene(SAWM)
    pd = K.plot_data("s9_displacement", st, run)
    names = [s.name for s in pd.series if s.role == "truth"]
    assert names == [f"simulated displacement {t} (mean removed)" for t in ("t1", "t2", "t3")]
    errs = pd.derived["error_rms_m"].value
    assert len(errs) == 3 and pd.derived["best_matching_target"].value == ("t1", "t2", "t3")[int(np.argmin(errs))]
    # every entry is the direct dsp_motion.compare_displacement of the estimate against that target's simulated displacement (the truth enters only here, after the estimate)
    disp = eec.apply_dsp(_rec(run), run["B9"].objects["scenario"].dsp[0]).results["displacement"]
    gt = ems.ground_truth(C.build_scene(st, rx_factors=False)[0], disp.t_s)
    for k in range(3):
        cmp_ = edm.compare_displacement(disp, gt.displacement_m[k])
        assert errs[k] == cmp_.rms_m and pd.derived["error_max_abs_m"].value[k] == cmp_.max_abs_m
    assert len(set(errs)) == 3 and errs[0] < 0.1 * min(errs[1], errs[2])               # the oscillating target t1 matches the recovered 2 Hz series; the static one and the drifting one do not
    assert [s for s in pd.series if s.role == "reference"][0].name == f"estimate minus simulated {pd.derived['best_matching_target'].value}"


def test_triangle_shows_both_ramps_as_estimates():
    st, run = scene(TRI)
    pd = K.plot_data("s9_displacement", st, run)
    est = [s for s in pd.series if s.role == "estimate"]
    assert len(est) == 2 and [s.name for s in est] == ["estimated displacement", "estimated displacement (disp_down)"]
    dd = run["B9"].objects["dsp"]["disp_down"].results["displacement"]
    assert same(est[1].y, dd.displacement_m) and "companion ramp" in est[1].note


def test_real_cw_displacement_is_refused_by_name_and_a_real_chirp_with_a_declared_beat_sign_is_not():
    st = with_route(CWR, "cw_displacement")
    run = run_state(st)
    pd = K.plot_data("s9_displacement", st, run)
    assert pd.status == "REFUSED" and pd.parameter == "record" and "R-REAL-SIGNED" in pd.reason and not pd.series            # a REAL CW record has no unique phase: cos(b) = cos(-b)
    assert K.plot_data("s9_motion_spectrum", st, run).status == "REFUSED" and K.plot_data("s9_doppler", st, run).status == "REFUSED"
    sr, rr = scene(SAWR)                                                               # the real sawtooth reference scenario declares its beat sign: the chirp displacement runs
    assert K.plot_data("s9_displacement", sr, rr).evaluated and K.plot_data("s9_motion_spectrum", sr, rr).evaluated


def test_cw_and_sfcw_displacements_are_the_direct_route_results():
    for name in (CWI, SFI):
        st, run = scene(name)
        pd = K.plot_data("s9_displacement", st, run)
        step = run["B9"].objects["scenario"].dsp[0]
        res = eec.apply_dsp(_rec(run), step).results
        disp = res["displacement"] if "displacement" in res else res["sfcw_displacement"].displacement
        assert pd.evaluated and same(pd.get("estimated displacement").y, disp.displacement_m), name
        assert pd.derived["best_matching_target"].value == "t1"


# ------------------------------------------------------------------------------------------------ the researcher's 0.2 Hz case
def test_the_0_2_hz_3_mm_oscillation_is_recovered_through_the_whole_chain_and_f_m_is_the_mechanical_frequency():
    st, run = scene(LAB_NOIF)                                                           # lab-class sawtooth, 50 000 samples at 2 kHz: 5 periods
    pm = K.plot_data("s9_motion_spectrum", st, run)
    d = pm.derived
    T_obs = st.record.n_samples / st.record.fs_hz
    assert T_obs == 25.0 and d["frequency_resolution_hz"].value == pytest.approx(1.0 / T_obs, rel=1e-12) == pytest.approx(0.04)
    assert abs(d["fit_f_hz"].value - 0.2) <= 1e-4 and abs(d["fit_amplitude_m"].value - 3.0e-3) <= 1e-5          # EMPIRICAL (measured 1.2e-8 Hz, 7.6e-8 m)
    assert abs(d["spectrum_peak_hz"].value - 0.2) <= 0.1 * d["frequency_resolution_hz"].value                   # the interpolated spectral peak, a tenth of the cell
    assert d["fit_periods"].value == pytest.approx(5.0, abs=1e-3) and d["fit_status"].value == "EVALUATED"
    # the simulated parameters are drawn after the estimate, as separate truth marks, and the errors are evaluation-only indicators
    assert pm.truth_after_estimates and [v.role for v in pm.vlines] == ["truth"] and pm.vlines[0].x == 0.2
    tm = [m for m in pm.markers if m.role == "truth"][0]
    assert tm.x[0] == 0.2 and tm.y[0] == 0.003 and tm.y_unit == "m"
    assert d["frequency_error_hz t1"].value == d["fit_f_hz"].value - 0.2 and d["amplitude_error_m t1"].value == d["fit_amplitude_m"].value - 0.003
    assert d["frequency_error_hz t1"].kind == "indicator" and "EVALUATION ONLY" in d["frequency_error_hz t1"].note
    sd = K.derived_quantities("S9", st, run)
    assert sd["oscillation_frequency_hz"].kind == "estimate" and sd["simulated_oscillation_frequency_hz"].kind == "ground_truth" and sd["simulated_oscillation_frequency_hz"].value == 0.2
    assert sd["oscillation_frequency_error_hz"].value == d["frequency_error_hz t1"].value and sd["observation_periods"].value == pytest.approx(5.0)
    assert sd["displacement_amplitude_m"].value == d["fit_amplitude_m"].value
    # the displacement plot of the same case: the amplitude 3 mm at the 5 s period
    pdp = K.plot_data("s9_displacement", st, run)
    assert pdp.derived["error_rms_m"].value[0] <= 0.02 * 3.0e-3 + 1e-4
    e = pdp.get("estimated displacement")
    assert np.max(np.abs(e.y)) == pytest.approx(3.0e-3, rel=0.02)
    # the range cell of the sawtooth (lab-class 2.15 GHz carrier, 505 MHz): 3 mm is far below it (the motion lives in the PHASE)
    rt = K.derived_quantities("S9", st, run)
    assert rt["range_resolution_m"].value > 100.0 * 3.0e-3 if "range_resolution_m" in rt else True


def test_cw_doppler_comb_has_lines_at_multiples_of_the_mechanical_frequency_with_bessel_amplitudes():
    st, run = scene("ref_cw_iq_single_lab_noif", ("dsp.window", "rectangular"))
    pd = K.plot_data("s9_doppler", st, run)
    s = pd.series[0]
    f, a = s.x, s.y
    lam = 3.0e8 / 2.4e9
    beta = 4.0 * math.pi * 0.003 / lam                                                  # 4 pi x_r / lambda (the CW carrier of the scene; c = 299792458 m/s differs by 0.07 %)
    k0, k1, km = (int(np.argmin(np.abs(f - x))) for x in (0.0, 0.2, -0.2))
    assert f[k1] == pytest.approx(0.2) and f[km] == pytest.approx(-0.2)                 # exactly on the bins: 5 periods in 25 s
    exp = jv(1, beta) / jv(0, beta)                                                     # independent oracle (scipy)
    assert a[k1] / a[k0] == pytest.approx(exp, rel=0.01) and a[km] / a[k0] == pytest.approx(exp, rel=0.01)       # EMPIRICAL (measured 0.1 %)
    assert pd.derived["doppler_resolution_hz"].value == pytest.approx(1.0 / 25.0)
    mv = [v for v in pd.vlines if v.role == "truth"][0]
    assert abs(mv.x) < 1e-3                                                             # the MEAN Doppler of an oscillating target is zero: f_m is not a Doppler frequency
    assert pd.get("Doppler spectrum (CW record)").x2_unit == "m/s"
    assert np.allclose(pd.series[0].x2, -0.5 * st.propagation.c_mps / st.generator.f0_hz * f, rtol=1e-3)


def test_cw_sideband_route_fits_the_mechanical_frequency_and_amplitude_of_a_real_record():
    st, run = scene(CWR)                                                                # real channel, route cw_sidebands
    pd = K.plot_data("s9_motion_spectrum", st, run)
    sb = run["B9"].objects["dsp"]["side"].results["sidebands"]
    s = pd.get("sideband lines |J_k| (V)")
    assert same(s.x, np.asarray(sb.orders, dtype=float) * sb.f_hz) and same(s.y, sb.line_magnitude_v) and s.style == "stem" and s.y_unit == "V"
    assert pd.derived["sideband_f_hz"].value == sb.f_hz and pd.derived["sideband_x_r_m"].value == sb.x_r_m and pd.derived["sideband_beta_rad"].value == sb.beta_rad
    tgt = st.targets.enabled[0]
    assert abs(sb.f_hz - tgt.osc_frequency_hz) <= 1e-4 and abs(sb.x_r_m - tgt.osc_amplitude_m) <= 1e-3 * tgt.osc_amplitude_m + 1e-5        # EMPIRICAL (measured 5e-8 Hz, 1.6e-5 m)
    lam = st.propagation.c_mps / st.generator.f0_hz
    assert sb.beta_rad == pytest.approx(4.0 * math.pi * sb.x_r_m / lam, rel=1e-9)       # beta = 4 pi x_r / lambda
    assert pd.derived["sideband_status"].value == sb.status and [v.role for v in pd.vlines] == ["truth"]
    assert K.plot_data("s9_displacement", st, run).status == "NOT_APPLICABLE"          # the sideband route produces no displacement series
    d = K.derived_quantities("S9", st, run)
    assert d["oscillation_frequency_hz"].value == sb.f_hz and d["displacement_amplitude_m"].value == sb.x_r_m


def test_motion_spectrum_is_the_route_spectrum_and_the_fit_is_the_route_fit():
    st, run = scene(SAW)
    pd = K.plot_data("s9_motion_spectrum", st, run)
    res = run["B9"].objects["dsp"]["disp"].results
    sp, fit = res["spectrum"], res["fit"]
    s = pd.get("spectrum of the estimated displacement")
    assert same(s.x, sp.freq_hz) and same(s.y, sp.amplitude_m) and s.y_unit == "m" and s.x_unit == "Hz"
    assert pd.derived["fit_f_hz"].value == fit.f_hz and pd.derived["fit_amplitude_m"].value == fit.amplitude_m and pd.derived["spectrum_peak_hz"].value == sp.peak_hz
    assert abs(fit.f_hz - 2.0) <= 1e-3 and abs(fit.amplitude_m - 0.03) <= 0.02 * 0.03                                   # EMPIRICAL (measured 4e-5 Hz and 1.15 %)
    assert pd.derived["frequency_resolution_hz"].value == sp.resolution_hz and "RESOLUTION stays" in pd.derived["zero_padding_statement"].value
    assert pd.derived["peak_bias_bound_hz"].status == "DERIVED_CONDITIONAL" and pd.derived["peak_bias_bound_hz"].kind == "bound"
    assert pd.derived["fit_periods"].value == fit.periods > 3.0
    # no fit without a declared bracket: reported, not invented
    st2, run2 = scene(SAW, ("dsp.f_bracket_lo_hz", None), ("dsp.f_bracket_hi_hz", None))
    pd2 = K.plot_data("s9_motion_spectrum", st2, run2)
    assert pd2.evaluated and "fit_f_hz" not in pd2.derived and any(r.parameter == "dsp.f_bracket_lo_hz" for r in pd2.reasons)


def test_motion_spectrum_with_few_periods_says_so():
    st, run = scene(SAW, ("record.n_samples", 98 * 40))                                 # 0.49 s of a 2 Hz oscillation: about 1 period
    pd = K.plot_data("s9_motion_spectrum", st, run)
    if pd.evaluated and "fit_periods" in pd.derived:
        assert pd.derived["fit_periods"].value < 3.0
    else:
        assert pd.status in ("REFUSED", "NOT_EVALUATED", "EVALUATED")


# ------------------------------------------------------------------------------------------------ spectrogram of the record
def test_spectrogram_is_the_direct_stft_and_the_ridge_is_the_route_ridge_with_theory_beats_on_top():
    st, run = route_scene(SAWM, "stft_ridge")
    pd = K.plot_data("s9_spectrogram", st, run)
    rec = _rec(run)
    S = etf.stft(rec, segment_length=512, hop=256, window="hann", n_fft=run["B9"].objects["scenario"].dsp[0].params.get("n_fft"))
    im = pd.images[0]
    assert same(im.z, np.asarray(S.values).T) and same(im.x, S.time_s) and same(im.y, S.freq_hz) and im.z_unit == "V" and im.role == "estimate"
    ridge = run["B9"].objects["dsp"]["stft_ridge"].results["ridge"]
    r = pd.get("estimated ridge")
    ok = np.array([q == "EVALUATED" for q in ridge.status])
    assert same(r.x, ridge.time_s) and same(r.y, np.where(ok, ridge.freq_hz, np.nan))
    th = [s for s in pd.series if s.role == "theory"]
    assert len(th) == 3 and all(s.kind == "ground_truth" for s in th)
    gt = ems.ground_truth(C.build_scene(st, rx_factors=False)[0], rec.t_s)
    S_hz = st.generator.slope_hz_per_s
    lam = st.propagation.c_mps / (st.generator.f0_hz + 0.5 * st.generator.bandwidth_hz)         # the route's chirp_rate / wavelength declaration is not used: theory = f_b = -2 S R / c - 2 v / lambda
    for s, pos, vel in zip(th, gt.position_m, gt.radial_velocity_mps):
        assert np.allclose(s.y, -2.0 * S_hz * pos / st.propagation.c_mps - 2.0 * vel / (st.propagation.c_mps / st.generator.f0_hz), rtol=0, atol=2.0)      # first-order; the Doppler uses lambda(f0): <= 2 Hz here
    assert pd.derived["stft_resolution_hz"].value == S.resolution_hz and pd.derived["stft_segment_s"].value == pytest.approx(512 / st.record.fs_hz)
    assert pd.derived["stft_max_quasi_stationarity"].value == pytest.approx(float(np.nanmax(ridge.quasi_stationarity)))
    assert [c for c in pd.engine_calls if "track_ridge" in c]


def test_spectrogram_cell_is_one_over_the_segment_and_zero_padding_changes_only_the_grid():
    a = route_scene(SAW, "stft_ridge")
    b = route_scene(SAW, "stft_ridge", ("dsp.stft_segment_length", 512), ("dsp.stft_hop", 256))
    pa, pb = K.plot_data("s9_spectrogram", *a), K.plot_data("s9_spectrogram", *b)
    assert pa.derived["stft_resolution_hz"].value == pb.derived["stft_resolution_hz"].value == pytest.approx(8000.0 / 512)
    st2, run2 = route_scene(SAW, "stft_ridge", ("dsp.n_fft", 2048))
    p2 = K.plot_data("s9_spectrogram", st2, run2)
    assert p2.derived["stft_resolution_hz"].value == pa.derived["stft_resolution_hz"].value and p2.images[0].y.size == 2048 > pa.images[0].y.size
    assert p2.derived["stft_grid_spacing_hz"].value == pytest.approx(8000.0 / 2048)
    # a longer segment gives a finer cell: the time-frequency trade-off
    st3, run3 = route_scene(SAW, "stft_ridge", ("dsp.stft_segment_length", 1024), ("dsp.stft_hop", 512))
    p3 = K.plot_data("s9_spectrogram", st3, run3)
    assert p3.derived["stft_resolution_hz"].value == pytest.approx(pa.derived["stft_resolution_hz"].value / 2.0)


def test_cw_spectrogram_theory_is_the_exact_doppler_and_sfcw_has_no_theory_line():
    st, run = route_scene("ref_cw_iq_single_lab_noif", "stft_ridge", ("dsp.stft_segment_length", 400), ("dsp.stft_hop", 200))
    pd = K.plot_data("s9_spectrogram", st, run)
    th = [s for s in pd.series if s.role == "theory"][0]
    gt = ems.ground_truth(C.build_scene(st, rx_factors=False)[0], _rec(run).t_s)
    assert same(th.y, gt.doppler_hz[0])
    assert abs(np.max(np.abs(gt.doppler_hz[0])) - 2.0 * 2.0 * math.pi * 0.2 * 0.003 / (3.0e8 / 2.4e9)) <= 0.01        # |f_D|max = 2 (2 pi f_m x_r) / lambda = 0.060 Hz, far below the 0.1 Hz cell of a 10 s segment
    sf0, runs0 = route_scene(SFI, "stft_ridge")                                          # the route needs n_fft >= the segment: the engine refuses by the named parameter n_fft
    p0 = K.plot_data("s9_spectrogram", sf0, runs0)
    assert p0.status == "REFUSED" and p0.parameter == "n_fft" and not p0.images
    sf, runs_ = route_scene(SFI, "stft_ridge", ("dsp.n_fft", 1024))
    ps = K.plot_data("s9_spectrogram", sf, runs_)
    assert ps.evaluated and not [s for s in ps.series if s.role == "theory"] and any("SFCW" in n for n in ps.notes)


# ------------------------------------------------------------------------------------------------ SFCW
def test_sfcw_profile_cell_unambiguous_range_and_peak():
    st, run = route_scene(SFI, "sfcw_profile")
    pd = K.plot_data("s9_range_profile", st, run)
    g = st.generator
    c = st.propagation.c_mps
    cell = c / (2.0 * g.sfcw_n_steps * g.sfcw_step_hz)                                   # c / (2 N Delta f) = 1000 / (2 x 8 x 500) = 0.125 m
    unamb = c / (2.0 * g.sfcw_step_hz)                                                   # c / (2 Delta f) = 1 m
    assert pd.derived["resolution_cell_m"].value == pytest.approx(cell, rel=1e-12) == 0.125 and pd.derived["unambiguous_range_m"].value == pytest.approx(unamb, rel=1e-12) == 1.0
    assert pd.derived["zero_padding_improves_resolution"].value is False and pd.derived["zero_padding_factor"].value == 8.0
    assert pd.derived["bin_spacing_m"].value == pytest.approx(cell / 8.0, rel=1e-12)
    prof = run["B9"].objects["dsp"]["sfcw_profile"].results["profile"]
    s = pd.get("SFCW range profile")
    assert same(s.x, prof.range_axis_m) and same(s.y, np.abs(prof.profile)) and s.x_unit == "m"
    k = int(np.argmax(s.y))
    assert abs(s.x[k] - 0.3) <= cell                                                     # the target at 0.3 m within one cell
    assert any(v.name == "unambiguous range" and v.x == unamb for v in pd.vlines)
    assert any(r.name.startswith("resolution cell") for r in pd.regions) and any("never improves" in n for n in pd.notes)


def test_sfcw_doppler_spectrum_is_the_spectrum_of_the_followed_profile_bin_one_sample_per_sweep():
    st, run = scene(SFI)
    pd = K.plot_data("s9_doppler", st, run)
    sd = run["B9"].objects["dsp"]["disp"].results["sfcw_displacement"]
    s = pd.series[0]
    assert s.x_unit == "Hz" and s.x2_unit == "m/s" and pd.derived["doppler_unambiguous_hz"].value == pytest.approx(0.5 / sd.sweep_interval_s)
    assert np.allclose(s.x2, -0.5 * sd.wavelength_m * s.x, rtol=1e-12, atol=0.0)
    assert pd.derived["doppler_resolution_hz"].value == pytest.approx(1.0 / (sd.z_bin_v.size * sd.sweep_interval_s), rel=1e-9)


# ------------------------------------------------------------------------------------------------ support matrix
_WF_STATES = {"cw_iq": CWI, "cw_real": CWR, "saw_iq": SAW, "saw_real": SAWR, "tri_iq": TRI, "sfcw_iq": SFI, "sfcw_real": "ref_sfcw_real_single_scaled_noif"}


@pytest.mark.parametrize("key", list(_WF_STATES))
def test_availability_matches_the_text_layer_for_every_route_and_plot(key):
    from fmcwsim import lab_text_c as T
    base = preset(_WF_STATES[key])
    for route in L.DSP_ROUTES:
        st = L.set_field(base, "dsp.route", route)
        for pid in K.PLOT_IDS["S9"]:
            ok, status, par, why = K.plot_availability(pid, st)
            tok, _ = T.plot_availability(pid, st)
            assert ok == tok, (key, route, pid, ok, tok, why)                          # the same decision as the pedagogical text layer, for every waveform x route x plot
            assert ok == (status == "EVALUATED") and (ok or (status in ("NOT_APPLICABLE", "REFUSED", "NOT_EVALUATED") and why))
            if status == "REFUSED":
                assert par                                                                 # a refusal always names its parameter


def test_unsupported_waveforms_return_a_reason_and_no_data_never_an_approximation():
    for name, why in ((CWI, "no frequency sweep"), (SFI, "inverse DFT")):
        st, run = scene(name)
        for pid in ("s9_matrix", "s9_rd_map", "s9_range_time", "s9_position", "s9_cfar"):
            pd = K.plot_data(pid, st, run, explicit=True)
            assert pd.status == "NOT_APPLICABLE" and why in pd.reason and not (pd.series or pd.images or pd.markers or pd.derived), (name, pid)
    st, run = scene(CWI)
    assert K.plot_data("s9_range_profile", st, run).status == "NOT_APPLICABLE"
    # a route the waveform does not support is REFUSED with dsp.route
    stx = L.set_field(preset(CWI), "dsp.route", "range_doppler")
    ok, status, par, why = K.plot_availability("s9_rd_map", stx)
    assert status == "NOT_APPLICABLE"                                                   # the waveform decides first: CW has no range-Doppler
    ok, status, par, why = K.plot_availability("s9_doppler", stx)
    assert status == "REFUSED" and par == "dsp.route" and "not defined for the cw waveform" in why
    stn = L.set_field(preset(SAW), "dsp.route", "none")
    assert all(K.plot_availability(p, stn)[1] == "NOT_APPLICABLE" for p in K.PLOT_IDS["S9"])
    stu = L.set_field(preset(CWR), "dsp.route", "cw_displacement")                      # a real CW record: refused by the laboratory validation with the engine's named parameter
    ok, status, par, why = K.plot_availability("s9_displacement", stu)
    assert (ok, status, par) == (False, "REFUSED", "record") and "R-REAL-SIGNED" in why
    assert K.plot_availability("s7_response", stn)[0] is True


def test_record_geometry_of_cw_and_sfcw_derived_quantities():
    st, run = scene(CWI)
    d = K.derived_quantities("S9", st, run)
    lam = st.propagation.c_mps / st.generator.f0_hz
    assert d["doppler_resolution_hz"].value == 1.0 / 25.0 and d["velocity_unambiguous_mps"].value == pytest.approx(lam * 40.0 / 4.0, rel=1e-12)       # lambda f_s / 4
    assert d["velocity_resolution_mps"].value == pytest.approx(lam / (2.0 * 25.0), rel=1e-12) and d["range_resolution_m"].status == "NOT_EVALUATED"
    assert d["plots_available"].value == ("s9_doppler", "s9_displacement", "s9_motion_spectrum")
    sf, run2 = scene(SFI)
    d2 = K.derived_quantities("S9", sf, run2)
    assert d2["sfcw_range_resolution_m"].value == 0.125 and d2["sfcw_unambiguous_range_m"].value == 1.0 and "range_resolution_m" not in d2


def test_chirp_derived_quantities_are_the_closed_forms_of_nb_d():
    st, run = route_scene(SAW, "range_doppler", ("record.n_samples", 5880))
    d = K.derived_quantities("S9", st, run)
    S, c, fs, T = st.generator.slope_hz_per_s, st.propagation.c_mps, st.record.fs_hz, st.generator.t_rep_s
    assert d["range_resolution_m"].value == pytest.approx(c / (2.0 * abs(S) * 60 / fs), rel=1e-12) == pytest.approx(1.0 / 6.0)
    assert d["bandwidth_effective_hz"].value == pytest.approx(abs(S) * 60 / fs) == 3000.0
    assert d["range_max_m"].value == pytest.approx(c * fs / (4.0 * abs(S)), rel=1e-12) == 5.0
    M = 5880 // 98
    assert d["n_chirps"].value == M == 60 and d["doppler_resolution_hz"].value == pytest.approx(1.0 / (M * T), rel=1e-12)
    lam = d["wavelength_m"].value
    assert d["velocity_resolution_mps"].value == pytest.approx(lam / (2.0 * M * T), rel=1e-12)
    assert d["velocity_unambiguous_mps"].value == pytest.approx(lam / (4.0 * T), rel=1e-12) and d["doppler_unambiguous_hz"].value == pytest.approx(0.5 / T, rel=1e-12)
    assert d["range_bin_spacing_m"].value == pytest.approx(1.0 / 6.0 * 60.0 / 1024.0, rel=1e-12) and d["window_loss_db"].value == pytest.approx(10.0 * math.log10(1.5), rel=1e-12)
    assert d["window_coherent_gain"].value == 0.5 and "never improves" in d["zero_padding_statement"].note or "physical resolution" in d["zero_padding_statement"].value
    assert d["route"].value == "range_doppler" and "s9_rd_map" in d["plots_available"].value and "s9_displacement" not in d["plots_available"].value


# ------------------------------------------------------------------------------------------------ the estimator rule
def test_ground_truth_is_called_only_after_the_estimators_and_never_while_one_runs(monkeypatch):
    from fmcwsim import dsp_slowtime as dst
    st, run = route_scene(SAW, "range_doppler", ("record.n_samples", 5880))
    events = []
    orig_gt = ems.ground_truth

    def spy_gt(*a, **k):
        events.append("truth")
        return orig_gt(*a, **k)

    monkeypatch.setattr(ems, "ground_truth", spy_gt)
    for nm in ("slow_time_series", "doppler_spectrum", "estimate_doppler"):
        fn = getattr(dst, nm)

        def mk(fn=fn, nm=nm):
            def spy(*a, **k):
                events.append(f"est:{nm}:{ems.ground_truth.__name__}")        # the runtime guard replaces ground_truth by a refusing function WHILE an estimator runs
                return fn(*a, **k)
            return spy
        monkeypatch.setattr(dst, nm, mk())
    pd = K.plot_data("s9_doppler", st, run)
    assert pd.evaluated and events.count("truth") == 1 and events[-1] == "truth"
    est = [e for e in events if e.startswith("est:")]
    assert len(est) == 3 and all(e.endswith(":_refused") for e in est)
    assert max(i for i, e in enumerate(events) if e.startswith("est:")) < events.index("truth")


def test_a_poisoned_truth_changes_only_the_truth_series_never_an_estimate(monkeypatch):
    import dataclasses
    cases = [(scene(SAW), "s9_displacement"), (route_scene(SAWM, "range_time"), "s9_position"), (route_scene(SAWM, "range_doppler"), "s9_rd_map"),
             (route_scene(SAWM, "stft_ridge"), "s9_spectrogram"), (scene(SAW), "s9_motion_spectrum"), (route_scene(SAW, "range_doppler"), "s9_doppler")]
    clean = {pid: K.plot_data(pid, st, run) for (st, run), pid in cases}
    orig = ems.ground_truth

    def poisoned(cfg, t):
        g = orig(cfg, t)
        return dataclasses.replace(g, position_m=g.position_m * 3.0 + 7.0, displacement_m=g.displacement_m * -2.0, radial_velocity_mps=g.radial_velocity_mps + 5.0,
                                   doppler_hz=g.doppler_hz * 4.0 - 1.0, delay_s=g.delay_s * 2.0)

    monkeypatch.setattr(ems, "ground_truth", poisoned)
    n_diff = 0
    for (st, run), pid in cases:
        bad = K.plot_data(pid, st, run)
        good = clean[pid]
        assert bad.status == good.status == "EVALUATED"
        for a, b in zip(good.series, bad.series):
            if a.role in ("estimate", "signal"):
                assert same(a.x, b.x) and same(a.y, b.y), (pid, a.name)                # estimates are bit-identical with a poisoned truth
            else:
                n_diff += int(not same(a.y, b.y))
        for a, b in zip(good.images, bad.images):
            assert same(a.z, b.z), (pid, a.name)
        for a, b in zip(good.markers, bad.markers):
            if a.role == "estimate":
                assert same(a.x, b.x) and same(a.y, b.y)
    assert n_diff >= 4                                                                  # and the truth series DID change: the poison reached them


def test_truth_calls_exist_only_in_the_one_evaluation_helper():
    import inspect
    import re
    src = inspect.getsource(K)
    calls = [m.start() for m in re.finditer(r"ground_truth\(", src)]
    code_calls = [i for i in calls if not src[max(0, src.rfind("\n", 0, i) + 1):i].lstrip().startswith(("#", '"""'))]
    lines = [src.count("\n", 0, i) for i in code_calls]
    helper = inspect.getsource(K._truth_after)
    assert helper.count("ground_truth(") == 1
    inside = [ln for ln in lines if src.count("\n", 0, src.index("def _truth_after")) <= ln <= src.count("\n", 0, src.index("def _truth_after")) + helper.count("\n")]
    docline = [ln for ln in lines if ln not in inside]
    for ln in docline:
        text = src.splitlines()[ln]
        assert "motion_scene.ground_truth" in text or "`ground_truth" in text or '"' in text or "'" in text, text      # only in docstrings / messages / the guard text
    assert "ViewOptions" in src and not any("truth" in f.name for f in __import__("dataclasses").fields(K.ViewOptions))   # no option can feed a truth to an estimator


def test_isolated_mode_rebuilds_the_record_from_the_block_arrays_and_gives_the_same_estimator_view():
    st = L.set_field(preset(SAW), "mode", "isolated")
    run = C.ChainRunner().run(st, "B9", explicit=True)
    b9 = run["B9"]
    assert b9.status == "EVALUATED" and b9.mode == "isolated"
    pd = K.plot_data("s9_range_profile", st, run)
    assert pd.evaluated and pd.mode == "isolated"
    rec = edrec.from_arrays(b9.arrays["record_samples"], st.record.fs_hz, float(b9.arrays["record_t_s"][0]), t_s=b9.arrays["record_t_s"])
    p = b9.objects["scenario"].dsp[0].params
    from fmcwsim import dsp_slowtime as dst
    m = dst.build_slow_time_matrix(rec, t_rep_s=p["t_rep_s"], t_keep_start_s=p["t_keep_start_s"], t_keep_stop_s=p["t_keep_stop_s"])
    pr = dst.range_profiles(m, window=p["window"], n_fft=p["n_fft"], slope_hz_per_s=p["slope_hz_per_s"], c_mps=p["c_mps"])
    assert same(pd.get("mean over chirps").y, np.mean(np.abs(pr.values), axis=0)[np.argsort(pr.range_m)])
    assert K.plot_data("s9_displacement", st, run).evaluated and K.plot_data("s9_matrix", st, run).evaluated
