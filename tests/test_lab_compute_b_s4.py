"""A1b -- scope 4 (targets) of fmcwsim/lab_compute_b.py against INDEPENDENT oracles: direct fmcwsim calls with a hand-built configuration (test_lab_chain_common.d_scene / d_grid),
closed forms (retarded-time kinematics, the range equation, the CW phase -4 pi R / lambda, the ramp beat -S tau), scipy Bessel functions (sidebands of a phase-modulated echo) and the
accepted Stage 3.2 echo wave (radar_equation.RadarEquation.echo_wave). Stationary, constant-velocity and oscillating (0.2 Hz) targets on CW, sawtooth, triangle and SFCW. Tolerances are
DERIVED (stated) or EMPIRICAL (measured value stated). SYNTHETIC."""
import dataclasses
import math

import numpy as np
import pytest
from scipy import special

import test_lab_compute_b_common as K
from fmcwsim import antenna_pattern as ap
from fmcwsim import dsp_spectrum as dsp
from fmcwsim import dsp_window as dw
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_compute_b as B
from fmcwsim import motion_scene as ems
from fmcwsim import radar_equation as req
from fmcwsim import target as etg

T = K.T
C0 = K.C0
LAM_CW = C0 / 2.4e9
OSC = "t1 (oscillating target)"


def tname(st, tid):
    t = st.targets.by_id(tid)
    return t.id if t.name in ("", "target") else f"{t.id} ({t.name})"


def truth(st, t):
    return ems.ground_truth(T.d_scene(st), t)


def ro(a):
    return not a.flags.writeable


# ============================================================================== geometry
def test_geometry_is_R_times_the_direction_vector_with_exact_delays_and_equal_axes():
    st = K.cw(*K.static(1.5), ("targets[t1].azimuth_deg", 30.0), ("targets[t1].elevation_deg", 10.0))
    far = dataclasses.replace(L.TargetSpec(), id="t2", name="far", motion="static", range_m=3.0, osc_amplitude_m=0.0, azimuth_deg=-45.0, elevation_deg=0.0, enabled=False)
    st = L.add_target(st, far)
    pd = B.plot_data("s4.geometry", st, None)
    assert pd.status == "EVALUATED" and pd.view == "geometry" and len(pd.panels) == 1 and pd.panels[0].kind == "plane" and pd.panels[0].equal_axis
    az, el = math.radians(30.0), math.radians(10.0)
    expect = 1.5 * complex(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az))           # R u with u = (cos el cos az, cos el sin az, sin el): the project convention
    circle = pd.trace(tname(st, "t1"))
    assert circle.plane and abs(np.mean(circle.y[:-1]) - expect) < 1e-12                          # the circle marker is centred on R u (DERIVED: the 24 unit roots sum to zero)
    cross = pd.trace("t2 (far) (disabled)")
    assert np.isnan(cross.y[2]) and abs(np.mean(cross.y[[0, 1, 3, 4]]) - 3.0 * complex(math.cos(math.radians(-45.0)), math.sin(math.radians(-45.0)))) < 1e-12
    assert "t2.range_nominal_m" not in pd.derived and pd.value("n_enabled") == 1 and pd.value("n_disabled") == 1   # a disabled target is not part of the scene
    ring = pd.trace(tname(st, "t1") + " range")
    assert np.max(np.abs(np.abs(ring.y) - 1.5)) < 1e-14                                          # the range ring is the circle of constant range (equal delay)
    assert pd.value("t1.delay_t0_s") == pytest.approx(2.0 * 1.5 / C0, rel=1e-12)                 # static: tau = 2 R / c, exact retarded-time delay
    assert pd.derived["t1.pattern_factor_tx"].value == 1.0 and pd.derived["t1.pattern_factor_tx"].status == "EVALUATED"
    assert pd.derived["t1.azimuth_deg"].kind == "parameter" and "ONLY" in pd.derived["t1.azimuth_deg"].note   # the angles are used only by the pattern factor
    assert all(not t.y.flags.writeable for t in pd.traces())


def test_geometry_excursion_is_the_ground_truth_extent_and_the_magnification_is_display_only():
    st = K.cw()
    pd = B.plot_data("s4.geometry", st, None)
    rec = st.record
    tg = np.linspace(rec.t0_s, rec.t0_s + (rec.n_samples - 1) / rec.fs_hz, 257)
    gt = truth(st, tg)
    assert pd.value("t1.range_min_m") == float(np.min(gt.position_m[0])) and pd.value("t1.range_max_m") == float(np.max(gt.position_m[0]))   # direct ground_truth, same configuration
    assert pd.value("t1.range_max_m") - pd.value("t1.range_min_m") == pytest.approx(2.0 * 3.0e-3, rel=1e-3)           # 2 x_r (257 instants of 5 whole periods hit the peaks to 1e-3)
    seg1 = pd.trace(OSC + " excursion").y
    pd10 = B.plot_data("s4.geometry", st, None, {"excursion_magnification": 10.0, "range_rings": False})
    seg10 = pd10.trace(OSC + " excursion").y
    r0 = st.targets.by_id("t1").range_m
    assert (abs(seg10[1]) - abs(seg10[0])) == pytest.approx(10.0 * (abs(seg1[1]) - abs(seg1[0])), rel=1e-9)             # magnified x 10 about R_mean
    mid = 0.5 * (pd.value("t1.range_min_m") + pd.value("t1.range_max_m"))
    assert (abs(seg10[0]) + abs(seg10[1])) / 2.0 == pytest.approx(r0 + 10.0 * (mid - r0), rel=1e-12)                    # the segment is magnified about the NOMINAL position
    assert pd10.value("t1.range_min_m") == pd.value("t1.range_min_m")                                                    # the physical values do not change
    assert OSC + " range" not in pd10.trace_names() and "magnified" in pd10.trace(OSC + " excursion").note


def test_geometry_pattern_factors_equal_the_effective_reflection_of_antenna_pattern():
    st = K.cw(*K.static(1.5), ("targets[t1].azimuth_deg", 12.0), ("targets[t1].elevation_deg", 5.0), ("tx.pattern", "circular_aperture"), ("tx.pattern_diameter_m", 0.3),
              ("rx.pattern", "rectangular_aperture"), ("rx.pattern_width_m", 0.2), ("rx.pattern_height_m", 0.25), ("rx.pol_factor", 0.8))
    pd = B.plot_data("s4.geometry", st, None)
    lam = C0 / 2.4e9                                                                             # the single wavelength of the pattern idealization (lab_core.pattern_wavelength_m: c / f0)
    u = ap.direction_from_angles(math.radians(12.0), math.radians(5.0))
    e = ap.effective_target_reflection(1.0 + 0j, ap.CircularAperturePattern(0.3, lam), ap.RectangularAperturePattern(0.2, 0.25, lam), u, 0.8)
    assert pd.value("t1.pattern_factor_tx") == e.pattern_factor_tx and pd.value("t1.pattern_factor_rx") == e.pattern_factor_rx
    assert pd.value("t1.polarization_loss_factor") == 0.8 and pd.derived["t1.pattern_factor_tx"].status == "MODEL"
    assert pd.value("t1.gamma_eff_abs") == pytest.approx(abs(complex(e.gamma_eff)), rel=1e-14)
    assert pd.value("t1.gamma_eff_abs") == pytest.approx(1.0 * math.sqrt(e.pattern_factor_tx * e.pattern_factor_rx * 0.8), rel=1e-12)   # |Gamma| sqrt(f_t f_r PLF), |Gamma| = 1
    assert 0.0 < pd.value("t1.pattern_factor_tx") < 1.0
    far = K.cw(("targets[t1].azimuth_deg", 179.0), ("tx.pattern", "rectangular_aperture"))           # a direction outside the validity of the pattern is REFUSED, named
    pd2 = B.plot_data("s4.geometry", far, None)
    assert pd2.status == "REFUSED" and pd2.reasons[0].parameter == "direction"                  # the E2 aperture patterns refuse a rear direction (azimuth 179 deg): the engine's named parameter


# ============================================================================== position, velocity and Doppler (the simulated truth of the scene)
@pytest.mark.parametrize("kind", ["oscillating", "static", "constant_velocity"])
def test_position_displacement_velocity_and_doppler_follow_the_closed_forms(kind):
    items = {"oscillating": [], "static": K.static(1.5), "constant_velocity": [("targets[t1].motion", "constant_velocity"), ("targets[t1].range_m", 3.0), ("targets[t1].velocity_mps", 0.0125)]}[kind]
    st = K.cw(*items)
    t = T.d_grid(st)[1]
    res = K.run6(st)
    pos, vel = B.plot_data("s4.position", st, res), B.plot_data("s4.velocity_doppler", st, res)
    gt = truth(st, t)
    nm = tname(st, "t1")
    R, d, v, fd = (pos.trace("R " + nm), pos.trace("d " + nm), vel.trace("v " + nm), vel.trace("f_D " + nm))
    assert np.array_equal(R.x, t) and np.array_equal(R.y, gt.position_m[0]) and np.array_equal(d.y, gt.displacement_m[0])      # direct E3b ground truth, same configuration
    assert np.array_equal(v.y, gt.radial_velocity_mps[0]) and np.array_equal(fd.y, gt.doppler_hz[0])
    assert R.kind == d.kind == v.kind == fd.kind == "ground_truth"                               # the traces are the simulated TRUTH (never an estimator input)
    tg = st.targets.by_id("t1")
    if kind == "oscillating":
        arg = 2.0 * np.pi * tg.osc_frequency_hz * t + tg.osc_phase_rad
        assert np.max(np.abs(R.y - (tg.range_m + tg.osc_amplitude_m * np.sin(arg)))) < 1e-13   # DERIVED: rounding of the argument (<= 3e-14 rad) x x_r = 1e-16 m, plus the engine's own sum
        assert np.max(np.abs(v.y - 2.0 * np.pi * tg.osc_frequency_hz * tg.osc_amplitude_m * np.cos(arg))) < 1e-12
        peak = 2.0 * np.pi * tg.osc_frequency_hz * tg.osc_amplitude_m
        assert np.max(np.abs(fd.y + 2.0 * v.y / LAM_CW)) < 1e-6 * 2.0 * peak / LAM_CW           # DERIVED: exact vs first-order Doppler differ by v/c ~ 1e-11 and by the 5 ns shift of the reflection instant (6e-9 of the peak)
    elif kind == "static":
        assert np.all(R.y == 1.5) and np.all(v.y == 0.0) and np.all(fd.y == 0.0) and np.all(d.y == 0.0)
    else:
        assert np.max(np.abs(R.y - (3.0 + 0.0125 * t))) < 1e-13 and np.all(v.y == 0.0125)
        assert np.max(np.abs(fd.y + 2.0 * 0.0125 / LAM_CW)) < 1e-9 * 2.0 * 0.0125 / LAM_CW      # DERIVED: -2 beta / (1 + beta) f0 with beta = v / c = 4e-11: relative 4e-11 from first order
        assert np.all(fd.y < 0.0)                                                                # v > 0 is RECEDING: a negative Doppler shift


def test_the_reference_oscillation_keeps_the_mechanical_frequency_apart_from_the_doppler_one():
    st = K.cw()
    assert st.targets.by_id("t1").osc_frequency_hz == 0.2                                        # the researcher's case: f_m = 0.2 Hz (period 5 s)
    pd = B.plot_data("s4.velocity_doppler", st, K.run6(st))
    fm = pd.value("t1.mechanical_frequency_hz")
    vpk = 2.0 * math.pi * 0.2 * 3.0e-3
    fdpk = 2.0 * vpk / LAM_CW
    beta = 4.0 * math.pi * 3.0e-3 / LAM_CW
    assert fm == 0.2 and pd.derived["t1.mechanical_frequency_hz"].kind == "parameter"
    assert pd.value("t1.peak_speed_closed_form_mps") == pytest.approx(vpk, rel=1e-12) and vpk == pytest.approx(3.77e-3, rel=1e-3)
    assert pd.value("t1.peak_doppler_first_order_band_centre_hz") == pytest.approx(fdpk, rel=1e-12) and pd.derived["t1.peak_doppler_first_order_band_centre_hz"].status == "MODEL"
    assert "t1.peak_doppler_first_order_hz" not in pd.derived                                    # sci-F4: one name per basis (the table's value uses the LOWEST frequency, the plot's the band centre)
    assert fdpk == pytest.approx(0.0604, rel=2e-3) and pd.value("t1.phase_excursion_rad") == pytest.approx(beta, rel=1e-12) and beta == pytest.approx(0.302, rel=2e-3)
    assert fdpk == pytest.approx(beta * fm, rel=1e-12)                                           # f_D,pk = beta f_m
    assert pd.value("t1.peak_doppler_exact_hz") == pytest.approx(fdpk, rel=2.5e-4)               # DERIVED: the 200 samples per period miss the peak by at most 1 - cos(pi f_m / f_s) = 1.2e-4
    assert pd.value("t1.peak_speed_mps") == pytest.approx(vpk, rel=2.5e-4)
    assert abs(fm - fdpk) > 0.1                                                                  # f_m is NOT the Doppler frequency (0.2 Hz against 0.06 Hz)
    assert pd.value("t1.max_slow_time_period_s") == pytest.approx(LAM_CW / (4.0 * vpk), rel=1e-12) and pd.derived["t1.max_slow_time_period_s"].status == "DERIVED_CONDITIONAL"
    fo = pd.trace("-2v/lambda " + OSC + " (first order)")
    assert fo.kind == "model_prediction" and fo.linestyle == ":"
    assert np.allclose(fo.y, -2.0 * pd.trace("v " + OSC).y / LAM_CW, rtol=1e-12, atol=0.0)                  # the first-order overlay is -2 v / lambda with lambda = c / f_centre
    nofo = B.plot_data("s4.velocity_doppler", st, K.run6(st), {"first_order": False})
    assert not any("first order" in n for n in nofo.trace_names())
    pos = B.plot_data("s4.position", st, K.run6(st))
    assert pos.value("t1.period_s") == pytest.approx(5.0, rel=1e-12) and pos.value("t1.excursion_pp_expected_m") == pytest.approx(6.0e-3, rel=1e-12)
    assert pos.value("t1.displacement_pp_m") == pytest.approx(6.0e-3, rel=2e-4) and not pos.warnings        # 25 s = 5 whole periods
    short = K.cw(("record.n_samples", 100))
    assert B.plot_data("s4.position", short, K.run6(short)).warnings                             # a record shorter than one period says so


def test_position_options_select_the_panels():
    st = K.cw()
    res = K.run6(st)
    assert [p.ylabel for p in B.plot_data("s4.position", st, res, {"quantity": "position"}).panels] == ["range"]
    assert [p.ylabel for p in B.plot_data("s4.position", st, res, {"quantity": "displacement"}).panels] == ["displacement"]
    assert [p.ylabel for p in B.plot_data("s4.position", st, res).panels] == ["range", "displacement"]
    assert all(t.y_unit == "m" and t.x_unit == "s" for t in B.plot_data("s4.position", st, res).traces())


# ============================================================================== incident and reflected signals
def test_cw_echo_phasor_has_the_radar_equation_amplitude_and_the_phase_minus_4piR_over_lambda():
    r, gam, ph = 1.5, 0.7, 0.9
    st = K.cw(*K.static(r, gam, ph))
    pd = B.plot_data("s4.signals", st, K.run6(st), {"signal_view": "phasor_record"})
    assert pd.view == "phasor_record"
    echo, inc = pd.trace("echo " + tname(st, "t1")), pd.trace("incident " + tname(st, "t1"))
    a_b = K.echo_amplitude_closed_form(st, r, gam)
    assert np.max(np.abs(np.abs(echo.y) - a_b)) < 1e-12 * a_b                                    # a_b = sqrt(2 sigma EIRP) / (4 pi R^2): Richards (2.4)-(2.6)
    assert np.max(np.abs(inc.y - K.incident_amplitude_closed_form(st, r))) < 1e-12 * float(inc.y[0])   # a_t = sqrt(2 EIRP / (4 pi R^2)), falls as 1/R
    lag = ph - 4.0 * math.pi * r / LAM_CW
    d = np.angle(echo.y * np.exp(-1j * lag))
    assert np.max(np.abs(d)) < 1e-10                                                             # DERIVED: 4 pi R / lambda = 151 rad, rounding 3e-14 rad, E3b stable lag <= 1e-12: 1e-10 is 100x the observed
    assert a_b / K.incident_amplitude_closed_form(st, r) == pytest.approx(math.sqrt(0.7 ** 2 / (4.0 * math.pi * r * r)), rel=1e-12)   # a_b / a_t = |Gamma| sqrt(sigma_ref / 4 pi) / R
    doubled = K.cw(*K.static(2.0 * r, gam, ph))
    pd2 = B.plot_data("s4.signals", doubled, K.run6(doubled), {"signal_view": "phasor_record"})
    e2 = pd2.trace("echo " + tname(doubled, "t1"))
    assert abs(echo.y[0]) / abs(e2.y[0]) == pytest.approx(4.0, rel=1e-12)                        # the echo amplitude falls as R^-2: doubling the range lowers it by 12.04 dB
    assert float(inc.y[0]) / float(pd2.trace("incident " + tname(doubled, "t1")).y[0]) == pytest.approx(2.0, rel=1e-12)   # the incident wave as R^-1


def test_phasor_record_equals_an_independent_e3b_scene_evaluation_bit_for_bit():
    st = K.cw()
    res = K.run6(st)
    pd = B.plot_data("s4.signals", st, res, {"signal_view": "phasor_record"})
    s3 = ems.simulate(T.d_scene(st), T.d_grid(st)[0]).stage3
    echo = pd.trace("echo " + OSC)
    assert np.array_equal(echo.y, s3.amplitudes[0] * np.exp(-1j * s3.phase_lags_rad[0]))
    assert np.array_equal(pd.trace("coherent sum").y, s3.phasor)
    assert np.array_equal(pd.trace("echo " + OSC).x, T.d_grid(st)[0])
    imag = B.plot_data("s4.signals", st, res, {"signal_view": "phasor_record", "part": "imag"})
    assert imag.trace("echo " + OSC).transform == "imag" and np.array_equal(imag.trace("echo " + OSC).y, echo.y)
    # the oscillation is a PHASE modulation: |echo| is constant to the R^-2 modulation of +-2 x_r / R, the phase moves by +-beta
    beta = 4.0 * math.pi * 3.0e-3 / LAM_CW
    ph = np.angle(echo.y * np.exp(-1j * np.mean(np.unwrap(np.angle(echo.y)))))
    assert np.max(np.abs(ph)) == pytest.approx(beta, rel=2e-2)
    assert (np.max(np.abs(echo.y)) - np.min(np.abs(echo.y))) / np.mean(np.abs(echo.y)) == pytest.approx(4.0 * 3.0e-3 / 1.5, rel=2e-2)   # amplitude ~ R^-2: relative swing 4 x_r / R


def test_envelope_window_is_the_helper_window_scaled_and_the_echo_has_the_carrier_phase():
    st = K.scaled_saw(*K.static(0.9, 0.7, 0.9))
    res = K.run6(st)
    w0 = C.echo_envelope_window(st, 8000.0, 512)                                                # the facade's helper (A0c), integrated mode: the same scene
    pd = B.plot_data("s4.signals", st, res, {"signal_view": "envelope_window", "window_fs_hz": 8000.0, "window_n_samples": 512, "window_t0_s": float(w0["t_s"][0])})
    assert pd.status == "EVALUATED" and pd.view == "envelope_window"
    inc = pd.trace("incident " + tname(st, "t1"))
    a_t = K.incident_amplitude_closed_form(st, 0.9)
    assert np.array_equal(inc.x, w0["t_s"])
    assert np.max(np.abs(inc.y / a_t - w0["echo_envelopes"][0])) < 1e-12                          # the delayed UNIT transmit envelope (helper) x a_t (range equation closed form)
    echo = pd.trace("echo " + tname(st, "t1"))
    a_b = K.echo_amplitude_closed_form(st, 0.9, 0.7)
    tau = w0["delays_s"][0]
    assert np.allclose(tau, 2.0 * 0.9 / 1000.0, rtol=1e-12, atol=0.0)                            # tau = 2 R / c with the scaled c = 1000 m/s
    pred = a_b * np.exp(1j * 0.9) * w0["echo_envelopes"][0] * np.exp(-2j * np.pi * w0["f_c_hz"] * tau) * np.exp(1j * st.tx.phase_rad)
    ok = np.isfinite(echo.y)
    assert ok.sum() > 400
    assert np.max(np.abs(echo.y[ok] - pred[ok])) < 1e-9 * a_b                                    # EMPIRICAL: 2e-12 relative measured (carrier phase 2 pi f_c tau = 34 rad)
    assert pd.value("window_fs_hz") == 8000.0 and pd.value("window_duration_s") == pytest.approx(512 / 8000.0, rel=1e-14)
    assert any("SEPARATE" in n for n in pd.notes)                                               # the two amplitude scales are never merged
    assert [p.ylabel for p in pd.panels] == ["incident wave", "echo (real)"] and len(pd.panels) == 2


def test_rf_waveform_view_equals_the_accepted_stage_3_2_echo_wave():
    st = K.scaled_saw(*K.static(0.9, 0.7, 0.9))
    res = K.run6(st)
    pd = B.plot_data("s4.signals", st, res, {"signal_view": "rf_waveform"})
    assert pd.status == "EVALUATED" and pd.view == "rf_waveform"
    echo = pd.trace("echo " + tname(st, "t1"))
    assert echo.kind == "physical_real"
    scene = T.d_scene(st)
    eq = req.RadarEquation(scene.build_chain(), etg.PointTarget(0.9, 0.7 * np.exp(0.9j)), 1.0, st.propagation.c_mps)
    fs = pd.value("window_fs_hz")
    assert fs == pytest.approx(16.0 * scene.waveform.f_max, rel=1e-14)
    w = eq.echo_wave(echo.x, fs, True, phi0=scene.phi0, model=scene.phase_model)                # radar_equation.RadarEquation.echo_wave: a_b cos(phi_echo(t)), accepted Stage 3.2
    ok = np.isfinite(echo.y)
    assert ok.sum() > 900
    assert np.max(np.abs(w[ok] - echo.y[ok])) < 1e-13 * eq.wave_amplitude_at_radar              # EMPIRICAL: 4e-14 relative measured (1.6e-16 absolute at a_b = 3.9e-3)
    inc = pd.trace("incident " + tname(st, "t1"))
    assert np.nanmax(np.abs(inc.y)) <= K.incident_amplitude_closed_form(st, 0.9) * (1.0 + 1e-12)
    assert np.nanmax(np.abs(inc.y)) > 0.99 * K.incident_amplitude_closed_form(st, 0.9)
    coh = pd.trace("coherent sum")
    assert np.allclose(coh.y[ok], echo.y[ok], rtol=0, atol=1e-15)                                # one target: the coherent sum IS the echo
    with pytest.raises(L.LabRefusal):
        B.plot_data("s4.signals", st, res, {"window_n_samples": 8})


def test_two_echoes_interfere_with_the_closed_form_of_two_phasors():
    lam = LAM_CW
    st = K.cw(*K.static(1.5, 0.7, 0.9), ("targets[t1].name", "a"))
    t2 = dataclasses.replace(L.TargetSpec(), id="t2", name="b", motion="static", range_m=1.5 + lam / 8.0, osc_amplitude_m=0.0, reflection_mag=0.7, reflection_phase_rad=0.9, rcs_m2=1.0)
    st = L.add_target(st, t2)
    pd = B.plot_data("s4.signals", st, K.run6(st), {"signal_view": "phasor_record"})
    za, zb = pd.trace("echo t1 (a)").y, pd.trace("echo t2 (b)").y
    coh = pd.trace("coherent sum").y
    assert np.max(np.abs(coh - (za + zb))) < 1e-15                                               # the coherent phasor is the sum of the echo phasors
    a1, a2 = K.echo_amplitude_closed_form(st, 1.5, 0.7), K.echo_amplitude_closed_form(st, 1.5 + lam / 8.0, 0.7)
    dl = 4.0 * math.pi * (lam / 8.0) / lam                                                       # L1 - L2 = 4 pi (R1 - R2) / lambda = -pi/2 ... sign irrelevant to cos
    p_coh = 0.5 * np.abs(coh) ** 2
    expect = 0.5 * a1 * a1 + 0.5 * a2 * a2 + a1 * a2 * math.cos(dl)                              # Q1 + Q2 + 2 sqrt(Q1 Q2) cos(L1 - L2)
    assert np.max(np.abs(p_coh - expect)) < 1e-9 * expect


# ============================================================================== instantaneous frequencies
def test_offset_is_the_project_sign_of_the_stage_3_offset_and_minus_S_tau_on_a_ramp():
    st = K.scaled_saw(*K.static(0.9, 1.0, 0.0))
    res = K.run6(st)
    pd = B.plot_data("s4.inst_freq", st, res)
    s3 = ems.simulate(T.d_scene(st), T.d_grid(st)[0]).stage3
    off = pd.trace("f_echo - f_TX " + tname(st, "t1"))
    assert np.array_equal(off.y, -s3.frequency_offsets_hz[0], equal_nan=True)                    # the project sign is the opposite of the Stage 3 offset f_TX - f_echo
    g = st.generator
    S = g.bandwidth_hz / g.chirp_s
    tau = 2.0 * 0.9 / 1000.0
    t = off.x
    tl = np.mod(t, g.t_rep_s)
    inner = (tl > 1.5 * tau) & (tl < g.chirp_s - 1.0e-6) & np.isfinite(off.y)
    assert inner.sum() > 1000
    assert np.max(np.abs(off.y[inner] + S * tau)) < 1e-9 * S * tau                               # DERIVED: f(t) - f(t - tau) of 1-5 kHz numbers: rounding ~1e-12 Hz
    assert np.all(off.y[inner] < 0.0)                                                            # a static target on a rising ramp: the echo is BELOW the transmitted frequency
    model = pd.trace("-S tau " + tname(st, "t1") + " (model)")
    assert model.kind == "model_prediction" and np.max(np.abs(model.y - (-S * tau))) < 1e-9 * S * tau
    assert pd.value("slope_hz_per_s") == pytest.approx(S, rel=1e-14) and pd.derived["minus_S_tau_first_hz"].status == "MODEL"
    fd = pd.trace("f_D " + tname(st, "t1"))
    assert fd.kind == "ground_truth" and np.all(fd.y == 0.0)                                      # a static target: no Doppler shift
    ab = B.plot_data("s4.inst_freq", st, res, {"view": "absolute"})
    ftx, fe = ab.trace("f_TX (incident wave)"), ab.trace("f_echo " + tname(st, "t1"))
    assert np.array_equal(ftx.y, s3.tx_frequency_hz) and np.array_equal(fe.y, s3.tx_frequency_hz - s3.frequency_offsets_hz[0], equal_nan=True)
    assert len(ab.panels) == 1


def test_cw_offset_is_the_doppler_shift_and_triangle_has_no_ramp_model():
    st = K.tone_state(5)
    pd = B.plot_data("s4.inst_freq", st, K.run6(st))
    off = pd.trace("f_echo - f_TX " + tname(st, "t1"))
    assert np.max(np.abs(off.y - (-0.2))) < 1e-9 * 0.2                                           # f_D = -2 v / lambda = -0.2 Hz; exact vs first order: v / c = 4e-11
    assert pd.derived["slope_model"].status == "NOT_EVALUATED"
    sti = K.scaled_tri_multi()
    pdt = B.plot_data("s4.inst_freq", sti, K.run6(sti))
    assert pdt.derived["slope_model"].status == "NOT_EVALUATED" and not any("(model)" in n for n in pdt.trace_names())
    assert len([n for n in pdt.trace_names() if n.startswith("f_echo - f_TX")]) == 3


# ============================================================================== spectra
def test_a_bin_centred_doppler_line_reads_the_mean_amplitude_for_every_window():
    st = K.tone_state(5)
    res = K.run6(st)
    nm = "echo " + tname(st, "t1")
    z = res["B4"].objects["echoes"].stage3
    amp = z.amplitudes[0]
    for window in ("rectangular", "hann", "hamming", "blackman"):
        pd = B.plot_data("s4.spectra", st, res, {"window": window})
        sp = pd.trace(nm)
        k = int(np.argmax(sp.y))
        w_ = dw.make_window(window, amp.size)
        assert sp.x[k] == pytest.approx(-0.2, abs=1e-12)                                          # the Doppler line is bin 5 of 1000 at 40 Hz
        assert sp.y[k] == pytest.approx(float(np.sum(w_ * amp) / np.sum(w_)), rel=1e-7), window   # DERIVED: coherent-gain normalisation reads the WINDOW-WEIGHTED mean amplitude; the phase is linear to 6e-9 rad
        assert sp.y[k] == pytest.approx(float(np.mean(amp)), rel=2e-5)                            # and the plain mean to the curvature of R^-2 (6 x^2 with x = 0.3 %: EMPIRICAL 4.6e-6 for Hann)
        assert pd.value("t1.line_frequency_hz") == pytest.approx(-0.2, abs=1e-12) and pd.value("window") == window
    zz = amp * np.exp(-1j * z.phase_lags_rad[0])
    w = dw.make_window("hann", zz.size)
    direct = dsp.amplitude_spectrum(zz, 40.0, w, onesided=False, shifted=True)                  # the engine's own spectrum of the independently evaluated record
    pdh = B.plot_data("s4.spectra", st, res)
    assert np.array_equal(pdh.trace(nm).y, np.abs(direct.complex_values)) and np.array_equal(pdh.trace(nm).x, direct.freq_hz)
    assert pdh.value("resolution_hz") == pytest.approx(0.04, rel=1e-14) and pdh.value("enbw_bins") == pytest.approx(1.5, rel=1e-3)   # 1 / T_obs; Hann ENBW 1.5 bins
    padded = B.plot_data("s4.spectra", st, res, {"n_fft": 4000})
    assert padded.value("resolution_hz") == pytest.approx(0.04, rel=1e-14) and padded.value("grid_spacing_hz") == pytest.approx(0.01, rel=1e-14)   # zero padding never improves the resolution
    assert padded.value("n_fft") == 4000 and padded.trace(nm).x.size == 4000
    cut = B.plot_data("s4.spectra", st, res, {"n_fft": 500})                                    # truncation is refused by the engine, never a silent clamp
    assert cut.status == "REFUSED" and cut.reasons[0].parameter == "n_fft"
    db = B.plot_data("s4.spectra", st, res, {"scale": "db"})
    assert db.trace(nm).y_unit == "dB" and np.max(db.trace(nm).y) == pytest.approx(0.0, abs=1e-12)    # dB relative to the largest peak shown


def test_the_sidebands_of_the_phase_modulated_echo_are_the_bessel_ratio():
    st = K.cw()                                                                                 # 0.2 Hz, x_r = 3 mm, 25 s = 5 whole mechanical periods, f_m = 5 bins
    pd = B.plot_data("s4.spectra", st, K.run6(st))
    beta = 4.0 * math.pi * 3.0e-3 / LAM_CW
    exact_db = 20.0 * math.log10(special.jv(1, beta) / special.jv(0, beta))                      # scipy: J1(beta) / J0(beta)
    assert exact_db == pytest.approx(-16.33, abs=0.01)                                           # the figure quoted in the teaching text
    assert pd.value("t1.sideband_measured_db") == pytest.approx(exact_db, abs=0.02)             # EMPIRICAL: 0.001 dB measured (amplitude ~R^-2 modulation of 0.4 % is second order)
    model = pd.value("t1.sideband_small_angle_model_db")
    assert model == pytest.approx(20.0 * math.log10(beta / 2.0), rel=1e-12) and pd.derived["t1.sideband_small_angle_model_db"].status == "DERIVED_CONDITIONAL"
    assert 0.05 < abs(model - exact_db) < 0.15                                                   # the small-angle model is 0.1 dB off at beta = 0.30: conditional, not exact
    sp = pd.trace("echo " + OSC)
    f0 = sp.x[int(np.argmax(sp.y))]
    assert f0 == 0.0
    for sign in (+1, -1):                                                                        # lines at +-f_m = +-5 bins
        k = int(np.argmin(np.abs(sp.x - sign * 0.2)))
        assert sp.y[k] / np.max(sp.y) == pytest.approx(special.jv(1, beta) / special.jv(0, beta), rel=2e-3)
    fast = K.cw(("record.n_samples", 60))                                                       # 1.5 s record: f_m < 3 bins of resolution 0.67 Hz: not resolved
    pf = B.plot_data("s4.spectra", fast, K.run6(fast))
    assert pf.derived["t1.sideband_measured_db"].status == "NOT_EVALUATED"


def test_envelope_window_spectra_equal_the_engine_spectrum_of_the_plotted_signals():
    st = K.scaled_saw(*K.static(0.9, 0.7, 0.9))
    res = K.run6(st)
    opts = {"window_fs_hz": 8000.0, "window_n_samples": 512, "window": "hann", "masked": "refuse"}
    sg = B.plot_data("s4.signals", st, res, {"window_fs_hz": 8000.0, "window_n_samples": 512, "signal_view": "envelope_window"})
    sp = B.plot_data("s4.spectra", st, res, dict(opts, masked="placeholder_zero"))
    assert sp.status == "EVALUATED" and sp.view == "envelope_window" and sp.figures() == (0,) and len(sp.panels) == 2
    echo = sg.trace("echo " + tname(st, "t1")).y
    assert np.isfinite(echo).all()                                                              # the default window start (record start + 2 tau) holds no masked instant
    w = dw.make_window("hann", 512)
    d = dsp.amplitude_spectrum(echo, 8000.0, w, onesided=False, shifted=True)
    assert np.array_equal(sp.trace("echo " + tname(st, "t1")).y, np.abs(d.complex_values))
    inc = sp.trace("incident " + tname(st, "t1"))
    assert inc.x_unit == "Hz" and np.max(inc.y) > 0.0
    amp = sp.trace("echo " + tname(st, "t1")).y
    f = sp.trace("echo " + tname(st, "t1")).x
    g = st.generator
    f_c = g.f0_hz + g.bandwidth_hz / 2.0
    inside = (f >= -g.bandwidth_hz / 2.0 - 100.0) & (f <= g.bandwidth_hz / 2.0 + 100.0)
    assert float(np.sum(amp[inside] ** 2)) > 0.9 * float(np.sum(amp ** 2))                      # the envelope of the swept signal occupies the sweep band about the band centre
    assert f_c == 3000.0


# ============================================================================== coverage of motions and waveforms
@pytest.mark.parametrize("preset", ["ref_cw_iq_single_lab_noif", "ref_sawtooth_iq_single_scaled_noif", "ref_triangle_iq_multi_scaled_noif", "ref_sfcw_iq_multi_scaled_noif", "ref_cw_real_multi_lab_noif"])
def test_every_scope_4_plot_is_evaluated_for_each_waveform_and_motion(preset):
    st = T.short(T.preset(preset), 30)
    res = K.run6(st)
    kinds = {t.motion for t in st.targets.enabled}
    assert preset.endswith("single_lab_noif") or kinds >= {"oscillating", "static", "constant_velocity"} or "single" in preset
    for pid in B.PLOT_IDS["B4"]:
        pd = B.plot_data(pid, st, res)
        assert pd.status == "EVALUATED", (preset, pid, pd.reasons)
        assert pd.formulation == res["B4"].formulation
        names = pd.trace_names()
        assert len(set(names)) == len(names)
    pos = B.plot_data("s4.position", st, res)
    for t in st.targets.enabled:
        d = pos.trace("d " + tname(st, t.id))
        if t.motion == "static":
            assert np.all(d.y == 0.0)
        elif t.motion == "constant_velocity":
            assert np.all(np.diff(d.y) > 0) == (t.velocity_mps > 0)                                # v > 0 is RECEDING: the displacement grows
    vel = B.plot_data("s4.velocity_doppler", st, res)
    for t in st.targets.enabled:
        fd = vel.trace("f_D " + tname(st, t.id)).y
        v = vel.trace("v " + tname(st, t.id)).y
        big = np.abs(v) > 0.1 * np.max(np.abs(v)) if np.max(np.abs(v)) > 0 else np.zeros(v.shape, dtype=bool)
        assert np.all(np.sign(fd[big]) == -np.sign(v[big]))                                       # f_D = -2 v / lambda: opposite signs (away from v = 0: f_D uses v at the REFLECTION instant)
