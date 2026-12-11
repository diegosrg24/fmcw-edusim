"""A1b -- review fix pass of fmcwsim/lab_compute_b.py (scopes 4-6): each test pins ONE reviewer finding against an INDEPENDENT oracle (closed forms, scipy Bessel functions, direct fmcwsim calls,
the canonical generator read from lab_core.default_state). Tolerances are DERIVED (stated) or EMPIRICAL (measured value stated). SYNTHETIC.

sci-F1   isolated mode: wavelength / band centre / view default / oscillation figures come from the scene the block RAN ON (the canonical generator), not from the user's generator
sci-F2   the sideband readout is relative to the CARRIER line (mean frequency offset), not the largest bin (beta > 1.435: a sideband is the largest line)
sci-F3   the geometry is the horizontal projection (a target at elevation el is drawn at R cos el) and says so
sci-F4   one name per first-order peak Doppler basis (band centre in the plot, lowest frequency in the table)
sci-F5   the survivors of the reviewer mutants: dB factor, theta_LO sign (two places), port noise line impedance, port-plane coherent power, real-channel lines at +-f
ped-F05  the two-line image readout exists only for ONE constant-frequency tone (CW), never on a comb
ped-F06  a repeated-ramp scene opens its time plots on two repetitions (full arrays kept); ped-F07 the snapshot figures of the short window
"""
import dataclasses
import math

import numpy as np
import pytest
from scipy import special

import test_lab_compute_b_common as K
from fmcwsim import lab_core as L
from fmcwsim import lab_chain as C
from fmcwsim import lab_compute_b as B
from fmcwsim import ext_mixer as em

T = K.T
C0 = K.C0
K_B = 1.380649e-23
OSC = "t1 (oscillating target)"
LAM_CW = C0 / 2.4e9


def canonical_fc(state):
    """The band centre of the CANONICAL generator of the scale (lab_core.default_state), read independently of lab_compute_b."""
    g = L.default_state(state.scale).generator
    return g.f0_hz + 0.5 * g.bandwidth_hz


# ============================================================================== sci-F1: isolated mode
def test_isolated_mode_uses_the_canonical_band_for_the_first_order_doppler_the_beta_and_the_view_default():
    user_f0 = 2.0e9                                                                              # NOT the canonical band centre (2.4 GHz): the CW preset with another carrier
    iso = L.set_field(K.cw().with_mode("isolated"), "generator.f0_hz", user_f0)
    integ = L.set_field(K.cw(), "generator.f0_hz", user_f0)
    fc = canonical_fc(iso)
    assert fc == pytest.approx(2.4e9, rel=1e-15)
    tg = iso.targets.by_id("t1")
    t_axis = None
    for st, lam in ((iso, C0 / fc), (integ, C0 / user_f0)):                                       # isolated: the canonical band centre; integrated: the user's generator
        res = K.run6(st)
        pv = B.plot_data("s4.velocity_doppler", st, res)
        fo = pv.trace("-2v/lambda " + OSC + " (first order)")
        t_axis = fo.x
        arg = 2.0 * np.pi * tg.osc_frequency_hz * t_axis + tg.osc_phase_rad
        v_cf = 2.0 * np.pi * tg.osc_frequency_hz * tg.osc_amplitude_m * np.cos(arg)               # closed form of the trajectory R = R_m + x_r sin(arg)
        peak = 2.0 * np.pi * tg.osc_frequency_hz * tg.osc_amplitude_m * 2.0 / lam
        assert np.max(np.abs(fo.y + 2.0 * v_cf / lam)) < 1e-9 * peak                              # DERIVED: v from E3b agrees with the closed form to 1e-12 relative
        beta = 4.0 * math.pi * tg.osc_amplitude_m / lam
        assert pv.value("t1.phase_excursion_rad") == pytest.approx(beta, rel=1e-12)
        assert pv.value("t1.peak_doppler_first_order_band_centre_hz") == pytest.approx(beta * tg.osc_frequency_hz, rel=1e-12)
        sp = B.plot_data("s4.spectra", st, res, {"signal_view": "phasor_record"})
        assert sp.value("t1.sideband_small_angle_model_db") == pytest.approx(20.0 * math.log10(beta / 2.0), rel=1e-12)
        dq = B.derived_quantities_s4(st, res)
        assert dq["t1.peak_doppler_hz"].value == pytest.approx(beta * tg.osc_frequency_hz, rel=1e-12)
    sg_iso = B.plot_data("s4.signals", iso, K.run6(iso))
    sg_int = B.plot_data("s4.signals", integ, K.run6(integ))
    assert sg_iso.view == "envelope_window" and sg_int.view == "phasor_record"                    # the B4 scene of the isolated study is the canonical SAWTOOTH, whatever the user's generator is
    exact = B.plot_data("s4.velocity_doppler", iso, K.run6(iso)).value("t1.peak_doppler_exact_hz")
    ov = B.plot_data("s4.velocity_doppler", iso, K.run6(iso)).trace("-2v/lambda " + OSC + " (first order)")
    ratio = float(np.max(np.abs(ov.y))) / exact
    assert 0.90 < ratio < 1.0                                                                    # band-centre lambda against the exact instantaneous-carrier Doppler of the ramp (0.95 measured), NOT 0.79


def test_the_isolated_note_is_printed_once():
    iso = K.cw().with_mode("isolated")
    for pid in ("s4.signals", "s5.echoes_sum", "s6.iq_traces"):
        pd = B.plot_data(pid, iso, K.run6(iso))
        iso_notes = [n for n in pd.notes if n.startswith("ISOLATED")]
        assert len(iso_notes) == 1 and not iso_notes[0].startswith("ISOLATED study: ISOLATED study")


# ============================================================================== sci-F2: carrier line of the sideband readout
@pytest.mark.parametrize("xr_mm", [3.0, 12.0, 14.3, 18.0, 20.0])
def test_the_sideband_readout_is_relative_to_the_carrier_even_when_a_sideband_is_the_largest_line(xr_mm):
    st = K.cw(("targets[t1].osc_amplitude_m", xr_mm * 1.0e-3))                                    # 0.2 Hz, 25 s = 5 whole periods: f_m = 5 bins
    pd = B.plot_data("s4.spectra", st, K.run6(st))
    beta = 4.0 * math.pi * xr_mm * 1.0e-3 / LAM_CW
    exact_db = 20.0 * math.log10(abs(special.jv(1, beta) / special.jv(0, beta)))                  # scipy: |J1(beta) / J0(beta)|, may be positive (a sideband above the carrier)
    assert pd.value("t1.sideband_measured_db") == pytest.approx(exact_db, abs=0.03)                # EMPIRICAL: 0.0008 ... 0.017 dB measured (the R^-2 amplitude modulation 2 x_r / R = 2.7 % is second order)
    assert pd.value("t1.carrier_line_hz") == 0.0                                                 # the carrier is the line at the mean frequency offset (zero for a vibration)
    if beta > 1.435:                                                                             # J1 > J0: the largest bin is a first sideband, not the carrier
        assert abs(pd.value("t1.line_frequency_hz")) == pytest.approx(0.2, abs=1e-12) and pd.value("t1.sideband_measured_db") > 0.0


# ============================================================================== sci-F3: geometry projection
def test_the_geometry_is_the_horizontal_projection_and_says_so():
    el, az, r = 40.0, 20.0, 1.5
    st = K.cw(*K.static(r), ("targets[t1].azimuth_deg", az), ("targets[t1].elevation_deg", el))
    pd = B.plot_data("s4.geometry", st, None)
    circle = pd.trace("t1 (oscillating target)")
    centre = complex(np.mean(circle.y[:-1]))
    assert abs(centre) == pytest.approx(r * math.cos(math.radians(el)), rel=1e-12)               # the marker is at R cos(el), not at R
    assert pd.value("t1.drawn_distance_m") == pytest.approx(r * math.cos(math.radians(el)), rel=1e-12)
    ring = pd.trace("t1 (oscillating target) range")
    assert np.max(np.abs(np.abs(ring.y) - r)) < 1e-14                                            # the range circle keeps the TRUE radius R
    assert abs(centre) < r * 0.8                                                                 # so the marker lies inside its ring
    assert any("HORIZONTAL PROJECTION" in n and "R cos(el)" in n for n in pd.notes) and not any("distances and angles are true" in n for n in pd.notes)
    flat = K.cw(*K.static(r), ("targets[t1].azimuth_deg", az), ("targets[t1].elevation_deg", 0.0))
    assert B.plot_data("s4.geometry", flat, None).value("t1.drawn_distance_m") == pytest.approx(r, rel=1e-12)   # equal to R only at zero elevation


# ============================================================================== sci-F4: one name per basis
def test_the_first_order_peak_doppler_has_one_name_per_basis():
    st = L.default_state()                                                                       # lab-class sawtooth 2.1475 ... 2.6525 GHz, the 0.2 Hz oscillation of 3 mm
    res = K.run6(st)
    tg = st.targets.by_id("t1")
    vpk = 2.0 * math.pi * tg.osc_frequency_hz * tg.osc_amplitude_m
    f_low, f_c = st.generator.f0_hz, st.generator.f0_hz + 0.5 * st.generator.bandwidth_hz
    pv = B.plot_data("s4.velocity_doppler", st, res)
    assert "t1.peak_doppler_first_order_hz" not in pv.derived
    assert pv.value("t1.peak_doppler_first_order_band_centre_hz") == pytest.approx(2.0 * vpk * f_c / C0, rel=1e-12)
    tbl = B.derived_quantities_s4(st, res)
    assert tbl["t1.peak_doppler_first_order_hz"].value == pytest.approx(2.0 * vpk * f_low / C0, rel=1e-12)       # the B4 table value: lambda_0 = c / lowest frequency
    assert tbl["t1.peak_doppler_hz"].value == pytest.approx(2.0 * vpk * f_c / C0, rel=1e-12)                      # the oscillation figures: the band centre
    assert tbl["t1.peak_doppler_first_order_hz"].value != tbl["t1.peak_doppler_hz"].value                         # they differ on a ramp (11.8 %): the names say which
    exact = pv.value("t1.peak_doppler_exact_hz")
    assert 2.0 * vpk * f_low / C0 < exact <= 2.0 * vpk * (f_low + st.generator.bandwidth_hz) / C0 * (1.0 + 2.5e-4)  # DERIVED: the exact Doppler follows f(t_tx) of the ramp (sampled peak: 1.2e-4 low)


def test_the_delay_modulation_of_the_beat_is_s_times_the_delay_swing_and_exceeds_the_doppler_swing_at_0_2_hz():
    st = L.default_state()
    res = K.run6(st)
    pd = B.plot_data("s4.inst_freq", st, res)
    S = st.generator.bandwidth_hz / st.generator.chirp_s
    tg = st.targets.by_id("t1")
    expect = S * 2.0 * tg.osc_amplitude_m / C0                                                   # S (tau_max - tau_min) / 2 = S 2 x_r / c
    assert pd.value("t1.delay_modulation_beat_hz") == pytest.approx(expect, rel=5e-3)           # DERIVED: the sampled extrema miss the peak by 1 - cos(pi f_m / f_s) = 1.2e-4 (+ the 5 ns retarded-time shift)
    assert pd.derived["t1.delay_modulation_beat_hz"].status == "MODEL"
    assert pd.value("t1.delay_modulation_beat_hz") > 5.0 * pd.value("t1.doppler_peak_hz")        # 0.505 Hz against 0.067 Hz: the delay term is the larger one at 0.2 Hz


# ============================================================================== sci-F5: the survivors of the reviewer mutants
def test_the_db_scale_is_20_log10_of_the_amplitude_ratio_to_the_largest_peak():
    st = K.tone_state(5)
    res = K.run6(st)
    lin = B.plot_data("s6.spectra", st, res, {"inputs": False})
    db = B.plot_data("s6.spectra", st, res, {"inputs": False, "scale": "db"})
    y, d = lin.trace("z = I + jQ").y, db.trace("z = I + jQ").y
    expect = 20.0 * np.log10(np.maximum(y / np.max(y), 1.0e-8))                                  # the display floor is 160 dB below the peak
    assert np.max(np.abs(d - expect)) < 1e-9 and d.max() == pytest.approx(0.0, abs=1e-12)
    k = int(np.argmax(y))
    ratio_db = 20.0 * math.log10(float(np.partition(y, -2)[-2]) / float(y[k]))                    # the second largest bin against the peak: read off both traces below
    assert d[np.argsort(y)[-2]] == pytest.approx(ratio_db, abs=1e-9) and ratio_db < -3.0            # (20 log10, not 10 log10: a ratio of 0.5 would read -6.02 dB, not -3.01 dB)
    p4 = K.cw()
    sp = B.plot_data("s4.spectra", p4, K.run6(p4), {"scale": "db"})
    sl = B.plot_data("s4.spectra", p4, K.run6(p4))
    yl, yd = sl.trace("echo " + OSC).y, sp.trace("echo " + OSC).y
    peak = max(float(np.max(t.y)) for t in sl.traces())
    assert np.max(np.abs(yd - 20.0 * np.log10(np.maximum(yl / peak, 1.0e-8)))) < 1e-9


def test_a_nonzero_lo_phase_enters_the_rf_to_lo_phase_and_the_lo_waveform_with_its_sign():
    theta = 0.9
    st = T.setp(K.cw(*K.static(1.5, 0.7, 0.9)), [("mixer.model", "multiplier"), ("mixer.k_m_per_v", 2.0), ("mixer.lo_amplitude_v", 0.5), ("mixer.lo_phase_rad", theta)])
    res = K.run6(st)
    rl = B.plot_data("s6.rf_lo", st, res)
    r5 = em.simulate(T.d_mixer_config(st), T.d_grid(st)[0])
    ph = rl.trace("arg(RF) - theta_LO (coherent)")
    assert np.array_equal(ph.y, r5.coherent_rf_phasor_v * np.exp(-1j * theta))                   # the phase of RF RELATIVE to the LO: arg(RF) - theta_LO
    d = np.angle(ph.y / r5.coherent_rf_phasor_v)
    assert np.max(np.abs(d + theta)) < 1e-12 and rl.value("lo_phase_rad") == theta                # -theta, not +theta
    ref = np.angle(ph.y)
    assert np.max(np.abs(np.angle(np.exp(1j * (ref - (np.angle(r5.coherent_rf_phasor_v) - theta)))))) < 1e-12


@pytest.mark.parametrize("theta,rx_delay,lo_delay", [(0.9, 0.0, 0.0), (-0.6, 3.0e-4, 1.0e-4)])
def test_the_rf_rate_lo_carries_theta_with_its_sign_in_the_product_identity(theta, rx_delay, lo_delay):
    st = T.setp(T.preset(K.SCALED_SAW_REAL), [("record.fs_hz", 100000.0), ("record.n_samples", 2450), ("record.t0_s", 5.0e-4), ("mixer.output", "total"), ("mixer.rx_delay_s", rx_delay),
                                              ("mixer.lo_delay_s", lo_delay), ("mixer.lo_phase_rad", theta)] + K.static(0.9, 0.7, 0.9))
    res = C.ChainRunner().run(st, "B6", explicit=True)
    pd = B.plot_data("s6.rf_lo", st, res, {"signal_view": "rf_waveform", "window_fs_hz": 100000.0, "window_n_samples": 2450, "window_t0_s": 5.0e-4})
    rf, lo = pd.trace("v_RF(t)"), pd.trace("v_LO(t)")
    tot = res["B6"].array("if_v")
    prod = st.mixer.k_m_per_v * rf.y * lo.y
    m = np.isfinite(tot) & np.isfinite(prod)
    assert m.sum() > 2000 and st.mixer.lo_phase_rad == theta
    assert np.max(np.abs(tot[m] - prod[m])) < 1e-11 * np.max(np.abs(tot[m]))                      # EMPIRICAL (1e-13 measured): v_IF = k_m v_RF v_LO with v_LO = A cos(phi + theta_LO); the wrong sign gives O(1)
    r = em.simulate(T.d_mixer_config(st), T.d_grid(st)[0])
    assert np.array_equal(tot[np.isfinite(tot)], r.if_v[np.isfinite(r.if_v)])


def test_the_port_noise_line_uses_the_reference_impedance_and_the_output_line_the_chain_one_with_a_transformer():
    from test_lab_compute_b_s5 import nbb3, G_TOT
    st = nbb3(*K.static(1.5, 0.7, 0.9))                                                          # 1:4 transformer: R_M = 200 ohm against R_ref = 50 ohm
    pd = B.plot_data("s5.before_after", st, K.run6(st))
    t_rx = (10.0 ** 0.2 - 1.0) * 290.0 + (10.0 ** 0.3 - 1.0) * 290.0 / 100.0
    n_in = K_B * (290.0 + t_rx) * 600.0e6
    port, out = pd.trace("noise rms at the port (budget)").y, pd.trace("noise rms at the output (budget)").y
    assert np.all(port == port[0]) and port[0] == pytest.approx(math.sqrt(n_in * 50.0), rel=1e-12)       # sqrt(N_in R_ref): the source-referred line, R_ref = 50 ohm
    assert out[0] == pytest.approx(math.sqrt(G_TOT * n_in * 200.0), rel=1e-12)                    # sqrt(G N_in R_M), R_M = 200 ohm
    assert out[0] / port[0] == pytest.approx(math.sqrt(G_TOT * 200.0 / 50.0), rel=1e-12)


def test_the_port_plane_coherent_power_is_the_delivered_power_not_the_output_power():
    from test_lab_compute_b_s5 import nbb3, G_TOT
    r, gam = 1.5, 0.7
    st = nbb3(*K.static(r, gam, 0.9))
    res = K.run6(st)
    a_b = K.echo_amplitude_closed_form(st, r, gam)
    p_del = 0.5 * a_b * a_b * LAM_CW ** 2 * 10.0 / (4.0 * math.pi)                                # Q_b A_e0, A_e0 = lambda^2 G_r / 4 pi
    port = B.plot_data("s5.echoes_sum", st, res, {"plane": "port", "quantity": "power", "mode": "coherent"}).trace("coherent sum")
    outp = B.plot_data("s5.echoes_sum", st, res, {"plane": "output", "quantity": "power", "mode": "coherent"}).trace("coherent sum")
    assert np.max(np.abs(port.y - p_del)) < 1e-12 * p_del                                         # one target: the coherent port power is the delivered power
    assert np.max(np.abs(outp.y - G_TOT * p_del)) < 1e-12 * G_TOT * p_del                         # and the output one is 17 dB higher
    assert port.y[0] / outp.y[0] == pytest.approx(1.0 / G_TOT, rel=1e-12)


def test_the_real_channel_marks_a_pair_of_expected_lines_and_the_quadrature_channel_one():
    st_re, st_iq = K.tone_state(5, 200.0, ("mixer.architecture", "real")), K.tone_state(5, 200.0)
    xs = {}
    for nm, st in (("re", st_re), ("iq", st_iq)):
        sp = B.plot_data("s6.spectra", st, K.run6(st), {"inputs": False})
        xs[nm] = sorted(float(t.x[0]) for t in sp.traces() if t.name.startswith("expected line"))
    assert xs["iq"] == pytest.approx([-0.2]) and xs["re"] == pytest.approx([-0.2, 0.2])           # a real tone splits into +-|f_b|; the I/Q channel keeps the sign: one line at f_b = -0.2 Hz


# ============================================================================== ped-F05: the image readout needs ONE constant-frequency tone
def test_the_image_readout_is_not_evaluated_on_a_comb_and_reads_the_mirror_of_the_main_line_for_a_cw_tone():
    saw = K.scaled_saw(*K.static(0.9, 1.0, 0.0))
    ps = B.plot_data("s6.spectra", saw, K.run6(saw), {"inputs": False, "masked": "placeholder_zero"})
    assert ps.derived["image_to_signal_measured_db"].status == "NOT_EVALUATED" and "COMB" in str(ps.value("image_to_signal_measured_db"))
    assert ps.value("image_free") is True                                                        # the model says: an ideal pair has no image; the readout no longer contradicts it with -7 dB
    assert "comb member" in ps.derived["zero_hz_line_amplitude_v"].note
    ideal = K.tone_state(5)
    pi = B.plot_data("s6.spectra", ideal, K.run6(ideal), {"inputs": False})
    assert pi.value("image_free") is True and pi.value("image_to_signal_measured_db") < -100.0     # EMPIRICAL (-120 dB measured): numerical zero of an ideal quadrature pair
    assert "comb member" not in pi.derived["zero_hz_line_amplitude_v"].note
    eps = 0.0116
    imb = K.tone_state(5, 200.0, ("mixer.iq_gain_error", eps))
    pm = B.plot_data("s6.spectra", imb, K.run6(imb), {"inputs": False})
    sig = pm.trace("z = I + jQ")
    k = int(np.argmax(sig.y))
    assert pm.value("image_to_signal_measured_db") == pytest.approx(20.0 * math.log10(sig.y[int(np.argmin(np.abs(sig.x + sig.x[k])))] / sig.y[k]), abs=1e-9)   # mirror of the plotted peak over the peak


# ============================================================================== ped-F06: opening windows
def test_a_ramp_scene_opens_its_time_plots_on_two_repetitions_and_keeps_the_full_arrays():
    st = K.scaled_saw()
    res = K.run6(st)
    T_rep = st.generator.t_rep_s
    for pid in ("s6.rf_lo", "s6.mixer_out", "s6.iq_traces", "s6.iq_overlay", "s6.iq_plane"):
        pd = B.plot_data(pid, st, res)
        w = pd.default_window
        if pid == "s6.iq_plane":
            # VAL fix ped-VAL-06: the I/Q plane opens on about 5 beat cycles (5 / median |f_b|; the beat of this scene is S tau = (B / Tc) 2 R / c, plus a Doppler term of at most 0.3 %: DERIVED tolerance 1 %)
            g, tg = st.generator, st.targets.targets[0]
            assert set(w) == {0} and w[0][0] == 0.0 and w[0][1] == pytest.approx(5.0 / ((g.bandwidth_hz / g.chirp_s) * 2.0 * tg.range_m / st.propagation.c_mps), rel=0.01) and w[0][1] < 2.0 * T_rep, pid
        else:
            assert set(w) == {0} and w[0] == pytest.approx((0.0, 2.0 * T_rep), rel=1e-12), pid       # two ramp repetitions from the first instant of the record
        assert pd.value("opening_window_s") == w[0]
        assert max(float(np.max(t.x)) for t in pd.traces()) > 5.0 * w[0][1]                      # the arrays are the whole record (0.49 s here); only the OPENING window is short
    pl = B.plot_data("s6.iq_plane", st, res)
    for nm in ("start", "configured offset (gamma, kappa)"):
        x = pl.trace(nm).x
        assert x.min() >= pl.default_window[0][0] and x.max() <= pl.default_window[0][1] + 1e-15   # the markers sit inside the opening window (their x is only the selector of visible samples)
    assert dict(B.plot_data("s6.spectra", st, res, {"inputs": False}).default_window) == {}      # a frequency plot has no time window
    cw = K.cw()
    assert dict(B.plot_data("s6.iq_traces", cw, K.run6(cw)).default_window) == {}                # CW: no ramp repetition, the whole record stays
    lab = L.default_state()
    assert B.plot_data("s6.iq_traces", lab, K.run6(lab)).default_window[0] == pytest.approx((0.0, 2.0 * lab.generator.t_rep_s), rel=1e-12)   # 2 x 20 ms of the 25 s lab-class record
    gl, tl = lab.generator, lab.targets.targets[0]
    assert B.plot_data("s6.iq_plane", lab, K.run6(lab)).default_window[0][1] == pytest.approx(5.0 / ((gl.bandwidth_hz / gl.chirp_s) * 2.0 * tl.range_m / lab.propagation.c_mps), rel=0.01)   # the plane: 5 beat cycles (253 Hz: 19.8 ms)


def test_the_short_window_says_what_fraction_of_a_ramp_it_covers():
    st = L.default_state()
    res = K.run6(st)
    for pid in ("s4.signals", "s4.spectra"):
        pd = B.plot_data(pid, st, res)
        dur = pd.value("window_duration_s")
        assert pd.value("window_fraction_of_repetition") == pytest.approx(dur / st.generator.t_rep_s, rel=1e-12) and pd.value("window_fraction_of_repetition") < 1.0e-3
        assert "snapshot" in pd.derived["window_fraction_of_repetition"].note
    sg = B.plot_data("s4.signals", st, res)
    tau = 2.0 * 1.5 / C0
    assert sg.value("window_over_largest_delay") == pytest.approx(sg.value("window_duration_s") / tau, rel=2e-3)   # 1 us window against the 10 ns delay: the delay is visible


def test_an_engine_refusal_names_its_parameter_once():
    far = K.cw(("targets[t1].azimuth_deg", 179.0), ("tx.pattern", "rectangular_aperture"))
    pd = B.plot_data("s4.geometry", far, None)
    assert pd.status == "REFUSED" and pd.reasons[0].parameter == "direction"                     # the engine's named parameter (deterministic: a rear direction is outside the pattern validity)
    assert "direction: direction:" not in pd.reasons[0].text


# ============================================================================== ui-F02: the block hashes of one state are computed once
def test_the_block_hashes_of_a_state_are_computed_once_and_equal_lab_cores(monkeypatch):
    st = K.cw()
    res = K.run6(st)
    calls = []
    real = L.block_hashes

    def counting(state):
        calls.append(state)
        return real(state)

    monkeypatch.setattr(L, "block_hashes", counting)
    monkeypatch.setattr(B, "_HASH_MEMO", (None, None))
    for pid in ("s4.position", "s4.spectra", "s4.inst_freq", "s5.echoes_sum", "s6.iq_traces", "s6.iq_plane"):
        assert B.plot_data(pid, st, res).status == "EVALUATED"
    B.derived_quantities_s4(st, res), B.derived_quantities_s6(st, res)
    assert len(calls) == 1                                                                         # six plots and two derived tables on the same state: nine payload hashes ONCE
    for blk in L.BLOCKS:
        assert B._block_hash(st, blk) == real(st)[blk]                                             # the memo is lab_core's answer
    st2 = L.set_field(st, "mixer.lo_phase_rad", 0.3)
    assert B._block_hash(st2, "B6") == real(st2)["B6"] and B._block_hash(st2, "B6") != real(st)["B6"]       # another state is never answered from the memo of the previous one
    assert B.plot_data("s6.iq_traces", st2, res).status == "STALE"                                    # and the stale test still sees the changed hash


def test_the_image_readout_refuses_to_mirror_a_dc_offset_that_dominates_the_spectrum():
    st = K.tone_state(5, 200.0, ("mixer.iq_dc_offset_i_v", 1.0e-3), ("mixer.iq_gain_error", 0.0116))
    sp = B.plot_data("s6.spectra", st, K.run6(st), {"inputs": False, "window": "hann"})
    assert abs(sp.value("peak_line_hz")) < 1e-12                                                     # the 1 mV offset (0 Hz) is the largest line of the plotted spectrum, not the 0.2 Hz beat
    d = sp.derived["image_to_signal_measured_db"]
    assert d.status == "NOT_EVALUATED" and "DC offset" in d.value and "not the beat line" in d.value   # the mirror of the DC line (0 dB) is not an image of the beat
    assert sp.value("image_free") is False and sp.value("isr_db_model") == pytest.approx(-44.8, abs=0.1)   # the model value (gain error 0.1 dB) is still reported as the MODEL, apart from the readout
