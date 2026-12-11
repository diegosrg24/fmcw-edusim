"""A1b -- scope 6 (mixer and I/Q) of fmcwsim/lab_compute_b.py against INDEPENDENT oracles: the accepted E5 mixer called directly with a hand-built configuration
(test_lab_chain_common.d_mixer_config), closed forms (g V of the difference component, the lag L + Theta + theta_LO of its phase, the beat -S tau and its sign, the image ratio |b / a| of an
I/Q imbalance, the product identity cos a cos b = [cos(a - b) + cos(a + b)] / 2, the 0.2 Hz phase modulation), the engine's own image ratio, and statistical bands of a seeded noise draw.
Stationary, constant-velocity and oscillating (0.2 Hz) targets on CW, sawtooth, triangle and SFCW, I/Q and real. Tolerances are DERIVED (stated) or EMPIRICAL (measured value stated). SYNTHETIC."""
import cmath
import dataclasses
import math

import numpy as np
import pytest

import test_lab_compute_b_common as K
from fmcwsim import ext_mixer as em
from fmcwsim import iq as eiq
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_compute_b as B

T = K.T
C0, FOUR_PI = K.C0, K.FOUR_PI
LAM = C0 / 2.4e9
G_TOT_CW = 10.0 ** 1.7                                           # the CW laboratory chain: LNA +20 dB, cable -3 dB (no transformer, R_M = 50 ohm), phase stage unity
THETA_CHAIN = math.pi / 3.0
OSC = "t1 (oscillating target)"


def tname(st, tid):
    t = st.targets.by_id(tid)
    return t.id if t.name in ("", "target") else f"{t.id} ({t.name})"


def e5(st, t=None):
    """The accepted extended mixer with a HAND-BUILT configuration on the lab grid."""
    return em.simulate(T.d_mixer_config(st), T.d_grid(st)[0] if t is None else t)


def v_out_cw(st, r, gam):
    """The receive-chain output voltage of ONE static CW echo: sqrt(2 R_M G_tot P_del), P_del = Q_b lambda^2 G_r / 4 pi, from the radar equation closed form."""
    a_b = K.echo_amplitude_closed_form(st, r, gam)
    p = 0.5 * a_b * a_b * LAM ** 2 * 10.0 ** (st.rx.gain_dbi / 10.0) / FOUR_PI
    return math.sqrt(2.0 * 50.0 * G_TOT_CW * p)


def isr_closed_form_db(eps, phi):
    """The image-to-signal ratio 20 log10 |b / a| of the closed-form coefficients (with a, b): derived here (|b / a| does not depend on the sign convention of phi)."""
    a, b = iq_coefficients_closed_form(eps, phi)
    return 20.0 * math.log10(abs(b / a)), a, b


def iq_coefficients_closed_form(eps, phi):
    """(a, b) of z = a z0 + b conj(z0) for Q' = (1 + eps) Im{z0 e^{-j phi}} (the Q LO leads the I LO by pi/2 + phi: the convention of iq.IQConfig), derived here:
    a = [1 + (1 + eps) e^{-j phi}] / 2, b = [1 - (1 + eps) e^{+j phi}] / 2."""
    return (1.0 + (1.0 + eps) * cmath.exp(-1j * phi)) / 2.0, (1.0 - (1.0 + eps) * cmath.exp(1j * phi)) / 2.0


def tone(*items, k=5, rng=200.0):
    """A bin-centred Doppler tone scene (see test_lab_compute_b_common.tone_state) with extra items."""
    return K.tone_state(k, rng, *items)


# ============================================================================== the channels are the accepted E5 outputs
@pytest.mark.parametrize("preset", [K.CW, K.CW_REAL_MULTI])
def test_channels_spectra_and_phasors_equal_an_independent_e5_evaluation_bit_for_bit(preset):
    st = T.preset(preset)
    res = K.run6(st)
    r = e5(st)
    iq = r.architecture == "iq"
    tr = B.plot_data("s6.iq_traces", st, res)
    if iq:
        assert np.array_equal(tr.trace("I").y, r.i_v) and np.array_equal(tr.trace("Q").y, r.q_v)
        ov = B.plot_data("s6.iq_overlay", st, res)
        assert np.array_equal(ov.trace("|z|").y, r.magnitude_v) and np.array_equal(ov.trace("arg z (wrapped)").y, r.phase_rad)       # engine arrays, not re-derived
        z = r.i_v + 1j * r.q_v
        assert np.array_equal(ov.trace("|z|").y, np.abs(z)) and np.array_equal(ov.trace("arg z (wrapped)").y, np.angle(z))
        assert B.plot_data("s6.iq_plane", st, res).trace("z = I + jQ").y.tolist() == z.tolist()
        mo = B.plot_data("s6.mixer_out", st, res)
        assert np.array_equal(mo.trace("I").y, r.i_v) and np.array_equal(mo.trace("Q").y, r.q_v)
    else:
        assert np.array_equal(tr.trace("I (real channel)").y, r.if_v)
        assert np.array_equal(B.plot_data("s6.mixer_out", st, res).trace("IF output").y, r.if_v)
    rl = B.plot_data("s6.rf_lo", st, res)
    n = r.target_rf_phasor_v.shape[0]
    assert np.array_equal(rl.trace("RF coherent sum").y, r.coherent_rf_phasor_v)
    for i in range(n):
        assert np.array_equal(rl.trace("RF " + tname(st, st.targets.enabled[i].id)).y, r.target_rf_phasor_v[i])
    assert rl.trace("RF coherent sum").kind == "representation"                                  # a baseband-equivalent phasor, not the real RF waveform


def test_an_ideal_static_target_is_a_circle_point_of_radius_gV_at_the_phase_minus_L_Theta_theta_LO():
    r, gam, ph = 1.5, 0.7, 0.9
    st = K.cw(*K.static(r, gam, ph))
    res = K.run6(st)
    g = 10.0 ** (st.mixer.conversion_gain_db / 20.0)                                              # conversion-gain model: g = sqrt(G_c R_IF / R_RF), R_IF = R_RF = 50 ohm
    ov = B.plot_data("s6.iq_overlay", st, res)
    mag = ov.trace("|z|").y
    z0 = g * v_out_cw(st, r, gam)
    assert np.max(np.abs(mag - z0)) < 1e-12 * z0                                                  # |z| = g V (the difference component of the ideal single target)
    assert B.plot_data("s6.mixer_out", st, res).value("voltage_conversion_g") == pytest.approx(g, rel=1e-12)
    assert B.plot_data("s6.mixer_out", st, res).value("difference_peak_expected_v") == pytest.approx(z0, rel=1e-12)
    arg = ov.trace("arg z (wrapped)").y
    lag = ph - FOUR_PI * r / LAM - THETA_CHAIN - st.mixer.lo_phase_rad                           # arg z = -(L + Theta + theta_LO), L = 4 pi R / lambda - arg Gamma
    assert np.max(np.abs(np.angle(np.exp(1j * (arg - lag))))) < 1e-10                             # DERIVED: 4 pi R / lambda = 151 rad: rounding 3e-14 rad, E3b stable lag 1e-12
    assert np.all(arg > -math.pi) and np.all(arg <= math.pi)                                      # WRAPPED to (-pi, pi], never unwrapped here
    assert B.plot_data("s6.iq_overlay", st, res).value("magnitude_ripple_ratio") < 1e-12          # an ideal single target: |z| constant
    iq_tr = B.plot_data("s6.iq_traces", st, res)
    assert np.max(np.abs(iq_tr.trace("I").y - z0 * np.cos(lag))) < 1e-10 * z0 and np.max(np.abs(iq_tr.trace("Q").y - z0 * np.sin(lag))) < 1e-10 * z0
    stm = T.setp(T.short(T.preset(K.SCALED_SAW), 10), K.static(0.9, 1.0, 0.0))                    # the multiplier model: g = k_m A_LO / 2 = 0.5
    om = B.plot_data("s6.mixer_out", stm, K.run6(stm))
    assert stm.mixer.model == "multiplier" and om.value("voltage_conversion_g") == pytest.approx(stm.mixer.k_m_per_v * stm.mixer.lo_amplitude_v / 2.0, rel=1e-14)


# ============================================================================== beat sign, rotation sense and the 0.2 Hz phase modulation
def test_a_static_target_on_a_rising_ramp_has_the_negative_beat_minus_S_tau_and_turns_clockwise():
    st = K.scaled_saw(*K.static(0.9, 1.0, 0.0))
    res = K.run6(st)
    z = res["B6"].array("z_v")
    g = st.generator
    S, tau = g.bandwidth_hz / g.chirp_s, 2.0 * 0.9 / 1000.0
    d = np.angle(z[1:] * np.conj(z[:-1]))                                                         # phase increment per sample: NaN-masked instants split the record into ramp interiors
    ok = np.isfinite(d)
    tl = np.mod(res["B6"].array("t_dense_s")[:-1], g.t_rep_s)
    inner = ok & (tl > 1.5 * tau + 1.0 / st.record.fs_hz) & (tl < g.chirp_s - 2.0 / st.record.fs_hz)
    assert inner.sum() > 100
    fb = np.mean(d[inner]) / (2.0 * np.pi) * st.record.fs_hz
    assert fb == pytest.approx(-S * tau, rel=1e-9)                                                # DERIVED: unwrapped increments of a 1-5 kHz beat sampled at 8 kHz, rounding 1e-13
    assert np.max(np.abs(d[inner] - 2.0 * math.pi * (-S * tau) / st.record.fs_hz)) < 1e-9
    assert -S * tau == pytest.approx(-720.0, rel=1e-12)
    pl = B.plot_data("s6.iq_plane", st, res)
    assert pl.value("rotation_sense_plotted") == "clockwise"                                       # f_b < 0: clockwise
    assert pl.value("beat_0_hz") == pytest.approx(-S * tau, rel=1e-9) and pl.derived["beat_0_hz"].kind == "ground_truth"
    tr = B.plot_data("s6.iq_traces", st, res)
    assert tr.value("beat_0_hz") < 0.0
    sp = B.plot_data("s6.spectra", st, res, {"inputs": False, "masked": "placeholder_zero"})
    assert sp.value("t1.beat_frequency_expected_hz") == pytest.approx(-S * tau, rel=1e-9)
    assert abs(sp.value("peak_line_hz") - (-S * tau)) <= 0.5 / g.t_rep_s + sp.value("resolution_hz")     # DERIVED: a train of ramps gives a comb of spacing 1 / T_rep under the sinc envelope of one ramp interior centred at f_b: the strongest tooth is within 1 / (2 T_rep) of it


@pytest.mark.parametrize("sign", [+1, -1])
def test_a_cw_doppler_tone_turns_clockwise_when_receding_and_counter_clockwise_when_approaching(sign):
    st = tone()
    st = L.set_field(st, "targets[t1].velocity_mps", sign * st.targets.by_id("t1").velocity_mps)
    res = K.run6(st)
    pl = B.plot_data("s6.iq_plane", st, res)
    assert pl.value("rotation_sense_plotted") == ("clockwise" if sign > 0 else "counter-clockwise")        # f_D = -2 v / lambda: v > 0 receding -> clockwise
    assert (pl.value("beat_0_hz") < 0.0) == (sign > 0) and pl.value("beat_0_hz") == pytest.approx(-sign * 0.2, rel=1e-8)
    sp = B.plot_data("s6.spectra", st, res, {"inputs": False, "window": "rectangular"})
    assert sp.value("peak_line_hz") == pytest.approx(-sign * 0.2, abs=1e-12)                       # ONE line at +f_b (I/Q resolves the sign)
    z = sp.trace("z = I + jQ")
    other = z.y[int(np.argmin(np.abs(z.x - sign * 0.2)))]
    assert other < 5.0e-4 * np.max(z.y)                                                            # the mirror line is absent for an ideal quadrature (EMPIRICAL 5e-5: leakage of the 0.3 % R^-2 amplitude trend through the rectangular window)


def test_the_oscillation_is_a_phase_modulation_of_peak_beta_with_wiggles_in_I_and_Q():
    st = K.cw()                                                                                   # 0.2 Hz, x_r = 3 mm, 5 whole periods
    res = K.run6(st)
    ov = B.plot_data("s6.iq_overlay", st, res)
    beta = 4.0 * math.pi * 3.0e-3 / LAM
    arg = ov.trace("arg z (wrapped)").y
    assert (np.max(arg) - np.min(arg)) / 2.0 == pytest.approx(beta, rel=2e-2)                      # arg z = phi_0 - beta sin(theta): peak excursion beta = 0.302 rad (to the sampling of the peaks)
    z0 = float(np.mean(ov.trace("|z|").y))
    phi0 = 0.5 * (np.max(arg) + np.min(arg))
    I, Q = res["B6"].array("i_v"), res["B6"].array("q_v")
    wi, wq = (np.max(I) - np.min(I)) / 2.0, (np.max(Q) - np.min(Q)) / 2.0
    assert wi == pytest.approx(z0 * beta * abs(math.sin(phi0)), rel=0.1)                           # I ~ |z0| [cos phi0 + beta sin phi0 sin(theta)]: first order in beta (second order ~ beta / 2)
    assert wq == pytest.approx(z0 * beta * abs(math.cos(phi0)), rel=0.1)                           # Q ~ |z0| [sin phi0 - beta cos phi0 sin(theta)]
    pl = B.plot_data("s6.iq_plane", st, res)
    zz = pl.trace("z = I + jQ").y
    assert np.ptp(np.angle(zz * np.exp(-1j * phi0))) == pytest.approx(2.0 * beta, rel=2e-2)       # a short arc of peak-to-peak angle 2 beta (0.60 rad) on the circle
    assert pl.derived["centre_identifiable"].status == "NOT_EVALUATED"                              # a short arc cannot fix the centre
    assert abs(np.std(np.abs(zz)) / np.mean(np.abs(zz))) < 5.0e-3


# ============================================================================== I/Q imbalance, offsets and the real channel
@pytest.mark.parametrize("eps,phi", [(0.0116, 0.0), (0.0, math.radians(1.0)), (0.0116, 0.0175), (0.05, 0.1)])
def test_the_image_line_is_the_closed_form_image_ratio_of_the_imbalance(eps, phi):
    st = tone(("mixer.iq_gain_error", eps), ("mixer.iq_phase_error_rad", phi))
    res = K.run6(st)
    sp = B.plot_data("s6.spectra", st, res, {"inputs": False, "window": "hann"})                    # Hann: the sidelobes of the 0.3 % amplitude trend fall 18 dB / octave, far below the image line
    isr_cf, a, b = isr_closed_form_db(eps, phi)
    assert sp.value("isr_db_model") == pytest.approx(isr_cf, abs=1e-9)                              # iq.image_ratio of the engine = the closed form derived here
    assert sp.value("isr_db_model") == pytest.approx(eiq.image_ratio(eps, phi).image_to_signal_ratio_db, abs=1e-12)
    assert sp.derived["isr_db_model"].status == "MODEL" and sp.derived["isr_db_model"].kind == "model_prediction"
    assert sp.value("image_to_signal_measured_db") == pytest.approx(isr_cf, abs=2e-3)               # EMPIRICAL (measured below 1e-3 dB): both lines carry the same slowly varying a(t), the ratio is |b / a| up to the leakage of the amplitude trend
    z = sp.trace("z = I + jQ")
    k_sig, k_img = int(np.argmin(np.abs(z.x + 0.2))), int(np.argmin(np.abs(z.x - 0.2)))
    assert z.y[k_img] / z.y[k_sig] == pytest.approx(abs(b / a), rel=3e-4)
    if (eps, phi) == (0.0116, 0.0):
        assert isr_cf == pytest.approx(-44.8, abs=0.05)                                              # 0.1 dB of gain error: -44.8 dB (the figure of the teaching text)
    if (eps, phi) == (0.0, math.radians(1.0)):
        assert isr_cf == pytest.approx(-41.2, abs=0.05)                                              # 1 degree: -41.2 dB


def test_an_imbalance_turns_the_circle_into_an_ellipse_with_the_closed_form_semi_axes():
    eps, phi = 0.05, 0.1
    st = tone(("mixer.iq_gain_error", eps), ("mixer.iq_phase_error_rad", phi))
    st0 = tone()
    res, res0 = K.run6(st), K.run6(st0)
    z = B.plot_data("s6.iq_plane", st, res).trace("z = I + jQ").y
    z0 = B.plot_data("s6.iq_plane", st0, res0).trace("z = I + jQ").y
    amp = float(np.mean(np.abs(z0)))
    isr, a, b = isr_closed_form_db(eps, phi)
    pts = np.column_stack([z.real - z.real.mean(), z.imag - z.imag.mean()])
    sv = np.linalg.svd(pts, compute_uv=False) * math.sqrt(2.0 / len(z))                            # semi-axes of a uniformly traversed ellipse: sqrt(2) x std along each principal axis
    assert sv[0] == pytest.approx(amp * (abs(a) + abs(b)), rel=3e-3) and sv[1] == pytest.approx(amp * (abs(a) - abs(b)), rel=3e-2)    # semi-axes r (|a| +- |b|); amplitude varies 0.3 % over the record
    assert sv[0] / sv[1] > 1.1                                                                      # an ellipse, not a circle
    assert np.std(np.abs(z0)) / np.mean(np.abs(z0)) < 4e-3                                          # the ideal case is a circle
    ripple = B.plot_data("s6.iq_overlay", st, res).value("magnitude_ripple_ratio")
    assert ripple > 0.02 and ripple == pytest.approx(abs(b) / abs(a), rel=0.2)                      # |z| ripples at 2 |f_b| with the relative peak |b| / |a| ((max - min) / (max + min) = |b| / |a| to second order)


def test_dc_offsets_are_a_line_at_zero_hertz_and_move_the_centre_of_the_trajectory():
    gam, kap = 2.0e-3, -1.0e-3
    st = tone(("mixer.iq_dc_offset_i_v", gam), ("mixer.iq_dc_offset_q_v", kap))
    res = K.run6(st)
    sp = B.plot_data("s6.spectra", st, res, {"inputs": False, "window": "rectangular"})
    assert sp.value("zero_hz_line_amplitude_v") == pytest.approx(abs(complex(gam, kap)), rel=1e-6)    # DERIVED: the mean of z is gamma + j kappa; the bin-centred tone (1e-9 V) adds < 1e-6 relative
    assert sp.value("dc_offset_configured_v") == (gam, kap) and sp.derived["dc_offset_configured_v"].kind == "parameter"
    pl = B.plot_data("s6.iq_plane", st, res)
    zz = pl.trace("z = I + jQ").y
    assert abs(np.mean(zz) - complex(gam, kap)) < 1e-8
    cross = pl.trace("configured offset (gamma, kappa)")
    assert cross.plane and cross.x_unit == "s" and abs(np.mean(cross.y[[0, 1, 3, 4]]) - complex(gam, kap)) < 1e-15
    ov = B.plot_data("s6.iq_traces", st, res)
    assert ov.value("dc_offset_i_v") == gam and ov.value("dc_offset_q_v") == kap
    assert pl.derived["centre_identifiable"].status == "NOT_EVALUATED"


def test_the_real_channel_is_re_z_has_a_symmetric_spectrum_and_no_q():
    st_iq, st_re = tone(), tone(("mixer.architecture", "real"))
    r_iq, r_re = K.run6(st_iq), K.run6(st_re)
    I = B.plot_data("s6.iq_traces", st_iq, r_iq).trace("I").y
    re_ch = B.plot_data("s6.iq_traces", st_re, r_re).trace("I (real channel)").y
    assert np.array_equal(re_ch, I)                                                                # the real mixer is the I branch: Re z bit for bit (REAL_VERSUS_IQ of E5)
    sp = B.plot_data("s6.spectra", st_re, r_re, {"inputs": False, "window": "rectangular"})
    z = sp.trace("real channel")
    kp, km = int(np.argmin(np.abs(z.x - 0.2))), int(np.argmin(np.abs(z.x + 0.2)))
    assert z.y[kp] == pytest.approx(z.y[km], rel=1e-12)                                            # a real signal: lines at +-|f_b| of equal amplitude
    r5 = e5(st_re)
    assert r5.architecture == "real"
    g = 10.0 ** (st_re.mixer.conversion_gain_db / 20.0)
    a = g * np.abs(r5.coherent_rf_phasor_v)
    assert z.y[kp] == pytest.approx(0.5 * float(np.mean(a)), rel=1e-4)                              # HALF the amplitude: a real tone splits into two complex ones (R^-2 modulation of 0.3 %)
    assert abs(abs(sp.value("peak_line_hz")) - 0.2) < 1e-12
    pl = B.plot_data("s6.iq_plane", st_re, r_re)
    assert np.all(pl.trace("I (real channel), Q = 0").y.imag == 0.0) and pl.derived["q_channel"].status == "NOT_EVALUATED"
    ov = B.plot_data("s6.iq_overlay", st_re, r_re)
    assert len(ov.panels) == 1 and ov.derived["magnitude_phase"].status == "NOT_EVALUATED"
    tr = B.plot_data("s6.iq_traces", st_re, r_re)
    assert tr.derived["q_channel"].status == "NOT_EVALUATED" and tr.trace_names() == ("I (real channel)",)
    assert "isr_db_model" not in sp.derived                                                         # no image ratio without a quadrature channel


# ============================================================================== RF and LO
def test_the_lo_is_the_multiplier_amplitude_and_delays_enter_through_the_hardware_phase():
    st = T.setp(K.cw(*K.static(1.5, 0.7, 0.9)), [("mixer.model", "multiplier"), ("mixer.k_m_per_v", 2.0), ("mixer.lo_amplitude_v", 0.5), ("mixer.rx_delay_s", 2.0e-9)])
    res = K.run6(st)
    rl = B.plot_data("s6.rf_lo", st, res)
    lo = rl.trace("LO amplitude A_LO")
    assert np.all(lo.y == 0.5) and lo.kind == "parameter" and rl.value("lo_amplitude_v") == 0.5
    hw = rl.trace("hardware phase Delta (delays)")
    assert np.max(np.abs(hw.y - 2.0 * math.pi * 2.4e9 * (2.0e-9 - 0.0))) < 1e-6                     # Delta = phi(t - tau_lo) - phi(t - tau_rx) = 2 pi f0 (tau_rx - tau_lo) = +30.2 rad (DERIVED: the stable-lag evaluation of a 30 rad term, 1e-9)
    assert np.array_equal(hw.y, e5(st).hardware_phase_rad)
    ph = rl.trace("arg(RF) - theta_LO (coherent)")
    rf = rl.trace("RF coherent sum")
    assert np.array_equal(ph.y, rf.y * np.exp(-1j * st.mixer.lo_phase_rad)) and ph.transform == "phase_rad"
    cg = K.cw()
    pc = B.plot_data("s6.rf_lo", cg, K.run6(cg))                                                    # the conversion-gain model has no LO amplitude: no LO trace, said
    assert not any(n.startswith("LO") for n in pc.trace_names()) and pc.derived["lo_amplitude_v"].status == "NOT_EVALUATED"
    assert [p.ylabel for p in pc.panels] == ["RF peak voltage", "phase"]


def tot_state(rx_delay=0.0, lo_delay=0.0, t0=5.0e-4):
    return T.setp(T.preset(K.SCALED_SAW_REAL), [("record.fs_hz", 100000.0), ("record.n_samples", 2450), ("record.t0_s", t0), ("mixer.output", "total"), ("mixer.rx_delay_s", rx_delay),
                                                ("mixer.lo_delay_s", lo_delay)] + K.static(0.9, 0.7, 0.9))


@pytest.mark.parametrize("rx_delay,lo_delay", [(0.0, 0.0), (3.0e-4, 1.0e-4), (0.0, 2.0e-4)])
def test_the_rf_rate_waveforms_multiply_to_the_unfiltered_mixer_output(rx_delay, lo_delay):
    st = tot_state(rx_delay, lo_delay)
    res = C.ChainRunner().run(st, "B6", explicit=True)
    assert res["B6"].status == "EVALUATED" and res["B6"].value("total_output_evaluated") is True
    pd = B.plot_data("s6.rf_lo", st, res, {"signal_view": "rf_waveform", "window_fs_hz": 100000.0, "window_n_samples": 2450, "window_t0_s": 5.0e-4})
    assert pd.status == "EVALUATED" and pd.view == "rf_waveform"
    rf, lo = pd.trace("v_RF(t)"), pd.trace("v_LO(t)")
    assert rf.kind == lo.kind == "physical_real" and np.array_equal(rf.x, res["B6"].array("t_dense_s"))
    tot = res["B6"].array("if_v")
    prod = st.mixer.k_m_per_v * rf.y * lo.y                                                           # v_IF = k_m v_RF v_LO: the product identity at RF rate
    m = np.isfinite(tot) & np.isfinite(prod)
    assert m.sum() > 2000
    assert np.max(np.abs(tot[m] - prod[m])) < 1e-11 * np.max(np.abs(tot[m]))                          # EMPIRICAL: 3e-16 (zero delays) ... 1.3e-13 (delays) relative measured
    assert np.max(np.abs(lo.y)) <= st.mixer.lo_amplitude_v * (1.0 + 1e-12) and np.max(np.abs(lo.y)) > 0.9 * st.mixer.lo_amplitude_v
    assert pd.value("rx_delay_s") == rx_delay and pd.value("lo_delay_s") == lo_delay and pd.value("window_fs_hz") == 100000.0
    ref = C.ChainRunner().run(st, "B6", explicit=True)
    mo = B.plot_data("s6.mixer_out", st, ref)                                                         # the sum and difference components of the same output
    sc, dc, tt = mo.trace("sum component"), mo.trace("difference component"), mo.trace("total")
    assert np.allclose(sc.y[m] + dc.y[m], tt.y[m], rtol=0, atol=1e-15)
    gV = mo.value("difference_peak_expected_v")
    assert np.nanmax(np.abs(dc.y)) <= gV * (1.0 + 1e-9) and np.nanmax(np.abs(dc.y)) > 0.0
    assert 0.9 * gV <= np.nanmax(np.abs(sc.y)) <= gV * (1.0 + 1e-9)                                  # the product identity: the sum amplitude EQUALS the difference one (peak read to the 10 samples / cycle)
    assert sc.kind == dc.kind == "physical_real"
    w = T.d_waveform(st)
    r5 = em.simulate(T.d_mixer_config(st), T.d_grid(st)[0])
    fin = np.isfinite(r5.echo_frequency_hz[0])
    f_sum = float(np.median(r5.echo_frequency_hz[0][fin])) + float(np.median(w.inst_frequency(T.d_grid(st)[0] - lo_delay)[fin]))
    tol = 1e-12 if (rx_delay == 0.0 and lo_delay == 0.0) else 2e-3                                    # with delays the engine masks a few more instants (record 4.3 boundary terms): the median is over a slightly smaller set
    assert mo.value("sum_frequency_hz") == pytest.approx(f_sum, rel=tol)                              # the sum component sits near f_TX + f_echo (median over the unmasked samples)
    assert 2.0 * 1000.0 < mo.value("sum_frequency_hz") < 2.0 * 5000.0                                  # between twice the lowest and twice the highest frequency of the scaled sweep (1-5 kHz)
    assert mo.derived["sum_frequency_hz"].status == "DERIVED_CONDITIONAL"


def test_rf_waveform_view_refuses_what_the_engine_or_the_state_does_not_support():
    st = tot_state(3.0e-4, 0.0)
    res = C.ChainRunner().run(st, "B6", explicit=True)
    early = B.plot_data("s6.rf_lo", st, res, {"signal_view": "rf_waveform", "window_t0_s": 1.0e-4})
    assert early.status == "NOT_EVALUATED" and early.reasons[0].parameter == "window_t0_s" and "delay" in early.reasons[0].text
    cg = T.setp(T.short(T.preset(K.SCALED_SAW), 5), [("mixer.model", "conversion_gain")])
    p = B.plot_data("s6.rf_lo", cg, K.run6(cg), {"signal_view": "rf_waveform"})
    assert p.status == "NOT_EVALUATED" and p.reasons[0].parameter == "mixer.model"
    lab = K.cw(("mixer.output", "total"))                                                            # the sum term is unresolved on a 40 Hz lab-class grid: REFUSED by the engine, by name
    rl = K.run6(lab)
    assert rl["B6"].status == "REFUSED"
    for pid in B.PLOT_IDS["B6"]:
        pd = B.plot_data(pid, lab, rl)
        assert pd.status in ("REFUSED", "NOT_EVALUATED") and not pd.has_data
        assert any(r.parameter == "output" for r in pd.reasons), pid


def test_the_sum_component_is_not_evaluated_in_the_lab_class_difference_channel_formulation():
    st = K.cw()
    mo = B.plot_data("s6.mixer_out", st, K.run6(st))
    assert mo.derived["total_output_evaluated"].status == "NOT_EVALUATED" and mo.derived["total_output_evaluated"].value is False
    assert len(mo.panels) == 1 and any("difference-channel" in n or "NOT_EVALUATED" in n for n in mo.notes)
    pv = B.physical_vs_equivalent(st, K.run6(st))
    assert pv["sum_component"].status == "NOT_EVALUATED" and pv["difference_component"].status == "EVALUATED"
    assert pv["rf_input"].kind == "representation" and "NOT sampled" in pv["rf_input"].value                # the real RF waveform is not sampled in the lab-class scene
    # C2b (gap pin changed, build_lab/C2b/IMPLEMENTATION_NOTES.md section 6): leakage is a lab field since C1; OFF by default, so still NOT_EVALUATED here, and the text names the control
    assert pv["leakage_feedthrough"].status == "NOT_EVALUATED" and "mixer.leakage_enabled False" in pv["leakage_feedthrough"].value
    assert pv["lo"].status == "NOT_EVALUATED" and pv["complex_z"].status == "EVALUATED" and pv["complex_z"].kind == "representation"
    assert pv["iq_imbalance_and_offsets"].status == "MODEL" and pv["noise"].status == "NOT_EVALUATED"
    sc = tot_state()
    scp = B.physical_vs_equivalent(sc, C.ChainRunner().run(sc, "B6", explicit=True))
    assert scp["sum_component"].status == "EVALUATED" and "available" in scp["rf_input"].value                     # the scaled scene: RF-rate waveforms exist
    real = tone(("mixer.architecture", "real"))
    pr = B.physical_vs_equivalent(real, K.run6(real))
    assert pr["complex_z"].status == "NOT_EVALUATED" and pr["iq_imbalance_and_offsets"].status == "NOT_EVALUATED"


# ============================================================================== spectra: dechirping and the inputs
def test_the_swept_inputs_are_plateaus_that_the_mixer_collapses_to_a_narrow_beat_line():
    st = K.scaled_saw(*K.static(0.9, 1.0, 0.0), n_rep=30)
    res = K.run6(st)
    sp = B.plot_data("s6.spectra", st, res, {"masked": "placeholder_zero", "window": "rectangular", "window_n_samples": 2048})
    assert sp.status == "EVALUATED" and sp.figures() == (0, 1)
    rf, lo = sp.trace("RF input (coherent, envelope)"), sp.trace("LO input (envelope)")
    g = st.generator
    for tr in (rf, lo):
        p2 = tr.y ** 2
        occ = tr.x[p2 > 0.01 * np.max(p2)]
        assert occ.max() - occ.min() > 0.5 * g.bandwidth_hz                                            # a swept band: a wide plateau (the 4 kHz sweep of the scaled scene)
    out = sp.trace("z = I + jQ")
    p2 = out.y ** 2
    k = int(np.argmax(p2))
    near = np.abs(out.x - out.x[k]) <= 10.0 * sp.value("resolution_hz")
    assert float(np.sum(p2[near]) / np.sum(p2)) > 0.3                                                  # EMPIRICAL (0.47 measured): the dechirped output is a few lines (masked placeholders spread some power)
    assert sp.value("inputs_window_fs_hz") == pytest.approx(4.0 * 2000.0, rel=1e-14)
    cwst = T.setp(K.cw(*K.static(1.5, 0.7, 0.9)), [("mixer.model", "multiplier"), ("mixer.lo_amplitude_v", 0.5), ("mixer.k_m_per_v", 2.0)])
    sc = B.plot_data("s6.spectra", cwst, K.run6(cwst), {"window": "rectangular", "window_n_samples": 1024})
    rf, lo = sc.trace("RF input (coherent, envelope)"), sc.trace("LO input (envelope)")
    assert np.max(rf.y) == pytest.approx(v_out_cw(cwst, 1.5, 0.7), rel=1e-12)                        # a CW input: ONE line of the closed-form amplitude at the reference carrier
    assert rf.x[int(np.argmax(rf.y))] == 0.0 and np.max(lo.y) == pytest.approx(0.5, rel=1e-12)       # and the LO line of amplitude A_LO
    no_in = B.plot_data("s6.spectra", cwst, K.run6(cwst), {"inputs": False})
    assert no_in.figures() == (0,)


def test_triangle_beats_have_one_line_per_ramp_direction():
    st = K.scaled_tri_multi(*K.static(0.9, 1.0, 0.0), ("targets[t2].enabled", False), ("targets[t3].enabled", False))
    res = K.run6(st)
    sp = B.plot_data("s6.spectra", st, res, {"inputs": False, "masked": "placeholder_zero"})
    g = st.generator
    S, tau = g.bandwidth_hz / g.chirp_s, 2.0 * 0.9 / 1000.0
    lines = sp.value("t1.beat_lines_hz")
    assert len(lines) == 2 and lines[0] == pytest.approx(-S * tau, rel=1e-9) and lines[1] == pytest.approx(S * tau, rel=1e-9)     # up ramp -S tau, down ramp +S tau
    marks = [n for n in sp.trace_names() if n.startswith("expected line")]
    assert len(marks) == 2 and all(sp.trace(n).kind == "ground_truth" for n in marks)
    rr = K.cw(("mixer.architecture", "real"))
    spr = B.plot_data("s6.spectra", rr, K.run6(rr), {"inputs": False})
    assert len([n for n in spr.trace_names() if n.startswith("expected line")]) >= 1


# ============================================================================== noise
def noisy_cw(seed=7):
    return K.cw(("rx.noise_enabled", True), ("rx.noise_bandwidth_hz", 10.0), ("mixer.noise_mode", "envelope"), ("mixer.noise_seed", seed), ("mixer.noise_stage4_budget", True),
                ("mixer.noise_additive_density_v2_hz", 0.0))


def test_a_noise_realization_is_labelled_and_the_signal_only_channel_is_the_noise_free_one():
    st = noisy_cw(7)
    res = K.run6(st)
    assert res["B6"].status == "EVALUATED"
    r5 = res["B6"].objects["r5"]
    tr = B.plot_data("s6.iq_traces", st, res)
    I, Is = tr.trace("I (with noise)"), tr.trace("I, signal only")
    assert I.kind == "realization" and Is.kind == "deterministic_value" and Is.linestyle == ":"
    assert np.array_equal(I.y - Is.y, r5.i_noise_v) or np.max(np.abs((I.y - Is.y) - r5.i_noise_v)) < 1e-18   # noisy = signal + the E4 draw (rounding of the subtraction only)
    clean = K.cw()
    assert np.array_equal(Is.y, K.run6(clean)["B6"].array("i_v"))                                      # the signal-only channel is the noise-free chain, bit for bit
    assert tr.value("noise_seed") == 7 and tr.value("noise_mode") == "envelope" and tr.derived["noise_expected_variance_v2"].status == "MODEL"
    assert tr.derived["noise_sample_variance_v2"].kind == "estimate"
    again = B.plot_data("s6.iq_traces", st, res)
    assert np.array_equal(again.trace("I (with noise)").y, I.y)                                         # deterministic
    st2 = L.set_field(st, "mixer.noise_seed", 8)
    I2 = B.plot_data("s6.iq_traces", st2, K.run6(st2)).trace("I (with noise)")
    assert not np.array_equal(I2.y, I.y)
    hide = B.plot_data("s6.iq_traces", st, res, {"show_signal_only": False})
    assert hide.trace_names() == ("I (with noise)", "Q (with noise)")
    ov = B.plot_data("s6.iq_overlay", st, res)
    assert ov.trace("|z|").kind == "realization"
    pl = B.plot_data("s6.iq_plane", st, res, {"show_signal_only": True})
    assert pl.trace("z = I + jQ (with noise)").kind == "realization" and pl.trace("z, signal only").kind == "deterministic_value"
    sp = B.plot_data("s6.spectra", st, res, {"inputs": False})
    assert {"z = I + jQ (with noise)", "z, signal only"} <= set(sp.trace_names())
    mo = B.plot_data("s6.mixer_out", st, res)
    assert mo.trace("I (with noise)").kind == "realization" and "I, signal only" in mo.trace_names()
    ex = r5.noise_expected_difference_variance_v2
    sv = r5.noise_sample_variance_v2
    assert np.all(sv > 0.0) and np.all(ex > 0.0)
    assert np.all(np.abs(sv / ex - 1.0) < 0.5)                                                           # EMPIRICAL (one draw of a few effective bins): sample variance within a factor of the budget


# ============================================================================== coverage
@pytest.mark.parametrize("preset", ["ref_cw_iq_single_lab_noif", "ref_sawtooth_iq_single_scaled_noif", "ref_triangle_real_multi_scaled_noif", "ref_sfcw_iq_multi_scaled_noif", "ref_cw_real_multi_lab_noif",
                                   "ref_sawtooth_iq_single_scaled_if"])
def test_every_scope_6_plot_is_evaluated_for_each_waveform_architecture_and_motion(preset):
    st = T.short(T.preset(preset), 24)
    res = K.run6(st)
    assert res["B6"].status == "EVALUATED"
    for pid in B.PLOT_IDS["B6"]:
        pd = B.plot_data(pid, st, res)
        assert pd.status == "EVALUATED" and pd.formulation == res["B6"].formulation, (preset, pid, pd.reasons)
        names = pd.trace_names()
        assert len(set(names)) == len(names)
        assert all(np.isfinite(t.x).all() for t in pd.traces())
    rows = B.derived_quantities_s6(st, res)
    assert rows["block_status"].value == "EVALUATED" and (("isr_db_model" in rows) == (st.mixer.architecture == "iq"))
    assert pd.mode == "integrated"


# ============================================================================== NB-C1 section 18: z = a z0 + b conj(z0) + c with the EXAMPLE imbalance
def test_nb_c1_section_18_the_lines_of_the_imbalanced_ramp_and_the_algebraic_identity():
    imb = [("mixer.iq_gain_error", 0.10), ("mixer.iq_phase_error_rad", math.radians(5.0)), ("mixer.iq_dc_offset_i_v", 0.6), ("mixer.iq_dc_offset_q_v", -0.4)]       # NB-C1 IMB (EXAMPLE, scaled levels)
    base = [("record.n_samples", 12 * 98)] + K.static(1.0, 1.0, 0.0)                                  # 12 whole repetitions of the scaled sawtooth; the target at 1 m: tau = 2 ms, f_b = -S tau = -800 Hz
    st_imb = T.setp(T.preset(K.SCALED_SAW), base + imb)
    st_id = T.setp(T.preset(K.SCALED_SAW), base)
    ri, r0 = K.run6(st_imb), K.run6(st_id)
    z = B.plot_data("s6.iq_plane", st_imb, ri).trace("z = I + jQ").y
    z0 = B.plot_data("s6.iq_plane", st_id, r0).trace("z = I + jQ").y
    a, b = iq_coefficients_closed_form(0.10, math.radians(5.0))
    c = complex(0.6, -0.4)
    m = np.isfinite(z) & np.isfinite(z0)
    assert m.sum() > 1000
    assert np.max(np.abs((z[m] - c) - (a * z0[m] + b * np.conj(z0[m])))) < 1e-12 * np.max(np.abs(z0[m]))        # z = a z0 + b conj(z0) + c: an algebraic identity of the accepted I/Q mixer
    fs = st_imb.record.fs_hz
    k0 = 216                                                                                            # t = 2 T_rep + 2.5 ms: inside the ramp, 5 ms = 4 beat periods of 800 Hz
    t = np.arange(40) / fs
    zw, z0w = z[k0:k0 + 40], z0[k0:k0 + 40]
    assert np.all(np.isfinite(zw))
    def line(f):
        return abs(np.mean(zw * np.exp(-2j * np.pi * f * t)))
    gv = abs(np.mean(z0w * np.exp(-2j * np.pi * (-800.0) * t)))                                         # the ideal circle: one line of height g V at -800 Hz
    assert np.max(np.abs(z0w)) == pytest.approx(gv, rel=1e-9)
    assert line(-800.0) == pytest.approx(abs(a) * gv, rel=1e-9) and line(800.0) == pytest.approx(abs(b) * gv, rel=1e-9)     # desired |a| g V at -800 Hz, image |b| g V at +800 Hz
    assert line(0.0) == pytest.approx(abs(c), rel=1e-9)                                                 # DC line |c| = |gamma + j kappa|
    meas = 20.0 * math.log10(line(800.0) / line(-800.0))
    assert meas == pytest.approx(-23.8, abs=0.05)                                                       # the ISR of NB-C1 (-23.8 dB)
    sp = B.plot_data("s6.spectra", st_imb, ri, {"inputs": False, "masked": "placeholder_zero"})
    assert sp.value("isr_db_model") == pytest.approx(meas, abs=1e-8) and sp.derived["isr_db_model"].status == "MODEL"
    assert sp.value("t1.beat_frequency_expected_hz") == pytest.approx(-800.0, rel=1e-9)
