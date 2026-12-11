"""A1b -- scope 5 (reception RX) of fmcwsim/lab_compute_b.py against INDEPENDENT oracles: the accepted E3b / Stage 4 chain called directly with a hand-built configuration (the NB-B3 example
chain: antenna 10 at 2.4 GHz, LNA +20 dB, cable -3 dB, 1:4 transformer to 200 ohm, phase stage pi/3; noise 2 dB NF, 290 K), closed forms (range equation, A_e0 = lambda^2 G / 4 pi, cascade
voltage factors, the Friis noise-temperature cascade, Johnson-Nyquist), the E4 registry with the same configuration, and statistical bands of seeded noise (5 sigma of the DERIVED
sampling error 1 / sqrt(M_eff)). Tolerances are DERIVED (stated) or EMPIRICAL (measured value stated). SYNTHETIC."""
import dataclasses
import math

import numpy as np
import pytest

import test_lab_compute_b_common as K
from fmcwsim import dsp_spectrum as dsp
from fmcwsim import dsp_window as dw
from fmcwsim import ext_mixer as em
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_compute_b as B
from fmcwsim import motion_scene as ems
from fmcwsim import receiver as erx
from fmcwsim import rx_noise as ern
from fmcwsim import rx_noise_time as rtn

T = K.T
C0, K_B, FOUR_PI = K.C0, K.K_B, K.FOUR_PI
LAM = C0 / 2.4e9
G_LNA, G_CABLE = 100.0, 10.0 ** (-0.3)
G_TOT = G_LNA * G_CABLE                                       # 17 dB: LNA +20 dB, cable -3 dB, transformer and phase stage unity power gain
V_FACTOR = math.sqrt(G_TOT * 200.0 / 50.0)                    # port voltage -> chain output voltage: sqrt(G R_M / R_ref)
NBB3 = [("rx.gain_dbi", 10.0), ("rx.f_ref_hz", 2.4e9), ("rx.law", "constant_gain"), ("rx.lna_gain_db", 20.0), ("rx.cable_loss_db", 3.0), ("rx.matching_r_out_ohm", 200.0),
        ("rx.phase_stage_rad", math.pi / 3.0), ("rx.reference_impedance_ohm", 50.0), ("rx.noise_enabled", True), ("rx.noise_bandwidth_hz", 600.0e6), ("rx.antenna_temperature_k", 290.0),
        ("rx.lna_noise_figure_db", 2.0)]


def nbb3(*extra, base=None):
    st = K.cw() if base is None else base
    return T.setp(st, NBB3 + list(extra))


def tname(st, tid):
    t = st.targets.by_id(tid)
    return t.id if t.name in ("", "target") else f"{t.id} ({t.name})"


def two_targets(st, r2=2.7, gam2=0.5):
    t2 = dataclasses.replace(L.TargetSpec(), id="t2", name="second", motion="static", range_m=r2, osc_amplitude_m=0.0, reflection_mag=gam2, reflection_phase_rad=0.4, rcs_m2=2.0)
    return L.add_target(st, t2)


def independent_received(st, t):
    """E3b scene -> Stage 4 port -> chain -> noise budget through motion_scene.receive with a HAND-BUILT configuration (the NB-B3 route)."""
    r = st.rx
    ant = erx.ReceiveAntennaConfig(10.0 ** (r.gain_dbi / 10.0), r.f_ref_hz, r.law, aperture_size_m=r.aperture_size_m)
    noise = None
    if r.noise_enabled:
        noise = ern.NoiseConfig(r.noise_bandwidth_hz, r.antenna_temperature_k, (ern.StageNoise.active_nf("LNA", r.lna_noise_figure_db), ern.StageNoise.passive("cable", 290.0),
                                                                          ern.StageNoise.passive("1:4 transformer", 290.0), ern.StageNoise.passive("phase stage", 290.0)),
                                passband_center_hz=2.4e9)
    return ems.receive(ems.simulate(T.d_scene(st), t), ant, T.d_rx_chain(st), noise)


# ============================================================================== echoes at the output: voltage, power, closed forms
def test_one_static_echo_equals_the_range_equation_through_the_chain():
    r, gam = 1.5, 0.7
    st = nbb3(*K.static(r, gam, 0.9))
    res = K.run6(st)
    pd = B.plot_data("s5.echoes_sum", st, res, {"mode": "separate"})
    nm = "echo " + tname(st, "t1")
    a_b = K.echo_amplitude_closed_form(st, r, gam)
    q_b = a_b * a_b / 2.0                                                                        # Q_b = a_b^2 / 2
    p_del = q_b * LAM ** 2 * 10.0 / FOUR_PI                                                      # P = Q_b A_e0, A_e0 = lambda^2 G_r / 4 pi (Richards (1.12), (2.7))
    v_port = math.sqrt(2.0 * 50.0 * p_del)
    v_out = math.sqrt(2.0 * 200.0 * G_TOT * p_del)                                               # V_pk = sqrt(2 P R_M) with P_out = G P_del
    out = pd.trace(nm)
    assert np.max(np.abs(out.y - v_out)) < 1e-12 * v_out and out.y_unit == "V"
    port = B.plot_data("s5.echoes_sum", st, res, {"plane": "port"}).trace(nm)
    assert np.max(np.abs(port.y - v_port)) < 1e-12 * v_port
    assert v_out / v_port == pytest.approx(V_FACTOR, rel=1e-14) and V_FACTOR == pytest.approx(14.16, rel=1e-3)
    pw = B.plot_data("s5.echoes_sum", st, res, {"quantity": "power"}).trace(nm)
    assert pw.y_unit == "W" and np.max(np.abs(pw.y - G_TOT * p_del)) < 1e-12 * G_TOT * p_del
    dbm = B.plot_data("s5.echoes_sum", st, res, {"quantity": "power_dbm"}).trace(nm)
    assert dbm.y_unit == "dBm" and np.max(np.abs(dbm.y - 10.0 * np.log10(G_TOT * p_del / 1.0e-3))) < 1e-10
    assert pd.value("total_gain_db") == pytest.approx(17.0, rel=1e-12) and pd.value("total_insertion_phase_rad") == pytest.approx(math.pi / 3.0, rel=1e-14)
    assert pd.value("t1.mean_power_w") == pytest.approx(G_TOT * p_del, rel=1e-12)
    ind = independent_received(st, T.d_grid(st)[0])
    assert np.array_equal(out.y, ind.chain_result.target_output_voltage_peak_v[0])               # the accepted E3b / Stage 4 chain, same configuration, bit for bit
    assert np.array_equal(port.y, ind.chain_result.target_port_voltage_peak_v[0])
    assert np.array_equal(pd.trace("coherent sum").y, np.abs(ind.chain_result.output_voltage_phasor_v))


def test_the_view_modes_show_subsets_of_the_same_scene_and_never_disable_a_target():
    st = two_targets(nbb3(*K.static(1.5, 0.7, 0.9)))
    res = K.run6(st)
    before = st.to_json()
    sep = B.plot_data("s5.echoes_sum", st, res, {"mode": "separate"})
    sgl = B.plot_data("s5.echoes_sum", st, res, {"mode": "single", "target": "t2"})
    coh = B.plot_data("s5.echoes_sum", st, res, {"mode": "coherent"})
    assert sep.trace_names() == ("echo t1 (oscillating target)", "echo t2 (second)", "coherent sum")
    assert [n for n in sgl.trace_names()] == ["echo t2 (second)", "coherent sum"] and coh.trace_names() == ("coherent sum",)
    c0 = sep.trace("coherent sum").y
    assert np.array_equal(sgl.trace("coherent sum").y, c0) and np.array_equal(coh.trace("coherent sum").y, c0)      # the coherent signal is the SAME scene in the three modes
    assert np.array_equal(sgl.trace("echo t2 (second)").y, sep.trace("echo t2 (second)").y)
    assert st.to_json() == before and all(t.enabled for t in st.targets.targets)                                   # nothing was deactivated by the view
    assert sgl.value("targets_in_scene") == ("t1", "t2") and sgl.derived["view_mode"].note.startswith("a display choice")
    assert B.plot_data("s5.echoes_sum", st, res, {"mode": "single"}).trace_names()[0] == "echo t1 (oscillating target)"           # default selection: the first enabled target
    assert float(np.mean(c0)) != pytest.approx(float(np.mean(sgl.trace("echo t2 (second)").y)), rel=1e-3)        # the coherent trace holds BOTH echoes, not the selected one
    nocoh = B.plot_data("s5.echoes_sum", st, res, {"mode": "separate", "show_coherent": False})
    assert "coherent sum" not in nocoh.trace_names()
    with pytest.raises(L.LabRefusal) as e:
        B.plot_data("s5.echoes_sum", st, res, {"mode": "single", "target": "t9"})
    assert e.value.parameter == "options.target"
    st_dis = L.set_field(st, "targets[t2].enabled", False)                                       # DISABLING is a scene edit (it changes the coherent signal), unlike selecting
    res2 = K.run6(st_dis)
    c2 = B.plot_data("s5.echoes_sum", st_dis, res2, {"mode": "coherent"}).trace("coherent sum").y
    assert not np.array_equal(c2, c0) and np.array_equal(c2, B.plot_data("s5.echoes_sum", st_dis, res2, {"mode": "separate"}).trace("echo t1 (oscillating target)").y)


def test_coherent_addition_follows_the_two_phasor_closed_form_and_the_incoherent_sum_is_the_power_sum():
    st = two_targets(nbb3(*K.static(1.5, 0.7, 0.9)), r2=1.5 + LAM / 4.0, gam2=0.7)               # a quarter wavelength apart: L1 - L2 = pi at equal reflection phase
    st = T.setp(st, [("targets[t2].reflection_phase_rad", 0.9), ("targets[t2].rcs_m2", 1.0)])
    res = K.run6(st)
    pw = B.plot_data("s5.echoes_sum", st, res, {"quantity": "power", "show_incoherent": True})
    p1, p2 = pw.trace("echo t1 (oscillating target)").y, pw.trace("echo t2 (second)").y
    coh, inc = pw.trace("coherent sum").y, pw.trace("incoherent sum").y
    assert np.max(np.abs(inc - (p1 + p2))) < 1e-15 * float(p1[0])                                # the incoherent power is the sum of the per-target powers
    expect = p1 + p2 + 2.0 * np.sqrt(p1 * p2) * math.cos(FOUR_PI * (LAM / 4.0) / LAM)           # P1 + P2 + 2 sqrt(P1 P2) cos(L1 - L2), L1 - L2 = 4 pi dR / lambda = pi
    assert np.max(np.abs(coh - expect)) < 1e-9 * float(p1[0])                                    # DERIVED: phase lags 150 rad known to 3e-14 rad
    assert float(coh[0]) < 0.01 * float(inc[0]) and pw.value("interference_ratio_db") < -20.0    # a quarter wavelength: an almost complete null
    v = B.plot_data("s5.echoes_sum", st, res, {"quantity": "voltage", "show_incoherent": True})
    v1, v2 = v.trace("echo t1 (oscillating target)").y, v.trace("echo t2 (second)").y
    assert np.max(np.abs(v.trace("incoherent sum").y - np.sqrt(v1 ** 2 + v2 ** 2))) < 1e-15 * float(v1[0])
    half = two_targets(nbb3(*K.static(1.5, 0.7, 0.9)), r2=1.5 + LAM / 2.0, gam2=0.7)
    half = T.setp(half, [("targets[t2].reflection_phase_rad", 0.9), ("targets[t2].rcs_m2", 1.0)])
    ph = B.plot_data("s5.echoes_sum", half, K.run6(half), {"quantity": "power", "show_incoherent": True})
    assert ph.value("interference_ratio_db") > 2.9                                               # lambda / 2 apart: in phase, up to 3 dB over the power sum for nearly equal echoes (4 Q for equal ones)


def test_the_antenna_law_sets_the_port_power_across_a_ramp():
    st = T.short(T.preset("ref_sawtooth_iq_single_lab_noif"), 30)
    st = T.setp(st, K.static(1.5, 1.0, 0.0) + [("mixer.output", "difference")])
    ref = K.run6(st)
    pd = B.plot_data("s5.echoes_sum", st, ref, {"plane": "port", "quantity": "power"})
    tr = pd.trace("echo t1 (oscillating target)")
    t, p = tr.x, tr.y
    g = st.generator
    ok = np.isfinite(p)                                                                          # (the clause '(t mod T_rep > 1 ms) | True' of the first version was vacuous: removed)
    f = g.f0_hz + (g.bandwidth_hz / g.chirp_s) * np.mod(t, g.t_rep_s) - (g.bandwidth_hz / g.chirp_s) * 2.0 * 1.5 / C0      # f_echo = f_TX - S tau (ramp interior)
    k = np.flatnonzero(ok & (np.mod(t, g.t_rep_s) > 2.0e-6))
    ratio = p[k] / p[k[0]]
    assert np.max(np.abs(ratio / ((f[k[0]] / f[k]) ** 2) - 1.0)) < 1e-6                           # EMPIRICAL (1e-8 measured) constant gain: A_e0 ~ lambda^2 ~ f^-2: P(f) / P(f0) = (f0 / f)^2 on the ramp interior
    drop_db = 10.0 * np.log10(np.min(p[k]) / np.max(p[k]))
    assert drop_db == pytest.approx(20.0 * math.log10(np.min(f[k]) / np.max(f[k])), abs=1e-6)             # the whole drop over the sampled ramp is (f_lo / f_hi)^2
    assert -1.9 < drop_db < -1.7                                                                          # about -1.8 dB over the 505 MHz sweep (the last sample of a ramp is 1/40 short of the top)
    flat = T.setp(st, [("rx.law", "constant_aperture")])
    pf = B.plot_data("s5.echoes_sum", flat, K.run6(flat), {"plane": "port", "quantity": "power"}).trace("echo t1 (oscillating target)").y
    pk = pf[np.isfinite(pf)]
    assert np.max(pk) / np.min(pk) - 1.0 < 1e-12                                                 # constant aperture: flat over the sweep (NB-B3: 4 eps)


# ============================================================================== before / after the chain and the noise budget
def test_stage_levels_phase_and_budget_follow_the_cascade_closed_forms():
    st = nbb3(*K.static(1.5, 0.7, 0.9))
    res = K.run6(st)
    pd = B.plot_data("s5.before_after", st, res)
    assert pd.status == "EVALUATED" and pd.view == "clean" and pd.figures() == (0, 1)
    port, outp = pd.trace("antenna port (R_ref)"), pd.trace("receiver output (R_M)")
    assert np.max(np.abs(outp.y / port.y - V_FACTOR)) < 1e-13                                    # output / port = sqrt(G R_M / R_ref)
    ph_p, ph_o = pd.trace("antenna port phase"), pd.trace("receiver output phase")
    d = np.angle(np.exp(1j * (np.angle(ph_o.y) - np.angle(ph_p.y))))
    assert np.max(np.abs(d + math.pi / 3.0)) < 1e-12                                            # the chain rotates the phase by the insertion LAG -pi/3 (no delay)
    stages = pd.trace("level after each stage")
    v0 = float(np.mean(port.y))
    expect = v0 * np.array([1.0, 10.0, 10.0 * math.sqrt(G_CABLE), 10.0 * math.sqrt(G_CABLE) * 2.0, 10.0 * math.sqrt(G_CABLE) * 2.0])   # LNA x10, cable x0.708, 1:4 transformer x2 (50 -> 200 ohm), phase stage x1
    assert stages.x_unit == "1" and np.max(np.abs(stages.y / expect - 1.0)) < 1e-12 and pd.panels[2].xlabel.startswith("stage index")
    ind = independent_received(st, T.d_grid(st)[0])
    bud = ern.noise_budget(T.d_rx_chain(st), ern.NoiseConfig(600.0e6, 290.0, (ern.StageNoise.active_nf("LNA", 2.0), ern.StageNoise.passive("cable", 290.0),
                                                                       ern.StageNoise.passive("1:4 transformer", 290.0), ern.StageNoise.passive("phase stage", 290.0)),
                                                passband_center_hz=2.4e9))                         # the NB-B3 route: rx_noise.noise_budget of the same chain and noise
    te_lna = (10.0 ** 0.2 - 1.0) * 290.0
    te_cable = (10.0 ** 0.3 - 1.0) * 290.0 / G_LNA                                               # Friis: (L - 1) T_p / G_LNA, referred to the input
    t_rx = te_lna + te_cable                                                                     # the transformer and the phase stage are lossless: no noise
    t_sys = 290.0 + t_rx
    assert pd.value("receiver_noise_temperature_k") == pytest.approx(t_rx, rel=1e-12) and pd.value("system_noise_temperature_k") == pytest.approx(t_sys, rel=1e-12)
    n_in = K_B * t_sys * 600.0e6
    assert pd.value("input_noise_power_w") == pytest.approx(n_in, rel=1e-12)                    # Johnson-Nyquist k T_sys B_n
    assert pd.value("output_noise_power_w") == pytest.approx(G_TOT * n_in, rel=1e-12)
    assert pd.value("output_noise_voltage_rms_v") == pytest.approx(math.sqrt(G_TOT * n_in * 200.0), rel=1e-12)
    assert pd.value("noise_figure_db") == pytest.approx(10.0 * math.log10(1.0 + t_rx / 290.0), rel=1e-12)
    assert pd.value("noise_bandwidth_hz") == 600.0e6 and all(pd.derived[k].status == "MODEL" for k in ("system_noise_temperature_k", "output_noise_voltage_rms_v"))
    assert pd.value("output_noise_voltage_rms_v") == pytest.approx(bud.output_noise_voltage_rms_v, rel=1e-14)    # the accepted Stage 4 budget, same configuration
    assert np.array_equal(pd.trace("noise rms at the output (budget)").y, np.full(port.y.shape, bud.output_noise_voltage_rms_v))
    snr = 10.0 * math.log10(float(np.mean(K.echo_amplitude_closed_form(st, 1.5, 0.7) ** 2 / 2.0 * LAM ** 2 * 10.0 / FOUR_PI)) / n_in)
    assert pd.value("snr_rf_target_db_median") == pytest.approx(snr, abs=1e-9) and pd.derived["snr_rf_target_db_median"].status == "MODEL"
    assert pd.trace("noise rms at the output (budget)").kind == "model_prediction"                # a budget is an expected value, never a realization


def test_without_a_declared_budget_there_are_no_noise_lines_and_it_is_said():
    st = K.cw()
    pd = B.plot_data("s5.before_after", st, K.run6(st))
    assert pd.status == "EVALUATED" and "noise rms at the output (budget)" not in pd.trace_names()
    assert pd.derived["noise_budget"].status == "NOT_EVALUATED" and "rx.noise_enabled" in pd.derived["noise_budget"].note


def test_the_seeded_realization_is_the_e4_draw_of_the_budget_added_to_the_clean_output():
    st = nbb3(*K.static(1.5, 0.7, 0.9))
    res = K.run6(st)
    opts = {"noise": "realization", "noise_seed": 777, "noise_n_samples": 1024}
    pd = B.plot_data("s5.before_after", st, res, opts)
    assert pd.status == "EVALUATED" and pd.figures() == (0, 1, 2) and pd.value("noise_fs_hz") == 1.2e9
    clean, noisy = pd.trace("output, clean"), pd.trace("output, noisy (realization)")
    assert noisy.kind == "realization" and clean.kind == "deterministic_value" and noisy.group == "noisy"
    # the oracle: the accepted Stage 4 on the same window with HAND-BUILT objects, the E4 registry with the same seed
    t = float(st.record.t0_s) + np.arange(1024) / 1.2e9
    scene = T.d_scene(st)
    r = st.rx
    ant = erx.ReceiveAntennaConfig(10.0 ** (r.gain_dbi / 10.0), r.f_ref_hz, r.law, aperture_size_m=r.aperture_size_m)
    noise = ern.NoiseConfig(600.0e6, 290.0, (ern.StageNoise.active_nf("LNA", 2.0), ern.StageNoise.passive("cable", 290.0), ern.StageNoise.passive("1:4 transformer", 290.0),
                                             ern.StageNoise.passive("phase stage", 290.0)), passband_center_hz=2.4e9)
    r4 = em.build_stage4(scene, t, ant, T.d_rx_chain(st), noise, exclude_uncertain=True)
    reg = rtn.NoiseRegistry(stage4=r4)
    reg.add(rtn.source_from_stage4(r4, "receiver_output", passband_center_hz=2.4e9))
    z = reg.realize_envelope(1.2e9, 1024, 777, f_ref_hz=2.4e9, plane="receiver_output", t0_s=float(t[0]))[0].samples_envelope_v
    chain = scene.build_chain()
    ue = chain.complex_envelope(t, 2.4e9, fs=1.2e9, strict=True, phi0=scene.phi0) / chain.budget().A_out
    assert not st.tx.chain_declared and np.max(np.abs(ue - 1.0)) < 1e-12                                   # a CW envelope about its own carrier, no transmit chain declared: the constant 1
    clean_ref = np.asarray(r4.output_voltage_phasor_v) * ue
    assert np.array_equal(clean.y, np.abs(clean_ref)) and np.array_equal(noisy.y, np.abs(clean_ref + z))      # the plot IS clean + the E4 draw, bit for bit
    again = B.plot_data("s5.before_after", st, res, opts)
    assert np.array_equal(again.trace("output, noisy (realization)").y, noisy.y)               # deterministic for the same seed
    other = B.plot_data("s5.before_after", st, res, dict(opts, noise_seed=778))
    assert not np.array_equal(other.trace("output, noisy (realization)").y, noisy.y) and np.array_equal(other.trace("output, clean").y, clean.y)
    # budget vs realization
    bud = pd.value("noise_envelope_rms_budget_v")
    assert bud == pytest.approx(math.sqrt(2.0 * 200.0 * G_TOT * K_B * 462.5052865271327 * 600.0e6), rel=1e-9)   # sqrt(E|z|^2) = sqrt(2 R_M N_out)
    assert pd.derived["noise_envelope_rms_budget_v"].status == "MODEL" and pd.derived["noise_envelope_rms_sample_v"].kind == "estimate"
    se = pd.value("sample_power_relative_se")
    assert se == pytest.approx(1.0 / math.sqrt(pd.value("noise_n_effective_bins")), rel=1e-14)
    assert abs(pd.value("noise_envelope_rms_sample_v") ** 2 / bud ** 2 - 1.0) < 5.0 * se        # one draw lies within 5 sigma of the budget (sigma = 1 / sqrt(M_eff), DERIVED in E4)
    assert pd.value("noise_seed") == 777


def test_sample_noise_power_scatters_around_the_budget_by_the_derived_error_over_many_seeds():
    st = nbb3(*K.static(1.5, 0.7, 0.9))
    res = K.run6(st)
    ratios, ses = [], []
    for seed in range(40):
        pd = B.plot_data("s5.before_after", st, res, {"noise": "realization", "noise_seed": seed})
        ratios.append(pd.value("noise_envelope_rms_sample_v") ** 2 / pd.value("noise_envelope_rms_budget_v") ** 2)
        ses.append(pd.value("sample_power_relative_se"))
    ratios, se = np.array(ratios), ses[0]
    assert np.all(np.abs(ratios - 1.0) < 5.0 * se)                                               # each draw within 5 sigma (false failure ~ 6e-7 per draw)
    assert abs(np.mean(ratios) - 1.0) < 5.0 * se / math.sqrt(len(ratios))                        # the mean over 40 seeds within 5 sigma / sqrt(40): the budget is the expected value
    assert 0.5 * se < np.std(ratios) < 2.0 * se                                                  # and the scatter is of the size of the derived error (1 / sqrt(M_eff) = 4.4 %)


def test_a_realization_the_engine_or_the_physics_does_not_support_is_refused_or_not_evaluated_by_name():
    st = nbb3(*K.static(1.5, 0.7, 0.9))
    res = K.run6(st)
    with pytest.raises(L.LabRefusal) as e:
        B.plot_data("s5.before_after", st, res, {"noise": "realization", "noise_n_samples": 1001})
    assert e.value.parameter == "options.noise_n_samples"                                        # E4 needs an even count
    low = B.plot_data("s5.before_after", st, res, {"noise": "realization", "noise_fs_hz": 1.0e6})
    assert low.status == "REFUSED" and low.reasons[0].parameter and "fs" in low.reasons[0].text.lower()     # fs << B_n: the engine's named refusal
    short = B.plot_data("s5.before_after", st, res, {"noise": "realization", "noise_n_samples": 16, "noise_fs_hz": 4.8e9})
    assert short.status == "REFUSED" and short.reasons[0].parameter                              # 600 MHz band at df = 300 MHz: 2 < MIN_BAND_BINS bins: E4 refuses, named
    swept = nbb3(base=K.scaled_saw())
    swept = L.set_field(swept, "rx.noise_bandwidth_hz", 1000.0)
    pd = B.plot_data("s5.before_after", swept, K.run6(swept), {"noise": "realization"})
    assert pd.status == "NOT_EVALUATED" and pd.reasons[0].parameter == "generator.kind" and "R-NOISE-ENV-SWEPT" in pd.reasons[0].text
    assert B.plot_data("s5.before_after", swept, K.run6(swept)).status == "EVALUATED"           # the clean / budget part of the plot is still drawn
    off = B.plot_data("s5.spectra", K.cw(), K.run6(K.cw()), {"noise": "realization"})
    assert off.status == "NOT_EVALUATED" and off.reasons[0].parameter == "rx.noise_enabled"


# ============================================================================== spectra
def test_port_and_output_spectra_differ_by_the_voltage_gain_and_the_noise_floor_is_the_budget():
    st = nbb3(base=K.tone_state(5))
    res = K.run6(st)
    pd = B.plot_data("s5.spectra", st, res, {"window": "rectangular"})
    sp, so = pd.trace("antenna port"), pd.trace("receiver output")
    kp, ko = int(np.argmax(sp.y)), int(np.argmax(so.y))
    assert kp == ko and sp.x[kp] == pytest.approx(-0.2, abs=1e-12)                               # the same Doppler line: the chain is flat
    assert so.y[ko] / sp.y[kp] == pytest.approx(V_FACTOR, rel=1e-12)                              # one tone: the voltage gain
    assert pd.value("output_to_port_peak_db") == pytest.approx(20.0 * math.log10(V_FACTOR), abs=1e-9)
    assert pd.value("resolution_hz") == pytest.approx(0.04, rel=1e-14)
    ind = independent_received(st, T.d_grid(st)[0])
    direct = dsp.amplitude_spectrum(ind.chain_result.output_voltage_phasor_v, 40.0, dw.make_window("rectangular", 1000), onesided=False, shifted=True)
    assert np.array_equal(so.y, np.abs(direct.complex_values))
    nz = B.plot_data("s5.spectra", st, res, {"noise": "realization", "noise_seed": 5})
    assert nz.figures() == (0, 1) and nz.status == "EVALUATED"
    floor = nz.trace("budget floor per bin")
    assert floor.kind == "model_prediction" and floor.linestyle == "--" and floor.y[0] == floor.y[1]
    assert floor.x[0] == pytest.approx(-300.0e6, rel=1e-12) and floor.x[1] == pytest.approx(300.0e6, rel=1e-12)    # the declared flat band [f_c -+ B_n / 2] about the reference carrier
    assert nz.value("coherent_integration_gain_db") == pytest.approx(10.0 * math.log10(600.0e6 * 1024 / 1.2e9), rel=1e-12)


def test_the_budget_floor_is_the_mean_bin_level_of_many_draws():
    st = nbb3(*K.static(1.5, 1.0e-4, 0.9, rcs=1.0e-6))                                          # an echo 1e-7 times weaker than the noise rms: the bins are noise only
    res = K.run6(st)
    acc, floor = [], None
    for seed in range(40):
        pd = B.plot_data("s5.spectra", st, res, {"noise": "realization", "noise_seed": seed, "window": "hann"})
        sn = pd.trace("output, noisy (realization)")
        floor = pd.value("budget_floor_per_bin_v")
        inside = np.abs(sn.x) < 0.5 * 600.0e6 - 8.0 * (1.2e9 / 1024.0)                           # bins well inside the declared band (the edge bins carry a fractional share)
        acc.append(np.mean(sn.y[inside] ** 2))
    m = np.mean(acc) / floor ** 2
    # 40 seeds x ~430 bins of an exponentially distributed bin power (sd = mean); Hann correlates neighbours by ENBW = 1.5: relative error 1 / sqrt(40 x 430 / 1.5) = 0.9 %
    assert abs(m - 1.0) < 0.05                                                                   # DERIVED: 5 sigma of 0.9 % is 4.5 %; the budget floor is the EXPECTED bin level
    assert pd.derived["budget_floor_per_bin_v"].status == "MODEL"
    db = B.plot_data("s5.spectra", st, res, {"noise": "realization", "noise_seed": 0, "scale": "db"})
    assert db.trace("budget floor per bin").y_unit == "dB" and db.trace("output, clean").y_unit == "dB"
