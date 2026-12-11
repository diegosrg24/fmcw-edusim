"""E9 scenarios S4 (SFCW static targets: IF filtering + range profile), S5 (heterogeneous multi-target scenes on CW and sawtooth) and S6 (antenna patterns / polarization).

S4  scaled SFCW (f0 = 1 kHz, df = 500 Hz, N = 8, T_step = 2 ms, c = 1000 m/s: unambiguous range 1 m, cell c / (2 N df) = 0.125 m), two static targets, E5 I/Q -> E6 LPF (6 kHz) -> 12-bit ADC pair
    -> dsp_sfcw range profile. The window settle time includes the DERIVED chain settling time of E6.
S5  static (R = 0.25, sigma 2), static (R = 0.55, Gamma 0.3 e^{-0.5j}, sigma 0.5), constant velocity (R = 0.85, v = +0.2 m/s) and oscillating (R = 1.15, 2 cm, 1.5 Hz) targets with different
    reflections / RCS, on a scaled sawtooth and on the scaled CW: per-target echoes and their coherent sum against the radar range equation written out, E3b -> E5 linearity, beats.
S6  the lab scene with E2 pattern / polarization factors: the I/Q amplitude changes by EXACTLY sqrt(f_t f_r PLF) (the independent range equation with angle-dependent gains), the phase and the
    recovered displacement do not.
Oracles independent of ext_chain: the radar range equation (closed form), scipy windows / jv, numpy sums, the accepted Stage 5 beat arrays. Tolerances DERIVED or labelled EMPIRICAL.
"""
import cmath
import dataclasses
import math

import numpy as np
import pytest

import test_ext_e9_common as K
from fmcwsim import adc
from fmcwsim import antenna as an
from fmcwsim import antenna_pattern as ap
from fmcwsim import dsp_sfcw as SF
from fmcwsim import ext_chain as ec
from fmcwsim import ext_if as ei
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import iq as iqm
from fmcwsim import mixer_delay as md
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import polarization as pl
from fmcwsim import radar_equation as rq
from fmcwsim import receiver as rx
from fmcwsim import transmitter as txm
from fmcwsim import waveform as wf

EPS = K.EPS
FOUR_PI = 4.0 * math.pi
CS = K.CS


# ======================================================================================================= S4 SFCW
SF_W = wf.example_sfcw_scaled(2.0e-3)
SF_N, SF_DF, SF_T = 8, 500.0, 2.0e-3
SF_DT = 2.0e-6
SF_NS = 8100
SF_T0 = 1.0e-6                                     # half a sample off every dwell boundary: no exact-boundary (uncertain) instant
SF_R = (0.1, 0.4)
SF_G = (0.1, 1.0)
SF_ADC = adc.ADCConfig(12, 2.0)


def sfcw_mix(iq=iqm.IQConfig(), r=SF_R, g=SF_G):
    specs = [mt.MotionTargetSpec(mt.StaticTrajectory(ri), gi, 1.0) for ri, gi in zip(r, g)]
    return K.scaled_mix(SF_W, specs, iq=iq, model="coherent", a_in=1.0e-3)      # the static echoes at R = 0.1 m are strong (1 / R^2): scene amplitude scaled so that the sum stays inside the ADC range


def sfcw_plan(settle_s, rmax=0.45):
    return SF.SfcwPlan.from_waveform(SF_W, phase_convention="coherent", settle_s=settle_s, max_range_m=rmax, c_mps=CS)


def sfcw_scenario(chain=None, tol=1.0e-2, iq=iqm.IQConfig(), settle=1.4e-3, **kw):
    spec = ec.IFSpec(chain, output_tolerance_v=tol, settling_ratio=0.5, settling_policy="flag") if chain is not None else None
    dsp = (ec.DSPStep("profile", "sfcw_profile", dict(plan=sfcw_plan(settle), window="hann", n_fft=64)),)
    return ec.Scenario(sfcw_mix(iq), 1.0 / SF_DT, SF_NS, SF_T0, "s4", None, spec, ec.ADCSpec(SF_ADC), dsp, **kw)


@pytest.fixture(scope="module")
def s4():
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 6000.0))
    return ec.run(sfcw_scenario(chain)), ec.run(sfcw_scenario(None)), chain


def test_s4_range_profile_finds_both_static_targets_through_the_filtered_chain(s4):
    r, r_no, chain = s4
    prof = r.dsp["profile"].results["profile"]
    peaks = r.dsp["profile"].results["peaks"]
    cell = CS / (2.0 * SF_N * SF_DF)
    assert prof.resolution_cell_m == pytest.approx(cell, rel=1e-12) and prof.unambiguous_range_m == pytest.approx(CS / (2.0 * SF_DF), rel=1e-12)
    assert prof.zero_padding_improves_resolution is False and prof.bin_spacing_m == pytest.approx(CS / (2.0 * 64 * SF_DF), rel=1e-12)
    assert prof.input_certified is False and not prof.is_gapped
    ranges = sorted(p.range_m for p in peaks[:2])
    # EMPIRICAL (labelled): a peak within 5 % of a resolution cell of the true range (two Hann-weighted lines 2.4 cells apart bias each other by the sidelobe level, ~1 % of a cell)
    assert abs(ranges[0] - SF_R[0]) <= 0.05 * cell and abs(ranges[1] - SF_R[1]) <= 0.05 * cell, (ranges, cell)
    # the dwell records of E6 predict the DC level and the settling: every dwell settled before the plan's window (settle_s >= 2 R_max / c + chain settling)
    dw = r.if_.dwells["I"]
    t_set = r.if_.settling_time_s
    assert r.if_.settling_short is True and 2 * 0.45 / CS + t_set <= 1.4e-3 + 1e-12, (t_set,)
    assert sum(1 for x in dw if x.settled) >= 8 and r.if_.bound_status == "DERIVED"
    # the support matrix of the run says that the IF stage was evaluated, with the DERIVED bound basis (static targets: the accepted rows)
    assert r.status("if").status == "EVALUATED" and "DERIVED" in r.status("if").detail


def test_s4_filtered_and_unfiltered_profiles_agree_within_the_derived_dwell_bounds(s4):
    r, r_no, chain = s4
    p1 = r.dsp["profile"].results["profile"]
    p0 = r_no.dsp["profile"].results["profile"]
    # DERIVED: the profile is a normalized windowed sum of the dwell values z_k, so |p1 - p0| <= max_k |z1_k - z0_k|; a dwell value differs by the E6 output bound + the settling bound
    # (the chain has H(0) = 1) in each channel plus the two quantizers (Delta / sqrt 2 each)
    dI = r.if_.dwells["I"]
    dQ = r.if_.dwells["Q"]
    chain_err = max(math.hypot(a.output_error_bound_v + a.settling_bound_v, b.output_error_bound_v + b.settling_bound_v) for a, b in zip(dI, dQ) if a.settled and b.settled)
    bound = chain_err + 2.0 * K.quant_vec_bound(SF_ADC.step_v)
    diff = float(np.max(np.abs(np.asarray(p1.profile) - np.asarray(p0.profile))))
    assert diff <= bound, (diff, bound)
    peak = float(np.max(np.abs(np.asarray(p0.profile))))
    assert diff < 0.01 * peak                                  # the filtered profile is the unfiltered one (EMPIRICAL sanity: the chain is transparent at DC)
    assert np.all(np.isfinite(np.asarray(p1.profile)))


def test_s4_real_sfcw_record_and_a_slow_chain_are_refused_by_name():
    sc_real = sfcw_scenario(None, iq=None)
    with pytest.raises(Exception) as ex:
        ec.run(sc_real)
    assert getattr(ex.value, "parameter", None) == "record"
    slow = cas.IFChain(lpf=flt.design("butterworth", 2, 150.0))
    sc = dataclasses.replace(sfcw_scenario(slow), if_spec=ec.IFSpec(slow, output_tolerance_v=1e-2, settling_ratio=0.1, settling_policy="refuse"))
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ec.run(sc)
    assert ex.value.parameter == "settling"


# ======================================================================================================= S5 heterogeneous scenes
def s5_specs():
    return [mt.MotionTargetSpec(mt.StaticTrajectory(0.25), 0.15, 2.0),
            mt.MotionTargetSpec(mt.StaticTrajectory(0.55), 0.3 * cmath.exp(-0.5j), 0.5),
            mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(0.85, 0.2), cmath.exp(1.0j), 1.0),
            mt.MotionTargetSpec(mt.SinusoidalTrajectory(1.15, 0.02, 1.5, 0.4, 0.0), 1.0, 1.0)]


def s5_run(kind):
    w = K.SAW if kind == "sawtooth" else K.E6.scaled_waveform("cw")
    mix = K.scaled_mix(w, s5_specs(), model="vco" if kind == "sawtooth" else None)
    if kind == "sawtooth":
        n = 40 * 98
        dsp = (ec.DSPStep("rd", "range_doppler", dict(t_rep_s=K.SAW.T_rep, t_keep_start_s=K.KEEP[0], t_keep_stop_s=K.KEEP[1], slope_hz_per_s=K.S_SAW, wavelength_m=0.2857,
                                                      c_mps=CS, n_fft_range=512, n_peaks=6)),)
        sc = ec.Scenario(mix, K.FS_IF, n, 0.0, "s5saw", None, None, ec.ADCSpec(K.ADC_S), dsp, masked_policy="placeholder_zero")
    else:
        sc = ec.Scenario(mix, 200.0, 800, 0.0, "s5cw", None, None, ec.ADCSpec(K.ADC_S))
    return ec.run(sc)


@pytest.fixture(scope="module", params=["sawtooth", "cw"])
def s5(request):
    return request.param, s5_run(request.param)


def test_s5_per_target_power_density_equals_the_radar_range_equation(s5):
    kind, r = s5
    st3 = r.echoes.stage3
    eirp = r.eirp_w
    # independent EIRP from the configuration: P_in = A^2 / (2 R), P_t = G_PA P_in, EIRP = eta D P_t
    p_t = 10.0 ** (13.0 / 10.0) * (K.A_IN_S ** 2 / (2.0 * 50.0))
    assert eirp == pytest.approx(0.8 * 10.0 ** 2.0 * p_t, rel=1e-12)
    specs = r.scenario.mixer.scene.targets
    for i, sp in enumerate(specs):
        R = np.asarray(st3.reflection_ranges_m)[i]
        want = eirp * abs(sp.reflection) ** 2 * sp.rcs_ref_m2 / (FOUR_PI ** 2 * R ** 4)
        got = np.asarray(st3.power_densities)[i]
        assert np.max(np.abs(got / want - 1.0)) <= 64 * EPS, (kind, i)                             # DERIVED: ~10 operations plus the round trip
        assert np.allclose(np.asarray(st3.amplitudes)[i] ** 2 / 2.0, got, rtol=4 * EPS, atol=0.0)      # peak amplitude a: power density S = a^2 / 2
    # coherent sum vs the independent numpy sum of the per-target RF phasors of the mixer (E3b -> E5 -> the SAME constant gain for every target and instant)
    ph = np.asarray(r.mixer.target_rf_phasor_v)
    tot = np.sum(ph, axis=0)
    ok = np.isfinite(tot)
    assert np.max(np.abs(tot[ok] - np.asarray(r.mixer.coherent_rf_phasor_v)[ok])) <= 8 * EPS * np.max(np.abs(ph[:, ok]).sum(axis=0))
    ratio = np.abs(ph)[:, ok] / np.sqrt(np.asarray(st3.power_densities))[:, ok]
    assert np.max(np.abs(ratio / ratio[0, 0] - 1.0)) <= 1e-9, kind                                  # E3b amplitude -> E5 RF phasor: one real constant (port + chain gains)
    # incoherent vs coherent: |sum|^2 = sum |a_i|^2 + 2 sum_{i<j} Re(a_i conj a_j) (independent expansion)
    cross = sum(2.0 * np.real(ph[i] * np.conj(ph[j])) for i in range(4) for j in range(i + 1, 4))
    assert np.max(np.abs(np.abs(tot[ok]) ** 2 - (np.sum(np.abs(ph) ** 2, axis=0) + cross)[ok])) <= 64 * EPS * np.max(np.abs(ph[:, ok]).sum(axis=0)) ** 2
    # the per-target mixer outputs sum to the I/Q signal
    zi = np.asarray(r.mixer.target_complex_difference_v)
    zs = np.asarray(r.mixer.z_signal_v)
    ok2 = np.isfinite(zs)
    assert np.max(np.abs(zi.sum(axis=0)[ok2] - zs[ok2])) <= 16 * EPS * np.max(np.abs(zi).sum(axis=0)[ok2])
    assert r.truth.nominal.radial_velocity_mps.shape[0] == 4 and np.max(np.abs(r.truth.nominal.radial_velocity_mps[2] - 0.2)) < 1e-15   # ground truth kept apart, not used above


def test_s5_beats_follow_the_closed_forms(s5):
    kind, r = s5
    fb = np.asarray(r.mixer.beat_frequency_hz)
    fd = np.asarray(r.mixer.doppler_frequency_hz)
    ok = np.isfinite(fb[0])
    # static targets: f_D = 0; sawtooth beat = -S tau = -2 S R / c on the settled instants (CW: 0)
    loc = np.mod(np.arange(fb.shape[1]), 98)
    kept = ((loc >= 14) & (loc < 78)) if kind == "sawtooth" else np.ones(fb.shape[1], dtype=bool)      # inside the ramp, after the longest round trip (osc 1.2 m = 9.6 samples) and the transition
    for i, R in ((0, 0.25), (1, 0.55)):
        want = -2.0 * K.S_SAW * R / CS if kind == "sawtooth" else 0.0
        sel = ok & kept
        assert np.max(np.abs(fb[i][sel] - want)) <= 1e-9 * max(1.0, abs(want)) and np.max(np.abs(fd[i][sel])) == 0.0
    # constant velocity: exact Doppler -2 v / (c + v) f_tx (the project convention, exact for constant v); CW: f_tx = f0
    v = 0.2
    f_tx = np.asarray(r.tx_frequency_hz)
    sel = ok & kept
    tau2 = np.asarray(r.echoes.stage3.delays_s)[2]
    f_at_tx = np.asarray((K.SAW if kind == "sawtooth" else K.E6.scaled_waveform("cw")).inst_frequency(np.asarray(r.t_dense_s) - tau2))      # f at the TRANSMIT instant t - tau (exact relation)
    want_fd = -2.0 * v / (CS + v) * f_at_tx
    assert np.max(np.abs(fd[2][sel] - want_fd[sel])) <= 1e-8 * np.max(np.abs(want_fd[sel])) + 1e-12
    # oscillating row: the Doppler is the exact (kappa - 1) f of the retarded-time model: |f_D| <= 2 v_pk f_tx / (c - v_pk) (derived from |beta| <= v_pk / c)
    vpk = 2.0 * math.pi * 1.5 * 0.02
    assert np.max(np.abs(fd[3][sel])) <= 2.0 * vpk * np.max(f_tx[sel]) / (CS - vpk) * (1.0 + 1e-12)
    assert np.max(np.abs(fd[3][sel])) > 0.2 * 2.0 * vpk * np.max(f_tx[sel]) / CS


def s5_rd_run():
    """Three heterogeneous targets spaced by >= 0.4 m (>= 2.4 Hann cells): static (R = 0.25, Gamma 0.15, sigma 2), constant velocity (R = 0.65, v = +0.2 m/s), oscillating (R = 1.05, 2 cm, 1.5 Hz)."""
    specs = [mt.MotionTargetSpec(mt.StaticTrajectory(0.25), 0.15, 2.0),
             mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(0.65, 0.2), cmath.exp(1.0j), 1.0),
             mt.MotionTargetSpec(mt.SinusoidalTrajectory(1.05, 0.02, 1.5, 0.4, 0.0), 1.0, 1.0)]
    n = 40 * 98
    p = dict(t_rep_s=K.SAW.T_rep, t_keep_start_s=K.KEEP[0], t_keep_stop_s=K.KEEP[1], slope_hz_per_s=K.S_SAW, wavelength_m=0.2857, c_mps=CS, n_fft_range=512,
             n_fft_doppler=256, n_peaks=8)
    sc = ec.Scenario(K.scaled_mix(K.SAW, specs, model="vco"), K.FS_IF, n, 0.0, "s5rd", None, None, ec.ADCSpec(K.ADC_S), (ec.DSPStep("rd", "range_doppler", p),),
                     masked_policy="placeholder_zero")
    return ec.run(sc)


def test_s5_range_doppler_map_resolves_three_heterogeneous_targets_at_their_apparent_range_and_velocity():
    r = s5_rd_run()
    st8 = r.dsp["rd"].results["stage8"]
    cell = CS / (2.0 * K.S_SAW * 60 / K.FS_IF)
    thr = st8.separability.range_axis.threshold_units["in_phase"]                               # Stage 8.11 two-equal-lines threshold (DERIVED): 1.88 bins = 0.31 m
    assert 0.4 >= thr and st8.input_certified is False
    grid_r = CS / (2.0 * K.S_SAW) * K.FS_IF / 512
    grid_v = 0.2857 / (2.0 * 256 * K.SAW.T_rep)
    t_obs = 40 * K.SAW.T_rep
    pos = [p for p in st8.peaks if p.range_m > 0.0]
    # (range, velocity expected, range tolerance, velocity tolerance): the apparent range of a moving target lies between its first and last range (+ the reported coupling bias),
    # the oscillating one inside its excursion; one grid step of each padded axis added (the peak is a grid maximum)
    cases = [("static", 0.25, 0.0, grid_r, 1e-9),
             ("cv", 0.65 + 0.5 * 0.2 * t_obs, 0.2, 0.5 * 0.2 * t_obs + grid_r, grid_v),
             ("osc", 1.05, None, 0.02 + grid_r, 2.0 * math.pi * 1.5 * 0.02 + grid_v)]
    for name, R, v, tol_r, tol_v in cases:
        cand = [p for p in pos if abs(p.range_m - p.coupling_bias_m - R) <= tol_r + 1e-12]
        assert cand, (name, R, [(round(p.range_m, 4), round(p.velocity_mps, 3)) for p in pos])
        best = max(cand, key=lambda p: p.amplitude_v)
        if v is not None:
            assert abs(best.velocity_mps - v) <= tol_v, (name, best.velocity_mps)
        else:
            assert abs(best.velocity_mps) <= tol_v                                              # never above the peak speed of the oscillation (+ grid)
        assert best.migration == "WITHIN_CELL"
    # exactly three distinct range clusters carry the strong peaks: no spurious fourth target above 10 % of the strongest
    strong = [p for p in pos if p.amplitude_v >= 0.1 * max(q.amplitude_v for q in pos)]
    assert len({round(p.range_m / cell) for p in strong}) == 3

# ======================================================================================================= S6 antenna patterns / polarization
F0 = 2.4e9
LAM = K.C0 / F0
RECT = dict(a=0.30, b=0.15)
CIRC = dict(d=0.22)
TXP = ap.RectangularAperturePattern(RECT["a"], RECT["b"], LAM)
RXP = ap.CircularAperturePattern(CIRC["d"], LAM)
ETA_T, ETA_R = 0.8, 0.9
TXM = ap.AntennaModel(TXP, ETA_T)
RXM = ap.AntennaModel(RXP, ETA_R)
TX_OR = ap.Orientation(math.radians(10), math.radians(5), math.radians(15))
RX_OR = ap.Orientation(math.radians(-8), math.radians(2), math.radians(70))
LINK = pl.monostatic_link(pl.PolarizationState.linear(0.2), pl.PolarizationState.linear(0.5))      # PLF = cos^2(0.3)
GAMMA = 0.8 * cmath.exp(0.7j)
POS = (1.45, 0.30, 0.10)
G = ap.target_direction(POS)
A_IN, G_PA_DB, R_LOAD = 1.0, 20.0, 50.0
P_T = (A_IN ** 2 / (2.0 * R_LOAD)) * 10.0 ** (G_PA_DB / 10.0)
ADC_S6 = adc.ADCConfig(12, 2.0)


def s6_mix(spec):
    scene = ms.MotionSceneConfig(wf.CWWaveform(F0), txm.TxConfig(gain_db=G_PA_DB, R_load=R_LOAD), TXM.antenna_config(), A_IN, (spec,), "exact", None, 0.0)
    return em.ExtendedMixerConfig(scene, RXM.receive_config(F0), K.C5.MIX_CG, chain=K.C5.EX_CHAIN, iq=K.C5.IQ_IDEAL, tx_aperture_size_m=TXP.aperture_size_m)


def s6_run(spec, effs=()):
    dsp = (ec.DSPStep("disp", "cw_displacement", dict(wavelength_m=LAM, dc="none", fit_bracket_hz=(0.15, 0.25), t_ref_s=0.0)),)
    return ec.run(ec.Scenario(s6_mix(spec), 40.0, 1000, 0.0, "s6", None, None, ec.ADCSpec(ADC_S6), dsp, antenna_factors=effs))


def build_s6():
    traj = mt.SinusoidalTrajectory(G.range_m, 3.0e-3, 0.2, 0.8, 0.0)
    base = s6_run(mt.MotionTargetSpec(traj, GAMMA, 1.0))
    specs, effs = ec.patterned_targets([(traj, GAMMA, 1.0, G.direction)], ap.PlacedAntenna(TXP, TX_OR), ap.PlacedAntenna(RXP, RX_OR), LINK)
    pat = s6_run(specs[0], effs)
    return base, pat, effs[0]


@pytest.fixture(scope="module")
def s6():
    return build_s6()


def test_s6_pattern_and_polarization_change_the_amplitude_exactly_as_the_range_equation_predicts(s6):
    base, pat, eff = s6
    assert pat.antenna_factors[0] is eff and pat.status("antenna").status == "EVALUATED" and base.status("antenna").status == "NOT_REQUESTED"
    assert 0.05 < eff.power_factor < 0.95 and eff.polarization_loss_factor == pytest.approx(math.cos(0.3) ** 2, abs=1e-15)
    # (1) the I/Q amplitude ratio is sqrt(f_t f_r PLF) exactly (the chain is linear in Gamma): analog channel of E5
    zb, zp = np.asarray(base.mixer.z_signal_v), np.asarray(pat.mixer.z_signal_v)
    ratio = np.abs(zp) / np.abs(zb)
    assert np.max(np.abs(ratio - math.sqrt(eff.power_factor))) <= 64 * EPS * math.sqrt(eff.power_factor)
    # (2) I/Q phase unchanged: arg(zp / zb) = 0 to rounding (the pattern PHASE is not modelled, E2)
    assert np.max(np.abs(np.angle(zp / zb))) <= 64 * EPS
    # (3) the engine port power equals the range equation with angle-dependent gains written out independently of E2's coupling code (the E2 oracle, evaluated through E9)
    R_t = np.asarray(pat.echoes.stage3.reflection_ranges_m)[0]
    sigma = abs(GAMMA) ** 2 * 1.0
    want = P_T * (TXM.gain * eff.pattern_factor_tx) * (RXM.gain * eff.pattern_factor_rx) * eff.polarization_loss_factor * LAM ** 2 * sigma / (FOUR_PI ** 3 * R_t ** 4)
    got = np.asarray(pat.mixer.stage4.available_power_w)
    vpk = 2.0 * math.pi * 0.2 * 3.0e-3
    tol_model = 4.0 * vpk / K.C0 * 1.01 + 64 * EPS            # MODEL: the E3b amplitude is zeroth order in v / c: S ~ R(t_r)^-2 R(t)^-2 differs from R(t_r)^-4 by 4 beta (observed: 0.998 of this)
    assert np.max(np.abs(got / want - 1.0)) <= tol_model and np.max(np.abs(got / want - 1.0)) > 0.5 * 4.0 * vpk / K.C0
    wb = P_T * TXM.gain * RXM.gain * LAM ** 2 * sigma / (FOUR_PI ** 3 * R_t ** 4)
    assert np.max(np.abs(np.asarray(base.mixer.stage4.available_power_w) / wb - 1.0)) <= tol_model
    assert np.max(np.abs(got / np.asarray(base.mixer.stage4.available_power_w) - eff.power_factor)) <= 64 * EPS
    # the far-field indicator of E2 agrees with the port flag (the geometry is in the far field of both apertures)
    ff = ap.far_field_indicator(TXP.aperture_size_m, LAM, G.range_m)
    assert ff.in_far_field and bool(np.all(pat.mixer.stage4.port.far_field_tx))


def test_s6_recovered_displacement_is_unchanged_in_phase_by_the_pattern(s6):
    base, pat, eff = s6
    db, dp = base.dsp["disp"].results["displacement"], pat.dsp["disp"].results["displacement"]
    zb, zp = np.asarray(base.record.samples), np.asarray(pat.record.samples)
    delta = ADC_S6.step_v
    # DERIVED: each record is the analog channel plus a quantization vector of norm <= Delta / sqrt 2; the displacement of both differs by the phase errors of the two records
    bound = 2.0 * (K.LAM / (4 * math.pi)) * (math.asin(K.quant_vec_bound(delta) / np.min(np.abs(zb))) + math.asin(K.quant_vec_bound(delta) / np.min(np.abs(zp))))
    assert np.max(np.abs(db.displacement_m - dp.displacement_m)) <= bound
    assert np.min(np.abs(zp)) < np.min(np.abs(zb))                                                   # the amplitude did change (by sqrt(power factor))
    fb, fp = base.dsp["disp"].results["fit"], pat.dsp["disp"].results["fit"]
    assert abs(fb.f_hz - fp.f_hz) <= 1e-4 and abs(fb.amplitude_m - fp.amplitude_m) <= bound


def test_s6_polarization_zero_power_factor_and_bad_patterns_are_refused_or_flagged_by_name():
    with pytest.raises(ap.PatternRefusal) as ex:
        ec.patterned_targets([(mt.StaticTrajectory(1.5), 2.0, 1.0, G.direction)], TXP, RXP)
    assert ex.value.parameter == "gamma"
    with pytest.raises(ap.PatternRefusal):
        ec.patterned_targets([(mt.StaticTrajectory(1.5), 0.5, 1.0, [2.0, 0.0, 0.0])], TXP, RXP)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.patterned_targets([(1, 2)], TXP, RXP)
    assert ex.value.parameter == "items"




def test_s6_declared_effective_reflections_must_be_the_reflections_of_the_scene_targets(s6):
    # E9-R7: antenna_factors is a declaration; it is CHECKED against the scene (a bare-Gamma scene must not report the E2 stage EVALUATED)
    base, pat, eff = s6
    with pytest.raises(ec.ExtChainRefusal) as ex:
        dataclasses.replace(base.scenario, antenna_factors=(eff,))
    assert ex.value.parameter == "antenna_factors" and "patterned_targets" in str(ex.value)
    assert abs(base.scenario.mixer.scene.targets[0].reflection - eff.gamma_eff) > 0.1                    # the bare scene really carries another Gamma (0.61 + 0.52j vs 0.36 + 0.30j)
    # one declared factor per target: the same factor declared twice for one target is refused (no double counting)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        dataclasses.replace(pat.scenario, antenna_factors=(eff, eff))
    assert ex.value.parameter == "antenna_factors"
    # the matching scene is accepted and the stage is EVALUATED; a reflection that differs by rounding only (4 eps) is the same reflection, 1e-9 relative is not
    ok = dataclasses.replace(pat.scenario, antenna_factors=(eff,))
    assert ok.antenna_factors == (eff,)
    traj = pat.scenario.mixer.scene.targets[0].trajectory
    near = dataclasses.replace(pat.scenario, mixer=s6_mix(mt.MotionTargetSpec(traj, eff.gamma_eff * (1.0 + 4.0 * EPS), 1.0)))
    assert near.antenna_factors == (eff,)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        dataclasses.replace(pat.scenario, mixer=s6_mix(mt.MotionTargetSpec(traj, eff.gamma_eff * (1.0 + 1.0e-9), 1.0)))
    assert ex.value.parameter == "antenna_factors"
    assert pat.status("antenna").status == "EVALUATED" and "found" in pat.status("antenna").detail
