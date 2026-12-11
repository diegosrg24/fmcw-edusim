"""E6 (2) -- propagation of the E5 outputs through the IF chain: the declared input bounds (constant-velocity and oscillating rows) against
dense records, the filtered output against scipy.signal.lsim and against the accepted 6.2b propagation, I/Q branches against the two-real-channel
computation and the composed line prediction, SFCW dwell records, noise by linearity, refusals and the stated bound basis. SYNTHETIC.

Oracles (independent of fmcwsim/ext_if.py): scipy.signal.lsim (exact FOH of the continuous-time chain, scipy's own analog designs), denser E5
records (finite differences of the very signal and of the accepted per-target beat / amplitude arrays), the ACCEPTED if_motion.propagate_extended
(two different propagators must agree within the sum of their declared bounds), the accepted if_iq.iq_line_response and
if_motion.cw_harmonic_prediction, closed forms. Every tolerance is DERIVED in a comment or labelled EMPIRICAL.
"""
import cmath
import dataclasses
import math

import mpmath as mp
import numpy as np
import pytest
import scipy.fft as sf
import scipy.integrate as spi
import scipy.signal as sps

import test_ext_e5_common as C5
import test_ext_e6_common as E
from fmcwsim import ext_if as ei
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import if_iq as iqm
from fmcwsim import if_motion as mo
from fmcwsim import mixer_leakage as ml
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as st6

LP4 = flt.design("butterworth", 4, 1500.0)
CH_S1 = cas.IFChain(lpf=LP4)
CH_S2 = cas.IFChain(hpf=flt.design("butterworth", 1, 100.0, kind="highpass"), lpf=flt.design("butterworth", 2, 1500.0), gain_v=2.0)
KINDS = ["sawtooth", "triangle", "cw", "sfcw"]
SPAN = {"sawtooth": (6400, E.DT / 4), "triangle": (6400, E.DT / 4), "cw": (4000, E.DT / 2), "sfcw": (8000, 2.0e-6)}
MODEL = {"sawtooth": "vco", "triangle": "vco", "cw": None, "sfcw": "coherent"}
TOL = {"sawtooth": 0.5, "triangle": 0.2, "cw": 0.2, "sfcw": 1.0}
NEAR = [C5.MS(C5.CV(0.05, 0.2), 1.0, 1.0), C5.MS(C5.CV(0.12, -0.15), 0.6, 1.0)]       # |D| << T_step = 2 ms (SFCW dwell windows exist)


def scene_run(kind, iq=None, specs=None, refine=1, **kw):
    n, dt = SPAN[kind]
    cfg = E.scaled_cfg(kind, E.MS_CV if specs is None else specs, iq=iq, model=MODEL[kind], **kw)
    return cfg, em.simulate(cfg, E.scaled_t(n * refine, dt / refine))


def lsim_chain(chain, t, u):
    """scipy's exact-FOH response of the continuous-time chain (scipy analog designs) from rest."""
    b, a = E.scipy_chain_tf(chain)
    _, y, _ = sps.lsim(sps.lti(b, a), U=u, T=t)
    return y


def s5_reference(cfg, t):
    s4c = s4.Stage4Config(stage3=cfg.scene.stage3_config(), antenna=cfg.antenna, chain=cfg.chain, noise=cfg.stage4_noise)
    return s5.simulate(s5.Stage5Config(s4c, cfg.mixer, cfg.iq, cfg.delays, cfg.leakage), t)


def boundary_cells(t, bset):
    m = np.zeros(t.shape[0] - 1, dtype=bool)
    for b in bset:
        k = int(np.searchsorted(t, b, side="right")) - 1
        for j in (k - 1, k, k + 1):
            if 0 <= j < m.size:
                m[j] = True
    return m


# ==================================================================================== declared bounds vs a denser record
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("iq", [None, C5.IQ_BAD], ids=["real", "iq"])
def test_declared_inputs_dominate_a_denser_record_of_the_same_signal(kind, iq):
    cfg, r = scene_run(kind, iq)
    _, rd = scene_run(kind, iq, refine=4)
    dec = ei.declared_inputs(r)
    tf = np.asarray(rd.t_s)
    hf = np.diff(tf)
    chans = {"real": rd.if_signal_v} if iq is None else {"I": rd.i_signal_v, "Q": rd.q_signal_v}
    for bk, d in dec.items():
        u = np.asarray(chans[bk])
        assert np.all(np.isfinite(u)) and not np.any(rd.uncertain)
        assert np.max(np.abs(u)) <= d.input_sup_v                                        # sup (DERIVED) >= sample sup
        bad = boundary_cells(tf, d.boundaries)
        du = np.abs(np.diff(u)) / hf
        assert np.max(du[~bad]) <= np.max(d.input_lipschitz_v_per_s)                    # Lipschitz
        dd = np.abs(u[2:] - 2.0 * u[1:-1] + u[:-2]) / hf[0] ** 2
        okk = ~(bad[1:] | bad[:-1])
        assert np.max(dd[okk]) <= np.max(d.curvature_v_per_s2) * (1.0 + 1e-9)           # curvature
        assert d.status == "DERIVED" and set(d.terms) >= {"input_sup_v", "input_error_bound_v"}
        assert 0.0 < d.input_error_bound_v < 1e-6


def test_sup_of_a_lone_moving_target_is_tight_to_a_small_factor():
    """The catalogue sup is a bound at the closest range; the measured peak is within a factor of 2 for a lone target."""
    cfg, r = scene_run("cw", None, specs=[C5.MS(C5.CV(0.3, 0.2), 1.0, 1.0)])
    d = ei.declared_inputs(r)["real"]
    assert 0.5 * d.input_sup_v <= np.max(np.abs(r.if_signal_v)) <= d.input_sup_v


# ==================================================================================== propagation vs scipy.lsim and the bound
@pytest.mark.parametrize("chain", [CH_S1, CH_S2], ids=["lp", "hp-gain-lp"])
@pytest.mark.parametrize("kind", KINDS)
def test_output_equals_the_lsim_response_of_a_denser_record_within_the_declared_bound(kind, chain):
    cfg, r = scene_run(kind, None)
    _, rd = scene_run(kind, None, refine=4)
    p = ei.propagate(r, chain, output_tolerance_v=TOL[kind], settling_policy="flag")
    o = p.outputs["real"]
    yf = lsim_chain(chain, np.asarray(rd.t_s), np.asarray(rd.if_signal_v))
    yc = np.asarray(o.output_v)
    ok = ~np.asarray(o.masked)
    assert ok.sum() > 1000
    d = p.declared["real"]
    hf = (SPAN[kind][1] / 4.0)
    foh_fine = o.norms.h1_sp_upper * hf ** 2 * np.max(d.curvature_v_per_s2) / 8.0
    # |y_coarse - y_exact| <= bound_c (certified method) and |y_fine - y_exact| <= FOH_fine + rounding; both start from rest
    diff = np.abs(yc[ok] - yf[::4][ok])
    assert np.max(diff) <= np.max(np.asarray(o.output_error_bound_v)[ok]) + foh_fine + 1e-9 * max(1.0, np.max(np.abs(yf)))
    assert np.max(np.asarray(o.output_error_bound_v)[ok]) < np.max(np.abs(yf))          # the bound is not vacuous
    assert p.bound_status == "DERIVED" and p.label == "SYNTHETIC"


@pytest.mark.parametrize("kind", ["sawtooth", "triangle", "cw"])
def test_single_filter_output_agrees_with_the_accepted_62b_propagation(kind):
    """Two accepted propagators (6.2b propagate_samples, 6.3 propagate_chain) on the same Stage 5 field: |y1 - y2| <= b1 + b2."""
    cfg, r = scene_run(kind, None)
    ref = s5_reference(cfg, np.asarray(r.t_s))
    assert np.array_equal(ref.difference_v, r.if_signal_v, equal_nan=True)
    p = ei.propagate(r, CH_S1, output_tolerance_v=TOL[kind])
    b62 = mo.propagate_extended(LP4, ref, field="difference", transition_policy="filter", output_tolerance_v=TOL[kind],
                                residual_tolerance_v=math.inf)
    o = p.outputs["real"]
    y1, y2 = np.asarray(o.output_v), np.asarray(b62.output_v)
    ok = ~np.asarray(o.masked) & ~np.asarray(b62.masked)
    assert ok.sum() > 1000
    assert np.max(np.abs(y1[ok] - y2[ok])) <= np.max((np.asarray(o.output_error_bound_v) + np.asarray(b62.filtered.output_error_bound_v))[ok]) + 1e-9
    # the declared inputs reproduce the accepted 6.2b derivation: sup, per-cell curvature (triangle: the 6.2b rule), input error, Lipschitz
    d, di = p.declared["real"], b62.derived_inputs
    assert d.input_sup_v == pytest.approx(di["U_in_v"], rel=1e-12)
    assert np.allclose(np.asarray(d.curvature_v_per_s2), np.asarray(b62.curvature_v_per_s2), rtol=1e-12, atol=0.0)      # same sums, fsum order
    assert d.input_error_bound_v == pytest.approx(di["e_in_v"], rel=1e-9)
    assert np.max(d.input_lipschitz_v_per_s) <= di["U_prime_v_per_s"] * (1.0 + 1e-12)


# ==================================================================================== I/Q: two real channels, composed line prediction
@pytest.mark.parametrize("kind", ["cw", "triangle"])
def test_iq_branches_equal_the_two_real_channel_computation(kind):
    cfg, r = scene_run(kind, C5.IQ_BAD)
    chq = CH_S2
    p = ei.propagate(r, CH_S1, chain_q=chq, output_tolerance_v=TOL[kind])
    ch = p.channels()
    yi = lsim_chain(CH_S1, np.asarray(r.t_s), np.asarray(r.i_signal_v))
    yq = lsim_chain(chq, np.asarray(r.t_s), np.asarray(r.q_signal_v))
    ok = ~np.asarray(ch.masked)
    z_ref = yi + 1j * yq
    dz = np.abs(np.asarray(ch.output_z_v)[ok] - z_ref[ok])
    if kind == "cw":
        # no boundary: every cell is an exact FOH step in both computations: agreement to rounding (EMPIRICAL 1e-9 of the swing; observed ~1e-12)
        assert np.max(dz) <= 1e-9 * np.max(np.abs(z_ref))
    else:
        # cells cut by a declared boundary use exact holds (propagate_chain) instead of FOH: the difference is inside the declared bounds
        lim = (np.asarray(p.outputs["I"].output_error_bound_v) + np.asarray(p.outputs["Q"].output_error_bound_v))[ok]
        assert np.all(dz <= lim + 1e-9 * np.max(np.abs(z_ref)))
        assert np.max(dz) < 1e-3 * np.max(np.abs(z_ref))
    assert ch.architecture == "iq" and ch.input_v is None and ch.output_v is None
    assert np.allclose(np.asarray(ch.output_i_v)[ok], np.asarray(p.outputs["I"].output_v)[ok], rtol=0, atol=0)


def test_iq_cw_line_equals_the_accepted_composed_prediction_with_mismatched_chains():
    """CW constant-velocity target: z' = desired z0 + image conj(z0) (accepted iq_line_response) + the quasi-static and transient terms.
    DERIVED tolerance: with z0 = a(t) e^{j phi(t)}, phi' = 2 pi f_line constant, y - H(f) z0 = int h(s) e^{j phi(t - s)} (a(t - s) - a(t)) ds, hence
    |y - H z0| <= a_max r M1 e^{r s_max} with M1 = int s |h_sp| ds (numerical, Simpson); the rest-start transient is <= 2 U tail (6.3 norms)."""
    specs = [C5.MS(C5.CV(2.0, 0.3), 1.0, 1.0)]
    cfg, r = scene_run("cw", C5.IQ_BAD, specs=specs, delays=False)
    chi, chq = CH_S1, cas.IFChain(lpf=flt.design("bessel", 3, 1800.0), gain_v=1.1)
    p = ei.propagate(r, chi, chain_q=chq, output_tolerance_v=0.2)
    tg = r.signal.targets
    f_line = float(np.nanmedian(np.asarray(tg.target_desired_frequency_hz)[0]))
    a, b = complex(tg.coefficient_a), complex(tg.coefficient_b)
    z0 = np.asarray(tg.target_desired_component_v)[0] / a
    cdc = complex(r.signal.dc_component_v)
    resp = iqm.iq_line_response(chi, chq, [f_line], a, b, cdc.real, cdc.imag)
    zss = resp.desired_factor[0] * z0 + resp.image_factor[0] * np.conj(z0) + resp.dc_v
    ch = p.channels()
    t = np.asarray(r.t_s)
    U = max(p.declared["I"].input_sup_v, p.declared["Q"].input_sup_v)
    tail = np.maximum(iqm.chain_norms(chi).tail(t - t[0]), iqm.chain_norms(chq).tail(t - t[0]))
    ok = ~np.asarray(ch.masked)
    err = np.abs(np.asarray(ch.output_z_v) - zss)
    # quasi-static term: amplitude modulation rate r <= 2 v / R_min (target 2 m receding, v = 0.3 m/s), memory scale s_max = 1 ms (6 time constants)
    r_mod = 2.0 * 0.3 / 2.0
    s = np.linspace(0.0, 1.0e-3, 4001)
    M1 = 0.0
    for ch_ in (chi, chq):
        h = ei.impulse_response(ch_, s).h_sp_per_s
        M1 = max(M1, float(spi.simpson(s * np.abs(h), x=s)))
    a_max = max(np.max(np.abs(z0)), 1e-300)
    qs = 2.0 * a_max * r_mod * M1 * math.exp(r_mod * 1.0e-3) * (1.0 + abs(b) / abs(a)) * 1.3
    lim = 2.0 * U * tail + np.asarray(p.outputs["I"].output_error_bound_v) + np.asarray(p.outputs["Q"].output_error_bound_v) + qs + 1e-9
    assert np.all(err[ok] <= lim[ok])
    late = ok & (t > t[0] + 1.5e-3)
    assert late.sum() > 1000 and np.max(err[late]) < 0.02 * np.max(np.abs(zss))
    assert np.max(np.abs(resp.image_factor)) > 0.0                    # the mismatched chains + imbalance give an image line (not a trivial case)


# ==================================================================================== oscillating target (the researcher's 0.2 Hz case)
def theta0_by_fit(case, t, u, A):
    """Carrier phase theta0 of u = A cos(theta0 - (4 pi / lambda) x_r sin(w (t - t_ref) + phi_m)) by 1-D least squares (independent of E5)."""
    import scipy.optimize as so
    tr = case.trajectory
    beta = 4.0 * math.pi * tr.amplitude_m / case.wavelength_m
    s = np.sin(E.TWO_PI * tr.frequency_hz * (t - tr.t_ref_s) + tr.phase_rad)
    th = np.linspace(-math.pi, math.pi, 721)
    cost = [np.sum((u - A * np.cos(x - beta * s)) ** 2) for x in th]
    x0 = th[int(np.argmin(cost))]
    res = so.minimize_scalar(lambda x: np.sum((u - A * np.cos(x - beta * s)) ** 2), bracket=(x0 - 0.01, x0, x0 + 0.01), tol=1e-14)
    return float(res.x), beta


LAB_FAR = dict(range_mean_m=150.0, A_in=1.0e4)       # R_mean = 150 m: the relative amplitude modulation 4 x_r / R is 8e-5 (the equivalent input of
#                                                      the accepted prediction has a constant amplitude); A_in scaled so that the amplitude is ~ 10 mV


@pytest.mark.parametrize("chain,name", [(E.CH_LAB, "hpf+lpf"), (cas.IFChain(lpf=E.LP2), "lpf"), (cas.IFChain(hpf=E.HP1), "hpf")])
def test_lab_oscillation_through_lpf_and_ac_coupling_equals_the_jacobi_anger_steady_state(chain, name):
    """Periodic start (the 0.2 Hz motion is periodic with T = 5 s): the output is the periodic steady state, to be compared with the accepted
    cw_harmonic_prediction (Jacobi-Anger, DFT Bessel) of the equivalent input u = A cos(phi0 + beta sin(w t)) shifted by the mechanical phase."""
    case, cfg, r = E.lab_result(T=15.0, dt=0.025, phase_rad=0.8, **LAB_FAR)
    p = ei.propagate(r, chain, output_tolerance_v=1e-4, initial_state="periodic", period_s=5.0)
    o = p.outputs["real"]
    t = np.asarray(r.t_s)
    u = np.asarray(r.if_signal_v)
    tr = case.trajectory
    env = np.abs(np.asarray(r.target_rf_phasor_v[0])) * r.voltage_conversion
    A = float(np.max(env))
    th0, beta = theta0_by_fit(case, t, u, A)
    # u(t) = A cos(th0 - beta sin(w t + phi_m)): equivalent input with phase0 = -th0, displacement +x_r, time shifted by phi_m / w
    inp = mo.respiration_if_input(t, amplitude_v=A, wavelength_m=case.wavelength_m, displacement_m=tr.amplitude_m, rate_hz=tr.frequency_hz,
                                  phase0_rad=-th0)
    pred = mo.cw_harmonic_prediction(chain, inp)
    shift = tr.phase_rad / (E.TWO_PI * tr.frequency_hz)
    ypred = pred.evaluate(t + shift)
    assert not np.any(np.asarray(o.masked)) and not np.any(p.warm_up)
    # mismatch of the equivalent input (MODEL approximations of E3b / E3a, DERIVED bounds):
    #  retardation: |phi_true - phi_model| <= (4 pi / lambda) v_m R_hi / (c - v_m);  amplitude: |a - A| <= A (1 - (R_lo / R_hi)^2)
    dphi = 4.0 * math.pi / case.wavelength_m * tr.max_speed * (tr.range_mean_m + tr.amplitude_m) / (E.C0 - tr.max_speed)
    damp = 1.0 - ((tr.range_mean_m - tr.amplitude_m) / (tr.range_mean_m + tr.amplitude_m)) ** 2
    model = A * np.cos(th0 - beta * np.sin(E.TWO_PI * tr.frequency_hz * t + tr.phase_rad))
    misfit = float(np.max(np.abs(u - model)))
    assert misfit <= 2.0 * A * (dphi + damp)                          # factor 2: the L2-optimal theta0 differs slightly from the true one
    tv = float(o.norms.tv_upper)
    lim = np.max(np.asarray(o.output_error_bound_v)) + pred.truncation_output_bound_v + pred.coefficient_error_bound_v + tv * misfit + 1e-12
    err = np.max(np.abs(np.asarray(o.output_v) - ypred))
    assert err <= lim, (err, lim)
    # sharpness: the allowed mismatch is a small fraction of the oscillation seen at the output (the check is not vacuous)
    swing = np.ptp(ypred)
    assert lim < 0.05 * swing and swing > 0.0, (lim, swing)


def test_oscillation_lines_reuse_the_accepted_prediction_and_match_a_direct_dft():
    case, cfg, r = E.lab_result(T=15.0, dt=0.025, **LAB_FAR)
    lines = ei.oscillation_lines(r, E.CH_LAB)
    assert lines.role.startswith("THEORY") and lines.rate_hz == pytest.approx(0.2)
    from scipy import special
    beta = 4.0 * math.pi * 3.0e-3 / case.wavelength_m
    A = lines.amplitude_v
    n = lines.harmonic_index
    assert np.max(np.abs(lines.bessel_j - special.jv(n, beta))) <= 1e-12
    assert np.allclose(lines.envelope_line_v, A * np.abs(special.jv(n, beta)), rtol=1e-12, atol=1e-18)
    h = cas.chain_response(E.CH_LAB, lines.frequencies_hz).h
    assert np.allclose(lines.transfer_h, h, rtol=1e-12, atol=1e-15) and np.allclose(lines.output_line_v, A * np.abs(special.jv(n, beta)) * np.abs(h), rtol=1e-12)
    # the complex envelope of the I/Q record has lines A J_n at n f_m: DFT over 3 whole periods (T_obs = 15 s)
    case2, cfg2, r2 = E.lab_result(iq=C5.IQ_IDEAL, T=15.0, dt=0.025, **LAB_FAR)
    z = np.asarray(r2.z_v)
    import scipy.fft as sf
    Z = sf.fft(z) / z.size
    f = sf.fftfreq(z.size, 0.025)
    k1 = int(np.argmin(np.abs(f - 0.2)))
    env = np.abs(r2.target_rf_phasor_v[0]) * r2.voltage_conversion
    A_iq = float(np.max(env))
    damp = 1.0 - ((1.5e2 - 3e-3) / (1.5e2 + 3e-3)) ** 2
    # |Z_1 - A J_1| <= mean |a - A| <= A damp (amplitude modulation, sup norm) + A beta dphi-level terms (negligible): relative to A J_1
    assert abs(abs(Z[k1]) - A_iq * abs(special.jv(1, beta))) <= 2.0 * damp * A_iq + 1e-12


def measured_osc(rd, cfg_f0):
    """Measured sup of |theta'|, |theta''|, |a'/a|, |a''/a| from the DENSE record through the accepted per-target arrays (independent of ext_if)."""
    t = np.asarray(rd.t_s)
    h = t[1] - t[0]
    fb = np.asarray(rd.beat_frequency_hz[0])
    om = E.TWO_PI * fb
    V = np.abs(np.asarray(rd.target_rf_phasor_v[0]))
    la = np.log(V)
    dla = (la[2:] - la[:-2]) / (2 * h)
    ddla = (la[2:] - 2 * la[1:-1] + la[:-2]) / h ** 2
    return {"omega": float(np.max(np.abs(om))), "omega_dot": float(np.max(np.abs((om[2:] - om[:-2]) / (2 * h)))),
            "r": float(np.max(np.abs(dla))), "r2": float(np.max(np.abs(ddla + dla ** 2)))}


def test_oscillating_row_constants_dominate_and_are_tight_in_the_small_excursion_regime():
    """Lab case (x_r / R = 0.2 %): the extremes of |theta'|, |theta''|, |a'/a|, |a''/a| nearly coincide, so the closed forms are tight."""
    case, cfg, r = E.lab_result(T=15.0, dt=0.025)
    d = ei.declared_inputs(r)["real"]
    row = d.oscillating_rows[0]
    _, _, rd = E.lab_result(T=15.0, dt=0.025 / 8)
    m = measured_osc(rd, 2.4e9)
    for k in ("omega", "omega_dot", "r", "r2"):
        assert m[k] <= row[k] * (1.0 + 1e-6), (k, m[k], row[k])
        assert m[k] >= 0.95 * row[k], (k, m[k], row[k])                  # tight to 5 % (simultaneous-extremum looseness only)
    assert d.status == "DERIVED_CONDITIONAL" and "NOT_EVALUATED" in d.terms["input_error_bound_v"] and d.rows == ("d:osc0",)
    # composition of the declared arrays from the row (the module's own statement) and dominance over the measured derivatives of u
    A = row["A_hat"]
    assert d.input_lipschitz_v_per_s[0] == pytest.approx(A * (row["omega"] + row["r"]), rel=1e-12)
    assert d.curvature_v_per_s2[0] == pytest.approx(A * (row["omega"] ** 2 + row["omega_dot"] + 2 * row["r"] * row["omega"] + row["r2"]), rel=1e-12)
    u = np.asarray(rd.if_signal_v)
    h = 0.025 / 8
    assert np.max(np.abs(np.diff(u))) / h <= d.input_lipschitz_v_per_s[0]
    assert np.max(np.abs(u[2:] - 2 * u[1:-1] + u[:-2])) / h ** 2 <= d.curvature_v_per_s2[0] * (1 + 1e-6)
    assert np.max(np.abs(u)) <= d.input_sup_v and d.input_sup_v <= 1.02 * np.max(np.abs(u)) * (1.5 / (1.5 - 3e-3)) ** 2


# ---- a LARGE excursion and a HIGH-beta oscillation: the amplitude-modulation and 1 / (1 - beta) terms are not negligible there
def big_osc_run(R_mean, x, f_m, c=E.C_S, f0=1.0e3, T=5.0, dt=0.002, phase=0.7):
    tr = mt.SinusoidalTrajectory(R_mean, x, f_m, phase)
    sc = ms.MotionSceneConfig(E.wf.CWWaveform(f0), C5.TXC, C5.ANT, 0.3, (mt.MotionTargetSpec(tr, 0.8 * cmath.exp(0.4j), 1.0),), c=c)
    cfg = em.ExtendedMixerConfig(sc, E.scaled_antenna(), C5.MIX_MULT, chain=C5.EX_CHAIN)
    return tr, cfg, em.simulate(cfg, np.arange(int(T / dt)) * dt + 1e-3)


def test_large_excursion_row_constants_dominate_the_measured_values():
    """R in [0.5, 3.5] m: the amplitude varies by (3.5 / 0.5)^2 = 49: the r, r2 terms are essential. The closed forms use the closest range for
    every term, the measured extremes occur at different instants: dominance holds and the looseness is bounded by (R_hi / R_lo) (1 + beta) / (1 - beta)."""
    tr, cfg, r = big_osc_run(2.0, 1.5, 0.2, dt=0.0025, T=5.0)
    dec = ei.declared_inputs(r)["real"]
    _, _, rd = big_osc_run(2.0, 1.5, 0.2, dt=0.0025 / 4, T=5.0)
    m = measured_osc(rd, 1.0e3)
    row = dec.oscillating_rows[0]
    for k in ("omega", "omega_dot", "r", "r2"):
        assert m[k] <= row[k] * (1.0 + 1e-6), (k, m[k], row[k])
    assert m["omega"] >= 0.99 * row["omega"] and m["omega_dot"] >= 0.5 * row["omega_dot"]
    assert m["r"] >= 0.1 * row["r"] and m["r2"] >= 0.05 * row["r2"]
    u = np.asarray(rd.if_signal_v)
    h = 0.0025 / 4
    assert np.max(np.abs(np.diff(u))) / h <= dec.input_lipschitz_v_per_s[0]
    assert np.max(np.abs(u[2:] - 2 * u[1:-1] + u[:-2])) / h ** 2 <= dec.curvature_v_per_s2[0] * (1 + 1e-6) and np.max(np.abs(u)) <= dec.input_sup_v
    env = np.abs(rd.target_rf_phasor_v[0])
    assert env.max() / env.min() > 10.0
    p = ei.propagate(r, cas.IFChain(lpf=flt.design("butterworth", 2, 40.0)), output_tolerance_v=1.0)
    assert p.bound_status == "DERIVED_CONDITIONAL"


def test_high_beta_oscillation_needs_the_one_over_one_minus_beta_factors():
    """f_m = 190 Hz, x = 0.5 m, c = 1000 m/s: v_m = 597 m/s = 0.597 c: the exact Doppler reaches 2 beta / (1 - beta) f0 = 3 f0 > the first-order 2 beta f0."""
    tr, cfg, r = big_osc_run(3.0, 0.5, 190.0, dt=1.25e-5, T=0.02, phase=0.0)
    dec = ei.declared_inputs(r)["real"]
    _, _, rd = big_osc_run(3.0, 0.5, 190.0, dt=1.25e-5 / 8, T=0.02, phase=0.0)
    m = measured_osc(rd, 1.0e3)
    row = dec.oscillating_rows[0]
    bm = tr.max_speed / E.C_S
    assert 0.59 < bm < 0.60
    for k in ("omega", "omega_dot", "r", "r2"):
        assert m[k] <= row[k] * (1.0 + 1e-6), (k, m[k], row[k])
    # omega is attained (approaching half-cycle): ratio ~ 1; the exact value exceeds the first-order one by 1 / (1 - beta) ~ 1.45
    assert m["omega"] >= 0.999 * row["omega"] and row["omega"] > 1.3 * E.TWO_PI * 1.0e3 * 2.0 * bm
    # omega_dot: the closed form carries the worst-case (1 - beta)^-3; the attained value is at v = 0 (beta = 0): ratio >= (1 - beta)^3
    assert m["omega_dot"] >= 0.98 * row["omega_dot"] * (1.0 - bm) ** 3
    u = np.asarray(rd.if_signal_v)
    h = 1.25e-5 / 8
    assert np.max(np.abs(np.diff(u))) / h <= dec.input_lipschitz_v_per_s[0]
    assert np.max(np.abs(u[2:] - 2 * u[1:-1] + u[:-2])) / h ** 2 <= dec.curvature_v_per_s2[0] * (1 + 1e-6)
    # at beta_m = 0.6 the simultaneous worst case of the phase acceleration is NOT at v = 0: the true sup of |tau"| exceeds the value 2 a_m / c a
    # first-power denominator would give; the (1 - beta)^-3 of the closed form is needed (a mutant with (1 - beta)^-1 is violated here)
    assert m["omega_dot"] > E.TWO_PI * 1.0e3 * 2.0 * tr.max_acceleration / E.C_S * 1.05


def osc_closed_forms_mp(R_mean, x, f_m, c, dps=50):
    """INDEPENDENT 50-digit mpmath evaluation of the DERIVED oscillating-row constants (module notes 2.3; independent derivation in the test below):
    omega = 2 pi f0 * 2 beta_m / (1 - beta_m)  (without the 2 pi f0 factor here), Omega ~ 2 a_m / (c (1 - beta_m)^3), r = 2 v_m / ((1 - beta_m) R_lo),
    r2 = r^2 + 2 q'max, q'max = (a_m R_hi + v_m^2 (1 + beta_m)) / ((1 - beta_m)^3 R_lo^2)."""
    mp.mp.dps = dps
    R_mean, x, f_m, c = (mp.mpf(v) for v in (R_mean, x, f_m, c))
    w = 2 * mp.pi * f_m
    vm, am = w * x, w * w * x
    bm = vm / c
    R_lo, R_hi = R_mean - x, R_mean + x
    rr = 2 * vm / ((1 - bm) * R_lo)
    qd = (am * R_hi + vm * vm * (1 + bm)) / ((1 - bm) ** 3 * R_lo ** 2)
    return {"omega_over_2pif0": 2 * bm / (1 - bm), "omega_dot_over_2pif0": 2 * am / (c * (1 - bm) ** 3), "r": rr, "r2": rr * rr + 2 * qd}


def exact_retarded_sups(R_mean, x, f_m, c, n=400001):
    """BRUTE-FORCE true sups over one mechanical period of the retarded-time model (independent of the closed forms and of ext_if): with t_r the
    reflection instant, R = R_mean + x sin(w t_r), v = x w cos, a = -x w^2 sin, beta = v / c, dt / dt_r = 1 + beta (c (t - t_r) = R(t_r)):
      tau = t - t_tx = 2 R(t_r) / c exactly;  theta' / (2 pi f0) = -d tau / dt = -2 beta / (1 + beta);  |theta''| / (2 pi f0) = |d^2 tau / dt^2| = 2 |a| / (c (1 + beta)^3);
      amplitude a_amp ~ R(t_r)^-2: a'/a = -2 q, q = v / ((1 + beta) R); a''/a = 4 q^2 - 2 dq/dt, dq/dt = (a R - (1 + beta) v^2) / ((1 + beta)^3 R^2)."""
    w = 2.0 * math.pi * f_m
    tr_ = np.linspace(0.0, 2.0 * math.pi / w, n)
    R = R_mean + x * np.sin(w * tr_)
    v = x * w * np.cos(w * tr_)
    a = -x * w * w * np.sin(w * tr_)
    b = v / c
    q = v / ((1.0 + b) * R)
    qd = (a * R - (1.0 + b) * v ** 2) / ((1.0 + b) ** 3 * R ** 2)
    return {"omega_over_2pif0": float(np.max(np.abs(2.0 * b / (1.0 + b)))), "omega_dot_over_2pif0": float(np.max(2.0 * np.abs(a) / (c * (1.0 + b) ** 3))),
            "r": float(np.max(np.abs(2.0 * q))), "r2": float(np.max(np.abs(4.0 * q * q - 2.0 * qd)))}


@pytest.mark.parametrize("R_mean,x,f_m", [(2.0, 1.5, 0.2), (3.0, 0.5, 190.0), (1.5, 0.003, 0.2)], ids=["large-excursion", "high-beta", "lab-like"])
def test_oscillating_row_closed_forms_are_pinned_exactly_and_dominate_the_brute_force_retarded_time_sups(R_mean, x, f_m):
    """Review F4 (b): the r2 row term must use R_hi in the numerator of q' and R_lo in the denominator, omega and Omega their stated forms: the four
    constants equal an INDEPENDENT 50-digit mpmath evaluation of the derived closed forms (rel 1e-12: floating-point evaluation only), AND dominate the
    brute-force true sups of the exact retarded-time model (dominance cannot see a bound that is only slightly different, the pin can)."""
    tr, cfg, r = big_osc_run(R_mean, x, f_m, dt=min(0.0025, 0.05 / max(f_m, 1.0)) if f_m < 100 else 1.25e-5, T=5.0 if f_m < 100 else 0.02,
                             phase=0.0 if f_m > 100 else 0.7)
    row = ei.declared_inputs(r)["real"].oscillating_rows[0]
    f0 = 1.0e3
    mpv = osc_closed_forms_mp(R_mean, x, f_m, E.C_S)
    assert row["omega"] == pytest.approx(float(mpv["omega_over_2pif0"]) * E.TWO_PI * f0, rel=1e-12)
    assert row["omega_dot"] == pytest.approx(float(mpv["omega_dot_over_2pif0"]) * E.TWO_PI * f0, rel=1e-12)
    assert row["r"] == pytest.approx(float(mpv["r"]), rel=1e-12)
    assert row["r2"] == pytest.approx(float(mpv["r2"]), rel=1e-12)
    ex = exact_retarded_sups(R_mean, x, f_m, E.C_S)
    assert row["omega"] >= ex["omega_over_2pif0"] * E.TWO_PI * f0 * (1.0 - 1e-9)
    assert row["omega_dot"] >= ex["omega_dot_over_2pif0"] * E.TWO_PI * f0 * (1.0 - 1e-9)
    assert row["r"] >= ex["r"] * (1.0 - 1e-9)
    assert row["r2"] >= ex["r2"] * (1.0 - 1e-9)
    # omega is attained exactly (beta = -beta_m): the closed form is the sup, not a loose bound
    assert row["omega"] == pytest.approx(ex["omega_over_2pif0"] * E.TWO_PI * f0, rel=1e-6)


def test_oscillating_alias_delay_range_is_the_exact_retarded_time_range():
    """Review F4 (c): tau = 2 R(t_r) / c EXACTLY (c (t - t_r) = R(t_r), tau = t - t_r + R / c), hence the range over a record is bounded by
    [2 R_lo / c, 2 R_hi / c] and attains both ends over a period. The E3b per-sample delays of a record that spans several periods never go below the
    declared minimum (a minimum taken from R_mean would be violated) and come within the sampling step of it; both ends are tight."""
    R_mean, x, f_m = 2.0, 1.5, 0.2
    tr, cfg, r = big_osc_run(R_mean, x, f_m, dt=0.001, T=11.0)
    spec = st6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 1500.0))
    comps, fbm, dopp, taus, sband = ei.aaf_scene_components(r, spec)
    tmin, tmax = taus["target0"]
    assert tmin == pytest.approx(2.0 * (R_mean - x) / E.C_S, rel=1e-14) and tmax == pytest.approx(2.0 * (R_mean + x) / E.C_S, rel=1e-14)
    d = np.asarray(r.stage4.stage3.delays_s)[0]                                    # E3b round-trip delays, a separate (accepted) evaluation
    ok = np.isfinite(d) & ~np.asarray(r.uncertain)
    assert ok.sum() > 10000
    assert np.min(d[ok]) >= tmin * (1.0 - 1e-12) and np.max(d[ok]) <= tmax * (1.0 + 1e-12)               # the declared range contains every delay
    # tightness: near the extremum R(t) ~ R_lo + a_m dt^2 / 2 with a_m = (2 pi f)^2 x and |dt| <= 0.0005 s
    gap = 0.5 * (E.TWO_PI * f_m) ** 2 * x * 0.0005 ** 2 * 2.0 / E.C_S
    assert np.min(d[ok]) - tmin <= gap * 1.01 + 1e-15 and tmax - np.max(d[ok]) <= gap * 1.01 + 1e-15
    assert tmin < 2.0 * R_mean / E.C_S < tmax                                                              # R_mean is neither end


def test_sfcw_settling_bound_is_the_worst_case_two_U_tail_of_a_first_order_chain():
    """Review F4 (a). DwellRecord.settling_bound_v = 2 U tail(t_level - t_window_start): the worst case of |y - H(0) b| for an input that equals the level
    b after the window start and was bounded by U before it, with |b| = U (previous dwell at -U): |y - H(0) b| = (|b| + U) int_tau^inf |h| = 2 U int_tau^inf |h|.
    For ONE first-order low-pass (h > 0) the tail is closed-form: int_tau^inf h = H(0) e^{-2 pi f_c tau} (DC gain H(0) = G_v), so the worst-case deviation is
    exactly 2 U H(0) e^{-2 pi f_c tau}: the stated bound equals it (rel 1e-9) and a bound of U tail (half) would be violated by the worst case."""
    stat = [C5.MS(C5.STATIC(0.05), 1.0, 1.0), C5.MS(C5.STATIC(0.12), 0.5, 1.0)]
    cfg, r = scene_run("sfcw", None, specs=stat)
    fc, G = 3000.0, 1.5
    chain = cas.IFChain(lpf=flt.design("butterworth", 1, fc), gain_v=G)
    p = ei.propagate(r, chain, output_tolerance_v=5.0, settling_policy="flag", settling_ratio=0.5)
    U = p.declared["real"].input_sup_v
    done = [x for x in p.dwells["real"] if x.settled]
    assert len(done) >= 6
    for x in done:
        tau = x.level_instant_s - x.window_start_s
        worst = 2.0 * U * G * math.exp(-E.TWO_PI * fc * tau)                      # exact worst-case deviation (closed form, independent of if_iq)
        assert x.settling_bound_v == pytest.approx(worst, rel=1e-9)               # equals the worst case: twice (not once) U tail
    # the worst-case response itself (scipy step response of the same chain, input -U then +U) equals the closed form at tau of the order of the time constant
    b, a = E.scipy_chain_tf(chain)
    for tau in (2.0e-5, 8.0e-5, 2.5e-4):
        _, s = sps.step(sps.lti(b, a), T=np.array([0.0, tau]))
        dev = 2.0 * U * abs(s[1] - G)                                              # y(tau) - H0 U for u = -U (t < 0), +U (t >= 0), started at its steady state
        assert dev == pytest.approx(2.0 * U * G * math.exp(-E.TWO_PI * fc * tau), rel=1e-9)


def test_input_error_bound_is_the_callers_assumption_when_the_bound_is_not_evaluated():
    case, cfg, r = E.lab_result()
    p0 = ei.propagate(r, E.CH_LAB, output_tolerance_v=1e-3)
    p1 = ei.propagate(r, E.CH_LAB, output_tolerance_v=1e-3, input_error_bound_v=1e-9)
    assert p0.bound_status == p1.bound_status == "DERIVED_CONDITIONAL"
    assert "EXCLUDES" in p0.bound_terms["input_error_bound_v"] and "ASSUMED" in p1.bound_terms["input_error_bound_v"]
    o0, o1 = p0.outputs["real"], p1.outputs["real"]
    assert np.max(o1.output_error_bound_v) == pytest.approx(np.max(o0.output_error_bound_v) + o0.norms.tv_upper * 1e-9, rel=1e-9)
    assert np.array_equal(o0.output_v, o1.output_v, equal_nan=True)


# ==================================================================================== SFCW dwell records
def test_uncertain_instants_are_masked_not_filtered_and_stay_masked():
    """Instants AT the echo / LO segment boundaries are flagged uncertain by E3b: the declared input is NaN there, the propagator bridges them from the
    valid neighbours and the output is NaN (masked stays masked); the other samples are finite."""
    cfg = E.scaled_cfg("sawtooth", [C5.MS(C5.STATIC(0.3), 1.0, 1.0)], model="vco")
    T_rep = 12.25e-3
    b_lo = T_rep + E.TAU_LO                                  # the LO leaves the ramp at T_rep + tau_lo
    b_echo = T_rep + E.TAU_RX + 2.0 * 0.3 / E.C_S          # the echo of the reset arrives at T_rep + tau_rx + tau
    t = np.unique(np.concatenate([E.scaled_t(7000, E.DT / 4), [b_lo, b_echo]]))
    r = em.simulate(cfg, t)                                   # E5 / Stage 5 give NaN at the uncertain instants (exclude_uncertain or not)
    unc = np.asarray(r.uncertain)
    assert unc.any() and unc.sum() <= 4 and np.all(np.isnan(np.asarray(r.if_signal_v)[unc]))
    d = ei.declared_inputs(r)["real"]
    assert np.all(np.isnan(np.asarray(d.u_v)[unc])) and np.array_equal(np.asarray(d.uncertain), unc & ~np.asarray(r.out_of_domain_any))
    p = ei.propagate(r, CH_S1, output_tolerance_v=TOL["sawtooth"])
    m = np.asarray(p.masked)
    assert np.all(m[unc]) and not np.any(m[~unc])
    assert np.all(np.isnan(np.asarray(p.outputs["real"].output_v)[unc])) and np.all(np.isfinite(np.asarray(p.outputs["real"].output_v)[~unc]))
    assert np.all(np.isnan(p.channels().output_v[unc]))


def test_sfcw_dwell_records_predict_the_dc_level_output():
    stat = [C5.MS(C5.STATIC(0.05), 1.0, 1.0), C5.MS(C5.STATIC(0.12), 0.5, 1.0)]
    cfg, r = scene_run("sfcw", None, specs=stat)
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0), gain_v=1.5)
    p = ei.propagate(r, chain, output_tolerance_v=5.0, settling_policy="flag", settling_ratio=0.5)
    recs = p.dwells["real"]
    assert len(recs) >= 8 and all(x.dc_level for x in recs)
    b, a = E.scipy_chain_tf(chain)
    H0 = float(b[-1] / a[-1])                                                  # polynomial value at s = 0 (scipy designs)
    done = [x for x in recs if x.settled]
    assert len(done) >= 6
    for x in done:
        assert x.transfer_dc == pytest.approx(H0, rel=1e-9)
        assert x.predicted_output_v == pytest.approx(H0 * x.level_v, rel=1e-12)
        assert abs(x.output_v - x.predicted_output_v) <= x.output_error_bound_v + x.settling_bound_v + 1e-9
        assert x.window_end_s > x.window_start_s and x.settled_from_s >= x.window_start_s
    # the dwell windows start after the transition |D| = tau_rx - tau_lo + 2 R / c (R = 0.12 m worst case) of their dwell boundary
    tau_D = E.TAU_RX - E.TAU_LO + 2.0 * 0.12 / E.C_S
    t0 = float(r.t_s[0])
    inner = [x for x in recs if x.window_start_s > t0]                         # the first dwell(s) are clipped by the record start
    assert len(inner) >= 6
    assert all(x.window_start_s >= x.dwell_index * 2.0e-3 + E.TAU_LO + 0.9 * (E.TAU_RX - E.TAU_LO + 2.0 * 0.05 / E.C_S) for x in inner)
    assert all(x.window_start_s <= x.dwell_index * 2.0e-3 + E.TAU_LO + 1.1 * tau_D for x in inner)


def test_sfcw_moving_target_dwell_has_no_dc_prediction_and_settling_guard_refuses():
    cfg, r = scene_run("sfcw", None, specs=NEAR)
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0))
    p = ei.propagate(r, chain, output_tolerance_v=5.0, settling_policy="flag", settling_ratio=0.5)
    assert len(p.dwells["real"]) >= 8
    assert any(not x.dc_level for x in p.dwells["real"]) and all(math.isnan(x.predicted_output_v) for x in p.dwells["real"] if not x.dc_level)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.propagate(r, chain, output_tolerance_v=5.0, settling_ratio=0.001)
    assert ex.value.parameter == "settling"
    assert p.settling_short is not None and p.settling_time_s > 0.0


# ==================================================================================== noise by linearity, leakage and offsets
def test_noise_is_filtered_by_linearity_without_a_certified_bound():
    ni = em.NoiseInsertion("envelope", 11, stage4_budget=True)
    case, cfg, r = E.lab_result(T=15.0, dt=0.025, stage4_noise=C5.noise_cfg(10.0, fc=C5.F0), noise=ni)
    assert r.if_noise_v is not None
    p = ei.propagate(r, E.CH_LAB, output_tolerance_v=1e-3)
    yn = lsim_chain(E.CH_LAB, np.asarray(r.t_s), np.asarray(r.if_noise_v))
    ys = lsim_chain(E.CH_LAB, np.asarray(r.t_s), np.asarray(r.if_signal_v))
    assert p.noise_status.startswith("NOT_CERTIFIED")
    assert np.max(np.abs(np.asarray(p.noise_output["real"]) - yn)) <= 1e-9 * np.max(np.abs(yn))
    assert np.max(np.abs(np.asarray(p.total_output["real"]) - (ys + yn))) <= np.max(p.outputs["real"].output_error_bound_v) + 1e-9
    ok = ~p.masked
    assert np.max(np.abs(np.asarray(p.total_output["real"])[ok] - np.asarray(p.outputs["real"].output_v)[ok] - np.asarray(p.noise_output["real"])[ok])) <= 1e-15
    pe = ei.propagate(r, E.CH_LAB, output_tolerance_v=1e-3, noise="exclude")
    assert pe.noise_output["real"] is None and "EXCLUDED" in pe.noise_status
    assert np.array_equal(pe.outputs["real"].output_v, p.outputs["real"].output_v, equal_nan=True)         # the signal path does not depend on the noise


def noisy_cw(iq, density=1.0e-6, seed=5):
    """Scaled CW scene (f0 = 1 kHz, c = 1000 m/s) with a constant-velocity target (f_D = -113.2 Hz) and additive mixer noise (Stage 5.5, band 2 kHz)."""
    ni = em.NoiseInsertion("envelope", seed, additive_density_v2_hz=density, additive_band_hz=2000.0)
    cfg = E.scaled_cfg("cw", [C5.MS(C5.CV(300.0, 60.0), 1.0, 1.0)], iq=iq, delays=False, noise=ni)
    return em.simulate(cfg, E.T0 + 2.0e-4 * np.arange(1000))


def test_channels_view_always_states_whether_the_noise_realization_is_in_it_real_channel():
    """Review F1. The default view is the noise-free SIGNAL and SAYS it leaves out a carried realization (noise_omitted); channels(noise=True) is the
    complete channel: input = the E5 `if_v`, output = the chain response (scipy.signal.lsim, exact FOH, scipy designs) of that very `if_v`."""
    ni = em.NoiseInsertion("envelope", 11, stage4_budget=True)
    case, cfg, r = E.lab_result(T=15.0, dt=0.025, stage4_noise=C5.noise_cfg(10.0, fc=C5.F0), noise=ni)
    p = ei.propagate(r, E.CH_LAB, output_tolerance_v=1e-3)
    s0, sN = p.channels(), p.channels(noise=True)
    assert p.noise_available and p.e5_noise_present
    assert (s0.noise_included, s0.noise_omitted) == (False, True) and "OPTIMISTIC" in s0.noise_note and "channels(noise=True)" in s0.noise_note
    assert (sN.noise_included, sN.noise_omitted) == (True, False) and "NOT_CERTIFIED" in sN.noise_note
    assert np.array_equal(s0.output_v, p.outputs["real"].output_v, equal_nan=True)                 # the default view is unchanged (signal only)
    ok = ~sN.masked
    assert ok.sum() > 500 and np.array_equal(sN.masked, s0.masked)
    u = np.asarray(r.if_v)
    assert np.max(np.abs(sN.input_v[ok] - u[ok])) <= 4.0 * E.EPS * np.max(np.abs(u))               # (signal + noise) rounding of ONE sum
    y = lsim_chain(E.CH_LAB, np.asarray(r.t_s), u)
    bound = np.max(np.asarray(p.outputs["real"].output_error_bound_v)[ok])                          # certified bound of the signal part; noise part exact FOH
    assert np.max(np.abs(sN.output_v[ok] - y[ok])) <= bound + 1e-9 * np.max(np.abs(y))
    # the noise really enters: the difference of the two views is the filtered noise (scipy), and it is not negligible against the signal output
    yn = lsim_chain(E.CH_LAB, np.asarray(r.t_s), np.asarray(r.if_noise_v))
    d = sN.output_v[ok] - s0.output_v[ok]
    assert np.max(np.abs(d - yn[ok])) <= 1e-9 * np.max(np.abs(yn))
    # EMPIRICAL materiality: this lab scene has a very small noise (filtered rms ~ 1e-6 of the signal output, i.e. 9 orders above the rounding of the
    # chain, 2e-16 relative); the point is that the difference is the noise, not rounding
    assert np.sqrt(np.mean(d ** 2)) > 1e-7 * np.sqrt(np.mean(s0.output_v[ok] ** 2))
    # the estimators carry the statement: a noisy-scene spectrum on the default view is flagged optimistic, on the noisy view it is not
    sp0, spN = ei.signal_spectra(s0, exclude_warm_up=False), ei.signal_spectra(sN, exclude_warm_up=False)     # f_c = 0.05 Hz: the whole 15 s record is warm-up
    assert (sp0.noise_included, sp0.noise_omitted) == (False, True) and (spN.noise_included, spN.noise_omitted) == (True, False)
    assert sp0.noise_note == s0.noise_note and spN.noise_note == sN.noise_note
    a, b = spN.selection
    ref = np.abs(sf.rfft(sN.output_v[a:b])) / (b - a) * 2.0                                         # independent: scipy.fft of the selected noisy run
    assert np.allclose(spN.spectrum_out.values[1:-1], ref[1:-1], rtol=0, atol=1e-12)
    assert np.max(np.abs(np.asarray(spN.spectrum_out.values) - np.asarray(sp0.spectrum_out.values))) > 0.0
    d0, dN = ei.tf_data(s0), ei.tf_data(sN)
    assert (d0.noise_included, d0.noise_omitted, dN.noise_included, dN.noise_omitted) == (False, True, True, False)
    assert np.array_equal(dN.output_signal, sN.output_v, equal_nan=True) and not np.array_equal(dN.output_signal, d0.output_signal, equal_nan=True)


@pytest.mark.parametrize("iq", [C5.IQ_IDEAL, None], ids=["iq", "real"])
def test_estimators_on_a_noisy_scene_differ_from_the_noise_free_ones_and_say_so(iq):
    """Review F1: estimate_beat / signal_spectra / tf_data consume ONLY FilteredChannels; the noisy filtered output reaches them through
    channels(noise=True) (complete I/Q: I' + jQ' of the total branches). Oracle: scipy.signal.lsim of the E5 total branches."""
    r = noisy_cw(iq)
    chain = cas.IFChain(lpf=flt.design("butterworth", 3, 400.0))
    ref = np.asarray(r.if_signal_v if iq is None else r.z_v)
    p = ei.propagate(r, chain, output_tolerance_v=1e-2 * float(np.max(np.abs(ref))) + 1e-9)
    s0, sN = p.channels(), p.channels(noise=True)
    assert (s0.noise_included, s0.noise_omitted) == (False, True) and (sN.noise_included, sN.noise_omitted) == (True, False)
    t = np.asarray(r.t_s)
    if iq is None:
        yref = lsim_chain(chain, t, np.asarray(r.if_v))
        xN, x0 = sN.output_v, s0.output_v
    else:
        yref = lsim_chain(chain, t, np.asarray(r.i_v)) + 1j * lsim_chain(chain, t, np.asarray(r.q_v))
        xN, x0 = sN.output_z_v, s0.output_z_v
        assert np.max(np.abs(sN.input_i_v - r.i_v)) <= 4.0 * E.EPS * np.max(np.abs(r.i_v)) + 1e-300
        assert np.max(np.abs(sN.input_q_v - r.q_v)) <= 4.0 * E.EPS * np.max(np.abs(r.q_v)) + 1e-300
    ok = ~sN.masked
    bound = np.max(np.asarray(p.outputs["real" if iq is None else "I"].output_error_bound_v)[ok])
    if iq is not None:
        bound = bound + np.max(np.asarray(p.outputs["Q"].output_error_bound_v)[ok])
    assert np.max(np.abs(xN[ok] - yref[ok])) <= bound + 1e-9 * np.max(np.abs(yref))
    assert np.max(np.abs(xN[ok] - x0[ok])) > 1e-3 * np.max(np.abs(x0[ok]))                           # noise material: not a rounding-level difference
    win = (float(t[0]) + 0.05, float(t[-1]))
    e0, eN = ei.estimate_beat(s0, window_s=win), ei.estimate_beat(sN, window_s=win)
    assert (e0.noise_included, e0.noise_omitted) == (False, True) and (eN.noise_included, eN.noise_omitted) == (True, False)
    assert e0.f_hz != eN.f_hz and e0.tone.f_hz != eN.tone.f_hz                                          # the noisy estimate is not the noise-free one
    # the flags never reach the fit: the same arrays in a hand-built view (no flags) give the bitwise same estimate
    bare = ei.FilteredChannels(t_s=np.array(sN.t_s), architecture=sN.architecture, input_v=sN.input_v, output_v=sN.output_v, input_i_v=sN.input_i_v,
                               input_q_v=sN.input_q_v, output_i_v=sN.output_i_v, output_q_v=sN.output_q_v, output_z_v=sN.output_z_v,
                               masked=np.array(sN.masked), warm_up=np.array(sN.warm_up), memory_horizon_s=sN.memory_horizon_s,
                               chain_description=sN.chain_description)
    assert not bare.noise_included and not bare.noise_omitted and ei.estimate_beat(bare, window_s=win).f_hz == eN.f_hz
    sp0, spN = ei.signal_spectra(s0), ei.signal_spectra(sN)
    assert (spN.noise_included, sp0.noise_omitted) == (True, True) and spN.selection == sp0.selection
    a, b = spN.selection
    got = np.asarray(spN.spectrum_out.values)
    if iq is None:                                                                      # one-sided real: 2 |rfft| / n (interior bins)
        ref_sp = np.abs(sf.rfft(xN[a:b])) / (b - a) * 2.0
        assert np.allclose(got[1:-1], ref_sp[1:-1], rtol=0, atol=1e-12)
    else:                                                                               # two-sided complex: |fft| / n, compared as sorted values
        assert np.allclose(np.sort(got), np.sort(np.abs(sf.fft(xN[a:b])) / (b - a)), rtol=0, atol=1e-12)
    assert np.max(np.abs(got - np.asarray(sp0.spectrum_out.values))) > 1e-6


def test_noisy_view_is_refused_when_no_filtered_realization_exists_and_never_replaced():
    case, cfg, r = E.lab_result(T=5.0, dt=0.025)                                      # no noise realization in the E5 result
    p = ei.propagate(r, E.CH_LAB, output_tolerance_v=1e-3)
    s0 = p.channels()
    assert not p.noise_available and not p.e5_noise_present
    assert (s0.noise_included, s0.noise_omitted) == (False, False) and "no noise realization" in s0.noise_note
    with pytest.raises(ei.ExtIFRefusal) as ex:
        p.channels(noise=True)
    assert ex.value.parameter == "noise"
    for bad in (1, "yes", None):
        with pytest.raises(ei.ExtIFRefusal) as ex:
            p.channels(noise=bad)
        assert ex.value.parameter == "noise"
    # a realization the CALLER excluded: still declared omitted (optimistic), and the noisy view is refused, not replaced by the noise-free one
    r2 = noisy_cw(None)
    pe = ei.propagate(r2, cas.IFChain(lpf=flt.design("butterworth", 3, 400.0)), output_tolerance_v=1.0, noise="exclude")
    se = pe.channels()
    assert pe.e5_noise_present and not pe.noise_available and se.noise_omitted and not se.noise_included and "did NOT filter" in se.noise_note
    with pytest.raises(ei.ExtIFRefusal) as ex:
        pe.channels(noise=True)
    assert ex.value.parameter == "noise"
    # a hand-built view defaults to signal-only with nothing omitted
    v = ei.FilteredChannels(t_s=np.arange(16.0), architecture="real", input_v=np.zeros(16), output_v=np.zeros(16), input_i_v=None, input_q_v=None,
                            output_i_v=None, output_q_v=None, output_z_v=None, masked=np.zeros(16, bool), warm_up=np.zeros(16, bool),
                            memory_horizon_s=0.0, chain_description=())
    assert (v.noise_included, v.noise_omitted) == (False, False)


def test_iq_offsets_and_leakage_enter_the_declared_sup():
    leak = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 1.0e-9),))
    case, cfg, r = E.lab_result(iq=C5.IQ_BAD, leakage=leak, T=5.0, dt=0.025)
    dec = ei.declared_inputs(r)
    cdc = complex(r.signal.dc_component_v)
    assert abs(cdc) > 0.0
    for bk, off in (("I", cdc.real), ("Q", cdc.imag)):
        u = np.asarray(r.i_signal_v if bk == "I" else r.q_signal_v)
        assert dec[bk].offset_v == off and np.max(np.abs(u)) <= dec[bk].input_sup_v
        assert len(dec[bk].rows) == 2 and dec[bk].rows[-1] == "d:osc0"             # the accepted catalogue leakage row + the E6 oscillating row
        assert dec[bk].input_sup_v >= abs(off) + dec[bk].oscillating_rows[0]["A_hat"]
    p = ei.propagate(r, E.CH_LAB, output_tolerance_v=1e-3)
    assert set(p.outputs) == {"I", "Q"}
    # without leakage the only row is the oscillating one: U = k A_hat + |offset| EXACTLY (k = 1 on I, 1 + eps on Q)
    case2, cfg2, r2 = E.lab_result(iq=C5.IQ_BAD, T=5.0, dt=0.025)
    d2 = ei.declared_inputs(r2)
    c2 = complex(r2.signal.dc_component_v)
    A2 = d2["I"].oscillating_rows[0]["A_hat"]
    assert d2["I"].input_sup_v == pytest.approx(A2 + abs(c2.real), rel=1e-12, abs=0.0)
    assert d2["Q"].input_sup_v == pytest.approx((1.0 + r2.gain_error) * A2 + abs(c2.imag), rel=1e-12, abs=0.0)


# ==================================================================================== refusals
def test_refusals_name_their_parameter():
    case, cfg, r = E.lab_result(T=5.0, dt=0.025)
    for kw, par in ((dict(result=object(), chain=E.CH_LAB, output_tolerance_v=1e-3), "result"),
                    (dict(result=r, chain=E.CH_LAB, output_tolerance_v=-1.0), "output_tolerance_v"),
                    (dict(result=r, chain=E.CH_LAB, output_tolerance_v=1e-3, noise="x"), "noise"),
                    (dict(result=r, chain=E.CH_LAB, output_tolerance_v=1e-3, chain_q=E.CH_LAB), "chain_q"),
                    (dict(result=r, chain=3.0, output_tolerance_v=1e-3), "chain"),
                    (dict(result=r, chain=E.CH_LAB, output_tolerance_v=1e-3, initial_state="explicit"), "initial_state"),
                    (dict(result=r, chain=E.CH_LAB, output_tolerance_v=1e-3, settling_policy="x"), "settling_policy"),
                    (dict(result=r, chain=E.CH_LAB, output_tolerance_v=1e-3, transition_policy="x"), "transition_policy")):
        with pytest.raises(ei.ExtIFRefusal) as ex:
            ei.propagate(**kw)
        assert ex.value.parameter == par


def test_oscillating_target_with_a_swept_or_stepped_waveform_is_refused():
    for kind in ("sawtooth", "sfcw"):
        specs = [C5.MS(C5.OSC(0.5, 0.01, 0.2, 0.3), 1.0, 1.0)]
        cfg, r = scene_run(kind, None, specs=specs)
        with pytest.raises(ei.ExtIFRefusal) as ex:
            ei.propagate(r, CH_S1, output_tolerance_v=1.0)
        assert ex.value.parameter == "waveform"


def test_complete_output_is_refused():
    cfg = E.scaled_cfg("cw", E.MS_CV, output="total")
    try:
        r = em.simulate(cfg, np.arange(64) * 5e-6)
    except ValueError:
        pytest.skip("complete output not resolvable here")
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.propagate(r, CH_S1, output_tolerance_v=1.0)
    assert ex.value.parameter == "output"


def test_amplitude_model_violation_is_refused_not_used():
    case, cfg, r = E.lab_result(T=5.0, dt=0.025)
    ph = np.array(r.target_rf_phasor_v)
    ph = ph * (1.0 + 0.01 * np.sin(np.arange(ph.shape[1]) / 7.0))             # |V| R^2 no longer constant: the model is contradicted
    bad = dataclasses.replace(r, target_rf_phasor_v=ph)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.declared_inputs(bad)
    assert ex.value.parameter == "amplitude_model"


def test_a_contradicted_declaration_is_refused_by_the_accepted_propagator():
    """The derived bounds are consistent with the samples; a triple-amplitude record contradicts them and the accepted propagate_chain refuses it."""
    case, cfg, r = E.lab_result(T=5.0, dt=0.025)
    d = ei.declared_inputs(r)["real"]
    t = np.asarray(r.t_s)
    u2 = 3.0 * np.asarray(r.if_signal_v)
    with pytest.raises(ValueError) as ex:
        iqm.propagate_chain(E.CH_LAB, t, u2, input_sup_v=d.input_sup_v, input_lipschitz_v_per_s=np.array(d.input_lipschitz_v_per_s),
                            curvature_v_per_s2=np.array(d.curvature_v_per_s2), output_tolerance_v=1.0)
    assert ex.value.details["reason"] == "declaration_contradicted"


def test_results_are_read_only_and_labelled():
    case, cfg, r = E.lab_result(T=5.0, dt=0.025)
    p = ei.propagate(r, E.CH_LAB, output_tolerance_v=1.0)
    ch = p.channels()
    for a in (p.t_s, ch.output_v, ch.input_v, ch.masked, ch.warm_up, p.declared["real"].input_lipschitz_v_per_s, p.declared["real"].u_v):
        assert not a.flags.writeable
    assert p.label == ch.label == "SYNTHETIC" and ch.role.startswith("SIGNAL") and p.role.startswith("SIMULATION")
    assert ch.chain_description[0][0] == "hpf" and ch.chain_description[-1][0] == "gain"




