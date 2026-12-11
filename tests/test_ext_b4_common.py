"""PB4 -- shared fixtures, oracles and the support-matrix PROBES of the end-to-end tests of the integrated chain (ext_chain + ext_reference). SYNTHETIC.

Everything here is an EXAMPLE (scenes, chains, ADC); laboratory values are UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case. Oracles are independent of
fmcwsim/ext_chain.py and ext_reference.py: closed forms (the exact retarded-time displacement of a sinusoid, solved here), scipy.signal (`lsim` / `freqs` of scipy's OWN analog
designs), scipy.special, numpy direct summation of windowed transforms, and the PB1 / PB3 / E9 test oracles of the same names. Ground truth (the trajectory) enters only here, to BUILD
oracles and AFTER the estimates.

Runs are cached per process (`reference_run`): every test file is one pytest process and each scenario is run once.
"""
import functools
import math

import numpy as np
import scipy.signal as sps

import test_ext_b3_common as B3
import test_ext_b3_fmcw as F3
import test_ext_e5_common as C5
import test_ext_e6_common as E6
import test_ext_e9_common as K9
from fmcwsim import adc
from fmcwsim import dsp_record as R
from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as xr
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import motion_target as mt

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
C0 = B3.C0
CS = 1000.0
FM = 0.2


# ======================================================================================================= cached runs
@functools.lru_cache(maxsize=None)
def reference(waveform, architecture="iq", scene="single", scale="lab", with_if=False, bits=12):
    return xr.reference_scenario(waveform, architecture=architecture, scene=scene, scale=scale, with_if=with_if, bits=bits)


@functools.lru_cache(maxsize=None)
def reference_run(waveform, architecture="iq", scene="single", scale="lab", with_if=False, bits=12):
    """(ReferenceScenario, ExtendedRun) of a reference scenario; the run keeps the truth object (simulation side, used by the ORACLES / evaluate only)."""
    ref = reference(waveform, architecture, scene, scale, with_if, bits)
    return ref, ec.run(ref.scenario)


def disp(run, name="disp"):
    return run.dsp[name].results["displacement"]


def truth_osc(t, osc, c=C0):
    """Mean-removed range of the reflection instants of the echoes received at `t` (the exact retarded-time displacement; independent closed form of the B3 oracle, evaluation only)."""
    fn = B3.sin_range(osc["R_mean_m"], osc["x_r_m"], osc["f_m_hz"], osc["phi_m_rad"], osc["t_ref_s"])
    tr = B3.retarded_time(fn, t, c)
    r = fn(tr)
    return r - np.mean(r)


# ======================================================================================================= oracles
def foh_equivalent_response(chain, f_hz, fs, n_alias=60):
    """Frequency response of the NODE sequence of the FOH (piecewise-linear) propagation of an analog LTI chain: y(n T) for x_k = exp(j 2 pi f k T) is H_d(f) x_n with
    H_d(f) = sum_p H(f + p fs) sinc^2((f + p fs) T)  (Poisson summation of the triangle-kernel transform T sinc^2(f T) of the linear interpolant; DERIVED here; H from scipy's own analog
    design). Independent of if_iq / ext_if."""
    b, a = E6.scipy_chain_tf(chain)
    p = np.arange(-n_alias, n_alias + 1)
    f = np.atleast_1d(np.asarray(f_hz, dtype=float))
    ff = f[:, None] + p[None, :] * fs
    _, h = sps.freqs(b, a, worN=TWO_PI * np.abs(ff).ravel())
    h = h.reshape(ff.shape)
    h = np.where(ff >= 0.0, h, np.conj(h))
    return np.sum(h * np.sinc(ff / fs) ** 2, axis=1)


def group_delay_discrete(chain, f_hz, fs, rel=1e-4):
    """-d arg H_d / d omega of the FOH-equivalent response at f_hz (central difference of the ANALYTIC response)."""
    f1, f2 = f_hz * (1.0 - rel), f_hz * (1.0 + rel)
    h = foh_equivalent_response(chain, [f1, f2], fs)
    return float(-np.angle(h[1] / h[0]) / (TWO_PI * (f2 - f1)))


def hann_ratio(n, delta_cycles_per_sample):
    """|DTFT of the periodic Hann window of n samples at an offset of `delta` cycles / sample| / sum w (numpy direct summation)."""
    w = B3.np_window("hann", n)
    k = np.arange(n)
    return float(abs(np.sum(w * np.exp(-2j * math.pi * delta_cycles_per_sample * k))) / np.sum(w))


def fmcw_geometry(ref, step_name):
    """(spb, j0, j1, slope) of an FMCW step of a reference scenario: samples per repetition, kept fast-time samples [j0, j1) and the signed slope (from the declared step parameters)."""
    sc = ref.scenario
    p = next(s for s in sc.dsp if s.name == step_name).params
    w = sc.mixer.scene.waveform
    spb = int(round(float(w.T_rep) * sc.fs_hz))
    j0 = int(round(p["t_keep_start_s"] * sc.fs_hz))
    j1 = int(round(p["t_keep_stop_s"] * sc.fs_hz))
    return spb, j0, j1, float(p["slope_hz_per_s"])


def kept_beats(run, spb, j0, j1, target):
    """ORACLE (simulation side): the analog per-target beat samples of the kept window of every repetition, shape (n_rep, j1 - j0)."""
    z = np.asarray(run.mixer.target_complex_difference_v)[target]
    nrep = z.size // spb
    return z[:nrep * spb].reshape(nrep, spb)[:, j0:j1]


def window_bin(x, f_hz, fs):
    """Hann-windowed single-frequency transform of the kept samples of every repetition (direct numpy sum): sum_n w x e^{-j 2 pi f n / fs} / sum w."""
    w = B3.np_window("hann", x.shape[1])
    n = np.arange(x.shape[1])
    return (x * (w * np.exp(-2j * math.pi * f_hz * n / fs))[None, :]).sum(axis=1) / np.sum(w)


def leakage_prediction(run, ref, step_name, d, others, main=0):
    """First-order prediction of the displacement error caused by the complex leakage D of the lines `others` into the selected bin: arg(a + D) - arg(a) ~ Im(D / a); series -(lambda / 4 pi)
    (that - its mean). ORACLE: the E5 per-target beat samples and numpy direct transforms at the bin frequency of the result. Returns (prediction, rho_max, second-order bound)."""
    spb, j0, j1, _ = fmcw_geometry(ref, step_name)
    fs = ref.scenario.fs_hz
    f_bin = float(d.indicators.bin_freq_hz)
    a = window_bin(kept_beats(run, spb, j0, j1, main), f_bin, fs)
    pred, rho_max = 0.0, 0.0
    u_all = 0.0
    for o in others:
        u = window_bin(kept_beats(run, spb, j0, j1, o), f_bin, fs) / a
        u_all = u_all + u
        rho_max += float(np.max(np.abs(u)))
    ph = np.imag(u_all)
    pred = -(d.wavelength_m / (4.0 * math.pi)) * (ph - np.mean(ph))
    second = (d.wavelength_m / (4.0 * math.pi)) * 2.0 * rho_max ** 2 / (1.0 - rho_max)
    return pred, rho_max, second


def taper_series(run, ref, step_name, d, target=0):
    """DERIVED error series of a recovery WITHOUT the taper correction for the target (PB3 argument, slope-signed): the scale error (S shift / f_eff) x(t) and the time-axis error v(t)
    (t_true - t_applied), t_true = shift + S sigma_g^2 / f_eff, shift = centroid of g = w a minus the window centre, sigma_g^2 its variance (oracle: the E5 per-target amplitudes)."""
    spb, j0, j1, S = fmcw_geometry(ref, step_name)
    fs = ref.scenario.fs_hz
    a = np.mean(np.abs(kept_beats(run, spb, j0, j1, target)), axis=0)
    w = B3.np_window("hann", j1 - j0)
    g = w * a
    n = np.arange(j1 - j0)
    xi = np.sum(g * n) / np.sum(g)
    shift = (xi - np.sum(w * n) / np.sum(w)) / fs
    sg2 = float(np.sum(g * (n - xi) ** 2) / np.sum(g)) / fs ** 2
    c = ref.scenario.mixer.scene.c
    f_eff = c / d.wavelength_m
    t_true = shift + S * sg2 / f_eff
    t_app = float(d.indicators.time_correction_s)
    osc = ref.oscillation if target == 0 else None
    t = np.asarray(d.t_s)
    fn = B3.sin_range(osc["R_mean_m"], osc["x_r_m"], osc["f_m_hz"], osc["phi_m_rad"])
    tr = B3.retarded_time(fn, t, c)
    x = fn(tr)
    x = x - np.mean(x)
    v = TWO_PI * osc["f_m_hz"] * osc["x_r_m"] * np.cos(TWO_PI * osc["f_m_hz"] * tr + osc["phi_m_rad"])
    return (S * shift / f_eff) * x + v * (t_true - t_app), shift, sg2


def fmcw_budget(run, ref, step_name, d):
    """DERIVED budget of |x_hat - truth| of the oscillating target for a CLEAN single-target record: curvature of the weighted window average 1/2 x_r omega^2 sigma_g^2, the quadratic
    range-video term kappa x_r^2 (E8c), the off-bin residual of the first-order time correction (2 % of v dt) and the worst-case quantization bound of the bin value. Returns (budget, lead,
    quant, sigma_g2)."""
    spb, j0, j1, S = fmcw_geometry(ref, step_name)
    fs = ref.scenario.fs_hz
    osc = ref.oscillation
    c = ref.scenario.mixer.scene.c
    a = np.mean(np.abs(kept_beats(run, spb, j0, j1, 0)), axis=0)
    w = B3.np_window("hann", j1 - j0)
    g = w * a
    n = np.arange(j1 - j0)
    xi = np.sum(g * n) / np.sum(g)
    sg2 = float(np.sum(g * (n - xi) ** 2) / np.sum(g)) / fs ** 2
    x_r, f_m = osc["x_r_m"], osc["f_m_hz"]
    lead = 0.5 * x_r * (TWO_PI * f_m) ** 2 * sg2
    f_eff = c / d.wavelength_m
    kappa = abs(S) / (c * f_eff) * x_r ** 2
    t_res = TWO_PI * f_m * x_r * abs(S) * sg2 / f_eff * 0.02
    quant = B3.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(d.magnitude_v))), d.wavelength_m)
    return lead + kappa + t_res + quant + 1.0e-9, lead, quant, sg2


def sfcw_geometry(ref):
    """(N, T_step, df, f0, samples per dwell, first settled sample index of a dwell) of an SFCW reference scenario."""
    sc = ref.scenario
    w = sc.mixer.scene.waveform
    plan = sc.dsp[0].params["plan"] if sc.dsp else K_plan(ref)
    spd = int(round(float(w.T_step) * sc.fs_hz))
    first = int(math.ceil(plan.settle_s * sc.fs_hz - 0.5 - 1e-9)) if spd > 1 else 0
    return int(w.N), float(w.T_step), float(w.df), float(w.f0), spd, first


def K_plan(ref):
    return reference(ref.waveform, "iq", ref.scene, ref.scale, ref.with_if).scenario.dsp[0].params["plan"]


def sfcw_dwell_values(run, ref, sweep_numbers):
    """ORACLE (simulation side): per-target settled dwell values of the used sweeps, (n_targets, n_sweeps, N): the mean of the noise-free analog per-target samples of the settled window of each
    dwell (the rule of dsp_sfcw re-derived: samples with u >= settle)."""
    n_st, t_step, df, f0, spd, first = sfcw_geometry(ref)
    zt = np.asarray(run.mixer.target_complex_difference_v)
    nsw = zt.shape[1] // (n_st * spd)
    z = zt[:, :nsw * n_st * spd].reshape(zt.shape[0], nsw, n_st, spd)[:, :, :, first:]
    return z.mean(axis=3)[:, np.asarray(sweep_numbers), :]


def sfcw_leakage_prediction(run, ref, res, others, main=0, name="hann"):
    """First-order error series caused by the complex leakage D of the lines `others` into the selected profile bin (PB3 argument; ORACLE: per-target dwell values, numpy direct summation).
    Returns (prediction, rho_max summed over the other lines, second-order bound)."""
    zs = sfcw_dwell_values(run, ref, res.sweep_numbers)
    m, M_ = res.bin_index, res.n_fft
    a = np.array([B3.direct_bin(zs[main][n], m, M_, name) for n in range(zs.shape[1])])
    u_all, rho = 0.0, 0.0
    for o in others:
        d = np.array([B3.direct_bin(zs[o][n], m, M_, name) for n in range(zs.shape[1])])
        u_all = u_all + d / a
        rho += float(np.max(np.abs(d / a)))
    ph = np.imag(u_all)
    pred = -(res.wavelength_m / (4.0 * math.pi)) * (ph - np.mean(ph))
    return pred, rho, (res.wavelength_m / (4.0 * math.pi)) * 2.0 * rho ** 2 / (1.0 - rho)


def sfcw_taper_series(run, ref, res, target=0):
    """DERIVED error series of a recovery with the default 'weights' centroid for `target` (PB3): the scale error df (k_g - k_w) / f_w x(t) and the time-axis error v(t) (t_true - t_applied),
    t_true = (k_g - k_w) T_step + df T_step sigma_g^2 / f_g (oracle: the per-target dwell amplitudes a_k, g = w a)."""
    n_st, t_step, df, f0, spd, first = sfcw_geometry(ref)
    a = np.mean(np.abs(sfcw_dwell_values(run, ref, res.sweep_numbers)[target]), axis=0)
    kg, kw = B3.centroid_np("hann", n_st, a), B3.centroid_np("hann", n_st)
    f_w, f_g = f0 + kw * df, f0 + kg * df
    w = B3.np_window("hann", n_st) * a
    sg2 = float(np.sum(w * (np.arange(n_st) - kg) ** 2) / np.sum(w))
    t_true = (kg - kw) * t_step + df * t_step * sg2 / f_g
    t_app = float(res.time_correction_s)
    osc = ref.oscillation
    c = ref.scenario.mixer.scene.c
    fn = B3.sin_range(osc["R_mean_m"], osc["x_r_m"], osc["f_m_hz"], osc["phi_m_rad"])
    tr = B3.retarded_time(fn, np.asarray(res.t_s), c)
    x = fn(tr)
    x = x - np.mean(x)
    v = 2.0 * math.pi * osc["f_m_hz"] * osc["x_r_m"] * np.cos(2.0 * math.pi * osc["f_m_hz"] * tr + osc["phi_m_rad"])
    return df * (kg - kw) / f_w * x + v * (t_true - t_app)


def sfcw_budget(run, ref, res, hann_n_fft=None):
    """DERIVED budget of the clean single-target SFCW recovery (PB3): curvature of the weighted sweep average 1/2 x_r omega^2 sigma_t^2 (sigma_t^2 = sigma_g^2 T_step^2, oracle amplitudes),
    the off-bin residual of the first-order time correction (v_pk dt x offbin loss, independent re-derivation) and the worst-case quantization asin bound. Returns (budget, lead, quant)."""
    n_st, t_step, df, f0, spd, first = sfcw_geometry(ref)
    osc = ref.oscillation
    a = np.mean(np.abs(sfcw_dwell_values(run, ref, res.sweep_numbers)[0]), axis=0)
    kg = B3.centroid_np("hann", n_st, a)
    w = B3.np_window("hann", n_st) * a
    sg2 = float(np.sum(w * (np.arange(n_st) - kg) ** 2) / np.sum(w))
    lead = 0.5 * osc["x_r_m"] * (2.0 * math.pi * osc["f_m_hz"]) ** 2 * sg2 * t_step ** 2
    dt = df * t_step * sg2 / (f0 + kg * df)
    off = (abs(res.bin_range_m - osc["R_mean_m"]) + osc["x_r_m"]) / res.resolution_cell_m
    ww = B3.np_window("hann", n_st)
    u = np.arange(n_st) - np.sum(np.arange(n_st) * ww) / np.sum(ww)
    alpha = 2.0 * math.pi * (off * res.n_fft / n_st) / res.n_fft
    s0 = np.sum(ww * u * u) / np.sum(ww)
    loss = float(1.0 - (np.sum(ww * np.cos(alpha * u) * u * u) / np.sum(ww * np.cos(alpha * u))) / s0)
    t_res = 2.0 * math.pi * osc["f_m_hz"] * osc["x_r_m"] * dt * loss + 1e-12
    quant = B3.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(res.z_bin_v))), res.wavelength_m)
    return lead + t_res + quant + 1.0e-9, lead, quant


def lsim_complex(chain, t, z):
    """Zero-state response of the real chain to the complex sequence z (I and Q branches: the same real LTI chain): scipy.signal.lsim with piecewise-linear interpolation of the input (the
    independent counterpart of the accepted first-order-hold propagation)."""
    b, a = E6.scipy_chain_tf(chain)
    t = np.asarray(t, dtype=float) - float(t[0])                       # an LTI response depends on time differences only (scipy needs a nonnegative start)
    _, yr, _ = sps.lsim((b, a), np.real(z), t, interp=True)
    _, yi, _ = sps.lsim((b, a), np.imag(z), t, interp=True)
    return yr + 1j * yi


# ======================================================================================================= support-matrix probes (also used by test_ext_e9_support.py)
def _scaled_osc_saw_cfg(extra=()):
    return K9.scaled_mix(K9.SAW, [K9.osc_spec(), *extra])


def probe_s_osc_swept_if():
    """S-OSC-SWEPT-IF: the PB1 opt-in routes an oscillating sawtooth through the chain (scaled scene)."""
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0))
    sc = ec.Scenario(_scaled_osc_saw_cfg(), K9.FS_IF, 980, 3 * 2.0 ** -24, "o", None, ec.OscSweptIFSpec(chain, output_tolerance_v=5.0), None)
    r = ec.run(sc)
    assert r.if_.bound_status == "DERIVED_CONDITIONAL" and r.status("if").status == "EVALUATED" and "OSCILLATING SWEPT" in r.status("if").detail


def probe_r_osc_swept_if_periodic():
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0))
    ec.Scenario(_scaled_osc_saw_cfg(), K9.FS_IF, 980, 3 * 2.0 ** -24, "o", None, ec.OscSweptIFSpec(chain, output_tolerance_v=5.0, initial_state="periodic", period_s=0.5), None)


def probe_r_if_bound_tolerance():
    """R-IF-BOUND-TOLERANCE: the lab-class sweep with static rows through the IF chain (the accepted 6.2a rule): 40 kHz grid aligned to the repetitions, 0.5 s."""
    from fmcwsim import ext_mixer as em
    cfg = C5.cfgx(C5.SAW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0), C5.MS(C5.STATIC(3.0), 0.3, 1.0)], "vco", mixer=C5.MIX_MULT)
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 1000.0))
    sc = ec.Scenario(cfg, 40000.0, 20000, 0.0123, "t", None, ec.OscSweptIFSpec(chain, output_tolerance_v=0.1, settling_policy="flag"), None, masked_policy="placeholder_zero")
    ec.run(sc)


def probe_r_osc_sfcw_coherent_input_error():
    """R-OSC-SFCW-COHERENT-INPUT-ERROR: the lab-class SFCW 'coherent' record (2.1 GHz) through a chain without an assumed input error (PB1 scene)."""
    cfg = C5.cfgx(C5.SFCW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "coherent", mixer=C5.MIX_MULT)
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 4000.0))
    sc = ec.Scenario(cfg, 40000.0, 8000, 0.01237, "t", None, ec.OscSweptIFSpec(chain, output_tolerance_v=0.5, settling_policy="flag"), None)
    ec.run(sc)


def probe_s_sfcw_displacement():
    ref, r = reference_run("sfcw", "iq", "single", "scaled", False)
    assert r.dsp["disp"].results["sfcw_displacement"].label == "SYNTHETIC"


def probe_r_sfcw_displacement_real():
    ref, r = reference_run("sfcw", "real", "single", "scaled", False)
    from fmcwsim import dsp_sfcw_motion as SM
    p = dict(plan=B3_plan_scaled(), dc="none", range_m=0.3)
    ec.apply_dsp(r.record, ec.DSPStep("d", "sfcw_displacement", p))


def B3_plan_scaled():
    ref = reference("sfcw", "iq", "single", "scaled", False)
    return ref.scenario.dsp[0].params["plan"]


def probe_n_adc_alias():
    """N-ADC-ALIAS (PB5-02, NOT_EVALUATED indicator): a scaled sawtooth, static target at 3 m, f_s = 4 kHz: nominal beat 2 S R / c = 2400 Hz > f_s / 2 -> run() WARNS, never refuses."""
    cfg = K9.scaled_mix(K9.SAW, [mt.MotionTargetSpec(mt.StaticTrajectory(3.0), 1.0, 1.0)])
    sc = ec.Scenario(cfg, 4000.0, 49 * 20, 3 * 2.0 ** -24, "alias", None, None, ec.ADCSpec(K9.ADC_S), masked_policy="placeholder_zero")
    assert any("N-ADC-ALIAS" in w for w in ec.run(sc).warnings)


# ======================================================================================================= PB6g: probes of the entries added by PB6b / PB6c (PROBES extended ADDITIVELY)
@functools.lru_cache(maxsize=None)
def real_route_reference_run(scene="single", scale="scaled", with_if=False):
    """(ReferenceScenario with sfcw_real_route=True, ExtendedRun) of a REAL SFCW reference (PB6g opt-in)."""
    ref = xr.reference_scenario("sfcw", architecture="real", scene=scene, scale=scale, with_if=with_if, sfcw_real_route=True)
    return ref, ec.run(ref.scenario)


def probe_s_osc_swept_if_periodic():
    """S-OSC-SWEPT-IF-PERIODIC (PB6b verified, PB6g routed): the scaled sawtooth with idle, f_m T_rep = 1, T_p = T_rep, through an AC-coupled chain started in its periodic steady state."""
    import test_ext_b6b_common as B6
    cfg, r, T_p, kind, model = B6.case("saw_idle", N=1, M=1, n_periods=2)
    dt = float(r.t_s[1] - r.t_s[0])
    sc = ec.Scenario(cfg, 1.0 / dt, r.t_s.size, B6.T0, "p", None, ec.OscSweptIFSpec(B6.CH_HP, output_tolerance_v=50.0, initial_state="periodic", period_s=T_p, settling_policy="flag"), None)
    run = ec.run(sc)
    assert run.if_.periodic_start is not None and run.if_.bound_status == "DERIVED_CONDITIONAL" and not np.any(run.if_.outputs["real"].warm_up)


def probe_s_sfcw_displacement_real_band():
    """S-SFCW-DISPLACEMENT-REAL-BAND (PB6c verified, PB6g routed): the scaled single REAL SFCW reference with the declared-band step."""
    ref, r = real_route_reference_run("single", "scaled", False)
    assert r.dsp["disp"].results["sfcw_displacement"].label == "SYNTHETIC" and ref.planned_steps[0]["status"] == "SUPPORTED"


def probe_r_sfcw_real_band():
    """R-SFCW-REAL-BAND: a declared band wider than plan.max_range_m (the premises of the route are checked by the estimator and refused by name)."""
    ref, r = real_route_reference_run("single", "scaled", False)
    p = dict(ref.scenario.dsp[0].params, range_band_m=(0.1, 0.9))
    ec.apply_dsp(r.record, ec.DSPStep("d", "sfcw_displacement", p))


def probe_n_sfcw_real_premise():
    """N-SFCW-REAL-PREMISE (NOT_EVALUATED): the scaled HETEROGENEOUS real record with a plan that DECLARES the lower-half premise runs with no refusal and no flag although a static line lies
    beyond c / (4 df): the route cannot see it (the amplitude then differs from the I/Q route by more than the mirror bound 2 rho: tests/test_ext_b6g_sfcw_real.py)."""
    ref = xr.reference_scenario("sfcw", architecture="real", scene="multi", scale="scaled", with_if=False)
    r = ec.run(ref.scenario)
    plan = reference("sfcw", "iq", "single", "scaled", False).scenario.dsp[0].params["plan"]
    import dataclasses
    plan = dataclasses.replace(plan, max_range_m=0.45)
    out = ec.apply_dsp(r.record, ec.DSPStep("d", "sfcw_displacement", dict(plan=plan, range_band_m=(0.27, 0.33), dc="none", n_fft=64, range_m=0.3)))
    assert out.results["sfcw_displacement"].label == "SYNTHETIC"
    assert not any("premise" in w.lower() or "lower half" in w.lower() for w in out.warnings)          # the silence is the entry's claim (PB6g-R3)


PROBES = {
    "N-ADC-ALIAS": (probe_n_adc_alias, "NOT_EVALUATED", None),
    "S-OSC-SWEPT-IF-PERIODIC": (probe_s_osc_swept_if_periodic, "SUPPORTED", None),
    "S-SFCW-DISPLACEMENT-REAL-BAND": (probe_s_sfcw_displacement_real_band, "SUPPORTED", None),
    "R-SFCW-REAL-BAND": (probe_r_sfcw_real_band, "REFUSED", "range_band_m"),
    "N-SFCW-REAL-PREMISE": (probe_n_sfcw_real_premise, "NOT_EVALUATED", None),
    "S-OSC-SWEPT-IF": (probe_s_osc_swept_if, "SUPPORTED", None),
    "R-OSC-SWEPT-IF-PERIODIC": (probe_r_osc_swept_if_periodic, "REFUSED", "if_spec.initial_state"),
    "R-IF-BOUND-TOLERANCE": (probe_r_if_bound_tolerance, "REFUSED", "if_spec.output_tolerance_v"),
    "R-OSC-SFCW-COHERENT-INPUT-ERROR": (probe_r_osc_sfcw_coherent_input_error, "REFUSED", "if_spec.input_error_bound_v"),
    "S-SFCW-DISPLACEMENT": (probe_s_sfcw_displacement, "SUPPORTED", None),
    "R-SFCW-DISPLACEMENT-REAL": (probe_r_sfcw_displacement_real, "REFUSED", "record"),
}


def test_fixtures_are_valid():
    assert abs(FM - xr.F_M_HZ) < 1e-15 and xr.F_M_HZ == 0.2
    assert set(PROBES) <= {e.id for e in ec.SUPPORT_MATRIX}
    h = foh_equivalent_response(cas.IFChain(lpf=flt.design("butterworth", 2, 800.0)), [1.0], 2000.0)
    # closed form at 1 Hz of a 2nd-order Butterworth low-pass (800 Hz corner): |H| = 1 - O(1e-10), arg H = -sqrt(2) (f / f_c) (1 + O((f/f_c)^2)); the images (p != 0) are < 1e-6
    assert abs(abs(h[0]) - 1.0) < 1e-5 and abs(np.angle(h[0]) + math.sqrt(2.0) / 800.0) < 2e-6
    assert group_delay_discrete(cas.IFChain(lpf=flt.design("butterworth", 2, 800.0)), 1.0, 2000.0) > 0.0

