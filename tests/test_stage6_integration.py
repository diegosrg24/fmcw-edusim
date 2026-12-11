"""Tests of increment 6.6 (fmcwsim/stage6.py): Stage 6 integration by COMPOSITION. SYNTHETIC scaled scenes (c = 1000
m/s, audio-range carrier, the Stage 5 / 6.2a / 6.2b test scenes); every parameter is an EXAMPLE value.

What is tested: (1) composition bitwise - each routed output equals the direct block call on the same inputs (6.2a
propagate, 6.2b propagate_extended / filter_equivalent_input, 6.3 propagate_chain / filter_iq, 6.4b observable_if, 6.5
alias_table / noise_fold_fraction); the Stage 5 result inside equals a direct stage5.simulate; (2) limiting cases (unity
chain = the input; a wide low-pass on a stationary CW scene returns the Stage 5 difference_v within a test-side bound);
(3) cross-checks of independent implementations (6.4a vs 6.4b sigma^2 against the Butterworth closed form; 6.2b vs 6.3
Jacobi-Anger predictions against scipy.special.jv); (4) end-to-end scenes against independent oracles (respiration
through LPF + HPF vs a scipy jv steady state with a scipy-residue transient bound; filtered SNR vs closed forms; f_b of
a beyond-range echo and f_b,max re-derived; fold fraction vs scipy quad); (5) refusals of unsupported combinations and
of silently ignored parameters (rule C6). Independence (R6.0-07): every tolerance is computed HERE from scipy or closed
forms; a module value is never its own tolerance.
"""
import dataclasses
import functools
import math

import numpy as np
import pytest
from scipy import integrate, signal, special

from fmcwsim import antenna as an
from fmcwsim import if_aaf as AAF
from fmcwsim import if_cascade as CAS
from fmcwsim import if_chain as IC
from fmcwsim import if_filter as F
from fmcwsim import if_iq as IQ
from fmcwsim import if_motion as M
from fmcwsim import if_noise as NA
from fmcwsim import if_noise_paths as NB
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import mixer_noise as mn
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

# ------------------------------------------------------------------------------- scene (EXAMPLE, as the 6.2b tests)
C_S = 1000.0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
TAU_RX, TAU_LO = 0.25e-3, 0.1e-3
DT = 2.0 ** -17
T0 = 3.0 * 2.0 ** -24
F0, BW, TC, TIDLE = 1.0e3, 4.0e3, 10e-3, 2.25e-3      # waveform.example_scaled, re-stated
S_CH = BW / TC
TOL = 0.05                                           # refusal threshold of the blocks (an input, not a tolerance)
NZ_ADD = mn.MixerNoiseConfig(additive_density_v2_hz=2.0e-17, additive_band_hz=1.0e5)   # EXAMPLE 5.5 additive noise


def grid(n, dt=DT):
    return T0 + dt * np.arange(n)


def cfg5(kind, targets, iq=None):
    if kind in ("sawtooth", "triangle"):
        w = wf.make_waveform(wf.example_scaled(kind))
    else:
        w = wf.example_cw_scaled()
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, 0.3, tuple(s3.TargetSpec(R, v) for R, v in targets),
                                                c=C_S, delay_model="exact"), antenna=ANT_SA, chain=EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, MULT, iq, md.DelayConfig(TAU_RX, TAU_LO), ml.LeakageConfig())


NEAR_FAR = ((0.3, 0.0), (1.0, 0.0))                  # f_b = 300 Hz and 860 Hz (re-derived below)


def fb_of(R):
    """|f_b| = S (2 R / c + tau_rx - tau_lo), stationary target, sawtooth up-ramp (closed form re-derived here)."""
    return S_CH * (2.0 * R / C_S + TAU_RX - TAU_LO)


@functools.lru_cache(maxsize=None)
def bw(order, fc, kind="lowpass"):
    """scipy's own analog Butterworth zpk (independent of fmcwsim)."""
    return signal.butter(order, 2.0 * math.pi * fc, btype="low" if kind == "lowpass" else "high", analog=True,
                         output="zpk")


def zpk_product(*zpks, gain=1.0):
    z = np.concatenate([np.asarray(q[0], dtype=complex) for q in zpks]) if zpks else np.zeros(0)
    p = np.concatenate([np.asarray(q[1], dtype=complex) for q in zpks])
    k = gain * np.prod([q[2] for q in zpks])
    return z, p, k


def H(zpk, f):
    return signal.freqs_zpk(zpk[0], zpk[1], zpk[2], worN=2.0 * math.pi * np.atleast_1d(np.asarray(f, float)))[1]


def theta(zpk, tau):
    """sum_j |r_j| e^{sigma_j tau} / |sigma_j| (x (1 + 1e-6)) >= int_tau^inf |h_sp| (scipy residue of zpk2tf)."""
    b, a = signal.zpk2tf(*zpk)
    r, p, _ = signal.residue(b, a)
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    return (np.exp(np.multiply.outer(tau, p.real)) @ (np.abs(r) / np.abs(p.real))) * (1.0 + 1e-6)


def eq_nan(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def same_fields(x, y):
    for f in dataclasses.fields(x):
        u, v = getattr(x, f.name), getattr(y, f.name)
        if isinstance(u, np.ndarray) or isinstance(v, np.ndarray):
            assert eq_nan(u, v), f.name
        elif isinstance(u, float) and isinstance(v, float) and math.isnan(u):
            assert math.isnan(v), f.name
        else:
            assert u == v, f.name


LP500 = F.design("butterworth", 4, 500.0)
LP1500 = F.design("butterworth", 4, 1500.0)


# ===================================================== (1) 6.2a route: near / far targets vs cutoff, composition bitwise
# Grid of the sawtooth scenes: h = DT / 4 over the first ramp and its idle (6400 samples, 12.2 ms). With the default
# transition_policy 'filter' the 6.2a FOH bound of this scene stays below the refusal threshold TOL at h = DT / 4
# (at h = DT it is ~0.44 V > TOL, a refusal by 6.2a, not a defect).
H_SAW = DT / 4
N_SAW = 6400


@functools.lru_cache(maxsize=None)
def near_far_run():
    c = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5("sawtooth", NEAR_FAR))
    return c, S6.simulate(c, grid(N_SAW, H_SAW))


def tone_fit_check(r, zpk, gain=1.0, lag=6e-3):
    """Least-squares fit of the two beats on the first ramp's window [s0 + lag, s1) (s0 = arrival of the far echo,
    s1 = the LO leaves ramp 0); returns (fitted amplitudes, references |G H(f_b)| A_i, test-side tolerance).
    Derivation of the tolerance (independent of the module bounds): on [s0, s1) the Stage 5 difference field is
    exactly the two tones x_tones (stationary targets, exact delays, constant envelopes A_i, no leakage); the routed
    output is the response to the FOH interpolant x_foh of the samples (method P / exact FOH steps) from rest, so
    y - y_tones = h * (x_foh - x_tones) with |x_foh - x_tones| <= U + sum A_i before s0 + h (U = max |samples|;
    zero input before t_0) and <= h^2 K / 8 + e_5 on the window cells (K = sum A_i (2 pi f_i)^2, e_5 = max Stage 5
    bound); hence |y - y_tones| <= (U + sum A_i) theta(t - s0 - h) + L1 (h^2 K / 8 + e_5) + 1e-6 V rounding allowance
    (scipy residues, theta >= int |h| tail, L1 = theta(0)), and the LS coefficient error is <= ||pinv X||_2 ||dev||_2."""
    t = np.asarray(r.t_s)
    y = np.asarray(r.output_v)
    h = float(t[1] - t[0])
    s0 = 2.0 * 1.0 / C_S + TAU_RX
    s1 = TC + TAU_LO
    sel = (t >= s0 + lag) & (t < s1) & np.isfinite(y)
    assert sel.sum() > 500
    tt, yy = t[sel], y[sel]
    f1, f2 = fb_of(0.3), fb_of(1.0)
    X = np.column_stack([np.cos(2 * np.pi * f1 * tt), np.sin(2 * np.pi * f1 * tt), np.cos(2 * np.pi * f2 * tt),
                         np.sin(2 * np.pi * f2 * tt), np.ones_like(tt)])
    coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
    env = np.atleast_2d(np.asarray(r.stage5.signal.targets.target_difference_envelope_v))
    A = np.array([float(np.nanmax(np.abs(env[i]))) for i in range(2)])
    assert np.allclose(np.nanmin(np.abs(env), axis=-1), A, rtol=1e-12, atol=0)       # constant envelopes
    hz = np.abs(gain * H(zpk, [f1, f2]))
    U = float(np.nanmax(np.abs(r.stage5.difference_v)))
    K = float(A[0] * (2 * np.pi * f1) ** 2 + A[1] * (2 * np.pi * f2) ** 2)
    e5 = float(np.nanmax(r.stage5.difference_error_bound_v))
    L1 = abs(gain) * float(theta(zpk, 0.0)[0])
    dev = abs(gain) * (U + A.sum()) * theta(zpk, tt - s0 - h) + L1 * (h * h * K / 8.0 + e5) + 1e-6
    tol = float(np.linalg.norm(dev)) / np.linalg.svd(X, compute_uv=False)[-1]
    fit = np.array([math.hypot(coef[0], coef[1]), math.hypot(coef[2], coef[3])])
    return fit, hz * A, tol, A


def test_route_62a_near_far_bitwise_and_stage5_unchanged():
    c, r = near_far_run()
    assert r.route["deterministic"] == S6.ROUTE_62A
    assert r.route["noise"] == S6.NOT_REQUESTED and r.noise is None and r.snr is None and r.realization is None
    r5 = s5.simulate(c.stage5, grid(N_SAW, H_SAW))
    for f in ("difference_v", "difference_error_bound_v", "total_v", "uncertain", "domain_defined_all", "t_s"):
        assert eq_nan(getattr(r.stage5, f), getattr(r5, f)), f
    d = IC.propagate(LP500, r5, field="difference", output_tolerance_v=TOL, residual_tolerance_v=math.inf)
    assert eq_nan(r.output_v, d.output_v)
    for f in ("output_error_bound_v", "masked", "warm_up"):
        assert eq_nan(getattr(r.deterministic, f), getattr(d, f)), f
    # end-to-end: the near beat (300 Hz) is below the 500 Hz cutoff, the far beat (860 Hz) above: re-derived f_b and
    # scipy |H| (independent) - the composition must not have changed which target is attenuated
    assert fb_of(0.3) == pytest.approx(300.0, rel=1e-12) and fb_of(1.0) == pytest.approx(860.0, rel=1e-12)
    hz = np.abs(H(bw(4, 500.0), [fb_of(0.3), fb_of(1.0)]))
    assert hz[0] > 0.98 and hz[1] < 0.12
    assert r.label == "SYNTHETIC" and r.kinds["output_v"] == "deterministic_value"
    assert r.kinds["t_s"] == "coordinate" and "SYNTHETIC" in r.validity_note
    # review R6.6-04: the default residual_tolerance_v = inf disables the 6.2a residual refusal; the integrated
    # result must say so and give the size of total_deviation_bound_v (re-read here from the direct 6.2a call)
    assert d.residual_refusal_disabled and r.deterministic.residual_refusal_disabled
    tdb = np.asarray(d.total_deviation_bound_v, float)
    assert "residual refusal DISABLED" in r.route_note and "total_deviation_bound_v" in r.route_note
    assert f"max {float(np.max(tdb[np.isfinite(tdb)])):.6g} V" in r.route_note
    assert r.kinds["route_note"] == "indicator"


def test_near_far_steady_tone_amplitudes_vs_scipy():
    """Near beat (300 Hz) passes the 500 Hz LPF, far beat (860 Hz) is attenuated: fitted amplitudes vs |H_scipy(f_b)|
    x the Stage 5 envelope within the derived tolerance of tone_fit_check (no module bound used)."""
    c, r = near_far_run()
    fit, ref, tol, A = tone_fit_check(r, bw(4, 500.0))
    assert np.all(np.abs(fit - ref) <= tol), (fit, ref, tol)
    # discriminating: the tolerance is below the attenuation it must resolve (far echo |H| A << A)
    assert ref[1] + tol < 0.5 * A[1] and ref[0] - tol > 0.97 * A[0]


# =============================================================== (2) 6.2b route: moving target, composition bitwise
def test_route_62b_moving_target_bitwise():
    c = S6.Stage6Config(chain=LP1500, stage5=cfg5("sawtooth", ((0.8, 0.3),)))
    r = S6.simulate(c, grid(3000))
    assert r.route["deterministic"] == S6.ROUTE_62B
    d = M.propagate_extended(LP1500, s5.simulate(c.stage5, grid(3000)), output_tolerance_v=TOL)
    assert eq_nan(r.output_v, d.output_v)
    assert eq_nan(r.deterministic.total_deviation_bound_v, d.total_deviation_bound_v)
    assert len(r.deterministic.predictions) == len(d.predictions)


# ================================= (2b) 6.3 real route: Stage 5 real channel through HPF + gain + LPF (multi-section)
HP200 = F.design("butterworth", 1, 200.0, kind="highpass")   # 1st order: its tail decays as e^{-2 pi 200 t}
G_V = 2.0
MULTI = CAS.IFChain(hpf=HP200, gain_v=G_V, lpf=LP500)
TOL_MULTI = 0.1        # refusal threshold (an INPUT of the block): G_v = 2 doubles the 6.3 FOH + split-cell bound


@functools.lru_cache(maxsize=None)
def multi_run():
    c = S6.Stage6Config(chain=MULTI, stage5=cfg5("sawtooth", NEAR_FAR), output_tolerance_v=TOL_MULTI)
    return c, S6.simulate(c, grid(2 * N_SAW, H_SAW / 2))


def test_route_63_real_multi_section_bitwise_and_declared_inputs():
    c, r = multi_run()
    assert r.route["deterministic"] == S6.ROUTE_63_REAL
    r5 = s5.simulate(c.stage5, grid(2 * N_SAW, H_SAW / 2))
    # declared inputs re-derived here from the 6.2a public catalogue (U, boundaries) and passed to the direct call
    rows = [q for q in IC.constituents(r5) if q.region == "d" and q.branch == "real"]
    assert len(rows) == 2                                       # the two targets, no leakage
    U = math.fsum(abs(q.k) * q.A_hat for q in rows)
    bset = tuple(sorted({float(x) for q in rows for iv in IC.transition_set(r5, q) for x in iv}))
    rec = r.declared_input
    assert rec["input_sup_v"] == U and rec["boundaries"] == bset and "DERIVED" in rec["status"]
    # review R6.6-01: the u (feedthrough ~f0) and s (sum ~2 f0) regions are named as not filtered and not bounded
    ex = rec["excluded_regions"]
    assert len(ex) == 2 and ex[0].startswith("u:") and ex[1].startswith("s:")
    assert all("not filtered and not bounded" in x for x in ex)
    assert "NOT filtered and NOT bounded" in r.route["deterministic"] and "~2 f0" in r.route["deterministic"]
    assert r.route_note.startswith("6.3 real route") and all(x in r.route_note for x in ex)
    # U is a true sup of the samples (independent check of the declaration against the data)
    assert float(np.nanmax(np.abs(r5.difference_v))) <= U
    u = np.asarray(r5.difference_v, dtype=np.float64)
    d = IQ.propagate_chain(MULTI, np.asarray(r5.t_s, dtype=np.float64), u, boundaries=bset,
                           uncertain=np.asarray(r5.uncertain, bool), input_sup_v=U,
                           input_lipschitz_v_per_s=np.array(rec["input_lipschitz_v_per_s"]),
                           curvature_v_per_s2=np.array(rec["curvature_v_per_s2"]),
                           input_error_bound_v=rec["input_error_bound_v"], output_tolerance_v=TOL_MULTI)
    assert eq_nan(r.output_v, d.output_v)
    assert eq_nan(r.deterministic.output_error_bound_v, d.output_error_bound_v)
    # e_in = max Stage 5 bound + 2 eps U (filter_iq rounding term), re-derived
    assert rec["input_error_bound_v"] == float(np.max(np.asarray(r5.difference_error_bound_v))) + \
        2.0 * float(np.finfo(float).eps) * U


def test_route_63_real_tone_amplitudes_vs_scipy_cascade():
    """HPF (1st order, 200 Hz) x G = 2 x LPF (4th order, 500 Hz): fitted beat amplitudes vs |G H_hp H_lp|(f_b) A_i
    (scipy zpk product, independent) within the derived tolerance of tone_fit_check."""
    c, r = multi_run()
    zpk = zpk_product(bw(1, 200.0, "highpass"), bw(4, 500.0))
    fit, ref, tol, A = tone_fit_check(r, zpk, gain=G_V)
    assert np.all(np.abs(fit - ref) <= tol), (fit, ref, tol)
    # discriminating for the near beat: a chain without the HPF, or with G_v = 1, would be outside the tolerance
    no_hpf = abs(G_V * H(bw(4, 500.0), fb_of(0.3))[0]) * A[0]
    assert abs(no_hpf - ref[0]) > 2.0 * tol and abs(ref[0] / G_V - ref[0]) > 2.0 * tol


def test_two_routes_consistent_single_lpf():
    """Cross-check of two implementations on the same input: the 6.2a route and the 6.3 real route
    (propagate_real_chain) for the single LPF; if both bounds enclose the same exact response, |y_a - y_b| <=
    bound_a + bound_b (triangle inequality) on the samples valid in both - a failure would expose a bound violation."""
    c, r = near_far_run()
    b, rec = S6.propagate_real_chain(LP500, r.stage5, output_tolerance_v=TOL)
    a = r.deterministic
    ok = np.isfinite(np.asarray(a.output_v)) & np.isfinite(np.asarray(b.output_v))
    assert ok.sum() > 0.9 * ok.size
    diff = np.abs(np.asarray(a.output_v) - np.asarray(b.output_v))[ok]
    lim = (np.asarray(a.output_error_bound_v) + np.asarray(b.output_error_bound_v))[ok]
    assert np.all(diff <= lim)


def test_two_routes_consistent_with_leakage_and_feedthrough():
    """Review R6.6-07: the leakage constituent path of the 6.3 real route (_cell_bounds over the leakage transition
    sets). Near / far sawtooth + tx_rx_coupling leakage + LO feedthrough, single LPF: the 6.2a route and
    propagate_real_chain agree within bound_a + bound_b (triangle inequality); the declared U is a true sup of the
    samples; the leakage line is a declared constituent; the excluded regions are named; the 6.2a route_note shows the
    residual of the u / s regions (large here: the feedthrough and the leakage sum terms are not filtered)."""
    leak = ml.LeakageConfig((ml.LeakagePath("tx_rx_coupling", 0.02, 0.4, 0.4e-3, "c1"),),
                            (ml.FeedthroughPath("lo", 0.02, 0.1, "ft_lo"),))
    c5 = dataclasses.replace(cfg5("sawtooth", NEAR_FAR), leakage=leak)
    r = S6.simulate(S6.Stage6Config(chain=LP500, stage5=c5), grid(N_SAW, H_SAW))
    assert r.route["deterministic"] == S6.ROUTE_62A
    b, rec = S6.propagate_real_chain(LP500, r.stage5, output_tolerance_v=TOL)
    rows = [q for q in IC.constituents(r.stage5) if q.region == "d" and q.branch == "real"]
    assert len(rows) == 3 and rec["constituents"] == tuple(q.name for q in rows)      # two targets + leakage c1
    assert any("c1" in n for n in rec["constituents"])
    assert float(np.nanmax(np.abs(np.asarray(r.stage5.difference_v)))) <= rec["input_sup_v"]
    assert len(rec["excluded_regions"]) == 2
    a = r.deterministic
    ok = np.isfinite(np.asarray(a.output_v)) & np.isfinite(np.asarray(b.output_v))
    assert ok.sum() > 0.9 * ok.size
    diff = np.abs(np.asarray(a.output_v) - np.asarray(b.output_v))[ok]
    lim = (np.asarray(a.output_error_bound_v) + np.asarray(b.output_error_bound_v))[ok]
    assert np.all(diff <= lim)
    tdb = np.asarray(a.total_deviation_bound_v, float)
    assert float(np.max(tdb[np.isfinite(tdb)])) > TOL and "DISABLED" in r.route_note


# ============================================== (3) respiration equivalent input: LPF (6.2b) vs LPF + HPF (6.3)
RESP = S6.RespirationInput(amplitude_v=0.8, wavelength_m=0.125, displacement_m=0.02, rate_hz=0.25, phase0_rad=0.6,
                           dc_v=0.1)
RESP_T = np.arange(4000) * 2.0 ** -9
LP1 = F.design("butterworth", 4, 1.0)
HP01 = F.design("butterworth", 1, 0.1, kind="highpass")


def _resp_input():
    return M.respiration_if_input(RESP_T, amplitude_v=0.8, wavelength_m=0.125, displacement_m=0.02, rate_hz=0.25,
                                  phase0_rad=0.6, dc_v=0.1)


def jv_steady(zpk, t, n_max=40):
    """Steady state of dc + A cos(phi0 + beta sin(w_r t)) through H (scipy jv + freqs_zpk): dc H(0) +
    Re sum_n A e^{j phi0} J_n(beta) H(n f_r) e^{j n w_r t} (Jacobi-Anger, re-derived here)."""
    beta = 4.0 * math.pi * 0.02 / 0.125
    n = np.arange(-n_max, n_max + 1)
    h = H(zpk, np.abs(n) * 0.25)
    h = np.where(n < 0, np.conj(h), h)
    c = 0.8 * np.exp(1j * 0.6) * special.jv(n, beta) * h
    y = np.real(np.exp(1j * 2 * np.pi * 0.25 * np.multiply.outer(t, n)) @ c)
    return 0.1 * np.real(H(zpk, [0.0])[0]) + y


@pytest.mark.parametrize("with_hpf", [False, True])
def test_respiration_lpf_vs_lpf_hpf(with_hpf):
    chain = CAS.IFChain(hpf=HP01, lpf=LP1) if with_hpf else CAS.IFChain(lpf=LP1)
    r = S6.simulate(S6.Stage6Config(chain=chain, respiration=RESP), RESP_T)
    inp = _resp_input()
    assert eq_nan(r.respiration_input.u_v, inp.u_v)
    if with_hpf:
        assert r.route["deterministic"] == S6.ROUTE_63_RESP
        d = IQ.propagate_chain(chain, RESP_T, np.array(inp.u_v), input_sup_v=inp.sup_bound_v,
                               input_lipschitz_v_per_s=inp.lipschitz_bound_v_per_s,
                               curvature_v_per_s2=inp.curvature_bound_v_per_s2, output_tolerance_v=TOL)
        zpk = zpk_product(bw(1, 0.1, "highpass"), bw(4, 1.0))
    else:
        assert r.route["deterministic"] == S6.ROUTE_62B_RESP
        d = M.filter_equivalent_input(LP1, inp, output_tolerance_v=TOL).filtered
        zpk = bw(4, 1.0)
    assert eq_nan(r.output_v, d.output_v)
    # end-to-end vs the independent jv steady state + a scipy-residue transient bound + the FOH bound
    beta = 4.0 * math.pi * 0.02 / 0.125
    wr = 2.0 * math.pi * 0.25
    K = 0.8 * beta * wr ** 2 * (beta + 1.0)
    l1 = float(theta(zpk, 0.0)[0])
    h = 2.0 ** -9
    tol = 0.9 * theta(zpk, RESP_T - RESP_T[0]) + l1 * h * h * K / 8.0 + 1e-9
    y = np.asarray(r.output_v)
    ok = np.isfinite(y)
    assert ok.all()
    assert np.all(np.abs(y - jv_steady(zpk, RESP_T)) <= tol)
    # the DC block removes the dc line (H(0) = 0) and the LPF keeps it (H(0) = 1): mean over the last 4 s (one period
    # of 0.25 Hz) vs the jv steady-state mean
    last = RESP_T >= RESP_T[-1] - 4.0 + 1e-12
    m_y = float(np.mean(y[last]))
    m_ref = float(np.mean(jv_steady(zpk, RESP_T[last])))
    assert abs(m_y - m_ref) <= float(np.max(tol[last])) + 1e-9


def test_harmonic_prediction_62b_vs_63_and_jv():
    """Cross-check of two implementations of the Jacobi-Anger prediction on the same chain (6.2b DFT Bessel values vs
    6.3 local helper), both against scipy jv (independent)."""
    chain = CAS.IFChain(hpf=HP01, lpf=LP1)
    inp = _resp_input()
    p62b = M.cw_harmonic_prediction(chain, inp)
    p63 = IQ.cw_respiration_prediction(chain, beta_rad=inp.beta_rad, amplitude_v=0.8 * np.exp(1j * 0.6), f_r_hz=0.25)
    t = RESP_T[::7]
    zpk = zpk_product(bw(1, 0.1, "highpass"), bw(4, 1.0))
    ref = jv_steady(zpk, t)
    y62b = p62b.evaluate(t)
    y63 = p63.waveforms(t)[0] + 0.1 * np.real(H(zpk, [0.0])[0])     # 6.3 models I = Re(A e^{j beta sin}); dc added
    tol = 1e-9 + float(p62b.truncation_output_bound_v) + float(p63.truncation_bound_v)
    assert np.max(np.abs(y62b - ref)) <= tol
    assert np.max(np.abs(y63 - ref)) <= tol
    assert np.max(np.abs(y62b - y63)) <= tol


# ================================================================ (4) limiting cases: unity chain and a wide LPF on CW
def test_unity_chain_returns_the_input_exactly():
    r = S6.simulate(S6.Stage6Config(chain=CAS.IFChain(), respiration=RESP), RESP_T)
    assert r.route["deterministic"] == S6.ROUTE_63_RESP
    assert eq_nan(r.output_v, _resp_input().u_v)


def test_wide_lpf_on_stationary_cw_returns_stage5_difference():
    """Stationary CW: difference_v is a constant (DC) beat; an LPF with H(0) = 1 returns it after the warm-up.
    Test-side bound: U theta(t - t0) (rest-start transient, scipy residues) + (1 + L1) max difference_error_bound_v
    (Stage 5 bound through the filter) + 1e-9 V rounding."""
    c = S6.Stage6Config(chain=LP1500, stage5=cfg5("cw", ((0.8, 0.0),)))
    r = S6.simulate(c, grid(1500))
    assert r.route["deterministic"] == S6.ROUTE_62A
    x = np.asarray(r.stage5.difference_v)
    y = np.asarray(r.output_v)
    t = np.asarray(r.t_s)
    zpk = bw(4, 1500.0)
    U = float(np.nanmax(np.abs(x)))
    tol = U * theta(zpk, t - t[0]) + (1.0 + float(theta(zpk, 0.0)[0])) * float(
        np.nanmax(r.stage5.difference_error_bound_v)) + 1e-9
    ok = np.isfinite(y) & np.isfinite(x)
    assert ok.sum() > 1000
    assert np.all(np.abs(y[ok] - x[ok]) <= tol[ok])
    assert abs(y[-1] - x[-1]) <= 1e-6 * U                 # settled: the transient bound is negligible at the end


# ======================================================= (5) I/Q mismatch: 6.3 filter_iq through two chains, bitwise
def test_route_63_iq_mismatch_bitwise():
    ci, cq = CAS.IFChain(lpf=LP1500), CAS.IFChain(lpf=F.design("butterworth", 4, 1650.0))
    c = S6.Stage6Config(chain=ci, chain_q=cq, stage5=cfg5("sawtooth", ((0.8, 0.0),), iq=iqm.IQConfig()))
    r = S6.simulate(c, grid(4000, DT / 2))          # h = DT / 2: the 6.3 FOH bound is below TOL (0.057 V at DT)
    assert r.route["deterministic"] == S6.ROUTE_63_IQ and r.output_v is None
    d = IQ.filter_iq(ci, cq, s5.simulate(c.stage5, grid(4000, DT / 2)), output_tolerance_v=TOL)
    assert eq_nan(r.deterministic.i.output_v, d.i.output_v)
    assert eq_nan(r.deterministic.q.output_v, d.q.output_v)
    assert r.declared_input is r.deterministic.declared
    # mismatched chains with an ideal mixer: image ratio |H_I - H_Q|^2 / |H_I + H_Q|^2 at the beat (D3.1, scipy)
    fb = fb_of(0.8)
    hi, hq = H(bw(4, 1500.0), fb)[0], H(bw(4, 1650.0), fb)[0]
    ref = abs(hi - hq) ** 2 / abs(hi + hq) ** 2
    assert IQ.image_ratio(ci, cq, -fb) == pytest.approx(ref, rel=1e-9)


# ===================================================== (6) noise (6.4a vs 6.4b), SNR (6.4b from 6.4a), realization
E_N = 1.0e-6      # EXAMPLE amplifier density, V/sqrt(Hz), one-sided


@functools.lru_cache(maxsize=None)
def noise_run():
    chain = CAS.IFChain(lpf=LP500, e_n_v_per_sqrt_hz=E_N)
    c0 = cfg5("sawtooth", ((0.3, 0.0),))
    r5 = s5.simulate(c0, grid(N_SAW, H_SAW))
    A = float(np.nanmax(np.abs(np.asarray(r5.signal.targets.target_difference_envelope_v))))
    c = S6.Stage6Config(chain=chain, stage5=c0, snr=S6.SNRSpec(case="tone", f_b_hz=fb_of(0.3), amplitude_v=A),
                        realization=S6.RealizationSpec(seed=20261126))
    return c, A, S6.simulate(c, grid(N_SAW, H_SAW))


def test_noise_sigma2_64a_vs_64b_vs_closed_form():
    c, _, r = noise_run()
    assert r.route["noise"] == S6.ROUTE_NOISE and r.route["noise_cross_check"] == S6.ROUTE_XCHECK
    n = 4
    closed = E_N ** 2 * 500.0 * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))   # Butterworth B_n, Beta integral
    xc = r.noise_cross_check["amplifier_e_n"]
    va, vb = xc["variance_6_4a_v2"], xc["variance_6_4b_v2"]
    assert r.noise.total_variance_v2 == va
    assert va == pytest.approx(closed, rel=1e-8)        # 6.4a DEFAULT_RTOL 1e-9 plus rounding of the closed form
    assert vb == pytest.approx(closed, rel=1e-10)       # Lyapunov (dense solve) vs closed form
    assert abs(va - vb) <= 1e-8 * closed
    # review R6.6-02: va and vb come from the SAME method (Lyapunov on combined_state_space): plumbing only; the
    # independent METHOD is the 6.4a residue evaluation (partial fractions), compared with the 6.4b Lyapunov value
    assert xc["methods"][0] == ("lyapunov",) and "plumbing" in xc["plumbing_note"]
    assert xc["methods_independent"][0] == ("residue",)
    vr = xc["variance_6_4a_residue_v2"]
    assert vr == NA.output_variance(c.chain, (NA.amplifier_source(c.chain),), method="residue").total_variance_v2
    assert vr == pytest.approx(closed, rel=1e-8)        # 6.4a DEFAULT_RTOL 1e-9 plus rounding of the closed form
    assert xc["relative_difference_independent"] == abs(vr - vb) / max(vr, vb) <= 1e-8
    assert "independent METHODS" in xc["kind"]
    assert r.excluded_noise_sources and any("1/f" in s or "flicker" in s.lower() for s in r.excluded_noise_sources)


def test_snr_tone_from_64a_variance_vs_closed_forms():
    c, A, r = noise_run()
    assert r.snr is not None and r.snr.status == "EVALUATED"
    R_if = float(r.stage5.if_impedance_ohm)
    hz = abs(H(bw(4, 500.0), fb_of(0.3))[0])
    S = (hz * A) ** 2 / (2.0 * R_if)
    n = 4
    Nn = E_N ** 2 * 500.0 * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n)) / R_if
    assert r.snr.snr == pytest.approx(S / Nn, rel=1e-7)
    # the powers themselves are referred to the Stage 5 R_IF (the ratio alone would not see a wrong R_IF)
    assert r.snr.signal_power_w == pytest.approx(S, rel=1e-9) and r.snr.r_if_ohm == R_if
    assert r.snr.noise_power_w == pytest.approx(Nn, rel=1e-7)
    assert "6.4a" in r.snr_note
    # composition bitwise: the direct 6.4b call with sigma^2 = the 6.4a total gives the same SNR
    dnv = NB.DeclaredNoiseVariance(variance_v2=float(r.noise.total_variance_v2), provenance="6.4a total",
                                   included_noise=tuple(r.noise.names), categories=("amplifier",))
    d = NB.filtered_snr(c.chain, case="tone", lo="swept", r_if_ohm=R_if, noise=dnv, f_b_hz=fb_of(0.3), amplitude_v=A)
    assert d.snr == r.snr.snr and r.snr.lo == "swept"


def test_realization_bitwise_vs_observable_if():
    c, _, r = noise_run()
    assert r.route["realization"] == S6.ROUTE_REAL
    d = NB.observable_if(c.chain, np.array(r.t_s), np.array(r.output_v), sources=(NB.amplifier_source(c.chain),),
                         seed=20261126, deterministic_provenance=S6.ROUTE_62A)
    assert eq_nan(r.realization.observable_v, d.observable_v)
    assert eq_nan(r.realization.noise_v, d.noise_v)
    # review R6.6-05: the deterministic warm-up of the routed block is carried into the realization
    wu = np.asarray(r.deterministic.warm_up, bool)
    assert wu.any() and r.realization.deterministic_warm_up is not None
    assert np.array_equal(np.asarray(r.realization.deterministic_warm_up, bool), wu)
    assert r.realization.seed == 20261126 and r.kinds["realization"] == "realization"
    fin = np.isfinite(np.asarray(r.output_v))
    assert eq_nan(np.asarray(r.realization.observable_v)[fin] - np.asarray(r.output_v)[fin],
                  np.asarray(r.realization.noise_v)[fin]) or np.allclose(
        np.asarray(r.realization.observable_v)[fin] - np.asarray(r.output_v)[fin],
        np.asarray(r.realization.noise_v)[fin], rtol=0, atol=1e-15 * (1.0 + float(np.nanmax(np.abs(r.output_v)))))


# ================================================================================================ (7) AAF table
def test_aaf_table_components_rederived_and_bitwise():
    fs = 1500.0
    chain = CAS.IFChain(lpf=LP500)
    c = S6.Stage6Config(chain=chain, stage5=cfg5("sawtooth", NEAR_FAR),
                        aaf=S6.AAFSpec(fs_hz=fs, band_of_interest_hz=(0.0, 500.0), range_of_interest_m=0.5,
                                       guard_hz=5.0))
    r = S6.simulate(c, grid(N_SAW, H_SAW))
    assert r.route["aaf"] == S6.ROUTE_AAF
    names = [q.name for q in r.aaf_components]
    beyond = [q for q in r.aaf_components if q.source == "beyond_range_echo"]
    assert len(beyond) == 1 and beyond[0].name.startswith("target1")
    assert beyond[0].f_lo_hz == pytest.approx(fb_of(1.0), rel=1e-12)
    # f_b,max = S (2 R_max / c + tau_rx - tau_lo), R6.0-20 (re-derived)
    assert r.fb_max.fb_max_hz == pytest.approx(S_CH * (2 * 0.5 / C_S + TAU_RX - TAU_LO) + 5.0, rel=1e-12)
    # composition bitwise vs the direct 6.5 calls on the same components
    d = AAF.alias_table(chain, fs, r.aaf_components, (0.0, 500.0))
    assert len(d.rows) == len(r.alias_table.rows) == len(names)
    for x, y in zip(r.alias_table.rows, d.rows):
        same_fields(x, y)
    # the 860 Hz echo folds to 1500 - 860 = 640 Hz (zone 2): outside the band of interest [0, 500] here
    row = [q for q in r.alias_table.rows if q.name == beyond[0].name][0]
    fold = AAF.alias_frequency(fb_of(1.0), fs)
    assert float(np.asarray(fold.alias_hz)) == pytest.approx(640.0, rel=1e-12)
    # fold fraction vs scipy quad of the Butterworth |H|^2 (independent)
    g = lambda f: 1.0 / (1.0 + (f / 500.0) ** 8)
    tot = integrate.quad(g, 0, np.inf, epsabs=0, epsrel=1e-12, limit=400)[0]
    tail = integrate.quad(g, fs / 2, np.inf, epsabs=0, epsrel=1e-12, limit=400)[0]
    assert float(r.fold.fold_fraction) == pytest.approx(tail / tot, rel=1e-7)
    assert row is not None
    # review R6.6-03: the fold fraction is the chain property for a WHITE input at the MIXER plane, and says so
    dm = AAF.noise_fold_fraction(chain, fs, plane="mixer")
    assert float(r.fold.fold_fraction) == float(dm.fold_fraction)
    assert "WHITE" in r.units["fold"] and "MIXER" in r.units["fold"] and "MIXER plane" in S6.ROUTE_AAF
    # review R6.6-08: f_b,max is derived from S, tau_max, tau_rx, tau_lo (not a parameter)
    assert r.kinds["fb_max"] == "deterministic_value"


# ================================================================================================= (8) refusals
def _refused(match, **kw):
    with pytest.raises(S6.Stage6Refusal, match=match):
        S6.Stage6Config(**kw)


def test_refusals_unsupported_combinations_and_rule_c6():
    saw = cfg5("sawtooth", ((0.8, 0.0),))
    two = CAS.IFChain(hpf=HP01, lpf=LP1500)
    # a stationary sawtooth through a multi-section chain is ROUTED (6.3 real route), not refused
    assert S6.plan_route(S6.Stage6Config(chain=two, stage5=saw))["deterministic"] == S6.ROUTE_63_REAL
    assert S6.plan_route(S6.Stage6Config(chain=CAS.IFChain(lpf=LP1500, gain_v=2.0), stage5=saw))[
        "deterministic"] == S6.ROUTE_63_REAL
    _refused("I/Q architecture with moving", chain=LP1500, stage5=cfg5("sawtooth", ((0.8, 0.3),), iq=iqm.IQConfig()))
    _refused("I/Q architecture with the triangle", chain=LP1500, stage5=cfg5("triangle", ((0.8, 0.0),),
                                                                             iq=iqm.IQConfig()))
    _refused("I/Q noise", chain=CAS.IFChain(lpf=LP1500, e_n_v_per_sqrt_hz=1e-6),
             stage5=cfg5("sawtooth", ((0.8, 0.0),), iq=iqm.IQConfig()))
    _refused("exactly one input", chain=LP1500)
    _refused("exactly one input", chain=LP1500, stage5=saw, respiration=RESP)
    _refused("chain_q", chain=LP1500, chain_q=LP1500, stage5=saw)
    _refused("field", chain=LP1, respiration=RESP, field="total")
    _refused("transition_policy", chain=LP1500, stage5=cfg5("sawtooth", ((0.8, 0.0),), iq=iqm.IQConfig()),
             transition_policy="gap")
    _refused("residual_tolerance_v", chain=LP1, respiration=RESP, residual_tolerance_v=1.0)
    _refused("settling_policy", chain=LP1500, stage5=saw, settling_policy="flag")
    _refused("noise_truncation", chain=LP1500, stage5=saw, noise_truncation="label")
    _refused("needs a noise source", chain=LP1500, stage5=saw, snr=S6.SNRSpec(case="tone", f_b_hz=1.0,
                                                                                amplitude_v=1.0))
    _refused("needs a noise source", chain=LP1500, stage5=saw, realization=S6.RealizationSpec(seed=1))
    _refused("r_if_ohm", chain=CAS.IFChain(lpf=LP1500, e_n_v_per_sqrt_hz=1e-6), stage5=saw,
             snr=S6.SNRSpec(case="tone", f_b_hz=1.0, amplitude_v=1.0, r_if_ohm=50.0))
    _refused("r_if_ohm is required", chain=CAS.IFChain(lpf=LP1, e_n_v_per_sqrt_hz=1e-6), respiration=RESP,
             snr=S6.SNRSpec(case="cw_respiration"))
    _refused("would be ignored", chain=LP1, respiration=RESP,
             aaf=S6.AAFSpec(fs_hz=10.0, band_of_interest_hz=(0, 1), include_sum=True))
    _refused("would be ignored", chain=LP1, respiration=RESP,
             aaf=S6.AAFSpec(fs_hz=10.0, band_of_interest_hz=(0, 1), range_of_interest_m=1.0))
    _refused("range-to-beat", chain=LP1500, stage5=cfg5("cw", ((0.8, 0.0), (0.3, 0.0))),
             aaf=S6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 500.0), range_of_interest_m=0.5))
    _refused("guard_hz", chain=LP1500, stage5=saw, aaf=S6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 500.0),
                                                                  guard_hz=10.0))
    _refused("no transition beat", chain=LP1500, stage5=cfg5("cw", ((0.8, 0.0),)),
             aaf=S6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 500.0), include_transition=True))
    _refused("AAF analysis of a Stage 5 I/Q", chain=LP1500, stage5=cfg5("sawtooth", ((0.8, 0.0),), iq=iqm.IQConfig()),
             aaf=S6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 500.0)))
    _refused("moving targets through a multi-section", chain=two, stage5=cfg5("sawtooth", ((0.8, 0.3),)))
    _refused("triangle waveform through a multi-section", chain=two, stage5=cfg5("triangle", ((0.8, 0.0),)))
    _refused("difference region d only", chain=two, stage5=saw, field="total")
    _refused("realization with the Stage 5", chain=CAS.IFChain(lpf=LP1500, e_n_v_per_sqrt_hz=1e-6),
             stage5=dataclasses.replace(saw, noise=NZ_ADD), realization=S6.RealizationSpec(seed=1))
    with pytest.raises(TypeError, match="extra_components"):
        S6.AAFSpec(fs_hz=10.0, band_of_interest_hz=(0, 1), extra_components=(1.0,))
    with pytest.raises(TypeError, match="include_sum"):
        S6.AAFSpec(fs_hz=10.0, band_of_interest_hz=(0, 1), include_sum=1)
    _refused("moving targets or SFCW", chain=LP1500, stage5=cfg5("sawtooth", ((0.8, 0.3),)),
             aaf=S6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 500.0)))


def test_respiration_snr_is_not_evaluated_by_64b_design():
    chain = CAS.IFChain(lpf=LP1, e_n_v_per_sqrt_hz=1e-6)
    r = S6.simulate(S6.Stage6Config(chain=chain, respiration=RESP,
                                    snr=S6.SNRSpec(case="cw_respiration", r_if_ohm=50.0)), RESP_T)
    assert r.snr.status == "NOT EVALUATED" and r.snr.snr is None
    assert r.route["snr"] == S6.ROUTE_SNR


# ======================================================== (9) Stage 5 noise block through the chain (6.4a) and SNR
def h2_integral(zpk, f1, f2):
    """int_f1^f2 |H(f)|^2 df by scipy quad on scipy's freqs_zpk (independent of fmcwsim); returns (value, abserr)."""
    g = lambda f: float(np.abs(H(zpk, [f])[0]) ** 2)
    return integrate.quad(g, f1, f2, epsabs=0.0, epsrel=1e-11, limit=400, points=[500.0, 1500.0, 3000.0])


def butter_bn(n, fc):
    """One-sided noise bandwidth of an n-th order Butterworth low-pass: fc (pi / 2n) / sin(pi / 2n) (Beta integral)."""
    return fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))


def test_stage5_additive_noise_cw_dc_snr_vs_closed_forms():
    """CW scene with a 5.5 additive noise block (e^2 one-sided on [0, 100 kHz]) and the amplifier e_n: 6.4a rows vs
    scipy quad / Butterworth closed form; DC SNR = d_DC^2 / sigma^2 (H(0) = 1, R_IF cancels). Tolerances: 6.4a target
    rtol 1e-9 per band integral (x2 for rounding) plus the quad error estimate (test-side); 1e-8 relative on the SNR."""
    E_A, E_N2 = 2.0e-17, 1.0e-8
    c5 = dataclasses.replace(cfg5("cw", ((0.8, 0.0),)), noise=NZ_ADD)
    r50 = s5.simulate(c5, grid(8))
    dc = float(np.median(np.asarray(r50.difference_v)))
    assert np.allclose(np.asarray(r50.difference_v), dc, rtol=1e-9, atol=0)      # stationary CW: a DC beat
    chain = CAS.IFChain(lpf=LP1500, e_n_v_per_sqrt_hz=E_N2)
    c = S6.Stage6Config(chain=chain, stage5=c5, snr=S6.SNRSpec(case="dc", dc_v=dc))
    r = S6.simulate(c, grid(1500))
    assert r.route["noise"] == S6.ROUTE_NOISE
    names = list(r.noise.names)
    add = float(r.noise.variance_v2[names.index("mixer:additive")])
    amp = float(r.noise.variance_v2[names.index("amplifier_e_n:white")])
    ref_add, err_add = h2_integral(bw(4, 1500.0), 0.0, 1.0e5)
    assert abs(add - E_A * ref_add) <= E_A * (err_add + 2e-9 * ref_add)
    ref_amp = E_N2 ** 2 * butter_bn(4, 1500.0)
    assert abs(amp - ref_amp) <= 2e-9 * ref_amp
    conv = [float(v) for n, v in zip(names, r.noise.variance_v2) if n.startswith("mixer:converted")]
    assert conv and all(v == 0.0 for v in conv)                               # no RF noise declared
    tot = E_A * ref_add + ref_amp
    assert r.snr.status == "EVALUATED"
    assert r.snr.snr == pytest.approx(dc ** 2 / tot, rel=1e-8)
    assert r.noise_cross_check["stage5_noise"]["status"].startswith("NOT CROSS-CHECKED")
    xc = r.noise_cross_check["amplifier_e_n"]
    assert xc["variance_6_4a_v2"] == amp and abs(xc["variance_6_4b_v2"] - ref_amp) <= 1e-10 * ref_amp
    # composition: the 6.4a call on the same sources gives the same rows bitwise
    d = NA.output_variance(chain, (NA.stage5_noise_source(r.stage5), NA.amplifier_source(chain)))
    assert eq_nan(d.variance_v2, r.noise.variance_v2) and d.names == r.noise.names


def test_swept_lo_noise_snr_partial_and_not_computed():
    """Sawtooth (swept LO): additive-only 5.5 noise -> an SNR is EVALUATED by 6.4b but labelled partial (D-2) and
    equals the closed form; with a declared RF noise spectrum the 5.5 converted rows are NOT EVALUATED for a swept LO
    (6.4c not wired), so the 6.4a total is NaN and the SNR is NOT COMPUTED."""
    chain = CAS.IFChain(lpf=LP500, e_n_v_per_sqrt_hz=E_N)
    c0 = dataclasses.replace(cfg5("sawtooth", ((0.3, 0.0),)), noise=NZ_ADD)
    r0 = s5.simulate(c0, grid(8))
    A = float(np.nanmax(np.abs(np.asarray(r0.signal.targets.target_difference_envelope_v))))
    snr = S6.SNRSpec(case="tone", f_b_hz=fb_of(0.3), amplitude_v=A)
    r = S6.simulate(S6.Stage6Config(chain=chain, stage5=c0, snr=snr), grid(N_SAW, H_SAW))
    assert r.snr.status == "EVALUATED" and "NOT the total receiver SNR" in r.snr_note
    assert any("swept" in x.lower() for x in r.snr.excluded_noise)
    ref_add, err_add = h2_integral(bw(4, 500.0), 0.0, 1.0e5)
    sig = abs(H(bw(4, 500.0), fb_of(0.3))[0]) ** 2 * A ** 2 / 2.0
    tot = 2.0e-17 * ref_add + E_N ** 2 * butter_bn(4, 500.0)
    assert r.snr.snr == pytest.approx(sig / tot, rel=1e-7)
    sp = mn.RFNoiseSpectrum(density_w_hz=1.0e-18, f_low_hz=800.0, f_high_hz=1200.0,
                            impedance_ohm=float(r0.rf_impedance_ohm))
    c1 = dataclasses.replace(c0, noise=dataclasses.replace(NZ_ADD, rf_noise=sp))
    r1 = S6.simulate(S6.Stage6Config(chain=chain, stage5=c1, snr=snr), grid(N_SAW, H_SAW))
    assert not r1.noise.complete and math.isnan(float(r1.noise.total_variance_v2))
    assert r1.snr is None and r1.snr_note.startswith("NOT COMPUTED")


# ===================================================== (10) AAF: leakage and feedthrough rows from the Stage 5 scene
def test_aaf_leakage_and_feedthrough_rows_rederived():
    leak = ml.LeakageConfig((ml.LeakagePath("tx_rx_coupling", 0.02, 0.4, 0.4e-3, "c1"),),
                            (ml.FeedthroughPath("lo", 0.02, 0.1, "ft_lo"),))
    c5 = dataclasses.replace(cfg5("sawtooth", ((0.3, 0.0),)), leakage=leak)
    fs = 1500.0
    c = S6.Stage6Config(chain=LP500, stage5=c5, aaf=S6.AAFSpec(fs_hz=fs, band_of_interest_hz=(0.0, 500.0)))
    r = S6.simulate(c, grid(N_SAW, H_SAW))
    by = {q.name: q for q in r.aaf_components}
    assert set(by) == {"target0 transition", "leak0 beat", "leak0 transition", "feed0", "sum region"}
    d_l = 0.4e-3 - TAU_LO                                         # tau_L - tau_lo (re-derived)
    assert np.allclose(np.asarray(r.stage5.signal.leakage_differential_delay_s), d_l, rtol=1e-12, atol=0)
    assert by["leak0 beat"].f_lo_hz == pytest.approx(S_CH * d_l, rel=1e-9) and by["leak0 beat"].is_tone
    # sawtooth with T_idle >= |D|: end-of-ramp transition sweeps [B - S |D|, B] (6.5 constructor rule, re-derived)
    assert by["leak0 transition"].f_lo_hz == pytest.approx(BW - S_CH * d_l, rel=1e-12)
    assert by["leak0 transition"].f_hi_hz == pytest.approx(BW, rel=1e-12)
    assert (by["feed0"].f_lo_hz, by["feed0"].f_hi_hz) == (F0, F0 + BW)
    assert (by["sum region"].f_lo_hz, by["sum region"].f_hi_hz) == (2 * F0, 2 * (F0 + BW))
    famp = float(np.nanmax(np.abs(np.asarray(r.stage5.signal.feedthrough_amplitude_v))))
    assert by["feed0"].amplitude_v == famp > 0.0
    # sum region amplitude: target sum peak + leakage sum peak (sum of peaks bounds the combined peak)
    s_t = float(np.nanmax(np.abs(np.asarray(r.stage5.signal.targets.sum_amplitude_v))))
    s_l = float(np.nanmax(np.abs(np.asarray(r.stage5.signal.leakage_sum_amplitude_v))))
    assert s_l > 0.0 and by["sum region"].amplitude_v == pytest.approx(s_t + s_l, rel=1e-15)
    # amplitudes of the target / leakage rows: peaks of the Stage 5 envelopes
    assert by["leak0 beat"].amplitude_v == float(np.nanmax(np.abs(np.asarray(
        r.stage5.signal.leakage_difference_envelope_v)))) > 0.0
    d = AAF.alias_table(CAS.IFChain(lpf=LP500), fs, r.aaf_components, (0.0, 500.0))
    assert len(d.rows) == len(r.alias_table.rows)
    for x, y in zip(r.alias_table.rows, d.rows):
        same_fields(x, y)
    assert r.fb_max is None                                       # no range of interest declared


def test_aaf_respiration_extra_components_bitwise():
    tone = AAF.tone_component("user 5 Hz", 5.0, 0.1)
    c = S6.Stage6Config(chain=LP1, respiration=RESP, aaf=S6.AAFSpec(fs_hz=8.0, band_of_interest_hz=(0.0, 1.0),
                                                                    extra_components=(tone,)))
    r = S6.simulate(c, RESP_T)
    assert r.aaf_components == (tone,) and r.fb_max is None
    d = AAF.alias_table(CAS.IFChain(lpf=LP1), 8.0, (tone,), (0.0, 1.0))
    for x, y in zip(r.alias_table.rows, d.rows):
        same_fields(x, y)
    # 5 Hz folds to 8 - 5 = 3 Hz (outside [0, 1]); |H(5 Hz)| of the 1 Hz Butterworth re-derived by scipy
    row = r.alias_table.rows[0]
    assert float(np.asarray(AAF.alias_frequency(5.0, 8.0).alias_hz)) == pytest.approx(3.0, rel=1e-12)
    assert row.gain_db == pytest.approx(20 * math.log10(abs(H(bw(4, 1.0), 5.0)[0])), abs=1e-9)


# ============================================================================ (11) vocabulary of the result
def test_result_vocabulary_complete():
    c, r = near_far_run()
    meta = {"validity_note", "units", "kinds", "conventions", "reference_planes", "label", "scope"}
    fields = {f.name for f in dataclasses.fields(S6.Stage6Result)} - meta
    assert set(r.kinds) == fields and set(r.units) == fields
    vocab = {"deterministic_value", "deterministic_transfer", "expected_value", "time_averaged", "realization",
             "bound", "indicator", "estimate", "parameter", "coordinate", "representation"}
    assert set(r.kinds.values()) <= vocab
    assert r.label == "SYNTHETIC" and "6.4c" in S6.__doc__
    assert r.excluded_noise_sources == tuple(NA.EXCLUDED_SOURCES)


def test_declared_real_input_sample_classes():
    """6.2a section 4.2 sample classes in the 6.3-real route (re-stated here): undefined = out_of_domain_any, or not
    uncertain and (domain_defined_all False or non-finite) -> NaN, not uncertain; uncertain = Stage 5 flag and not out
    of domain -> NaN and flagged. A Stage 5 result with flags set on purpose (dataclasses.replace) is used."""
    r5 = s5.simulate(cfg5("sawtooth", NEAR_FAR), grid(400, H_SAW))
    n = r5.t_s.shape[0]
    unc = np.zeros(n, bool)
    unc[[50, 51, 200]] = True
    ood = np.zeros(n, bool)
    ood[[200, 300]] = True                                    # 200: uncertain AND out of domain -> undefined
    dda = np.ones(n, bool)
    dda[120] = False
    rr = dataclasses.replace(r5, uncertain=unc, out_of_domain_any=ood, domain_defined_all=dda)
    u, flag, rec = S6.declared_real_input(rr)
    assert np.array_equal(flag, unc & ~ood)
    nan = np.isnan(u)
    assert np.array_equal(nan, unc | ood | ~dda)
    keep = ~nan
    assert np.array_equal(u[keep], np.asarray(r5.difference_v)[keep])
    with pytest.raises(S6.Stage6Refusal, match="REAL-channel"):
        S6.declared_real_input(s5.simulate(cfg5("sawtooth", NEAR_FAR, iq=iqm.IQConfig()), grid(16, H_SAW)))
