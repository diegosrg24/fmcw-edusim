"""A1a_text - every RELATION equation of scopes 1-3 (fmcwsim/lab_text_a.py) is EVALUATED through its Python twin and compared with direct fmcwsim calls (independent oracles:
the same configuration built with the accepted Stage 1-4 modules, E1-E3 extensions, scipy, exact fractions). Tolerances: each case states WHY (exact relation: rounding only;
DERIVED bound; EMPIRICAL measurement). A DEFINITION equation carries no expression and is listed explicitly. SYNTHETIC."""
import math

import numpy as np
import pytest
from scipy import integrate, optimize, special

from fmcwsim import antenna as an
from fmcwsim import antenna_pattern as ap
from fmcwsim import dsp_radar as dr
from fmcwsim import dsp_sfcw as sf
from fmcwsim import dsp_spectrum as dsp
from fmcwsim import dsp_window as dw
from fmcwsim import motion_target as mt
from fmcwsim import moving_target as mv
from fmcwsim import polarization as pol
from fmcwsim import radar_equation as rq
from fmcwsim import stage3 as s3
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import tx_chain as ch
from fmcwsim import wave_spectrum as ws
from fmcwsim import waveform as wf
from test_lab_text_a_common import EPS, T, case

SC_SAW = wf.example_scaled("sawtooth")                 # f0 1 kHz, B 4 kHz, Tc 10 ms, T_idle 2.25 ms, K_v 1 kHz/V (educationally scaled)
SC_TRI = wf.example_scaled("triangle")
LAB = wf.example_lab_like()                            # EXAMPLE 2.1475 GHz, 505 MHz, 20 ms
C0 = tg.C0
ALL_EQ = {e.key: e for sc in T.SCOPE_TEXTS.values() for e in sc.equations}
DEFINITIONS = {"phase_frequency", "retarded_time"}      # conventions, no expression
RNG = np.random.default_rng(20261128)


def _chain(w, g_db=13.0, theta=0.7, A_in=0.3, D=20.0, eta=0.8, R=50.0):
    return ch.TransmitChain(w, tx.TxConfig(g_db, theta, R), an.AntennaConfig(D, eta), A_in=A_in)


# ====================================================================================================== oracles: one function per equation key -> list of cases
def o_vco_law():
    t = np.linspace(0, 3 * SC_SAW.T_rep, 600, endpoint=False)
    return [case(dict(f0=SC_SAW.f0, Kv=SC_SAW.K_v, v=wf.control_voltage(t, SC_SAW), V0=SC_SAW.V0), wf.inst_frequency(t, SC_SAW), rtol=1e-12)]


def o_voltage_swing():
    d = 1e-9
    truth = wf.control_voltage(np.array([LAB.Tc * (1 - d)]), LAB)[0] - wf.control_voltage(np.array([0.0]), LAB)[0]
    return [case(dict(B=LAB.B, Kv=LAB.K_v), truth, rtol=1.1 * d, why="v is sampled at Tc (1 - 1e-9): the truncation is 1e-9 relative (DERIVED)")]


def o_phase_ramp():
    tau = np.linspace(0, SC_SAW.Tc, 200, endpoint=False)
    return [case(dict(phi0=0.3, f0=SC_SAW.f0, B=SC_SAW.B, Tc=SC_SAW.Tc, tau=tau), wf.phase_analytic(tau, SC_SAW, model="vco", phi0=0.3), rtol=1e-12)]


def o_sawtooth_law():
    tau = np.linspace(0, SC_SAW.T_rep, 1001, endpoint=False)
    return [case(dict(f0=SC_SAW.f0, B=SC_SAW.B, Tc=SC_SAW.Tc, tau=tau), wf.inst_frequency(tau, SC_SAW), rtol=1e-13)]


def o_triangle_law():
    tau = np.linspace(0, SC_TRI.T_rep, 1001, endpoint=False)
    return [case(dict(f0=SC_TRI.f0, B=SC_TRI.B, Tc=SC_TRI.Tc, tau=tau), wf.inst_frequency(tau, SC_TRI), rtol=1e-13)]


def o_repetition_phase_sawtooth():
    out = []
    for cfg in (SC_SAW, LAB):
        out.append(case(dict(f0=cfg.f0, B=cfg.B, Tc=cfg.Tc, Tidle=cfg.T_idle), wf.phase_per_repetition(cfg) / (2 * math.pi), rtol=1e-14))
    return out


def o_sfcw_steps():
    w = wf.example_sfcw_scaled()
    return [case(dict(f0=w.f0, df=w.df, k=np.arange(w.N)), w.step_frequencies(), rtol=1e-15)]


def o_sfcw_resolution():
    out = []
    for w, c, rmax, settle in ((wf.example_sfcw_scaled(), 1000.0, 0.5, 1.5e-3), (wf.example_sfcw_band_matched(), C0, 5.0, 1.0e-6)):
        plan = sf.SfcwPlan.from_waveform(w, phase_convention="continuous", settle_s=settle, max_range_m=rmax, c_mps=c)
        out.append(case(dict(c=c, N=w.N, df=w.df), plan.resolution_cell_m, rtol=1e-14))
    return out


def o_range_resolution_fmcw():
    out = []
    for cfg, c in ((LAB, C0), (SC_SAW, 1000.0)):
        out.append(case(dict(c=c, B=cfg.B), dr.range_resolution(cfg.slope, cfg.Tc, c), rtol=1e-14, why="c/(2 S T_c) of the DFT bin spacing, an independent route to c/(2B)"))
    return out


def o_wavelength():
    return [case(dict(c=c, f=f), dr.wavelength(f, c), rtol=1e-15) for c, f in ((C0, 2.1475e9), (1000.0, 1000.0))]


def o_real_signal():
    w = wf.make_waveform(SC_SAW)
    t = np.arange(0, 0.03, 1 / 200e3)
    return [case(dict(A=0.7, phi=w.phase(t)), w.signal(t, A=0.7, fs=200e3), rtol=1e-14, atol=1e-15)]


def o_envelope_identity():
    w = wf.make_waveform(SC_SAW)
    fs, fc = 40e3, 3000.0
    t = np.arange(0, 2 * SC_SAW.T_rep, 1 / fs)
    t_ = tx.Transmitter(w, tx.TxConfig(0.0, 0.0, 50.0), A_in=0.7)
    phi = w.phase(t)
    bound = 16 * EPS * (np.max(np.abs(phi)) + 2 * math.pi * (w.f_max + fc) * np.max(np.abs(t)))
    return [case(dict(A=0.7, phi=phi, fc=fc, t=t), t_.signal(t, fs=fs), rtol=0.0, atol=bound,
                 why="DERIVED: the envelope phase is formed by subtraction, error <= 4 eps (|phi| + 2 pi (f_max + f_c)|t|) (transmitter docstring); x4 for Re{} and the cosine")]


def _rf_env_pair():
    w = wf.make_waveform(SC_SAW)
    fs, n, fc = 40e3, 800, 3000.0                      # bin spacing 50 Hz: f_c is a multiple of it, the two grids coincide (circular DFT index arithmetic is exact)
    rf = ws.signal_spectrum(w, fs, representation="rf", n_samples=n, window="hann")
    en = ws.signal_spectrum(w, fs, representation="envelope", f_c_hz=fc, n_samples=n, window="hann")
    return rf, en, fs, n, fc


def o_rf_envelope_exact():
    rf, en, fs, n, fc = _rf_env_pair()
    S, X = np.asarray(en.complex_amplitude_v), np.asarray(rf.complex_amplitude_v)
    df, mc = fs / n, int(round(fc / (fs / n)))
    m = np.arange(10, 330)                              # RF bins 0.5 ... 16 kHz (not DC, not Nyquist; the mirrored index stays on the grid)
    j1, j2 = m - mc + n // 2, -(m + mc) + n // 2         # envelope bins at the offsets f - f_c and -f - f_c
    assert np.allclose(rf.freq_hz[m], m * df)
    assert np.allclose(en.freq_rel_hz[j1], m * df - fc) and np.allclose(en.freq_rel_hz[j2], -m * df - fc)
    return [case(dict(s_a=S[j1], s_b=S[j2]), X[m] / 2.0, rtol=0.0, atol=1e-13 * float(np.max(np.abs(X))),
                 why="exact identity of the DFT on one grid; rounding of two FFTs (measured 2.6e-15 absolute against a maximum of 0.29; limit 4e-14 = 1e-13 of the maximum)")]


def o_rf_vs_envelope_power():
    rf, en, *_ = _rf_env_pair()
    return [case(dict(p_env=en.total_power_v2), rf.total_power_v2, rtol=1e-3,
                 why="EMPIRICAL: measured 2.6e-4; the difference is the mean of A^2 cos(2 phi)/2 over the window, bounded by (1/W) sum_k 1/(2 pi f_lo,k) = 2.6e-2 for a rectangular window (transmitter docstring), smaller for Hann")]


def o_plateau_density_rf():
    cfg = wf.ChirpConfig(f0=5e3, B=20e3, Tc=50e-3, T_idle=10e-3, waveform="sawtooth", K_v=1e3)
    w = wf.make_waveform(cfg)
    fs = 100e3
    sp = ws.signal_spectrum(w, fs, representation="rf", n_reps=4, window="hann")
    f = sp.freq_hz
    sel = (f > cfg.f0 + 0.2 * cfg.B) & (f < cfg.f0 + 0.8 * cfg.B)
    return [case(dict(A=1.0, B=cfg.B, Tc=cfg.Tc, Trep=cfg.T_rep), float(np.mean(sp.psd_v2_per_hz[sel])), rtol=5e-2,
                 why="EMPIRICAL (B Tc = 1000): mean PSD over the inner 60 percent of the band against the stationary-phase density; the Fresnel ripple scale is 2.5/sqrt(B Tc) = 8 percent (wave_spectrum), the mean over many bins is closer")]


def o_bin_resolution():
    w = wf.make_waveform(SC_SAW)
    sp = ws.signal_spectrum(w, 40e3, representation="rf", n_samples=800)
    return [case(dict(fs=40e3, N=800), sp.bin_spacing_hz, rtol=1e-15)]


def o_nyquist_rf():
    w = wf.make_waveform(SC_SAW)
    tt = np.arange(0, 0.02, 1 / 1e6)
    out = []
    for fs, accepted in ((2.02 * w.f_max, True), (1.98 * w.f_max, False)):
        t = np.arange(0, 0.02, 1 / fs)
        try:
            w.signal(t, fs=fs, strict=True)
            ok = True
        except ValueError:
            ok = False
        assert ok == accepted
        out.append(case(dict(fs=fs, fdev=w.f_max), ok, why="boolean: the Stage 1 sampling guard accepts / refuses"))
    fc = 0.5 * (w.f_min + w.f_max)
    fdev = max(abs(w.f_min - fc), abs(w.f_max - fc))
    t_ = tx.Transmitter(w, tx.TxConfig(0, 0, 50), A_in=1.0)
    for fs in (2.02 * fdev, 1.98 * fdev):
        t = np.arange(0, 0.02, 1 / fs)
        try:
            t_.complex_envelope(t, fc, fs=fs, strict=True)
            ok = True
        except ValueError:
            ok = False
        out.append(case(dict(fs=fs, fdev=fdev), ok, why="boolean: the envelope sampling guard of the transmitter accepts / refuses"))
    del tt
    return out


# ---- scope 2
def o_amp_gain():
    return [case(dict(G_db=g), tx.TxConfig(g).amplitude_gain, rtol=1e-14) for g in (-6.0, 0.0, 13.0, 40.0)]


def o_tx_signal():
    w = wf.make_waveform(SC_SAW)
    t = np.arange(0, 0.03, 1 / 200e3)
    return [case(dict(G_db=13.0, A_in=0.3, phi_gen=w.phase(t), theta=0.7), tx.Transmitter(w, tx.TxConfig(13.0, 0.7, 50.0), A_in=0.3).signal(t, fs=200e3), rtol=1e-14, atol=1e-14)]


def o_insertion_phase_advance():
    f, theta = 1000.0, 0.7
    w = wf.CWWaveform(f)
    t = np.arange(0, 0.01, 1 / 50e3)
    s_theta = tx.Transmitter(w, tx.TxConfig(0, theta, 50.0), A_in=1.0).signal(t, fs=50e3)
    s0 = tx.Transmitter(w, tx.TxConfig(0, 0.0, 50.0), A_in=1.0)
    return [case(dict(theta=theta, f=f), s_theta, rtol=0.0, atol=1e-12, post=lambda adv: s0.signal(t + adv, fs=50e3),
                 why="the CW signal with the insertion phase equals the unshifted signal advanced by theta/(2 pi f): rounding of cos at 1e2 rad")]


def o_power_in():
    w = wf.CWWaveform(1e3)
    return [case(dict(A_in=a, R=r), tx.Transmitter(w, tx.TxConfig(0, 0, r), A_in=a).P_in, rtol=1e-15) for a, r in ((0.3, 50.0), (1.0, 75.0))]


def o_power_out():
    w = wf.CWWaveform(1e3)
    return [case(dict(G_db=g, A_in=a, R=r), tx.Transmitter(w, tx.TxConfig(g, 0, r), A_in=a).P_t, rtol=1e-13) for g, a, r in ((13.0, 0.3, 50.0), (-3.0, 1.0, 75.0))]


def o_power_inst_max():
    w = wf.CWWaveform(1e3)
    t_ = tx.Transmitter(w, tx.TxConfig(13.0, 0, 50.0), A_in=0.3)
    return [case(dict(A_out=t_.A_out, R=50.0), t_.p_inst_max, rtol=1e-14)]


def o_dbm():
    return [case(dict(P=p), tx.watts_to_dbm(p), rtol=1e-14, atol=1e-13) for p in (1e-3, 0.0179, 1.4366)]


def o_power_rad():
    c_ = _chain(wf.CWWaveform(1e3), eta=0.8)
    b = c_.budget()
    return [case(dict(eta=b.efficiency, P_t=b.P_t), b.P_rad, rtol=1e-15)]


def o_gain_t_dbi():
    return [case(dict(D_dbi=d, eta=e), an.AntennaConfig(d, e).gain_dbi, rtol=1e-14, atol=1e-14) for d, e in ((20.0, 0.8), (3.0, 0.5), (0.0, 1.0))]


def o_eirp():
    b = _chain(wf.CWWaveform(1e3)).budget()
    return [case(dict(eta=b.efficiency, D_dbi=b.directivity_dbi, P_t=b.P_t), b.eirp, rtol=1e-13)]


def o_spectrum_ratio():
    w = wf.make_waveform(SC_SAW)
    fs = 40e3
    t = np.arange(0, 2 * SC_SAW.T_rep, 1 / fs)
    win = dw.make_window("hann", t.size)
    before = tx.Transmitter(w, tx.TxConfig(0, 0, 50.0), A_in=0.3).signal(t, fs=fs)
    after = tx.Transmitter(w, tx.TxConfig(13.0, 0, 50.0), A_in=0.3).signal(t, fs=fs)
    xb = np.asarray(dsp.amplitude_spectrum(before, fs, win).values)
    xa = np.asarray(dsp.amplitude_spectrum(after, fs, win).values)
    sel = xb > 1e-3 * xb.max()
    return [case(dict(G_db=13.0), xa[sel] / xb[sel], rtol=1e-11, why="bins above 1e-3 of the maximum: the FFT rounding (1e-16 relative to the maximum) is below 1e-13 relative there")]


def _dirs(n=40):
    az = RNG.uniform(-1.2, 1.2, n)
    el = RNG.uniform(-1.2, 1.2, n)
    return np.array([ap.direction_from_angles(a, e) for a, e in zip(az, el)])


def o_rect_pattern():
    lam, a, b = 0.1396, 0.44, 0.22
    u = _dirs()
    pat = ap.RectangularAperturePattern(a, b, lam)
    return [case(dict(a=a, b=b, lam=lam, uy=u[:, 1], uz=u[:, 2]), pat.power_pattern(u), rtol=1e-12, atol=1e-15)]


def o_circ_pattern():
    lam, d = 0.1396, 0.44
    u = _dirs()
    th = np.arccos(u[:, 0])
    keep = th > 0.05
    pat = ap.CircularAperturePattern(d, lam)
    return [case(dict(d=d, theta=th[keep], lam=lam), pat.power_pattern(u[keep]), rtol=1e-12, atol=1e-15)]


def o_rect_hpbw():
    lam = 0.1396
    out = []
    for a in (0.22, 0.44, 1.0):
        pat = ap.RectangularAperturePattern(a, 0.5, lam)
        out.append(case(dict(lam=lam, a=a), pat.beamwidth_3db("azimuth"), rtol=2e-6, why="DERIVED: the constant 0.442946 has 6 digits (true 0.4429465), relative 1.1e-6"))
    return out


def o_circ_hpbw():
    lam = 0.1396
    return [case(dict(lam=lam, d=d), ap.CircularAperturePattern(d, lam).beamwidth_3db("azimuth"), rtol=1e-7, why="DERIVED: 0.514497 has 6 digits (true 0.51449698), relative 3e-8")
            for d in (0.22, 0.44, 1.0)]


def o_rect_sidelobe():
    lam = 0.1396
    return [case({}, ap.RectangularAperturePattern(5 * lam, 5 * lam, lam).sidelobe_level_db("azimuth"), rtol=0.0, atol=1e-7,
                 why="DERIVED: stationary point, the 6-digit x_1 changes the level at second order (1e-12 dB); the engine's optimiser tolerance is 1e-12")]


def o_circ_sidelobe():
    lam = 0.1396
    return [case({}, ap.CircularAperturePattern(5 * lam, lam).sidelobe_level_db("azimuth"), rtol=0.0, atol=1e-7, why="DERIVED: as for the rectangular cut (v_1 = 5.135622)")]


def o_directivity_large_rect():
    lam = 0.1396
    out = []
    for k in (10, 14):
        a = k * lam
        pat = ap.RectangularAperturePattern(a, a, lam)
        out.append(case(dict(a=a, b=a, lam=lam), pat.directivity(), rtol=4e-3,
                        why="EMPIRICAL asymptote: lit_a measured 2.1e-3 at 10 lambda (4 pi A / lambda^2 is asymptotic); not a bound"))
    return out


def o_gain_toward():
    lam = 0.1396
    pat = ap.RectangularAperturePattern(0.44, 0.22, lam)
    model = ap.AntennaModel(pat, efficiency=0.7)
    u = _dirs(10)
    return [case(dict(eta=0.7, D_dbi=model.directivity_dbi, F=pat.power_pattern(u)), model.gain_toward(u), rtol=1e-13)]


def o_far_field():
    return [case(dict(d=d, lam=0.1396), rq.far_field_distance(d, 0.1396), rtol=1e-15) for d in (0.22, 1.0)]


def o_gamma_eff():
    lam = 0.1396
    txp, rxp = ap.RectangularAperturePattern(0.44, 0.22, lam), ap.CircularAperturePattern(0.3, lam)
    out = []
    for az, el, plf in ((0.1, 0.05, 0.5), (0.3, -0.2, 1.0)):
        u = ap.direction_from_angles(az, el)
        g = 0.7 * np.exp(0.9j)
        e = ap.effective_target_reflection(g, txp, rxp, u, plf)
        out.append(case(dict(gamma=g, ft=txp.power_pattern(u), fr=rxp.power_pattern(u), plf=plf), e.gamma_eff, rtol=1e-13))
    return out


def o_plf_linear():
    out = []
    for psi in (0.0, 0.3, 0.9, math.pi / 2):
        out.append(case(dict(psi=psi), pol.polarization_loss_factor(pol.PolarizationState.linear(0.0), pol.PolarizationState.linear(psi)), rtol=0.0, atol=1e-15))
    return out


def o_plf_link():
    # C2a: the 'states' model of the lab: polarization.monostatic_link(tx, rx, identity).plf (the engine) against |p_t^T a_r|^2 (the twin); exact relation, rounding of the
    # normalisation and of two complex products only (atol 1e-15 as for plf_linear)
    out = []
    states = (pol.PolarizationState.linear(0.0), pol.PolarizationState.linear(0.5), pol.PolarizationState.circular("RHC"), pol.PolarizationState.circular("LHC"))
    for a in states:
        for b in states:
            out.append(case(dict(p_t=a.jones, a_r=b.jones), pol.monostatic_link(a, b, pol.ScatteringMatrix.identity()).plf, rtol=0.0, atol=1e-15))
    return out


def o_line_loss():
    # C2a: P_t at the antenna terminals with a feed line of L dB = the budget of the EQUIVALENT amplifier G - L (accepted Stage 2 tx_chain, built directly here); the engine's route
    # 10^((G-L)/20) A, squared, / 2R differs from the twin 10^((G-L)/10) A^2 / 2R by at most ~10 roundings (two pow calls within 1 ulp, the products): rtol 1e-14 (DERIVED, 45 eps)
    out = []
    for g, l_db, a_in, r in ((13.0, 3.0, 0.3, 50.0), (20.0, 0.5, 1.0, 75.0), (6.0, 12.0, 0.05, 50.0)):
        b = _chain(wf.CWWaveform(1e3), g_db=g - l_db, A_in=a_in, R=r).budget()
        out.append(case(dict(G_db=g, L_db=l_db, A_in=a_in, R=r), b.P_t, rtol=1e-14, why="DERIVED: two pow calls and four products, < 10 roundings"))
    return out


# ---- scope 3
def o_round_trip_delay():
    return [case(dict(R=r, c=c), tg.round_trip_delay(r, c), rtol=1e-15) for r, c in ((1.5, C0), (3.0, 1000.0))]


def o_range_from_delay():
    return [case(dict(c=c, tau=t), tg.range_from_delay(t, c), rtol=1e-15) for c, t in ((C0, 1e-8), (1000.0, 3e-3))]


def o_delay_constant_velocity():
    out = []
    for r0, v, tref, c in ((1.5, 3.0, 0.5, C0), (10.0, -2.0, 0.0, C0), (5.0, 100.0, 0.1, 1000.0)):
        t = np.linspace(0.2, 3.0, 25)
        sol = mt.solve_retarded_time(mt.ConstantVelocityTrajectory(r0, v, tref), t, c)
        # the retarded-time solver (Newton on c (t - t_r) = R(t_r)) is a different algorithm from the closed form
        out.append(case(dict(R0=r0, v=v, t=t, tref=tref, c=c), sol.delay_s, rtol=1e-12, why="DERIVED: the solver's delay budget is 32 eps range_scale/(c - v_max) (motion_target), far below 1e-12 relative"))
    return out


def o_echo_cw_signal():
    f, R, g = 1000.0, 0.45, 0.6 * np.exp(0.8j)
    w = wf.CWWaveform(f)
    t_ = tx.Transmitter(w, tx.TxConfig(0, 0, 50.0), A_in=0.9)
    e = tg.Echo(t_, tg.PointTarget(R, g), c=1000.0)
    t = np.arange(0.01, 0.05, 1 / 50e3)
    return [case(dict(gamma=g, A=t_.A_out, f=f, t=t, tau=e.tau, phi0=0.4), e.signal(t, fs=50e3, phi0=0.4), rtol=0.0, atol=1e-12,
                 why="rounding of cos at 3e2 rad: 1e-14 relative to the amplitude, atol 1e-12 (DERIVED: eps |phi| = 7e-14)")]


def o_echo_frequency_ramp():
    w = wf.make_waveform(SC_SAW)
    t_ = tx.Transmitter(w, tx.TxConfig(0, 0, 50.0), A_in=1.0)
    e = tg.Echo(t_, tg.PointTarget(0.3, 1.0), c=1000.0)
    t = np.linspace(3e-3, 9e-3, 30)                    # t and t - tau (tau = 0.6 ms) on the first up-ramp
    return [case(dict(f0=SC_SAW.f0, B=SC_SAW.B, Tc=SC_SAW.Tc, t=t, tau=e.tau), e.inst_frequency(t), rtol=1e-13)]


def _bound_freq(S, tmax, fmax):
    return 8 * EPS * (fmax + S * tmax)


def o_offset_ramp():
    w = wf.make_waveform(SC_SAW)
    t_ = tx.Transmitter(w, tx.TxConfig(0, 0, 50.0), A_in=1.0)
    out = []
    for R in (0.15, 0.3):
        e = tg.Echo(t_, tg.PointTarget(R, 1.0), c=1000.0)
        t = np.linspace(3e-3, 9e-3, 30)
        out.append(case(dict(S=SC_SAW.slope, R=R, c=1000.0), -e.frequency_offset(t), rtol=0.0, atol=_bound_freq(SC_SAW.slope, 9e-3, 5000.0),
                        why="DERIVED: rounding of f(t) and f(t - tau) at 5 kHz and of S t' (8 eps (f_max + S t))"))
    return out


def o_doppler_first_order():
    out = []
    for v, f in ((3.0, 2.1475e9), (-3.0, 2.4e9), (1.0, 2.65e9)):
        beta = abs(v) / C0
        out.append(case(dict(v=v, lam=C0 / f), dr.doppler_exact(v, f, C0), rtol=beta / (1 - beta) * (1 + 1e-9),
                        why="DERIVED: exact = -2v/(c+v) f, first order = -2v/c f, relative difference |v|/(c+v) <= beta/(1-beta)"))
    return out


def o_doppler_exact():
    w = wf.make_waveform(LAB)
    t_ = tx.Transmitter(w, tx.TxConfig(0, 0, 50.0), A_in=1.0)
    out = []
    for v in (3.0, -5.0, 120.0):
        e = mv.MovingEcho(t_, mv.MovingPointTarget(1.5, v), c=C0)
        t = np.array([0.004, 0.011])
        n, x, _ = w.segment(t)
        f_tx = w.inst_frequency(x - e.delay(t))
        out.append(case(dict(v=v, c=C0, f_tx=f_tx), e.doppler_shift(t), rtol=1e-12, why="MovingEcho.doppler_shift = -(d tau/dt) f(t - tau), d tau/dt = 2v/(c+v) (Stage 3.3)"))
    return out


def o_beat_first_order():
    w = wf.make_waveform(LAB)
    out = []
    for v in (3.0, -4.0):
        R0 = 1.5
        cfg = s3.Stage3Config(w, tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0, (s3.TargetSpec(range_m=R0, velocity_mps=v),), c=C0)
        t = np.array([0.004, 0.011, 0.016])
        res = s3.simulate(cfg, t)
        f_inst = w.inst_frequency(t - res.delays_s[0])           # frequency transmitted when the echo left (the Doppler carrier)
        R_t = R0 + v * t
        beta = abs(v) / C0
        bound = 4 * beta * (abs(LAB.slope * 2 * R_t[0] / C0) + abs(2 * v * f_inst.max() / C0))
        out.append(case(dict(S=LAB.slope, R=R_t, c=C0, v=v, lam=C0 / f_inst), -res.frequency_offsets_hz[0], rtol=0.0, atol=bound,
                        why="DERIVED: the first-order sum differs from the exact offset by terms of relative size 2|v|/(c+v) in each part; bound 4 beta (|S tau| + |f_D|)"))
    return out


def _wrap_case(values, truth, **kw):
    return case(values, truth, period=2 * math.pi, **kw)


def o_phase_lag_cw():
    f = 2.1475e9
    w = wf.CWWaveform(f)
    t_ = tx.Transmitter(w, tx.TxConfig(0, 0, 50.0), A_in=1.0)
    out = []
    for R in (1.5, 1.5003, 7.123):
        e = tg.Echo(t_, tg.PointTarget(R, 1.0), c=C0)
        t = np.array([1e-3, 2e-3])
        phi_max = 2 * math.pi * f * 2e-3
        out.append(_wrap_case(dict(R=R, lam=C0 / f), e.phase_lag(t), rtol=0.0, atol=8 * EPS * phi_max * 2,
                              why="DERIVED: phase_lag is the difference of two absolute phases of size 2 pi f t = 2.7e7 rad: error <= 8 eps |phi| (twice)"))
    return out


def o_phase_lag_ramp():
    w = wf.make_waveform(LAB)
    out = []
    for R in (1.5, 8.0):
        cfg = s3.Stage3Config(w, tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0, (s3.TargetSpec(range_m=R),), c=C0)
        t = np.array([0.004, 0.011, 0.016])
        res = s3.simulate(cfg, t)
        tau = res.delays_s[0]
        f_t = w.inst_frequency(t)
        bound = 16 * EPS * 2 * math.pi * w.f_max * (w.T_rep + tau.max()) + 2 * math.pi * w.f_max * 8 * EPS * tau.max()
        out.append(_wrap_case(dict(f_t=f_t, tau=tau, S=LAB.slope), res.phase_lags_rad[0], rtol=0.0, atol=bound,
                              why="DERIVED: motion_scene bound 16 eps 2 pi f_max (T_rep + tau) for the repetition-local arithmetic plus the rounding of tau"))
    return out


def _radar_eq(R, eirp_chain=None, gamma=0.7 * np.exp(0.9j), sigma_ref=2.0, c=C0):
    chain = eirp_chain or _chain(wf.make_waveform(LAB))
    return rq.RadarEquation(chain, tg.PointTarget(R, gamma), sigma_ref, c), chain


def o_power_density_target():
    out = []
    for R in (1.5, 10.0, 123.0):
        eq, chain = _radar_eq(R)
        out.append(case(dict(eirp=chain.budget().eirp, R=R), eq.power_density_at_target, rtol=1e-13))
    return out


def o_rcs():
    out = []
    for g, s in ((0.7 * np.exp(0.9j), 2.0), (0.3, 5.0), (1.0, 1.0)):
        out.append(case(dict(gamma=g, sigma_ref=s), rq.rcs_from_reflection(s, g), rtol=1e-14))
    return out


def o_power_density_radar():
    out = []
    for R in (1.5, 10.0, 123.0):
        eq, chain = _radar_eq(R)
        out.append(case(dict(eirp=chain.budget().eirp, sigma=eq.rcs, R=R), eq.power_density_at_radar, rtol=1e-13))
    return out


def o_wave_amplitude():
    out = []
    for R in (1.5, 10.0):
        eq, _ = _radar_eq(R)
        out.append(case(dict(Q=eq.power_density_at_radar), eq.wave_amplitude_at_radar, rtol=1e-14))
        out.append(case(dict(Q=eq.power_density_at_target), eq.wave_amplitude_at_target, rtol=1e-14))
    return out


def o_spreading_db():
    out = []
    for R0, R in ((1.5, 3.0), (2.0, 20.0), (5.0, 3.0)):
        qb0 = _radar_eq(R0)[0].power_density_at_radar
        qb = _radar_eq(R)[0].power_density_at_radar
        out.append(case(dict(R=R, R0=R0), 10 * math.log10(qb0 / qb), rtol=1e-12, atol=1e-12))
    return out


def o_spreading_absolute():
    # C2a: the two-way free-space spreading factor (4 pi R^2)^2 is EIRP sigma / Q_b of the engine's range equation (the derived row of scope 3); exact relation up to a few roundings in
    # the products (radar_equation: Q_t = EIRP / (4 pi R^2), P_b = sigma Q_t, Q_b = P_b / (4 pi R^2)) and log10: |delta| < 8 eps relative before the log, hence < 4e-15 dB (rtol / atol 1e-12)
    out = []
    for R in (1.5, 3.0, 20.0):
        eq, _ = _radar_eq(R)
        out.append(case(dict(R=R), 10 * math.log10(eq.eirp * eq.rcs / eq.power_density_at_radar), rtol=1e-12, atol=1e-12))
    return out


def o_coherent_power():
    w = wf.make_waveform(LAB)
    cfg = s3.Stage3Config(w, tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), 0.3,
                          (s3.TargetSpec(range_m=1.5, reflection=0.7 * np.exp(0.9j)), s3.TargetSpec(range_m=1.62, reflection=0.5, rcs_ref_m2=2.0)), c=C0)
    t = np.array([0.006, 0.013])
    res = s3.simulate(cfg, t)
    out = []
    for k in range(t.size):
        out.append(case(dict(a=res.amplitudes[:, k], L=res.phase_lags_rad[:, k]), res.coherent_power_density[k], rtol=1e-12))
    return out


def o_repetition_range():
    out = []
    for w, c in ((wf.make_waveform(LAB), C0), (wf.make_waveform(SC_TRI), 1000.0), (wf.example_sfcw_scaled(), 1000.0)):
        out.append(case(dict(c=c, T_rep=w.T_rep), tg.repetition_range_period(w, c), rtol=1e-15))
    return out


ORACLES = {k[2:]: v for k, v in globals().items() if k.startswith("o_") and callable(v)}


def _compare(eq, c):
    val = T.evaluate_equation(eq, c["values"])
    if c["post"] is not None:
        val = c["post"](val)
    truth = c["truth"]
    if isinstance(truth, (bool, np.bool_)):
        assert bool(val) == bool(truth), (eq.key, val, truth)
        return 0.0
    val, truth = np.asarray(val), np.asarray(truth)
    diff = val - truth
    if c["period"]:
        diff = (diff + c["period"] / 2) % c["period"] - c["period"] / 2
    err = np.abs(diff)
    lim = c["atol"] + c["rtol"] * np.abs(truth)
    assert np.all(err <= lim), f"{eq.key}: max |err| {np.max(err):.3e} > limit {np.max(lim):.3e} ({c['why']})"
    return float(np.max(err / np.where(lim > 0, lim, 1.0)))


def test_every_relation_equation_has_an_oracle_and_every_definition_none():
    relation = {k for k, e in ALL_EQ.items() if e.status == "RELATION"}
    definition = {k for k, e in ALL_EQ.items() if e.status == "DEFINITION"}
    assert definition == DEFINITIONS
    assert set(ORACLES) == relation, (sorted(relation - set(ORACLES)), sorted(set(ORACLES) - relation))
    assert len(ALL_EQ) == sum(len(s.equations) for s in T.SCOPE_TEXTS.values())             # keys are unique across the three scopes
    assert len(relation) >= 45


@pytest.mark.parametrize("key", sorted(ORACLES))
def test_equation_agrees_with_fmcwsim(key):
    eq = ALL_EQ[key]
    cases = ORACLES[key]()
    assert cases
    for c in cases:
        assert c["why"]
        assert set(c["values"]) >= set(eq.variables), (key, set(eq.variables) - set(c["values"]))
        _compare(eq, c)


def test_the_twin_expression_is_the_same_relation_as_the_latex_for_the_gain_and_wavelength_pairs():
    # a spot check that the displayed relation and the twin agree on a hand calculation (exact fractions): 13 dB -> g = 10^(13/20)
    from fractions import Fraction
    g = 10 ** (Fraction(13, 20))
    assert float(g) == pytest.approx(T.evaluate_equation(ALL_EQ["amp_gain"], {"G_db": 13.0}), rel=1e-14)
    assert T.evaluate_equation(ALL_EQ["wavelength"], {"c": 3.0e8, "f": 1.0e9}) == pytest.approx(0.3, rel=1e-15)
    assert T.evaluate_equation(ALL_EQ["round_trip_delay"], {"R": 150.0, "c": 3.0e8}) == pytest.approx(1.0e-6, rel=1e-15)


def test_rf_envelope_power_tolerance_is_measured_not_assumed():
    """The EMPIRICAL tolerance of the power relation: the measured relative difference is recorded here so that a regression of the E1 relation cannot hide inside it."""
    c = ORACLES["rf_vs_envelope_power"]()[0]
    val = T.evaluate_equation(ALL_EQ["rf_vs_envelope_power"], c["values"])
    rel = abs(val - c["truth"]) / c["truth"]
    assert 0.0 < rel < 1e-3
    assert rel == pytest.approx(2.6e-4, rel=0.2)
    # the DERIVED upper bound of the mean of cos(2 phi) over the (rectangular) window: M segments of the law, each with f_lo >= f_0
    W = 800 / 40e3
    assert rel < 4 / (2 * math.pi * SC_SAW.f0 * W)
