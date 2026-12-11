"""PB6d (2) -- the AMPLITUDE of the swept-carrier oscillating echo against a CLOSED-FORM oracle of the declared amplitude model.

PB2-D1 used the accepted Stage 4 amplitudes as DATA. Here the amplitude is re-derived from the configuration numbers (`test_ext_b6d_common.AmpOracle`):
    a_i(t) = sqrt(2 Q_b,i),  Q_b,i = sigma_i EIRP / (4 pi R_r,i^2)^2                                     (radar equation at the RANGE OF REFLECTION, a ~ R_r^-2)
    V_i(t) = sqrt(2 R_M G_chain q_m q_p A_e0(f_e,i) sigma_i EIRP) / (4 pi R_r,i^2) = C f_e,i^-p R_r,i^-2     (p = 1 'constant_gain': A_e0 = (c/f)^2 G_r / 4 pi;
                                                                                                           p = 0 'constant_aperture': A_e0 = (c/f_ref)^2 G_r / 4 pi)
with the kinematics from the 60-digit PB2 oracle: R_r = c (t - t_r) (retarded root of c (t - t_r) = R(t_r)) and f_e = kappa f_TX(t_tx), kappa = (c - v)/(c + v) the
exact Doppler factor (the Stage 3 definition f_e = (1 - d tau / dt) f(t - tau)). The chain is the accepted receive chain at the declared reference impedances.

What each statement is. EXACT relation: the closed form above for the DECLARED model. MODEL approximation: the radar equation at the range of reflection, ZEROTH order in v/c
(the 2|v|/c amplitude modulation of a mm-scale vibration is < 1e-10 and is not modelled; at beta = 0.2 the model still defines a = a(R_r) exactly and the test checks
exactly that). NUMERICAL DISCRETIZATION: the rounding of the accepted formulation.

Tolerance (DERIVED, relative, per instant): rel = c dtau / R_r + p (dfe + S |r|) / (f_e - dfe) / (1 - beta_max) + 32 eps, with
  c dtau / R_r   the propagation of the E3b delay bound (exposed `delay_error_bound_s`) through R_r = c tau / 2 and V ~ R_r^-2 (2 dR / R = c dtau / R),
  dfe = S (64 eps max(|u|, T_rep + tau) + dtau) + 16 eps f_max   the rounding of the echo frequency f_e = f_TX - offset (the Stage 4.1 structure, receiver.port_quantities;
                   re-derived: the offset is formed from f(t) - f(t - tau) with the local-time rounding eps |t|, the delay error dtau and 16 eps f_max for the final differences),
  S |r| / f_e    the rounding of the antenna-port instant u_hat (the frequency changes by S r),
  1 / (1 - beta_max) the amplification of the relative error of kappa = (c - v)/(c + v) at the peak speed (Stage 4.1 was DERIVED for constant velocity; PB2 / E3b found it violated
                   only at beta = 0.93),
  32 eps         ~ 20 correctly rounded products, quotients and square roots of the formation of V from the configuration (eps / 2 each, margin x 3).
The tolerance is non-vacuous: it is < 1e-9 (relative), while the swept-carrier dependence is 4 - 10 % (p = 1) and the R_r^-2 law modulates a 3 mm / 1.5 m oscillation by 0.8 %.
Controls (rejected by > 100 x tolerance): the opposite frequency law, the transmitted instead of the echo frequency (scaled scene), an R^-1 law, the range at the reception
instant instead of the range of reflection (scaled scene, beta = 0.2).
"""
import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import test_ext_b2_common as K
import test_ext_b2_oracle_lib as O
import test_ext_b2_scaled as SC
import test_ext_b6d_common as B
import test_ext_e5_common as C
from fmcwsim import ext_mixer as em
from fmcwsim import rx_chain as rc
from fmcwsim import waveform as wf

EPS = C.EPS
TWO_PI = 2.0 * math.pi
CHAIN_RO = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage("matching", 0.8, r_out_ohm=75.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=0.4)))
SPECS_LAB = K.LAB_HET
IQ = C.IQ_IDEAL


def make_cfg(w, model, specs, *, law="constant_gain", qm=1.0, qp=1.0, chain=C.EX_CHAIN, scaled=False, mixer=C.MIX_MULT):
    f_ref = 3000.0 if scaled else float(w.f_min) + 0.5 * float(w.bandwidth)
    ant = C.rx_ant(f_ref=f_ref, law=law, mismatch=qm, polarization=qp)
    return C.cfgx(w, specs, model, mixer=mixer, iq=IQ, antenna=ant, chain=chain, scene_kw={"c": K.C_SC} if scaled else None)


# (id, waveform, model, law, q_m, q_p, chain, specs, scaled)
CASES = [
    ("saw-vco-gain", K.SAW_LAB, "vco", "constant_gain", 1.0, 1.0, C.EX_CHAIN, SPECS_LAB, False),
    ("saw-vco-aperture-qm-qp", K.SAW_LAB, "vco", "constant_aperture", 0.8, 0.9, C.EX_CHAIN, SPECS_LAB, False),
    ("sawidle-reset-gain-qm", K.SAW_IDLE, "reset", "constant_gain", 0.7, 1.0, CHAIN_RO, SPECS_LAB, False),
    ("tri-vco-gain-qp", K.TRI_LAB, "vco", "constant_gain", 1.0, 0.6, C.EX_CHAIN, SPECS_LAB, False),
    ("tri-reset-aperture", K.TRI_LAB, "reset", "constant_aperture", 1.0, 1.0, CHAIN_RO, SPECS_LAB, False),
    ("sfcw-continuous-gain", K.SFCW_LAB, "continuous", "constant_gain", 0.9, 0.8, C.EX_CHAIN, SPECS_LAB, False),
    ("sfcw-coherent-aperture", K.SFCW_LAB, "coherent", "constant_aperture", 1.0, 1.0, C.EX_CHAIN, SPECS_LAB, False),
    ("sfcw-reset-gain-osc-only", K.SFCW_LAB, "reset", "constant_gain", 1.0, 1.0, CHAIN_RO, [K.LAB_OSC], False),
    ("cw-gain", K.CW_LAB, None, "constant_gain", 0.9, 1.0, C.EX_CHAIN, SPECS_LAB, False),
    ("saw-scaled-beta0.2-gain", K.SAW_SC, "vco", "constant_gain", 0.8, 0.9, C.EX_CHAIN, SC.SPECS_EXT, True),
    ("tri-scaled-beta0.2-gain", K.TRI_SC, "vco", "constant_gain", 1.0, 1.0, C.EX_CHAIN, SC.SPECS_EXT, True),
    ("sfcw-scaled-beta0.2-aperture", K.SFCW_SC, "continuous", "constant_aperture", 1.0, 1.0, C.EX_CHAIN, SC.SPECS_EXT, True),
    ("saw-scaled-beta0.025-gain-het", K.SAW_SC, "vco", "constant_gain", 1.0, 1.0, C.EX_CHAIN, SC.SPECS_MOD, True),
]
IDS = [c[0] for c in CASES]


class Run:
    pass


@pytest.fixture(scope="module", params=CASES, ids=IDS)
def run(request):
    name, w, model, law, qm, qp, chain, specs, scaled = request.param
    cfg = make_cfg(w, model, specs, law=law, qm=qm, qp=qp, chain=chain, scaled=scaled)
    t = SC.grid(1024) if scaled else K.lab_instants(160, cfg=cfg, seed=3)
    r = em.simulate(cfg, t)
    o = O.SceneOracle(cfg.scene)
    ph = o.phases(t, cfg.delays.rx_delay_s, cfg.delays.lo_delay_s)
    k = Run()
    k.name, k.cfg, k.t, k.r, k.o, k.ph, k.amp, k.scaled, k.model = name, cfg, t, r, o, ph, B.AmpOracle(cfg), scaled, model
    k.V = k.amp.V(ph["R_r"], ph["f_echo"])
    return k


def slope_of(w):
    return abs(float(w.cfg.B / w.cfg.Tc)) if isinstance(w, wf.LinearFMWaveform) else 0.0


def rel_tolerance(k):
    """(N, n) DERIVED relative tolerance of the per-target amplitude (module docstring)."""
    o, ph, r = k.o, k.ph, k.r
    c, w = o.c, o.wave
    S = slope_of(k.cfg.scene.waveform)
    dtau = np.asarray(r.delay_error_bound_s, dtype=float)
    u = np.abs(k.t - k.cfg.delays.rx_delay_s)
    t_rep = float(w.T_rep) if math.isfinite(float(w.T_rep)) else 0.0
    D = EPS * np.maximum(u[None, :], t_rep + ph["tau"])
    dfe = S * (64.0 * D + dtau) + 16.0 * EPS * w.f_max
    rr = np.abs(np.array([float(Fr(float(tk)) - Fr(k.cfg.delays.rx_delay_s) - Fr(float(tk - k.cfg.delays.rx_delay_s))) for tk in k.t]))      # exact rounding r of u_hat = fl(t - tau_rx)
    beta = np.array([0.0 if td.kind != "osc" else TWO_PI * float(td.fm) * float(td.xr) / c for td in o.targets])
    beta = np.maximum(beta, np.array([0.0 if td.kind != "cv" else abs(float(td.v)) / c for td in o.targets]))
    rel_R = c * dtau / ph["R_r"]
    rel_f = k.amp.p * (dfe + S * rr) / (ph["f_echo"] - dfe) / (1.0 - beta[:, None])
    return rel_R + rel_f + 32.0 * EPS


# ------------------------------------------------------------------------------------------------------ closed form vs the record
def test_the_stage4_amplitude_of_every_target_equals_the_closed_form(run):
    """V_i(t) of the accepted chain output (all waveforms, both antenna laws, q_m, q_p, chain impedances) equals C f_e^-p R_r^-2 to the derived tolerance."""
    k = run
    got = np.asarray(k.r.stage4.chain_result.target_output_voltage_peak_v, dtype=float)
    assert not np.any(k.r.uncertain) and np.all(np.isfinite(got))
    rel = np.abs(got / k.V - 1.0)
    tol = rel_tolerance(k)
    assert np.all(rel <= tol), (k.name, float(np.max(rel / tol)), float(np.max(rel)))
    assert np.max(tol) < 1.0e-9                                        # non-vacuous (see the module docstring)
    assert np.max(rel) < 1.0e-11                                       # EMPIRICAL record: observed worst relative deviation (few eps)


def test_the_stage3_wave_amplitude_equals_the_radar_equation_at_the_range_of_reflection(run):
    """a_i(t) = sqrt(2 sigma EIRP) / (4 pi R_r^2) (frequency independent): the accepted Stage 3 amplitude; its tolerance is the E3b delay bound."""
    k = run
    a = np.asarray(k.r.stage4.stage3.amplitudes, dtype=float)
    ref = k.amp.a_wave(k.ph["R_r"])
    rel = np.abs(a / ref - 1.0)
    tol = k.o.c * np.asarray(k.r.delay_error_bound_s, dtype=float) / k.ph["R_r"] + 16.0 * EPS
    assert np.all(rel <= tol), (k.name, float(np.max(rel / tol)))
    # the EIRP behind it: eta D P_t from the configuration numbers equals the accepted Stage 2 budget
    assert k.amp.eirp == pytest.approx(float(k.r.stage4.stage3.eirp_w), rel=8 * EPS)


def test_the_amplitude_follows_the_swept_carrier_frequency_dependence_of_the_declared_law(run):
    """Across a ramp / the steps the oracle amplitude changes by the antenna law (p = 1: ~ 1 / f_e); the record follows it and the OPPOSITE law is rejected by > 100 x tolerance
    (CW has one frequency, nothing to discriminate: asserted equal to the f_ref value instead)."""
    k = run
    got = np.asarray(k.r.stage4.chain_result.target_output_voltage_peak_v, dtype=float)
    tol = rel_tolerance(k)
    other = k.amp.V(k.ph["R_r"], k.ph["f_echo"], p=1 - k.amp.p)
    if k.model is None:
        assert np.max(np.abs(other / k.V - 1.0)) < 1.0e-3 or k.scaled                   # CW: the carrier is at f_ref (lab) -> both laws coincide
        return
    spread = np.abs(other / k.V - 1.0)
    assert np.max(spread) > 1.0e-3                                                       # the carrier dependence is resolved by the sample set
    sel = spread > 1.0e-3
    assert np.all(np.abs(got / other - 1.0)[sel] > 100.0 * tol[sel]), (k.name, float(np.min((np.abs(got / other - 1.0) / tol)[sel])))


def test_the_amplitude_is_the_inverse_square_of_the_range_of_reflection_not_another_power(run):
    k = run
    got = np.asarray(k.r.stage4.chain_result.target_output_voltage_peak_v, dtype=float)
    tol = rel_tolerance(k)
    osc = list(k.r.oscillating_indices)
    R_rel = np.abs(k.ph["R_r"][osc] / np.mean(k.ph["R_r"][osc], axis=1, keepdims=True) - 1.0)          # relative range excursion of the oscillating rows
    assert np.max(R_rel) > 1.0e-3                                                       # lab: 0.2 % (3 mm) .. 0.7 % (1 cm of 1.5 / 2.6 m); scaled: 7 % .. 2.3 %
    # a different power is not distinguishable by a constant factor: the ratio record / (f_e^-p R_r^-n) must be CONSTANT over the instants for the right n only
    spread = lambda x: float((np.max(x) - np.min(x)) / np.mean(x))
    for j in osc:
        fp = k.ph["f_echo"][j] ** (-float(k.amp.p))
        ok2 = spread(got[j] / (fp * k.ph["R_r"][j] ** -2.0))
        bad1 = spread(got[j] / (fp * k.ph["R_r"][j] ** -1.0))
        bad3 = spread(got[j] / (fp * k.ph["R_r"][j] ** -3.0))
        assert ok2 <= 2.0 * np.max(tol[j]), (k.name, j, ok2, float(np.max(tol[j])))
        assert bad1 > 100.0 * np.max(tol[j]) and bad3 > 100.0 * np.max(tol[j]), (k.name, j, bad1, bad3)

# ------------------------------------------------------------------------------------------------------ the mixer output carries V (record level)
def test_the_per_target_mixer_output_magnitude_is_the_conversion_gain_times_the_closed_form_amplitude(run):
    """Ideal I/Q (no imbalance, no delay, no leakage): |z_i| = g V_i. The magnitude of the E5 per-target complex rows against g x closed form: the amplitude is verified at the
    mixer output, not only at the Stage 4 port. g = k_m A_LO / 2 from the configuration."""
    k = run
    g = C.MIX_MULT.k_m_per_v * C.MIX_MULT.lo_amplitude_v / 2.0
    zi = np.abs(np.asarray(k.r.target_complex_difference_v))
    rel = np.abs(zi / (g * k.V) - 1.0)
    tol = rel_tolerance(k) + 16.0 * EPS
    assert np.all(rel <= tol), (k.name, float(np.max(rel / tol)))


# ------------------------------------------------------------------------------------------------------ scaled controls (Doppler in f_e, retarded R_r)
SCALED = [c for c in CASES if c[-1]]


@pytest.mark.parametrize("case", [c for c in SCALED if "beta0.2" in c[0] and "gain" in c[0]], ids=lambda c: c[0])
def test_scaled_beta_0_2_rejects_the_transmitted_frequency_and_the_reception_instant_range(case):
    """beta = 0.2: the echo frequency is kappa f_TX with kappa = 0.67 at the receding peak (1.5 at the approaching one): the amplitude of a 'constant_gain' antenna uses the ECHO
    frequency (Doppler included): the transmitted-frequency law is rejected by > 100 x tolerance; and the range of REFLECTION (retarded root) differs from the reception-instant
    range R(t) by up to 0.2 x R(t): the quasi-static range is rejected by > 100 x tolerance too."""
    name, w, model, law, qm, qp, chain, specs, scaled = case
    cfg = make_cfg(w, model, specs, law=law, qm=qm, qp=qp, chain=chain, scaled=True)
    t = SC.grid(1024)
    r = em.simulate(cfg, t)
    o = O.SceneOracle(cfg.scene)
    ph = o.phases(t, cfg.delays.rx_delay_s, cfg.delays.lo_delay_s)
    qs = O.SceneOracle(cfg.scene, quasi_static=True).phases(t, cfg.delays.rx_delay_s, cfg.delays.lo_delay_s)
    amp = B.AmpOracle(cfg)
    got = np.asarray(r.stage4.chain_result.target_output_voltage_peak_v, dtype=float)
    k = Run()
    k.o, k.ph, k.r, k.t, k.cfg, k.amp = o, ph, r, t, cfg, amp
    tol = rel_tolerance(k)
    osc = list(r.oscillating_indices)
    assert np.all(np.abs(got / amp.V(ph["R_r"], ph["f_echo"]) - 1.0) <= tol)
    f_tx = ph["f_tx"]
    wrong_f = amp.V(ph["R_r"], f_tx)
    assert np.max(np.abs(got / wrong_f - 1.0)[osc]) > 100.0 * np.max(tol[osc])
    wrong_R = amp.V(qs["R_r"], qs["f_echo"])
    assert np.max(np.abs(got / wrong_R - 1.0)[osc]) > 100.0 * np.max(tol[osc])


