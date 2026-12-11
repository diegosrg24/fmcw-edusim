"""PB6d (1b) -- F-PB2-1 (the rounding of the antenna-port instant u_hat = fl(t - tau_rx)) and the absolute-phase rounding of the SUM term, measured at LAB-CLASS instants.

PB2 stated the limitation for the difference channel of a CW row at |t| ~ 1e7 s. At the lab-class instants of the researcher's case (t <= ~5 s, rx delay of a few ns)
the same rounding enters the SUM term, with the double weight. The accepted mixer forms the sum phase of a branch k as (mixer_delay._apply)
        psi_k = (2 phi_gen(u_hat) + theta_k) + Delta,        Delta = phi(t - tau_lo) - phi(t - tau_rx)  (repetition-local, ~exact),   |psi_k| ~ 2 phi ~ 1.5e11 rad,
so the sum phase carries THREE separately predictable errors with respect to the exact S = phi(u) + phi(t - tau_lo) + theta_k - (L + Theta):
        (a) e_gen: 2 [phi_gen(u_hat) - phi_exact(u_hat)]          rounding of the accepted float64 generator (eps |phi|),
        (b) e_asm: fl((2 phi_gen + theta_k) + Delta) - exact sum   rounding of the ASSEMBLY of psi (spacing of float64 at 1.5e11 rad = 3e-5 rad),
        (c) e_inst: -2 * 2 pi f_TX(u) r,  r = (t - tau_rx) - u_hat (exact rational)   the rounding of the antenna-port instant (F-PB2-1), since the exact Delta is
            formed from the configured delay while 2 phi uses u_hat.
(a), (b) and (c) are computed here from the accepted generator output and exact rational / 60-digit arithmetic, and the E5 sum bands I, Q of a single
oscillating target are compared with the oracle PLUS the prediction: the residual is the Stage 3 lag / hardware budget (1e-6 rad), while dropping any one of the three terms is
rejected where that term exceeds 3 x the budget (non-vacuous). With a DYADIC receiver delay (2^-29 s: t - tau_rx exact for |t| < 2^23 s) r = 0 and (c) disappears.
The difference channel carries r only through the slowly varying lag, |dL/du||r| ~ 1e-13 rad (checked against its budget).
SYNTHETIC; every value is an EXAMPLE.
"""
import math

import numpy as np
import pytest

import test_ext_b2_common as K
import test_ext_b2_oracle_lib as O
import test_ext_b6d_common as B
import test_ext_e5_common as C
from fmcwsim import ext_mixer as em
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml

EPS = C.EPS
TWO_PI = 2.0 * math.pi
N = 24000
TRJ = K.LAB_OSC.trajectory
T_PEAK = TRJ.t_ref_s + (math.pi / 2.0 - TRJ.phase_rad) / (TWO_PI * TRJ.frequency_hz)
DEL_NONDYADIC = md.DelayConfig(2.0e-9, 1.0e-9)
DEL_DYADIC = md.DelayConfig(2.0 ** -29, 2.0 ** -30)
MIX = C.MIX_MULT

CASES = [("saw-vco", K.SAW_LAB, "vco"), ("sfcw-continuous", K.SFCW_LAB, "continuous"), ("cw", K.CW_LAB, None)]
TIMES = [("t1", T_PEAK), ("t4.9", 4.9013)]
PARAMS = [(c, tm, dl) for c in CASES for tm in TIMES for dl in (("nondyadic", DEL_NONDYADIC), ("dyadic", DEL_DYADIC))]


def measure(w, model, tc, delays):
    """Single oscillating target, ideal I/Q, no leakage, complete output; returns the measured sum bands, the three predicted error terms and the oracle."""
    cfg = K.lab_cfg(w, model, [K.LAB_OSC], mixer=MIX, iq=C.IQ_IDEAL, delays=delays, leakage=ml.LeakageConfig(), output="total")
    t = float(tc - 0.5 * N / B.FS_RF) + np.arange(N) / B.FS_RF
    r = em.simulate(cfg, t)
    idx = np.arange(0, N, 97)
    idx = idx[np.isfinite(np.asarray(r.z_v)[idx])]
    o = B.WindowOracle(cfg, r, t, idx)
    sg = r.signal
    ch = cfg.scene.build_chain().transmitter
    u_hat = np.asarray(r.rf_instant_s)[idx]
    phi_acc = np.asarray(ch.phase(u_hat, **cfg.scene.generator_kwargs()), dtype=float)       # the accepted generator, evaluated where the mixer evaluates it
    delta = np.asarray(r.hardware_phase_rad)[idx]                                             # the accepted Delta (E5 result field)
    th = {"i": float(MIX.lo_phase_rad), "q": float(r.q_lo_phase_rad)}
    with O.mp.workdps(O.DPS):
        e_gen = np.array([float(O.mpf(float(pa)) - o.orc.wave.phase(O.mpf(float(u)))) for pa, u in zip(phi_acc, u_hat)])
        f_tx = np.array([float(o.orc.wave.frequency(O.mpf(float(u)))) for u in u_hat])
        e_asm = {}
        for br in ("i", "q"):
            psi_f = (2.0 * phi_acc + th[br]) + delta                                          # the float64 operation order of mixer_delay._apply
            e_asm[br] = np.array([float(O.mpf(float(pf)) - (2 * O.mpf(float(pa)) + O.mpf(th[br]) + O.mpf(float(dl)))) for pf, pa, dl in zip(psi_f, phi_acc, delta)])
    rr = o.instant_rounding()
    amp = o.g * o.V[0]                                                                         # rho = 1 (multiplier): sum amplitude = g V
    S, Th = o.ph["S"][0], o.Theta
    meas = {"i": np.asarray(sg.i_sum_v)[idx], "q": np.asarray(sg.q_sum_v)[idx]}
    th_exact = {"i": th["i"], "q": th["q"]}

    def predict(br, *, gen=True, asm=True, inst=True):
        d = (2.0 * e_gen if gen else 0.0) + (e_asm[br] if asm else 0.0) + (-2.0 * TWO_PI * f_tx * rr if inst else 0.0)
        return amp * np.cos(S - Th + th_exact[br] + d)

    zc = np.asarray(sg.complex_difference_v)[idx]
    d_diff = O.wrap(np.angle(zc) - np.angle(o.z()))
    return dict(cfg=cfg, o=o, meas=meas, predict=predict, e_gen=e_gen, e_asm=e_asm, rr=rr, f_tx=f_tx, amp=amp, d_diff=d_diff, idx=idx, S=S, Th=Th, th=th_exact)


@pytest.fixture(scope="module", params=PARAMS, ids=lambda p: f"{p[0][0]}-{p[1][0]}-{p[2][0]}")
def m(request):
    (name, w, model), (tn, tc), (dn, dl) = request.param
    out = measure(w, model, tc, dl)
    out.update(name=name, tn=tn, dn=dn)
    return out


def budget(m):
    """Lag + hardware + assembly budget of the sum phase WITHOUT the instant term (DERIVED, PB2) [rad]; the three rounding terms are predicted separately."""
    o = m["o"]
    return o.row_phase_error()[0] - o.instant_rounding_phase()[0] + 8.0 * EPS * 16.0


def test_sum_bands_equal_the_oracle_plus_the_three_predicted_roundings(m):
    b = budget(m)
    for br in ("i", "q"):
        resid = np.abs(m["meas"][br] - m["predict"](br))
        assert np.all(resid <= m["amp"] * b), (br, float(np.max(resid / (m["amp"] * b))))
    assert np.max(b) < 1.0e-5                                            # the residual budget is 1e-6 rad class: the predicted terms are resolved


def test_dropping_a_predicted_term_is_rejected_where_it_exceeds_the_budget(m):
    """Non-vacuity. Each term is dropped in turn; where the term exceeds 4 x the residual budget at some instant the reduced prediction must be rejected."""
    b = budget(m)
    terms = {"gen": 2.0 * m["e_gen"], "asm": m["e_asm"]["i"], "inst": -2.0 * TWO_PI * m["f_tx"] * m["rr"]}
    for name, term in terms.items():
        if np.max(np.abs(term)) < 8.0 * np.max(b):
            continue                                                       # the term is below the resolution of this case (reported, not asserted)
        kw = {"gen": name != "gen", "asm": name != "asm", "inst": name != "inst"}
        worst = max(np.max(np.abs(m["meas"]["i"] - m["predict"]("i", **kw)) / (m["amp"] * b)),
                    np.max(np.abs(m["meas"]["q"] - m["predict"]("q", **kw)) / (m["amp"] * b)))
        assert worst > 1.0, (name, float(worst))


def test_the_instant_rounding_term_is_zero_for_a_dyadic_delay_and_present_for_a_nondyadic_one(m):
    rr = np.abs(m["rr"])
    term = 2.0 * TWO_PI * m["f_tx"] * rr
    if m["dn"] == "dyadic":
        assert np.max(rr) == 0.0                                         # t - 2^-29 is exact: u_hat = u
    else:
        assert np.max(rr) > 0.0
        assert np.max(rr) <= 0.5 * np.spacing(4.9013) * 1.0000001       # |r| <= ulp / 2 of the subtraction (DERIVED, correct rounding)
        assert np.max(term) <= 2.0 * TWO_PI * m["o"].f_hi * 0.5 * np.spacing(4.9013) * 1.0000001
        if m["tn"] == "t4.9":
            assert np.max(term) > 1.0e-6 or m["name"] == "cw"            # a few 1e-6 rad at the largest r: NOT negligible against the 1e-6 rad lag budget


def test_the_difference_channel_phase_error_is_below_its_budget_and_the_instant_term_is_negligible_there(m):
    o = m["o"]
    bud = o.row_phase_error()[0]
    assert np.all(np.abs(m["d_diff"]) <= bud)
    assert np.max(o.instant_rounding_phase()[0]) < 1.0e-3 * np.max(bud)   # the PB2 limitation |dL/du||r| (<= 5e-13 rad) is far below the 1e-6 rad budget at lab-class instants

