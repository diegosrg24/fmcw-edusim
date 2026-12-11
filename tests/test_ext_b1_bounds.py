"""PB1 -- the DERIVED declared inputs of an oscillating echo on a swept / stepped carrier (fmcwsim/ext_if_swept.py) against the exact model.

Oracles (tests/test_ext_b1_common.py, independent of ext_if / ext_if_swept / ext_mixer): the exact retarded-time beat input, brute-force suprema
of the exact instantaneous frequency / its derivative / the amplitude rates, the transition intervals from forward roots solved there, and
mpmath at 50 digits for the closed forms. Every tolerance is DERIVED (written next to the assertion) or labelled EMPIRICAL.
"""
import math

import mpmath as mp
import numpy as np
import pytest

import test_ext_b1_common as B
import test_ext_e5_common as C5
import test_ext_e6_common as E
from fmcwsim import ext_if as ei
from fmcwsim import ext_if_swept as ifs
from fmcwsim import mixer_delay as md
from fmcwsim import receiver as rx

EPS = B.EPS
KIND_MODEL = [("sawtooth", "vco"), ("triangle", "vco"), ("sfcw", "coherent")]
SMALL = dict(R=0.5, x=0.01, f=0.2, ph=0.3)           # phase excursion 4 pi x_r / lambda = 0.13 rad << pi (lambda = 1 m for c = 1000 m/s, 1 kHz)
LARGE_X = dict(R=0.5, x=0.25, f=0.2, ph=0.3)         # excursion 3.14 rad ~ pi
HUGE_X = dict(R=0.5, x=0.4, f=0.2, ph=0.3)           # excursion 5.0 rad >> pi, beta ~ 4e-4
FAST = dict(R=0.5, x=0.4, f=120.0, ph=0.7)           # beta_max = 0.30, 5 rad excursion: accelerated scaled case


def view_rows(r):
    return ifs.oscillating_swept_rows(r, ei._view(r))


# ====================================================================================================== closed forms pinned in mpmath
def mp_constants(Rm, xr, fm, c, fmin, fmax, S, p, tau_rx, tau_lo, wkind, dps=50):
    mp.mp.dps = dps
    Rm, xr, fm, c, fmin, fmax, S = (mp.mpf(x) for x in (Rm, xr, fm, c, fmin, fmax, S))
    w = 2 * mp.pi * fm
    vm, am, jm = w * xr, w * w * xr, w ** 3 * xr
    b = vm / c
    klo, khi = (1 - b) / (1 + b), (1 + b) / (1 - b)
    Rlo, Rhi = Rm - xr, Rm + xr
    D = max(abs(2 * Rlo / c + mp.mpf(tau_rx) - mp.mpf(tau_lo)), abs(2 * Rhi / c + mp.mpf(tau_rx) - mp.mpf(tau_lo)))
    kt = 2 * am / (c * (1 - b) ** 3)
    ktt = 2 / c * (jm / (1 - b) ** 4 + 3 * am ** 2 / (c * (1 - b) ** 5))
    out = 2 * mp.pi * (S * D + fmax * 2 * b / (1 - b))
    inn = max(out, 2 * mp.pi * max(fmax - klo * fmin, khi * fmax - fmin)) if wkind != "triangle" else out
    g1 = (kt * fmax + khi ** 2 * S) / (klo * fmin)
    g2 = (ktt * fmax + 3 * khi * kt * S) / (klo * fmin) + g1 ** 2
    r = 2 * vm / ((1 - b) * Rlo) + p * g1
    qd = (am * Rhi + vm ** 2 * (1 + b)) / ((1 - b) ** 3 * Rlo ** 2)
    return dict(omega_out=out, omega_in=inn, omega_dot_out=2 * mp.pi * (S * 4 * b / (1 - b) ** 2 + fmax * kt),
                omega_dot_in=2 * mp.pi * (S * (1 + khi ** 2) + fmax * kt), r=r, r2=r * r + 2 * qd + p * g2)


@pytest.mark.parametrize("kind,model", KIND_MODEL)
@pytest.mark.parametrize("sc", [SMALL, HUGE_X, FAST], ids=["small", "huge-x", "fast"])
@pytest.mark.parametrize("p", [0, 1])
def test_row_constants_are_pinned_to_an_independent_mpmath_evaluation(kind, model, sc, p):
    ant = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_gain" if p else "constant_aperture")
    cfg, r = B.run_scene(kind, model, spec=B.osc_spec(**sc), ant=ant, n=1200)
    row = view_rows(r)[0]
    v = ifs._ic._read_stage5(ei._view(r))
    ref = mp_constants(sc["R"], sc["x"], sc["f"], B.C_S, v.f_min, v.f_max, v.S, p, E.TAU_RX, E.TAU_LO, kind)
    assert row["p"] == p
    for k, val in ref.items():
        assert row[k] == pytest.approx(float(val), rel=1e-12), k            # derived: ~30 flops of rounding, 1e-12 generous


# ====================================================================================================== brute force suprema of the exact model
CASES = [("sawtooth", "vco", SMALL, 0), ("sawtooth", "vco", FAST, 0), ("sawtooth", "vco", SMALL, 1), ("triangle", "vco", SMALL, 0),
         ("triangle", "vco", FAST, 1), ("sfcw", "coherent", SMALL, 0), ("sfcw", "continuous", HUGE_X, 0), ("sfcw", "reset", FAST, 1)]


@pytest.mark.parametrize("kind,model,sc,p", CASES)
def test_derived_rows_dominate_the_brute_force_suprema_of_the_exact_model(kind, model, sc, p):
    ant = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_gain" if p else "constant_aperture")
    cfg, r = B.run_scene(kind, model, spec=B.osc_spec(**sc), ant=ant)
    scn = B.scene_of(cfg, r, kind, model)
    row = view_rows(r)[0]
    rng = np.random.default_rng(20261127)
    span = max(1.0 / sc["f"], 0.05)                                            # at least one oscillation period (or 50 ms)
    t = rng.uniform(0.0, span, 200000)
    m = B.brute_force_sups(scn, t)
    hd, ha = B.HD, min(1.0e-3 / max(scn.o.w, 1e-3), 2.0e-4)
    # allowances DERIVED from the evaluation of the sups themselves (not from the closed forms): Theta' = 2 pi (f_LO - f_echo) is a difference of two
    # numbers of size 2 pi f_max, so its central difference carries 8 eps 2 pi f_max / hd of rounding; the truncation (hd w_m)^2 / 6 relative error
    # of a central difference of a function varying at the rate w_m = 2 pi f_m (and at the chirp-restart-free beat rate) is below 1e-6 for the
    # scenes used (hd w_m <= 1e-3); the second difference of a carries 8 eps / ha^2 relative rounding
    noise_dd = 8.0 * EPS * B.TWO_PI * scn.w.fmax / hd + 1.0e-6 * row["omega_dot_out"]
    noise_l2 = 8.0 * EPS / (ha * ha)
    assert m["omega_out"] <= row["omega_out"] * (1.0 + 1e-9)
    assert m["omega_dot_out"] <= row["omega_dot_out"] * (1.0 + 1e-9) + noise_dd
    assert m["r"] <= row["r"] * (1.0 + 1e-9) + 8.0 * EPS / ha
    assert m["r2"] <= row["r2"] * (1.0 + 1e-9) + noise_l2
    assert m["u_sup"] <= row["A_hat"] * (1.0 + 1e-9)
    if not math.isnan(m["omega_in"]):
        assert m["omega_in"] <= row["omega_in"] * (1.0 + 1e-9)
        assert m["omega_dot_in"] <= row["omega_dot_in"] * (1.0 + 1e-9) + noise_dd
    if sc is SMALL and p == 0:
        # tight regime (x_r / R = 2 %): the closed forms are within a few percent of the measured sups (only the simultaneous-extremum looseness)
        assert m["omega_out"] >= 0.95 * row["omega_out"]
        assert m["r"] >= 0.9 * row["r"]
        assert m["u_sup"] >= 0.9 * row["A_hat"]
    if kind != "triangle" and not math.isnan(m["omega_in"]) and sc is SMALL:
        assert m["omega_in"] >= 0.75 * row["omega_in"]                          # the full-sweep step is attained inside the interval (observed ~0.97)
    if kind == "triangle":
        assert row["omega_in"] == row["omega_out"]                              # continuous f, S-Lipschitz: no inside ceiling (derived)


def test_instantaneous_frequency_of_the_oracle_is_the_derivative_of_its_phase():
    """The derivation Theta' / 2 pi = f(t - tau_lo) - kappa f(t_tx) (EXACT, chain rule with dt_tx/dt = kappa) against a central difference of
    the oracle's own phase (cycles), outside the transition intervals: h^2 / 6 sup |Theta'''| plus rounding."""
    cfg, r = B.run_scene("sawtooth", "vco", spec=B.osc_spec(**FAST))
    scn = B.scene_of(cfg, r, "sawtooth", "vco")
    t = np.linspace(0.003, 0.0094, 400)             # inside one ramp (T_c = 10 ms), LO and transmit instant in ramp 0 (|D| + tau_rx < 2.1 ms)
    h = 1.0e-8
    num = (scn.cycles(t + h) - scn.cycles(t - h)) / (2 * h)
    D, t_lo, t_tx, fe, Rr, same = scn.parts(t)
    assert same.all()
    ana = scn.w.freq(t_lo) - fe
    assert np.max(np.abs(num - ana)) <= 1.0e-4 * np.max(np.abs(ana))            # EMPIRICAL 1e-4 (observed ~1e-7: rounding of cycles ~1e4 over 2h)


# ====================================================================================================== per-cell declarations vs a denser record
@pytest.mark.parametrize("iq", [None, C5.IQ_BAD], ids=["real", "iq"])
@pytest.mark.parametrize("kind,model", KIND_MODEL)
def test_declared_per_cell_bounds_dominate_a_4x_denser_record_of_the_same_signal(kind, model, iq):
    cfg, r = B.run_scene(kind, model, iq=iq)
    _, rd = B.run_scene(kind, model, iq=iq, refine=4)
    dec = ei.declared_inputs(r, oscillating_swept="derived")
    tf, hf = np.asarray(rd.t_s), np.diff(np.asarray(rd.t_s))
    chans = {"real": rd.if_signal_v} if iq is None else {"I": rd.i_signal_v, "Q": rd.q_signal_v}
    t = np.asarray(r.t_s)
    for bk, d in dec.items():
        u = np.asarray(chans[bk])
        ok = np.isfinite(u)
        assert np.max(np.abs(u[ok])) <= d.input_sup_v
        L, K = np.asarray(d.input_lipschitz_v_per_s), np.asarray(d.curvature_v_per_s2)
        cell = np.minimum(np.arange(hf.size) // 4, L.size - 1)
        bnd = np.asarray(d.boundaries)
        cut = np.zeros(L.size, dtype=bool)                                       # coarse cells that contain a declared boundary (split cells)
        for b in bnd:
            k = int(np.searchsorted(t, b, side="right")) - 1
            if 0 <= k < cut.size:
                cut[k] = True
                if t[k] == b and k > 0:
                    cut[k - 1] = True
        du = np.abs(np.diff(u)) / hf
        good = ~cut[cell] & np.isfinite(du)
        slack = 8.0 * EPS * np.max(np.abs(u)) / hf                                # rounding of the samples (derived)
        assert np.all(du[good] <= L[cell][good] * (1.0 + 1e-9) + slack[good])
        dd = np.abs(u[2:] - 2.0 * u[1:-1] + u[:-2]) / hf[0] ** 2
        Kst = np.maximum(K[cell[:-1]], K[cell[1:]])                               # a stencil may straddle two coarse cells: the larger K
        ok2 = ~cut[cell[1:]] & ~cut[cell[:-1]] & np.isfinite(dd)
        assert np.all(dd[ok2] <= Kst[ok2] * (1.0 + 1e-9) + 32.0 * EPS * np.max(np.abs(u)) / hf[0] ** 2)   # rounding of 3 samples (derived)
        assert d.status == "DERIVED_CONDITIONAL" and d.terms["input_error_bound_v"].startswith("NOT_EVALUATED")


def test_split_cells_use_the_out_lipschitz_on_the_hold_parts_lab_class_sawtooth():
    """Lab-class sweep (2.1475 GHz / 505 MHz / 20 ms, 0.2 Hz, 3 mm at 1.5 m): every transition interval (|D| ~ 10 ns) lies INSIDE one cell, so the
    split cells' hold parts are outside it. The declared per-cell Lipschitz of those cells equals the OUT value (A (omega_out + r)), and the exact
    input outside the interval obeys it on a 40x denser oracle grid; the interval itself is covered by the zero part (deviation U)."""
    spec = C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)
    from fmcwsim import ext_mixer as em
    cfg = C5.cfgx(C5.SAW, [spec], "vco", mixer=C5.MIX_MULT)
    t = 0.0123 + np.arange(3000) / 8000.0
    r = em.simulate(cfg, t)
    d = ei.declared_inputs(r, oscillating_swept="derived")["real"]
    row = d.oscillating_rows[0]
    scn = B.scene_of(cfg, r, "sawtooth", "vco")
    assert len(row["transitions"]) >= 18 and max(z - a for a, z in row["transitions"]) < 2.0e-8
    L = np.asarray(d.input_lipschitz_v_per_s)
    out_val = row["A_hat"] * (row["omega_out"] + row["r"])
    in_val = row["A_hat"] * (row["omega_in"] + row["r"])
    assert in_val > 1e6 * out_val
    split = np.array([any(t[k] <= a and z <= t[k + 1] for a, z in row["transitions"]) for k in range(L.size)])
    assert split.sum() >= 18 and np.all(L[split] == pytest.approx(out_val, rel=1e-12)) and np.all(L[~split] == pytest.approx(out_val, rel=1e-12))
    # the exact input off the intervals obeys it (fine grid of the oracle, 40 points per coarse cell, intervals excluded with a 1 ns margin)
    ks = np.flatnonzero(split)[:6]
    for k in ks:
        tt = np.linspace(t[k], t[k + 1], 40 * 40)
        u = scn.u(tt)
        k2 = np.ones(tt.size - 1, dtype=bool)                                      # difference quotients whose segment does not touch an interval
        for a, z in row["transitions"]:
            k2 &= ~((tt[1:] >= a - 1e-9) & (tt[:-1] <= z + 1e-9))
        du = np.abs(np.diff(u)) / np.diff(tt)
        assert k2.sum() > 1000
        assert np.max(du[k2]) <= L[k] * (1.0 + 1e-9) + 8.0 * EPS * row["A_hat"] / np.diff(tt)[0]


# ====================================================================================================== transition intervals
@pytest.mark.parametrize("kind,model", KIND_MODEL)
@pytest.mark.parametrize("delays", [True, False])
def test_transition_intervals_equal_the_oracle_forward_roots(kind, model, delays):
    cfg, r = B.run_scene(kind, model, delays=delays)
    scn = B.scene_of(cfg, r, kind, model)
    t = np.asarray(r.t_s)
    row = view_rows(r)[0]
    ref = B.oracle_transitions(scn, t[0], t[-1])
    got = list(row["transitions"])
    assert len(got) == len(ref) and len(ref) >= 2
    for (a, z), (a0, z0) in zip(got, ref):
        # derived: both roots are rounded at the absolute instant (<= 4 eps |t|) and the Newton / bisection stops within 8 eps max(|t|, tau)
        tolr = 32.0 * EPS * max(abs(z0), 1.0e-3)
        assert abs(a - a0) <= tolr and abs(z - z0) <= tolr


def test_echo_instants_invert_the_retarded_time_map():
    from fmcwsim import motion_target as mt
    tr = mt.SinusoidalTrajectory(0.5, 0.4, 120.0, 0.7)
    b = np.array([-0.011, 0.0, 0.01, 0.0123, 0.02])
    Eb = ifs.echo_instants(tr, b, 1000.0, tau_rx=0.25e-3)
    sol = mt.solve_retarded_time(tr, Eb - 0.25e-3, 1000.0)
    # t_tx(E_b - tau_rx) = (E_b - tau_rx) - tau must give back b: rounding 8 eps max(|t|, tau) of the root plus the delay budget 32 eps range_scale / (c - v_max)
    resid = (Eb - 0.25e-3) - np.asarray(sol.delay_s) - b
    assert np.max(np.abs(resid)) <= 8.0 * EPS * 0.03 + 32.0 * EPS * tr.range_scale / (1000.0 - tr.max_speed)
    with pytest.raises(ifs.ExtIFSweptRefusal) as ex:
        ifs.echo_instants(mt.StaticTrajectory(1.0), b, 1000.0)
    assert ex.value.parameter == "trajectory"


# ====================================================================================================== cell rule
def test_cell_bounds_rule_contained_split_cells_regular_inside_and_partial_cells():
    row = dict(A_hat=2.0, omega_out=10.0, omega_in=1000.0, omega_dot_out=5.0, omega_dot_in=500.0, r=0.5, r2=0.25,
               transitions=((0.55, 0.57), (2.5, 3.5)))
    t = np.arange(0.0, 6.0, 1.0)                    # cells [0,1) [1,2) [2,3) [3,4) [4,5)
    L, K = ifs.cell_bounds(t, [row], 1.0)
    out_L = 2.0 * (10.0 + 0.5)
    in_L = 2.0 * (1000.0 + 0.5)
    out_K = 2.0 * (100.0 + 5.0 + 2 * 0.5 * 10.0 + 0.25)
    in_K = 2.0 * (1.0e6 + 500.0 + 2 * 0.5 * 1000.0 + 0.25)
    assert L[0] == pytest.approx(out_L) and K[0] == pytest.approx(out_K)       # cell 0 contains both ends of (0.55, 0.57): out
    assert L[1] == pytest.approx(out_L)                                          # untouched
    assert L[2] == pytest.approx(in_L) and K[2] == pytest.approx(in_K)         # [2,3) meets (2.5, 3.5) without containing it: in
    assert L[3] == pytest.approx(in_L)                                           # [3,4) likewise
    assert L[4] == pytest.approx(out_L)
    L2, _ = ifs.cell_bounds(t, [row], 1.25)                                      # branch factor scales every term
    assert np.allclose(L2, 1.25 * L)
    L0, K0 = ifs.cell_bounds(t[:1], [row], 1.0)
    assert L0.shape == (0,) and K0.shape == (0,)


# ====================================================================================================== delay signs and accelerated cases
@pytest.mark.parametrize("delays", [(0.25e-3, 0.1e-3), (0.1e-3, 1.5e-3), (0.0, 0.0)], ids=["D>0", "D<0", "no delays"])
def test_delay_differential_sign_enters_through_D_max(delays):
    """D = tau + tau_rx - tau_lo may be negative (LO delayed more than the echo): |D|max is the larger end of |2R/c + tau_rx - tau_lo| (derived)."""
    cfg = B.scaled_cfg("sawtooth", [B.osc_spec()], delays=False)
    import dataclasses
    cfg = dataclasses.replace(cfg, delays=md.DelayConfig(*delays))
    from fmcwsim import ext_mixer as em
    r = em.simulate(cfg, E.scaled_t(6400, E.DT / 4))
    row = view_rows(r)[0]
    ends = [2 * R / B.C_S + delays[0] - delays[1] for R in (0.49, 0.51)]
    assert row["D_max_s"] == pytest.approx(max(abs(e) for e in ends), rel=1e-12)
    scn = B.scene_of(cfg, r, "sawtooth", "vco")
    t = np.random.default_rng(3).uniform(0.0, 0.05, 100000)
    assert B.brute_force_sups(scn, t)["omega_out"] <= row["omega_out"] * (1.0 + 1e-9)
    u5 = np.asarray(r.if_signal_v)
    ok = np.isfinite(u5)
    assert np.max(np.abs(scn.u(np.asarray(r.t_s))[ok] - u5[ok])) <= 1e-9 * np.max(np.abs(u5[ok]))
