"""Increment 5.4, T1B: carry-forward check of the 5.3 lag bound for leakage paths (record
docs/reviews/5.4_leakage_validation.md, section 1.3; amendments A8 and A14, R5.4D-08 and R5.4D-14).

It uses only the accepted 5.3 API (mixer_delay.fixed_delay_phase) and the exact rational oracle M3._cyc, so it runs
before fmcwsim/mixer_leakage.py exists and gates its implementation. SYNTHETIC.
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest

import test_nb_b2_moving_target as M3
import test_stage5_delay as T53
import test_stage5_mixer as T51
from fmcwsim import mixer_delay as md
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
TS = T53.TS


def _exact(w, t, tauL, lo, model):
    tF = F(float(t))
    d = M3._cyc(w, tF - F(lo), model) - M3._cyc(w, tF - F(tauL), model)
    d -= math.floor(d)
    return TWO_PI * float(d)


def _margin(t, T, D):
    """5.3 boundary margin m = 2 (16 eps max(|t|, T_rep + D) + eps |t|), written here (record 5.3 section 4.3)."""
    return 2.0 * (16 * EPS * max(abs(t), T + D) + EPS * abs(t))


@pytest.mark.parametrize("phi0,theta_tx", [(0.0, 0.7), (1e3, 0.0), (0.0, 1e4), (1e6, 1e6)])
@pytest.mark.parametrize("w,pm,tauL,lo", [
    (T51.CW_S, None, 0.7e-3, 0.2e-3),
    (T51.SAW_S, "vco", 0.5e-3, 0.1e-3), (T51.SAW_S, "reset", 0.1e-3, 0.6e-3),
    (T51.TRI_S, "vco", 0.9e-3, 0.0),
    (T51.SFCW_S, "continuous", 0.3e-3, 0.1e-3), (T51.SFCW_S, "coherent", 0.3e-3, 0.1e-3),
    (T51.SFCW_S, "reset", 0.3e-3, 0.1e-3),
])
def test_t1b_leakage_phase_against_exact_rationals(phi0, theta_tx, w, pm, tauL, lo):
    """psi_L - psi_lo from fixed_delay_phase within e_psi(tau_L) + e_psi(tau_lo) of exact rationals, at small and large
    |t|, on both sides of resets, turnarounds and step boundaries, including instants a few margins away."""
    cfg = T53._cfg_tx(w, [TS(0.3)], theta_tx, phi0, pm=pm)
    model = T51._model(w, pm)
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    base = [2 * T + 0.37e-3, 3 * T + 1.1e-3, 7.3 * T + 0.2e-3, 1e3 + 0.41e-3, 1e-3]
    edges = [k * T + d for k in (2, 3) for d in (tauL - 3e-6, tauL + 3e-6, lo - 3e-6, lo + 3e-6)]
    if isinstance(w, wf.LinearFMWaveform):
        edges += [2 * T + w.cfg.Tc + d for d in (tauL - 3e-6, tauL + 3e-6, lo + 3e-6)]
    near = []
    if math.isfinite(w.T_rep):                                   # boundary +- {2, 4, 16} margins (A14)
        for b in (2 * T + tauL, 2 * T + lo, 1e3 - (1e3 % T) + tauL):
            m = _margin(b, T, max(tauL, lo))
            near += [b + s * k * m for k in (2, 4, 16) for s in (-1, 1)]
    t = np.array(base + edges + near)
    fl, fo = md.fixed_delay_phase(cfg.stage3, tauL, t), md.fixed_delay_phase(cfg.stage3, lo, t)
    checked = 0
    for j, tj in enumerate(t):
        if fl.uncertain[j] or fo.uncertain[j]:
            continue
        ex = _exact(w, tj, tauL, lo, model)
        err = abs(math.remainder(fl.psi_rad[j] - fo.psi_rad[j] - ex, TWO_PI))
        assert err <= fl.error_bound_rad[j] + fo.error_bound_rad[j], (j, tj, err)
        checked += 1
    assert checked >= len(base) + len(edges) - 2
