"""PB6e, VAL678 gap 15 (and the 'where it still applies' part of the SFCW / I/Q request): I/Q with moving / triangle / SFCW targets.

(A) LEGACY Stage 6 route table, re-measured: Stage 6 (6.3 filter_iq / 6.2b) accepts I/Q ONLY for the stationary sawtooth and CW; every other combination is
    REFUSED by name before any computation (rule: no silent fallback). This is the documented behaviour (matrix id R-LEGACY-IQ-MOVING), not a defect.
(B) The EXTENDED route that replaces it (E5 -> ext_if.propagate, branches I and Q with MISMATCHED chains) is checked against an INDEPENDENT continuous-time
    oracle for the kinds E6 did not cover on I/Q (sawtooth and SFCW; the triangle and CW are rechecked): scipy.signal.lsim (exact FOH, scipy's own analog
    designs, tests/test_ext_e6_common.scipy_chain_tf) of a 4x DENSER E5 record of the same I and Q signals; the module output at the coarse instants must differ
    from it by at most the module's certified bound plus the FOH error of the dense reference, DERIVED here:  ||h||_1 h_f^2 K / 8  with ||h||_1 from
    scipy.signal.impulse of the scipy transfer function (NOT the module's norm) and K = the finite-difference second-derivative sup of the dense I (resp. Q)
    record over the cells that no declared boundary touches, taken from the record itself (and compared with the declared K: the declared ceiling must
    dominate it). NOT covered here: Stage 8 range processing of the SFCW I/Q records (E8b dsp_sfcw, E9 S4) and the noise statistics (see test_ext_b6e_iq_noise).
Negative control in every case: a reference with a 1 % amplitude error violates the enclosure (the test is able to fail). Tolerances: DERIVED (above) +
1e-9 of the swing (EMPIRICAL floating-point allowance, as E6). SYNTHETIC; scaled scenes; no module is edited.
Review finding F2: the 1e-9 swing allowance exceeds the whole CW bound, so the CW row of that form is vacuous; every kind is therefore ALSO asserted in the STRICT form
dev <= bound + 64 eps max|y_ref| (no FOH term, no swing allowance), with self-tests (zero bound rejected for all kinds; CW bound x0.05 rejected).
"""
import dataclasses
import math

import numpy as np
import pytest
from scipy import signal

import test_ext_e5_common as C5
import test_ext_e6_common as E
import test_ext_e6_propagate as P
import test_ext_b6e_enclosure as ENC
import test_stage6_if_motion as M
from fmcwsim import ext_if as ei
from fmcwsim import iq as iqm
from fmcwsim import stage6 as S6
from fmcwsim import waveform as wf
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as FLT

# ===================================================================================================== (A) legacy Stage 6 route table
LEGACY_TABLE = {            # (waveform, moving) -> accepted by Stage 6 with an I/Q mixer?  (measured on the accepted module; documented in R-LEGACY-IQ-MOVING)
    ("sawtooth", False): True, ("sawtooth", True): False,
    ("triangle", False): False, ("triangle", True): False,
    ("sfcw", False): False, ("sfcw", True): False,
    ("cw", False): True, ("cw", True): False,
}
_MK = {"sawtooth": lambda: wf.make_waveform(wf.example_scaled("sawtooth")), "triangle": lambda: wf.make_waveform(wf.example_scaled("triangle")),
       "sfcw": lambda: wf.example_sfcw_scaled(T_step=M.T_STEP), "cw": wf.example_cw_scaled}


@pytest.mark.parametrize("kind,moving", sorted(LEGACY_TABLE))
def test_a_legacy_stage6_accepts_iq_only_for_stationary_sawtooth_and_cw_and_refuses_the_rest_by_name(kind, moving):
    chain = CAS.IFChain(lpf=FLT.design("butterworth", 4, 1500.0))
    c5 = dataclasses.replace(ENC._cfg5(_MK[kind](), 0.8, 0.5 if moving else 0.0, "exact"), iq=iqm.IQConfig())
    if LEGACY_TABLE[(kind, moving)]:
        cfg = S6.Stage6Config(chain=chain, stage5=c5, output_tolerance_v=1.0e3)
        r6 = S6.simulate(cfg, M.T0 + M.DT * np.arange(400))
        assert r6.route["deterministic"].startswith("6.3") and r6.deterministic.i is not None and r6.deterministic.q is not None
    else:
        with pytest.raises(S6.Stage6Refusal) as ei_:
            S6.Stage6Config(chain=chain, stage5=c5, output_tolerance_v=1.0e3)
        msg = str(ei_.value)
        assert "unsupported combination" in msg and "I/Q" in msg
        assert ("moving targets" in msg) if moving else (f"the {kind} waveform" in msg)       # the refusal names the offending feature
        # negative control: the SAME scene with a REAL mixer is accepted (the refusal is about the I/Q architecture, not the scene)
        S6.Stage6Config(chain=chain, stage5=ENC._cfg5(_MK[kind](), 0.8, 0.5 if moving else 0.0, "exact"), output_tolerance_v=1.0e3)


# ======================================================================================================== (B) extended route vs dense lsim
def _l1(chain):
    b, a = E.scipy_chain_tf(chain)
    tt = np.linspace(0.0, 0.2, 400001)
    _, h = signal.impulse((b, a), T=tt)
    return float(np.trapezoid(np.abs(h), tt) if hasattr(np, "trapezoid") else np.trapz(np.abs(h), tt))


def _fd_curvature(u, tf, d):
    hf = np.diff(tf)
    bad = P.boundary_cells(tf, d.boundaries)
    dd = np.abs(u[2:] - 2.0 * u[1:-1] + u[:-2]) / hf[0] ** 2
    okk = ~(bad[1:] | bad[:-1])
    return float(np.max(dd[okk]))


@pytest.mark.parametrize("kind", ["sawtooth", "triangle", "sfcw", "cw"])
def test_b_extended_iq_branches_with_mismatched_chains_enclosed_by_bound_against_dense_lsim(kind, capsys):
    ch_i, ch_q = P.CH_S1, P.CH_S2
    cfg, r = P.scene_run(kind, C5.IQ_BAD)
    _, rd = P.scene_run(kind, C5.IQ_BAD, refine=4)
    p = ei.propagate(r, ch_i, chain_q=ch_q, output_tolerance_v=P.TOL[kind], settling_policy="flag")
    tf = np.asarray(rd.t_s)
    hf = P.SPAN[kind][1] / 4.0
    assert np.array_equal(tf[::4], np.asarray(r.t_s))
    out = {}
    for bk, chain, u in (("I", ch_i, np.asarray(rd.i_signal_v)), ("Q", ch_q, np.asarray(rd.q_signal_v))):
        assert np.all(np.isfinite(u)) and not np.any(rd.uncertain)
        o = p.outputs[bk]
        d = p.declared[bk]
        yf = P.lsim_chain(chain, tf, u)
        yc = np.asarray(o.output_v)
        ok = ~np.asarray(o.masked)
        assert ok.sum() > 1000
        K_fd = _fd_curvature(u, tf, d)
        assert K_fd <= float(np.max(d.curvature_v_per_s2)) * (1.0 + 1e-9)               # the declared ceiling dominates the measured one (record-level check)
        foh_fine = _l1(chain) * hf ** 2 * K_fd / 8.0
        # the Q-branch reference error also contains the first-cell hold effects at declared boundaries; they are inside the module bound (E6 tolerance rule)
        scale = max(1.0, float(np.max(np.abs(yf))))
        bound = np.asarray(o.output_error_bound_v)[ok]
        dev = np.abs(yc[ok] - yf[::4][ok])
        room = bound + foh_fine + 1.0e-9 * scale
        assert np.all(dev <= room), (kind, bk, float(np.max(dev - room)))
        # STRICT form (review finding F2): the swing allowance 1e-9 x max(1, max|y|) is LARGER than the whole CW bound (3.5e-8 V against 1.3e-9 V for I), so the
        # line above cannot fail for CW. Directly: dev <= bound + 64 eps max|y_ref| (EMPIRICAL floating-point rounding level of the reference, ~1e-12 V), with NO FOH and
        # NO swing allowance; it holds for every kind and both branches (measured: 0 violations of the bare bound in 4000 to 8000 instants).
        allow_strict = 64.0 * float(np.finfo(float).eps) * float(np.max(np.abs(yf)))
        assert np.all(dev <= bound + allow_strict), (kind, bk, float(np.max(dev - bound)))
        assert allow_strict < 1.0e-3 * float(np.max(bound))                              # the allowance is irrelevant against the bound (non-vacuity of the strict form)
        # SELF-TESTS of the strict form: a zero bound must be rejected for every kind; for CW a bound 20 times too small (observed max dev/bound = 0.11 .. 0.16) too
        assert not np.all(dev <= 0.0 * bound + allow_strict), (kind, bk)
        if kind == "cw":
            assert not np.all(dev <= 0.05 * bound + allow_strict), (kind, bk)
        assert float(np.max(bound)) < float(np.max(np.abs(yf)))                          # not vacuous
        devp = np.abs(yc[ok] - 1.01 * yf[::4][ok])                                        # NEGATIVE CONTROL: perturbed oracle must violate
        assert not np.all(devp <= room), (kind, bk)
        out[bk] = (float(np.max(dev)), float(np.max(bound)), float(np.median(bound / np.maximum(dev, 1e-300))), int(ok.sum()), float(foh_fine), float(np.max(dev / bound)))
    assert p.bound_status in ("DERIVED", "DERIVED_CONDITIONAL") and p.label == "SYNTHETIC" and p.architecture == "iq"
    with capsys.disabled():
        print(f"\n[PB6e gap15] {kind} I/Q (chain I = LP4 1.5 kHz, chain Q = HP 100 Hz x2 LP2 1.5 kHz): "
              + "; ".join(f"{k}: max dev {v[0]:.3e} V, max bound {v[1]:.3e} V, median bound/dev {v[2]:.3g}, max dev/bound {v[5]:.3g}, FOH_fine {v[4]:.2e}, n {v[3]}" for k, v in out.items()))
