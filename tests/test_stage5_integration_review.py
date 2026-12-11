"""Increment 5.6: tests ADDED AFTER THE INDEPENDENT INTEGRATION REVIEW (docs/reviews/5.6_integration_review.md,
R5.6-01..06; record section 10.3). They cover the amended rules C2/C2b, C6 and C8, the result field rf_noise_source,
and the test gaps shown by the reviewer's surviving mutants R-M1, R-M2, R-M3, R-M4, R-M5, R-M7, R-M9, R-M10, R-M14.
Oracles: the accepted blocks called separately. SYNTHETIC; every parameter ASSUMED / EXAMPLE.
"""
import dataclasses

import numpy as np
import pytest

import test_nb_b3_receive_antenna as R41
import test_nb_b3_rx_noise as T43
import test_stage4_integration as T44
import test_stage5_integration as S
import test_stage5_mixer as T51
from fmcwsim import mixer_noise as mn
from fmcwsim import provenance as pv
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5

T1 = np.array([0.0031])


# ============================================================================ R5.6-01: rule C8 and rf_noise_source
def test_r01_stage4_noise_is_never_dropped_silently():
    cfg = T44._cfg4()                                                       # Stage 4 with a noise budget
    with pytest.raises(ValueError, match="C8"):
        S._run(S._c5(cfg, noise=S._nz(None, 2e-17, 3e6)), T1)               # additive only, Stage 4 noise unbridged
    with pytest.raises(ValueError, match="C8"):
        S._run(S._c5(cfg, noise=S._nz(S._spec(1e-21, 2.2e9, 2.6e9))), T1)   # declared spectrum replaces it silently
    r = S._run(S._c5(cfg, noise=S._nz(None, 2e-17, 3e6), allow_unbridged_stage4_noise=True,
                     noise_bands_hz=[(0.0, 1e6)]), T1)
    assert r.rf_noise_source == "none" and r.noise.band_converted_variance_v2[0] == 0.0
    b = S._run(S._c5(cfg, noise_from_stage4=True, noise_bands_hz=[(0.0, 1e6)]), T1)
    assert b.rf_noise_source == mn.BRIDGE_SOURCE
    d = S._run(S._c5(S._scfg(S.CW_S, [S.TS(1.0)]), noise=S.NOISE), S._grid(S.CW_S, 3))
    assert d.rf_noise_source == "declared"
    n = S._run(S._c5(cfg), T1)
    assert n.rf_noise_source == "none" and n.noise is None                  # no noise block: nothing to drop
    with pytest.raises(ValueError, match="no effect"):                      # the flag must not be decorative
        S._c5(cfg, noise_from_stage4=True, allow_unbridged_stage4_noise=True)
    with pytest.raises(ValueError, match="no effect"):
        S._c5(S._scfg(S.CW_S, [S.TS(1.0)]), noise=S.NOISE, allow_unbridged_stage4_noise=True)
    with pytest.raises(TypeError):
        S._c5(cfg, noise=S._nz(None, 2e-17, 3e6), allow_unbridged_stage4_noise=1)


# ============================================================================ R5.6-02: rule C6 extended
def test_r02_noise_points_without_a_noise_block_are_refused():
    cfg = S._scfg(S.CW_S, [S.TS(1.0)])
    for kw in (dict(noise_frequencies_hz=[10.0]), dict(noise_bands_hz=[(0.0, 10.0)])):
        with pytest.raises(ValueError, match="C6"):
            S._c5(cfg, **kw)


# ============================================================================ R5.6-03: rules C2 / C2b; R-M2, R-M9
@pytest.mark.parametrize("iqc", [None, S.IMB])
def test_r03_rf_feedthrough_rules(iqc):
    t = S._grid(S.CW_S, 3)
    cfg = S._scfg(S.CW_S, [S.TS(1.0)])
    add = S._nz(None, 2e-17, 3000.0)
    r = S._run(S._c5(cfg, iq=iqc, leakage=S.LEAK_FT, noise=add, noise_bands_hz=[(700.0, 900.0)]), t)
    assert r.noise.band_defined[0]                                          # no RF noise: nothing to refuse
    with pytest.raises(ValueError, match="C2b"):
        S._c5(cfg, iq=iqc, leakage=S.LEAK, noise=dataclasses.replace(S.NOISE, rf_feedthrough_present=True))
    lo_then_rf = S.LC(S.LEAK.paths, (S.FP("lo", 0.01, 0.2, "ft_lo"), S.FP("rf", 0.01, 0.3, "ft_rf")))
    with pytest.raises(ValueError, match="C2"):                             # rf path in second position (R-M9)
        S._c5(cfg, iq=iqc, leakage=lo_then_rf, noise=S.NOISE)
    with pytest.raises(ValueError, match="C2"):                             # bridge-only RF noise (R-M2)
        S._c5(T44._cfg4(), iq=iqc, leakage=S.LEAK_FT, noise_from_stage4=True)
    ok = S._run(S._c5(T44._cfg4(), iq=iqc, leakage=S.LEAK_FT, noise=S._nz(rf_feedthrough_present=True),
                      noise_from_stage4=True, noise_bands_hz=[(0.0, 1e6), (2.0e8, 4.0e8)]), T1)
    assert ok.rf_noise_source == mn.BRIDGE_SOURCE and list(ok.noise.band_defined) == [True, True]


# ============================================================================ R5.6-04: I/Q flags (R-M1) and impedance (R-M7)
def test_r04_iq_flags_are_passed_through():
    w = S.SAW_S
    t = np.array([w.T_rep + 2e-3, 0.0031] + list(np.linspace(0, 3 * w.T_rep, 7)))
    c5 = S._c5(S._scfg(w, [S.TS(1.0, 0.3)], "vco"), iq=S.IMB, delays=S.DC(0.0, 0.1e-3))
    a, b = S._run(c5, t), S._run(c5, t, total_output_strict=False)
    assert a.total_output_evaluated is False and b.total_output_evaluated is True          # premise
    S._same(b.signal, S._blocks(c5, t, total_output_strict=False))
    spec = S.TS(10.0)
    tu = R41._uncertain_instants(T51.SAW, spec, 20)
    c6 = S._c5(T51._cfg(T51.SAW, [spec]), iq=S.IMB)
    k = S._run(c6, tu, exclude_uncertain=False)
    u = np.asarray(k.stage4.uncertain)
    assert np.any(u) and np.any(np.isfinite(np.asarray(k.stage4.chain_result.output_voltage_phasor_v)[u]))
    S._same(k.signal, S._blocks(c6, tu, exclude_uncertain=False))


def test_r05_iq_rf_impedance_is_r_m():
    q = S._run(S._c5(S._scfg(S.CW_S, [S.TS(1.0)]), iq=S.IMB, noise=S.NOISE), S._grid(S.CW_S, 3))
    assert q.rf_impedance_ohm == q.stage4.output_impedance_ohm == S.R_M == q.noise.rf_impedance_ohm
    assert q.if_impedance_ohm == q.signal.targets.if_impedance_ohm == S.MULT.if_impedance_ohm


# ============================================================================ R5.6-05: C1 with a bridge-source spectrum (R-M10)
def test_r06_c1_refuses_any_declared_spectrum_with_the_bridge():
    sp = mn.rf_noise_from_stage4(s4.simulate(T44._cfg4(), T1))
    assert sp.source == mn.BRIDGE_SOURCE
    with pytest.raises(ValueError, match="C1"):
        S._c5(T44._cfg4(), noise=S._nz(sp), noise_from_stage4=True)


# ============================================================================ R5.6-05: metadata (R-M3, R-M4, R-M5, R-M14)
def test_r07_metadata_is_complete():
    r = S._run(S._c5(S._scfg(S.CW_S, [S.TS(1.0)]), noise=S.NOISE), S._grid(S.CW_S, 3))
    assert len(r.provenance) > 0 and set(r.provenance) == set(pv.describe())
    assert set(r.kinds) == set(r.units)
    assert r.kinds["total_error_bound_v"] == "bound" and r.kinds["uncertain"] == "indicator"
    assert r.kinds["t_s"] == "coordinate" and r.kinds["rf_impedance_ohm"] == "parameter"
    assert r.kinds["total_v"] == "deterministic_value"
    for k in ("if_impedance_ohm", "rf_impedance_ohm"):
        assert k in r.units and "ohm" in r.units[k]
    assert "not a validity certificate" in r.validity_note
    assert "no noise" in r.scope and "phase noise" in r.scope


# ============================================================================ audit B5 F1/F3 (record 10.7; author-tested)
def test_r09_iq_metadata_matches_the_iq_block():
    q = S._run(S._c5(S._scfg(S.CW_S, [S.TS(1.0)]), iq=S.IMB, noise=S.NOISE), S._grid(S.CW_S, 3))
    assert q.kinds["complex_difference_v"] == q.signal.kinds["complex_difference_v"] == "representation"
    assert "offsets" in q.units["complex_difference_v"] and "leakage" in q.units["complex_difference_v"]
    c = q.conventions["iq_branch_gain"]
    assert "FULL" in c and "3.01 dB" in c and "NOT modelled" in c
    # the stated convention is the one the noise block uses: with RF noise only (no additive noise), the Q-branch
    # variance is (1+eps)^2 x the I-branch variance in every band
    z = S._run(S._c5(S._scfg(S.CW_S, [S.TS(1.0)]), iq=S.IMB, noise=S._nz(S._spec()), noise_bands_hz=S.BANDS),
               S._grid(S.CW_S, 3))
    i_v, q_v = np.asarray(z.noise.band_variance_i_v2), np.asarray(z.noise.band_variance_q_v2)
    eps = S.IMB.gain_error
    ok = i_v > 0
    assert np.any(ok) and np.allclose(q_v[ok], (1 + eps) ** 2 * i_v[ok], rtol=1e-12, atol=0.0)


# ============================================================================ R5.6-06: C3 refusals with their messages
def test_r08_c3_refusals_name_their_reason():
    with pytest.raises(ValueError, match="B_n"):
        S._run(S._c5(T44._cfg4(noise=T43._noise(B=0.0, fc=None)), noise_from_stage4=True,
                     noise_passband_center_hz=2.4e9), T1)
    with pytest.raises(ValueError, match="differs"):
        S._run(S._c5(T44._cfg4(), noise_from_stage4=True, noise_passband_center_hz=2.3e9), T1)
