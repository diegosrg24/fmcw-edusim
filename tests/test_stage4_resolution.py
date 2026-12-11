"""Increment 4.4 resolution tests (review docs/reviews/4.4_review.md; resolution docs/reviews/4.4_resolution.md).

NOT pre-registered: added after the review. The pre-registered tests/test_stage4_integration.py is unchanged.
SYNTHETIC.
"""
import dataclasses
import math

import numpy as np
import pytest

import test_stage4_integration as I
from fmcwsim import stage4 as s4

TS = I.TS


# R4.4-05: coherent_delivered_power_w must be the 4.1 delivered value (= q_m x available), not the available one
@pytest.mark.parametrize("qm", (0.5, 0.8))
def test_r05_coherent_delivered_power_with_mismatch(qm):
    r = I._run(I._cfg4(I.SAW, (TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))), ant=I._ant(10.0, mismatch=qm)),
               (0.0031, 0.0047))
    assert r.coherent_delivered_power_w is r.port.coherent_delivered_power_w
    ratio = r.coherent_delivered_power_w / r.coherent_available_power_w
    assert np.all(np.abs(ratio / qm - 1.0) <= 8 * I.EPS)


# R4.4-05: the composition identity (T1) also for q_m != 1 (pre-registered T1 used q_m = 1 only)
@pytest.mark.parametrize("qm", (0.5, 0.8))
def test_r05_composition_with_mismatch(qm):
    cfg = I._cfg4(I.SAW, (TS(8.0, 0.5), TS(10.0, -0.3)), ant=I._ant(10.0, mismatch=qm))
    t = np.array([0.0031, 0.0047])
    r = s4.simulate(cfg, t)
    r3, p, c, n = I._compose(cfg, t)
    for blk_r, blk in ((r.stage3, r3), (r.port, p), (r.chain_result, c), (r.noise_result, n)):
        I._same(blk_r, blk)                                                  # asserts field by field
    for name, src in (("coherent_delivered_power_w", p.coherent_delivered_power_w),
                      ("coherent_available_power_w", p.coherent_available_power_w),
                      ("delivered_power_w", p.delivered_power_w), ("output_power_w", c.output_power_w),
                      ("port_voltage_phasor_v", c.port_voltage_phasor_v)):
        assert np.array_equal(getattr(r, name), src, equal_nan=True), name
    assert not r.snr_defined and math.isnan(r.input_noise_power_w)


# R4.4-02: the two routes to the matched-source budget are the same object (cannot diverge silently), and the block
# route is labelled by matched_source_assumed; the top-level noise fields stay NaN
def test_r02_budget_routes_identical_and_labelled():
    r = I._run(I._cfg4(ant=I._ant(10.0, mismatch=0.9)))
    assert r.noise_result.budget is r.matched_source_noise_budget
    assert r.noise_result.budget.matched_source_assumed                      # constant label (RR4.4-03)
    assert r.noise_result.matched_source is False                            # the discriminating flag (RR4.4-03)
    assert "NOT a valid SNR" in r.matched_source_noise_budget_note
    for f_ in ("input_noise_power_w", "output_noise_power_w", "system_noise_temperature_k",
               "output_noise_envelope_mean_square_v2", "output_noise_quadrature_variance_v2"):
        assert math.isnan(getattr(r, f_)), f_
    assert "noise_result.budget" in s4.__doc__


# R4.4-09: band convention states the sufficient condition (sweep inside the passband)
def test_r09_band_convention_wording():
    s = s4.CONVENTIONS["band"]
    assert "f_c - B_n/2" in s and "not sufficient" in s


# R4.4-01: voltage gain in dB = power gain in dB + 10 log10(R_M / R_ref) (E1: 23.02 dB)
def test_r01_voltage_gain_db():
    r = I._run(I._cfg4())
    gv = 20 * math.log10(abs(r.output_voltage_phasor_v[0]) / abs(r.port_voltage_phasor_v[0]))
    assert abs(gv - r.total_gain_db - 10 * math.log10(r.output_impedance_ohm / r.reference_impedance_ohm)) <= 1e-9
    assert f"{gv:.2f}" == "23.02"
